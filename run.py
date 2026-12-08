"""Evaluate a fitted or checkpoint-backed recommender on validation by default."""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
from typing import Protocol, Self

Catalog = dict[int, list[float]]
Examples = list[tuple[list[int], int]]


class Recommender(Protocol):
    def recommend(self, history: list[int], k: int) -> list[int]: ...


class Popularity:
    """Count train interactions, including repeats; break ties by numeric ID."""
    def fit(self, catalog: Catalog, histories: list[list[int]], epochs: int = 1) -> Self:
        counts = Counter(item for history in histories for item in history)
        self.ranked = sorted(catalog, key=lambda item: (-counts[item], item))
        return self

    def recommend(self, history: list[int], k: int) -> list[int]:
        return self.ranked[:k]


def load_data(directory: Path, splits: tuple[str, ...]) -> tuple[Catalog, list[list[int]], dict[str, Examples]]:
    def read(name: str):
        with (directory / f'{name}.json').open(encoding='utf-8') as stream:
            return json.load(stream)

    catalog = {int(item): features for item, features in read('catalog').items()}
    histories = list(read('train').values())

    def split(name: str) -> Examples:
        return [(history, target) for history, target in read(name)]

    return catalog, histories, {name: split(name) for name in splits}


def evaluate(model: Recommender, examples: Examples, catalog: Catalog | None = None) -> dict[str, float]:
    hits_by_rank = Counter()
    for query, (history, target) in enumerate(examples, start=1):
        ranked = model.recommend(history, k=10)
        if (not isinstance(ranked, list) or len(ranked) > 10
                or any(type(item) is not int for item in ranked)
                or len(set(ranked)) != len(ranked)):
            raise ValueError(f'query {query}: recommend must return a list of up to 10 distinct integer IDs')
        if catalog is not None and (len(ranked) != min(10, len(catalog))
                                    or any(item not in catalog for item in ranked)):
            raise ValueError(f'query {query}: recommend must return min(10, catalog size) catalog IDs')
        if target in ranked:
            hits_by_rank[1 + ranked.index(target)] += 1
    count = len(examples) or 1  # Empty splits report zeros.
    scores = {}
    for k in (5, 10):
        ranks = range(1, k + 1)
        scores[f'Recall@{k}'] = sum(hits_by_rank[r] for r in ranks) / count
        scores[f'NDCG@{k}'] = math.fsum(hits_by_rank[r] / math.log2(r + 1) for r in ranks) / count
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument('--model', choices=('baseline', 'tiger', 'bert4rec'), default='baseline')
    parser.add_argument('--data-dir', type=Path, default=root / 'data')
    parser.add_argument('--checkpoint-dir', type=Path, default=root / 'checkpoints')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--split', choices=('val', 'test', 'both'), default='val')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--config', type=Path, help='JSON object of TIGER constructor parameters (seed uses --seed)')
    parser.add_argument('--save-checkpoint', type=Path, help='save the fitted TIGER to this file')
    parser.add_argument('--load-checkpoint', type=Path, help='load TIGER explicitly instead of fitting')
    parser.add_argument('--output', type=Path, help='also write the unrounded scores JSON to this file')
    parser.add_argument('--details-output', type=Path, help='write timings, configuration and reproducibility metadata')
    args = parser.parse_args()
    if args.model != 'tiger' and any((args.config, args.save_checkpoint, args.load_checkpoint)):
        parser.error('--config, --save-checkpoint and --load-checkpoint require --model tiger')
    if args.load_checkpoint and args.config:
        parser.error('--config cannot override a loaded checkpoint; use the stored configuration')
    splits = ('val', 'test') if args.split == 'both' else (args.split,)
    catalog, histories, queries = load_data(args.data_dir, splits)
    model: Recommender
    train_seconds = None
    load_seconds = None
    save_seconds = None
    evaluation_seconds = {}
    config = {}
    try:
        if args.config:
            config = json.loads(args.config.read_text(encoding='utf-8'))
            if not isinstance(config, dict) or not all(isinstance(key, str) for key in config):
                raise ValueError('--config must contain a JSON object')
            if 'seed' in config or 'epochs' in config:
                raise ValueError('set seed and epochs with --seed and --epochs, not --config')
        if args.model == 'bert4rec':
            from seq_baselines import load_baseline
            started = perf_counter()
            model = load_baseline(args.model, args.checkpoint_dir, catalog)
            load_seconds = perf_counter() - started
        elif args.model == 'tiger':
            from submission import TIGER
            if args.load_checkpoint:
                started = perf_counter()
                model = TIGER.load(args.load_checkpoint)
                load_seconds = perf_counter() - started
                if sorted(model.semantic_ids) != sorted(catalog):
                    raise ValueError('checkpoint item IDs do not match the evaluation catalog')
            else:
                started = perf_counter()
                model = TIGER(seed=args.seed, **config).fit(catalog, histories, epochs=args.epochs)
                train_seconds = perf_counter() - started
            if args.save_checkpoint:
                args.save_checkpoint.parent.mkdir(parents=True, exist_ok=True)
                started = perf_counter()
                model.save(args.save_checkpoint)
                save_seconds = perf_counter() - started
        else:
            started = perf_counter()
            model = Popularity().fit(catalog, histories)
            train_seconds = perf_counter() - started
        scores = {}
        for name, examples in queries.items():
            started = perf_counter()
            scores[name] = evaluate(model, examples, catalog)
            evaluation_seconds[name] = perf_counter() - started
    except NotImplementedError as exc:
        parser.exit(2, f'{args.model} is unfinished: {exc}\n')
    except ValueError as exc:
        parser.error(str(exc))
    if args.output:
        write_json(args.output, scores)
    if args.details_output:
        try:
            torch_version = version('torch')
        except PackageNotFoundError:
            torch_version = None
        source_paths = [Path(__file__)]
        if args.model == 'tiger':
            source_paths.extend([root / 'submission.py', *sorted(root.glob('tiger_*.py'))])
        if args.model == 'bert4rec':
            source_paths.append(root / 'seq_baselines.py')
        checkpoint = args.save_checkpoint or args.load_checkpoint
        if args.model == 'bert4rec':
            checkpoint = args.checkpoint_dir / 'bert4rec.pt'
        input_paths = [args.data_dir / f'{name}.json' for name in ('catalog', 'train', *splits)]
        details = {
            'model': args.model,
            'seed': getattr(model, 'seed', args.seed) if args.model == 'tiger' else None,
            'epochs': getattr(model, 'epochs_trained', args.epochs) if args.model == 'tiger' else None,
            'loaded_checkpoint': str(args.load_checkpoint) if args.load_checkpoint else None,
            'config': getattr(model, 'config', config),
            'device': 'cpu',
            'python': platform.python_version(),
            'pytorch': torch_version,
            'platform': platform.platform(),
            'thread_settings': {name: os.environ.get(name) for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
            'command': [sys.executable, *sys.argv],
            'catalog_size': len(catalog),
            'train_users': len(histories),
            'train_events': sum(map(len, histories)),
            'train_nonempty_prefixes': sum(max(len(history) - 1, 0) for history in histories),
            'query_counts': {name: len(examples) for name, examples in queries.items()},
            'training_seconds': train_seconds,
            'checkpoint_loading_seconds': load_seconds,
            'checkpoint_saving_seconds': save_seconds,
            'evaluation_seconds': evaluation_seconds,
            'metrics': scores,
            'tokenizer_diagnostics': getattr(model, 'tokenizer_diagnostics', None),
            'training_log': getattr(model, 'training_log', None),
            'sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in [*input_paths, *source_paths, *([checkpoint] if checkpoint else [])]},
        }
        write_json(args.details_output, details)
    print(json.dumps(scores, indent=2, allow_nan=False))


def write_json(path: Path, value) -> None:
    """Keep the normal stdout contract while saving optional experiment records."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, allow_nan=False) + '\n'
    path.write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()

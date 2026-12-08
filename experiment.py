"""Validation-only epoch sweep. Never opens test.json or selects on test scores."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import torch

from run import evaluate, load_data, write_json
from submission import TIGER


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, nargs='+', default=[5, 10, 20, 30, 40])
    parser.add_argument('--name', default='epochs')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    catalog, histories, queries = load_data(root / 'data', ('val',))
    config = json.loads(args.config.read_text()) if args.config else {}
    model = TIGER(seed=args.seed, **config)
    start = time.perf_counter()
    model.fit(catalog, histories, epochs=0)
    training_seconds = time.perf_counter() - start
    results = []
    folder = root / 'results' / args.name
    folder.mkdir(parents=True, exist_ok=True)
    for epoch in sorted(set(args.epochs)):
        start = time.perf_counter()
        model.train_epochs(histories, epoch - model.epochs_trained)
        training_seconds += time.perf_counter() - start
        checkpoint = root / 'artifacts' / f'{args.name}_e{epoch}.pt'
        model.save(checkpoint)
        start = time.perf_counter()
        scores = evaluate(model, queries['val'], catalog)
        evaluation_seconds = time.perf_counter() - start
        row = dict(epochs=epoch, metrics=scores, training_seconds=training_seconds,
                   evaluation_seconds=evaluation_seconds, checkpoint=str(checkpoint.relative_to(root)),
                   checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        results.append(row)
        write_json(folder / f'e{epoch}.json', {'val': scores})
        write_json(folder / f'e{epoch}_details.json', dict(
            **row, config=model.config, seed=model.seed, python=platform.python_version(),
            pytorch=str(torch.__version__), device='cpu',
            command=[sys.executable, *sys.argv],
            tokenizer_diagnostics=model.tokenizer_diagnostics, training_log=model.training_log,
            input_sha256={f'{name}.json': hashlib.sha256((root / 'data' / f'{name}.json').read_bytes()).hexdigest()
                          for name in ('catalog', 'train', 'val')},
            source_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in [root / 'submission.py', *sorted(root.glob('tiger_*.py'))]}))
        # Predeclared selection: maximum NDCG@10, then Recall@10, then fewer epochs.
        best = max(results, key=lambda x: (x['metrics']['NDCG@10'], x['metrics']['Recall@10'], -x['epochs']))
        write_json(folder / 'selection.json', dict(
            criterion='max val NDCG@10, then Recall@10, then fewer epochs',
            results=results, selected=best))
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()

"""Explain one preselected query and the survival of its TIGER code prefix.

The query is selected only by its explicit zero-based index, never by which
model wins. By default only the validation split is loaded.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import torch

from run import load_data, write_json
from seq_baselines import load_baseline
from submission import TIGER


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def rank_in_list(items: list[int], target: int) -> int | None:
    """One-based position, or None when the target is absent."""
    return items.index(target) + 1 if target in items else None


def summarize_query(tiger, bert4rec, history: list[int], target: int) -> dict:
    """Run each model once and summarize only the selected target's trace."""
    target_code = tiger.semantic_ids[target]
    result = tiger.search(history, k=10, return_trace=True)
    tiger_ranking = [tiger.item_by_id[code] for code in result.codes]
    bert_ranking = bert4rec.recommend(history, k=10)
    steps = []
    previous_prefixes = [()]
    last_surviving_step = 0
    for depth, beam in enumerate(result.trace, start=1):
        prefix = target_code[:depth]
        target_entry = next(((rank, entry) for rank, entry in enumerate(beam, start=1)
                             if entry.prefix == prefix), None)
        alive = target_entry is not None
        if alive:
            last_surviving_step = depth
        steps.append({
            'step': depth,
            'target_prefix': list(prefix),
            'target_alive': alive,
            'rank_in_beam': target_entry[0] if alive else None,
            'score': target_entry[1].score if alive else None,
            'candidate_count': sum(len(tiger.trie.children[parent])
                                   for parent in previous_prefixes),
            'retained_prefix_count': len(beam),
        })
        previous_prefixes = [entry.prefix for entry in beam]

    final_rank = steps[-1]['rank_in_beam'] if steps else None
    tiger_rank = rank_in_list(tiger_ranking, target)
    first_pruned_step = next((step['step'] for step in steps
                             if not step['target_alive']), None)
    if tiger_rank is not None:
        outcome = 'returned_in_top10'
        explanation = (f'Полный код сохранился до последнего шага; цель занимает '
                       f'место {final_rank} в конечном луче и {tiger_rank} в выдаче.')
    elif final_rank is not None:
        outcome = 'survived_but_below_top10'
        explanation = (f'Полный код сохранился в конечном луче на месте {final_rank}, '
                       'но в выдачу входят только первые десять кодов.')
    else:
        outcome = 'pruned_before_complete_code'
        explanation = (f'Префикс цели отброшен на шаге {first_pruned_step}; '
                       'после отсечения он не может вернуться в луч и попасть в выдачу.')

    return {
        'history_length': len(history),
        'history_last10_item_ids': history[-10:],
        'target_item_id': target,
        'target_code': list(target_code),
        'tiger': {
            'top10_item_ids': tiger_ranking,
            'rank_in_top10': tiger_rank,
            'final_rank_in_beam': final_rank,
            'last_surviving_step': last_surviving_step,
            'first_pruned_step': first_pruned_step,
            'trace': steps,
            'outcome': outcome,
            'explanation': explanation,
        },
        'bert4rec': {
            'top10_item_ids': bert_ranking,
            'rank_in_top10': rank_in_list(bert_ranking, target),
        },
    }


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--query-index', type=int, default=0,
                        help='zero-based index; choose before inspecting model results')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=root / 'data')
    parser.add_argument('--checkpoint-dir', type=Path, default=root / 'checkpoints',
                        help='directory containing the supplied frozen bert4rec.pt')
    parser.add_argument('--beam-size', type=int,
                        help='optional diagnostic override; default: stored checkpoint setting')
    args = parser.parse_args()
    if args.query_index < 0:
        parser.error('--query-index must be nonnegative')
    if args.beam_size is not None and args.beam_size < 1:
        parser.error('--beam-size must be positive')

    try:
        # Explicit tuple ensures a validation diagnosis never opens test.json.
        catalog, _histories, splits = load_data(args.data_dir, (args.split,))
        examples = splits[args.split]
        if args.query_index >= len(examples):
            raise ValueError(f'query-index {args.query_index} outside split of size {len(examples)}')
        history, target = examples[args.query_index]
        tiger = TIGER.load(args.checkpoint)
        if sorted(tiger.semantic_ids) != sorted(catalog):
            raise ValueError('checkpoint item IDs do not match the evaluation catalog')
        stored_beam_size = tiger.config['beam_size']
        if args.beam_size is not None:
            tiger.config['beam_size'] = args.beam_size
        bert4rec = load_baseline('bert4rec', args.checkpoint_dir, catalog)
        result = summarize_query(tiger, bert4rec, history, target)
        input_paths = [args.data_dir / f'{name}.json'
                       for name in ('catalog', 'train', args.split)]
        source_paths = [root / name for name in (
            'diagnose.py', 'run.py', 'submission.py', 'tiger_model.py',
            'tiger_tokenizer.py', 'tiger_search.py', 'seq_baselines.py')]
        result['reproducibility'] = {
            'split': args.split,
            'query_index': args.query_index,
            'query_index_base': 0,
            'query_selection': 'fixed index; no search by model outcome',
            'checkpoint': str(args.checkpoint),
            'checkpoint_sha256': sha256(args.checkpoint),
            'bert4rec_checkpoint_sha256': sha256(args.checkpoint_dir / 'bert4rec.pt'),
            'seed': tiger.seed,
            'epochs': tiger.epochs_trained,
            'stored_beam_size': stored_beam_size,
            'beam_size_override': args.beam_size,
            'beam_size': tiger.config['beam_size'],
            'effective_beam_size': min(len(catalog), max(tiger.config['beam_size'], 10)),
            'config': dict(tiger.config),
            'python': platform.python_version(),
            'pytorch': torch.__version__,
            'device': 'cpu',
            'command': [sys.executable, *sys.argv],
            'input_sha256': {path.name: sha256(path) for path in input_paths},
            'source_sha256': {path.name: sha256(path) for path in source_paths},
        }
        write_json(args.output, result)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()

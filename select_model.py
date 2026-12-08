"""Freeze a model using only completed validation experiments, before test."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import shutil

from run import write_json


def main():
    root = Path(__file__).resolve().parent
    expected = {'epochs': 40, 'extended': 100, 'entries32': 40, 'levels3': 40}
    candidates = []
    for name, last_epoch in expected.items():
        summary = json.loads((root / 'results' / name / 'selection.json').read_text())
        if max(row['epochs'] for row in summary['results']) != last_epoch:
            raise RuntimeError(f'{name} has not finished its planned epochs')
        for row in summary['results']:
            details_path = Path('results') / name / f'e{row["epochs"]}_details.json'
            details = json.loads((root / details_path).read_text())
            candidates.append(dict(**row, config=details['config'], seed=details['seed'],
                                   details=str(details_path), experiment=name))
    selected = max(candidates, key=lambda row: (
        row['metrics']['NDCG@10'], row['metrics']['Recall@10'], -row['epochs']))
    # A same-epoch default run isolates the single tokenizer parameter; otherwise
    # use a shorter run with the identical model and compare only epoch count.
    if selected['experiment'] in ('entries32', 'levels3'):
        changed = 'entries' if selected['experiment'] == 'entries32' else 'levels'
        counterpart = next(row for row in candidates
                           if row['experiment'] == 'epochs' and row['epochs'] == selected['epochs'])
    else:
        changed = 'epochs'
        comparison_epoch = 20 if selected['epochs'] == 40 else 40
        counterpart = next(row for row in candidates
                           if row['experiment'] == 'epochs' and row['epochs'] == comparison_epoch)
    weights = root / 'artifacts' / 'tiger.pt'
    shutil.copyfile(root / selected['checkpoint'], weights)
    manifest = dict(selection_time_utc=datetime.now(timezone.utc).isoformat(),
                    criterion='max val NDCG@10, then Recall@10, then fewer epochs',
                    test_used_for_selection=False, selected=selected, counterpart=counterpart,
                    changed_parameter=changed, candidates=candidates,
                    weights='artifacts/tiger.pt', weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    write_json(root / 'results' / 'final_selection.json', manifest)
    write_json(root / 'configs' / 'selected.json', selected['config'])
    print(json.dumps({key: manifest[key] for key in ('criterion', 'changed_parameter', 'weights_sha256')}, indent=2))
    print(json.dumps(selected, indent=2))


if __name__ == '__main__':
    main()

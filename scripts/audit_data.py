"""Audit existing candidate lists without altering the framework's supplied data."""
import ast
import json
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
report = {}
for ds in ['Grocery_and_Gourmet_Food', 'MovieLens_1M']:
    frames = {p: pd.read_csv(ROOT / 'ReChorus/data' / ds / (p + '.csv'), sep='\t') for p in ['train', 'dev', 'test']}
    clicked = pd.concat(frames.values()).groupby('user_id').item_id.apply(set).to_dict()
    checks = {}
    trainpairs = set(zip(frames['train'].user_id, frames['train'].item_id))
    for phase in ['dev', 'test']:
        lengths = set()
        invalid = duplicate = overlap = 0
        for row in frames[phase].itertuples():
            neg = ast.literal_eval(row.neg_items)
            lengths.add(len(neg))
            invalid += bool(set(neg) & clicked[row.user_id])
            duplicate += len(neg) != len(set(neg))
            overlap += (row.user_id, row.item_id) in trainpairs
        checks[phase] = {'negative_counts': sorted(lengths), 'false_neg_rows': invalid,
                         'duplicate_neg_rows': duplicate, 'target_in_train': overlap}
        assert invalid == overlap == 0
    checks['train_duplicate_pairs'] = len(frames['train']) - len(trainpairs)
    report[ds] = checks
(ROOT / 'results/data_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))

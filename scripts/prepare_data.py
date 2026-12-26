"""Framework datasets; ML-1M follows the 2022 ReChorus paper's all-rating LOO protocol."""
from pathlib import Path
import hashlib
import json
import urllib.request
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def main():
    (ROOT / 'results').mkdir(exist_ok=True)
    raw = ROOT / 'references/ml-1m.zip'
    raw.parent.mkdir(exist_ok=True)
    if not raw.exists():
        urllib.request.urlretrieve('https://files.grouplens.org/datasets/movielens/ml-1m.zip', raw)
    with zipfile.ZipFile(raw) as archive:
        with archive.open('ml-1m/ratings.dat') as f:
            df = pd.read_csv(f, sep='::', engine='python', names=['user_id', 'item_id', 'rating', 'time'])
        terms = archive.read('ml-1m/README')
    # All ratings become implicit interactions, matching the supplied 2022 paper.
    ids = sorted(df.item_id.unique())
    mapping = {int(x): i + 1 for i, x in enumerate(ids)}
    df['item_id'] = df.item_id.map(mapping)
    df = df.sort_values(['user_id', 'time', 'item_id'], kind='stable').reset_index(drop=True)
    reverse_pos = df.groupby('user_id').cumcount(ascending=False)
    parts = {'train': df[reverse_pos >= 2].copy(), 'dev': df[reverse_pos == 1].copy(), 'test': df[reverse_pos == 0].copy()}
    clicked = df.groupby('user_id').item_id.apply(set).to_dict()
    universe = np.arange(1, len(ids) + 1)
    path = ROOT / 'ReChorus/data/MovieLens_1M'
    path.mkdir(exist_ok=True)
    (path / 'README.GroupLens.txt').write_bytes(terms)
    for phase, part in parts.items():
        cols = ['user_id', 'item_id', 'time']
        if phase != 'train':
            rng = np.random.default_rng(2026 if phase == 'dev' else 2027)
            part['neg_items'] = [rng.choice(np.setdiff1d(universe, list(clicked[u])), 99, replace=False).tolist() for u in part.user_id]
            cols.append('neg_items')
        part[cols].to_csv(path / (phase + '.csv'), sep='\t', index=False)
    (path / 'item_id_mapping.json').write_text(json.dumps(mapping), encoding='utf-8')
    stats = {}
    for dataset in ['Grocery_and_Gourmet_Food', 'MovieLens_1M']:
        folder = ROOT / 'ReChorus/data' / dataset
        frames = {p: pd.read_csv(folder / (p + '.csv'), sep='\t') for p in ['train', 'dev', 'test']}
        all_df = pd.concat(frames.values())
        stats[dataset] = {'users': int(all_df.user_id.nunique()), 'items': int(all_df.item_id.nunique()),
                          'split_sizes': {p: len(f) for p, f in frames.items()},
                          'density': len(all_df) / (all_df.user_id.nunique() * all_df.item_id.nunique()),
                          'sha256': {p: hashlib.sha256((folder / (p + '.csv')).read_bytes()).hexdigest() for p in frames}}
    (ROOT / 'results/data_manifest.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    print(json.dumps(stats, indent=2))

if __name__ == '__main__':
    main()

"""Secondary all-item test ranking, excluding train+dev positives and padding.

Separate protocol from the primary framework candidate-slot evaluation.
No full-ranking results are used for hyperparameter/model selection.
"""
import argparse
import importlib
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ReChorus/src'))
from helpers.BaseReader import BaseReader
from utils import utils

torch.set_num_threads(4)
results = []
for dataset in ['Grocery_and_Gourmet_Food', 'MovieLens_1M']:
    for name in ['BPRMF', 'LightGCN', 'LightGCL']:
        folder = ROOT / 'results' / f'{dataset}__{name}__s2026__main'
        if not (folder / 'metrics.json').exists():
            print('Not completed yet:', folder.name, flush=True)
            continue
        checkpoint_hash = hashlib.sha256((folder / 'best.pt').read_bytes()).hexdigest()
        cache_file = folder / 'full_evaluation.json'
        if cache_file.exists():
            cache = json.loads(cache_file.read_text())
            if cache['checkpoint_sha256'] == checkpoint_hash:
                results.append(cache['metrics'])
                print('Cached:', cache['metrics'], flush=True)
                continue
        args = argparse.Namespace(**json.loads((folder / 'config.json').read_text()))
        args.path, args.device = str(ROOT / 'ReChorus/data'), torch.device('cpu')
        utils.init_seed(args.random_seed)
        corpus = BaseReader(args)
        cls = getattr(importlib.import_module('models.general.' + name), name)
        model = cls(args, corpus)
        model.load_state_dict(torch.load(folder / 'best.pt', map_location='cpu', weights_only=True))
        model.eval()
        with torch.no_grad():
            if name == 'LightGCL':
                u, i = model.encode(False)[:2]
            elif name == 'LightGCN':
                e = torch.cat([model.encoder.embedding_dict['user_emb'], model.encoder.embedding_dict['item_emb']])
                layers = [e]
                for _ in model.encoder.layers:
                    e = torch.sparse.mm(model.encoder.sparse_norm_csr, e)
                    layers.append(e)
                e = torch.stack(layers).mean(0)
                u, i = e[:corpus.n_users], e[corpus.n_users:]
            else:
                u, i = model.u_embeddings.weight, model.i_embeddings.weight
            test = corpus.data_df['test']
            dev = corpus.data_df['dev'].groupby('user_id').item_id.apply(set).to_dict()
            ranks = []
            for start in range(0, len(test), 256):
                batch = test.iloc[start:start + 256]
                us, targets = batch.user_id.to_numpy(), batch.item_id.to_numpy()
                scores = u[us] @ i.T
                target_scores = scores[torch.arange(len(us)), torch.tensor(targets)].clone()
                scores[:, 0] = -torch.inf
                for row, uid in enumerate(us):
                    mask = corpus.train_clicked_set[uid] | dev.get(uid, set())
                    scores[row, list(mask)] = -torch.inf
                rank = (scores >= target_scores[:, None]).sum(1)
                ranks.extend(rank.tolist())
            ranks = np.array(ranks)
            np.savez_compressed(folder / 'full_test_ranks.npz', users=test.user_id.to_numpy(), ranks=ranks)
            record = {'dataset': dataset, 'model': name}
            for k in [5, 10, 20]:
                record[f'HR@{k}'] = float((ranks <= k).mean())
                record[f'NDCG@{k}'] = float(((ranks <= k) / np.log2(ranks + 1)).mean())
            results.append(record)
            cache_file.write_text(json.dumps({'checkpoint_sha256': checkpoint_hash, 'metrics': record}, indent=2), encoding='utf-8')
            print(record, flush=True)
(ROOT / 'results/full_ranking.json').write_text(json.dumps(results, indent=2), encoding='utf-8')

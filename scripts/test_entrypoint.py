"""Exercise ReChorus's original CLI on a tiny synthetic fixture (not an experiment)."""
from pathlib import Path
import subprocess
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
folder = ROOT / 'tmp/cli_smoke/Tiny'
folder.mkdir(parents=True, exist_ok=True)
pd.DataFrame([[u, (u + j) % 10 + 1, j] for u in range(1, 7) for j in [0, 1]],
             columns=['user_id', 'item_id', 'time']).to_csv(folder / 'train.csv', sep='\t', index=False)
for phase, j in [('dev', 2), ('test', 3)]:
    rows = []
    for u in range(1, 7):
        clicked = {(u + z) % 10 + 1 for z in range(4)}
        rows.append([u, (u + j) % 10 + 1, j, [i for i in range(1, 11) if i not in clicked][:3]])
    pd.DataFrame(rows, columns=['user_id', 'item_id', 'time', 'neg_items']).to_csv(folder / (phase + '.csv'), sep='\t', index=False)
cmd = [sys.executable, str(ROOT / 'ReChorus/src/main.py'), '--model_name', 'LightGCL',
       '--path', str(folder.parent), '--dataset', 'Tiny', '--epoch', '1', '--emb_size', '4',
       '--svd_rank', '2', '--batch_size', '4', '--num_workers', '0', '--buffer', '0',
       '--regenerate', '1', '--save_final_results', '0', '--topk', '1,3', '--main_metric', 'NDCG@3',
       '--model_path', str(folder.parent / 'best.pt'), '--log_file', str(folder.parent / 'smoke.log')]
subprocess.run(cmd, cwd=ROOT, check=True)
print('PASS: original ReChorus CLI, model discovery, training, checkpoint loading and evaluation')

"""Sequential reproducible suite. Completed runs are skipped by default."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
jobs = []
for dataset in ['Grocery_and_Gourmet_Food', 'MovieLens_1M']:
    for model in ['BPRMF', 'LightGCN', 'LightGCL']:
        jobs.append(['--dataset', dataset, '--model', model])
for weight, rank, tag in [('0', '5', 'no_cl'), ('0.05', '5', 'cl005'), ('0.2', '1', 'rank1'), ('0.2', '10', 'rank10')]:
    jobs.append(['--model', 'LightGCL', '--cl_weight', weight, '--rank', rank, '--tag', tag])
for job in jobs:
    print('RUN', ' '.join(job), flush=True)
    subprocess.run([sys.executable, str(ROOT / 'scripts/run_experiments.py'), *job], cwd=ROOT, check=True)
print('ALL EXPERIMENTS COMPLETE', flush=True)

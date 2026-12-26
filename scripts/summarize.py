"""Build tables and figures only from recorded, completed runs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'report/figures'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 180})
records = []
for path in sorted((ROOT / 'results').glob('*/metrics.json')):
    obj = json.loads(path.read_text())
    if obj['tag'] == 'pilot':
        continue
    records.append({**{k: obj[k] for k in ['dataset', 'model', 'seed', 'tag', 'epochs_run', 'best_epoch', 'seconds']},
                    **obj['test'], 'dev_NDCG@20': obj['dev']['NDCG@20']})
df = pd.DataFrame(records)
df.to_csv(ROOT / 'results/summary.csv', index=False)
main = df[df.tag == 'main']
if len(main) != 6:
    raise RuntimeError(f'Expected six completed primary runs, got {len(main)}')
datasets = ['Grocery_and_Gourmet_Food', 'MovieLens_1M']
models = ['BPRMF', 'LightGCN', 'LightGCL']
colors = ['#8D9DB6', '#4278A4', '#D67D45']
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
for ax, ds, title in zip(axes, datasets, ['Amazon Grocery', 'MovieLens-1M']):
    sub = main[main.dataset == ds].set_index('model').loc[models]
    x = np.arange(3)
    ax.bar(x - .18, sub['HR@20'], .36, color='#4278A4', label='HR@20')
    ax.bar(x + .18, sub['NDCG@20'], .36, color='#D67D45', label='NDCG@20')
    ax.set_xticks(x, models)
    ax.set_title(title)
    ax.set_ylim(0, min(1, max(sub['HR@20']) * 1.2))
    ax.legend(frameon=False)
    ax.grid(axis='y', alpha=.18)
fig.tight_layout()
fig.savefig(OUT / 'comparison.png')
plt.close(fig)
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
for ax, ds, title in zip(axes, datasets, ['Amazon Grocery', 'MovieLens-1M']):
    for name, color in zip(models, colors):
        folder = ROOT / 'results' / f'{ds}__{name}__s2026__main'
        history = json.loads((folder / 'history.json').read_text())
        # Epoch numbers are reconstructed from record order (BaseRunner starts at 1).
        ax.plot(np.arange(1, len(history) + 1), [h['dev']['NDCG@20'] for h in history], label=name, color=color)
    ax.set_title(title)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation NDCG@20')
    ax.legend(frameon=False)
    ax.grid(alpha=.18)
fig.tight_layout()
fig.savefig(OUT / 'learning_curves.png')
plt.close(fig)
ab = df[(df.dataset == datasets[0]) & (df.model == 'LightGCL')].set_index('tag')
tags = ['no_cl', 'cl005', 'main', 'rank1', 'rank10']
if all(t in ab.index for t in tags):
    fig, ax = plt.subplots(figsize=(9.4, 3.2))
    sub = ab.loc[tags]
    bars = ax.bar(np.arange(5), sub['NDCG@20'], color=['#8D9DB6', '#4278A4', '#D67D45', '#4278A4', '#4278A4'])
    ax.set_xticks(np.arange(5), ['No CL', 'Weight=.05', 'Weight=.2, q=5', 'q=1', 'q=10'])
    ax.set_ylabel('Test NDCG@20')
    ax.set_ylim(0, max(sub['NDCG@20']) * 1.17)
    ax.bar_label(bars, fmt='%.4f', padding=3)
    ax.grid(axis='y', alpha=.18)
    fig.tight_layout()
    fig.savefig(OUT / 'ablation.png')
    plt.close(fig)
# Descriptive paired user bootstrap: uncertainty conditional on the fitted models.
intervals = []
rng = np.random.default_rng(2026)
for ds in datasets:
    ranks = {}
    for m in models:
        x = np.load(ROOT / 'results' / f'{ds}__{m}__s2026__main/test_ranks.npz')
        ranks[m] = x['ranks']
    for base in ['BPRMF', 'LightGCN']:
        r, b = ranks['LightGCL'], ranks[base]
        delta = (r <= 20) / np.log2(r + 1) - (b <= 20) / np.log2(b + 1)
        boot = np.array([rng.choice(delta, size=len(delta), replace=True).mean() for _ in range(1000)])
        intervals.append({'dataset': ds, 'comparison': 'LightGCL-' + base, 'mean_delta': float(delta.mean()),
                          'low95': float(np.quantile(boot, .025)), 'high95': float(np.quantile(boot, .975)),
                          'scope': 'test-user bootstrap conditional on a single seed; not training-seed uncertainty'})
(ROOT / 'results/paired_bootstrap.json').write_text(json.dumps(intervals, indent=2), encoding='utf-8')
print(df.to_string(index=False))

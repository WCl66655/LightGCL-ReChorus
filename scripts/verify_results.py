"""Cross-check all delivered metrics against saved per-user ranks."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
checks = []
for p in (ROOT / 'results').glob('*/metrics.json'):
    r = json.loads(p.read_text())
    if r['tag'] == 'pilot':
        continue
    ranks = np.load(p.parent / 'test_ranks.npz')['ranks']
    assert (ranks >= 1).all() and (ranks <= 100).all()
    for k in [5, 10, 20]:
        assert abs(float((ranks <= k).mean()) - r['test'][f'HR@{k}']) < 1e-12
        assert abs(float(((ranks <= k) / np.log2(ranks + 1)).mean()) - r['test'][f'NDCG@{k}']) < 1e-12
    h = json.loads((p.parent / 'history.json').read_text())
    assert len(h) == r['epochs_run']
    assert [x['epoch'] for x in h] == list(range(1, len(h) + 1))
    assert all(np.isfinite(x['loss']) for x in h)
    assert (p.parent / 'best.pt').exists()
    checks.append(p.parent.name)
assert len(checks) == 10, f'Expected 6 primary + 4 ablation runs; got {len(checks)}'
full_results = json.loads((ROOT / 'results/full_ranking.json').read_text())
assert len(full_results) == 6
for r in full_results:
    folder = ROOT / 'results' / f"{r['dataset']}__{r['model']}__s2026__main"
    ranks = np.load(folder / 'full_test_ranks.npz')['ranks']
    for k in [5, 10, 20]:
        assert abs(float((ranks <= k).mean()) - r[f'HR@{k}']) < 1e-12
        assert abs(float(((ranks <= k) / np.log2(ranks + 1)).mean()) - r[f'NDCG@{k}']) < 1e-12
result = {'verified_runs': checks, 'metric_recomputation': 'PASS', 'finite_training': 'PASS',
          'full_ranking_recomputation': 'PASS'}
(ROOT / 'results/verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result, indent=2))

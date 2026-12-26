"""Mathematical and integration checks; no synthetic metrics enter the report."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ReChorus/src'))
from models.general.LightGCL import LightGCL
from helpers.BaseRunner import BaseRunner
from utils.sparse_graph import spmm

torch.set_num_threads(2)
torch.manual_seed(7)
args = LightGCL.parse_model_args(argparse.ArgumentParser()).parse_args([])
args.device, args.emb_size, args.svd_rank = torch.device('cpu'), 4, 2
args.random_seed = 7
corpus = SimpleNamespace(n_users=4, n_items=5, train_clicked_set={1: {1, 2}, 2: {2, 3}, 3: {4}})
model = LightGCL(args, corpus)
eu, ei, gu, gi = model.encode(True)
a = model.adj.to_dense()
ahat = model.us @ model.vt
ue, ie = model.E_u_0, model.E_i_0
ul, il, ug, ig = [ue], [ie], [ue], [ie]
for _ in range(args.n_layers):
    ug.append(ahat @ ie)
    ig.append(ahat.T @ ue)
    ue, ie = a @ ie, a.T @ ue
    ul.append(ue)
    il.append(ie)
for actual, expected in zip([eu, ei, gu, gi], [sum(ul), sum(il), sum(ug), sum(ig)]):
    torch.testing.assert_close(actual, expected)
ids = torch.tensor([1, 1, 2, 3])
actual = model._contrast(gu, eu, ids)
expected = (torch.logsumexp(gu[ids] @ eu[1:].T / args.temperature, 1)
            - ((gu[ids] * eu[ids]).sum(1) / args.temperature).clamp(-5, 5)).mean()
torch.testing.assert_close(actual, expected)
grad_actual = torch.autograd.grad(actual, model.E_u_0, retain_graph=True)[0]
grad_expected = torch.autograd.grad(expected, model.E_u_0, retain_graph=True)[0]
torch.testing.assert_close(grad_actual, grad_expected)
feed = {'user_id': torch.tensor([1, 2]), 'item_id': torch.tensor([[1, 3], [3, 4]]), 'batch_size': 2}
out = model(feed)
loss = model.loss(out)
loss.backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
# ReChorus shuffles candidates and restores scores before calling loss.
permuted = dict(feed, item_id=feed['item_id'].flip(1))
out2 = model(permuted)
torch.testing.assert_close(out['cl'], out2['cl'])
torch.testing.assert_close(out['prediction'], out2['prediction'].flip(1))
model.eval()
with torch.no_grad():
    before = model(feed)['prediction'].clone()
model.train()
with torch.no_grad():
    model.E_u_0.add_(0.1)
model.eval()
with torch.no_grad():
    after = model(feed)['prediction']
assert not torch.allclose(before, after)
assert not model.adj.indices().eq(0).any(), 'Padding node must not have graph edges'
result = BaseRunner.evaluate_method(np.array([[3., 2., 1.], [2., 3., 1.]]), [1, 2], ['HR', 'NDCG'])
assert result['HR@1'] == 0.5 and result['HR@2'] == 1
assert abs(result['NDCG@2'] - (1 + 1 / np.log2(3)) / 2) < 1e-12
xx = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
aa = model.adj.double()
assert torch.autograd.gradcheck(lambda x: spmm(aa.to_sparse_csr(), aa.T.coalesce().to_sparse_csr(), x), (xx,))
print('PASS: dense/factorized propagation; duplicate-anchor loss and gradients; finite backward; candidate shuffle; eval cache; padding; ranking metrics')

"""Optional direct check against the downloaded official implementation.

Requires reference-LightGCL/ at the pinned commit. Its code is not bundled in
the submission; clone https://github.com/HKUDS/LightGCL before running this check.
"""
import argparse
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ReChorus/src'))
from models.general.LightGCL import LightGCL
torch.set_num_threads(2)
torch.manual_seed(7)
args = LightGCL.parse_model_args(argparse.ArgumentParser()).parse_args([])
args.device, args.emb_size, args.svd_rank = torch.device('cpu'), 4, 2
args.random_seed = 7
corpus = SimpleNamespace(n_users=4, n_items=5, train_clicked_set={1:{1,2}, 2:{2,3}, 3:{4}})
ours = LightGCL(args, corpus)

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

saved_utils = sys.modules['utils']
try:
    sys.modules['utils'] = load('author_utils', ROOT / 'reference-LightGCL/utils.py')
    author_module = load('author_model', ROOT / 'reference-LightGCL/model.py')
finally:
    sys.modules['utils'] = saved_utils
adj = ours.adj.to_dense()[1:,1:].to_sparse().coalesce()
ref = author_module.LightGCL(3, 4, 4, ours.us[1:], ours.vs[1:], ours.ut[:,1:], ours.vt[:,1:],
                            None, adj, 2, .2, .2, 1e-7, 0, 4, 'cpu')
with torch.no_grad():
    ref.E_u_0.copy_(ours.E_u_0[1:])
    ref.E_i_0.copy_(ours.E_i_0[1:])
uids = torch.tensor([1,1,2,3])
pos = torch.tensor([1,2,3,4])
neg = torch.tensor([3,4,1,2])
feed = {'user_id':uids, 'item_id':torch.stack([pos,neg],1), 'batch_size':4}
loss_ours = ours.loss(ours(feed))
loss_ref = ref(uids-1, torch.cat([pos,neg])-1, pos-1, neg-1)[0]
torch.testing.assert_close(loss_ours, loss_ref, rtol=2e-5, atol=2e-6)
loss_ours.backward()
loss_ref.backward()
torch.testing.assert_close(ours.E_u_0.grad[1:], ref.E_u_0.grad, rtol=2e-5, atol=2e-6)
torch.testing.assert_close(ours.E_i_0.grad[1:], ref.E_i_0.grad, rtol=2e-5, atol=2e-6)
print(f'PASS: official-code total loss and all embedding gradients; ours={loss_ours.item():.8f}, author={loss_ref.item():.8f}')

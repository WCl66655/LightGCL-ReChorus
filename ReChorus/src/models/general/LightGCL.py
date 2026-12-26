"""LightGCL (ICLR 2023), ported to ReChorus GeneralModel.

Reference: https://github.com/HKUDS/LightGCL (5590453).
The SVD branch consumes the previous LOCAL layer, as in the author code.
No embedding normalization; sum aggregation; all-node contrastive negatives.
"""
import torch
from torch import nn
from torch.nn import functional as F
from models.BaseModel import GeneralModel
from utils.sparse_graph import spmm


class LightGCL(GeneralModel):
    reader, runner = 'BaseReader', 'BaseRunner'
    extra_log_args = ['emb_size', 'n_layers', 'svd_rank', 'cl_weight', 'temperature']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64)
        parser.add_argument('--n_layers', type=int, default=2)
        parser.add_argument('--svd_rank', type=int, default=5)
        parser.add_argument('--cl_weight', type=float, default=0.2)
        parser.add_argument('--temperature', type=float, default=0.2)
        parser.add_argument('--reg_weight', type=float, default=1e-7)
        parser.add_argument('--cl_chunk', type=int, default=256)
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.n_layers = args.n_layers
        self.cl_weight, self.temperature = args.cl_weight, args.temperature
        self.reg_weight, self.cl_chunk = args.reg_weight, args.cl_chunk
        if self.temperature <= 0 or self.cl_chunk < 1 or not 0 <= self.dropout < 1:
            raise ValueError('Invalid temperature, cl_chunk or dropout')
        self.E_u_0 = nn.Parameter(torch.empty(self.user_num, args.emb_size))
        self.E_i_0 = nn.Parameter(torch.empty(self.item_num, args.emb_size))
        nn.init.xavier_uniform_(self.E_u_0)
        nn.init.xavier_uniform_(self.E_i_0)
        pairs = [(u, i) for u, items in corpus.train_clicked_set.items() for i in sorted(items)]
        indices = torch.tensor(pairs, dtype=torch.long).T
        du = torch.bincount(indices[0], minlength=self.user_num).float()
        di = torch.bincount(indices[1], minlength=self.item_num).float()
        values = (du[indices[0]] * di[indices[1]]).rsqrt()
        adj = torch.sparse_coo_tensor(indices, values, (self.user_num, self.item_num)).coalesce()
        self.register_buffer('adj', adj, persistent=False)
        self.register_buffer('adj_t', adj.T.coalesce(), persistent=False)
        self.register_buffer('adj_csr', adj.to_sparse_csr(), persistent=False)
        self.register_buffer('adj_t_csr', adj.T.coalesce().to_sparse_csr(), persistent=False)
        q = min(args.svd_rank, self.user_num - 1, self.item_num - 1)
        if q < 1:
            raise ValueError('svd_rank must be positive')
        # Preserve the training RNG stream: rank ablations use identical initial embeddings.
        with torch.random.fork_rng():
            torch.manual_seed(getattr(args, 'random_seed', 0))
            u, s, v = torch.svd_lowrank(adj, q=q, niter=2)
        self.register_buffer('us', u * s)
        self.register_buffer('vs', v * s)
        self.register_buffer('ut', u.T)
        self.register_buffer('vt', v.T)
        self._eval_embeddings = None

    def train(self, mode=True):
        self._eval_embeddings = None
        return super().train(mode)

    def load_state_dict(self, *args, **kwargs):
        self._eval_embeddings = None
        return super().load_state_dict(*args, **kwargs)

    def _drop_adj(self, adj):
        if not self.training or self.dropout == 0:
            return adj
        val = F.dropout(adj.values(), p=self.dropout, training=True)
        return torch.sparse_coo_tensor(adj.indices(), val, adj.shape).coalesce()

    def encode(self, contrastive=False):
        eu, ei = self.E_u_0, self.E_i_0
        users, items, gu, gi = [eu], [ei], [eu], [ei]
        for _ in range(self.n_layers):
            if contrastive:
                gu.append(self.us @ (self.vt @ ei))
                gi.append(self.vs @ (self.ut @ eu))
            if not self.training or self.dropout == 0:
                eu, ei = spmm(self.adj_csr, self.adj_t_csr, ei), spmm(self.adj_t_csr, self.adj_csr, eu)
            else:
                eu, ei = torch.sparse.mm(self._drop_adj(self.adj), ei), torch.sparse.mm(self._drop_adj(self.adj_t), eu)
            users.append(eu)
            items.append(ei)
        return sum(users), sum(items), sum(gu), sum(gi)

    def forward(self, feed_dict):
        contrastive = self.training and self.cl_weight != 0
        if not self.training:
            if self._eval_embeddings is None:
                with torch.no_grad():
                    self._eval_embeddings = self.encode(False)[:2]
            eu, ei = self._eval_embeddings
        else:
            eu, ei, gu, gi = self.encode(contrastive)
        users, items = feed_dict['user_id'], feed_dict['item_id']
        out = {'prediction': (eu[users, None] * ei[items]).sum(-1)}
        if contrastive:
            # Both positive and negative items are anchors; insensitive to Runner's shuffle.
            out['cl'] = self._contrast(gu, eu, users) + self._contrast(gi, ei, items.reshape(-1))
        return out

    def _contrast(self, global_view, local_view, ids):
        # Exact duplicate-anchor weighting; chunking changes memory use, not the objective.
        unique, counts = torch.unique(ids, return_counts=True)
        total = local_view.new_zeros(())
        for start in range(0, len(unique), self.cl_chunk):
            idx = unique[start:start + self.cl_chunk]
            logits = global_view[idx] @ local_view[1:].T / self.temperature
            positive = ((global_view[idx] * local_view[idx]).sum(-1) / self.temperature).clamp(-5, 5)
            loss = torch.logsumexp(logits, dim=1) - positive
            total = total + (loss * counts[start:start + self.cl_chunk]).sum()
        return total / ids.numel()

    def loss(self, out_dict):
        scores = out_dict['prediction']
        rank_loss = F.softplus(scores[:, 1:] - scores[:, :1]).mean()
        reg = self.E_u_0[1:].square().sum() + self.E_i_0[1:].square().sum()
        return rank_loss + self.cl_weight * out_dict.get('cl', 0) + self.reg_weight * reg

"""Exact sparse-dense multiplication with a precomputed transpose.

Only the dense embeddings require gradients. On CPU, caching CSR(A.T) avoids
rebuilding/sorting the sparse transpose on every backward pass.
"""
import torch


class _SpMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, adjacency, transpose, embeddings):
        ctx.save_for_backward(transpose)
        return torch.sparse.mm(adjacency, embeddings)

    @staticmethod
    def backward(ctx, grad_output):
        (transpose,) = ctx.saved_tensors
        return None, None, torch.sparse.mm(transpose, grad_output.contiguous())


def spmm(adjacency, transpose, embeddings):
    return _SpMM.apply(adjacency, transpose, embeddings)

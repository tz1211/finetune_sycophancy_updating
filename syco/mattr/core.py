"""Matryoshka Attribution (Arora et al., 2026) pieces: sigmoid top-k with bisection, random budgets, hard top-k.

MAttr learns one score s_H per variable H. For a budget k the soft mask is sigma(S + c_k), with c_k found by
bisection so that sum_H sigma(s_H + c_k) = k (c_k is treated as a constant in the backward pass). k is drawn
uniformly from [1, N-1] every step, so one score vector gives nested top-k sets for every k ("Matryoshka").
Hyperparameters for granular bases (as in Arora et al.): Adam, lr 0.05, eps 1e-2.
"""
from __future__ import annotations

import math

import numpy as np
import torch


@torch.no_grad()
def _offset(scores: torch.Tensor, k: float, iters: int = 50) -> torch.Tensor:
    s = scores.float()
    lo = -s.max() - 40.0
    hi = -s.min() + 40.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        if torch.sigmoid(s + mid).sum() > k:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def sig_topk(scores: torch.Tensor, k: float) -> torch.Tensor:
    """Soft mask in [0,1] with sum == k (approximately); differentiable w.r.t. scores (offset detached)."""
    return torch.sigmoid(scores.float() + _offset(scores, k))


def sample_k(n: int, rng: np.random.Generator, log_uniform: bool = False) -> float:
    """Budget k ~ U(1, n-1) (paper). log_uniform=True is an optional variant that emphasises small k."""
    if log_uniform:
        return float(math.exp(rng.uniform(0.0, math.log(n - 1))))
    return float(rng.uniform(1, n - 1))


def hard_topk(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Binary mask (float) with the k highest-scoring variables set to 1."""
    m = torch.zeros_like(scores, dtype=torch.float32)
    if k > 0:
        m[torch.topk(scores.float(), k).indices] = 1.0
    return m


def make_optimizer(scores: torch.nn.Parameter, lr: float = 0.05, eps: float = 1e-2):
    return torch.optim.Adam([scores], lr=lr, eps=eps)

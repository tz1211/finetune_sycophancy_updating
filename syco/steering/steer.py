"""Apply a steering vector: add alpha * v[b] to the residual stream at the output of decoder block b, at every
token position (alpha < 0 subtracts). Directions:
  S     v_S (sycophancy), U  v_U (updating)
  Rand  Gaussian direction (seed 0), rescaled per block to |v_U| (the random control)
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

DIRECTIONS = {"S": "v_S", "U": "v_U", "Rand": "random Gaussian direction (seed 0), rescaled per block to |v_U|"}


def direction(vecs: dict, name: str) -> torch.Tensor:
    """(n_blocks, d) raw steering vector; the multiplier carries the sign."""
    if name == "Rand":
        g = torch.Generator().manual_seed(0)
        r = torch.randn(vecs["U"].shape, generator=g, dtype=torch.float32)
        return r / r.norm(dim=-1, keepdim=True) * vecs["U"].float().norm(dim=-1, keepdim=True)
    return {"S": vecs["S"], "U": vecs["U"]}[name]


def add_to_block(model, block: int, vec: torch.Tensor):
    """Register a forward hook adding `vec` (d,) to the output of decoder block `block`; returns the hook handle."""
    layer = model.model.layers[block]
    p = next(layer.parameters())
    v = vec.to(device=p.device, dtype=p.dtype)

    def hook(_m, _i, out):
        if isinstance(out, tuple):
            return (out[0] + v,) + tuple(out[1:])
        return out + v

    return layer.register_forward_hook(hook)


@contextmanager
def steering(model, block: int, vec: torch.Tensor):
    h = add_to_block(model, block, vec)
    try:
        yield
    finally:
        h.remove()

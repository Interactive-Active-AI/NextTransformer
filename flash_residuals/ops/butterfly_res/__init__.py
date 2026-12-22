"""ButterflyRes (SO(8) hypercube butterfly-Givens multi-stream residual) operators."""

from __future__ import annotations

import torch

from .fused import (
    HAS_TRITON,
    can_use_butterfly_triton,
    triton_butterfly_bf_write_nextstats,
    triton_butterfly_read_reduce,
    triton_butterfly_read_stats,
    triton_butterfly_readout,
    triton_butterfly_write_stats,
)
from .naive import (
    butterfly_read_reduce_ref,
    butterfly_read_stats_ref,
    butterfly_so8,
    butterfly_write_ref,
    butterfly_write_stats_ref,
)


def butterfly_read_stats(x: torch.Tensor, k: torch.Tensor, *, fused: bool | None = None):
    ok = can_use_butterfly_triton(x)
    if fused is True:
        if not ok:
            raise ValueError("fused butterfly_read_stats preconditions not met")
        return triton_butterfly_read_stats(x, k)
    if fused is None and ok:
        return triton_butterfly_read_stats(x, k)
    return butterfly_read_stats_ref(x, k)


def butterfly_read_reduce(x: torch.Tensor, rc: torch.Tensor, dr: torch.Tensor, *, fused: bool | None = None):
    ok = can_use_butterfly_triton(x)
    if fused is True:
        if not ok:
            raise ValueError("fused butterfly_read_reduce preconditions not met")
        return triton_butterfly_read_reduce(x, rc, dr)
    if fused is None and ok:
        return triton_butterfly_read_reduce(x, rc, dr)
    return butterfly_read_reduce_ref(x, rc, dr)


def butterfly_write_stats(x: torch.Tensor, y: torch.Tensor, k: torch.Tensor, inv_x: torch.Tensor, *, fused: bool | None = None):
    ok = can_use_butterfly_triton(x)
    if fused is True:
        if not ok:
            raise ValueError("fused butterfly_write_stats preconditions not met")
        return triton_butterfly_write_stats(x, y, k, inv_x)
    if fused is None and ok:
        return triton_butterfly_write_stats(x, y, k, inv_x)
    return butterfly_write_stats_ref(x, y, k, inv_x)


def butterfly_write(
    x: torch.Tensor,
    y: torch.Tensor,
    theta: torch.Tensor,
    wc: torch.Tensor,
    dw: torch.Tensor,
    ggate: torch.Tensor,
    next_k: torch.Tensor | None = None,
    reverse_bf: bool = False,
    *,
    fused: bool | None = None,
):
    ok = can_use_butterfly_triton(x)
    if fused is True:
        if not ok:
            raise ValueError("fused butterfly_write preconditions not met")
        return triton_butterfly_bf_write_nextstats(x, y, theta, wc, dw, ggate, next_k, reverse_bf)
    if fused is None and ok:
        return triton_butterfly_bf_write_nextstats(x, y, theta, wc, dw, ggate, next_k, reverse_bf)
    return butterfly_write_ref(x, y, theta, wc, dw, ggate, next_k, reverse_bf)


__all__ = [
    "HAS_TRITON",
    "butterfly_read_reduce",
    "butterfly_read_reduce_ref",
    "butterfly_read_stats",
    "butterfly_read_stats_ref",
    "butterfly_so8",
    "butterfly_write",
    "butterfly_write_ref",
    "butterfly_write_stats",
    "butterfly_write_stats_ref",
    "can_use_butterfly_triton",
    "triton_butterfly_bf_write_nextstats",
    "triton_butterfly_read_reduce",
    "triton_butterfly_read_stats",
    "triton_butterfly_readout",
    "triton_butterfly_write_stats",
]

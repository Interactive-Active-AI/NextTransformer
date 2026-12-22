"""xHC (16-stream read, 4-stream active sparse write) operators."""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import HAS_TRITON
from .naive import xhc_read_ref, xhc_sparse_write_ref

if HAS_TRITON:
    from .fused import (
        FastXhcSparseWrite,
        can_use_xhc_triton,
        xhc_read_fused,
        xhc_sparse_write_fused,
    )
else:
    FastXhcSparseWrite = xhc_read_fused = xhc_sparse_write_fused = None

    def can_use_xhc_triton(*args, **kwargs) -> bool:
        return False


def xhc_read(
    streams: torch.Tensor,
    active_idx: torch.Tensor,
    proj_pre: torch.Tensor,
    bias_pre: torch.Tensor,
    proj_local: torch.Tensor,
    bias_local: torch.Tensor,
    proj_post: torch.Tensor,
    bias_post: torch.Tensor,
    gates: torch.Tensor,
    *,
    conv_weight: torch.Tensor | None = None,
    conv_gate: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    fused: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ok = HAS_TRITON and can_use_xhc_triton(streams, active_idx)
    if fused is True:
        if not ok:
            raise ValueError("fused xhc_read preconditions not met")
        return xhc_read_fused(
            streams, active_idx, proj_pre, bias_pre, proj_local, bias_local, proj_post, bias_post, gates,
            conv_weight=conv_weight, conv_gate=conv_gate, norm_eps=norm_eps,
        )
    if fused is None and ok:
        return xhc_read_fused(
            streams, active_idx, proj_pre, bias_pre, proj_local, bias_local, proj_post, bias_post, gates,
            conv_weight=conv_weight, conv_gate=conv_gate, norm_eps=norm_eps,
        )
    return xhc_read_ref(
        streams, active_idx, proj_pre, bias_pre, proj_local, bias_local, proj_post, bias_post, gates,
        conv_weight=conv_weight, conv_gate=conv_gate, norm_eps=norm_eps,
    )


def xhc_sparse_write(
    streams: torch.Tensor,
    output: torch.Tensor,
    active_idx: torch.Tensor,
    h_local: torch.Tensor,
    h_post: torch.Tensor,
    *,
    fused: bool | None = None,
) -> torch.Tensor:
    ok = HAS_TRITON and can_use_xhc_triton(streams, active_idx) and output.is_cuda and output.dtype == torch.bfloat16
    if fused is True:
        if not ok:
            raise ValueError("fused xhc_sparse_write preconditions not met")
        return xhc_sparse_write_fused(streams, output, active_idx, h_local, h_post)
    if fused is None and ok:
        return xhc_sparse_write_fused(streams, output, active_idx, h_local, h_post)
    return xhc_sparse_write_ref(streams, output, active_idx, h_local, h_post)


__all__ = [
    "FastXhcSparseWrite",
    "can_use_xhc_triton",
    "xhc_read",
    "xhc_read_fused",
    "xhc_read_ref",
    "xhc_sparse_write",
    "xhc_sparse_write_fused",
    "xhc_sparse_write_ref",
]

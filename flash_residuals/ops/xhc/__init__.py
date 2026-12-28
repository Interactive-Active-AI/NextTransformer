"""xHC (16-stream read, 4-stream active sparse write) operators."""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import HAS_TRITON
from .naive import xhc_read_ref, xhc_sparse_write_ref

if HAS_TRITON:
    from .fused import (
        FastXhcSparseWrite,
        _try_paired_read,
        can_use_xhc_triton,
        xhc_read_fused,
        xhc_sparse_write_fused,
    )
else:
    FastXhcSparseWrite = xhc_read_fused = xhc_sparse_write_fused = None

    def _try_paired_read(*args, **kwargs):
        return None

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
    """Full-stream read and active-stream gating (`(layer_input, h_local, h_post)`), using fused kernels when eligible."""
    if HAS_TRITON and (fused is True or fused is None):
        paired = _try_paired_read(
            streams,
            active_idx,
            (proj_pre, proj_post, proj_local, bias_pre, bias_post, bias_local, gates),
            conv_weight,
            conv_gate,
            norm_eps,
        )
        if paired is not None:
            return paired
        if can_use_xhc_triton(streams, active_idx):
            return xhc_read_fused(
                streams,
                active_idx,
                proj_pre,
                bias_pre,
                proj_local,
                bias_local,
                proj_post,
                bias_post,
                gates,
                conv_weight=conv_weight,
                conv_gate=conv_gate,
                norm_eps=norm_eps,
            )
    if fused is True:
        raise ValueError("fused xhc_read preconditions not met")
    return xhc_read_ref(
        streams,
        active_idx,
        proj_pre,
        bias_pre,
        proj_local,
        bias_local,
        proj_post,
        bias_post,
        gates,
        conv_weight=conv_weight,
        conv_gate=conv_gate,
        norm_eps=norm_eps,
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
    """Active-stream local mix and sparse residual write, preserving inactive streams bit-exactly."""
    # The fused implementation validates all operands before launching.
    # Only automatic dispatch needs the eligibility check here as well.
    if fused is True:
        if not HAS_TRITON:
            raise ValueError("fused xhc_sparse_write preconditions not met")
        return xhc_sparse_write_fused(streams, output, active_idx, h_local, h_post)
    if (
        fused is None
        and HAS_TRITON
        and can_use_xhc_triton(streams, active_idx)
        and output.is_cuda
        and output.dtype == torch.bfloat16
    ):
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

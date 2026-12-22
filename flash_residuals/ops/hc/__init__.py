"""Hyper-Connections (HC) operators: pure-PyTorch reference and bit-exact Triton kernels."""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import HAS_TRITON
from .naive import hc_read_ref, hc_write_ref

if HAS_TRITON:
    from .fast import (
        can_use_hc_fast_triton,
        hc_mix_write_fast,
        hc_mix_write_sum_fast,
        hc_read_pre_fast,
        hc_read_pre_norm_fast,
    )
    from .fused import (
        HcReadMix,
        HyperWrite,
        NormDualProj,
        can_use_hc_read_triton,
        can_use_hc_write_triton,
        hc_read_fused,
        hc_residual_layout_ok,
        hc_write_fused,
    )
else:
    HcReadMix = HyperWrite = NormDualProj = None
    hc_read_fused = hc_write_fused = None

    def hc_residual_layout_ok(residual: torch.Tensor, b: int, t: int, n: int, d: int) -> bool:
        return False

    def can_use_hc_read_triton(*args, **kwargs) -> bool:
        return False

    def can_use_hc_write_triton(*args, **kwargs) -> bool:
        return False

    def can_use_hc_fast_triton(*args, **kwargs) -> bool:
        return False
    hc_read_pre_fast = hc_read_pre_norm_fast = hc_mix_write_fast = hc_mix_write_sum_fast = None


def hc_read(
    streams: torch.Tensor,
    dynamic_alpha: torch.Tensor,
    dynamic_beta: torch.Tensor,
    static_alpha: torch.Tensor,
    static_beta: torch.Tensor,
    alpha_scale: torch.Tensor,
    beta_scale: torch.Tensor,
    *,
    fused: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hyper-Connection read, dispatching to bit-exact Triton when eligible."""
    ok = HAS_TRITON and can_use_hc_read_triton(streams, dynamic_alpha, dynamic_beta)
    if fused is True:
        if not ok:
            raise ValueError("fused hc_read preconditions not met (needs CUDA BF16, n in (2,4,8), grad enabled)")
        return hc_read_fused(streams, dynamic_alpha, dynamic_beta, static_alpha, static_beta, alpha_scale, beta_scale)
    if fused is None and ok:
        return hc_read_fused(streams, dynamic_alpha, dynamic_beta, static_alpha, static_beta, alpha_scale, beta_scale)
    return hc_read_ref(streams, dynamic_alpha, dynamic_beta, static_alpha, static_beta, alpha_scale, beta_scale)


def hc_write(
    residual: torch.Tensor,
    output: torch.Tensor,
    weights: torch.Tensor,
    *,
    fused: bool | None = None,
) -> torch.Tensor:
    """Hyper-Connection write, dispatching to bit-exact Triton when eligible."""
    ok = HAS_TRITON and can_use_hc_write_triton(residual, output, weights)
    if fused is True:
        if not ok:
            raise ValueError("fused hc_write preconditions not met (needs CUDA BF16, n in (2,4,8), 128 < D <= 8160)")
        return hc_write_fused(residual, output, weights)
    if fused is None and ok:
        return hc_write_fused(residual, output, weights)
    return hc_write_ref(residual, output, weights)


__all__ = [
    "can_use_hc_fast_triton",
    "hc_mix_write_fast",
    "hc_mix_write_sum_fast",
    "hc_read_pre_fast",
    "hc_read_pre_norm_fast",
    "HcReadMix",
    "HyperWrite",
    "NormDualProj",
    "can_use_hc_read_triton",
    "can_use_hc_write_triton",
    "hc_read",
    "hc_read_fused",
    "hc_read_ref",
    "hc_residual_layout_ok",
    "hc_write",
    "hc_write_fused",
    "hc_write_ref",
]

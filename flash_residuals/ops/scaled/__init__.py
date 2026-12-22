"""Scaled residual add (+ optional RMSNorm) shared by ReZero and LayerScale."""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import HAS_TRITON
from .naive import scaled_residual_add_norm_ref, scaled_residual_add_ref

if HAS_TRITON:
    from .fused import (
        FastScaledResidualAdd,
        FastScaledResidualAddNorm,
        can_use_scaled_triton,
        scaled_residual_add_fused,
        scaled_residual_add_norm_fused,
    )
else:
    FastScaledResidualAdd = FastScaledResidualAddNorm = None
    scaled_residual_add_fused = scaled_residual_add_norm_fused = None

    def can_use_scaled_triton(*args, **kwargs) -> bool:
        return False


def scaled_residual_add(
    x: torch.Tensor,
    y: torch.Tensor,
    scale: torch.Tensor,
    *,
    fused: bool | None = None,
) -> torch.Tensor:
    ok = HAS_TRITON and can_use_scaled_triton(x, y, scale)
    if fused is True:
        if not ok:
            raise ValueError("fused scaled_residual_add preconditions not met")
        return scaled_residual_add_fused(x, y, scale)
    if fused is None and ok:
        return scaled_residual_add_fused(x, y, scale)
    return scaled_residual_add_ref(x, y, scale)


def scaled_residual_add_norm(
    x: torch.Tensor,
    y: torch.Tensor,
    scale: torch.Tensor,
    *,
    eps: float = 1e-6,
    fused: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    ok = HAS_TRITON and can_use_scaled_triton(x, y, scale)
    if fused is True:
        if not ok:
            raise ValueError("fused scaled_residual_add_norm preconditions not met")
        return scaled_residual_add_norm_fused(x, y, scale, eps=eps)
    if fused is None and ok:
        return scaled_residual_add_norm_fused(x, y, scale, eps=eps)
    return scaled_residual_add_norm_ref(x, y, scale, eps=eps)


__all__ = [
    "FastScaledResidualAdd",
    "FastScaledResidualAddNorm",
    "can_use_scaled_triton",
    "scaled_residual_add",
    "scaled_residual_add_fused",
    "scaled_residual_add_norm",
    "scaled_residual_add_norm_fused",
    "scaled_residual_add_norm_ref",
    "scaled_residual_add_ref",
]

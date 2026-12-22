"""Pure-PyTorch reference implementations for ReZero and LayerScale scaled residual additions."""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import rms_norm_ref


def scaled_residual_add_ref(
    x: torch.Tensor,
    y: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Scaled residual add `x + scale * y` in FP32 accumulation (scalar for ReZero; `[D]` vector for LayerScale)."""
    return (x.float() + scale.float() * y.float()).to(x.dtype)


def scaled_residual_add_norm_ref(
    x: torch.Tensor,
    y: torch.Tensor,
    scale: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused scaled residual add + RMSNorm returning `(s = x + scale * y, rms_norm(s))`."""
    s = scaled_residual_add_ref(x, y, scale)
    return s, rms_norm_ref(s, eps=eps)

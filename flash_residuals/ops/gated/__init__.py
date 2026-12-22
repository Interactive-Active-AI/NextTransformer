"""Gated Residual (Qwen3.8-Flash-Next / Qwen4 GR) operators."""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import HAS_TRITON
from .naive import gated_read_ref, gated_write_ref

if HAS_TRITON:
    from .fused import (
        FastGatedRead,
        FastGatedWrite,
        can_use_gated_read_triton,
        can_use_gated_write_triton,
        gated_read_fused,
        gated_write_fused,
    )
else:
    FastGatedRead = FastGatedWrite = gated_read_fused = gated_write_fused = None

    def can_use_gated_read_triton(*args, **kwargs) -> bool:
        return False

    def can_use_gated_write_triton(*args, **kwargs) -> bool:
        return False


def gated_read(
    streams: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    bias_read: torch.Tensor | None = None,
    w_write: torch.Tensor | None = None,
    bias_write: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    *,
    eps: float = 1e-6,
    read_scale: float = 2.0,
    write_scale: float = 2.0,
    read_only: bool = False,
    save_read_gate: bool = False,
    fused: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Qwen4 Gated Residual read with toggleable Triton fusion and gate save/recompute."""
    ok = HAS_TRITON and can_use_gated_read_triton(
        streams, w_down, w_up, bias_read, w_write, bias_write, norm_weight, read_only=read_only
    )
    if fused is True:
        if not ok:
            raise ValueError("fused gated_read preconditions not met")
        return gated_read_fused(
            streams, w_down, w_up, bias_read, w_write, bias_write, norm_weight,
            eps=eps, read_scale=read_scale, write_scale=write_scale,
            read_only=read_only, save_read_gate=save_read_gate,
        )
    if fused is None and ok:
        return gated_read_fused(
            streams, w_down, w_up, bias_read, w_write, bias_write, norm_weight,
            eps=eps, read_scale=read_scale, write_scale=write_scale,
            read_only=read_only, save_read_gate=save_read_gate,
        )
    return gated_read_ref(
        streams, w_down, w_up, bias_read, w_write, bias_write, norm_weight,
        eps=eps, read_scale=read_scale, write_scale=write_scale, read_only=read_only,
    )


def gated_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    g_write: torch.Tensor,
    *,
    fused: bool | None = None,
) -> torch.Tensor:
    """Qwen4 Gated Residual scalar-gated write."""
    ok = HAS_TRITON and can_use_gated_write_triton(streams, update, g_write)
    if fused is True:
        if not ok:
            raise ValueError("fused gated_write preconditions not met")
        return gated_write_fused(streams, update, g_write)
    if fused is None and ok:
        return gated_write_fused(streams, update, g_write)
    return gated_write_ref(streams, update, g_write)


__all__ = [
    "FastGatedRead",
    "FastGatedWrite",
    "can_use_gated_read_triton",
    "can_use_gated_write_triton",
    "gated_read",
    "gated_read_fused",
    "gated_read_ref",
    "gated_write",
    "gated_write_fused",
    "gated_write_ref",
]

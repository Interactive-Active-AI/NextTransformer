"""Base residual operators (residual mix, fused add+norm, mix+norm, value residual)."""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import HAS_TRITON, MAX_ROW, is_cuda_bf16
from .naive import (
    add_mix_norm_ref,
    add_norm_ref,
    mix_norm_ref,
    residual_mix_ref,
    value_residual_ref,
)

if HAS_TRITON:
    from flash_residuals.ops.common._primitives import _eager_ops
    from .fused import AddMixNorm, AddNorm, GradSum, MixNorm, ResidualMix, ValueResidual
else:
    AddMixNorm = AddNorm = GradSum = MixNorm = ResidualMix = ValueResidual = None


def _base_ready(x: torch.Tensor, *others: torch.Tensor, limit: int = MAX_ROW) -> bool:
    """Check the activations together, leaving transformed tensors to Python."""
    if not HAS_TRITON or not is_cuda_bf16(x):
        return False
    ops = _eager_ops(x)
    if ops is not None:
        return ops.base_ready((x, *others), limit)
    if limit and (not x.ndim or not 128 < x.shape[-1] <= limit or x.shape[-1] % 4):
        return False
    return all(
        is_cuda_bf16(t)
        and t.device == x.device
        and t.shape == x.shape
        and t.is_contiguous()
        and (not limit or t.data_ptr() % 16 == 0)
        for t in (x, *others)
    )


def residual_mix(
    a: torch.Tensor,
    x: torch.Tensor,
    b: torch.Tensor,
    x0: torch.Tensor,
    *,
    fused: bool | None = None,
) -> torch.Tensor:
    """Compute `a * x + b * x0`, using the bit-exact Triton kernel when eligible."""
    ok = torch.is_grad_enabled() and _base_ready(x, x0, limit=0)
    if fused is True:
        if not ok:
            raise ValueError("fused residual_mix requires contiguous CUDA BF16 tensors with grad enabled")
        return ResidualMix.apply(b, x0, a, x)
    if fused is None and ok:
        return ResidualMix.apply(b, x0, a, x)
    return residual_mix_ref(a, x, b, x0)


def add_norm(
    x: torch.Tensor,
    d: torch.Tensor,
    *,
    fused: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(x + d, rms_norm(x + d))`, using the bit-exact Triton kernel when eligible."""
    ok = _base_ready(x, d)
    if fused is True:
        if not ok:
            raise ValueError("fused add_norm requires contiguous 16-byte-aligned CUDA BF16 tensors with 128 < N <= 8192")
        return AddNorm.apply(x, d)
    if fused is None and ok:
        return AddNorm.apply(x, d)
    return add_norm_ref(x, d)


def mix_norm(
    a: torch.Tensor,
    x: torch.Tensor,
    b: torch.Tensor,
    x0: torch.Tensor,
    *,
    shared: GradSum | None = None,
    fused: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(a * x + b * x0, rms_norm(a * x + b * x0))`, using the bit-exact Triton kernel when eligible."""
    ok = torch.is_grad_enabled() and _base_ready(x, x0)
    if fused is True:
        if not ok:
            raise ValueError("fused mix_norm requires contiguous 16-byte-aligned CUDA BF16 tensors with grad enabled")
        return MixNorm.apply(b, x0, a, x, shared)
    if fused is None and ok:
        return MixNorm.apply(b, x0, a, x, shared)
    return mix_norm_ref(a, x, b, x0)


def add_mix_norm(
    a: torch.Tensor,
    u: torch.Tensor,
    d: torch.Tensor,
    b: torch.Tensor,
    x0: torch.Tensor,
    *,
    shared: GradSum | None = None,
    fused: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(a * (u + d) + b * x0, rms_norm(...))`, using the bit-exact Triton kernel when eligible."""
    ok = torch.is_grad_enabled() and _base_ready(u, d, x0)
    if fused is True:
        if not ok:
            raise ValueError("fused add_mix_norm requires contiguous 16-byte-aligned CUDA BF16 tensors with grad enabled")
        return AddMixNorm.apply(b, x0, a, u, d, shared)
    if fused is None and ok:
        return AddMixNorm.apply(b, x0, a, u, d, shared)
    return add_mix_norm_ref(a, u, d, b, x0)


def value_residual(
    v: torch.Tensor,
    gate: torch.Tensor,
    e: torch.Tensor,
    *,
    fused: bool | None = None,
) -> torch.Tensor:
    """Compute `v + gate.unsqueeze(-1) * e`, using the bit-exact Triton kernel when eligible."""
    ok = (
        _base_ready(v, e, limit=0) and gate.dtype == v.dtype and gate.device == v.device
        and gate.is_contiguous() and gate.shape == v.shape[:-1]
    )
    if fused is True:
        if not ok:
            raise ValueError("fused value_residual requires contiguous CUDA BF16 tensors")
        return ValueResidual.apply(v, gate, e)
    if fused is None and ok:
        return ValueResidual.apply(v, gate, e)
    return value_residual_ref(v, gate, e)


__all__ = [
    "AddMixNorm",
    "AddNorm",
    "GradSum",
    "MixNorm",
    "ResidualMix",
    "ValueResidual",
    "add_mix_norm",
    "add_mix_norm_ref",
    "add_norm",
    "add_norm_ref",
    "mix_norm",
    "mix_norm_ref",
    "residual_mix",
    "residual_mix_ref",
    "value_residual",
    "value_residual_ref",
]

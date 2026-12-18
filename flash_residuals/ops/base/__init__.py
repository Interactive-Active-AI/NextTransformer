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
    from .fused import AddMixNorm, AddNorm, GradSum, MixNorm, ResidualMix, ValueResidual
else:
    AddMixNorm = AddNorm = GradSum = MixNorm = ResidualMix = ValueResidual = None


def _wide_row_ok(x: torch.Tensor) -> bool:
    n = x.shape[-1] if x.ndim >= 1 else 0
    return (
        HAS_TRITON
        and is_cuda_bf16(x)
        and n % 4 == 0
        and 128 < n <= MAX_ROW
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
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
    ok = (
        HAS_TRITON
        and is_cuda_bf16(x)
        and is_cuda_bf16(x0)
        and x.is_contiguous()
        and x0.is_contiguous()
        and x.shape == x0.shape
        and torch.is_grad_enabled()
    )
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
    ok = _wide_row_ok(x) and is_cuda_bf16(d) and d.shape == x.shape and d.is_contiguous() and d.data_ptr() % 16 == 0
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
    ok = (
        _wide_row_ok(x)
        and is_cuda_bf16(x0)
        and x0.is_contiguous()
        and x.shape == x0.shape
        and x0.data_ptr() % 16 == 0
        and torch.is_grad_enabled()
    )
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
    ok = (
        _wide_row_ok(u)
        and is_cuda_bf16(d)
        and is_cuda_bf16(x0)
        and d.shape == u.shape
        and x0.shape == u.shape
        and d.is_contiguous()
        and d.data_ptr() % 16 == 0
        and x0.is_contiguous()
        and x0.data_ptr() % 16 == 0
        and torch.is_grad_enabled()
    )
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
        HAS_TRITON
        and is_cuda_bf16(v)
        and is_cuda_bf16(e)
        and gate.dtype == v.dtype
        and gate.is_cuda
        and v.is_contiguous()
        and e.is_contiguous()
        and gate.is_contiguous()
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

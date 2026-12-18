"""Manifold-Constrained Hyper-Connections (mHC) operators."""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import HAS_TRITON
from .naive import mhc_maps_ref, mhc_read_ref, mhc_write_ref, sinkhorn_knopp_ref

if HAS_TRITON:
    from .fused import (
        HyperWrite,
        MhcGatingSinkhorn,
        MhcReadMix,
        NormProj,
        SinkhornKnopp,
        can_use_mhc_maps_triton,
        can_use_mhc_read_mix_triton,
        can_use_mhc_write_triton,
        can_use_sinkhorn_triton,
        mhc_maps_fused,
        mhc_read_fused,
        mhc_write_fused,
        sinkhorn_knopp_fused,
    )
else:
    HyperWrite = MhcGatingSinkhorn = MhcReadMix = NormProj = SinkhornKnopp = None
    mhc_maps_fused = mhc_read_fused = mhc_write_fused = sinkhorn_knopp_fused = None

    def can_use_sinkhorn_triton(*args, **kwargs) -> bool:
        return False

    def can_use_mhc_maps_triton(*args, **kwargs) -> bool:
        return False

    def can_use_mhc_read_mix_triton(*args, **kwargs) -> bool:
        return False

    def can_use_mhc_write_triton(*args, **kwargs) -> bool:
        return False


def sinkhorn_knopp(
    logits: torch.Tensor,
    iterations: int,
    *,
    fused: bool | None = None,
) -> torch.Tensor:
    """Log-domain Sinkhorn-Knopp projection, dispatching to bit-exact Triton when eligible."""
    ok = HAS_TRITON and can_use_sinkhorn_triton(logits, iterations)
    if fused is True:
        if not ok:
            raise ValueError("fused sinkhorn_knopp requires contiguous CUDA FP32 [..., n, n] with n in (2,4,8)")
        return sinkhorn_knopp_fused(logits, iterations)
    if fused is None and ok:
        return sinkhorn_knopp_fused(logits, iterations)
    return sinkhorn_knopp_ref(logits, iterations)


def mhc_maps(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    iterations: int,
    *,
    fused: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(H_pre, H_post, H_res)` for mHC, using bit-exact Triton when eligible."""
    ok = HAS_TRITON and can_use_mhc_maps_triton(streams, projection, bias, gates, iterations)
    if fused is True:
        if not ok:
            raise ValueError("fused mhc_maps preconditions not met")
        return mhc_maps_fused(streams, projection, bias, gates, iterations)
    if fused is None and ok:
        return mhc_maps_fused(streams, projection, bias, gates, iterations)
    return mhc_maps_ref(streams, projection, bias, gates, iterations)


def mhc_read(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    iterations: int,
    *,
    fused: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(layer_input, mixed, post)` for mHC, using bit-exact Triton when eligible."""
    if fused is False:
        return mhc_read_ref(streams, projection, bias, gates, iterations)
    if fused is True:
        if not (HAS_TRITON and can_use_mhc_maps_triton(streams, projection, bias, gates, iterations)):
            raise ValueError("fused mhc_read preconditions not met")
        return mhc_read_fused(streams, projection, bias, gates, iterations)
    pre, post, res = mhc_maps(streams, projection, bias, gates, iterations, fused=None)
    if HAS_TRITON and can_use_mhc_read_mix_triton(streams, pre, res):
        layer_input, mixed = MhcReadMix.apply(streams, pre, res)
        return layer_input, mixed, post
    layer_input = torch.einsum("btj,btjd->btd", pre.to(streams.dtype), streams)
    mixed = torch.einsum("btij,btjd->btid", res.to(streams.dtype), streams)
    return layer_input, mixed, post


def mhc_write(
    residual: torch.Tensor,
    output: torch.Tensor,
    weights: torch.Tensor,
    *,
    fused: bool | None = None,
) -> torch.Tensor:
    """Compute mHC write `residual + weights[..., None] * output[:, :, None]`."""
    ok = HAS_TRITON and can_use_mhc_write_triton(residual, output, weights)
    if fused is True:
        if not ok:
            raise ValueError("fused mhc_write preconditions not met")
        return mhc_write_fused(residual, output, weights)
    if fused is None and ok:
        return mhc_write_fused(residual, output, weights)
    return mhc_write_ref(residual, output, weights)


__all__ = [
    "HyperWrite",
    "MhcGatingSinkhorn",
    "MhcReadMix",
    "NormProj",
    "SinkhornKnopp",
    "can_use_mhc_maps_triton",
    "can_use_mhc_read_mix_triton",
    "can_use_mhc_write_triton",
    "can_use_sinkhorn_triton",
    "mhc_maps",
    "mhc_maps_fused",
    "mhc_maps_ref",
    "mhc_read",
    "mhc_read_fused",
    "mhc_read_ref",
    "mhc_write",
    "mhc_write_fused",
    "mhc_write_ref",
    "sinkhorn_knopp",
    "sinkhorn_knopp_fused",
    "sinkhorn_knopp_ref",
]

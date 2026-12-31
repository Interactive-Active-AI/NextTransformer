"""Manifold-Constrained Hyper-Connections (mHC) operators."""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import HAS_TRITON
from .single_pass import (
    can_use_single_pass_mhc_triton,
    single_pass_mhc_final,
    single_pass_mhc_init,
    single_pass_mhc_step,
)
from .naive import mhc_maps_ref, mhc_read_ref, mhc_write_ref, sinkhorn_knopp_ref

if HAS_TRITON:
    from .fast import (
        FastHyperWrite,
        FastHyperWriteInplace,
        FastMhcMixWrite,
        FastMhcMixWriteSum,
        FastMhcRead,
        FastMhcReadPre,
        FastMhcReadPreNorm,
        can_use_mhc_fast_triton,
        can_use_mhc_write_fast_triton,
        mhc_mix_write_fast,
        mhc_mix_write_sum_fast,
        mhc_read_fast,
        mhc_read_pre_fast,
        mhc_read_pre_norm_fast,
        mhc_write_fast,
    )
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
        mhc_read_mix_fused,
        mhc_write_fused,
        sinkhorn_knopp_fused,
    )
else:
    FastHyperWrite = FastHyperWriteInplace = FastMhcMixWrite = FastMhcMixWriteSum = None
    FastMhcRead = FastMhcReadPre = FastMhcReadPreNorm = None
    HyperWrite = MhcGatingSinkhorn = MhcReadMix = NormProj = SinkhornKnopp = None
    mhc_maps_fused = mhc_mix_write_fast = mhc_mix_write_sum_fast = None
    mhc_read_fast = mhc_read_fused = mhc_read_pre_fast = mhc_read_pre_norm_fast = None
    mhc_write_fast = mhc_write_fused = sinkhorn_knopp_fused = None

    def can_use_sinkhorn_triton(*args, **kwargs) -> bool:
        return False

    def can_use_mhc_maps_triton(*args, **kwargs) -> bool:
        return False

    def can_use_mhc_read_mix_triton(*args, **kwargs) -> bool:
        return False

    def can_use_mhc_write_triton(*args, **kwargs) -> bool:
        return False

    def can_use_mhc_fast_triton(*args, **kwargs) -> bool:
        return False

    def can_use_mhc_write_fast_triton(*args, **kwargs) -> bool:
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
    exact: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(layer_input, mixed, post)` for mHC.

    When `exact=True` (default), dispatches to the bit-exact Triton path (`fused.py`) when eligible.
    When `exact=False`, dispatches to the BF16-parity fast Triton path (`fast.py`) when eligible.
    """
    if fused is False:
        return mhc_read_ref(streams, projection, bias, gates, iterations)
    if not exact:
        ok_fast = HAS_TRITON and can_use_mhc_fast_triton(streams, projection, bias, gates, iterations)
        if ok_fast:
            return mhc_read_fast(streams, projection, bias, gates, iterations)
        if fused is True:
            raise ValueError("fast fused mhc_read preconditions not met")
        return mhc_read_ref(streams, projection, bias, gates, iterations)
    # Let automatic reads use the same private mix gradient as explicit
    # fusion. The fused reader checks mix eligibility independently.
    if HAS_TRITON and can_use_mhc_maps_triton(streams, projection, bias, gates, iterations):
        return mhc_read_fused(streams, projection, bias, gates, iterations)
    if fused is True:
        raise ValueError("fused mhc_read preconditions not met")
    pre, post, res = mhc_maps_ref(streams, projection, bias, gates, iterations)
    if HAS_TRITON and can_use_mhc_read_mix_triton(streams, pre, res):
        layer_input, mixed = mhc_read_mix_fused(streams, pre, res)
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
    exact: bool = True,
    inplace: bool = False,
) -> torch.Tensor:
    """Compute mHC write `residual + weights[..., None] * output[:, :, None]`.

    When `exact=True` (default), dispatches to the bit-exact Triton path (`fused.py`) when eligible.
    When `exact=False`, dispatches to the BF16-parity fast Triton path (`fast.py`) when eligible.
    """
    if not exact and fused is not False:
        ok_fast = HAS_TRITON and can_use_mhc_write_fast_triton(residual, output, weights)
        if ok_fast:
            return mhc_write_fast(residual, output, weights, inplace=inplace)
        if fused is True:
            raise ValueError("fast fused mhc_write preconditions not met")
        return mhc_write_ref(residual, output, weights)
    ok = HAS_TRITON and can_use_mhc_write_triton(residual, output, weights)
    if fused is True:
        if not ok:
            raise ValueError("fused mhc_write preconditions not met")
        return mhc_write_fused(residual, output, weights)
    if fused is None and ok:
        return mhc_write_fused(residual, output, weights)
    return mhc_write_ref(residual, output, weights)


def mhc_read_pre(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    iterations: int,
    *,
    fused: bool | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Deferred-mixing mHC read (DeepSeek F_post_res split): returns `(layer_input, (streams, H_res), H_post)`."""
    ok = HAS_TRITON and can_use_mhc_fast_triton(streams, projection, bias, gates, iterations)
    if fused is True:
        if not ok:
            raise ValueError("fused mhc_read_pre preconditions not met")
        return mhc_read_pre_fast(streams, projection, bias, gates, iterations)
    if fused is None and ok:
        return mhc_read_pre_fast(streams, projection, bias, gates, iterations)
    pre, post, res = mhc_maps_ref(streams, projection, bias, gates, iterations)
    layer_input = torch.einsum("btj,btjd->btd", pre.to(streams.dtype), streams)
    return layer_input, (streams, res), post


def mhc_read_pre_norm(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    iterations: int,
    *,
    fused: bool | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Fused mHC pre-read + parameterless RMSNorm(layer_input), returning `(norm_input, (streams, H_res), H_post)`."""
    ok = HAS_TRITON and can_use_mhc_fast_triton(streams, projection, bias, gates, iterations)
    if fused is True:
        if not ok:
            raise ValueError("fused mhc_read_pre_norm preconditions not met")
        return mhc_read_pre_norm_fast(streams, projection, bias, gates, iterations)
    if fused is None and ok:
        return mhc_read_pre_norm_fast(streams, projection, bias, gates, iterations)
    pre, post, res = mhc_maps_ref(streams, projection, bias, gates, iterations)
    layer_input = torch.einsum("btj,btjd->btd", pre.to(streams.dtype), streams)
    norm_input = torch.nn.functional.rms_norm(layer_input, (layer_input.shape[-1],))
    return norm_input, (streams, res), post


def mhc_mix_write(
    state: tuple[torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    weights: torch.Tensor,
    *,
    fused: bool | None = None,
) -> torch.Tensor:
    """Fused F_post_res write: `H_res @ streams + H_post * output` without materializing `mixed`."""
    streams, res = state
    ok = HAS_TRITON and can_use_mhc_write_fast_triton(streams, output, weights, res)
    if fused is True:
        if not ok:
            raise ValueError("fused mhc_mix_write preconditions not met")
        return mhc_mix_write_fast(state, output, weights)
    if fused is None and ok:
        return mhc_mix_write_fast(state, output, weights)
    mixed = torch.einsum("btij,btjd->btid", res.to(streams.dtype), streams)
    return mhc_write_ref(mixed, output, weights)


def mhc_mix_write_sum(
    state: tuple[torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    weights: torch.Tensor,
    *,
    fused: bool | None = None,
) -> torch.Tensor:
    """Final-layer fused F_post_res write + stream sum reduction returning `[B, T, D]` in `streams.dtype`."""
    streams, res = state
    ok = HAS_TRITON and can_use_mhc_write_fast_triton(streams, output, weights, res)
    if fused is True:
        if not ok:
            raise ValueError("fused mhc_mix_write_sum preconditions not met")
        return mhc_mix_write_sum_fast(state, output, weights)
    if fused is None and ok:
        return mhc_mix_write_sum_fast(state, output, weights)
    mixed = torch.einsum("btij,btjd->btid", res.to(streams.dtype), streams)
    return mhc_write_ref(mixed, output, weights).sum(dim=2).to(streams.dtype)


__all__ = [
    "can_use_single_pass_mhc_triton",
    "single_pass_mhc_final",
    "single_pass_mhc_init",
    "single_pass_mhc_step",
    "FastHyperWrite",
    "FastHyperWriteInplace",
    "FastMhcMixWrite",
    "FastMhcMixWriteSum",
    "FastMhcRead",
    "FastMhcReadPre",
    "FastMhcReadPreNorm",
    "HyperWrite",
    "MhcGatingSinkhorn",
    "MhcReadMix",
    "NormProj",
    "SinkhornKnopp",
    "can_use_mhc_fast_triton",
    "can_use_mhc_maps_triton",
    "can_use_mhc_read_mix_triton",
    "can_use_mhc_write_fast_triton",
    "can_use_mhc_write_triton",
    "can_use_sinkhorn_triton",
    "mhc_maps",
    "mhc_maps_fused",
    "mhc_maps_ref",
    "mhc_mix_write",
    "mhc_mix_write_fast",
    "mhc_mix_write_sum",
    "mhc_mix_write_sum_fast",
    "mhc_read",
    "mhc_read_fast",
    "mhc_read_fused",
    "mhc_read_pre",
    "mhc_read_pre_fast",
    "mhc_read_pre_norm",
    "mhc_read_pre_norm_fast",
    "mhc_read_ref",
    "mhc_write",
    "mhc_write_fast",
    "mhc_write_fused",
    "mhc_write_ref",
    "sinkhorn_knopp",
    "sinkhorn_knopp_fused",
    "sinkhorn_knopp_ref",
]

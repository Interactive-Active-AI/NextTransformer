"""Bit-exact fused Triton kernels for Manifold-Constrained Hyper-Connections (PR #113)."""

from __future__ import annotations

import torch

from flash_residuals.ops.hc._hyper import (
    HyperWrite,
    MhcGatingSinkhorn,
    MhcReadMix,
    NormProj,
    SinkhornKnopp,
)
from flash_residuals.ops.hc.fused import can_use_hc_write_triton, hc_write_fused
from flash_residuals.utils.precision import MAX_ROW, is_cuda_bf16


def can_use_sinkhorn_triton(logits: torch.Tensor, iterations: int) -> bool:
    return (
        torch.is_grad_enabled()
        and logits.is_cuda
        and logits.dtype == torch.float32
        and logits.ndim >= 2
        and logits.shape[-1] == logits.shape[-2]
        and logits.shape[-1] in (2, 4, 8)
        and iterations >= 1
        and logits.is_contiguous()
        and logits.numel() > 0
    )


def can_use_mhc_maps_triton(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    iterations: int,
) -> bool:
    if not (
        torch.is_grad_enabled()
        and is_cuda_bf16(streams)
        and streams.ndim == 4
        and iterations >= 1
        and projection.is_cuda
        and bias.is_cuda
        and gates.is_cuda
        and projection.dtype in (torch.float32, torch.bfloat16)
        and bias.dtype == torch.float32
        and gates.dtype == torch.float32
        and bias.is_contiguous()
        and gates.is_contiguous()
    ):
        return False
    b, t, n, d = streams.shape
    flat_dim = n * d
    if not (n in (2, 4, 8) and flat_dim % 4 == 0 and flat_dim <= MAX_ROW and b * t > 0):
        return False
    flat_in = streams.reshape(b, t, flat_dim)
    return flat_in.is_contiguous() and flat_in.data_ptr() % 16 == 0


def can_use_mhc_read_mix_triton(
    streams: torch.Tensor,
    pre: torch.Tensor,
    res: torch.Tensor,
) -> bool:
    if not (torch.is_grad_enabled() and is_cuda_bf16(streams) and streams.ndim == 4):
        return False
    b, t, n, d = streams.shape
    return (
        n in (2, 4, 8)
        and d % 4 == 0
        and d >= 64
        and b * t >= 16
        and streams.is_contiguous()
        and streams.data_ptr() % 16 == 0
        and pre.is_cuda
        and res.is_cuda
        and pre.dtype in (torch.float32, torch.bfloat16)
        and res.dtype in (torch.float32, torch.bfloat16)
        and pre.is_contiguous()
        and res.is_contiguous()
    )


def sinkhorn_knopp_fused(logits: torch.Tensor, iterations: int) -> torch.Tensor:
    return SinkhornKnopp.apply(logits, iterations)


def mhc_maps_fused(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, t, n, d = streams.shape
    flat_in = streams.reshape(b, t, n * d)
    logits = NormProj.apply(flat_in, projection)
    return MhcGatingSinkhorn.apply(logits, bias, gates, n, iterations)


def mhc_read_fused(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pre, post, res = mhc_maps_fused(streams, projection, bias, gates, iterations)
    if can_use_mhc_read_mix_triton(streams, pre, res):
        layer_input, mixed = MhcReadMix.apply(streams, pre, res)
        return layer_input, mixed, post
    layer_input = torch.einsum("btj,btjd->btd", pre.to(streams.dtype), streams)
    mixed = torch.einsum("btij,btjd->btid", res.to(streams.dtype), streams)
    return layer_input, mixed, post


can_use_mhc_write_triton = can_use_hc_write_triton
mhc_write_fused = hc_write_fused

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
    "mhc_maps_fused",
    "mhc_read_fused",
    "mhc_write_fused",
    "sinkhorn_knopp_fused",
]

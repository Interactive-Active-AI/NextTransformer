"""Bit-exact fused Triton kernels for Hyper-Connections (PR #113)."""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import MAX_DEPTH_ROW, MAX_ROW, is_cuda_bf16
from ._hyper import HcReadMix, HyperWrite, NormDualProj


def hc_residual_layout_ok(residual: torch.Tensor, b: int, t: int, n: int, d: int) -> bool:
    """Contiguous, HC-sliced `[B, T, n, D]`, or mHC stream-transposed `[B, T, n, D]` layout."""
    if residual.ndim != 4 or residual.shape != (b, t, n, d):
        return False
    s0, s1, s2, s3 = residual.stride()
    return s0 == t * s1 and ((s2 == d and s3 == 1 and s1 >= n * d) or (s2 == 1 and s3 == n and s1 == n * d))


def can_use_hc_write_triton(
    residual: torch.Tensor,
    output: torch.Tensor,
    weights: torch.Tensor,
) -> bool:
    if not (
        torch.is_grad_enabled()
        and is_cuda_bf16(residual)
        and is_cuda_bf16(output)
        and weights.is_cuda
        and weights.dtype in (torch.float32, torch.bfloat16)
        and residual.ndim == 4
        and output.ndim == 3
        and weights.ndim == 3
    ):
        return False
    b, t, n, d = residual.shape
    m = b * t
    return (
        n in (2, 4, 8)
        and 128 < d <= MAX_DEPTH_ROW
        and d % 4 == 0
        and m >= 16
        and output.shape == (b, t, d)
        and weights.shape == (b, t, n)
        and residual.device == output.device == weights.device
        and hc_residual_layout_ok(residual, b, t, n, d)
        and output.is_contiguous()
        and output.data_ptr() % 16 == 0
        and weights.is_contiguous()
        and m * n * d < (1 << 30)
    )


def can_use_hc_read_triton(
    streams: torch.Tensor,
    dynamic_alpha: torch.Tensor,
    dynamic_beta: torch.Tensor,
) -> bool:
    if not (
        torch.is_grad_enabled()
        and is_cuda_bf16(streams)
        and streams.ndim == 4
        and streams.is_contiguous()
        and streams.data_ptr() % 16 == 0
    ):
        return False
    b, t, n, d = streams.shape
    return (
        n in (2, 4, 8)
        and d % 4 == 0
        and d <= MAX_ROW
        and b * t >= 16
        and dynamic_alpha.is_cuda
        and dynamic_beta.is_cuda
        and dynamic_alpha.dtype in (torch.float32, torch.bfloat16)
        and dynamic_beta.dtype in (torch.float32, torch.bfloat16)
    )


def hc_read_fused(
    streams: torch.Tensor,
    dynamic_alpha: torch.Tensor,
    dynamic_beta: torch.Tensor,
    static_alpha: torch.Tensor,
    static_beta: torch.Tensor,
    alpha_scale: torch.Tensor,
    beta_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact fused Hyper-Connection read."""
    n = streams.shape[-2]
    s_alpha = static_alpha.view(n, n + 1) if static_alpha.ndim == 1 else static_alpha
    a_log, b_log = NormDualProj.apply(streams, dynamic_alpha, dynamic_beta)
    alpha = alpha_scale * torch.tanh(a_log) + s_alpha
    beta = beta_scale * torch.tanh(b_log.squeeze(-1)) + static_beta
    layer_input, mixed = HcReadMix.apply(streams, alpha)
    return layer_input, mixed, beta


def hc_write_fused(
    residual: torch.Tensor,
    output: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Bit-exact fused Hyper-Connection write."""
    return HyperWrite.apply(residual, output, weights)


__all__ = [
    "HcReadMix",
    "HyperWrite",
    "NormDualProj",
    "can_use_hc_read_triton",
    "can_use_hc_write_triton",
    "hc_read_fused",
    "hc_residual_layout_ok",
    "hc_write_fused",
]

"""Pure-PyTorch reference implementations for Gated Residual (Qwen3.8-Flash-Next / Qwen4 GR)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from flash_residuals.utils.precision import coefficient_precision


def _per_stream_rms_norm(
    streams: torch.Tensor,
    norm_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply independent RMSNorm to each stream along the channel dimension `D`."""
    x_f32 = streams.float()
    rstd = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = x_f32 * rstd
    if norm_weight is not None:
        y = y * norm_weight.float()
    return y.to(streams.dtype)


def gated_read_ref(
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
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Reference Qwen4 Gated Residual read.

    1. Per-stream RMSNorm: `H_hat = RMSNorm(streams)` (`[B, T, N, D]`).
    2. Low-rank per-channel read gate: `z = flat(H_hat) @ w_down` (`[B, T, R]`),
       `g_read = read_scale * sigmoid(z @ w_up + bias_read)` (`[B, T, N, D]`).
    3. Weighted average across streams: `x = mean_s(g_read * H_hat)` (`[B, T, D]`).
    4. Scalar write gate (unless `read_only`): `g_write = write_scale * sigmoid(flat(H_hat) @ w_write + bias_write)` (`[B, T, N]`).
    """
    b, t, n, d = streams.shape
    h_hat = _per_stream_rms_norm(streams, norm_weight, eps=eps)
    flat = h_hat.reshape(b, t, n * d)

    z = flat @ w_down.to(flat.dtype)
    read_logits = coefficient_precision(z @ w_up.to(z.dtype)).unflatten(-1, (n, d))
    if bias_read is not None:
        read_logits = read_logits + bias_read.to(read_logits.dtype)
    g_read = (read_scale * torch.sigmoid(read_logits)).to(streams.dtype)
    x = (g_read * h_hat).mean(dim=-2)

    if read_only:
        return x, None
    if w_write is None:
        raise ValueError("w_write is required when read_only=False")
    write_logits = coefficient_precision(flat @ w_write.to(flat.dtype))
    if bias_write is not None:
        write_logits = write_logits + bias_write.to(write_logits.dtype)
    g_write = write_scale * torch.sigmoid(write_logits)
    return x, g_write


def gated_write_ref(
    streams: torch.Tensor,
    update: torch.Tensor,
    g_write: torch.Tensor,
) -> torch.Tensor:
    """Reference Qwen4 Gated Residual scalar-gated write: `streams + g_write[..., None] * update[:, :, None, :]`."""
    return torch.addcmul(streams, g_write.to(update.dtype).unsqueeze(-1), update.unsqueeze(-2))

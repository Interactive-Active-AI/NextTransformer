"""Pure-PyTorch reference implementations for Identity Hyper-Connections (iHC / Hy4)."""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import coefficient_precision, rms_norm_ref


def ihc_read_ref(
    streams: torch.Tensor,
    projection: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    *,
    gate_eps: float = 1e-4,
    norm_eps: float = 1e-6,
    read_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Reference iHC read returning `(x [..., D], post [..., n] or None)`."""
    n = streams.shape[-2]
    maps = 1 if read_only else 2
    flat = streams.flatten(-2)
    normed = rms_norm_ref(flat, eps=norm_eps)
    logits = coefficient_precision(normed @ projection.to(normed.dtype)).unflatten(-1, (maps, n))
    gates = torch.sigmoid(logits * scales[:, None] + bias.view(maps, n))
    pre = gates[..., 0, :] + gate_eps
    x = torch.einsum("...s,...sd->...d", pre.to(streams.dtype), streams)
    post = 2 * gates[..., 1, :] + gate_eps if maps == 2 else None
    return x, post


def ihc_write_ref(
    streams: torch.Tensor,
    update: torch.Tensor,
    post: torch.Tensor,
) -> torch.Tensor:
    """Reference iHC write: `streams + post[..., None] * update[..., None, :]`."""
    return torch.addcmul(streams, post.to(update.dtype).unsqueeze(-1), update.unsqueeze(-2))

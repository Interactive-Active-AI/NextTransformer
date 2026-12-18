"""Pure-PyTorch reference implementations for Hyper-Connections (Zhu et al., arXiv:2409.19606)."""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import coefficient_precision, rms_norm_ref


def hc_read_ref(
    streams: torch.Tensor,
    dynamic_alpha: torch.Tensor,
    dynamic_beta: torch.Tensor,
    static_alpha: torch.Tensor,
    static_beta: torch.Tensor,
    alpha_scale: torch.Tensor,
    beta_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference Hyper-Connection read (Eqs. 10-14, Algorithm 2).

    `streams` has shape `[B, T, n, D]`. Returns `(layer_input [B, T, D], mixed [B, T, n, D], beta [B, T, n])`.
    Supports both 2-D `[n, n + 1]` and flattened 1-D `[n * (n + 1)]` `static_alpha`.
    """
    n = streams.shape[-2]
    normed = rms_norm_ref(streams)
    s_alpha = static_alpha.view(n, n + 1) if static_alpha.ndim == 1 else static_alpha
    alpha = (
        alpha_scale * torch.tanh(coefficient_precision(normed @ dynamic_alpha.to(normed.dtype)))
        + s_alpha
    )
    beta = (
        beta_scale * torch.tanh(coefficient_precision(normed @ dynamic_beta.to(normed.dtype)).squeeze(-1))
        + static_beta
    )
    mixed = torch.einsum("btjk,btjd->btkd", alpha.to(streams.dtype), streams)
    return mixed[:, :, 0], mixed[:, :, 1:], beta


def hc_write_ref(
    residual: torch.Tensor,
    output: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Reference Hyper-Connection write: `residual + weights[..., None] * output[:, :, None]`."""
    return residual + weights.to(output.dtype)[..., None] * output[:, :, None]

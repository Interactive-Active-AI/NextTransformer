"""Pure-PyTorch reference implementations for SimpleHC (Dense K=4 & MoE K=2 grouped identity HC)."""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import coefficient_precision, rms_norm_ref


def simplehc_group_sizes(sublayers: int, group: int) -> tuple[int, ...]:
    """Partition `sublayers` into consecutive groups of `group` (with any remainder in the last group)."""
    whole, rest = divmod(sublayers, group)
    return (group,) * whole + ((rest,) if rest else ())


def simplehc_group_gates_ref(
    streams: torch.Tensor,
    projection: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(h_pre, h_post)` of shape `[B, T, size, n]` in coefficient precision.

    Accepts both Dense shapes (`alpha [2, size, 1]`, `bias [2, size, n]`) and MoE 1-D shapes
    (`alpha [2 * size]`, `bias [2 * size * n]`).
    """
    b, t, n, d = streams.shape
    flat = rms_norm_ref(streams.reshape(b, t, n * d))
    logits = coefficient_precision(flat @ projection.to(flat.dtype)).unflatten(-1, (2, size, n))
    alpha_view = alpha.view(2, size, 1)
    bias_view = bias.view(2, size, n)
    logits = alpha_view * logits + bias_view
    return torch.sigmoid(logits[..., 0, :, :]), 2 * torch.sigmoid(logits[..., 1, :, :])


def simplehc_group_read_base_ref(streams: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    """Batch-read all `size` base sublayer inputs `[B, T, size, D]` from the group-entry state."""
    return torch.einsum("btkn,btnd->btkd", pre.to(streams.dtype), streams)


def simplehc_sublayer_input_ref(
    base_a: torch.Tensor,
    pre_a: torch.Tensor,
    post_prev: torch.Tensor,
    outputs: list[torch.Tensor] | tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Apply Eq. 4 scalar corrections from earlier outputs inside the same SimpleHC group."""
    h = base_a
    if outputs:
        corrections = (pre_a.unsqueeze(-2) * post_prev).sum(-1).to(h.dtype)
        for index, out in enumerate(outputs):
            h = h + corrections[..., index, None] * out
    return h


def simplehc_group_write_ref(
    streams: torch.Tensor,
    outputs: list[torch.Tensor] | tuple[torch.Tensor, ...],
    post: torch.Tensor,
) -> torch.Tensor:
    """Deferred single group write-back (Eq. 5): `streams + sum_k post_k * output_k`."""
    stacked = torch.stack(outputs, dim=2)
    return streams + torch.einsum("btkn,btkd->btnd", post.to(streams.dtype), stacked)

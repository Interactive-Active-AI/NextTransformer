"""Pure-PyTorch reference implementations for Multi-channel Residual Enrichment (MoRE)."""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import coefficient_precision, rms_norm_ref


def more_group_offsets_ref(
    z: torch.Tensor,
    v: torch.Tensor,
    streams: int,
    groups: int,
    *,
    norm_z: bool = True,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    """Low-rank group-centered channel offset `[..., streams, groups]`."""
    rank = z.shape[-1]
    if norm_z:
        z = rms_norm_ref(z, eps=norm_eps)
    v_mat = v.to(z.dtype).view(rank, streams, groups)
    centered = v_mat - v_mat.mean(dim=-1, keepdim=True)
    # Match the MoE coefficient path even inside a BF16 training autocast region.
    with torch.autocast(device_type=z.device.type, enabled=False):
        return (z @ centered.flatten(1)).unflatten(-1, (streams, groups))


def more_group_read_ref(
    streams: torch.Tensor,
    projection: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    u: torch.Tensor,
    v_read: torch.Tensor,
    alpha: torch.Tensor,
    bias_g: torch.Tensor,
    groups: int,
    rank: int,
    *,
    v_write: torch.Tensor | None = None,
    gate_eps: float = 1e-4,
    norm_eps: float = 1e-6,
    norm_z: bool = True,
    read_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Reference MoRE channel-grouped read returning `(x [..., D], post [..., n, G] or None)`."""
    n = streams.shape[-2]
    width = streams.shape[-1]
    maps = 1 if read_only else 2
    flat = streams.flatten(-2)
    normed = rms_norm_ref(flat, eps=norm_eps)
    common = coefficient_precision(normed @ projection.to(normed.dtype)).unflatten(-1, (maps, n))
    u_mat = u.view(n * width, maps * rank)
    latent = coefficient_precision(normed @ u_mat.to(normed.dtype))
    bias_view = bias.view(maps, n, 1)
    bg = bias_g.view(maps, n, groups)
    bg = bg - bg.mean(dim=-1, keepdim=True)
    if read_only:
        read_logits = (
            common[..., 0, :, None] * scales[0]
            + alpha[0] * more_group_offsets_ref(latent, v_read, n, groups, norm_z=norm_z, norm_eps=norm_eps)
            + bias_view[0]
            + bg[0]
        )
        pre = torch.sigmoid(read_logits) + gate_eps
        post = None
    else:
        if v_write is None:
            raise ValueError("v_write is required when read_only=False")
        z_read, z_write = latent.chunk(2, dim=-1)
        read_logits = (
            common[..., 0, :, None] * scales[0]
            + alpha[0] * more_group_offsets_ref(z_read, v_read, n, groups, norm_z=norm_z, norm_eps=norm_eps)
            + bias_view[0]
            + bg[0]
        )
        write_logits = (
            common[..., 1, :, None] * scales[1]
            + alpha[1] * more_group_offsets_ref(z_write, v_write, n, groups, norm_z=norm_z, norm_eps=norm_eps)
            + bias_view[1]
            + bg[1]
        )
        pre = torch.sigmoid(read_logits) + gate_eps
        post = 2 * torch.sigmoid(write_logits) + gate_eps
    grouped = streams.unflatten(-1, (groups, -1))
    x = torch.einsum("...sg,...sgd->...gd", pre.to(streams.dtype), grouped)
    return x.flatten(-2), post


def more_group_write_ref(
    streams: torch.Tensor,
    update: torch.Tensor,
    post: torch.Tensor,
) -> torch.Tensor:
    """Reference MoRE channel-grouped write."""
    groups = post.size(-1)
    state = streams.unflatten(-1, (groups, -1))
    value = update.unflatten(-1, (groups, -1)).unsqueeze(-3)
    return torch.addcmul(state, post.to(update.dtype).unsqueeze(-1), value).flatten(-2)

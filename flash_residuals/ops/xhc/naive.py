"""Pure-PyTorch reference implementations for xHC (16-stream read, 4-stream active sparse write)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from flash_residuals.ops.msar import temporal as msar_temporal
from flash_residuals.utils.precision import coefficient_precision, rms_norm_ref


def xhc_read_ref(
    streams: torch.Tensor,
    active_idx: torch.Tensor,
    proj_pre: torch.Tensor,
    bias_pre: torch.Tensor,
    proj_local: torch.Tensor,
    bias_local: torch.Tensor,
    proj_post: torch.Tensor,
    bias_post: torch.Tensor,
    gates: torch.Tensor,
    *,
    conv_weight: torch.Tensor | None = None,
    conv_gate: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference xHC read: full-stream read over all N (e.g., 16) streams + local mix & write weights for K_act (4) active streams.

    Returns `(layer_input [B, T, D], h_local [B, T, K, K], h_post [B, T, K])`.
    """
    b, t, n, d = streams.shape
    k = active_idx.numel()
    # Read logits conditioned on mean-pooled RMS-normalized active streams (or full streams when projected directly)
    # Support proj_pre of shape [D, N] (pooled across streams) or [K*D, N] (active streams)
    active_streams = streams.index_select(2, active_idx)  # [B, T, K, D]
    flat_act = rms_norm_ref(active_streams.reshape(b, t, k * d), eps=norm_eps)

    pre_logits = coefficient_precision(flat_act @ proj_pre.to(flat_act.dtype))
    h_pre = torch.sigmoid(gates[0] * pre_logits + bias_pre)  # [B, T, N]

    post_logits = coefficient_precision(flat_act @ proj_post.to(flat_act.dtype))
    h_post = 2.0 * torch.sigmoid(gates[1] * post_logits + bias_post)  # [B, T, K]

    local_logits = coefficient_precision(flat_act @ proj_local.to(flat_act.dtype)).unflatten(-1, (k, k))
    # Row-normalized positive local mixing matrix on the K active streams
    h_local = F.softmax(gates[2] * local_logits + bias_local.view(k, k), dim=-1)  # [B, T, K, K]

    layer_input = torch.einsum("btn,btnd->btd", h_pre.to(streams.dtype), streams)
    if conv_weight is not None:
        branches = msar_temporal(layer_input, conv_weight, fused=False)  # [B, T, 4, D]
        if conv_gate is not None:
            layer_input = torch.einsum("k,btkd->btd", conv_gate.float(), branches.float()).to(branches.dtype)
        else:
            layer_input = branches.mean(dim=2)
    return layer_input, h_local, h_post


def xhc_sparse_write_ref(
    streams: torch.Tensor,
    output: torch.Tensor,
    active_idx: torch.Tensor,
    h_local: torch.Tensor,
    h_post: torch.Tensor,
) -> torch.Tensor:
    """Reference xHC sparse write: mixes & writes ONLY `active_idx` streams; unselected streams stay bit-identical."""
    active = streams.index_select(2, active_idx)  # [B, T, K, D]
    mixed = torch.einsum("btij,btjd->btid", h_local.to(streams.dtype), active)
    updated = mixed + h_post.to(output.dtype)[..., None] * output[:, :, None, :]
    out = streams.clone()
    out.index_copy_(2, active_idx, updated)
    return out

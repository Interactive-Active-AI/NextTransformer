"""Dual AttnRes / DAR (arXiv:2607.18730): cross-stream depth weights, same-stream value read, gated dual-stream write."""

from __future__ import annotations

from collections.abc import Sequence
import torch
import torch.nn.functional as F

from flash_residuals.ops.attnres import depth_attention
from flash_residuals.ops.scaled import scaled_residual_add


def dual_attnres_read_ref(
    query_a: torch.Tensor,
    query_b: torch.Tensor,
    history_a: Sequence[torch.Tensor],
    history_b: Sequence[torch.Tensor],
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-stream depth attention:
    - Stream A depth weights are scored from normalized `history_b` keys, reading values from `history_a`.
    - Stream B depth weights are scored from normalized `history_a` keys, reading values from `history_b`.
    """
    if len(history_a) != len(history_b) or len(history_a) == 0:
        raise ValueError("history_a and history_b must be non-empty and have equal length")
    keys_a = [F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(x.dtype) for x in history_a]
    keys_b = [F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(x.dtype) for x in history_b]
    out_a = depth_attention(query_a, history_a, keys_b, fused=False)
    out_b = depth_attention(query_b, history_b, keys_a, fused=False)
    return out_a, out_b


def dual_attnres_read(
    query_a: torch.Tensor,
    query_b: torch.Tensor,
    history_a: Sequence[torch.Tensor],
    history_b: Sequence[torch.Tensor],
    *,
    eps: float = 1e-6,
    fused: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-stream read using the requested RMSNorm epsilon and optional fused depth attention."""
    if len(history_a) != len(history_b) or len(history_a) == 0:
        raise ValueError("history_a and history_b must be non-empty and have equal length")
    # The shared fused RMSNorm uses a fixed epsilon. Preserve the requested
    # epsilon for both key sets while still fusing the depth attention reads.
    keys_a = [F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(x.dtype) for x in history_a]
    keys_b = [F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(x.dtype) for x in history_b]
    out_a = depth_attention(query_a, history_a, keys_b, fused=fused)
    out_b = depth_attention(query_b, history_b, keys_a, fused=fused)
    return out_a, out_b


def dual_attnres_write(
    state_a: torch.Tensor,
    state_b: torch.Tensor,
    update: torch.Tensor,
    gate_a: torch.Tensor,
    gate_b: torch.Tensor,
    *,
    fused: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gated dual-stream write reusing fused `scaled_residual_add`."""
    next_a = scaled_residual_add(state_a, update, gate_a, fused=fused)
    next_b = scaled_residual_add(state_b, update, gate_b, fused=fused)
    return next_a, next_b


__all__ = ["dual_attnres_read", "dual_attnres_read_ref", "dual_attnres_write"]

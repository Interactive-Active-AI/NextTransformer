"""M3Former (arXiv:2611.02436): 4-branch (Q, K, V, residual) channel-grouped depth mixing."""

from __future__ import annotations

from collections.abc import Sequence
import torch
import torch.nn.functional as F

from flash_residuals.ops.attnres import multi_query_depth_attention, multi_query_depth_attention_ref


def m3former_read_ref(
    queries: torch.Tensor,
    sources: Sequence[torch.Tensor],
    *,
    num_groups: int = 4,
    residual_init_gate: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reference M3Former 4-branch (Q, K, V, residual) channel-grouped depth mixing `[4, B, T, D]`.

    When `residual_init_gate` is provided (zero-initialized learnable gate `[4]`), outputs
    `sources[-1] + gate * (depth_mix - sources[-1])`, recovering standard residual identically at init!
    """
    mixed = multi_query_depth_attention_ref(queries, sources, num_groups=num_groups, normalize_values=False, eps=eps)
    if residual_init_gate is None:
        return mixed
    latest = sources[-1].unsqueeze(0)
    g = residual_init_gate.to(mixed.dtype).view(-1, 1, 1, 1)
    return latest + g * (mixed - latest)


def m3former_read(
    queries: torch.Tensor,
    sources: Sequence[torch.Tensor],
    *,
    num_groups: int = 4,
    residual_init_gate: torch.Tensor | None = None,
    eps: float = 1e-6,
    fused: bool | None = None,
) -> torch.Tensor:
    """Fused M3Former read reusing `multi_query_depth_attention(Q=4, num_groups=G)`."""
    mixed = multi_query_depth_attention(queries, sources, num_groups=num_groups, normalize_values=False, eps=eps, fused=fused)
    if residual_init_gate is None:
        return mixed
    latest = sources[-1].unsqueeze(0)
    g = residual_init_gate.to(mixed.dtype).view(-1, 1, 1, 1)
    return latest + g * (mixed - latest)


__all__ = ["m3former_read", "m3former_read_ref"]

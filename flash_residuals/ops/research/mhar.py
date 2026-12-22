"""MHAR (arXiv:2607.27230): Multi-Head Attention Residuals.

Partitions channels into `heads` independent groups, each computing depth attention
over historical layers. Directly reuses `flash_residuals.ops.attnres.multi_query_depth_attention`.
When `heads=1`, reduces identically to standard AttnRes.
"""

from __future__ import annotations

from collections.abc import Sequence
import torch

from flash_residuals.ops.attnres import multi_query_depth_attention, multi_query_depth_attention_ref


def mhar_read_ref(
    queries: torch.Tensor,
    sources: Sequence[torch.Tensor],
    *,
    heads: int = 4,
    eps: float = 1e-6,
) -> torch.Tensor:
    if queries.ndim == 2 and heads == 1:
        return multi_query_depth_attention_ref(
            queries.unsqueeze(0), sources, num_groups=1, normalize_values=False, eps=eps
        ).squeeze(0)
    return multi_query_depth_attention_ref(queries, sources, num_groups=heads, normalize_values=False, eps=eps)


def mhar_read(
    queries: torch.Tensor,
    sources: Sequence[torch.Tensor],
    *,
    heads: int = 4,
    eps: float = 1e-6,
    fused: bool | None = None,
) -> torch.Tensor:
    if queries.ndim == 2 and heads == 1:
        return multi_query_depth_attention(
            queries.unsqueeze(0), sources, num_groups=1, normalize_values=False, eps=eps, fused=fused
        ).squeeze(0)
    return multi_query_depth_attention(queries, sources, num_groups=heads, normalize_values=False, eps=eps, fused=fused)


__all__ = ["mhar_read", "mhar_read_ref"]

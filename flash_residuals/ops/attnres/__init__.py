"""Attention Residuals (AttnRes) operators."""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import HAS_TRITON
from .multi_query import (
    FastMultiQueryDepthAttention,
    can_use_multi_query_attnres_triton,
    multi_query_depth_attention,
    multi_query_depth_attention_ref,
)
from .naive import depth_attention_ref

if HAS_TRITON:
    from .fused import (
        DepthMix,
        DepthWeights,
        can_use_depth_attention_triton,
        depth_attention_fused,
    )
else:
    DepthMix = DepthWeights = depth_attention_fused = None

    def can_use_depth_attention_triton(*args, **kwargs) -> bool:
        return False


def depth_attention(
    query: torch.Tensor,
    sources: list[torch.Tensor] | tuple[torch.Tensor, ...],
    keys: list[torch.Tensor] | tuple[torch.Tensor, ...],
    *,
    fused: bool | None = None,
) -> torch.Tensor:
    """Softmax depth attention over `sources` using normalized `keys` and pseudo-query `query`."""
    ok = HAS_TRITON and can_use_depth_attention_triton(query, sources, keys)
    if fused is True:
        if not ok:
            raise ValueError("fused depth_attention preconditions not met")
        return depth_attention_fused(query, sources, keys)
    if fused is None and ok:
        return depth_attention_fused(query, sources, keys)
    return depth_attention_ref(query, sources, keys)


__all__ = [
    "FastMultiQueryDepthAttention",
    "can_use_multi_query_attnres_triton",
    "multi_query_depth_attention",
    "multi_query_depth_attention_ref",
    "DepthMix",
    "DepthWeights",
    "can_use_depth_attention_triton",
    "depth_attention",
    "depth_attention_fused",
    "depth_attention_ref",
]

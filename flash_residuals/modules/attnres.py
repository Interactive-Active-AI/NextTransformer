"""Standalone AttentionResiduals module backed by `flash_residuals.ops.attnres`."""

from __future__ import annotations

import torch
from torch import nn

from flash_residuals.ops.attnres import depth_attention
from flash_residuals.ops.common import rms_norm


class AttentionResidualRead(nn.Module):
    """Single-sublayer Attention Residuals depth read with learned zero-init pseudo-query."""

    def __init__(self, width: int, *, fused: bool | None = None):
        super().__init__()
        self.width = width
        self.fused = fused
        self.query = nn.Parameter(torch.zeros(width))

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.query.zero_()

    def forward(
        self,
        sources: list[torch.Tensor] | tuple[torch.Tensor, ...],
        keys: list[torch.Tensor] | tuple[torch.Tensor, ...] | None = None,
        *,
        fused: bool | None = None,
    ) -> torch.Tensor:
        use_fused = self.fused if fused is None else fused
        if keys is None:
            keys = [rms_norm(src, fused=use_fused) for src in sources]
        return depth_attention(self.query, sources, keys, fused=use_fused)


class MultiQueryAttentionResidualRead(nn.Module):
    """Inkling 2 multi-query (and optional channel-grouped) Block AttnRes read."""

    def __init__(
        self,
        width: int,
        num_queries: int = 3,
        *,
        num_groups: int = 1,
        normalize_values: bool = True,
        eps: float = 1e-6,
        fused: bool | None = None,
    ):
        super().__init__()
        if width % num_groups != 0:
            raise ValueError(f"width {width} must be divisible by num_groups {num_groups}")
        self.width = width
        self.num_queries = num_queries
        self.num_groups = num_groups
        self.normalize_values = normalize_values
        self.eps = eps
        self.fused = fused
        self.queries = nn.Parameter(torch.zeros(num_queries, num_groups, width // num_groups))

    def forward(self, sources, *, fused: bool | None = None) -> torch.Tensor:
        from flash_residuals.ops.attnres import multi_query_depth_attention
        return multi_query_depth_attention(
            self.queries,
            sources,
            num_groups=self.num_groups,
            normalize_values=self.normalize_values,
            eps=self.eps,
            fused=self.fused if fused is None else fused,
        )

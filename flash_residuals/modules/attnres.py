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

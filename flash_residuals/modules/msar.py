"""Standalone MSAR modules backed by `flash_residuals.ops.msar`."""

from __future__ import annotations

import torch
from torch import nn

from flash_residuals.ops.msar import temporal


class TemporalAugmentation(nn.Module):
    """Independent zero-initialized causal K4/8/12 depthwise taps plus the raw source."""

    def __init__(self, width: int, *, fused: bool | None = None, ordered_backward: bool = False):
        super().__init__()
        self.width = width
        self.fused = fused
        self.ordered_backward = ordered_backward
        self.taps = nn.ParameterList(nn.Parameter(torch.empty(width, 1, k)) for k in (4, 8, 12))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        for weight in self.taps:
            nn.init.zeros_(weight)

    def forward(
        self,
        raw: torch.Tensor,
        *,
        fused: bool | None = None,
        keep_output: bool = False,
        return_carry: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        use_fused = self.fused if fused is None else fused
        if use_fused and self.ordered_backward:
            from flash_residuals.ops.msar.fast_read import temporal_ordered

            return temporal_ordered(raw, self.taps, keep_output=keep_output, return_carry=return_carry)
        expanded = temporal(raw, self.taps, fused=use_fused)
        return (expanded, raw) if return_carry else expanded


class DepthRead(nn.Module):
    """Four pseudo-queries and scalar-per-stream HPre reduction for MSAR."""

    def __init__(self, width: int):
        super().__init__()
        self.query = nn.Parameter(torch.empty(4, width))
        self.proj_pre = nn.Parameter(torch.empty(4 * width, 4))
        self.alpha_pre = nn.Parameter(torch.empty(1))
        self.bias_pre = nn.Parameter(torch.empty(4))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        nn.init.zeros_(self.query)
        nn.init.normal_(self.proj_pre, std=0.006)
        nn.init.constant_(self.alpha_pre, 0.01)
        nn.init.zeros_(self.bias_pre)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        flat = streams.flatten(-2)
        mean_square = flat.square().mean(-1, keepdim=True)
        safe_square = torch.where(mean_square > 0, mean_square, torch.ones_like(mean_square))
        logits = (flat @ self.proj_pre.to(flat.dtype)) * safe_square.rsqrt()
        gates = torch.sigmoid(logits * self.alpha_pre.to(flat.dtype) + self.bias_pre.to(flat.dtype))
        return (gates.unsqueeze(-1) * streams).sum(-2)

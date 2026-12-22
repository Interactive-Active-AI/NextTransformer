"""LayerScale per-channel scaled residual module (Touvron et al., arXiv:2103.17239)."""

from __future__ import annotations

import torch
from torch import nn

from flash_residuals.ops.scaled import scaled_residual_add, scaled_residual_add_norm


class LayerScale(nn.Module):
    """Per-channel learnable diagonal residual scale (`x + gamma * y`)."""

    def __init__(self, width: int, init_value: float = 1e-4, *, eps: float = 1e-6, fused: bool | None = None):
        super().__init__()
        self.width = width
        self.init_value = float(init_value)
        self.eps = eps
        self.fused = fused
        self.gamma = nn.Parameter(torch.full((width,), self.init_value, dtype=torch.float32))

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.gamma.fill_(self.init_value)

    def forward(self, x: torch.Tensor, y: torch.Tensor, *, with_norm: bool = False, fused: bool | None = None):
        use_fused = self.fused if fused is None else fused
        if with_norm:
            return scaled_residual_add_norm(x, y, self.gamma, eps=self.eps, fused=use_fused)
        return scaled_residual_add(x, y, self.gamma, fused=use_fused)

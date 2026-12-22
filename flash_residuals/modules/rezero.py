"""ReZero scalar-scaled residual module (Bachlechner et al., arXiv:2003.04887)."""

from __future__ import annotations

import torch
from torch import nn

from flash_residuals.ops.scaled import scaled_residual_add, scaled_residual_add_norm


class ReZero(nn.Module):
    """Single learnable scalar residual gate initialized to 0 (`x + alpha * y`)."""

    def __init__(self, init_value: float = 0.0, *, eps: float = 1e-6, fused: bool | None = None):
        super().__init__()
        self.init_value = float(init_value)
        self.eps = eps
        self.fused = fused
        self.alpha = nn.Parameter(torch.tensor(self.init_value, dtype=torch.float32))

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.alpha.fill_(self.init_value)

    def forward(self, x: torch.Tensor, y: torch.Tensor, *, with_norm: bool = False, fused: bool | None = None):
        use_fused = self.fused if fused is None else fused
        if with_norm:
            return scaled_residual_add_norm(x, y, self.alpha, eps=self.eps, fused=use_fused)
        return scaled_residual_add(x, y, self.alpha, fused=use_fused)

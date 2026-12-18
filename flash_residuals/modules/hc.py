"""Standalone HyperConnection module backed by `flash_residuals.ops.hc`."""

from __future__ import annotations

import torch
from torch import nn

from flash_residuals.ops.hc import hc_read, hc_write


class HyperConnection(nn.Module):
    """Dynamic hyper-connection around one sublayer (Zhu et al., arXiv:2409.19606).

    Parameter names match NextTransformer's `nexttransformer.models.residual.HyperConnection`.
    """

    def __init__(
        self,
        width: int,
        streams: int = 4,
        index: int = 0,
        gate_init: float = 0.01,
        *,
        fused: bool | None = None,
    ):
        super().__init__()
        self.width = width
        self.streams = streams
        self.index = index
        self.gate_init = gate_init
        self.fused = fused
        self.static_alpha = nn.Parameter(torch.empty(streams, streams + 1))
        self.static_beta = nn.Parameter(torch.empty(streams))
        self.dynamic_alpha = nn.Parameter(torch.empty(width, streams + 1))
        self.dynamic_beta = nn.Parameter(torch.empty(width, 1))
        self.alpha_scale = nn.Parameter(torch.empty(1))
        self.beta_scale = nn.Parameter(torch.empty(1))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.static_alpha.zero_()
        self.static_alpha[self.index % self.streams, 0] = 1.0
        self.static_alpha[:, 1:] = torch.eye(self.streams, device=self.static_alpha.device)
        self.static_beta.fill_(1.0)
        self.dynamic_alpha.zero_()
        self.dynamic_beta.zero_()
        self.alpha_scale.fill_(self.gate_init)
        self.beta_scale.fill_(self.gate_init)

    def read(
        self,
        streams: torch.Tensor,
        *,
        fused: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        use_fused = self.fused if fused is None else fused
        return hc_read(
            streams,
            self.dynamic_alpha,
            self.dynamic_beta,
            self.static_alpha,
            self.static_beta,
            self.alpha_scale,
            self.beta_scale,
            fused=use_fused if self.training else False,
        )

    def write(
        self,
        residual: torch.Tensor,
        output: torch.Tensor,
        weights: torch.Tensor,
        *,
        fused: bool | None = None,
    ) -> torch.Tensor:
        use_fused = self.fused if fused is None else fused
        return hc_write(residual, output, weights, fused=use_fused)

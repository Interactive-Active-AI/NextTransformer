"""Standalone ManifoldHyperConnection module backed by `flash_residuals.ops.mhc`."""

from __future__ import annotations

import torch
from torch import nn

from flash_residuals.ops.mhc import (
    mhc_maps,
    mhc_mix_write,
    mhc_mix_write_sum,
    mhc_read,
    mhc_read_pre,
    mhc_read_pre_norm,
    mhc_write,
)


class ManifoldHyperConnection(nn.Module):
    """Manifold-constrained hyper-connection around one sublayer (Xie et al., arXiv:2512.24880).

    Parameter names match NextTransformer's `nexttransformer.models.residual.ManifoldHyperConnection`.
    """

    def __init__(
        self,
        width: int,
        streams: int = 4,
        index: int = 0,
        gate_init: float = 0.01,
        iterations: int = 20,
        *,
        fused: bool | None = None,
        exact: bool = True,
    ):
        super().__init__()
        self.width = width
        self.streams = streams
        self.index = index
        self.gate_init = gate_init
        self.iterations = iterations
        self.fused = fused
        self.exact = exact
        self.projection = nn.Parameter(torch.empty(streams * width, streams * streams + 2 * streams))
        self.bias = nn.Parameter(torch.empty(streams * streams + 2 * streams))
        self.gates = nn.Parameter(torch.empty(3))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        n = self.streams
        self.projection.zero_()
        self.bias.zero_()
        self.bias[self.index % n] = 1.0
        self.bias[n : 2 * n] = 1.0
        self.bias[2 * n :] = torch.eye(n, device=self.bias.device).flatten()
        self.gates.fill_(self.gate_init)

    def maps(
        self,
        streams: torch.Tensor,
        *,
        fused: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        use_fused = self.fused if fused is None else fused
        return mhc_maps(
            streams,
            self.projection,
            self.bias,
            self.gates,
            self.iterations,
            fused=use_fused if self.training else False,
        )

    def read(
        self,
        streams: torch.Tensor,
        *,
        fused: bool | None = None,
        exact: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        use_fused = self.fused if fused is None else fused
        use_exact = self.exact if exact is None else exact
        effective_fused = use_fused if (self.training or not use_exact) else False
        return mhc_read(
            streams,
            self.projection,
            self.bias,
            self.gates,
            self.iterations,
            fused=effective_fused,
            exact=use_exact,
        )

    def write(
        self,
        residual: torch.Tensor,
        output: torch.Tensor,
        weights: torch.Tensor,
        *,
        fused: bool | None = None,
        exact: bool | None = None,
        inplace: bool = False,
    ) -> torch.Tensor:
        use_fused = self.fused if fused is None else fused
        use_exact = self.exact if exact is None else exact
        return mhc_write(
            residual,
            output,
            weights,
            fused=use_fused,
            exact=use_exact,
            inplace=inplace,
        )

    def read_pre(
        self,
        streams: torch.Tensor,
        *,
        fused: bool | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        use_fused = self.fused if fused is None else fused
        return mhc_read_pre(
            streams,
            self.projection,
            self.bias,
            self.gates,
            self.iterations,
            fused=use_fused,
        )

    def read_pre_norm(
        self,
        streams: torch.Tensor,
        *,
        fused: bool | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        use_fused = self.fused if fused is None else fused
        return mhc_read_pre_norm(
            streams,
            self.projection,
            self.bias,
            self.gates,
            self.iterations,
            fused=use_fused,
        )

    def mix_write(
        self,
        state: tuple[torch.Tensor, torch.Tensor],
        output: torch.Tensor,
        weights: torch.Tensor,
        *,
        fused: bool | None = None,
    ) -> torch.Tensor:
        use_fused = self.fused if fused is None else fused
        return mhc_mix_write(state, output, weights, fused=use_fused)

    def mix_write_sum(
        self,
        state: tuple[torch.Tensor, torch.Tensor],
        output: torch.Tensor,
        weights: torch.Tensor,
        *,
        fused: bool | None = None,
    ) -> torch.Tensor:
        use_fused = self.fused if fused is None else fused
        return mhc_mix_write_sum(state, output, weights, fused=use_fused)

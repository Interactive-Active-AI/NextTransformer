"""Standalone Identity Hyper-Connection (iHC / Hy4) module backed by `flash_residuals.ops.ihc`."""

from __future__ import annotations

import math

import torch
from torch import nn

from flash_residuals.ops.ihc import ihc_read, ihc_write


class IdentityHyperConnection(nn.Module):
    """Scalar-per-stream read and write mapping for Identity Hyper-Connections (Hy4)."""

    def __init__(
        self,
        width: int,
        streams: int = 4,
        *,
        gate_eps: float = 1e-4,
        norm_eps: float = 1e-6,
        init_std: float = 0.02,
        gate_init: float = 0.01,
        read_only: bool = False,
    ):
        super().__init__()
        self.width = width
        self.streams = streams
        self.maps = 1 if read_only else 2
        self.read_only = read_only
        self.gate_eps = gate_eps
        self.norm_eps = norm_eps
        self.init_std = init_std
        self.gate_init = gate_init
        self.projection = nn.Parameter(torch.empty(streams * width, self.maps * streams))
        self.scales = nn.Parameter(torch.empty(self.maps))
        self.bias = nn.Parameter(torch.empty(self.maps * streams))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        nn.init.normal_(self.projection, std=self.init_std)
        self.scales.fill_(self.gate_init)
        self.bias.zero_()
        self.bias[: self.streams].fill_(-math.log(self.streams - 1))

    def read(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        return ihc_read(
            streams,
            self.projection,
            self.scales,
            self.bias,
            gate_eps=self.gate_eps,
            norm_eps=self.norm_eps,
            read_only=self.read_only,
        )

    @staticmethod
    def write(streams: torch.Tensor, update: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        return ihc_write(streams, update, post)

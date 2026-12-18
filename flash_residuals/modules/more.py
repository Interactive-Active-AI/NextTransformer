"""Standalone Multi-channel Residual Enrichment (MoRE) module backed by `flash_residuals.ops.more`."""

from __future__ import annotations

import math

import torch
from torch import nn

from flash_residuals.ops.more import more_group_read, more_group_write


class MultiChannelResidualMapping(nn.Module):
    """Channel-grouped low-rank multi-stream read/write mapping (MoRE)."""

    def __init__(
        self,
        width: int,
        streams: int = 4,
        groups: int = 16,
        rank: int = 8,
        *,
        gate_eps: float = 1e-4,
        norm_eps: float = 1e-6,
        init_std: float = 0.02,
        gate_init: float = 0.01,
        u_init_std: float = 0.02,
        group_gate_init: float = 0.01,
        norm_z: bool = True,
        read_only: bool = False,
    ):
        super().__init__()
        if width % groups != 0:
            raise ValueError("groups must divide width")
        self.width = width
        self.streams = streams
        self.groups = groups
        self.rank = rank
        self.maps = 1 if read_only else 2
        self.read_only = read_only
        self.gate_eps = gate_eps
        self.norm_eps = norm_eps
        self.init_std = init_std
        self.gate_init = gate_init
        self.u_init_std = u_init_std
        self.group_gate_init = group_gate_init
        self.norm_z = norm_z

        in_dim = streams * width
        self.projection = nn.Parameter(torch.empty(in_dim, self.maps * streams))
        self.scales = nn.Parameter(torch.empty(self.maps))
        self.bias = nn.Parameter(torch.empty(self.maps * streams))
        self.u = nn.Parameter(torch.empty(in_dim, self.maps * rank))
        self.v_read = nn.Parameter(torch.empty(rank * streams * groups))
        self.v_write = None if read_only else nn.Parameter(torch.empty(rank * streams * groups))
        self.alpha = nn.Parameter(torch.empty(self.maps))
        self.bias_g = nn.Parameter(torch.empty(self.maps * streams * groups))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        nn.init.normal_(self.projection, std=self.init_std)
        self.scales.fill_(self.gate_init)
        self.bias.zero_()
        self.bias[: self.streams].fill_(-math.log(self.streams - 1))
        self.u.normal_(std=self.u_init_std, generator=generator)
        self.v_read.zero_()
        if self.v_write is not None:
            self.v_write.zero_()
        self.alpha.fill_(self.group_gate_init)
        self.bias_g.zero_()

    def read(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        return more_group_read(
            streams,
            self.projection,
            self.scales,
            self.bias,
            self.u,
            self.v_read,
            self.alpha,
            self.bias_g,
            self.groups,
            self.rank,
            v_write=self.v_write,
            gate_eps=self.gate_eps,
            norm_eps=self.norm_eps,
            norm_z=self.norm_z,
            read_only=self.read_only,
        )

    @staticmethod
    def write(streams: torch.Tensor, update: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        return more_group_write(streams, update, post)

"""Standalone SimpleHC module backed by `flash_residuals.ops.simplehc`."""

from __future__ import annotations

import torch
from torch import nn

from flash_residuals.ops.simplehc import (
    simplehc_group_gates,
    simplehc_group_read_base,
    simplehc_group_write,
    simplehc_sublayer_input,
)


class SimpleHCGroupGates(nn.Module):
    """Read and write gates for a group of `size` consecutive SimpleHC sublayers."""

    def __init__(
        self,
        width: int,
        streams: int = 4,
        size: int = 4,
        init_std: float = 0.02,
        alpha_init: float = 0.01,
    ):
        super().__init__()
        self.width = width
        self.streams = streams
        self.size = size
        self.init_std = init_std
        self.alpha_init = alpha_init
        self.projection = nn.Parameter(torch.empty(streams * width, 2 * size * streams))
        self.alpha = nn.Parameter(torch.empty(2, size, 1))
        self.bias = nn.Parameter(torch.empty(2, size, streams))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        nn.init.normal_(self.projection, std=self.init_std)
        self.alpha.fill_(self.alpha_init)
        self.bias.zero_()

    def forward(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return simplehc_group_gates(streams, self.projection, self.alpha, self.bias, self.size)

    def apply_group(self, streams: torch.Tensor, sublayers) -> torch.Tensor:
        """Run a sequence of `size` callables `fn(h) -> out` with shared read and single write-back."""
        pre, post = self(streams)
        base = simplehc_group_read_base(streams, pre)
        outputs: list[torch.Tensor] = []
        for index, fn in enumerate(sublayers):
            h = simplehc_sublayer_input(base[:, :, index], pre[:, :, index], post[:, :, :index], outputs)
            outputs.append(fn(h))
        return simplehc_group_write(streams, outputs, post)

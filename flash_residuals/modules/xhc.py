"""xHC (16-stream read, 4-stream active sparse write) module."""

from __future__ import annotations

import torch
from torch import nn

from flash_residuals.ops.xhc import xhc_read, xhc_sparse_write


class XHyperConnection(nn.Module):
    """xHC sublayer connection: reads all `streams` (16), mixes & sparsely writes `active_streams` (4)."""

    def __init__(
        self,
        width: int,
        streams: int = 16,
        active_streams: int = 4,
        index: int = 0,
        *,
        gate_init: float = 0.01,
        init_std: float = 0.01,
        use_temporal_conv: bool = False,
        conv_width: int = 4,
        norm_eps: float = 1e-6,
        fused: bool | None = None,
    ):
        super().__init__()
        if not 1 <= active_streams <= streams:
            raise ValueError("active_streams must be between 1 and streams")
        if use_temporal_conv and conv_width != 4:
            raise ValueError("xHC uses the fixed 4, 8 and 12 temporal kernels")
        self.width = width
        self.streams = streams
        self.active_streams = active_streams
        self.index = index
        self.gate_init = gate_init
        self.init_std = init_std
        self.norm_eps = norm_eps
        self.fused = fused

        start = (index * active_streams) % streams
        idx = torch.tensor([(start + i) % streams for i in range(active_streams)], dtype=torch.long)
        self.register_buffer("active_idx", idx)

        k_dim = active_streams * width
        self.proj_pre = nn.Parameter(torch.empty(k_dim, streams))
        self.bias_pre = nn.Parameter(torch.zeros(streams))
        self.proj_post = nn.Parameter(torch.empty(k_dim, active_streams))
        self.bias_post = nn.Parameter(torch.zeros(active_streams))
        self.proj_local = nn.Parameter(torch.empty(k_dim, active_streams * active_streams))
        self.bias_local = nn.Parameter(torch.zeros(active_streams * active_streams))
        self.gates = nn.Parameter(torch.full((3,), gate_init))

        if use_temporal_conv:
            self.conv_weights = nn.ParameterList([
                nn.Parameter(torch.zeros(width, 1, 4)),
                nn.Parameter(torch.zeros(width, 1, 8)),
                nn.Parameter(torch.zeros(width, 1, 12)),
            ])
            self.conv_gate = nn.Parameter(torch.tensor([1.0, 0.0, 0.0, 0.0]))
        else:
            self.conv_weights = None
            self.register_parameter("conv_gate", None)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        nn.init.normal_(self.proj_pre, std=self.init_std)
        nn.init.normal_(self.proj_post, std=self.init_std)
        nn.init.normal_(self.proj_local, std=self.init_std)
        self.bias_pre.zero_()
        self.bias_pre[self.index % self.streams] = 1.0
        self.bias_post.zero_()
        self.bias_local.copy_(torch.eye(self.active_streams, device=self.bias_local.device).flatten() * 2.0)
        self.gates.fill_(self.gate_init)
        if self.conv_weights is not None:
            for w in self.conv_weights:
                w.zero_()
                w[:, 0, -1] = 1.0
            self.conv_gate.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.conv_gate.device))

    def read(self, streams: torch.Tensor, *, fused: bool | None = None):
        return xhc_read(
            streams, self.active_idx,
            self.proj_pre, self.bias_pre,
            self.proj_local, self.bias_local,
            self.proj_post, self.bias_post,
            self.gates,
            conv_weight=None if self.conv_weights is None else tuple(self.conv_weights),
            conv_gate=self.conv_gate,
            norm_eps=self.norm_eps,
            fused=self.fused if fused is None else fused,
        )

    def write(self, streams: torch.Tensor, output: torch.Tensor, h_local: torch.Tensor, h_post: torch.Tensor, *, fused: bool | None = None) -> torch.Tensor:
        return xhc_sparse_write(
            streams, output, self.active_idx, h_local, h_post,
            fused=self.fused if fused is None else fused,
        )

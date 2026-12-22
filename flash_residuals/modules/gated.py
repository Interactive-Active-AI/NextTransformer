"""Gated Residual (Qwen3.8-Flash-Next / Qwen4 GR) module."""

from __future__ import annotations

import torch
from torch import nn

from flash_residuals.ops.gated import gated_read, gated_write


class GatedResidual(nn.Module):
    """4-stream Gated Residual connection with per-stream RMSNorm, low-rank read gate, and scalar write gate.

    Exposes ablation flags `fuse_read`, `fuse_write`, and `save_read_gate` (`False` recomputes
    the `[B, T, N, D]` read gate in backward instead of saving it).
    """

    def __init__(
        self,
        width: int,
        streams: int = 4,
        *,
        rank: int = 64,
        init_std: float = 0.01,
        eps: float = 1e-6,
        read_scale: float = 2.0,
        write_scale: float = 2.0,
        read_only: bool = False,
        use_norm_weight: bool = True,
        fuse_read: bool | None = None,
        fuse_write: bool | None = None,
        save_read_gate: bool = False,
    ):
        super().__init__()
        self.width = width
        self.streams = streams
        self.rank = rank
        self.init_std = init_std
        self.eps = eps
        self.read_scale = read_scale
        self.write_scale = write_scale
        self.read_only = read_only
        self.fuse_read = fuse_read
        self.fuse_write = fuse_write
        self.save_read_gate = save_read_gate

        self.norm_weight = nn.Parameter(torch.ones(streams, width)) if use_norm_weight else None
        self.w_down = nn.Parameter(torch.empty(streams * width, rank))
        self.w_up = nn.Parameter(torch.empty(rank, streams * width))
        self.bias_read = nn.Parameter(torch.zeros(streams, width))
        if not read_only:
            self.w_write = nn.Parameter(torch.empty(streams * width, streams))
            self.bias_write = nn.Parameter(torch.zeros(streams))
        else:
            self.register_parameter("w_write", None)
            self.register_parameter("bias_write", None)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.norm_weight is not None:
            self.norm_weight.fill_(1.0)
        nn.init.normal_(self.w_down, std=self.init_std)
        nn.init.normal_(self.w_up, std=self.init_std)
        self.bias_read.zero_()
        if not self.read_only:
            nn.init.normal_(self.w_write, std=self.init_std)
            self.bias_write.zero_()

    def read(
        self,
        streams: torch.Tensor,
        *,
        fused: bool | None = None,
        save_read_gate: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return gated_read(
            streams,
            self.w_down,
            self.w_up,
            self.bias_read,
            self.w_write,
            self.bias_write,
            self.norm_weight,
            eps=self.eps,
            read_scale=self.read_scale,
            write_scale=self.write_scale,
            read_only=self.read_only,
            save_read_gate=self.save_read_gate if save_read_gate is None else save_read_gate,
            fused=self.fuse_read if fused is None else fused,
        )

    def write(
        self,
        streams: torch.Tensor,
        update: torch.Tensor,
        g_write: torch.Tensor,
        *,
        fused: bool | None = None,
    ) -> torch.Tensor:
        return gated_write(
            streams,
            update,
            g_write,
            fused=self.fuse_write if fused is None else fused,
        )

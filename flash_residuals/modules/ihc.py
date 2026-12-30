"""Standalone Identity Hyper-Connection (iHC / Hy4) module backed by `flash_residuals.ops.ihc`."""

from __future__ import annotations

import math

import torch
from torch import nn

from flash_residuals.ops.ihc import (
    ihc_read,
    ihc_read_pre_norm,
    ihc_write,
    ihc_write_and_read_pre_norm,
    ihc_write_sum,
)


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
        fused: bool | None = None,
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
        self.fused = fused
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

    def read(
        self,
        streams: torch.Tensor,
        *,
        fused: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        use_fused = self.fused if fused is None else fused
        return ihc_read(
            streams,
            self.projection,
            self.scales,
            self.bias,
            gate_eps=self.gate_eps,
            norm_eps=self.norm_eps,
            read_only=self.read_only,
            fused=use_fused,
        )

    def read_pre_norm(
        self,
        streams: torch.Tensor,
        *,
        fused: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Fused iHC read + parameterless RMSNorm(layer_input).

        Accepts 4D `[B, T, N, D]` streams or 3D `[B, T, D]` broadcast input.
        """
        use_fused = self.fused if fused is None else fused
        return ihc_read_pre_norm(
            streams,
            self.projection,
            self.scales,
            self.bias,
            gate_eps=self.gate_eps,
            norm_eps=self.norm_eps,
            read_only=self.read_only,
            streams_n=self.streams,
            fused=use_fused,
        )

    def write_and_read_pre_norm(
        self,
        streams: torch.Tensor,
        update: torch.Tensor,
        post_prev: torch.Tensor,
        *,
        fused: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Fused previous-sublayer write + this-sublayer read + parameterless RMSNorm."""
        use_fused = self.fused if fused is None else fused
        return ihc_write_and_read_pre_norm(
            streams,
            update,
            post_prev,
            self.projection,
            self.scales,
            self.bias,
            gate_eps=self.gate_eps,
            norm_eps=self.norm_eps,
            read_only=self.read_only,
            streams_n=self.streams,
            fused=use_fused,
        )

    @staticmethod
    def write(
        streams: torch.Tensor,
        update: torch.Tensor,
        post: torch.Tensor,
        *,
        fused: bool | None = None,
    ) -> torch.Tensor:
        return ihc_write(streams, update, post, fused=fused)

    @staticmethod
    def write_sum(
        streams: torch.Tensor,
        update: torch.Tensor,
        post: torch.Tensor,
        *,
        streams_n: int | None = None,
        fused: bool | None = None,
    ) -> torch.Tensor:
        return ihc_write_sum(streams, update, post, streams_n=streams_n, fused=fused)


def apply_ihc_prenormed(
    ihc_layers,
    x: torch.Tensor,
    sublayers,
    *,
    fused: bool | None = None,
) -> torch.Tensor:
    """Run all iHC sublayers end-to-end with cross-sublayer write+read+pre-RMSNorm fusion.

    `x` has shape `[B, T, D]` (unexpanded broadcast) or `[B, T, N, D]`. `sublayers` is a flat
    sequence of pre-normed callables `fn(rms_norm(h)) -> out` matching `len(ihc_layers)`.
    Returns the final summed hidden state `[B, T, D]`.
    """
    n_layers = len(ihc_layers)
    if n_layers == 0:
        raise ValueError("ihc_layers must be non-empty")
    if len(sublayers) != n_layers:
        raise ValueError(f"Expected {n_layers} sublayers, got {len(sublayers)}")

    m0 = ihc_layers[0]
    nh, post = m0.read_pre_norm(x, fused=fused)
    streams = x
    update = sublayers[0](nh)
    for k in range(1, n_layers):
        mk = ihc_layers[k]
        streams, nh, post = mk.write_and_read_pre_norm(streams, update, post, fused=fused)
        update = sublayers[k](nh)
    return ihc_layers[-1].write_sum(streams, update, post, streams_n=m0.streams, fused=fused)


__all__ = ["IdentityHyperConnection", "apply_ihc_prenormed"]

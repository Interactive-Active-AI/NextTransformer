"""Standalone SimpleHC module backed by `flash_residuals.ops.simplehc`."""

from __future__ import annotations

import torch
from torch import nn

from flash_residuals.ops.simplehc import (
    simplehc_corr_norm,
    simplehc_group_gates,
    simplehc_group_prepare,
    simplehc_group_read_base,
    simplehc_group_write,
    simplehc_group_write_and_prepare_next,
    simplehc_group_write_fused,
    simplehc_group_write_sum,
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

    def apply_group_prenormed(
        self,
        streams: torch.Tensor,
        sublayers,
        *,
        sum_streams: bool = False,
        fused: bool | None = None,
        linear: bool = False,
    ) -> torch.Tensor:
        """Run `size` pre-normed callables `fn(rms_norm(h)) -> out` using the fused SimpleHC pipeline."""
        if len(sublayers) != self.size:
            raise ValueError("expected one callable per SimpleHC sublayer")
        nh0, state = simplehc_group_prepare(
            streams, self.projection, self.alpha, self.bias, self.size, fused=fused, linear=linear
        )
        outputs: list[torch.Tensor] = [sublayers[0](nh0)]
        for index in range(1, self.size):
            nh = simplehc_corr_norm(state, index, outputs)
            outputs.append(sublayers[index](nh))
        if sum_streams:
            return simplehc_group_write_sum(state, outputs)
        return simplehc_group_write_fused(state, outputs)


def apply_simplehc_groups_prenormed(
    groups,
    x: torch.Tensor,
    sublayers,
    *,
    fused: bool | None = None,
    linear: bool = False,
) -> torch.Tensor:
    """Run all SimpleHC groups end-to-end with cross-group boundary fusion and final stream sum.

    `x` has shape `[B, T, D]` (unexpanded) or `[B, T, N, D]`. `sublayers` is a flat sequence of
    pre-normed callables `fn(rms_norm(h)) -> out` whose total length equals `sum(g.size for g in groups)`.
    Returns the final summed hidden state `[B, T, D]`.
    """
    n_groups = len(groups)
    if not n_groups:
        raise ValueError("groups must be non-empty")
    if len(sublayers) != sum(group.size for group in groups):
        raise ValueError("expected one callable per SimpleHC sublayer")
    nh0, state = simplehc_group_prepare(
        x, groups[0].projection, groups[0].alpha, groups[0].bias, groups[0].size, fused=fused, linear=linear
    )
    k = 0
    for gi, gates in enumerate(groups):
        outputs: list[torch.Tensor] = [sublayers[k](nh0)]
        k += 1
        for a in range(1, gates.size):
            nh = simplehc_corr_norm(state, a, outputs)
            outputs.append(sublayers[k](nh))
            k += 1
        if gi + 1 < n_groups:
            nxt = groups[gi + 1]
            nh0, state = simplehc_group_write_and_prepare_next(
                state, outputs, nxt.projection, nxt.alpha, nxt.bias, nxt.size, fused=fused, linear=linear
            )
    return simplehc_group_write_sum(state, outputs)


def apply_simplehc_groups_linear(
    groups,
    x: torch.Tensor,
    sublayers,
    *,
    fused: bool | None = None,
) -> torch.Tensor:
    """Controlled linear-chain fast path for standard Transformer stacks.

    Fuses deferred `d_out` accumulation directly into `CorrNorm` backward (matching
    zero-overhead single-pass traffic) while preserving full detached-sublayer safety
    and raising an explicit RuntimeError if an external gradient branch (such as an
    auxiliary loss on an intermediate sublayer output) is attached.
    """
    return apply_simplehc_groups_prenormed(groups, x, sublayers, fused=fused, linear=True)

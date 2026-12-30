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
        x, groups[0].projection, groups[0].alpha, groups[0].bias, groups[0].size,
        fused=fused, linear=linear, _defer_bases=linear and x.ndim == 3,
    )
    # Trace only the controlled, autocast linear path. An outer compiler
    # handles its own sublayer fusion.
    optimize_activations = (
        linear and state[0] == "triton" and not torch.compiler.is_compiling()
        and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
    )
    if optimize_activations:
        from flash_residuals.ops.simplehc.fast import run_corrected_sublayer, run_linear_sublayer

        weight_cache = {}

    k = 0
    for gi, gates in enumerate(groups):
        if optimize_activations:
            hub = state[1][-1] if state[0] == "triton" else None
            first = run_linear_sublayer(sublayers[k], nh0, k, weight_cache, first_hub=hub)
        else:
            first = sublayers[k](nh0)
        outputs: list[torch.Tensor] = [first]
        k += 1
        for a in range(1, gates.size):
            if optimize_activations and state[0] == "triton":
                out = run_corrected_sublayer(sublayers[k], state[1], a, outputs, k, weight_cache)
            else:
                nh = simplehc_corr_norm(state, a, outputs)
                out = run_linear_sublayer(sublayers[k], nh, k, weight_cache) if optimize_activations else sublayers[k](nh)
            outputs.append(out)
            k += 1
        if gi + 1 < n_groups:
            nxt = groups[gi + 1]
            # Only this private chain guarantees that post has exactly
            # one use and is never returned as a public intermediate.
            if optimize_activations and state[0] == "triton" and state[1][-1] is not None:
                state[1][-1].internal = True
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

    This path may fuse deferred output gradients into correction backward.
    Use `apply_simplehc_groups_prenormed` for graphs with auxiliary losses
    or shared outputs. Detected conflicting branches raise RuntimeError.
    """
    return apply_simplehc_groups_prenormed(groups, x, sublayers, fused=fused, linear=True)

"""Standalone PyTorch modules for the 6 research residual families."""

from __future__ import annotations

import torch
from torch import nn

from flash_residuals.ops.research import (
    delta_attnres,
    dual_attnres_read,
    dual_attnres_write,
    m3former_read,
    mhar_read,
    mhc_lite_step,
    tphc_sharded_step,
)


class MHCLite(nn.Module):
    """mHC-lite (arXiv:2601.05732): 4-stream Birkhoff convex combination over 24 permutation matrices."""

    def __init__(self, width: int, index: int = 0, gate_init: float = 0.01, *, fused: bool | None = None):
        super().__init__()
        self.width = width
        self.streams = 4
        self.index = index
        self.fused = fused
        self.projection = nn.Parameter(torch.empty(4 * width, 32))
        self.bias = nn.Parameter(torch.zeros(32))
        self.gates = nn.Parameter(torch.full((3,), gate_init))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        nn.init.normal_(self.projection, std=0.01)
        self.bias.zero_()
        self.bias[self.index % 4] = 1.0
        self.bias[4:8] = 1.0
        # Identity permutation is index 0 in itertools.permutations(range(4))
        self.bias[8] = 3.0

    def forward(self, streams: torch.Tensor, sublayer_fn, *, final_sum: bool = False, fused: bool | None = None):
        return mhc_lite_step(
            streams, sublayer_fn, self.projection, self.bias, self.gates,
            final_sum=final_sum, fused=self.fused if fused is None else fused,
        )


class MultiHeadAttentionResidual(nn.Module):
    """MHAR (arXiv:2607.27230): channel-partitioned multi-head depth attention."""

    def __init__(self, width: int, heads: int = 4, *, eps: float = 1e-6, fused: bool | None = None):
        super().__init__()
        if width % heads != 0:
            raise ValueError(f"width {width} must be divisible by heads {heads}")
        self.width = width
        self.heads = heads
        self.eps = eps
        self.fused = fused
        self.queries = nn.Parameter(torch.zeros(heads, width // heads))

    def forward(self, sources, *, fused: bool | None = None) -> torch.Tensor:
        return mhar_read(self.queries, sources, heads=self.heads, eps=self.eps, fused=self.fused if fused is None else fused)


class DeltaAttentionResidual(nn.Module):
    """Delta AttnRes (arXiv:2605.18855): depth attention over adjacent state deltas without delta copies."""

    def __init__(self, width: int, *, eps: float = 1e-6, fused: bool | None = None):
        super().__init__()
        self.width = width
        self.eps = eps
        self.fused = fused
        self.query = nn.Parameter(torch.zeros(width))

    def forward(self, states, *, fused: bool | None = None) -> torch.Tensor:
        return delta_attnres(self.query, states, eps=self.eps, fused=self.fused if fused is None else fused)


class DualAttentionResidual(nn.Module):
    """Dual AttnRes / DAR (arXiv:2607.18730): cross-stream depth weights + gated dual-stream write."""

    def __init__(self, width: int, *, eps: float = 1e-6, fused: bool | None = None):
        super().__init__()
        self.width = width
        self.eps = eps
        self.fused = fused
        self.query_a = nn.Parameter(torch.zeros(width))
        self.query_b = nn.Parameter(torch.zeros(width))
        self.gate_a = nn.Parameter(torch.tensor(1.0))
        self.gate_b = nn.Parameter(torch.tensor(1.0))

    def read(self, history_a, history_b, *, fused: bool | None = None):
        return dual_attnres_read(self.query_a, self.query_b, history_a, history_b, eps=self.eps, fused=self.fused if fused is None else fused)

    def write(self, state_a, state_b, update, *, fused: bool | None = None):
        return dual_attnres_write(state_a, state_b, update, self.gate_a, self.gate_b, fused=self.fused if fused is None else fused)


class M3FormerResidual(nn.Module):
    """M3Former (arXiv:2611.02436): 4-branch (Q,K,V,residual) channel-grouped depth mixing."""

    def __init__(self, width: int, num_groups: int = 4, *, eps: float = 1e-6, fused: bool | None = None):
        super().__init__()
        if width % num_groups != 0:
            raise ValueError(f"width {width} must be divisible by num_groups {num_groups}")
        self.width = width
        self.num_groups = num_groups
        self.eps = eps
        self.fused = fused
        self.queries = nn.Parameter(torch.zeros(4, num_groups, width // num_groups))
        # Zero-initialized gate recovers standard residual (`sources[-1]`) identically at step 0!
        self.residual_init_gate = nn.Parameter(torch.zeros(4))

    def forward(self, sources, *, use_init_gate: bool = True, fused: bool | None = None) -> torch.Tensor:
        return m3former_read(
            self.queries, sources, num_groups=self.num_groups,
            residual_init_gate=self.residual_init_gate if use_init_gate else None,
            eps=self.eps, fused=self.fused if fused is None else fused,
        )


class TensorParallelHyperConnection(nn.Module):
    """TPHC (arXiv:2611.23026): Tensor-Parallel sharded Hyper-Connections."""

    def __init__(self, width: int, streams: int = 4, tp_size: int = 2, index: int = 0, gate_init: float = 0.01, iterations: int = 20, *, fused: bool | None = None):
        super().__init__()
        if tp_size < 1 or width % tp_size != 0:
            raise ValueError(f"width {width} must be divisible by tp_size {tp_size}")
        self.width = width
        self.streams = streams
        self.tp_size = tp_size
        self.iterations = iterations
        self.fused = fused
        c = 2 * streams + streams * streams
        d_local = width // tp_size
        self.proj_shards = nn.ParameterList([nn.Parameter(torch.empty(streams * d_local, c)) for _ in range(tp_size)])
        self.bias = nn.Parameter(torch.zeros(c))
        self.gates = nn.Parameter(torch.full((3,), gate_init))
        with torch.no_grad():
            for p in self.proj_shards:
                nn.init.normal_(p, std=0.01)
            self.bias[index % streams] = 1.0
            self.bias[streams : 2 * streams] = 1.0
            self.bias[2 * streams :] = torch.eye(streams).flatten()

    def forward(self, streams_shards, sublayer_shard_fns, *, fused: bool | None = None):
        return tphc_sharded_step(
            streams_shards, sublayer_shard_fns, list(self.proj_shards), self.bias, self.gates,
            iterations=self.iterations, fused=self.fused if fused is None else fused,
        )

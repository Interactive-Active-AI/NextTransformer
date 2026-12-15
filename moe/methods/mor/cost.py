"""Charge the native matmuls and the causal edges among tokens actually selected."""
from dataclasses import replace

import torch

from moe import compute


def layout(config):
    if config.layers % 4:
        raise ValueError("MoR requires a depth divisible by four")
    n = config.layers // 4
    return range(n), range(n, 2*n), range(3*n, 4*n)


def capacities(length):
    # Complementary rounding keeps precisely two visits per input at formal length.
    second = max(1, round(2 * length / 3))
    return length, second, max(1, length - second)


def variable_edges(config, positions):
    _, core, _ = layout(config)
    short = sum(config.window(i) >= 0 for i in core)
    n = positions.size(1)
    first_key = torch.searchsorted(positions.contiguous(), positions - config.sliding_window + 1)
    return short * (positions.size(0) * n * (n+1) // 2 - first_key.sum())


def measure(config, tokens, seed):
    length = config.sequence_len
    front, core, back = layout(config)
    counts = capacities(length)
    if sum(counts) != 2 * length:
        raise ValueError("MoR cost measurement requires at least two tokens")
    # Equal aggregate block-token visits, with the same projections in every native block.
    reference = replace(config, method="baseline", options=(), layers=1)
    measured = compute.measure(reference, tokens, seed)
    router = torch.nn.Linear(config.width, 1, bias=False)
    x = torch.ones(min(tokens, length), config.width, requires_grad=True)
    gate_cost = compute._count(lambda: router(x).sum().backward()) / x.size(0)
    outer_and_blocks = measured["matmul_per_token"] + (config.layers-1)*measured["per_block"][0]
    matmul = outer_and_blocks + gate_cost * (2*length + counts[1]) / length

    fixed_edges = sum(compute.attention_edges(length, config.window(i)) for i in (*front, *core, *back))
    lower = upper = 0
    for n in counts[1:]:
        for i in core:
            window = config.window(i)
            if window < 0:
                fixed_edges += compute.attention_edges(n, -1)
                continue
            # Any two selected positions in the same window-sized partition form an edge.
            # Equal occupancy minimizes the sum of the triangular within-partition counts.
            bins = (length + window) // (window + 1)
            q, r = divmod(n, bins)
            lower += (bins-r)*compute.attention_edges(q, -1) + r*compute.attention_edges(q+1, -1)
            upper += compute.attention_edges(n, window)
    scale = 12 * config.heads * config.head_dim / length
    fixed = matmul + fixed_edges * scale
    return dict(matmul_per_token=matmul, attention_per_token=(fixed_edges+upper)*scale,
                flops_per_token=fixed+upper*scale, fixed_flops_per_token=fixed,
                minimum_flops_per_token=fixed+lower*scale, per_block=None,
                tokens_measured=measured["tokens_measured"])

"""Compare algorithmic main terms. This diagnostic does not issue an admission record."""
import argparse
import json

import torch
from torch import nn

from moe import compute
from moe.model import Attention
from moe.plugins import config_for
from . import DeltaMixer


def estimate(config):
    """Use the track's 3x forward matmul convention; 4K edges only on softmax layers.

    The recurrent rule charges three head-local K-by-V contractions per token:
    read at the erase key, write an outer product, and read at the query.
    The window-independent core cost is distinct from implementation overheads
    (e.g. a chunk kernel's triangular solve). Count all four depthwise conv taps.
    """
    if config.method not in ("gdn2", "gated_deltanet", "kda_plus", "kda_plus_sym"):
        raise ValueError("expected a gated delta plugin configuration")
    base = compute.analytic(config)
    short = config.layers - len(config.long_layers)
    with torch.device("meta"):
        delta = DeltaMixer(config)
        attention = Attention(config, 0)
    def linear_cost(module):
        return 6 * sum(m.weight.numel() for m in module.modules() if isinstance(m, nn.Linear))

    shared_cost = base["total"] - base["attention_kernel"] - short * linear_cost(attention)
    edges = sum(compute.attention_edges(config.sequence_len, config.window(i)) for i in config.long_layers)
    retained_attention = 12 * config.heads * config.head_dim * edges / config.sequence_len
    projections = short * linear_cost(delta)
    convolution = short * 6 * delta.conv_weight.numel()
    recurrence = short * 18 * config.heads * config.head_dim ** 2
    estimated = shared_cost + retained_attention + projections + convolution + recurrence
    return dict(reference_shape_flops_per_token=base["total"], retained_matmuls=shared_cost,
                retained_softmax=retained_attention, delta_projections=projections,
                delta_convolution=convolution, delta_recurrence=recurrence,
                research_flops_per_token=estimated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", default="d768-240tpp")
    track = parser.parse_args().track
    print(json.dumps({m: estimate(config_for(m, track)) for m in ("gated_deltanet", "gdn2")}, indent=2))

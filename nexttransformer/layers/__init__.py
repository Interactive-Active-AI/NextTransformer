"""Reusable PyTorch layers with the Dense reference equations and initialization."""

import math

import torch
from torch import nn

from nexttransformer.models.backbone import GPT, GPTConfig, norm
from nexttransformer.models.backbone import CausalSelfAttention as _Attention
from nexttransformer.models.residual import (
    HyperConnection,
    ManifoldHyperConnection,
    depth_attention,
)

__all__ = ["AttentionResidual", "CausalSelfAttention", "HyperConnections", "ManifoldHyperConnections"]


def _positive(**values):
    for name, value in values.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")


class _Connect:
    def _initialize(self, width):
        if type(self.index) is not int or self.index < 0 or not 0 < self.gate_init < math.inf:
            raise ValueError("expected a nonnegative sublayer index and a finite positive gate_init")
        self.width = width
        self.reset_parameters()

    def expand(self, x):
        """Replicate [batch, time, width] as a view of the initial residual streams."""
        if x.ndim != 3 or x.size(-1) != self.width:
            raise ValueError("expected [batch, time, width]")
        return x.unsqueeze(2).expand(-1, -1, self.streams, -1)

    def forward(self, streams, branch, *args, **kwargs):
        """Run a caller-owned sublayer. It owns pre-normalization and any sequence mask."""
        if streams.ndim != 4 or streams.shape[2:] != (self.streams, self.width):
            raise ValueError("expected [batch, time, streams, width]")
        x, residual, weights = self.read(streams)
        output = branch(x, *args, **kwargs)
        if not torch.is_tensor(output) or output.shape != x.shape:
            raise ValueError("branch must return a tensor with the input shape")
        return self.write(residual, output, weights)


class HyperConnections(_Connect, HyperConnection):
    """One dynamic hyper-connection per sublayer. Sum the final streams along dim 2."""

    def __init__(self, width, *, streams=4, index=0, gate_init=0.01):
        _positive(width=width, streams=streams)
        super().__init__(width, streams, index, gate_init)
        self._initialize(width)


class ManifoldHyperConnections(_Connect, ManifoldHyperConnection):
    """One manifold-constrained hyper-connection with the reference Sinkhorn projection."""

    def __init__(self, width, *, streams=4, index=0, gate_init=0.01, iterations=20):
        _positive(width=width, streams=streams, iterations=iterations)
        super().__init__(width, streams, index, gate_init, iterations)
        self._initialize(width)


class AttentionResidual(nn.Module):
    """One AttnRes depth read. The caller owns the block sums and their boundaries."""

    def __init__(self, width):
        super().__init__()
        _positive(width=width)
        self.query = nn.Parameter(torch.zeros(width))

    def forward(self, sources):
        """Read a nonempty sequence of equally shaped [batch, time, width] tensors."""
        if torch.is_tensor(sources) or not sources:
            raise ValueError("pass a nonempty list or tuple of source tensors")
        shape = sources[0].shape
        if len(shape) != 3 or shape[-1] != self.query.numel() or any(x.shape != shape for x in sources):
            raise ValueError("every source must have the same [batch, time, width] shape")
        return depth_attention(self.query, sources, [norm(x) for x in sources])


class CausalSelfAttention(_Attention):
    """Native RoPE and QK normalization with a causal mask. No VE or persistent KV state."""

    def __init__(self, width, heads, *, kv_heads=None, window=None):
        kv_heads = heads if kv_heads is None else kv_heads
        _positive(width=width, heads=heads, kv_heads=kv_heads)
        if window is not None:
            _positive(window=window)
        if width % (2 * heads) or heads % kv_heads:
            raise ValueError("need even head width and heads divisible by kv_heads")
        # The first sublayer of a two-layer shell has no VE gate.
        super().__init__(GPTConfig(n_embd=width, n_head=heads, n_kv_head=kv_heads, n_layer=2), 0)
        self.window = window
        self.reset_parameters()

    def reset_parameters(self):
        bound = math.sqrt(3 / self.n_embd)
        for projection in (self.c_q, self.c_k, self.c_v):
            nn.init.uniform_(projection.weight, -bound, bound)
        nn.init.zeros_(self.c_proj.weight)

    def forward(self, x):
        """Map [batch, time, width] to the same shape. A window includes the current token."""
        if x.ndim != 3 or x.size(-1) != self.n_embd or not x.size(1):
            raise ValueError("expected nonempty [batch, time, width]")
        rope = GPT._precompute_rotary_embeddings(self, x.size(1), self.head_dim, device=x.device)
        left = -1 if self.window is None else self.window - 1
        return super().forward(x, None, tuple(t.to(x.dtype) for t in rope), (left, 0), None)

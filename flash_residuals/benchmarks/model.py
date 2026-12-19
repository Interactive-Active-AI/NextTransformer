"""Minimal standalone Transformer LM for benchmarking and parity-testing flash_residuals.

Zero dependency on any external training framework: uses PyTorch SDPA + MLP blocks
and dispatches residual connections through a pluggable registry so new residual
families (HC, mHC, SimpleHC, iHC, MoRE, etc.) can be evaluated under identical conditions.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from flash_residuals.modules.hc import HyperConnection
from flash_residuals.ops.common import rms_norm
from flash_residuals.modules.mhc import ManifoldHyperConnection
from flash_residuals.modules.simplehc import SimpleHCGroupGates, apply_simplehc_groups_prenormed
from flash_residuals.ops.simplehc import simplehc_group_sizes


class CausalSelfAttention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(b, t, d))


class MLP(nn.Module):
    def __init__(self, width: int, mlp_width: int):
        super().__init__()
        self.fc1 = nn.Linear(width, mlp_width, bias=False)
        self.fc2 = nn.Linear(mlp_width, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)).square())


class BenchmarkTransformerLM(nn.Module):
    """Standalone Transformer LM supporting pluggable residual connection backends."""

    SUPPORTED_METHODS = (
        "dense",
        "hc",
        "mhc_torch",
        "mhc_fast",
        "simplehc_torch",
        "simplehc_fast",
    )

    def __init__(
        self,
        *,
        method: str = "dense",
        width: int = 1536,
        layers: int = 23,
        heads: int | None = None,
        mlp_width: int | None = None,
        vocab_size: int = 32768,
        streams: int = 4,
        group_size: int = 4,
    ):
        super().__init__()
        if method not in self.SUPPORTED_METHODS:
            raise ValueError(f"Unknown method {method!r}; choose from {self.SUPPORTED_METHODS}")
        self.method = method
        self.width = width
        self.layers = layers
        self.streams = streams
        self.group_size = group_size
        heads = heads or (width // 128)
        mlp_width = mlp_width or (4 * width)

        self.embed = nn.Embedding(vocab_size, width)
        self.attns = nn.ModuleList([CausalSelfAttention(width, heads) for _ in range(layers)])
        self.mlps = nn.ModuleList([MLP(width, mlp_width) for _ in range(layers)])
        self.lm_head = nn.Linear(width, vocab_size, bias=False)

        n_sublayers = 2 * layers
        if method == "hc":
            self.residual_maps = nn.ModuleList(
                [HyperConnection(width, streams=streams, index=k) for k in range(n_sublayers)]
            )
        elif method in ("mhc_torch", "mhc_fast"):
            self.residual_maps = nn.ModuleList(
                [ManifoldHyperConnection(width, streams=streams, index=k) for k in range(n_sublayers)]
            )
        elif method in ("simplehc_torch", "simplehc_fast"):
            sizes = simplehc_group_sizes(n_sublayers, group_size)
            self.residual_maps = nn.ModuleList(
                [SimpleHCGroupGates(width, streams=streams, size=s) for s in sizes]
            )
        else:
            self.residual_maps = nn.ModuleList()

    def _run_sublayer(self, h: torch.Tensor, k: int, *, prenormed: bool) -> torch.Tensor:
        x = h if prenormed else (rms_norm(h) if self.method == "dense" else F.rms_norm(h, (self.width,)))
        return self.attns[k // 2](x) if k % 2 == 0 else self.mlps[k // 2](x)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None) -> torch.Tensor:
        x = F.rms_norm(self.embed(idx), (self.width,))
        if torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))

        if self.method == "dense":
            for k in range(2 * self.layers):
                x = x + self._run_sublayer(x, k, prenormed=False)
            hidden = x
        elif self.method == "hc":
            streams = x[:, :, None, :].expand(-1, -1, self.streams, -1)
            for k, hc in enumerate(self.residual_maps):
                h, mixed, weights = hc.read(streams)
                out = self._run_sublayer(h, k, prenormed=False)
                streams = hc.write(mixed, out, weights)
            hidden = streams.sum(dim=2).to(x.dtype)
        elif self.method == "mhc_torch":
            streams = x[:, :, None, :].expand(-1, -1, self.streams, -1)
            for k, mhc in enumerate(self.residual_maps):
                h, mixed, weights = mhc.read(streams, fused=False)
                out = self._run_sublayer(h, k, prenormed=False)
                streams = mhc.write(mixed, out, weights, fused=False)
            hidden = streams.sum(dim=2).to(x.dtype)
        elif self.method == "mhc_fast":
            streams = x[:, :, None, :].expand(-1, -1, self.streams, -1)
            last_k = len(self.residual_maps) - 1
            for k, mhc in enumerate(self.residual_maps):
                nh, state, weights = mhc.read_pre_norm(streams)
                out = self._run_sublayer(nh, k, prenormed=True)
                if k == last_k:
                    hidden = mhc.mix_write_sum(state, out, weights)
                else:
                    streams = mhc.mix_write(state, out, weights)
        elif self.method == "simplehc_torch":
            streams = x[:, :, None, :].expand(-1, -1, self.streams, -1)
            k = 0
            for gates in self.residual_maps:
                fns = [
                    (lambda h, idx_k=k + a: self._run_sublayer(h, idx_k, prenormed=False))
                    for a in range(gates.size)
                ]
                streams = gates.apply_group(streams, fns)
                k += gates.size
            hidden = streams.sum(dim=2).to(x.dtype)
        elif self.method == "simplehc_fast":
            fns = [
                (lambda h, idx_k=k: self._run_sublayer(h, idx_k, prenormed=True))
                for k in range(2 * self.layers)
            ]
            hidden = apply_simplehc_groups_prenormed(self.residual_maps, x, fns)
        else:
            raise AssertionError(self.method)

        logits = self.lm_head(F.rms_norm(hidden, (self.width,)))
        if targets is None:
            return logits
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

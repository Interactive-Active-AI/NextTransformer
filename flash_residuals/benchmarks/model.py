"""Minimal standalone Transformer LM for benchmarking and parity-testing flash_residuals.

Zero dependency on any external training framework: uses PyTorch SDPA + MLP blocks
and dispatches residual connections through a pluggable registry so all residual
families (HC, mHC, SimpleHC, AttnRes, MSAR, ButterflyRes, etc.) can be evaluated
under identical conditions.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from flash_residuals.modules.attnres import AttentionResidualRead, MultiQueryAttentionResidualRead
from flash_residuals.modules.butterfly_res import ButterflyReadout, ButterflySublayer
from flash_residuals.modules.gated import GatedResidual
from flash_residuals.modules.hc import HyperConnection
from flash_residuals.modules.ihc import IdentityHyperConnection, apply_ihc_prenormed
from flash_residuals.modules.mhc import ManifoldHyperConnection, SinglePassMHC
from flash_residuals.modules.msar import DepthRead as MsarDepthRead
from flash_residuals.modules.msar import TemporalAugmentation as MsarTemporalAugmentation
from flash_residuals.modules.simplehc import SimpleHCGroupGates, apply_simplehc_groups_linear
from flash_residuals.ops.common import rms_norm
from flash_residuals.ops.hc import hc_mix_write_fast, hc_mix_write_sum_fast, hc_read_pre_norm_fast
from flash_residuals.ops.mhc import can_use_single_pass_mhc_triton
from flash_residuals.ops.msar import completed_read as msar_completed_read
from flash_residuals.ops.msar import completed_read_fused as msar_completed_read_fused
from flash_residuals.ops.msar import merge_partial_fused as msar_merge_partial_fused
from flash_residuals.ops.msar import merge_partial as msar_merge_partial
from flash_residuals.ops.msar import source_key as msar_source_key
from flash_residuals.ops.simplehc import simplehc_group_sizes
from flash_residuals.utils.precision import HAS_TRITON, is_cuda_bf16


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

    def forward_qkv(self, xq: torch.Tensor, xk: torch.Tensor, xv: torch.Tensor) -> torch.Tensor:
        b, t, d = xq.shape
        wq, wk, wv = self.qkv.weight.chunk(3, dim=0)
        q = F.linear(xq, wq).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = F.linear(xk, wk).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = F.linear(xv, wv).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(b, t, d))


class MLP(nn.Module):
    def __init__(self, width: int, mlp_width: int):
        super().__init__()
        self.fc1 = nn.Linear(width, mlp_width, bias=False)
        self.fc2 = nn.Linear(mlp_width, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)).square())


def _depth_group_boundaries(layers: int, block_size: int = 3) -> set[int]:
    """Return 0-based layer indices that end a depth group (e.g. 23 layers -> 3,3,3,3,3,3,3,2)."""
    bounds = set()
    idx = block_size - 1
    while idx < layers - 1:
        bounds.add(idx)
        idx += block_size
    bounds.add(layers - 1)
    return bounds


class BenchmarkTransformerLM(nn.Module):
    """Standalone Transformer LM supporting pluggable residual connection backends."""

    SUPPORTED_METHODS = (
        "dense",
        "hc",
        "hc_torch",
        "hc_fast",
        "mhc_torch",
        "mhc_fast",
        "simplehc_torch",
        "simplehc_fast",
        "ihc_torch",
        "ihc_fast",
        "attnres_torch",
        "attnres_fast",
        "msar_torch",
        "msar_fast",
        "butterfly_res_torch",
        "butterfly_res_fast",
        "gated_torch",
        "gated_fast",
        "single_pass_mhc_torch",
        "single_pass_mhc_fast",
        "mq_attnres_torch",
        "mq_attnres_fast",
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
        heads = width // 128 if heads is None else heads
        if heads < 1 or width % heads or min(layers, streams, group_size) < 1:
            raise ValueError("Need positive layer, stream and group counts and a positive head count dividing width")
        mlp_width = mlp_width or (4 * width)

        self.embed = nn.Embedding(vocab_size, width)
        self.attns = nn.ModuleList([CausalSelfAttention(width, heads) for _ in range(layers)])
        self.mlps = nn.ModuleList([MLP(width, mlp_width) for _ in range(layers)])
        self.lm_head = nn.Linear(width, vocab_size, bias=False)

        n_sublayers = 2 * layers
        self.residual_maps = nn.ModuleList()
        self.msar_temporals = nn.ModuleList()
        self.butterfly_readout: ButterflyReadout | None = None

        if method in ("hc", "hc_torch", "hc_fast"):
            fused = False if method == "hc_torch" else True
            self.residual_maps = nn.ModuleList(
                [HyperConnection(width, streams=streams, index=k, fused=fused) for k in range(n_sublayers)]
            )
        elif method in ("mhc_torch", "mhc_fast"):
            # A fast benchmark must fail if Triton cannot run, never time the reference path.
            self.residual_maps = nn.ModuleList(
                [ManifoldHyperConnection(width, streams=streams, index=k, fused=method == "mhc_fast")
                 for k in range(n_sublayers)]
            )
        elif method in ("simplehc_torch", "simplehc_fast"):
            sizes = simplehc_group_sizes(n_sublayers, group_size)
            self.residual_maps = nn.ModuleList(
                [SimpleHCGroupGates(width, streams=streams, size=s) for s in sizes]
            )
        elif method in ("ihc_torch", "ihc_fast"):
            self.residual_maps = nn.ModuleList(
                [IdentityHyperConnection(width, streams=streams, fused=method == "ihc_fast")
                 for _ in range(n_sublayers)]
            )
        elif method in ("attnres_torch", "attnres_fast"):
            fused = method == "attnres_fast"
            self._attnres_bounds = _depth_group_boundaries(layers, block_size=3)
            self.residual_maps = nn.ModuleList(
                [AttentionResidualRead(width, fused=fused) for _ in range(n_sublayers + 1)]
            )
        elif method in ("msar_torch", "msar_fast"):
            fused = method == "msar_fast"
            self._msar_bounds = _depth_group_boundaries(layers, block_size=3)
            # One temporal augmentation per completed source (embedding + each depth group except final)
            n_groups = len(self._msar_bounds)
            self.msar_temporals = nn.ModuleList(
                [MsarTemporalAugmentation(width, fused=fused) for _ in range(n_groups)]
            )
            # Depth reads for every sublayer except first attention (k=0 reads embedding directly)
            self.residual_maps = nn.ModuleList(
                [MsarDepthRead(width) for _ in range(n_sublayers)]
            )
        elif method in ("butterfly_res_torch", "butterfly_res_fast"):
            fused = method == "butterfly_res_fast"
            bf_groups = max(1, width // 64)
            bf_streams = 8
            self._bf_groups = bf_groups
            self._bf_streams = bf_streams
            self.residual_maps = nn.ModuleList(
                [
                    ButterflySublayer(
                        width,
                        groups=bf_groups,
                        streams=bf_streams,
                        n_roles=3 if (k % 2 == 0) else 1,
                        rank=56,
                        reverse_bf=(k % 2 == 1),
                        fused=fused,
                    )
                    for k in range(n_sublayers)
                ]
            )
            self.butterfly_readout = ButterflyReadout(width, groups=bf_groups, streams=bf_streams, fused=fused)
        elif method in ("gated_torch", "gated_fast"):
            fused = method == "gated_fast"
            self.residual_maps = nn.ModuleList(
                [GatedResidual(width, streams=streams, rank=64, fuse_read=fused, fuse_write=fused, save_read_gate=False) for _ in range(n_sublayers)]
            )
            self.gated_head = GatedResidual(width, streams=streams, rank=64, read_only=True, fuse_read=fused, save_read_gate=False)
        elif method in ("single_pass_mhc_torch", "single_pass_mhc_fast"):
            sp_mode = "fuse_all" if method == "single_pass_mhc_fast" else "ref"
            self.sp_mhc = SinglePassMHC(width, n_sublayers, streams=streams, pre_norm=True, mode=sp_mode)
        elif method in ("mq_attnres_torch", "mq_attnres_fast"):
            fused = method == "mq_attnres_fast"
            self._attnres_bounds = _depth_group_boundaries(layers, block_size=3)
            self.residual_maps = nn.ModuleList(
                [
                    MultiQueryAttentionResidualRead(
                        width, num_queries=(3 if k % 2 == 0 and k < n_sublayers else 1),
                        num_groups=1, normalize_values=True, fused=fused,
                    )
                    for k in range(n_sublayers + 1)
                ]
            )

    def _run_sublayer(self, h: torch.Tensor, k: int, *, prenormed: bool) -> torch.Tensor:
        x = h if prenormed else (rms_norm(h) if self.method == "dense" else F.rms_norm(h, (self.width,)))
        return self.attns[k // 2](x) if k % 2 == 0 else self.mlps[k // 2](x)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None) -> torch.Tensor:
        x = F.rms_norm(self.embed(idx), (self.width,))
        if torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))

        if self.method.endswith("_fast") and not (HAS_TRITON and is_cuda_bf16(x) and x.numel()):
            raise ValueError(f"fused {self.method} requires nonempty CUDA BF16 activations and Triton")

        if self.method == "dense":
            for k in range(2 * self.layers):
                x = x + self._run_sublayer(x, k, prenormed=False)
            hidden = x

        elif self.method == "hc_fast":
            streams = x[:, :, None, :].expand(-1, -1, self.streams, -1).contiguous()
            last_k = len(self.residual_maps) - 1
            for k, hc in enumerate(self.residual_maps):
                nh, state, weights = hc_read_pre_norm_fast(
                    streams, hc.dynamic_alpha, hc.dynamic_beta,
                    hc.static_alpha, hc.static_beta, hc.alpha_scale, hc.beta_scale,
                )
                out = self._run_sublayer(nh, k, prenormed=True)
                if k == last_k:
                    hidden = hc_mix_write_sum_fast(state, out, weights)
                else:
                    streams = hc_mix_write_fast(state, out, weights)

        elif self.method in ("hc", "hc_torch"):
            fused = self.method == "hc"
            streams = x[:, :, None, :].expand(-1, -1, self.streams, -1).contiguous()
            for k, hc in enumerate(self.residual_maps):
                h, mixed, weights = hc.read(streams, fused=fused)
                out = self._run_sublayer(h, k, prenormed=False)
                streams = hc.write(mixed, out, weights, fused=fused)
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
            hidden = apply_simplehc_groups_linear(self.residual_maps, x, fns, fused=True)

        elif self.method == "ihc_torch":
            streams = x[:, :, None, :].expand(-1, -1, self.streams, -1)
            for k, ihc in enumerate(self.residual_maps):
                h, post = ihc.read(streams, fused=False)
                out = self._run_sublayer(h, k, prenormed=False)
                streams = ihc.write(streams, out, post, fused=False)
            hidden = streams.sum(dim=2).to(x.dtype)

        elif self.method == "ihc_fast":
            fns = [
                (lambda h, idx_k=k: self._run_sublayer(h, idx_k, prenormed=True))
                for k in range(2 * self.layers)
            ]
            hidden = apply_ihc_prenormed(self.residual_maps, x, fns, fused=True)

        elif self.method in ("attnres_torch", "attnres_fast"):
            fused = self.method == "attnres_fast"
            completed = [x]
            completed_keys = [rms_norm(x, fused=fused)]
            partial: torch.Tensor | None = None
            k = 0
            for layer_idx in range(self.layers):
                for _sub in range(2):
                    if partial is None:
                        sources, keys = completed, completed_keys
                    else:
                        sources = completed + [partial]
                        keys = completed_keys + [rms_norm(partial, fused=fused)]
                    h = self.residual_maps[k](sources, keys, fused=fused)
                    out = self._run_sublayer(h, k, prenormed=False)
                    partial = out if partial is None else (partial + out)
                    k += 1
                if layer_idx in self._attnres_bounds:
                    completed.append(partial)
                    completed_keys.append(rms_norm(partial, fused=fused))
                    partial = None
            hidden = self.residual_maps[k](completed, completed_keys, fused=fused)

        elif self.method in ("msar_torch", "msar_fast"):
            fused = self.method == "msar_fast"
            # Initial embedding source augmented into 4 streams
            src0 = self.msar_temporals[0](x, fused=fused)
            completed = [src0]
            completed_keys = None if fused else [msar_source_key(src0)]
            partial_raw: torch.Tensor | None = None
            group_idx = 0
            # Partition layers into depth groups for batched completed_read per group
            layer_idx = 0
            while layer_idx < self.layers:
                group_layers = []
                while layer_idx < self.layers:
                    group_layers.append(layer_idx)
                    is_bound = layer_idx in self._msar_bounds
                    layer_idx += 1
                    if is_bound:
                        break
                # Sublayer indices in this depth group that use depth attention
                sub_ks = [2 * li + s for li in group_layers for s in (0, 1)]
                read_ks = [sk for sk in sub_ks if sk > 0]
                if read_ks:
                    qs = torch.stack([self.residual_maps[sk].query for sk in read_ks], dim=0)
                    if fused:
                        comp_vals, comp_lse = msar_completed_read_fused(qs, completed)
                    else:
                        comp_vals, comp_lse = msar_completed_read(qs, completed, completed_keys, fused=False)
                else:
                    comp_vals = comp_lse = None
                q_pos = 0
                for sk in sub_ks:
                    if sk == 0:
                        h = x
                    else:
                        cv = comp_vals[q_pos]
                        cl = comp_lse[q_pos]
                        if partial_raw is not None:
                            if fused:
                                streams_h = msar_merge_partial_fused(cv, cl, self.residual_maps[sk].query, partial_raw)
                            else:
                                p_streams = partial_raw[:, :, None, :].expand(-1, -1, 4, -1)
                                streams_h = msar_merge_partial(cv, cl, p_streams, msar_source_key(p_streams), self.residual_maps[sk].query)
                        else:
                            streams_h = cv
                        h = self.residual_maps[sk](streams_h)
                        q_pos += 1
                    out = self._run_sublayer(h, sk, prenormed=False)
                    if sk == 2 * self.layers - 1:
                        hidden = h + out
                    else:
                        partial_raw = out if partial_raw is None else (partial_raw + out)
                group_idx += 1
                if group_idx < len(self.msar_temporals) and partial_raw is not None:
                    src_g = self.msar_temporals[group_idx](partial_raw, fused=fused)
                    completed.append(src_g)
                    if not fused:
                        completed_keys.append(msar_source_key(src_g))
                    partial_raw = None

        elif self.method in ("butterfly_res_torch", "butterfly_res_fast"):
            fused = self.method == "butterfly_res_fast"
            b, t, d = x.shape
            g, n, dh = self._bf_groups, self._bf_streams, d // self._bf_groups
            streams = x.view(b, t, g, 1, dh).expand(b, t, g, n, dh).contiguous()
            pre_stats = None
            last_k = len(self.residual_maps) - 1
            for k, bf in enumerate(self.residual_maps):
                read_out, fb = bf.read(streams, pre_stats=pre_stats, fused=fused)
                if k % 2 == 0:
                    hq, hk, hv = read_out
                    out = self.attns[k // 2].forward_qkv(
                        F.rms_norm(hq, (d,)), F.rms_norm(hk, (d,)), F.rms_norm(hv, (d,))
                    )
                else:
                    out = self.mlps[k // 2](F.rms_norm(read_out, (d,)))
                next_k = self.residual_maps[k + 1].K if (fused and k < last_k) else None
                streams, pre_stats = bf.write(streams, out, fb, next_k=next_k, fused=fused)
            hidden = self.butterfly_readout(streams)
        elif self.method in ("gated_torch", "gated_fast"):
            streams = x[:, :, None, :].expand(-1, -1, self.streams, -1).contiguous()
            for k, gr in enumerate(self.residual_maps):
                h, gw = gr.read(streams)
                out = self._run_sublayer(h, k, prenormed=True)
                streams = gr.write(streams, out, gw)
            hidden, _ = self.gated_head.read(streams)

        elif self.method in ("single_pass_mhc_torch", "single_pass_mhc_fast"):
            streams = x[:, :, None, :].expand(-1, -1, self.streams, -1).contiguous()
            u, st, w_curr, w_next = self.sp_mhc.init_sublayer(streams)
            if self.method == "single_pass_mhc_fast" and not can_use_single_pass_mhc_triton(
                streams, u, w_curr[1], w_curr[2], w_next[0]
            ):
                raise ValueError("fused single-pass mHC does not support this layout")
            n_sub = 2 * self.layers
            for k in range(n_sub - 1):
                y = self._run_sublayer(u, k, prenormed=True)
                st, u, w_next2 = self.sp_mhc.step_sublayer(k, st, y, w_curr, w_next)
                w_curr, w_next = w_next, w_next2
            y_last = self._run_sublayer(u, n_sub - 1, prenormed=True)
            hidden = self.sp_mhc.final_readout(st, y_last, w_curr)

        elif self.method in ("mq_attnres_torch", "mq_attnres_fast"):
            completed = [x]
            partial = None
            for layer_idx in range(self.layers):
                sources = completed if partial is None else [*completed, partial]
                qkv_in = self.residual_maps[2 * layer_idx](sources)  # [3, B, T, D]
                out = self.attns[layer_idx].forward_qkv(qkv_in[0], qkv_in[1], qkv_in[2])
                partial = out if partial is None else (partial + out)
                sources = [*completed, partial]
                h_mlp = self.residual_maps[2 * layer_idx + 1](sources)[0]
                out = self.mlps[layer_idx](h_mlp)
                partial = partial + out
                if layer_idx in self._attnres_bounds:
                    completed.append(partial)
                    partial = None
            hidden = self.residual_maps[-1](completed)[0]

        else:
            raise AssertionError(self.method)

        logits = self.lm_head(F.rms_norm(hidden, (self.width,)))
        if targets is None:
            return logits
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

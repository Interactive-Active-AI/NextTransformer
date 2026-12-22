"""The patched methods. Each keeps its original as the fallback for everything outside the fast path."""
import sys

import torch
import torch.nn.functional as F

from nanochat.common import COMPUTE_DTYPE
from nanochat.flash_attention import flash_attn
from nexttransformer.models import backbone, lm, residual, sparse
from nexttransformer.models.config import HYBRID, LINEAR, LOOPED, MLA, SPARSE
from nexttransformer.models.registry import PLUGIN_METHODS
from nexttransformer.runtime.speedups import _count
from nexttransformer.runtime.speedups.embed import Lookup
from nexttransformer.runtime.speedups.hyper import (HcReadMix, HyperWrite, MhcGatingSinkhorn, MhcReadMix,
                                                    NormDualProj, NormProj, SinkhornKnopp)
from nexttransformer.runtime.speedups.kernels import (AddMixNorm, AddNorm, CappedCrossEntropy, DepthMix, DepthWeights,
                                                      GradSum, MixNorm, Projections, ReluSquare, ResidualLinear,
                                                      ResidualMix, RMSNorm, RopeNormScale, ValueResidual, WeightCast,
                                                      WideLinear)

MAX_ROW = 8192
MAX_DEPTH_ROW = 8160  # ATen's single-warp vectorized BF16 sum(-1) limit: div_up(D, 32) < 256


def bf16(x):
    return x.is_cuda and x.dtype == torch.bfloat16


def fast_norm(x):
    n = x.shape[-1]
    if bf16(x) and n % 4 == 0 and n <= MAX_ROW and x.is_contiguous() and x.data_ptr() % 16 == 0:
        _count("norm")
        return RMSNorm.apply(x)
    return ORIGINAL["norm"](x)


def wide_row(x):
    """Rows the fused add and norm kernels take; narrower ones are not worth another specialization."""
    n = x.shape[-1]
    return bf16(x) and n % 4 == 0 and 128 < n <= MAX_ROW and x.is_contiguous() and x.data_ptr() % 16 == 0


def add_norm(x, d):
    """x+d, norm(x+d)"""
    if wide_row(x) and bf16(d) and d.shape == x.shape and d.is_contiguous() and d.data_ptr() % 16 == 0:
        _count("addnorm")
        return AddNorm.apply(x, d)
    s = x+d
    return s, backbone.norm(s)


def block_forward(self, x, ve, cos_sin, window_size, kv_cache, normed=None, split_residual=False):
    if kv_cache is not None: return ORIGINAL["block"](self, x, ve, cos_sin, window_size, kv_cache)
    s, y = add_norm(x, self.attn(backbone.norm(x) if normed is None else normed, ve, cos_sin, window_size, kv_cache))
    if MERGE[0] and type(self.mlp) in (backbone.MLP, lm.FlexibleMLP) and wide_row(y) and torch.is_grad_enabled():
        h = relu_square(self.mlp.c_fc(y))
        return ResidualLinear.apply(s, h, self.mlp.c_proj.weight, update_cast(self.mlp.c_proj, h))
    m = self.mlp(y)
    if split_residual:
        return s, m
    return s+m


UPDATE = [0]  # counts optimizer updates; casts of an earlier update are stale


def set_step(self, step):
    UPDATE[0] += 1
    return ORIGINAL["set_step"](self, step)


def update_cast(linear, x):
    """The BF16 copy of an FP32 weight, made once per update."""
    w = linear.weight
    key = UPDATE[0], w._version
    cached = linear.__dict__.get("_update_cast")
    if cached is None or cached[0] != key:
        cached = linear.__dict__["_update_cast"] = key, w.detach().to(x.dtype)
    _count("weights")
    return cached[1]


def cast_weight(linear, x):
    """linear.weight.to(x.dtype), cast once per update."""
    if "linear" not in ORIGINAL or linear.weight.dtype != torch.float32: return linear.weight.to(x.dtype)
    return WeightCast.apply(linear.weight, update_cast(linear, x))


def wide_weight(w):
    """Shapes the FP32-output GEMM takes; the gates' few rows and columns are not worth it."""
    return w.dtype == torch.float32 and w.shape[0] % 64 == 0 and w.shape[1] % 64 == 0


def linear_forward(self, x):
    if not (self.training and torch.is_grad_enabled() and self.weight.requires_grad and bf16(x)):
        return ORIGINAL["linear"](self, x)
    if MERGE[0] and wide_weight(self.weight): return WideLinear.apply(x, self.weight, update_cast(self, x))
    return F.linear(x, cast_weight(self, x))


MERGE = [False]


def projections(self, x, channels, sole_reader=True):
    """q, k, v and the value gate's logits (None without `channels`), all from x.

    `sole_reader`: nothing else in the layer reads x. Another reader's gradient would arrive between
    these paths in eager, so they cannot be added ahead of it.
    """
    gate = self.ve_gate if channels else None
    linears = (self.c_q, self.c_k, self.c_v)
    if not (sole_reader and self.training and torch.is_grad_enabled() and bf16(x) and x.is_contiguous()):
        return (*(f(x) for f in linears), gate(x[..., :channels]) if channels else None)
    _count("projections")
    if MERGE[0] and all(wide_weight(f.weight) for f in linears):
        casts = (*(update_cast(f, x) for f in linears), update_cast(gate, x) if channels else None)
        out = Projections.apply(x, *(f.weight for f in linears), gate.weight if channels else None, channels, casts)
    else:
        out = Projections.apply(x, *(cast_weight(f, x) for f in linears), cast_weight(gate, x) if channels else None, channels, None)
    return out if channels else (*out, None)


def rope_norm_scale(z, cos, sin):
    """norm(apply_rotary_emb(z, cos, sin))*1.2"""
    if bf16(z) and z.ndim == 4 and z.shape[-1] == 128 and z.is_contiguous() and cos.is_contiguous() and sin.is_contiguous():
        _count("attention")
        return RopeNormScale.apply(z, cos, sin, 1.2)
    return backbone.norm(backbone.apply_rotary_emb(z, cos, sin))*1.2


def value_residual(v, gate, e):
    """v+gate.unsqueeze(-1)*e"""
    if bf16(v) and bf16(e) and gate.dtype == v.dtype and v.is_contiguous() and e.is_contiguous() and gate.is_contiguous():
        _count("value")
        return ValueResidual.apply(v, gate, e)
    return v+gate.unsqueeze(-1)*e


def attention_forward(self, x, ve, cos_sin, window_size, kv_cache):
    if kv_cache is not None: return ORIGINAL["attention"](self, x, ve, cos_sin, window_size, kv_cache)
    B, T, C = x.size()
    q, k, v, logits = projections(self, x, self.ve_gate_channels if ve is not None else 0)
    q = q.view(B, T, self.n_head, self.head_dim)
    k = k.view(B, T, self.n_kv_head, self.head_dim)
    v = v.view(B, T, self.n_kv_head, self.head_dim)
    if ve is not None:
        ve = ve.view(B, T, self.n_kv_head, self.head_dim)
        gate = 3 * torch.sigmoid(logits)
        v = value_residual(v, gate, ve)
    cos, sin = cos_sin
    q, k = rope_norm_scale(q, cos, sin), rope_norm_scale(k, cos, sin)
    y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)
    return self.c_proj(y.contiguous().view(B, T, -1))


def sparse_projections(self, x, ve, cos_sin):
    b, t, _ = x.shape
    q, k, v, logits = projections(self, x, 12 if ve is not None else 0, self.kind != "nsa")  # NSA's branch gate reads x too
    q, k, v = (z.view(b, t, self.n_head, self.head_dim) for z in (q, k, v))
    if ve is not None:
        gate = 3*torch.sigmoid(logits)
        v = value_residual(v, gate, ve.view_as(v))
    q, k = (rope_norm_scale(z, *cos_sin) for z in (q, k))
    return tuple(z.transpose(1, 2) for z in (q, k, v))


def embedding_forward(self, indices):
    """ATen's dense gradient switches algorithm at 3,072 rows; only its sorted path is reproduced."""
    w = self.weight
    if (self.training and torch.is_grad_enabled() and w.requires_grad and bf16(w) and indices.dtype == torch.int64
            and indices.numel() > 3072 and self.padding_idx is None and self.max_norm is None
            and not self.scale_grad_by_freq and not self.sparse):
        _count("embedding")
        return Lookup.apply(w, indices)
    return ORIGINAL["embedding"](self, indices)


def relu_square(h):
    if bf16(h) and h.is_contiguous():
        _count("mlp")
        return ReluSquare.apply(h)
    return F.relu(h).square()


def mlp_forward(self, x):
    return self.c_proj(relu_square(self.c_fc(x)))


def residual_mix(self, physical, x, x0):
    """resid_lambdas[physical]*x+x0_lambdas[physical]*x0"""
    a, b = self.resid_lambdas[physical], self.x0_lambdas[physical]
    if bf16(x) and x.is_contiguous() and x0.is_contiguous() and x.shape == x0.shape and torch.is_grad_enabled():
        _count("residual")
        return ResidualMix.apply(b, x0, a, x)
    return a*x+b*x0


def _depth_row(x):
    """CUDA BF16 tensor meeting ATen's single-warp vec4 sum(-1) preconditions."""
    if x.ndim < 2:
        return False
    n = x.shape[-1]
    return (bf16(x) and n % 4 == 0 and 128 < n <= MAX_DEPTH_ROW
            and x.is_contiguous() and x.data_ptr() % 16 == 0)


def fast_depth_attention(query, sources, keys):
    """Fused `depth_attention`, falling back cleanly on any unsupported dtype, layout, or no_grad call."""
    s = len(sources)
    if (s > 0 and len(keys) == s and torch.is_grad_enabled() and query.is_cuda and query.ndim == 1
            and query.dtype in (torch.float32, torch.bfloat16) and query.is_contiguous()
            and _depth_row(sources[0])):
        first = sources[0]
        shape = first.shape; d = shape[-1]; m = first.numel()//d
        if (d == query.shape[0] and m >= 16 and m*d < (1 << 30) and first.device == query.device
                and all(t.device == query.device and t.shape == shape and _depth_row(t) for t in sources[1:])
                and all(t.device == query.device and t.shape == shape and _depth_row(t) for t in keys)
                and len({id(t) for t in sources}) == s and len({id(t) for t in keys}) == s):
            _count("depth_attention")
            return DepthMix.apply(DepthWeights.apply(query, *keys), *sources)
    return ORIGINAL["depth_attention"](query, sources, keys)


def fast_sinkhorn_knopp(logits, iterations):
    """Fused log-domain Sinkhorn-Knopp for FP32 CUDA [..., n, n] tensors with n in (2, 4, 8)."""
    if (torch.is_grad_enabled() and logits.is_cuda and logits.dtype == torch.float32
            and logits.ndim >= 2 and logits.shape[-1] == logits.shape[-2]
            and logits.shape[-1] in (2, 4, 8) and iterations >= 1
            and logits.is_contiguous() and logits.numel() > 0):
        _count("hyper_connection")
        return SinkhornKnopp.apply(logits, iterations)
    return ORIGINAL["sinkhorn_knopp"](logits, iterations)


def _hc_residual_layout_ok(residual, b, t, n, d):
    """Contiguous, HC-sliced [B, T, n, D], or mHC stream-transposed [B, T, n, D] layout."""
    if residual.ndim != 4 or residual.shape != (b, t, n, d):
        return False
    s0, s1, s2, s3 = residual.stride()
    return (s0 == t * s1 and ((s2 == d and s3 == 1 and s1 >= n * d) or (s2 == 1 and s3 == n and s1 == n * d)))


def fast_hc_write(residual, output, weights):
    """Fused HyperConnection.write shared by mHC and HC."""
    if (torch.is_grad_enabled() and bf16(residual) and bf16(output) and weights.is_cuda
            and weights.dtype in (torch.float32, torch.bfloat16)
            and residual.ndim == 4 and output.ndim == 3 and weights.ndim == 3):
        b, t, n, d = residual.shape
        m = b * t
        if (n in (2, 4, 8) and 128 < d <= MAX_DEPTH_ROW and d % 4 == 0 and m >= 16
                and output.shape == (b, t, d) and weights.shape == (b, t, n)
                and residual.device == output.device == weights.device
                and _hc_residual_layout_ok(residual, b, t, n, d)
                and output.is_contiguous() and output.data_ptr() % 16 == 0
                and weights.is_contiguous() and m * n * d < (1 << 30)):
            _count("hyper_connection")
            return HyperWrite.apply(residual, output, weights)
    return ORIGINAL["hc_write"](residual, output, weights)


def fast_mhc_maps(self, streams):
    """Fused ManifoldHyperConnection.maps: memory-saving NormProj + fused gating & Sinkhorn-Knopp."""
    if (self.training and torch.is_grad_enabled() and bf16(streams) and streams.ndim == 4
            and self.streams in (2, 4, 8) and self.iterations >= 1
            and self.projection.is_cuda and self.bias.is_cuda and self.gates.is_cuda
            and self.projection.dtype in (torch.float32, torch.bfloat16)
            and self.bias.dtype == torch.float32 and self.gates.dtype == torch.float32
            and self.bias.is_contiguous() and self.gates.is_contiguous()):
        b, t, n, d = streams.shape
        flat_dim = n * d
        if n == self.streams and flat_dim % 4 == 0 and flat_dim <= MAX_ROW and b * t > 0:
            flat_in = streams.reshape(b, t, flat_dim)
            if flat_in.is_contiguous() and flat_in.data_ptr() % 16 == 0:
                _count("hyper_connection")
                logits = NormProj.apply(flat_in, self.projection)
                return MhcGatingSinkhorn.apply(logits, self.bias, self.gates, n, self.iterations)
    return ORIGINAL["mhc_maps"](self, streams)


def fast_mhc_read(self, streams):
    """Fused ManifoldHyperConnection.read: maps + fused pre/res stream mixing."""
    if not (self.training and torch.is_grad_enabled() and bf16(streams) and streams.ndim == 4):
        return ORIGINAL["mhc_read"](self, streams)
    pre, post, res = self.maps(streams)
    b, t, n, d = streams.shape
    if (n in (2, 4, 8) and d % 4 == 0 and d >= 64 and b * t >= 16
            and streams.is_contiguous() and streams.data_ptr() % 16 == 0
            and pre.is_cuda and res.is_cuda
            and pre.dtype in (torch.float32, torch.bfloat16)
            and res.dtype in (torch.float32, torch.bfloat16)
            and pre.is_contiguous() and res.is_contiguous()):
        _count("hyper_connection")
        layer_input, mixed = MhcReadMix.apply(streams, pre, res)
        return layer_input, mixed, post
    layer_input = torch.einsum("btj,btjd->btd", pre.to(streams.dtype), streams)
    mixed = torch.einsum("btij,btjd->btid", res.to(streams.dtype), streams)
    return layer_input, mixed, post


def fast_hc_read(self, streams):
    """Memory-saving NormDualProj + faster backward HcReadMix for HyperConnection.read."""
    if (self.training and torch.is_grad_enabled() and bf16(streams) and streams.ndim == 4
            and streams.is_contiguous() and streams.data_ptr() % 16 == 0):
        b, t, n, d = streams.shape
        if (n == self.streams and n in (2, 4, 8) and d % 4 == 0 and d <= MAX_ROW and b * t >= 16
                and self.dynamic_alpha.is_cuda and self.dynamic_beta.is_cuda
                and self.dynamic_alpha.dtype in (torch.float32, torch.bfloat16)
                and self.dynamic_beta.dtype in (torch.float32, torch.bfloat16)):
            _count("hyper_connection")
            a_log, b_log = NormDualProj.apply(streams, self.dynamic_alpha, self.dynamic_beta)
            alpha = self.alpha_scale * torch.tanh(a_log) + self.static_alpha
            beta = self.beta_scale * torch.tanh(b_log.squeeze(-1)) + self.static_beta
            layer_input, mixed = HcReadMix.apply(streams, alpha)
            return layer_input, mixed, beta
    return ORIGINAL["hc_read"](self, streams)


def mixed_block(self, layer, physical, x, x0, ve, cos_sin, window, split_residual=False):
    """layer(residual_mix(x, x0), ...) with the mix and the layer's first norm in one pass."""
    if (type(layer) is backbone.Block and "block" in ORIGINAL and wide_row(x) and x0.is_contiguous() and x.shape == x0.shape
            and x0.data_ptr() % 16 == 0 and torch.is_grad_enabled()):
        _count("addnorm")
        if not hasattr(x0, "grad_sum"): x0.grad_sum = GradSum()
        s, y = MixNorm.apply(self.x0_lambdas[physical], x0, self.resid_lambdas[physical], x, x0.grad_sum)
        return block_forward(layer, s, ve, cos_sin, window, None, y, split_residual=split_residual)
    out = layer(residual_mix(self, physical, x, x0), ve, cos_sin, window, None)
    return (out, None) if split_residual else out


def add_mixed_block(self, layer, physical, u, d, x0, ve, cos_sin, window, split_residual=False):
    """Fused (u + d) -> residual_mix -> norm -> block, eliminating the inter-block residual add kernel."""
    if d is None:
        return mixed_block(self, layer, physical, u, x0, ve, cos_sin, window, split_residual=split_residual)
    if (type(layer) is backbone.Block and "block" in ORIGINAL and not MERGE[0] and wide_row(u)
            and bf16(d) and d.shape == u.shape and d.is_contiguous() and d.data_ptr() % 16 == 0
            and x0.is_contiguous() and u.shape == x0.shape and x0.data_ptr() % 16 == 0 and torch.is_grad_enabled()):
        _count("addnorm")
        if not hasattr(x0, "grad_sum"): x0.grad_sum = GradSum()
        s, y = AddMixNorm.apply(self.x0_lambdas[physical], x0, self.resid_lambdas[physical], u, d, x0.grad_sum)
        return block_forward(layer, s, ve, cos_sin, window, None, y, split_residual=split_residual)
    return mixed_block(self, layer, physical, u+d, x0, ve, cos_sin, window, split_residual=split_residual)


def block(self, x, x0, idx, physical, virtual, total, alive=None):
    c = self.config
    ve = self.value_embeds[str(physical)](idx).to(x.dtype) if str(physical) in self.value_embeds else None
    window = self._window(virtual, total)
    cos_sin = self.cos[:, :idx.shape[1]], self.sin[:, :idx.shape[1]]
    layer = self.transformer.h[physical]
    out = layer(x, ve, cos_sin, window, None) if c.method == "deeploop" else mixed_block(self, layer, physical, x, x0, ve, cos_sin, window)
    if alive is not None: out = torch.where(alive[..., None], out, x)
    kind = c.layer_mixers[physical] if c.method in HYBRID else c.method
    self._record("block", physical=physical, virtual=virtual, window=window[0],
                 tokens=idx.numel(), sequence_len=idx.shape[1], ve=ve is not None,
                 mixer=kind if kind in LINEAR | SPARSE | MLA | PLUGIN_METHODS else "softmax")
    return out


def ordinary_hidden(self, idx):
    """ReferenceLM._ordinary_hidden fusing each block's residual add into the next block's MixNorm."""
    c = self.config
    if (not (self.training and torch.is_grad_enabled()) or c.method == "deeploop"
            or "block" not in ORIGINAL or MERGE[0]
            or type(self)._block is not block):
        return ORIGINAL["ordinary_hidden"](self, idx)
    x = self._embed_reference(idx); x0 = x; cached = None
    if c.method in LOOPED:
        ids = [*range(c.pre_layers), *list(range(c.pre_layers, c.pre_layers+c.core_layers))*c.loops,
               *range(c.pre_layers+c.core_layers, c.n_layer)]
    else:
        ids = list(range(c.n_layer))
    total = len(ids)
    backout = total // 2
    cos_sin = self.cos[:, :idx.shape[1]], self.sin[:, :idx.shape[1]]
    pending = None
    for virtual, physical in enumerate(ids):
        layer = self.transformer.h[physical]
        ve = self.value_embeds[str(physical)](idx).to(x0.dtype) if str(physical) in self.value_embeds else None
        window = self._window(virtual, total)
        split_next = (virtual < total - 1 and virtual != backout and type(layer) is backbone.Block
                      and type(self.transformer.h[ids[virtual + 1]]) is backbone.Block)
        if pending is not None:
            res = add_mixed_block(self, layer, physical, pending[0], pending[1], x0, ve, cos_sin, window,
                                  split_residual=split_next)
        else:
            res = mixed_block(self, layer, physical, x, x0, ve, cos_sin, window, split_residual=split_next)
        kind = c.layer_mixers[physical] if c.method in HYBRID else c.method
        self._record("block", physical=physical, virtual=virtual, window=window[0],
                     tokens=idx.numel(), sequence_len=idx.shape[1], ve=ve is not None,
                     mixer=kind if kind in LINEAR | SPARSE | MLA | PLUGIN_METHODS else "softmax")
        if split_next:
            pending = res
            x = None
        else:
            pending = None
            x = res
            if virtual == backout:
                cached = x
    return x, cached


def lm_forward(self, idx, targets=None, kv_cache=None, loss_reduction="mean"):
    """Only a training forward that goes on to the loss may leave its logits uncapped."""
    self._fused_head = targets is not None and self.training and torch.is_grad_enabled() and kv_cache is None
    try: return ORIGINAL["forward"](self, idx, targets, kv_cache, loss_reduction)
    finally: self._fused_head = False


def readout(self, x, backout):
    """Uncapped logits go only to the shared `_token_loss`; a class with its own receives the capped ones it expects."""
    if not (getattr(self, "_fused_head", False) and bf16(x) and type(self)._token_loss is token_loss):
        return ORIGINAL["readout"](self, x, backout)
    if backout is not None: x = x-self.backout_lambda.to(x.dtype)*backout
    logits = self.lm_head(backbone.norm(x))[..., :self.config.vocab_size]
    self._record("head", tokens=x.shape[0]*x.shape[1])
    if not logits.is_contiguous(): return 15*torch.tanh(logits.float()/15)
    logits.awaiting_cap = True
    return logits


def token_loss(logits, targets):
    if getattr(logits, "awaiting_cap", False):
        _count("readout")
        return CappedCrossEntropy.apply(logits, targets)
    return ORIGINAL["token_loss"](logits, targets)


def gpt_forward(self, idx, targets=None, kv_cache=None, loss_reduction="mean"):
    """The Dense anchor's own forward; only the training loss path differs from the original."""
    if targets is None or kv_cache is not None or loss_reduction != "mean" or not self.training or not torch.is_grad_enabled():
        return ORIGINAL["gpt_forward"](self, idx, targets, kv_cache, loss_reduction)
    B, T = idx.size()
    cos_sin = self.cos[:, :T], self.sin[:, :T]
    x = self.transformer.wte(idx)
    x = x.to(COMPUTE_DTYPE)
    x = backbone.norm(x)
    assert T > 1, "Training forward pass should have T > 1"
    gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
    x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
    x0 = x
    n_layer = self.config.n_layer
    backout_layer = n_layer // 2
    x_backout = None
    pending = None
    can_split = "block" in ORIGINAL and not MERGE[0]
    for i, layer in enumerate(self.transformer.h):
        ve = self.value_embeds[str(i)](idx).to(x0.dtype) if str(i) in self.value_embeds else None
        split_next = can_split and i < n_layer - 1 and i != backout_layer and type(layer) is backbone.Block
        if pending is not None:
            res = add_mixed_block(self, layer, i, pending[0], pending[1], x0, ve, cos_sin, self.window_sizes[i],
                                  split_residual=split_next)
        else:
            res = mixed_block(self, layer, i, x, x0, ve, cos_sin, self.window_sizes[i],
                              split_residual=split_next)
        if split_next:
            pending = res
            x = None
        else:
            pending = None
            x = res
            if i == backout_layer:
                x_backout = x
    if x_backout is not None:
        x = x - self.backout_lambda.to(x.dtype) * x_backout
    x = backbone.norm(x)
    logits = self.lm_head(x)[..., :self.config.vocab_size]
    if not (bf16(logits) and logits.is_contiguous()):
        logits = 15 * torch.tanh(logits.float() / 15)
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction="mean")
    _count("readout")
    return CappedCrossEntropy.apply(logits.view(-1, logits.size(-1)), targets.view(-1), True)




def _attention_branch_prenormed(self, h_normed, idx, physical):
    """Pre-normed attention branch (skips redundant norm(h) when Flash Residuals fused pre-RMSNorm)."""
    c = self.config
    t = idx.shape[1]
    ve = self.value_embeds[str(physical)](idx).to(h_normed.dtype) if str(physical) in self.value_embeds else None
    window = self._window(physical, c.n_layer)
    out = self.transformer.h[physical].attn(h_normed, ve, (self.cos[:, :t], self.sin[:, :t]), window, None)
    self._record("block", physical=physical, virtual=physical, window=window[0], tokens=idx.numel(),
                 sequence_len=t, ve=ve is not None, mixer="softmax", residual=c.method)
    return out


def fast_simplehc_ordinary_hidden(self, idx):
    """Fused Flash Residuals BF16 fast path for Dense SimpleHC (K=4 + tail K=2)."""
    from flash_residuals.modules.simplehc import apply_simplehc_groups_linear
    from flash_residuals.ops.simplehc import can_use_simplehc_fast_triton

    c = self.config
    x = self._embed_reference(idx)
    if (
        self.training
        and torch.is_grad_enabled()
        and bf16(x)
        and all(
            can_use_simplehc_fast_triton(x, g.projection, g.alpha, g.bias, g.size)
            for g in self.residual_maps
        )
    ):
        _count("simplehc_fast")
        streams_n = c.option("streams")
        tokens_n = idx.numel()
        fns = []
        for k in range(2 * c.n_layer):
            if k % 2 == 0:
                def _attn_fn(nh, _k=k):
                    self._record("residual_map", sublayer=_k, streams=streams_n, tokens=tokens_n)
                    return _attention_branch_prenormed(self, nh, idx, _k // 2)
                fns.append(_attn_fn)
            else:
                def _mlp_fn(nh, _k=k):
                    self._record("residual_map", sublayer=_k, streams=streams_n, tokens=tokens_n)
                    return self.transformer.h[_k // 2].mlp(nh)
                fns.append(_mlp_fn)
        return apply_simplehc_groups_linear(self.residual_maps, x, fns, fused=True), None
    return ORIGINAL["simplehc_ordinary_hidden"](self, idx)


def fast_residual_hidden(self, idx):
    """Fused Flash Residuals BF16 fast path for Dense mHC (`mhc_fast`) and HC (`hc_fast`)."""
    c = self.config
    if c.method == "mhc" and "mhc_fast" in _ACTIVE_FAST_RESIDUALS:
        from flash_residuals.ops.mhc import (
            can_use_mhc_fast_triton,
            mhc_mix_write,
            mhc_mix_write_sum,
            mhc_read_pre_norm,
        )
        x = self._embed_reference(idx)
        streams = x[:, :, None].expand(-1, -1, c.residual_streams, -1).contiguous()
        first = self.residual_maps[0]
        if (
            self.training
            and torch.is_grad_enabled()
            and can_use_mhc_fast_triton(streams, first.projection, first.bias, first.gates, first.iterations)
        ):
            _count("mhc_fast")
            last_k = len(self.residual_maps) - 1
            for k, hyper in enumerate(self.residual_maps):
                nh, state, weights = mhc_read_pre_norm(
                    streams, hyper.projection, hyper.bias, hyper.gates, hyper.iterations, fused=True
                )
                out = _attention_branch_prenormed(self, nh, idx, k // 2) if k % 2 == 0 else self.transformer.h[k // 2].mlp(nh)
                self._record("residual_map", sublayer=k, streams=c.residual_streams, tokens=idx.numel())
                if k == last_k:
                    return mhc_mix_write_sum(state, out, weights, fused=True)
                streams = mhc_mix_write(state, out, weights, fused=True)
            return streams.sum(2)
    if c.method == "hc" and "hc_fast" in _ACTIVE_FAST_RESIDUALS:
        from flash_residuals.ops import hc as hc_ops
        if hasattr(hc_ops, "can_use_hc_fast_triton"):
            x = self._embed_reference(idx)
            streams = x[:, :, None].expand(-1, -1, c.residual_streams, -1).contiguous()
            first = self.residual_maps[0]
            if (
                self.training
                and torch.is_grad_enabled()
                and hc_ops.can_use_hc_fast_triton(streams, first.dynamic_alpha, first.dynamic_beta)
            ):
                _count("hc_fast")
                last_k = len(self.residual_maps) - 1
                for k, hyper in enumerate(self.residual_maps):
                    nh, state, weights = hc_ops.hc_read_pre_norm_fast(
                        streams, hyper.dynamic_alpha, hyper.dynamic_beta,
                        hyper.static_alpha, hyper.static_beta, hyper.alpha_scale, hyper.beta_scale,
                    )
                    out = _attention_branch_prenormed(self, nh, idx, k // 2) if k % 2 == 0 else self.transformer.h[k // 2].mlp(nh)
                    self._record("residual_map", sublayer=k, streams=c.residual_streams, tokens=idx.numel())
                    if k == last_k:
                        return hc_ops.hc_mix_write_sum_fast(state, out, weights)
                    streams = hc_ops.hc_mix_write_fast(state, out, weights)
                return streams.sum(2)
    return ORIGINAL["residual_hidden"](self, idx)


_ACTIVE_FAST_RESIDUALS = set()

ORIGINAL = {}


def apply(names):
    if "cudnn" in names and torch.backends.cuda.flash_sdp_enabled():  # deterministic runs keep their backend
        from torch.nn.attention import SDPBackend
        torch.backends.cuda.enable_cudnn_sdp(True)
        torch._C._set_sdp_priority_order([int(b) for b in (SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION,
                                                           SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH)])
    if "norm" in names:
        ORIGINAL["norm"] = backbone.norm
        for name, module in list(sys.modules.items()):
            if name.startswith("nexttransformer.") and getattr(module, "norm", None) is ORIGINAL["norm"]:
                module.norm = fast_norm
    if "attention" in names:
        ORIGINAL["attention"] = backbone.CausalSelfAttention.forward
        backbone.CausalSelfAttention.forward = attention_forward
        sparse.SparseMixer._projections = sparse_projections
    if "embedding" in names:
        ORIGINAL["embedding"] = torch.nn.Embedding.forward
        torch.nn.Embedding.forward = embedding_forward
    if "merge" in names:
        MERGE[0] = True
        MixNorm.partial_sums = True
        RopeNormScale.exact = False
        AddNorm.keep_output = True
    if "weights" in names:
        ORIGINAL["linear"] = backbone.Linear.forward
        ORIGINAL["set_step"] = lm.ReferenceLM.set_step
        backbone.Linear.forward = linear_forward
        lm.ReferenceLM.set_step = set_step
    if "addnorm" in names:
        ORIGINAL["block"] = backbone.Block.forward
        backbone.Block.forward = block_forward
    if "mlp" in names:
        backbone.MLP.forward = mlp_forward
        lm.FlexibleMLP.forward = mlp_forward
    if "residual" in names:
        lm.ReferenceLM._block = block
        if "addnorm" in names:
            ORIGINAL["ordinary_hidden"] = lm.ReferenceLM._ordinary_hidden
            lm.ReferenceLM._ordinary_hidden = ordinary_hidden
    else:
        globals()["residual_mix"] = lambda self, physical, x, x0: self.resid_lambdas[physical]*x+self.x0_lambdas[physical]*x0
    if "depth_attention" in names:
        ORIGINAL["depth_attention"] = residual.depth_attention
        for name, module in list(sys.modules.items()):
            if (name.startswith(("nexttransformer.", "nexttransformer_plugin_"))
                    and getattr(module, "depth_attention", None) is ORIGINAL["depth_attention"]):
                module.depth_attention = fast_depth_attention
    if "hyper_connection" in names:
        ORIGINAL["sinkhorn_knopp"] = residual.sinkhorn_knopp
        ORIGINAL["hc_read"] = residual.HyperConnection.read
        ORIGINAL["hc_write"] = residual.HyperConnection.write
        ORIGINAL["mhc_maps"] = residual.ManifoldHyperConnection.maps
        ORIGINAL["mhc_read"] = residual.ManifoldHyperConnection.read
        for name, module in list(sys.modules.items()):
            if (name.startswith(("nexttransformer.", "nexttransformer_plugin_"))
                    and getattr(module, "sinkhorn_knopp", None) is ORIGINAL["sinkhorn_knopp"]):
                module.sinkhorn_knopp = fast_sinkhorn_knopp
        residual.HyperConnection.read = fast_hc_read
        residual.HyperConnection.write = staticmethod(fast_hc_write)
        residual.ManifoldHyperConnection.maps = fast_mhc_maps
        residual.ManifoldHyperConnection.read = fast_mhc_read
        residual.ManifoldHyperConnection.write = staticmethod(fast_hc_write)
    if "readout" in names:
        ORIGINAL["readout"] = lm.ReferenceLM._readout
        ORIGINAL["token_loss"] = lm.ReferenceLM._token_loss
        ORIGINAL["forward"] = lm.ReferenceLM.forward
        ORIGINAL["gpt_forward"] = backbone.GPT.forward
        lm.ReferenceLM._readout = readout
        lm.ReferenceLM._token_loss = staticmethod(token_loss)
        lm.ReferenceLM.forward = lm_forward
        backbone.GPT.forward = gpt_forward
    if "simplehc_fast" in names:
        from nexttransformer.models import plugins as nt_plugins
        shc_cls = nt_plugins.load("simplehc").model
        ORIGINAL["simplehc_ordinary_hidden"] = shc_cls._ordinary_hidden
        shc_cls._ordinary_hidden = fast_simplehc_ordinary_hidden
    if "mhc_fast" in names or "hc_fast" in names:
        _ACTIVE_FAST_RESIDUALS.clear()
        _ACTIVE_FAST_RESIDUALS.update(names & {"mhc_fast", "hc_fast"})
        ORIGINAL["residual_hidden"] = lm.ReferenceLM._residual_hidden
        lm.ReferenceLM._residual_hidden = fast_residual_hidden

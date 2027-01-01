"""LoomFormer plugin for NextTransformer.

Implements the dual-stream Loom Attention architecture (arXiv:2611.30634):
  - Control stream: vector residual stream `x_t` in R^D.
  - Content stream: per-token matrix memory `M_t` in R^{d_k x d}, initialized by `LoomEmbedWrite`.
  - Per layer: `MShift` -> `MNorm` -> 4-arm `MRead` (`q, k, v, o`) -> RoPE ->
    strictly causal (`s < t`, t=0 -> 0) horizontal attention + local vertical bypass `o_m` ->
    `W_o` -> token FFN (`ffn_x`) + (layers 0..L-2) memory FFN (`ffn_m`) + `MWrite` with WriteVNorm.

Provides both:
  1. Pure-ATen reference path for CPU execution, `FakeTensorMode` cost auditing
     (`reference-aten-math-v2`, zero unknown ops), and step-0 control-flow parity.
  2. Fused CUDA BF16 Triton + Hopper FlashAttention-3 training path ported from
     the official PyTorch LoomFormer engine (Apache-2.0, see LICENSE), with fused Triton `m_ffn_norm`,
     cuBLAS `addmm_` multi-projection backward (eliminating `aten::add_` fan-out),
     and opt-in NextTransformer `--speedups exact` integration (`WeightCast`,
     `ReluSquare`, `AddNorm`, `MixNorm`, `AddMixNorm`, `ValueResidual`).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanochat.common import COMPUTE_DTYPE
from nanochat.flash_attention import flash_attn
from nexttransformer.models import backbone
from nexttransformer.models.backbone import CausalSelfAttention, Linear, has_ve
from nexttransformer.models.lm import ReferenceLM

try:
    from nexttransformer.runtime.speedups import active as _speedup_active
except ModuleNotFoundError as exc:
    # The standalone model distribution intentionally omits the training runtime.
    if exc.name != "nexttransformer.runtime.speedups":
        raise

    def _speedup_active(name: str) -> bool:
        return False

from .kernels import (
    can_use_loom_triton,
    fa_head_dim,
    loom_read_triton,
    loom_write_triton,
    perslot_mnorm_triton,
    qk_rmsnorm_scale_triton,
    rope_rmsnorm_triton,
    strict_causal_attention_add_triton,
)

frozen = ()

_MNORM_EPS = 1e-6
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_GELU_COEFF = 0.044715


def _gelu_approx(x: torch.Tensor) -> torch.Tensor:
    """Explicit tanh-GELU using elementary ops covered by `reference-aten-math-v2`."""
    xf = x.float()
    inner = _SQRT_2_OVER_PI * (xf + _GELU_COEFF * xf * xf * xf)
    return (0.5 * xf * (1.0 + torch.tanh(inner))).to(x.dtype)


def _rms_norm_unit(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Unit-RMS normalization along the last dimension in FP32."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def _zero_mean_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free zero-mean unit-RMS LayerNorm along last dim (fused CUDA kernel on device, pure ATen on CPU/FakeTensor)."""
    if type(x) is torch.Tensor and x.is_cuda:
        return F.layer_norm(x, (x.shape[-1],), weight=None, bias=None, eps=eps)
    xf = x.float()
    xc = xf - xf.mean(-1, keepdim=True)
    return (xc * torch.rsqrt(xc.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Half-split rotary position embedding matching LoomFormer (`[B, T, N, r]`)."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos[None, :, None, :]
    s = sin[None, :, None, :]
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _update_cast_weight(linear: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """Return a once-per-update cached BF16 copy of `linear.weight` (detached, for custom autograd)."""
    if _speedup_active("weights") and x.is_cuda and x.dtype == torch.bfloat16:
        from nexttransformer.runtime.speedups import patches as sp_patches
        return sp_patches.update_cast(linear, x)
    return linear.weight.detach().to(dtype=x.dtype)


def _cast_linear_weight(linear: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """Cast an FP32 weight to `x.dtype`, reusing `--speedups exact` once-per-step cache when active."""
    if _speedup_active("weights") and x.is_cuda and x.dtype == torch.bfloat16 and torch.is_grad_enabled() and linear.weight.requires_grad:
        from nexttransformer.runtime.speedups import patches as sp_patches
        return sp_patches.cast_weight(linear, x)
    return linear.weight.to(dtype=x.dtype)


def _relu_square(h: torch.Tensor) -> torch.Tensor:
    if _speedup_active("mlp") and h.is_cuda and h.dtype == torch.bfloat16 and h.is_contiguous():
        from nexttransformer.runtime.speedups import patches as sp_patches
        return sp_patches.relu_square(h)
    return F.relu(h).square()


class _MultiLinearFn(torch.autograd.Function):
    """Multi-projection fan-out from shared `x` with 100% contiguous outputs and fused `addmm_` backward.

    Eliminates all N-1 giant `aten::add_` gradient accumulations on `dx` (via cuBLAS `beta=1.0`
    `addmm_`) while keeping every forward output 100% contiguous for downstream fused Triton kernels
    (`ReluSquare`, `loom_read_triton`, etc.). Uses once-per-step cached BF16 weights.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, casts: Tuple[torch.Tensor, ...], *weights: torch.Tensor):
        ctx.casts = casts
        ctx.weight_dtypes = tuple(w.dtype for w in weights)
        ctx.save_for_backward(x)
        return tuple(F.linear(x, c) for c in casts)

    @staticmethod
    def backward(ctx, *grad_outs: torch.Tensor):
        (x,) = ctx.saved_tensors
        casts = ctx.casts
        dx = None
        dws = []
        for go, c, dt in zip(grad_outs, casts, ctx.weight_dtypes):
            if go is None:
                dws.append(None)
                continue
            go_c = go if go.is_contiguous() else go.contiguous()
            if dx is None:
                dx = torch.mm(go_c, c)
            else:
                dx.addmm_(go_c, c)
            dw = torch.mm(go_c.t(), x)
            dws.append(dw.to(dt) if dw.dtype != dt else dw)
        return (dx, None, *dws)


def _multi_linear(x: torch.Tensor, linears: Tuple[nn.Linear, ...]) -> Tuple[torch.Tensor, ...]:
    casts = tuple(_update_cast_weight(lin, x) for lin in linears)
    if torch.is_grad_enabled():
        return _MultiLinearFn.apply(x, casts, *(lin.weight for lin in linears))
    return tuple(F.linear(x, c) for c in casts)



class _FusedLinearCachedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w_cat: torch.Tensor, b_cat: Optional[torch.Tensor], sizes: Tuple[int, ...], pad: int, has_bias: bool, *params: torch.Tensor):
        n_w = len(sizes)
        weights = params[:n_w]
        biases = params[n_w:] if has_bias else ()
        ctx.sizes = sizes
        ctx.pad = pad
        ctx.has_bias = has_bias
        ctx.weight_dtypes = tuple(w.dtype for w in weights)
        ctx.bias_dtypes = tuple(b.dtype for b in biases)
        ctx.save_for_backward(x, w_cat)
        return F.linear(x, w_cat, b_cat)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, w_cat = ctx.saved_tensors
        go_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        dx = torch.mm(go_c, w_cat)
        total_real = sum(ctx.sizes)
        go_real = go_c[:, :total_real] if ctx.pad else go_c
        dw_all = torch.mm(go_real.t(), x)
        w_grads = []
        off = 0
        for sz, dt in zip(ctx.sizes, ctx.weight_dtypes):
            g = dw_all[off : off + sz]
            w_grads.append(g.to(dt) if g.dtype != dt else g)
            off += sz
        if not ctx.has_bias:
            return (dx, None, None, None, None, None, *w_grads)
        db_all = go_real.sum(0, dtype=torch.float32)
        b_grads = []
        off = 0
        for sz, dt in zip(ctx.sizes, ctx.bias_dtypes):
            gb = db_all[off : off + sz]
            b_grads.append(gb.to(dt) if gb.dtype != dt else gb)
            off += sz
        return (dx, None, None, None, None, None, *w_grads, *b_grads)


def _cached_fused_linear(owner: nn.Module, cache_key: str, x: torch.Tensor, weights: Tuple[torch.Tensor, ...], biases: Optional[Tuple[torch.Tensor, ...]] = None) -> Tuple[torch.Tensor, int]:
    sizes = tuple(w.shape[0] for w in weights)
    total = sum(sizes)
    pad = (-total) % 8
    dt = x.dtype
    b_vers = tuple(b._version for b in biases) if biases is not None else ()
    if _speedup_active("weights"):
        from nexttransformer.runtime.speedups import patches as sp_patches
        ver = (sp_patches.UPDATE[0], *(w._version for w in weights), *b_vers, dt)
    else:
        ver = (*(w._version for w in weights), *b_vers, dt)
    # An inference tensor cannot be saved for backward after switching back to training.
    ver = (x.device, torch.is_inference_mode_enabled(), *ver)
    entry = owner.__dict__.get(cache_key)
    if entry is None or entry[0] != ver:
        parts = [w.detach().to(dt) for w in weights]
        if pad:
            parts.append(x.new_zeros((pad, weights[0].shape[1])))
        w_cat = torch.cat(parts, dim=0)
        if biases is not None:
            b_parts = [b.detach().to(dt) for b in biases]
            if pad:
                b_parts.append(x.new_zeros((pad,)))
            b_cat = torch.cat(b_parts, dim=0)
        else:
            b_cat = None
        owner.__dict__[cache_key] = (ver, w_cat, b_cat)
    else:
        w_cat, b_cat = entry[1], entry[2]
    if torch.is_grad_enabled():
        if biases is not None:
            out = _FusedLinearCachedFn.apply(x, w_cat, b_cat, sizes, pad, True, *weights, *biases)
        else:
            out = _FusedLinearCachedFn.apply(x, w_cat, None, sizes, pad, False, *weights)
    else:
        out = F.linear(x, w_cat, b_cat)
    return out, pad



class CastLinear(nn.Linear):
    """`nn.Linear` that casts FP32 master weights and bias to activation dtype (reusing weight cache)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = _cast_linear_weight(self, x)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class MemoryMLP(nn.Module):
    """ReLU^2 Memory FFN (`ffn_m`), matching the shared shell's `FlexibleMLP` nonlinearity."""

    def __init__(self, width: int, ffn_m_width: int):
        super().__init__()
        self.c_fc = Linear(width, ffn_m_width, bias=False)
        self.c_proj = Linear(ffn_m_width, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(_relu_square(self.c_fc(x)))


class LoomEmbedWrite(nn.Module):
    """Initializes `M_0` from normalized token embeddings `x_0` via `MWrite` (Paper Eq. 10)."""

    def __init__(self, config):
        super().__init__()
        d = config.width
        n = config.heads
        d_k = int(config.option("d_k"))
        d_r = int(config.option("d_r"))
        self.num_heads = n
        self.head_dim = config.head_dim
        self.d_k = d_k
        self.d_r = d_r
        self.write_eps = float(config.option("write_eps"))
        self.write_scale = float(config.option("write_gate_scale"))
        self.m_emb_norm = bool(config.option("m_emb_norm"))
        self.router_ln = bool(config.option("router_ln"))

        self.W_e = Linear(d, d, bias=False)
        self.W_w1 = Linear(d, d_r, bias=False)
        self.W_w2 = CastLinear(d_r, n * d_k, bias=True)
        # Placed under `.branch_gate.` so shared optimizer routes gate weights to AdamW.
        self.branch_gate = nn.ModuleDict({"W_wg": CastLinear(d, n, bias=True)})

    def forward_ref(self, x_0: torch.Tensor) -> torch.Tensor:
        """Pure-ATen reference path returning `M_0` in `[B, T, d_k, d]`."""
        b, t, _ = x_0.shape
        n, k, v = self.num_heads, self.head_dim, self.d_k
        content = self.W_e(x_0).view(b, t, n, k)
        if self.m_emb_norm:
            content = _rms_norm_unit(content, self.write_eps)
        ew_h = _gelu_approx(self.W_w1(x_0))
        if self.router_ln:
            ew_h = _zero_mean_rms_norm(ew_h)
        write_key = _rms_norm_unit(self.W_w2(ew_h).view(b, t, n, v), self.write_eps)
        gate = (self.write_scale * torch.sigmoid(self.branch_gate["W_wg"](x_0))).unsqueeze(-1)
        return torch.matmul(write_key.transpose(-1, -2), gate * content)

    def forward_triton(self, x_flat: torch.Tensor) -> torch.Tensor:
        """CUDA path returning `M_0` in `[rows, K * V]` (k-major physical Triton layout)."""
        rows = x_flat.shape[0]
        dt = x_flat.dtype
        n, k, v = self.num_heads, self.head_dim, self.d_k
        wg = self.branch_gate["W_wg"]
        content, addr_down, gate_logits = _multi_linear(x_flat, (self.W_e, self.W_w1, wg))
        content = content.view(rows, n, k)
        if self.m_emb_norm:
            content = _rms_norm_unit(content, self.write_eps)
        gate = self.write_scale * torch.sigmoid(gate_logits + wg.bias.to(dt))
        ew_h = F.gelu(addr_down, approximate="tanh")
        if self.router_ln:
            ew_h = _zero_mean_rms_norm(ew_h)
        addr = _rms_norm_unit(self.W_w2(ew_h).view(rows, n, v), self.write_eps)
        return torch.matmul((gate.unsqueeze(-1) * content).transpose(-1, -2), addr).reshape(rows, k * v)


class LoomAttention(CausalSelfAttention):
    """Loom Multi-Head Attention + optional in-layer Memory FFN & `MWrite`.

    Maps Loom's primary projections onto the shell's checked linear names:
      - `c_q`    -> `W_q`  (`[n * rope_dim, D]`, rotary query tail)
      - `c_k`    -> `W_k`  (`[n * rope_dim, D]`, rotary key tail)
      - `c_v`    -> `W_r1` (`[d_r, D]`, shared low-rank read bottleneck)
      - `c_proj` -> `W_o`  (`[D, D]`, attention + local bypass output projection)
    """

    def __init__(self, config, layer_idx: int):
        nn.Module.__init__(self)
        self.layer_idx = layer_idx
        self.n_head = config.heads
        self.n_kv_head = config.heads
        self.n_embd = config.width
        self.head_dim = config.head_dim
        self.d_k = int(config.option("d_k"))
        self.d_r = int(config.option("d_r"))
        self.rope_dim = int(config.option("rope_dim"))
        self.rope_overwrite = bool(config.option("rope_overwrite"))
        self.key_eps = float(config.option("read_key_eps"))
        self.key_scale = float(config.option("read_key_scale"))
        self.write_eps = float(config.option("write_eps"))
        self.write_scale = float(config.option("write_gate_scale"))
        self.c_qk_init = float(config.option("c_qk_init"))
        self.c_vo_init = float(config.option("c_vo_init"))
        self.static_scale = 1.1 / float(config.option("static_read_gate_init"))
        self.write_M = layer_idx < config.n_layer - 1
        self.m_ffn_norm = bool(config.option("m_ffn_norm"))
        self.router_ln = bool(config.option("router_ln"))
        self.unified_qk_norm = bool(config.option("unified_qk_norm"))
        self.qk_norm_scale = float(config.option("qk_norm_scale"))
        self.perslot_mnorm = bool(config.option("perslot_mnorm"))

        d, n, d_k, d_r, r = self.n_embd, self.n_head, self.d_k, self.d_r, self.rope_dim
        ffn_m_width = int(config.option("ffn_m_width"))

        # Checked shell Linear modules.
        self.c_q = Linear(d, n * r, bias=False)
        self.c_k = Linear(d, n * r, bias=False)
        self.c_v = Linear(d, d_r, bias=False)
        self.c_proj = Linear(d, d, bias=False)

        # Optional Value Embedding gate (when `use_ve=True`).
        self.ve_gate_channels = 32
        self.ve_gate = (
            Linear(self.ve_gate_channels, self.n_kv_head, bias=False)
            if bool(config.option("use_ve")) and has_ve(layer_idx, config.n_layer)
            else None
        )

        # Independent 4-arm read key expansions `W_r2_{q,k,v,o}` (`[n * d_k, d_r]` each) -> independent Muon orthogonalization!
        self.W_r2_q = CastLinear(d_r, n * d_k, bias=True)
        self.W_r2_k = CastLinear(d_r, n * d_k, bias=True)
        self.W_r2_v = CastLinear(d_r, n * d_k, bias=True)
        self.W_r2_o = CastLinear(d_r, n * d_k, bias=True)

        # Packed gate projections under `.branch_gate.` -> auxiliary AdamW group.
        gates = {"W_read_gates": CastLinear(d, d_k + 8 * n, bias=True)}
        if self.write_M:
            gates["W_wg"] = CastLinear(d, n, bias=True)
            gates["ffn_W_wg"] = CastLinear(d, n, bias=True)
        self.branch_gate = nn.ModuleDict(gates)

        # Packed static read keys `q_bar_{q,k,v,o}` under `.slot_proj.` -> auxiliary AdamW group.
        self.slot_proj = nn.ParameterDict({"q_bar_all": nn.Parameter(torch.empty(4 * n, d_k))})

        # Learnable arm & rotary gains (1D -> AdamW).
        self.c_qk = nn.Parameter(torch.empty(1))
        self.c_vo = nn.Parameter(torch.empty(1))
        if not self.unified_qk_norm:
            self.c_rope = nn.Parameter(torch.empty(1))
        else:
            self.register_parameter("c_rope", None)

        # Attention write + Memory FFN + FFN write (layers 0 .. L - 2).
        if self.write_M:
            self.W_w1 = Linear(d, d_r, bias=False)
            self.W_w2 = CastLinear(d_r, n * d_k, bias=True)
            self.ffn_m = MemoryMLP(d, ffn_m_width)
            self.ffn_W_w1 = Linear(d, d_r, bias=False)
            self.ffn_W_w2 = CastLinear(d_r, n * d_k, bias=True)

    # ------------------------------------------------------------------
    # Pure-ATen reference path (CPU, FakeTensor audit, numerical oracle)
    # ------------------------------------------------------------------

    def _m_shift_and_norm_ref(self, sg_logits: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
        shift_gate = torch.sigmoid(sg_logits.float()).to(M.dtype).unsqueeze(-1)
        if M.shape[1] > 1:
            M_prev = M[:, :-1]
            mixed = M[:, 1:] + shift_gate[:, 1:] * (M_prev - M[:, 1:])
            M_shifted = torch.cat((M[:, :1], mixed), dim=1)
        else:
            M_shifted = M
        M_f32 = M_shifted.float()
        return (M_f32 * torch.rsqrt(M_f32.pow(2).mean((-2, -1), keepdim=True) + _MNORM_EPS)).to(M.dtype)

    def _m_read_arm_ref(
        self,
        M_tilde: torch.Tensor,
        r2_arm: torch.Tensor,
        rg_arm: torch.Tensor,
        rg_bar_arm: torch.Tensor,
        q_bar_arm: torch.Tensor,
        scale: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        read_key = _rms_norm_unit(r2_arm, self.key_eps)
        dyn_gate = (self.key_scale * torch.sigmoid(rg_arm)).unsqueeze(-1)
        stat_gate = (self.static_scale * torch.sigmoid(rg_bar_arm)).unsqueeze(-1)
        r = (dyn_gate * read_key + stat_gate * q_bar_arm.to(M_tilde.dtype)).to(M_tilde.dtype)
        out = torch.matmul(r, M_tilde)
        return (out.float() * scale.float()).to(dtype)

    def loom_forward_ref(
        self,
        x_norm: torch.Tensor,
        M: torch.Tensor,
        ve: Optional[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        window: Tuple[int, int],
    ):
        b, t, _ = x_norm.shape
        n, d, v = self.n_head, self.head_dim, self.d_k

        read_gates = self.branch_gate["W_read_gates"](x_norm)
        sg_logits, rg_dyn, rg_stat = read_gates.split((v, 4 * n, 4 * n), dim=-1)
        M_in = _rms_norm_unit(M, _MNORM_EPS) if self.perslot_mnorm else M
        M_tilde = self._m_shift_and_norm_ref(sg_logits, M_in)

        read_down = _gelu_approx(self.c_v(x_norm))
        if self.router_ln:
            read_down = _zero_mean_rms_norm(read_down)
        r2_q = self.W_r2_q(read_down).view(b, t, n, v)
        r2_k = self.W_r2_k(read_down).view(b, t, n, v)
        r2_v = self.W_r2_v(read_down).view(b, t, n, v)
        r2_o = self.W_r2_o(read_down).view(b, t, n, v)
        rg_dyn_arms = rg_dyn.view(b, t, 4, n)
        rg_stat_arms = rg_stat.view(b, t, 4, n)
        q_bar_arms = self.slot_proj["q_bar_all"].view(4, n, v)

        qk_gain = self.c_qk.float()
        vo_gain = self.c_vo.float()

        q_tilde = self._m_read_arm_ref(M_tilde, r2_q, rg_dyn_arms[:, :, 0], rg_stat_arms[:, :, 0], q_bar_arms[0], qk_gain, x_norm.dtype)
        k_tilde = self._m_read_arm_ref(M_tilde, r2_k, rg_dyn_arms[:, :, 1], rg_stat_arms[:, :, 1], q_bar_arms[1], qk_gain, x_norm.dtype)
        v_tilde = self._m_read_arm_ref(M_tilde, r2_v, rg_dyn_arms[:, :, 2], rg_stat_arms[:, :, 2], q_bar_arms[2], vo_gain, x_norm.dtype)
        o_m = self._m_read_arm_ref(M_tilde, r2_o, rg_dyn_arms[:, :, 3], rg_stat_arms[:, :, 3], q_bar_arms[3], vo_gain, x_norm.dtype)

        if ve is not None and self.ve_gate is not None:
            ve_heads = ve.view(b, t, n, d)
            ve_g = 3.0 * torch.sigmoid(self.ve_gate(x_norm[..., : self.ve_gate_channels]))
            v_tilde = v_tilde + ve_g.unsqueeze(-1) * ve_heads

        if self.unified_qk_norm:
            q_raw = self.c_q(x_norm).view(b, t, n, self.rope_dim)
            k_raw = self.c_k(x_norm).view(b, t, n, self.rope_dim)
        else:
            rope_gain = self.c_rope.to(x_norm.dtype)
            q_raw = _rms_norm_unit(self.c_q(x_norm).view(b, t, n, self.rope_dim), self.key_eps) * rope_gain
            k_raw = _rms_norm_unit(self.c_k(x_norm).view(b, t, n, self.rope_dim), self.key_eps) * rope_gain
        q_rope = _apply_rope(q_raw, cos, sin)
        k_rope = _apply_rope(k_raw, cos, sin)
        if self.rope_overwrite:
            qk_content = d - self.rope_dim
            q = torch.cat((q_tilde[..., :qk_content], q_rope), dim=-1)
            k = torch.cat((k_tilde[..., :qk_content], k_rope), dim=-1)
        else:
            q = torch.cat((q_tilde, q_rope), dim=-1)
            k = torch.cat((k_tilde, k_rope), dim=-1)
        if self.unified_qk_norm:
            q = (_rms_norm_unit(q, self.key_eps).float() * self.qk_norm_scale).to(x_norm.dtype)
            k = (_rms_norm_unit(k, self.key_eps).float() * self.qk_norm_scale).to(x_norm.dtype)

        if t > 1:
            q_shift = q[:, 1:]
            k_shift = k[:, :-1]
            v_shift = v_tilde[:, :-1]
            qk_dim = q_shift.shape[-1]
            if qk_dim != d:
                q_shift = q_shift * math.sqrt(qk_dim / d)
            y_shift = flash_attn.flash_attn_func(q_shift, k_shift, v_shift, causal=True, window_size=window)
            attn_out = F.pad(y_shift, (0, 0, 0, 0, 1, 0)) + o_m
        else:
            attn_out = o_m

        dx = self.c_proj(attn_out.reshape(b, t, n * d))
        if not self.write_M:
            return dx, None
        content = (self.write_scale * torch.sigmoid(self.branch_gate["W_wg"](x_norm))).unsqueeze(-1) * _rms_norm_unit(attn_out, self.write_eps)
        w_h = _gelu_approx(self.W_w1(x_norm))
        if self.router_ln:
            w_h = _zero_mean_rms_norm(w_h)
        write_key = _rms_norm_unit(self.W_w2(w_h).view(b, t, n, v), self.write_eps)
        return dx, (write_key, content)

    def ffn_and_write_ref(
        self,
        hidden: torch.Tensor,
        M: torch.Tensor,
        mlp: nn.Module,
        attn_write,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dx_ffn = mlp(hidden)
        if attn_write is None:
            return dx_ffn, M
        b, t, _ = hidden.shape
        n, d, v = self.n_head, self.head_dim, self.d_k
        write_key_attn, content_attn = attn_write
        dM = torch.matmul(write_key_attn.transpose(-1, -2), content_attn)

        mem_content = self.ffn_m(hidden).view(b, t, n, d)
        if self.m_ffn_norm:
            mem_content = _rms_norm_unit(mem_content, self.write_eps)
        content_ffn = (self.write_scale * torch.sigmoid(self.branch_gate["ffn_W_wg"](hidden))).unsqueeze(-1) * mem_content
        f_h = _gelu_approx(self.ffn_W_w1(hidden))
        if self.router_ln:
            f_h = _zero_mean_rms_norm(f_h)
        write_key_ffn = _rms_norm_unit(self.ffn_W_w2(f_h).view(b, t, n, v), self.write_eps)
        dM = dM + torch.matmul(write_key_ffn.transpose(-1, -2), content_ffn)
        return dx_ffn, M + dM

    # ------------------------------------------------------------------
    # Fused CUDA BF16 Triton + `--speedups exact` training path
    # ------------------------------------------------------------------

    def loom_forward_triton(
        self,
        x_norm: torch.Tensor,
        M: torch.Tensor,
        ve: Optional[torch.Tensor],
        cos_2d: torch.Tensor,
        sin_2d: torch.Tensor,
        window: Tuple[int, int],
        b: int,
        t: int,
    ):
        dt = x_norm.dtype
        n, d, v, r = self.n_head, self.head_dim, self.d_k, self.rope_dim

        # ONE cached fused GEMM for all 6 skinny attention projections on `x_norm` (zero `std` cat, zero `aten::add_`!).
        rg_lin = self.branch_gate["W_read_gates"]
        if self.write_M:
            proj_w = (rg_lin.weight, self.c_q.weight, self.c_k.weight, self.branch_gate["W_wg"].weight, self.c_v.weight, self.W_w1.weight)
            proj_out, pad = _cached_fused_linear(self, "_attn_proj_cache", x_norm, proj_w)
            splits = (v, 8 * n, 2 * n * r, n, self.d_r, self.d_r, pad) if pad else (v, 8 * n, 2 * n * r, n, self.d_r, self.d_r)
            parts = proj_out.split(splits, dim=-1)
            shift, gates, std, write_gate, read_down, write_down = parts[:6]
            read_down_act = F.gelu(read_down, approximate="tanh")
            write_down_act = F.gelu(write_down, approximate="tanh")
            if self.router_ln:
                read_down_act = _zero_mean_rms_norm(read_down_act)
                write_down_act = _zero_mean_rms_norm(write_down_act)
        else:
            proj_w = (rg_lin.weight, self.c_q.weight, self.c_k.weight, self.c_v.weight)
            proj_out, pad = _cached_fused_linear(self, "_attn_proj_cache", x_norm, proj_w)
            splits = (v, 8 * n, 2 * n * r, self.d_r, pad) if pad else (v, 8 * n, 2 * n * r, self.d_r)
            parts = proj_out.split(splits, dim=-1)
            shift, gates, std, read_down = parts[:4]
            read_down_act = F.gelu(read_down, approximate="tanh")
            if self.router_ln:
                read_down_act = _zero_mean_rms_norm(read_down_act)
            write_gate = write_down_act = None

        wr2_w = (self.W_r2_q.weight, self.W_r2_k.weight, self.W_r2_v.weight, self.W_r2_o.weight)
        wr2_b = (self.W_r2_q.bias, self.W_r2_k.bias, self.W_r2_v.bias, self.W_r2_o.bias)
        up, wr2_pad = _cached_fused_linear(self, "_wr2_proj_cache", read_down_act, wr2_w, wr2_b)
        if wr2_pad:
            up = up[:, :-wr2_pad]
        static_key = self.slot_proj["q_bar_all"]
        read_biases = rg_lin.bias

        qk_gain = self.c_qk.to(dt)
        vo_gain = self.c_vo.to(dt)
        if self.unified_qk_norm:
            std_in = std.contiguous()
        else:
            rope_gain = self.c_rope.to(dt)
            std_in = rope_rmsnorm_triton(std, rope_gain, r, self.key_eps)

        qw = fa_head_dim(d, r, rope_overwrite=self.rope_overwrite)
        q_mult = 1.0 if self.unified_qk_norm else math.sqrt(qw / d)
        M_in = perslot_mnorm_triton(M, d, v, _MNORM_EPS) if self.perslot_mnorm else M
        q_sub, k_sub, v_sub, o_m = loom_read_triton(
            M_in, shift, std_in, up, gates, static_key, read_biases, qk_gain, vo_gain, cos_2d, sin_2d,
            b, n, d, v, r,
            _MNORM_EPS, self.key_eps, self.key_scale, self.static_scale, q_mult,
            rope_overwrite=self.rope_overwrite,
        )
        if self.unified_qk_norm:
            sc = self.qk_norm_scale
            if qw == d:
                q_sub = qk_rmsnorm_scale_triton(q_sub, sc, self.key_eps)
                k_sub = qk_rmsnorm_scale_triton(k_sub, sc, self.key_eps)
            else:
                # Normalize only the active channels. Attention scales by the padded width.
                active = d if self.rope_overwrite else d + r
                q_real = qk_rmsnorm_scale_triton(q_sub[..., :active], sc * math.sqrt(qw / d), self.key_eps)
                k_real = qk_rmsnorm_scale_triton(k_sub[..., :active], sc, self.key_eps)
                q_sub = F.pad(q_real, (0, qw - active))
                k_sub = F.pad(k_real, (0, qw - active))

        if ve is not None and self.ve_gate is not None and t > 1:
            if qw == d:
                ve_g = 3.0 * torch.sigmoid(self.ve_gate(x_norm[:, : self.ve_gate_channels]).view(b, t, n))
                ve_heads = ve.view(b, t, n, d)
                if _speedup_active("attention") and torch.is_grad_enabled():
                    from nexttransformer.runtime.speedups import patches as sp_patches
                    v_sub = sp_patches.value_residual(v_sub, ve_g, ve_heads)
                else:
                    v_sub = v_sub + ve_g.unsqueeze(-1) * ve_heads
            else:
                x_3d = x_norm.view(b, t, n * d)
                ve_g = 3.0 * torch.sigmoid(self.ve_gate(x_3d[:, :-1, : self.ve_gate_channels]))
                ve_delta = (ve_g.unsqueeze(-1) * ve[:, :-1].view(b, t - 1, n, d)).to(dt)
                v_sub = v_sub + F.pad(ve_delta, (0, qw - d, 0, 0, 0, 1))

        attn_heads = strict_causal_attention_add_triton(q_sub, k_sub, v_sub, o_m, b, t, n, d, window)
        dx = self.c_proj(attn_heads)
        attn_write = (attn_heads, write_gate, write_down_act) if self.write_M else None
        return dx, attn_write

    def ffn_and_write_triton(
        self,
        hidden: torch.Tensor,
        M: torch.Tensor,
        mlp: nn.Module,
        attn_write,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if attn_write is None:
            return mlp(hidden), M
        attn_heads, write_gate, write_down_act = attn_write
        n, d, v = self.n_head, self.head_dim, self.d_k

        # Contiguous multi-projection fan-out: `x_h` and `m_h` are 100% contiguous for fused `ReluSquare`,
        # AND backward fuses all 4 `dh_norm` accumulations into cuBLAS `addmm_` (zero `aten::add_`!).
        x_h, m_h, ffn_write_gate, ffn_addr_down = _multi_linear(
            hidden, (mlp.c_fc, self.ffn_m.c_fc, self.branch_gate["ffn_W_wg"], self.ffn_W_w1)
        )
        dx_ffn = mlp.c_proj(_relu_square(x_h))
        mem_content = self.ffn_m.c_proj(_relu_square(m_h))

        addr_attn = self.W_w2(write_down_act)
        ffn_h = F.gelu(ffn_addr_down, approximate="tanh")
        if self.router_ln:
            ffn_h = _zero_mean_rms_norm(ffn_h)
        addr_ffn = self.ffn_W_w2(ffn_h)
        write_biases = torch.cat((self.branch_gate["W_wg"].bias, self.branch_gate["ffn_W_wg"].bias), dim=0)
        M = loom_write_triton(
            M, attn_heads, write_gate, addr_attn, mem_content, ffn_write_gate, addr_ffn, write_biases,
            n, d, v, self.write_eps, m_ffn_norm=self.m_ffn_norm, write_scale=self.write_scale,
        )
        return dx_ffn, M


class LoomFormerLM(ReferenceLM):
    """Dual-stream LoomFormer (`x` control stream + `M` matrix memory stream) on NextTransformer's shell."""

    def __init__(self, config):
        super().__init__(config)
        if not bool(config.option("use_ve")):
            self.value_embeds = nn.ModuleDict()
            for block in self.transformer.h:
                block.attn.ve_gate = None
        self.embed_write = LoomEmbedWrite(config)

        rope_dim = int(config.option("rope_dim"))
        cos, sin = self._precompute_loom_rope(self.rotary_seq_len, rope_dim)
        self.register_buffer("_loom_cos", cos, persistent=False)
        self.register_buffer("_loom_sin", sin, persistent=False)

    def _precompute_loom_rope(self, seq_len: int, rope_dim: int, device=None) -> Tuple[torch.Tensor, torch.Tensor]:
        if device is None:
            device = self.transformer.wte.weight.device
        half = rope_dim // 2
        fraction = 2.0 * torch.arange(half, dtype=torch.float32, device=device) / rope_dim
        timescale = 10000.0 ** fraction
        positions = torch.arange(seq_len, dtype=torch.float32, device=device)
        angle = positions[:, None] / timescale[None, :]
        return angle.cos().to(COMPUTE_DTYPE).contiguous(), angle.sin().to(COMPUTE_DTYPE).contiguous()

    @torch.no_grad()
    def init_weights(self):
        super().init_weights()
        rope_dim = int(self.config.option("rope_dim"))
        cos, sin = self._precompute_loom_rope(self.rotary_seq_len, rope_dim, device=self.transformer.wte.weight.device)
        self._loom_cos = cos
        self._loom_sin = sin

    def _ordinary_hidden(self, idx: torch.Tensor):
        c = self.config
        x = self._embed_reference(idx)
        b, t, d = x.shape
        d_k = int(c.option("d_k"))

        use_triton = can_use_loom_triton(x, c.head_dim, d_k)
        if t > self._loom_cos.shape[0]:
            rope_dim = int(c.option("rope_dim"))
            cos_full, sin_full = self._precompute_loom_rope(t, rope_dim, device=x.device)
            cos_2d = cos_full.to(x.dtype)
            sin_2d = sin_full.to(x.dtype)
        else:
            cos_2d = self._loom_cos[:t].to(x.dtype)
            sin_2d = self._loom_sin[:t].to(x.dtype)

        cached = None
        backout = c.n_layer // 2

        if use_triton:
            x_flat = x.reshape(b * t, d)
            x0_flat = x_flat
            M = self.embed_write.forward_triton(x_flat)

            use_addnorm = (
                _speedup_active("addnorm")
                and self.training
                and torch.is_grad_enabled()
                and x_flat.dtype == torch.bfloat16
                and x_flat.is_contiguous()
                and d % 4 == 0
                and 128 < d <= 8192
            )
            if use_addnorm:
                from nexttransformer.runtime.speedups.kernels import AddMixNorm, AddNorm, GradSum, MixNorm
                grad_sum = GradSum()
                pending_dx = None
                for i, block in enumerate(self.transformer.h):
                    if pending_dx is None:
                        x_flat, x_norm = MixNorm.apply(
                            self.x0_lambdas[i], x0_flat, self.resid_lambdas[i], x_flat, grad_sum
                        )
                    else:
                        x_flat, x_norm = AddMixNorm.apply(
                            self.x0_lambdas[i], x0_flat, self.resid_lambdas[i], x_flat, pending_dx, grad_sum
                        )
                        pending_dx = None
                    ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
                    window = self._window(i, c.n_layer)
                    dx, attn_write = block.attn.loom_forward_triton(
                        x_norm, M, ve, cos_2d, sin_2d, window, b, t
                    )
                    x_flat, h_norm = AddNorm.apply(x_flat, dx)
                    dx_ffn, M = block.attn.ffn_and_write_triton(h_norm, M, block.mlp, attn_write)
                    if i == backout or i == c.n_layer - 1:
                        x_flat = x_flat + dx_ffn
                        if i == backout:
                            cached = x_flat.view(b, t, d)
                    else:
                        pending_dx = dx_ffn
                    self._record(
                        "block",
                        physical=i,
                        virtual=i,
                        window=window[0],
                        tokens=idx.numel(),
                        sequence_len=t,
                        ve=ve is not None,
                        mixer=c.method,
                    )
                return x_flat.view(b, t, d), cached

            for i, block in enumerate(self.transformer.h):
                x_flat = self.resid_lambdas[i].to(x_flat.dtype) * x_flat + self.x0_lambdas[i].to(x_flat.dtype) * x0_flat
                ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
                window = self._window(i, c.n_layer)
                dx, attn_write = block.attn.loom_forward_triton(
                    backbone.norm(x_flat), M, ve, cos_2d, sin_2d, window, b, t
                )
                x_flat = x_flat + dx
                dx_ffn, M = block.attn.ffn_and_write_triton(backbone.norm(x_flat), M, block.mlp, attn_write)
                x_flat = x_flat + dx_ffn
                if i == backout:
                    cached = x_flat.view(b, t, d)
                self._record(
                    "block",
                    physical=i,
                    virtual=i,
                    window=window[0],
                    tokens=idx.numel(),
                    sequence_len=t,
                    ve=ve is not None,
                    mixer=c.method,
                )
            return x_flat.view(b, t, d), cached

        x0 = x
        M = self.embed_write.forward_ref(x)
        for i, block in enumerate(self.transformer.h):
            x = self.resid_lambdas[i].to(x.dtype) * x + self.x0_lambdas[i].to(x.dtype) * x0
            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
            window = self._window(i, c.n_layer)
            dx, attn_write = block.attn.loom_forward_ref(backbone.norm(x), M, ve, cos_2d, sin_2d, window)
            x = x + dx
            dx_ffn, M = block.attn.ffn_and_write_ref(backbone.norm(x), M, block.mlp, attn_write)
            x = x + dx_ffn
            if i == backout:
                cached = x
            self._record(
                "block",
                physical=i,
                virtual=i,
                window=window[0],
                tokens=idx.numel(),
                sequence_len=t,
                ve=ve is not None,
                mixer=c.method,
            )
        return x, cached


def mixer(config, layer: int) -> LoomAttention:
    return LoomAttention(config, layer)


def ffn(config, layer: int):
    from types import SimpleNamespace
    from nexttransformer.models.lm import FlexibleMLP
    last_w = int(config.option("last_ffn_x_width"))
    if layer == config.n_layer - 1 and last_w > 0:
        return FlexibleMLP(SimpleNamespace(width=config.width, mlp_width=last_w))
    return FlexibleMLP(config)


model = LoomFormerLM


@torch.no_grad()
def init(model: LoomFormerLM):
    """LoomFormer initialization adapted to NextTransformer's RMS-normalized embeddings and AdamW LR."""
    c = model.config
    d = c.width
    n = c.heads
    d_k = int(c.option("d_k"))
    init_std = float(c.option("init_std"))
    read_bias = _logit(float(c.option("read_gate_init")))
    stat_init = float(c.option("static_read_gate_init"))
    stat_bias = math.log(stat_init / (1.1 - stat_init))
    w_scale = float(c.option("write_gate_scale"))
    w_init = float(c.option("write_gate_init"))
    ew_init = float(c.option("embed_write_gate_init"))
    write_bias = math.log(w_init / (w_scale - w_init))
    embed_write_bias = math.log(ew_init / (w_scale - ew_init))
    s_min = float(c.option("m_shift_init_min"))
    s_max = float(c.option("m_shift_init_max"))
    shift_probs = torch.linspace(s_min, s_max, d_k, dtype=torch.float32)
    shift_biases = torch.log(shift_probs / (1.0 - shift_probs))

    # EmbedWrite: W_e initialized at 1/sqrt(D) so W_e(norm(wte(idx))) has unit RMS at step 0.
    ew = model.embed_write
    nn.init.normal_(ew.W_e.weight, 0.0, d ** -0.5)
    nn.init.normal_(ew.W_w1.weight, 0.0, init_std)
    nn.init.normal_(ew.W_w2.weight, 0.0, init_std)
    ew.W_w2.bias.zero_()
    nn.init.normal_(ew.branch_gate["W_wg"].weight, 0.0, init_std)
    ew.branch_gate["W_wg"].bias.fill_(embed_write_bias)

    for block in model.transformer.h:
        attn: LoomAttention = block.attn
        nn.init.normal_(attn.c_q.weight, 0.0, init_std)
        nn.init.normal_(attn.c_k.weight, 0.0, init_std)
        nn.init.normal_(attn.c_v.weight, 0.0, init_std)
        nn.init.normal_(attn.c_proj.weight, 0.0, init_std)

        # Packed read gates: [d_k (W_sg), 4*n (W_rg), 4*n (W_rg_bar)]
        rg = attn.branch_gate["W_read_gates"]
        rg.weight.zero_()
        rg.bias[:d_k].copy_(shift_biases.to(device=rg.bias.device, dtype=rg.bias.dtype))
        rg.bias[d_k : d_k + 4 * n].fill_(read_bias)
        rg.bias[d_k + 4 * n :].fill_(stat_bias)

        # Independent 4-arm W_r2_{q,k,v,o}: clone arm o from arm v (official modeling_loomformer.py:390)
        for wr2 in (attn.W_r2_q, attn.W_r2_k, attn.W_r2_v, attn.W_r2_o):
            nn.init.normal_(wr2.weight, 0.0, init_std)
            wr2.bias.zero_()
        attn.W_r2_o.weight.copy_(attn.W_r2_v.weight)

        # Packed 4-arm q_bar_{q,k,v,o}: all 4 arms N(0, d_k^-0.5), clone arm o (3) from arm v (2)
        qb = attn.slot_proj["q_bar_all"]
        nn.init.normal_(qb, 0.0, d_k ** -0.5)
        qb[3 * n : 4 * n].copy_(qb[2 * n : 3 * n])

        c_qk_init = float(c.option("c_qk_init"))
        c_vo_init = float(c.option("c_vo_init"))
        attn.c_qk.fill_(c_qk_init)
        attn.c_vo.fill_(c_vo_init)
        if attn.c_rope is not None:
            attn.c_rope.fill_(c_qk_init)

        if attn.ve_gate is not None:
            attn.ve_gate.weight.zero_()

        if attn.write_M:
            nn.init.normal_(attn.W_w1.weight, 0.0, init_std)
            nn.init.normal_(attn.W_w2.weight, 0.0, init_std)
            attn.W_w2.bias.zero_()
            nn.init.normal_(attn.branch_gate["W_wg"].weight, 0.0, init_std)
            attn.branch_gate["W_wg"].bias.fill_(write_bias)
            nn.init.normal_(attn.branch_gate["ffn_W_wg"].weight, 0.0, init_std)
            attn.branch_gate["ffn_W_wg"].bias.fill_(write_bias)

            nn.init.normal_(attn.ffn_m.c_fc.weight, 0.0, init_std)
            nn.init.normal_(attn.ffn_m.c_proj.weight, 0.0, init_std)
            nn.init.normal_(attn.ffn_W_w1.weight, 0.0, init_std)
            nn.init.normal_(attn.ffn_W_w2.weight, 0.0, init_std)
            attn.ffn_W_w2.bias.zero_()


def check(config):
    for name in ("d_k", "d_r", "rope_dim", "ffn_m_width"):
        val = config.option(name)
        if not isinstance(val, int) or isinstance(val, bool) or val < 1:
            raise ValueError(f"loomformer option {name} must be a positive integer")
    rope_dim = int(config.option("rope_dim"))
    if rope_dim % 2 != 0:
        raise ValueError("loomformer rope_dim must be even")
    if bool(config.option("rope_overwrite")) and rope_dim > config.head_dim:
        raise ValueError("loomformer rope_dim cannot exceed head_dim when rope_overwrite is true")
    for gname in ("c_qk_init", "c_vo_init", "qk_norm_scale"):
        gval = float(config.option(gname))
        if not math.isfinite(gval) or gval <= 0.0:
            raise ValueError(f"loomformer {gname} must be positive")
    w_scale = float(config.option("write_gate_scale"))
    if not math.isfinite(w_scale) or w_scale <= 0.0:
        raise ValueError("loomformer write_gate_scale must be positive")
    for name in ("read_gate_init", "m_shift_init", "m_shift_init_min", "m_shift_init_max"):
        p = float(config.option(name))
        if not (0.0 < p < 1.0):
            raise ValueError(f"loomformer option {name} must lie in (0, 1)")
    for name in ("write_gate_init", "embed_write_gate_init"):
        p = float(config.option(name))
        if not (0.0 < p < w_scale):
            raise ValueError(f"loomformer option {name} must lie in (0, write_gate_scale)")
    last_w = int(config.option("last_ffn_x_width"))
    if last_w < 0:
        raise ValueError("loomformer last_ffn_x_width must be >= 0")
    sp = float(config.option("static_read_gate_init"))
    if not (0.0 < sp < 1.1):
        raise ValueError("loomformer static_read_gate_init must lie in (0, 1.1)")
    if config.window_pattern != "L":
        raise ValueError("loomformer uses full causal attention in every layer (window_pattern L)")

"""Temporal Closed-Loop Butterfly Residual (Temporal-CLB: Clean-CLB + Canon A-D).

Combines two orthogonal inductive biases inside a single self-contained residual plugin:
  1. Depth-wise Multi-Stream Working Memory (Clean-CLB):
     Pure Markovian, zero-x0, 8-stream (G=24, Dh=64) pure-rational closed-loop Cayley SO(8)
     butterfly transition with 3-role Q/K/V readout, asymmetric C^2 rational carry, and exact
     analytical reversible FP16 Triton backward (with a pure-PyTorch reference path).
  2. Sequence-Local Temporal Mixing (Canon A-D):
     Zero-initialized 4-tap causal depthwise convolution residuals placed strictly inside the
     sublayer path so the outer reversible SO(8) transition and backward remain 100% intact:
       - Canon-A: on each attention readout stream (u_q, u_k, u_v) before RMSNorm
       - Canon-B: on projected Q, K, V before Value Embeddings, RoPE, and QK-norm
       - Canon-C: on the MLP readout stream before RMSNorm
       - Canon-D: on the MLP hidden activations before squared ReLU

At initialization (Canon weights = 0), every Canon layer is the exact identity, so step-0
forward dynamics match pure Clean-CLB identically.
"""
from __future__ import annotations

import json
import math
import os
from typing import Optional

import torch
import torch._C as _C
from torch import nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensor
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from nanochat.flash_attention import flash_attn
from nexttransformer.models import backbone
from nexttransformer.models.backbone import CausalSelfAttention, Linear
from nexttransformer.models.lm import ReferenceLM
try:
    from nexttransformer.runtime.speedups import patches as _speedup_patches
except Exception:
    _speedup_patches = None

from .kernels_canon import (
    can_use_canon_triton,
    triton_canon_residual,
)
from .kernels_s4 import (
    ReversibleCLBS4Box,
    can_use_clb_triton,
    carry_gamma_ref,
    ref_clb_s4_step,
    silu_rmsnorm,
    triton_clb_s4_seed,
    triton_clb_s4_step,
)
from .kernels_s8 import (
    ReversibleCLBS8Box,
    ref_clb_s8_feat26,
    ref_clb_s8_step,
    triton_clb_s8_feat26,
    triton_clb_s8_rev_step,
    triton_clb_s8_seed,
)

_len_torch_dispatch_stack = _C._len_torch_dispatch_stack
frozen = ("resid_lambdas", "x0_lambdas", "backout_lambda")


def _speedups_active() -> bool:
    return _speedup_patches is not None and getattr(backbone.norm, "__name__", "") == "fast_norm"


def _gauss_zerosum_(param: torch.Tensor, center: float, std: float, stream_dim: int = -2) -> None:
    eta = torch.randn_like(param) * std
    eta = eta - eta.mean(dim=stream_dim, keepdim=True)
    param.copy_(center + eta)


class Canon(nn.Module):
    """Causal depthwise convolution over the last `size` positions, added to its input; starts as identity."""

    def __init__(self, width: int, size: int = 4):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(int(width), 1, int(size)))
        self.size = int(size)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.weight.device.type == "meta":
            return
        nn.init.zeros_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if can_use_canon_triton(x, self.size):
            return triton_canon_residual(x, self.weight)
        y = F.conv1d(
            F.pad(x.transpose(1, 2), (self.size - 1, 0)),
            self.weight.to(x.dtype),
            groups=x.shape[-1],
        )
        return x + y.transpose(1, 2)


class TemporalCLBAttention(CausalSelfAttention):
    """Shell causal self-attention with optional Canon-B on Q, K, V and 3-role (xq, xk, xv) support."""

    def __init__(self, config, layer: int):
        super().__init__(config, layer)
        canon_size = int(config.option("canon_size"))
        if bool(config.option("use_canon_b")):
            self.canon_qkv = nn.ModuleList(Canon(self.n_embd, size=canon_size) for _ in range(3))
        else:
            self.canon_qkv = None

    def forward_qkv(
        self,
        xq: torch.Tensor,
        xk: torch.Tensor,
        xv: torch.Tensor,
        ve: Optional[torch.Tensor],
        cos_sin: tuple[torch.Tensor, torch.Tensor],
        window_size: tuple[int, int],
    ) -> torch.Tensor:
        B, T, _ = xq.size()
        q = self.c_q(xq)
        k = self.c_k(xk)
        v = self.c_v(xv)
        if self.canon_qkv is not None:
            q = self.canon_qkv[0](q)
            k = self.canon_qkv[1](k)
            v = self.canon_qkv[2](v)
        q = q.view(B, T, self.n_head, self.head_dim)
        k = k.view(B, T, self.n_kv_head, self.head_dim)
        v = v.view(B, T, self.n_kv_head, self.head_dim)
        use_fast = _speedups_active() and not isinstance(q, FakeTensor) and _len_torch_dispatch_stack() == 0
        if ve is not None:
            ve = ve.to(xv.dtype).view(B, T, self.n_kv_head, self.head_dim)
            gate = 3 * torch.sigmoid(self.ve_gate(xv[..., :self.ve_gate_channels]))
            if use_fast:
                v = _speedup_patches.value_residual(v, gate, ve)
            else:
                v = v + gate.unsqueeze(-1) * ve
        cos, sin = cos_sin
        if use_fast:
            q = _speedup_patches.rope_norm_scale(q, cos, sin)
            k = _speedup_patches.rope_norm_scale(k, cos, sin)
        else:
            q, k = backbone.apply_rotary_emb(q, cos, sin), backbone.apply_rotary_emb(k, cos, sin)
            q, k = backbone.norm(q) * 1.2, backbone.norm(k) * 1.2
        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)
        return self.c_proj(y.contiguous().view(B, T, -1))

    def forward(self, x, ve, cos_sin, window_size, kv_cache):
        if kv_cache is not None:
            raise NotImplementedError("training and full-sequence evaluation only")
        return self.forward_qkv(x, x, x, ve, cos_sin, window_size)


class TemporalCLBMLP(nn.Module):
    """Shell squared-ReLU MLP with optional Canon-D on hidden activations before nonlinearity."""

    def __init__(self, config):
        super().__init__()
        self.c_fc = Linear(config.width, config.mlp_width, bias=False)
        self.c_proj = Linear(config.mlp_width, config.width, bias=False)
        if bool(config.option("use_canon_d")):
            self.canon = Canon(config.mlp_width, size=int(config.option("canon_size")))
        else:
            self.canon = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c_fc(x)
        if self.canon is not None:
            h = self.canon(h)
        return self.c_proj(F.relu(h).square())


class TemporalCLBSeedHead(nn.Module):
    """Layer-0 multi-stream readout head."""

    def __init__(self, width: int, groups: int, streams: int, attn_roles: int, read_mode: str):
        super().__init__()
        self.groups = int(groups)
        self.streams = int(streams)
        self.dh = int(width) // self.groups
        self.attn_roles = int(attn_roles)
        self.scalar_read = (read_mode == "scalar")

        d_last = 1 if self.scalar_read else self.dh
        self.R_c0 = nn.Parameter(torch.empty(self.attn_roles, self.groups, self.streams, d_last))

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.R_c0.device.type == "meta":
            return
        _gauss_zerosum_(self.R_c0, center=1.0 / self.streams, std=0.02, stream_dim=-2)

    def rc_full(self) -> torch.Tensor:
        if self.scalar_read:
            return self.R_c0.expand(self.attn_roles, self.groups, self.streams, self.dh).contiguous()
        return self.R_c0


class TemporalCLBSublayer(nn.Module):
    """Single pure-Markovian Clean-CLB transition + next-sublayer readout (zero x0)."""

    def __init__(
        self,
        width: int,
        groups: int,
        streams: int,
        n_roles_out: int,
        read_mode: str,
        rank_h: int,
        ctrl_act: str,
        use_geo: bool,
        use_wphi: bool,
        use_y_fb: bool,
        sublayer_idx: int,
    ):
        super().__init__()
        self.width = int(width)
        self.groups = int(groups)
        self.streams = int(streams)
        self.dh = self.width // self.groups
        self.n_roles_out = int(n_roles_out)
        self.scalar_read = (read_mode == "scalar")
        self.rank_h = int(rank_h)
        self.ctrl_act = str(ctrl_act)
        self.use_geo = bool(use_geo)
        self.use_wphi = bool(use_wphi)
        self.use_y_fb = bool(use_y_fb)
        self.reverse_bf = (int(sublayer_idx) % 2 == 1)

        self.n_wings = 6 if self.streams == 4 else 12
        self.p0_dim = self.n_wings + 2 * self.streams      # [t_0, u_0, w_0]
        self.c_dim = self.p0_dim + self.streams * self.n_roles_out
        self.f_dim = 16 if self.streams == 4 else 26
        self.phi_in_dim = self.groups * self.f_dim

        # 1. Static transition prior p_0 = [t_0=0, u_0=0, w_0=1+/-0.03]
        self.p_0 = nn.Parameter(torch.empty(self.groups, self.p0_dim))
        # 2. Next-sublayer readout basis R_c_next
        r_last = 1 if self.scalar_read else self.dh
        self.R_c_next = nn.Parameter(torch.empty(self.n_roles_out, self.groups, self.streams, r_last))
        # 3. 2nd-order intra-group collision skip W_geo * phi(X, Y)
        if self.use_geo:
            self.W_geo = nn.Parameter(torch.empty(self.groups, self.f_dim, self.c_dim))
        else:
            self.register_parameter("W_geo", None)
        # 4. 1st-order cross-group semantic & state controller C_sem(u_bar, RMSNorm(Y), vec(phi))
        if self.rank_h > 0:
            self.W_u = nn.Parameter(torch.empty(self.rank_h, self.width))
            if self.use_y_fb:
                self.W_y = nn.Parameter(torch.empty(self.rank_h, self.width))
            else:
                self.register_parameter("W_y", None)
            if self.use_wphi:
                self.W_phi = nn.Parameter(torch.empty(self.rank_h, self.phi_in_dim))
            else:
                self.register_parameter("W_phi", None)
            self.W_2 = nn.Parameter(torch.empty(self.groups * self.c_dim, self.rank_h))
        else:
            for name in ("W_u", "W_y", "W_phi", "W_2"):
                self.register_parameter(name, None)

        self._diag_buf: dict[str, float] | None = None

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.p_0.device.type == "meta":
            return
        self.p_0.zero_()
        w0 = self.p_0[:, self.n_wings + self.streams :]
        _gauss_zerosum_(w0, center=1.0, std=0.03, stream_dim=-1)
        _gauss_zerosum_(self.R_c_next, center=1.0 / self.streams, std=0.02, stream_dim=-2)
        if self.W_geo is not None:
            self.W_geo.zero_()
        if self.W_u is not None:
            fan_mult = 1.0 + (1.0 if self.W_y is not None else 0.0) + (1.0 if self.W_phi is not None else 0.0)
            nn.init.normal_(self.W_u, std=(fan_mult * self.width) ** -0.5)
            if self.W_y is not None:
                nn.init.normal_(self.W_y, std=(fan_mult * self.width) ** -0.5)
            if self.W_phi is not None:
                nn.init.normal_(self.W_phi, std=(fan_mult * self.phi_in_dim) ** -0.5)
            self.W_2.zero_()

    def rc_full(self) -> torch.Tensor:
        if self.scalar_read:
            return self.R_c_next.expand(self.n_roles_out, self.groups, self.streams, self.dh).contiguous()
        return self.R_c_next

    def build_ctrl_sem(
        self,
        u_bar: torch.Tensor,
        y: torch.Tensor,
        phi_flat: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if self.W_u is None:
            return None
        B, T, D = y.shape
        dt = y.dtype
        z = F.linear(u_bar.to(dt), self.W_u.to(dt)).reshape(-1, self.rank_h)
        if self.W_y is not None:
            y_norm = F.rms_norm(y, (D,), eps=1e-6).to(dt)
            z = torch.addmm(z, y_norm.reshape(-1, D), self.W_y.to(dt).t())
        if self.W_phi is not None and phi_flat is not None:
            z = torch.addmm(z, phi_flat.to(dt).reshape(-1, self.phi_in_dim), self.W_phi.to(dt).t())
        z = z.view(B, T, self.rank_h)

        inv_sqrt_r = self.rank_h ** -0.5
        if self.ctrl_act == "silu_rmsnorm":
            h = silu_rmsnorm(z, eps=1e-6, scale=inv_sqrt_r)
        else:
            h = z * inv_sqrt_r
        return F.linear(h, self.W_2.to(h.dtype)).view(B, T, self.groups, self.c_dim)


class TemporalCLBModel(ReferenceLM):
    def __init__(self, config):
        super().__init__(config)
        streams = int(config.option("streams"))
        groups = int(config.option("groups"))
        attn_roles = int(config.option("attn_roles"))
        read_mode = str(config.option("read_mode"))
        rank_h = int(config.option("rank_h"))
        ctrl_act = str(config.option("ctrl_act"))
        use_geo = bool(config.option("use_geo"))
        use_wphi = bool(config.option("use_wphi"))
        use_y_fb = bool(config.option("use_y_fb"))
        use_rot = bool(config.option("use_rot"))
        eps_req = float(config.option("eps_gamma"))
        eps_neg_req = float(config.option("eps_neg"))
        anchor_every = int(config.option("anchor_every"))
        canon_size = int(config.option("canon_size"))
        use_canon_a = bool(config.option("use_canon_a"))
        use_canon_c = bool(config.option("use_canon_c"))

        L = float(max(1, config.n_layer))
        # Depth-cap ONLY positive carry eps_pos to prevent multi-layer exponential norm runaway;
        # keep negative erasure eps_neg unclamped so 1-step slot erasure stays sharp at deep scales.
        self.eps_pos = min(eps_req, 9.0 / L) if eps_req > 0.0 else 0.0
        self.eps_neg = eps_neg_req if eps_neg_req > 0.0 else self.eps_pos
        self.bf_streams = streams
        self.bf_groups = groups
        self.bf_dh = config.width // groups
        self.attn_roles = attn_roles
        self.use_y_fb = use_y_fb
        self.use_rot = use_rot
        self.anchor_every = max(1, anchor_every)
        self.n_sub = 2 * config.n_layer

        if use_canon_a:
            self.canon_a = nn.ModuleList(
                nn.ModuleList(Canon(config.width, size=canon_size) for _ in range(attn_roles))
                for _ in range(config.n_layer)
            )
        else:
            self.canon_a = None

        if use_canon_c:
            self.canon_c = nn.ModuleList(Canon(config.width, size=canon_size) for _ in range(config.n_layer))
        else:
            self.canon_c = None

        seed_head = TemporalCLBSeedHead(
            width=config.width, groups=groups, streams=streams,
            attn_roles=attn_roles, read_mode=read_mode,
        )
        sublayers = []
        for s in range(self.n_sub):
            next_is_attn = (s % 2 == 1) and (s + 1 < self.n_sub)
            n_roles_out = attn_roles if next_is_attn else 1
            sublayers.append(
                TemporalCLBSublayer(
                    width=config.width, groups=groups, streams=streams,
                    n_roles_out=n_roles_out, read_mode=read_mode, rank_h=rank_h,
                    ctrl_act=ctrl_act, use_geo=use_geo, use_wphi=use_wphi,
                    use_y_fb=use_y_fb, sublayer_idx=s,
                )
            )
        self.residual_maps = nn.ModuleList([seed_head, *sublayers])

        self._diag_enabled = os.environ.get("BF_DIAG", "0") == "1"
        self._diag_every = int(os.environ.get("BF_DIAG_EVERY", "25"))
        self._diag_armed = False
        self._probe_subs = {min(4, self.n_sub - 1), self.n_sub // 2, self.n_sub - 1}

    def set_step(self, step: int) -> None:
        super().set_step(step)
        if not self._diag_enabled:
            return
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return
        if step == 1 or (step > 0 and step % self._diag_every == 0):
            with torch.no_grad():
                buckets = {"attn": 0.0, "mlp": 0.0, "canon": 0.0, "resid_op": 0.0, "router": 0.0}
                for name, p in self.named_parameters():
                    if p.grad is None:
                        continue
                    g2 = float(p.grad.detach().float().square().sum().item())
                    if "residual_maps" in name:
                        buckets["router" if name.endswith((".W_geo", ".W_2")) else "resid_op"] += g2
                    elif "canon" in name:
                        buckets["canon"] += g2
                    elif ".attn." in name or "value_embeds" in name:
                        buckets["attn"] += g2
                    elif ".mlp." in name:
                        buckets["mlp"] += g2
                probes = {
                    f"s{s}": self.residual_maps[1 + s]._diag_buf
                    for s in sorted(self._probe_subs)
                    if self.residual_maps[1 + s]._diag_buf is not None
                }
                print(
                    json.dumps(
                        {"event": "bf_diag", "step": int(step), "gn": {k: round(math.sqrt(v), 5) for k, v in buckets.items()}, "probes": probes},
                        separators=(",", ":"),
                    ),
                    flush=True,
                )
                for m in self.residual_maps[1:]:
                    m._diag_buf = None
        nxt = step + 1
        self._diag_armed = (nxt == 1) or (nxt % self._diag_every == 0)

    @torch.no_grad()
    def _record_probe_tensor(self, rm: TemporalCLBSublayer, X_new: torch.Tensor) -> None:
        G, S, Dh = self.bf_groups, self.bf_streams, self.bf_dh
        Xs = X_new[:, ::8].detach().float().permute(0, 1, 3, 2, 4).reshape(-1, S, G * Dh)[:64]
        Xn = F.normalize(Xs, dim=-1)
        sim = torch.matmul(Xn, Xn.transpose(-1, -2))
        mask = ~torch.eye(S, dtype=torch.bool, device=sim.device)
        cos_ij = float(sim[:, mask].mean().item())
        gram = torch.matmul(Xs, Xs.transpose(-1, -2))
        eig = torch.linalg.eigvalsh(gram).clamp_min(1e-12)
        pe = eig / eig.sum(dim=-1, keepdim=True)
        erank = float((-(pe * pe.log()).sum(dim=-1)).exp().mean().item())
        X_sub = X_new[:, ::8].detach().float()
        x_bar = X_sub.mean(dim=-2)
        sig_xb = float(x_bar.square().mean().item())
        dx_r = float((X_sub - x_bar.unsqueeze(-2)).square().mean().item() / max(1e-8, sig_xb))
        p0 = rm.p_0.detach().float()
        deg0 = float((2.0 * torch.atan((0.5 * p0[:, :rm.n_wings]).abs()) * (180.0 / math.pi)).mean().item()) if self.use_rot else 0.0
        gam0 = carry_gamma_ref(p0[:, rm.n_wings : rm.n_wings + S], self.eps_pos, self.eps_neg)
        rm._diag_buf = {
            "cos": round(cos_ij, 4),
            "erank": round(erank, 3),
            "rms": round(float(Xs.square().mean().sqrt().item()), 3),
            "dx_r": round(dx_r, 4),
            "max_r": round(float(X_sub.abs().max().item()) / max(1e-6, math.sqrt(sig_xb)), 2),
            "t0_deg": round(deg0, 2),
            "g0_p50": round(float(gam0.median().item()), 3),
            "wgeo": round(float(rm.W_geo.detach().float().square().mean().sqrt().item()), 4) if rm.W_geo is not None else 0.0,
        }

    def _attention_branch_with_ubar(self, u_attn, idx, physical):
        c = self.config
        attn = self.transformer.h[physical].attn
        ve = self.value_embeds[str(physical)](idx) if str(physical) in self.value_embeds else None
        window = self._window(physical, c.n_layer)
        if self.canon_a is not None:
            if self.attn_roles == 1:
                u_attn = self.canon_a[physical][0](u_attn)
            else:
                u_attn = torch.stack(
                    [self.canon_a[physical][r](u_attn[r]) for r in range(self.attn_roles)],
                    dim=0,
                )
        u_normed = backbone.norm(u_attn)

        if self.attn_roles == 1:
            T = u_normed.shape[1]
            cos_sin = (self.cos[:, :T], self.sin[:, :T])
            y = attn.forward_qkv(u_normed, u_normed, u_normed, ve, cos_sin, window)
            self._record(
                "block", physical=physical, virtual=physical, window=window[0], tokens=idx.numel(),
                sequence_len=T, ve=ve is not None, mixer="softmax", residual=c.method,
            )
            return y, u_normed

        _, B, T, _ = u_normed.shape
        xq, xk, xv = u_normed[0], u_normed[1], u_normed[2]
        u_bar = u_normed.mean(dim=0)
        cos_sin = (self.cos[:, :T], self.sin[:, :T])
        y = attn.forward_qkv(xq, xk, xv, ve, cos_sin, window)
        self._record(
            "block", physical=physical, virtual=physical, window=window[0], tokens=idx.numel(),
            sequence_len=T, ve=ve is not None, mixer="softmax", residual=c.method,
        )
        return y, u_bar

    def _mlp_branch_with_ubar(self, u_cur: torch.Tensor, physical: int):
        if self.canon_c is not None:
            u_cur = self.canon_c[physical](u_cur)
        u_bar = backbone.norm(u_cur)
        y = self.transformer.h[physical].mlp(u_bar)
        return y, u_bar

    def _unpack_u(self, u_tensor: torch.Tensor, n_roles: int, B: int, T: int, D: int):
        if n_roles == 1:
            return u_tensor[0].reshape(B, T, D)
        return u_tensor.reshape(n_roles, B, T, D)

    def _ordinary_hidden(self, idx):
        x0 = self._embed_reference(idx)
        B, T, D = x0.shape
        G, S, Dh = self.bf_groups, self.bf_streams, self.bf_dh
        seed_head: TemporalCLBSeedHead = self.residual_maps[0]
        sublayers = self.residual_maps[1:]
        n_sub = len(sublayers)
        capture = self._diag_armed and self.training and torch.is_grad_enabled() and x0.is_cuda

        # ---- Fast Path A: S=4 1-Warp Fused Reversible Triton Kernel (G=24, Dh=64) ----
        if S == 4 and can_use_clb_triton(x0, Dh, S):
            box = ReversibleCLBS4Box()
            u_cur_t, tok = triton_clb_s4_seed(x0, seed_head.rc_full(), G, box)
            u_cur = self._unpack_u(u_cur_t, self.attn_roles, B, T, D)
            for s in range(n_sub):
                rm: TemporalCLBSublayer = sublayers[s]
                if s % 2 == 0:
                    y, u_bar = self._attention_branch_with_ubar(u_cur, idx, s // 2)
                else:
                    y, u_bar = self._mlp_branch_with_ubar(u_cur, s // 2)
                ctrl_sem = rm.build_ctrl_sem(u_bar, y)
                is_anchor = (s == n_sub - 1) or ((s + 1) % self.anchor_every == 0)
                u_next_t, tok = triton_clb_s4_step(
                    tok, y.view(B, T, G, Dh),
                    rm.p_0, rm.rc_full(), rm.W_geo, ctrl_sem,
                    box, is_anchor, self.eps_pos, self.eps_neg,
                    rm.reverse_bf, self.use_y_fb, self.use_rot,
                )
                if capture and s in self._probe_subs:
                    self._record_probe_tensor(rm, box.x_hat.float() * box.scale.unsqueeze(-1).unsqueeze(-1))
                u_cur = self._unpack_u(u_next_t, rm.n_roles_out, B, T, D)
                self._record("residual_map", sublayer=s, streams=S, tokens=idx.numel())
            if not torch.is_grad_enabled():
                box.clear()
            return u_cur, None

        # ---- Fast Path B: S=8 1-Warp 2-Kernel Reversible Triton Engine (G=24, Dh=64) ----
        if S == 8 and can_use_clb_triton(x0, Dh, S):
            box = ReversibleCLBS8Box()
            u_cur_t, tok = triton_clb_s8_seed(x0, seed_head.rc_full(), G, box)
            u_cur = self._unpack_u(u_cur_t, self.attn_roles, B, T, D)
            for s in range(n_sub):
                rm: TemporalCLBSublayer = sublayers[s]
                if s % 2 == 0:
                    y, u_bar = self._attention_branch_with_ubar(u_cur, idx, s // 2)
                else:
                    y, u_bar = self._mlp_branch_with_ubar(u_cur, s // 2)
                yg = y.view(B, T, G, Dh)
                need_geo = rm.W_geo is not None
                need_flat = rm.W_phi is not None
                if need_geo or need_flat:
                    f26_g, phi_flat, tok_mid = triton_clb_s8_feat26(
                        tok, yg, box, self.use_y_fb, need_geo, need_flat,
                    )
                    ctrl_geo_g = torch.bmm(f26_g, rm.W_geo.to(y.dtype)) if need_geo else None
                else:
                    tok_mid = tok
                    phi_flat = None
                    ctrl_geo_g = None
                ctrl_sem = rm.build_ctrl_sem(u_bar, y, phi_flat)
                is_anchor = (s == n_sub - 1) or ((s + 1) % self.anchor_every == 0)
                u_next_t, tok = triton_clb_s8_rev_step(
                    tok_mid, yg, rm.p_0, rm.rc_full(), ctrl_sem, ctrl_geo_g,
                    box, is_anchor, self.eps_pos, self.eps_neg, rm.reverse_bf, self.use_rot,
                )
                if capture and s in self._probe_subs:
                    self._record_probe_tensor(rm, box.x_hat.float() * box.scale.unsqueeze(-1).unsqueeze(-1))
                u_cur = self._unpack_u(u_next_t, rm.n_roles_out, B, T, D)
                self._record("residual_map", sublayer=s, streams=S, tokens=idx.numel())
            if not torch.is_grad_enabled():
                box.clear()
            return u_cur, None

        # ---- Exact Reference & G=1 Vectorized Path (checkpointed on CUDA training to save VRAM) ----
        use_ckpt = (
            self.training
            and torch.is_grad_enabled()
            and x0.is_cuda
            and not isinstance(x0, FakeTensor)
            and _len_torch_dispatch_stack() == 0
            and os.environ.get("CLB_TRITON", "1") != "0"
        )
        x0g_ref = x0.view(B, T, G, Dh)
        X = x0g_ref.unsqueeze(3).expand(B, T, G, S, Dh).float()
        rc0f = seed_head.R_c0.float()
        u0_list = [(rc0f[ri].sum(dim=-2)[None, None, :, :] * x0g_ref.float()).to(x0.dtype) for ri in range(self.attn_roles)]
        u_cur = self._unpack_u(torch.stack(u0_list, dim=0), self.attn_roles, B, T, D)

        for s in range(n_sub):
            rm = sublayers[s]
            if s % 2 == 0:
                y, u_bar = self._attention_branch_with_ubar(u_cur, idx, s // 2)
            else:
                y, u_bar = self._mlp_branch_with_ubar(u_cur, s // 2)
            yg = y.view(B, T, G, Dh)

            if S == 4:
                ctrl_sem = rm.build_ctrl_sem(u_bar, y)
                if use_ckpt:
                    def _step4(X_i, y_i, cs_i, _rm=rm):
                        return ref_clb_s4_step(
                            X_i, y_i, _rm.p_0, _rm.R_c_next, _rm.W_geo, cs_i,
                            self.eps_pos, self.eps_neg,
                            _rm.reverse_bf, self.use_y_fb, self.use_rot,
                        )
                    if ctrl_sem is not None:
                        X, u_next_t = grad_checkpoint(_step4, X, yg, ctrl_sem, use_reentrant=False)
                    else:
                        X, u_next_t = grad_checkpoint(lambda a, b: _step4(a, b, None), X, yg, use_reentrant=False)
                else:
                    X, u_next_t = ref_clb_s4_step(
                        X, yg, rm.p_0, rm.R_c_next, rm.W_geo, ctrl_sem,
                        self.eps_pos, self.eps_neg,
                        rm.reverse_bf, self.use_y_fb, self.use_rot,
                    )
            else:
                def _step8(X_i, u_b_i, y_i, _rm=rm):
                    need_f26 = (_rm.W_geo is not None) or (_rm.W_phi is not None)
                    f26_i = ref_clb_s8_feat26(X_i, y_i, self.use_y_fb) if need_f26 else None
                    phi_flat = f26_i.to(y_i.dtype).reshape(B, T, G * 26) if (_rm.W_phi is not None and f26_i is not None) else None
                    cs_i = _rm.build_ctrl_sem(u_b_i, y_i.reshape(B, T, D), phi_flat)
                    cg_i = torch.einsum("btgf,gfc->btgc", f26_i.to(y_i.dtype), _rm.W_geo.to(y_i.dtype)) if (_rm.W_geo is not None and f26_i is not None) else None
                    ctrl_i = cg_i if cs_i is None else (cs_i if cg_i is None else (cs_i + cg_i))
                    return ref_clb_s8_step(
                        X_i, y_i, _rm.p_0, _rm.R_c_next, ctrl_i,
                        self.eps_pos, self.eps_neg, _rm.reverse_bf, self.use_rot,
                    )
                if use_ckpt:
                    X, u_next_t = grad_checkpoint(_step8, X, u_bar, yg, use_reentrant=False)
                else:
                    X, u_next_t = _step8(X, u_bar, yg)

            if capture and s in self._probe_subs:
                self._record_probe_tensor(rm, X)
            u_cur = self._unpack_u(u_next_t, rm.n_roles_out, B, T, D)
            self._record("residual_map", sublayer=s, streams=S, tokens=idx.numel())
        return u_cur, None


def mixer(config, layer):
    return TemporalCLBAttention(config, layer)


def ffn(config, layer):
    return TemporalCLBMLP(config)


model = TemporalCLBModel


@torch.no_grad()
def init(model):
    for mod in model.residual_maps:
        mod.reset_parameters()
    for mod in model.modules():
        if isinstance(mod, Canon):
            nn.init.zeros_(mod.weight)


def check(config):
    streams = int(config.option("streams"))
    if streams not in (4, 8):
        raise ValueError("temporal_clb requires streams in {4, 8}")
    if int(config.option("attn_roles")) not in (1, 3):
        raise ValueError("temporal_clb requires attn_roles in {1, 3}")
    if str(config.option("read_mode")) not in ("channel", "scalar"):
        raise ValueError("temporal_clb requires read_mode in {'channel', 'scalar'}")
    if str(config.option("ctrl_act")) not in ("silu_rmsnorm", "linear"):
        raise ValueError("temporal_clb requires ctrl_act in {'silu_rmsnorm', 'linear'}")
    if bool(config.option("use_wphi")) and streams == 4:
        raise ValueError("use_wphi is supported on streams=8")
    if config.width % int(config.option("groups")) != 0:
        raise ValueError("groups must divide width")
    eps_gamma = float(config.option("eps_gamma"))
    eps_neg = float(config.option("eps_neg"))
    if not 0.0 <= eps_gamma < 0.50:
        raise ValueError("eps_gamma must be in [0.0, 0.50)")
    if not 0.0 <= eps_neg < 0.90:
        raise ValueError("eps_neg must be in [0.0, 0.90)")
    # With asymmetric carry, a zero positive scale makes the denominator zero at u=0.
    if eps_gamma == 0.0 and eps_neg > 0.0:
        raise ValueError("eps_gamma must be positive when eps_neg is positive")
    canon_size = config.option("canon_size")
    if not (isinstance(canon_size, int) and not isinstance(canon_size, bool) and canon_size >= 2):
        raise ValueError("temporal_clb requires integer canon_size >= 2")
    for flag in ("use_canon_a", "use_canon_b", "use_canon_c", "use_canon_d"):
        if not isinstance(config.option(flag), bool):
            raise ValueError(f"temporal_clb requires boolean {flag}")
    if config.window_pattern != "L":
        raise ValueError("temporal_clb retains full causal attention")

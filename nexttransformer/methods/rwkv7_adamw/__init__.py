"""RWKV-7 "Goose" time mixing (arXiv 2503.14456) with an official-style AdamW auxiliary recipe.

This is a re-admission variant of the ``rwkv7`` plugin. The WKV7 algebra is identical to ``rwkv7``
(the same token shift, channel-wise decay, vector-valued in-context learning rate, decoupled
removal/replacement keys, shared first-layer value residual, bonus and per-head readout norm, and the
same chunked DPLR recurrence / FLA fused kernel). What changes is the *optimizer treatment* of the
method's own low-rank and vector parameters, to match the official RWKV-7 recipe rather than the
shell's default Muon-on-every-matrix rule.

Why a new method id. The published ``rwkv7`` formal run routed every 2D parameter to Muon
(lr ~ 0.0283), including the low-rank decay/iclr/value/gate matrices (w1/w2, a1/a2, v1/v2, g1/g2) and
the 2D bonus tensor r_k, while the shell's x0 blending scalars trained at AdamW lr ~ 0.707 and the
protocol applies no gradient clipping. That recipe mismatch produced chronic gradient explosion
(gradient norm peaked at 1.43e13). Official RWKV-7 trains these auxiliary parameters with AdamW at
small learning rates and clips gradients at 1.0. Published runs and proofs are frozen and a change
of method semantics gets a new id (CONTRIBUTING / arena rules), so this variant is ``rwkv7_adamw``.

How the grouping is expressed without touching shared files. ``training/optimizer.py`` already owns
an explicit method-auxiliary AdamW group: any parameter whose name contains one of a fixed set of
substrings (``.decay_proj.``, ``.beta_proj.``, ``.branch_gate.``, ``.output_gate.``, ...) is trained
by AdamW at ``adamw_lr * sqrt(global_batch_tokens / 524288)`` with betas (0.9, 0.95), eps 1e-10 and
zero weight decay, instead of Muon. This is the same sanctioned mechanism the ``gated_attention`` and
``ngram_canon_attnres`` plugins use. The variant therefore names its own parameters into that
namespace:

    decay_proj.{w1,w2}   low-rank decay precursor MLP      (was attn.w1 / attn.w2)
    beta_proj.{a1,a2}    low-rank in-context learning rate (was attn.a1 / attn.a2; a_t is the
                         delta-rule write strength, i.e. beta)
    branch_gate.{v1,v2}  low-rank value-residual gate nu   (was attn.v1 / attn.v2)
    output_gate.{g1,g2}  low-rank RWKV output gate g       (was attn.g1 / attn.g2)

The bonus multiplier r_k is stored flat (shape [d], viewed as [heads, head_dim] in the forward) so
the shared non-matrix AdamW rule owns it; it is the same tensor the official code stores as
[heads, head_dim]. The token-shift vectors mu_*, the biases w0/a0/v0, k_k, k_a and the readout norm
ln_x_w/ln_x_b are already 1D and already train under that same non-matrix AdamW rule. The standard
shell matrices (c_q/c_k/c_v/c_proj, mlp.c_fc/c_proj), the embeddings, lm_head, resid_lambdas and the
smear/backout scalars stay on the repo's default path unchanged.

The shell's x0 blending scalars (``x0_lambdas``) are owned by the shared optimizer at scalar_lr
(~0.707) and cannot be re-grouped by name. Following the DeepLoop precedent (which freezes the native
residual/x0 scalars and replaces the mixing), this variant freezes ``x0_lambdas`` (listed in
``frozen``) and trains its own replacement ``transformer.branch_gate.x0_lambdas`` in the auxiliary
AdamW group, initialized to the shell's x0 values. The forward computation is unchanged.

Gradient clipping. The protocol fixes the trainer's global ``grad_clip`` at 0.0 for every method
(a controlled training field), so a method cannot enable global-norm clipping through its config.
Instead this variant clips the gradients of its *own* auxiliary parameters plugin-side, via autograd
hooks registered in ``init``: each auxiliary gradient is scaled so its L2 norm is at most
``aux_grad_clip`` (default 1.0, the official RWKV-7 value; 0 disables). This is per-parameter,
per-microbatch clipping of the method's own gradients, not the trainer's global-norm clip; it is the
plugin-local analogue of the per-group clipping the native Circle/LoopFormer architectures apply to
their router/conditioner. The cost audit counts the hook arithmetic in the backward phase. The debug
configuration sets ``aux_grad_clip`` to 0 so the equation-oracle tests compare unclipped gradients.

Equations (per head, head size N, sequence position t; vectors are over the N channels):

    token shift            x^□_t = x_t + mu_□ ⊙ (x_{t-1} - x_t),  □ in {r, w, k, v, a, g}
    decay precursor        d_t   = tanh(x^w_t W_w1) W_w2 + λ_w      (low-rank)
    decay                  w_t   = exp(-exp(-0.5) · sigmoid(d_t))
    in-context lr          a_t   = sigmoid(x^a_t W_a1 W_a2 + λ_a)   (low-rank)
    removal key            κ_t   = k_t ⊙ ξ,  κ̂_t = κ_t / ||κ_t||_2  (per head)
    replacement key        k̃_t   = k_t ⊙ (1 + (a_t - 1) ⊙ α)
    value residual         v_t   = v'_t + (v'_first - v'_t) ⊙ ν_t,  ν_t = sigmoid(x^v_t W_ν1 W_ν2 + λ_ν)
    state evolution        S_t   = S_{t-1} diag(w_t) - (S_{t-1} κ̂_t) ⊗ (a_t ⊙ κ̂_t) + v_t ⊗ k̃_t
    readout                y_t   = LayerNorm(S_t r_t)               (per head, eps = N·1e-5)
    bonus                  u_t   = (r_t · (ρ ⊙ k̃_t)) v_t
    output                 o_t   = W_o ( (y_t + u_t) ⊙ g_t ),       g_t = sigmoid(x^g_t W_g1) W_g2

Adaptations to the shared shell (see the source notes): the shell's parameter-free RMSNorm replaces
the paper's per-layer LayerNorm pre-norms and final ``ln_out``, the learned residual/x0 scalars,
smear, backout and the logit softcap are retained, and the shell's value embeddings are dropped
(RWKV-7 has no Value Embedding interface; its value residual uses the shared first-layer value
precursor instead). The recurrence is the official block-parallel (chunked) DPLR form, built only
from operators the cost ledger counts (cumsum, exp, matmul, triangular solve), with the exact
per-token pure-PyTorch scan kept as the equivalence reference. On CUDA with BF16/FP16 operands the
``kernel="fla"`` option trains the same algebra through FLA's fused chunk DPLR Triton kernel
(``fla.ops.rwkv7``); the CPU cost audit always counts the plain-torch chunk form, whose arithmetic
is unchanged (the protocol charges the chunk training algorithm, not fused-kernel instructions).
"""
import math
import os

import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.models.backbone import CausalSelfAttention, GPTConfig, Linear, norm
from nexttransformer.models.lm import FlexibleMLP, ReferenceLM

# eps of the per-head readout LayerNorm, the official GroupNorm's 64e-5 generalised to any head size.
LN_EPS = 1e-5  # multiplied by the head size at call time

# Upper bound of log(w_t) = -exp(-0.5) · sigmoid(d_t). sigmoid ∈ (0, 1), so gk ∈ (GATE_LOG_DECAY, 0).
# The bound licenses FLA's centered tensor-core A-stage (M=16) in the fused kernel, the same safe-gate
# contract the official FLA RWKV-7 layer passes for these exact gates (lower_bound=-0.6065306597126334).
GATE_LOG_DECAY = -math.exp(-0.5)


def accumulation_dtype(x):
    """FP32 carry for BF16/FP16, like the shared linear methods."""
    return torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype


def token_shift(x, mu):
    """Causal RWKV-7 token shift: lerp(x_t, x_{t-1}, mu) with x_{-1} = 0 (independent packed rows)."""
    x_prev = F.pad(x[:, :-1], (0, 0, 1, 0))
    return x + mu.to(x.dtype) * (x_prev - x)


def head_norm(y, weight, bias, n, eps):
    """Per-head LayerNorm (the paper's GroupNorm over one group per head), decomposed into
    operators the cost ledger counts (mean/sub/mul/rsqrt), rather than ``F.group_norm`` which
    dispatches as an uncounted ``native_group_norm``."""
    centered = y - y.mean(dim=-1, keepdim=True)
    y = centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + eps)
    return y * weight + bias


def recurrent_wkv7(r, k_tilde, v, kappa_hat, a, gk):
    """Per-token WKV7 recurrence (the reference). Inputs are FP32 ``[B, T, H, N]``; ``gk = log(w_t)``.

    Returns the readouts ``[B, T, H, N]`` before the per-head norm, bonus and gate.
    """
    b, t, h, n = r.shape
    decay = gk.exp()
    state = r.new_zeros(b, h, n, n)
    readouts = []
    for i in range(t):
        wt = decay[:, i]                # [b, h, n]
        kkt = kappa_hat[:, i]
        at = a[:, i]
        kt = k_tilde[:, i]
        vt = v[:, i]
        rt = r[:, i]
        state = (state * wt.unsqueeze(-2)
                 - (state @ kkt.unsqueeze(-1)) * (at * kkt).unsqueeze(-2)
                 + vt.unsqueeze(-1) * kt.unsqueeze(-2))
        readouts.append(state @ rt.unsqueeze(-1))  # [b, h, n, 1]
    return torch.stack(readouts, dim=1).squeeze(-1)   # [b, t, h, n]


def chunked_wkv7(r, k_tilde, v, kappa_hat, a, gk, chunk_size):
    """Chunked (block-parallel) form of the WKV7 recurrence, equivalent to the per-token scan.

    Inputs are FP32 per-head tensors ``[B, T, H, N]``; ``gk = log(w_t)``. Returns the readouts
    ``[B, T, H, N]`` (before the per-head norm, bonus and gate). The state update is

        S_t = S_{t-1} exp(gk_t) - (S_{t-1} κ̂_t)(a_t ⊙ κ̂_t)^T + k̃_t v_t^T

    which is a diagonal-plus-rank-1 (DPLR) recurrence. The chunked form (the official RWKV-7 /
    FLA ``chunk_dplr_delta_rule``) computes, per chunk of ``chunk_size`` tokens, the intra-chunk
    pairwise decay, the Woodbury (WY) inverse of the rank-1 removal terms, and one state read/update
    per chunk. Every operator (cumsum, exp, matmul, triangular solve) is counted by the cost ledger.
    """
    b, t, h, n = r.shape
    pad = -t % chunk_size
    if pad:
        pad6 = (0, 0, 0, 0, 0, pad)
        r = F.pad(r, pad6)
        k_tilde = F.pad(k_tilde, pad6)
        v = F.pad(v, pad6)
        kappa_hat = F.pad(kappa_hat, pad6)
        a = F.pad(a, pad6)
        gk = F.pad(gk, pad6)
    tp = t + pad
    nc = tp // chunk_size

    # Head-major for the chunk algebra.
    q = r.movedim(1, 2)                       # [B,H,T,N]
    k = k_tilde.movedim(1, 2)
    vc = v.movedim(1, 2)
    al = (-kappa_hat).movedim(1, 2)           # removal "activation" = -κ̂
    be = (a * kappa_hat).movedim(1, 2)        # removal "beta" = a ⊙ κ̂
    g = gk.movedim(1, 2)

    def chunks(x):
        return x.unflatten(2, (nc, chunk_size))   # [B,H,Nc,C,N]

    q, k, vc, al, be, g = (chunks(x) for x in (q, k, vc, al, be, g))
    g_cum = g.cumsum(-2)

    # Intra-chunk pairwise decay as plain matmuls over the head channels (no [C,C,N] tensor).
    # A_qk[i,j] = Σ_n q_i[n] k_j[n] exp(g_cum_i[n] − g_cum_j[n]) for j <= i, and the strict forms for
    # the removal terms use exp(g_cum_i[n] − g_i[n] − g_cum_j[n]) for j < i.
    q_hat = q * g_cum.exp()
    k_hat = k * (-g_cum).exp()
    b_hat = be * (-g_cum).exp()
    a_hat = al * (g_cum - g).exp()

    A_qk = torch.tril(q_hat @ k_hat.transpose(-1, -2))
    A_qb = torch.tril(q_hat @ b_hat.transpose(-1, -2))
    A_ak = torch.tril(a_hat @ k_hat.transpose(-1, -2), diagonal=-1)
    A_ab = torch.tril(a_hat @ b_hat.transpose(-1, -2), diagonal=-1)

    eye = torch.eye(chunk_size, device=r.device, dtype=r.dtype)
    M = eye - A_ab                            # unit lower-triangular (diagonal is 0 on A_ab)
    A_ab_inv = torch.linalg.solve_triangular(M, eye.expand(*M.shape), upper=False, unitriangular=True)

    u = A_ab_inv @ (A_ak @ vc)                # [B,H,Nc,C,N]
    w = A_ab_inv @ a_hat

    S = r.new_zeros(b, h, n, n)
    out = r.new_zeros(b, h, nc, chunk_size, n)
    for ci in range(nc):
        qi, ki, vi, ui, wi, bi = q[:, :, ci], k[:, :, ci], vc[:, :, ci], u[:, :, ci], w[:, :, ci], be[:, :, ci]
        v2 = ui + wi @ S                       # [B,H,C,N]
        out[:, :, ci] = (A_qk[:, :, ci] @ vi + A_qb[:, :, ci] @ v2 + (qi * g_cum[:, :, ci].exp()) @ S)
        decay = (g_cum[:, :, ci, -1:, :] - g_cum[:, :, ci]).exp()
        S = S * g_cum[:, :, ci, -1:, :].exp().transpose(-1, -2) + \
            (ki * decay).transpose(-1, -2) @ vi + (bi * decay).transpose(-1, -2) @ v2
    return out.reshape(b, h, tp, n)[:, :, :t].movedim(1, 2)   # [B,T,H,N]


def fla_wkv7(r, k_tilde, v, kappa_hat, a, gk, chunk_size):
    """The same WKV7 recurrence through FLA's fused chunk DPLR kernel (CUDA training path).

    ``fla.ops.rwkv7.chunk_rwkv7`` is ``chunk_dplr_delta_rule``, whose state is the transpose of
    ours: it updates ``S' <- (diag(exp(gk)) + b a^T) S' + k v^T`` and reads out ``q^T S'``. With the
    state ``S' = S^T`` and the arguments ``q=r``, ``k=k̃``, ``v=v``, ``a=-κ̂``, ``b=a ⊙ κ̂`` and
    ``gk=log(w)`` this is exactly our ``S <- S diag(w) - (S κ̂)(a ⊙ κ̂)^T + v k̃^T`` read out as
    ``S r`` (see the equation oracle in the tests). Operands are the feature dtype (BF16 in
    training) with an FP32 carry and log decay inside the kernel, the registered FLA policy of the
    shared linear methods. The CPU cost audit never runs this path: it counts the plain-torch
    ``chunked_wkv7`` algebra above, whose arithmetic is unchanged.

    The log decay is always in ``(GATE_LOG_DECAY, 0)`` (``-exp(-0.5) · sigmoid``), so the call passes
    that ``lower_bound`` and ``safe_gate``. That licenses FLA's centered tensor-core A-stage (M=16),
    the same contract the official FLA RWKV-7 layer uses, instead of the sequential ``sub_intra``
    fallback.
    """
    os.environ.setdefault("FLA_DISABLE_BACKEND_DISPATCH", "1")
    from fla.ops import backends
    if not backends._DISPATCH_DISABLED:
        raise RuntimeError("set FLA_DISABLE_BACKEND_DISPATCH=1 before importing FLA (registered Triton path)")
    from fla.ops.rwkv7 import chunk_rwkv7
    r, k_tilde, v, kappa_hat, a = (x.contiguous() for x in (r, k_tilde, v, kappa_hat, a))
    # disable_recompute keeps the chunk intermediates for the backward instead of recomputing
    # them, the registered FLA policy of the shared linear methods (bitwise-identical gradients).
    y, _ = chunk_rwkv7(r, gk.float().contiguous(), k_tilde, v, (-kappa_hat).contiguous(),
                       (a * kappa_hat).contiguous(), scale=1.0, chunk_size=chunk_size,
                       safe_gate=True, lower_bound=GATE_LOG_DECAY, disable_recompute=True)
    return y


class RWKV7TimeMix(CausalSelfAttention):
    """One RWKV-7 time-mixing head group. Keeps the shell's linear layers.

    c_q -> receptance W_r, c_k -> key W_k, c_v -> value W_v, c_proj -> output W_o. The remaining
    RWKV-7 parameters live on this module. The low-rank MLPs are named into the shared optimizer's
    auxiliary AdamW namespace (decay_proj/beta_proj/branch_gate/output_gate); the bonus multiplier
    r_k is stored flat so the non-matrix AdamW rule owns it. See the module docstring.
    """

    def __init__(self, config, layer):
        native = GPTConfig(sequence_len=config.sequence_len, vocab_size=config.vocab_size,
                           n_layer=config.n_layer, n_embd=config.width, n_head=config.heads,
                           n_kv_head=config.heads, window_pattern=config.window_pattern)
        super().__init__(native, layer)
        self.config = config
        self.layer = layer
        self.ve_gate = None  # RWKV-7 has no Value Embedding interface
        d = config.width
        self.mu_r = nn.Parameter(torch.empty(d))
        self.mu_w = nn.Parameter(torch.empty(d))
        self.mu_k = nn.Parameter(torch.empty(d))
        self.mu_v = nn.Parameter(torch.empty(d))
        self.mu_a = nn.Parameter(torch.empty(d))
        self.mu_g = nn.Parameter(torch.empty(d))
        wr, ar, vr, gr = (config.option("w_rank"), config.option("a_rank"),
                          config.option("v_rank"), config.option("g_rank"))
        # Low-rank MLPs in the auxiliary AdamW namespace (training/optimizer.py).
        self.decay_proj = nn.ModuleDict({"w1": Linear(d, wr, bias=False), "w2": Linear(wr, d, bias=False)})
        self.w0 = nn.Parameter(torch.empty(d))
        self.beta_proj = nn.ModuleDict({"a1": Linear(d, ar, bias=False), "a2": Linear(ar, d, bias=False)})
        self.a0 = nn.Parameter(torch.empty(d))
        # The value-residual low-rank MLP is absent from the first layer (paper, Eq. 10).
        if layer > 0:
            self.branch_gate = nn.ModuleDict({"v1": Linear(d, vr, bias=False), "v2": Linear(vr, d, bias=False)})
            self.v0 = nn.Parameter(torch.empty(d))
        self.output_gate = nn.ModuleDict({"g1": Linear(d, gr, bias=False), "g2": Linear(gr, d, bias=False)})
        self.k_k = nn.Parameter(torch.empty(d))       # removal-key multiplier xi
        self.k_a = nn.Parameter(torch.empty(d))       # replacement-rate booster alpha
        # Bonus multiplier rho, stored flat ([d]) so the shared non-matrix AdamW rule owns it;
        # viewed as [heads, head_dim] in the forward (the official tensor layout).
        self.r_k = nn.Parameter(torch.empty(d))
        self.ln_x_w = nn.Parameter(torch.empty(d))    # per-head readout norm weight
        self.ln_x_b = nn.Parameter(torch.empty(d))    # per-head readout norm bias
        self.last_aux = None
        self.last_stats = {}

    def value_precursor(self, x):
        """W_v on the value token shift: the first-layer value shared by the value residual."""
        return self.c_v(token_shift(x, self.mu_v))

    def forward(self, x, ve, cos_sin, window_size, kv_cache, v_first=None):
        if ve is not None:
            raise ValueError("RWKV-7 has no Value Embedding interface")
        if kv_cache is not None:
            raise NotImplementedError("RWKV-7 supports full-sequence training and evaluation only")
        c = self.config
        b, t, d = x.shape
        h, n = self.n_head, self.head_dim
        acc = accumulation_dtype(x)

        xr = token_shift(x, self.mu_r)
        xw = token_shift(x, self.mu_w)
        xk = token_shift(x, self.mu_k)
        xv = token_shift(x, self.mu_v)
        xa = token_shift(x, self.mu_a)
        xg = token_shift(x, self.mu_g)

        r = self.c_q(xr)                                       # receptance
        d_t = self.decay_proj["w2"](torch.tanh(self.decay_proj["w1"](xw))) + self.w0  # decay precursor
        k = self.c_k(xk)                                       # key precursor
        a = torch.sigmoid(self.beta_proj["a2"](self.beta_proj["a1"](xa)) + self.a0)   # in-context lr
        g = self.output_gate["g2"](torch.sigmoid(self.output_gate["g1"](xg)))         # rwkv gate (Eq. 14)

        if self.layer == 0:
            # The LM threads the shared first-layer value in, so c_v runs once (value_precursor).
            v = self.c_v(xv) if v_first is None else v_first
        else:
            vp = self.c_v(xv)                                  # value precursor
            nu = torch.sigmoid(self.branch_gate["v2"](self.branch_gate["v1"](xv)) + self.v0)
            v = vp + (v_first - vp) * nu

        gk = GATE_LOG_DECAY * torch.sigmoid(d_t.to(acc))        # log(w_t)
        kappa = F.normalize((k * self.k_k).view(b, t, h, n), dim=-1, p=2.0).view(b, t, d)
        k_tilde = k * (1 + (a - 1) * self.k_a)

        chunk_size = c.option("chunk_size")
        # The recurrence, readout norm, bonus and gate all operate on the FP32 per-head views; only
        # the recurrence itself switches to FLA's fused chunk DPLR Triton kernel on CUDA for
        # BF16/FP16 operands (the CPU cost audit and every FP32/FP64 run keep the plain-torch
        # chunk algebra, whose arithmetic is unchanged).
        r = r.to(acc).view(b, t, h, n)
        gk = gk.to(acc).view(b, t, h, n)
        kappa = kappa.to(acc).view(b, t, h, n)
        k_tilde = k_tilde.to(acc).view(b, t, h, n)
        a = a.to(acc).view(b, t, h, n)
        v = v.to(acc).view(b, t, h, n)
        fused = (chunk_size > 0 and c.option("kernel") == "fla" and x.is_cuda
                 and x.dtype in (torch.float16, torch.bfloat16))
        if fused:
            y = fla_wkv7(r.to(x.dtype), k_tilde.to(x.dtype), v.to(x.dtype), kappa.to(x.dtype),
                         a.to(x.dtype), gk, chunk_size).to(acc)
        elif chunk_size > 0:
            y = chunked_wkv7(r, k_tilde, v, kappa, a, gk, chunk_size)
        else:
            y = recurrent_wkv7(r, k_tilde, v, kappa, a, gk)

        # Per-head readout LayerNorm (the paper's GroupNorm with eps = head size · 1e-5).
        y = head_norm(y.reshape(b * t, h, n), self.ln_x_w.view(h, n), self.ln_x_b.view(h, n),
                      n, n * LN_EPS).view(b, t, h, n)
        bonus = (r * k_tilde * self.r_k.view(h, n).to(acc)).sum(dim=-1, keepdim=True) * v
        y = (y + bonus) * g.to(acc).view(b, t, h, n)
        y = y.reshape(b, t, d).to(x.dtype)
        self.last_aux = x.new_zeros(())
        self.last_stats = {"state_precision": str(acc), "sequence_length": t,
                           "recurrence": "chunked" if chunk_size > 0 else "per-token",
                           "chunk_size": chunk_size, "kernel": "fla" if fused else "torch"}
        return self.c_proj(y)


class RWKV7ChannelMix(FlexibleMLP):
    """RWKV-7 channel mixing: token shift, then the ReLU^2 two-layer MLP (no separate gate)."""

    def __init__(self, config):
        super().__init__(config)
        self.mu_k = nn.Parameter(torch.empty(config.width))

    def forward(self, x):
        k = token_shift(x, self.mu_k)
        return self.c_proj(F.relu(self.c_fc(k)).square())


class RWKV7LM(ReferenceLM):
    """The shell with the value embeddings dropped; threads the shared first-layer value through.

    The native x0 blending scalars are frozen (``frozen``) and replaced by a method-owned
    ``transformer.branch_gate.x0_lambdas`` trained in the auxiliary AdamW group at a small learning
    rate, instead of the shell's scalar_lr (~0.707). The forward mixing is unchanged.
    """

    def __init__(self, config):
        super().__init__(config)
        self.value_embeds = nn.ModuleDict()
        self.transformer.branch_gate = nn.ParameterDict(
            {"x0_lambdas": nn.Parameter(torch.empty(config.n_layer))})

    def _ordinary_hidden(self, idx):
        c = self.config
        x = self._embed_reference(idx)
        x0 = x
        x0_lambdas = self.transformer.branch_gate["x0_lambdas"]
        v_first = None
        cached = None
        for i in range(c.n_layer):
            mixed = self.resid_lambdas[i] * x + x0_lambdas[i] * x0
            xn = norm(mixed)
            if i == 0:
                v_first = self.transformer.h[0].attn.value_precursor(xn)
            x = mixed + self.transformer.h[i].attn(xn, None, None, None, None, v_first=v_first)
            x = x + self.transformer.h[i].mlp(norm(x))
            if i == c.n_layer // 2:
                cached = x
        return x, cached


model = RWKV7LM

# The native x0 blending scalars are frozen and unused; the method's own replacement trains instead.
frozen = ("x0_lambdas",)


def mixer(config, layer):
    return RWKV7TimeMix(config, layer)


def ffn(config, layer):
    return RWKV7ChannelMix(config)


def _auxiliary_parameters(model):
    """The method's own parameters (everything except the shell's standard matrices)."""
    shell = set()
    aux = []
    for module in model.modules():
        if isinstance(module, RWKV7TimeMix):
            owned = {id(module.c_q.weight), id(module.c_k.weight),
                     id(module.c_v.weight), id(module.c_proj.weight)}
            aux += [p for p in module.parameters() if id(p) not in owned]
        elif isinstance(module, RWKV7ChannelMix):
            aux.append(module.mu_k)
    aux += list(model.transformer.branch_gate.values())
    seen = set()
    out = []
    for p in aux:
        if id(p) not in seen:
            seen.add(id(p))
            out.append(p)
    return out


def _register_aux_grad_clip(model, clip):
    """Plugin-local per-parameter gradient clipping of the method's own auxiliary gradients.

    Each auxiliary gradient is scaled so its L2 norm is at most ``clip``. Written branch-free so the
    FakeTensor cost audit traces it (the norm/div/clamp/mul operators are ledger-counted). This is
    not the trainer's global-norm clip, which the protocol fixes at 0; see the module docstring.
    """
    def hook(grad):
        norm = grad.detach().norm()
        scale = (clip / (norm + 1e-6)).clamp(max=1.0)
        return grad * scale
    for p in _auxiliary_parameters(model):
        p.register_hook(hook)


@torch.no_grad()
def init(model):
    """The RWKV-7 initialization (RWKV-v7/train_temp/src/model.py), adapted to the shell's tensors."""
    c = model.config
    d = c.width
    n = c.head_dim
    n_layer = c.n_layer
    ddd = torch.arange(d, dtype=torch.float32) / d
    linear = torch.arange(d, dtype=torch.float32) / (d - 1) - 0.5
    head_idx = torch.arange(d, dtype=torch.float32) % n
    zigzag = (head_idx - (n - 1) / 2) / ((n - 1) / 2)
    zigzag = zigzag * zigzag.abs()
    bound = 0.5 / math.sqrt(d)

    def ortho(weight, scale):
        nn.init.orthogonal_(weight, gain=scale)

    for i, block in enumerate(model.transformer.h):
        attn = block.attn
        ratio_0_to_1 = i / (n_layer - 1)
        ratio_1_to_almost0 = 1.0 - (i / n_layer)
        attn.mu_r.copy_(1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost0))
        attn.mu_w.copy_(1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost0))
        attn.mu_k.copy_(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
        attn.mu_v.copy_(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
        attn.mu_a.copy_(1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost0))
        attn.mu_g.copy_(1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost0))

        www = -6 + 6 * torch.pow(torch.arange(d, dtype=torch.float32) / (d - 1), 1 + ratio_0_to_1 ** 0.3)
        nn.init.zeros_(attn.decay_proj["w1"].weight); ortho(attn.decay_proj["w2"].weight, 0.1)
        attn.w0.copy_(www + 0.5 + zigzag * 2.5)
        nn.init.zeros_(attn.beta_proj["a1"].weight); ortho(attn.beta_proj["a2"].weight, 0.1)
        attn.a0.copy_(-0.19 + zigzag * 0.3 + linear * 0.4)
        if hasattr(attn, "branch_gate"):
            nn.init.zeros_(attn.branch_gate["v1"].weight); ortho(attn.branch_gate["v2"].weight, 0.1)
            attn.v0.copy_(0.73 - linear * 0.4)
        nn.init.zeros_(attn.output_gate["g1"].weight); ortho(attn.output_gate["g2"].weight, 0.1)

        attn.k_k.copy_(0.71 - linear * 0.1)
        attn.k_a.fill_(1.02)
        attn.r_k.fill_(-0.04)
        nn.init.ones_(attn.ln_x_w)
        nn.init.zeros_(attn.ln_x_b)

        nn.init.uniform_(attn.c_q.weight, -bound, bound)                      # receptance
        nn.init.uniform_(attn.c_k.weight, -0.05 / math.sqrt(d), 0.05 / math.sqrt(d))  # key
        nn.init.uniform_(attn.c_v.weight, -bound, bound)                      # value
        nn.init.zeros_(attn.c_proj.weight)                                    # output

        ffn = block.mlp
        nn.init.uniform_(ffn.c_fc.weight, -bound, bound)
        nn.init.zeros_(ffn.c_proj.weight)
        ffn.mu_k.copy_(1.0 - torch.pow(ddd, ratio_1_to_almost0 ** 4))

    # The method-owned x0 blending coefficients start at the shell's x0 values (backbone.init_weights).
    x0_lambdas = model.transformer.branch_gate["x0_lambdas"]
    for i in range(n_layer):
        x0_lambdas.data[i] = 0.20 - (0.15 * i / max(n_layer - 1, 1))

    clip = float(c.option("aux_grad_clip"))
    if clip > 0:
        _register_aux_grad_clip(model, clip)


def check(config):
    for name in ("w_rank", "a_rank", "v_rank", "g_rank"):
        value = config.option(name)
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    chunk = config.option("chunk_size")
    if type(chunk) is not int or chunk < 0 or chunk == 1:
        raise ValueError("chunk_size must be 0 (per-token reference) or an integer >= 2 (chunked)")
    kernel = config.option("kernel")
    if kernel not in ("torch", "fla"):
        raise ValueError("kernel must be 'torch' (plain-torch chunk algebra) or 'fla' (fused CUDA kernel)")
    clip = config.option("aux_grad_clip")
    if not isinstance(clip, (int, float)) or isinstance(clip, bool) or not math.isfinite(clip) or clip < 0:
        raise ValueError("aux_grad_clip must be a finite non-negative number (0 disables clipping)")
    if config.head_dim < 2:
        raise ValueError("RWKV-7 needs a head dimension of at least 2 for its per-head normalization")
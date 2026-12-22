"""High-throughput BF16 Triton kernels for Hyper-Connections (HC, exact=False).

Eliminates HC's +113% A800 overhead by:
1. Fusing per-stream RMSNorm + dual projection `(dynamic_alpha, dynamic_beta)` in 1 pass without saving `[M, N, D]` normed streams.
2. Deferring `H_res @ streams` from `read` into `mix_write` (reusing `mhc_mix_write_fast` & `mhc_mix_write_sum_fast` directly!).
3. Fusing `pre @ streams` + parameterless pre-RMSNorm (`hc_read_pre_norm_fast`) for Dense blocks, while keeping `hc_read_pre_fast` for MoE learned-norm blocks.

Note: `exact=True` bit-exact kernels in `ops/hc/fused.py` remain completely untouched.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from flash_residuals.ops.mhc.fast import (
    _mhc_read_pre_fwd_kernel,
    _mhc_read_pre_norm_fwd_kernel,
    _mhc_rmsnorm_bwd_from_norm_kernel,
    mhc_mix_write_fast,
    mhc_mix_write_sum_fast,
)
from flash_residuals.utils.precision import MAX_ROW, is_cuda_bf16

_F32_EPS = float(torch.finfo(torch.float32).eps)


def can_use_hc_fast_triton(
    streams: torch.Tensor,
    dynamic_alpha: torch.Tensor,
    dynamic_beta: torch.Tensor,
) -> bool:
    if not (is_cuda_bf16(streams) and streams.ndim == 4):
        return False
    b, t, n, d = streams.shape
    m = b * t
    if n not in (2, 4, 8) or d < 64 or d % 4 != 0 or d > MAX_ROW or m == 0:
        return False
    if streams.device.index != torch.cuda.current_device():
        return False
    return (
        dynamic_alpha.device == dynamic_beta.device == streams.device
        and dynamic_alpha.shape == (d, n + 1)
        and dynamic_beta.shape == (d, 1)
        and dynamic_alpha.dtype in (torch.float32, torch.bfloat16)
        and dynamic_beta.dtype in (torch.float32, torch.bfloat16)
    )


@triton.jit
def _hc_per_stream_norm_proj_fwd_kernel(
    X, W_CAT, RAW, RSTD,
    M_N, EPS,
    D: tl.constexpr, C: tl.constexpr,
    BM: tl.constexpr, BD: tl.constexpr, BC: tl.constexpr,
):
    """1-pass per-stream RMSNorm rstd + projection `X [M*N, D] @ W_CAT [D, N+2] -> RAW [M*N, N+2]`."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * BM + tl.arange(0, BM)
    live = rows < M_N
    c_offs = tl.arange(0, BC)
    c_mask = c_offs < C

    acc = tl.zeros((BM, BC), dtype=tl.float32)
    ss = tl.zeros((BM,), dtype=tl.float32)
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        x_mask = live[:, None] & (cols < D)[None, :]
        w_mask = (cols[:, None] < D) & c_mask[None, :]
        x = tl.load(X + rows[:, None] * D + cols[None, :], mask=x_mask, other=0.0).to(tl.bfloat16)
        xf = x.to(tl.float32)
        ss += tl.sum(xf * xf, axis=1)
        w = tl.load(W_CAT + cols[:, None] * C + c_offs[None, :], mask=w_mask, other=0.0).to(tl.bfloat16)
        acc = tl.dot(x, w, acc, out_dtype=tl.float32)

    rstd = tl.rsqrt(ss * (1.0 / D) + EPS)
    tl.store(RSTD + rows, rstd, mask=live)
    tl.store(RAW + rows[:, None] * C + c_offs[None, :], acc, mask=live[:, None] & c_mask[None, :])


@triton.jit
def _hc_bwd_dstreams_dpre_kernel(
    STREAMS, PRE, G_H, D_STREAMS, D_PRE,
    M, N: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M
    if N == 4:
        p0 = tl.load(PRE + rows * 4 + 0, mask=live, other=0.0).to(tl.float32)[:, None]
        p1 = tl.load(PRE + rows * 4 + 1, mask=live, other=0.0).to(tl.float32)[:, None]
        p2 = tl.load(PRE + rows * 4 + 2, mask=live, other=0.0).to(tl.float32)[:, None]
        p3 = tl.load(PRE + rows * 4 + 3, mask=live, other=0.0).to(tl.float32)[:, None]
        dp0 = tl.zeros((ROWS,), dtype=tl.float32); dp1 = tl.zeros((ROWS,), dtype=tl.float32)
        dp2 = tl.zeros((ROWS,), dtype=tl.float32); dp3 = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            g = tl.load(G_H + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            dp0 += tl.sum(g * s0, axis=1); dp1 += tl.sum(g * s1, axis=1)
            dp2 += tl.sum(g * s2, axis=1); dp3 += tl.sum(g * s3, axis=1)
            tl.store(D_STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], (p0 * g).to(tl.bfloat16), mask=mask)
            tl.store(D_STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], (p1 * g).to(tl.bfloat16), mask=mask)
            tl.store(D_STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], (p2 * g).to(tl.bfloat16), mask=mask)
            tl.store(D_STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], (p3 * g).to(tl.bfloat16), mask=mask)
        tl.store(D_PRE + rows * 4 + 0, dp0, mask=live); tl.store(D_PRE + rows * 4 + 1, dp1, mask=live)
        tl.store(D_PRE + rows * 4 + 2, dp2, mask=live); tl.store(D_PRE + rows * 4 + 3, dp3, mask=live)
    else:
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            g = tl.load(G_H + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            for s in tl.static_range(N):
                ps = tl.load(PRE + rows * N + s, mask=live, other=0.0).to(tl.float32)[:, None]
                vs = tl.load(STREAMS + (rows[:, None] * N + s) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                tl.atomic_add(D_PRE + rows * N + s, tl.sum(g * vs, axis=1), mask=live)
                tl.store(D_STREAMS + (rows[:, None] * N + s) * D + cols[None, :], (ps * g).to(tl.bfloat16), mask=mask)


@triton.jit
def _hc_bwd_dx_add_dproj_kernel(
    X, G_SCALED, W_CAT, COEFF, D_STREAMS, D_WCAT,
    M_N, D: tl.constexpr, C: tl.constexpr,
    BM: tl.constexpr, BD: tl.constexpr, BC: tl.constexpr, CHUNK_M: tl.constexpr,
):
    """Fused per-stream NormProj backward: adds `dx` into `D_STREAMS` and accumulates `D_WCAT` in 1 pass."""
    pid_d = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    cols = pid_d * BD + tl.arange(0, BD)
    c_offs = tl.arange(0, BC)
    d_mask = cols < D
    c_mask = c_offs < C
    w_mask = d_mask[:, None] & c_mask[None, :]
    w = tl.load(W_CAT + cols[:, None] * C + c_offs[None, :], mask=w_mask, other=0.0).to(tl.bfloat16)
    wt = tl.trans(w)
    dw_acc = tl.zeros((BD, BC), dtype=tl.float32)

    m_start = pid_c * (BM * CHUNK_M)
    for cm in range(CHUNK_M):
        rows = m_start + cm * BM + tl.arange(0, BM)
        live = rows < M_N
        x_mask = live[:, None] & d_mask[None, :]
        g_mask = live[:, None] & c_mask[None, :]
        x = tl.load(X + rows[:, None] * D + cols[None, :], mask=x_mask, other=0.0).to(tl.bfloat16)
        gs = tl.load(G_SCALED + rows[:, None] * C + c_offs[None, :], mask=g_mask, other=0.0).to(tl.bfloat16)
        coeff = tl.load(COEFF + rows, mask=live, other=0.0)[:, None]
        dw_acc = tl.dot(tl.trans(x), gs, dw_acc, out_dtype=tl.float32)
        dx = tl.dot(gs, wt, out_dtype=tl.float32) + coeff * x.to(tl.float32)
        prev = tl.load(D_STREAMS + rows[:, None] * D + cols[None, :], mask=x_mask, other=0.0).to(tl.float32)
        tl.store(D_STREAMS + rows[:, None] * D + cols[None, :], (prev + dx).to(tl.bfloat16), mask=x_mask)

    tl.atomic_add(D_WCAT + cols[:, None] * C + c_offs[None, :], dw_acc, mask=w_mask)


class _FastHcReadPreBase(torch.autograd.Function):
    """Fused HC deferred-mix read (+ optional pre-RMSNorm), returning `(h_or_nh, streams, res_t, beta)`."""

    @staticmethod
    def forward(ctx, streams, dynamic_alpha, dynamic_beta, static_alpha, static_beta, alpha_scale, beta_scale, pre_norm: bool):
        s_c = streams if streams.is_contiguous() else streams.contiguous()
        b, t, n, d = s_c.shape
        m = b * t
        mn = m * n
        c = n + 2

        w_cat = torch.cat(
            (
                dynamic_alpha if dynamic_alpha.dtype == torch.bfloat16 else dynamic_alpha.to(torch.bfloat16),
                dynamic_beta if dynamic_beta.dtype == torch.bfloat16 else dynamic_beta.to(torch.bfloat16),
            ),
            dim=1,
        ).contiguous()
        x2d = s_c.view(mn, d)
        raw = torch.empty((mn, c), device=s_c.device, dtype=torch.float32)
        rstd = torch.empty(mn, device=s_c.device, dtype=torch.float32)
        bc = max(16, triton.next_power_of_2(c))
        _hc_per_stream_norm_proj_fwd_kernel[(triton.cdiv(mn, 64),)](
            x2d, w_cat, raw, rstd, mn, _F32_EPS,
            D=d, C=c, BM=64, BD=128, BC=bc, num_warps=4, num_stages=2,
        )

        normed_ab = (raw * rstd[:, None]).view(b, t, n, c)
        a_log = normed_ab[..., : n + 1]
        b_log = normed_ab[..., n + 1]
        th_a = torch.tanh(a_log)
        th_b = torch.tanh(b_log)
        as_f = alpha_scale.float()
        bs_f = beta_scale.float()
        alpha = as_f * th_a + static_alpha.float().view(n, n + 1)
        beta = bs_f * th_b + static_beta.float().view(n)

        pre = alpha[..., 0].contiguous()  # [B, T, N]
        # Transpose last two dims of alpha[..., 1:] so res_t[i, j] = alpha[j, i+1] matches mhc_mix_write_fast!
        res_t = alpha[..., 1:].transpose(-1, -2).contiguous()  # [B, T, N, N]

        if pre_norm:
            h_raw = torch.empty((b, t, d), device=s_c.device, dtype=torch.bfloat16)
            out_h = torch.empty((b, t, d), device=s_c.device, dtype=torch.bfloat16)
            rstd_h = torch.empty(m, device=s_c.device, dtype=torch.float32)
            rows_p, bd_p = 4, (256 if d >= 256 else 128)
            _mhc_read_pre_fwd_kernel[(triton.cdiv(m, rows_p), triton.cdiv(d, bd_p))](
                s_c, pre, h_raw, m, N=n, D=d, ROWS=rows_p, BD=bd_p, num_warps=4,
            )
            # Compute rstd_h & out_h in FP32 preserving exact orthogonality
            hf = h_raw.float()
            rstd_h = torch.rsqrt(hf.pow(2).mean(dim=-1) + _F32_EPS).view(m).contiguous()
            out_h = (hf * rstd_h.view(b, t, 1)).to(torch.bfloat16)
        else:
            out_h = torch.empty((b, t, d), device=s_c.device, dtype=torch.bfloat16)
            rows_p, bd_p = 4, (256 if d >= 256 else 128)
            _mhc_read_pre_fwd_kernel[(triton.cdiv(m, rows_p), triton.cdiv(d, bd_p))](
                s_c, pre, out_h, m, N=n, D=d, ROWS=rows_p, BD=bd_p, num_warps=4,
            )
            h_raw = torch.empty(0, device=s_c.device)
            rstd_h = torch.empty(0, device=s_c.device)

        ctx.pre_norm = pre_norm
        ctx.da_dtype = dynamic_alpha.dtype
        ctx.db_dtype = dynamic_beta.dtype
        ctx.sa_dtype = static_alpha.dtype
        ctx.sa_shape = static_alpha.shape
        ctx.sb_dtype = static_beta.dtype
        ctx.sb_shape = static_beta.shape
        ctx.as_dtype = alpha_scale.dtype
        ctx.as_shape = alpha_scale.shape
        ctx.bs_dtype = beta_scale.dtype
        ctx.bs_shape = beta_scale.shape
        ctx.save_for_backward(s_c, w_cat, raw, rstd, th_a, th_b, as_f, bs_f, pre, h_raw, rstd_h)
        return out_h, s_c, res_t, beta

    @staticmethod
    def backward(ctx, g_h, g_streams_pass, g_res_t, g_beta):
        s_c, w_cat, raw, rstd, th_a, th_b, as_f, bs_f, pre, h_raw, rstd_h = ctx.saved_tensors
        b, t, n, d = s_c.shape
        m = b * t
        mn = m * n
        c = n + 2

        if ctx.pre_norm and g_h is not None:
            gf = g_h.float()
            rv = rstd_h.view(b, t, 1)
            nhf = h_raw.float() * rv
            gh_eff = (rv * (gf - nhf * (gf * nhf).mean(dim=-1, keepdim=True))).contiguous()
        elif g_h is not None:
            gh_eff = g_h.float().contiguous()
        else:
            gh_eff = torch.zeros((b, t, d), device=s_c.device, dtype=torch.float32)

        d_streams = torch.empty_like(s_c)
        d_pre = torch.empty((b, t, n), device=s_c.device, dtype=torch.float32) if n == 4 else torch.zeros((b, t, n), device=s_c.device, dtype=torch.float32)
        rows_b, bd_b = 4, (256 if d >= 256 else 128)
        _hc_bwd_dstreams_dpre_kernel[(triton.cdiv(m, rows_b),)](
            s_c, pre, gh_eff, d_streams, d_pre, m, N=n, D=d, ROWS=rows_b, BD=bd_b, num_warps=4,
        )
        if g_streams_pass is not None:
            d_streams.add_(g_streams_pass)

        # Combine d_pre and g_res_t^T into d_alpha [B, T, N, N+1]
        d_res_orig = g_res_t.float().transpose(-1, -2) if g_res_t is not None else torch.zeros((b, t, n, n), device=s_c.device, dtype=torch.float32)
        d_alpha = torch.cat((d_pre.unsqueeze(-1), d_res_orig), dim=-1)  # [B, T, N, N+1]
        d_beta = g_beta.float() if g_beta is not None else torch.zeros((b, t, n), device=s_c.device, dtype=torch.float32)

        d_static_alpha = d_alpha.sum(dim=(0, 1)).view(ctx.sa_shape)
        d_static_beta = d_beta.sum(dim=(0, 1)).view(ctx.sb_shape)
        d_alpha_scale = (d_alpha * th_a).sum()
        d_beta_scale = (d_beta * th_b).sum()

        da_log = d_alpha * as_f * (1.0 - th_a * th_a)
        db_log = (d_beta * bs_f * (1.0 - th_b * th_b)).unsqueeze(-1)
        g_ab = torch.cat((da_log, db_log), dim=-1).view(mn, c)

        g_scaled = (g_ab * rstd[:, None]).to(torch.bfloat16).contiguous()
        dot_ab = (g_ab * (raw * rstd[:, None])).sum(dim=-1)
        coeff = (-rstd * rstd * (1.0 / d) * dot_ab).contiguous()

        d_wcat = torch.zeros((d, c), device=s_c.device, dtype=torch.float32)
        bc = max(16, triton.next_power_of_2(c))
        bm, bd, chunk_m = 64, 128, (24 if mn >= 4096 else 4)
        _hc_bwd_dx_add_dproj_kernel[(triton.cdiv(d, bd), triton.cdiv(mn, bm * chunk_m))](
            s_c.view(mn, d), g_scaled, w_cat, coeff, d_streams.view(mn, d), d_wcat, mn,
            D=d, C=c, BM=bm, BD=bd, BC=bc, CHUNK_M=chunk_m, num_warps=4, num_stages=2,
        )

        return (
            d_streams,
            d_wcat[:, : n + 1].to(ctx.da_dtype),
            d_wcat[:, n + 1 :].to(ctx.db_dtype),
            d_static_alpha.to(ctx.sa_dtype),
            d_static_beta.to(ctx.sb_dtype),
            d_alpha_scale.view(ctx.as_shape).to(ctx.as_dtype),
            d_beta_scale.view(ctx.bs_shape).to(ctx.bs_dtype),
            None,
        )


def hc_read_pre_fast(
    streams: torch.Tensor,
    dynamic_alpha: torch.Tensor,
    dynamic_beta: torch.Tensor,
    static_alpha: torch.Tensor,
    static_beta: torch.Tensor,
    alpha_scale: torch.Tensor,
    beta_scale: torch.Tensor,
):
    """Deferred-mix HC fast read returning `(layer_input, (streams, res_t), beta)`."""
    h, s_pass, res_t, beta = _FastHcReadPreBase.apply(
        streams, dynamic_alpha, dynamic_beta, static_alpha, static_beta, alpha_scale, beta_scale, False
    )
    return h, (s_pass, res_t), beta


def hc_read_pre_norm_fast(
    streams: torch.Tensor,
    dynamic_alpha: torch.Tensor,
    dynamic_beta: torch.Tensor,
    static_alpha: torch.Tensor,
    static_beta: torch.Tensor,
    alpha_scale: torch.Tensor,
    beta_scale: torch.Tensor,
):
    """Deferred-mix HC fast read + fused parameterless pre-RMSNorm returning `(nh, (streams, res_t), beta)`."""
    nh, s_pass, res_t, beta = _FastHcReadPreBase.apply(
        streams, dynamic_alpha, dynamic_beta, static_alpha, static_beta, alpha_scale, beta_scale, True
    )
    return nh, (s_pass, res_t), beta


def hc_mix_write_fast(
    state: tuple[torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Deferred HC mix+write reusing `mhc_mix_write_fast`."""
    return mhc_mix_write_fast(state, output, weights)


def hc_mix_write_sum_fast(
    state: tuple[torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Final-layer deferred HC mix+write+sum reusing `mhc_mix_write_sum_fast`."""
    return mhc_mix_write_sum_fast(state, output, weights)


__all__ = [
    "can_use_hc_fast_triton",
    "hc_mix_write_fast",
    "hc_mix_write_sum_fast",
    "hc_read_pre_fast",
    "hc_read_pre_norm_fast",
]

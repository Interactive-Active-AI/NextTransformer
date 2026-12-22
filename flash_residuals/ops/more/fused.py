"""Fused Triton kernels for Multi-channel Residual Enrichment (MoRE).

Avoids materializing the full `[B, T, N, D]` gate tensor by keeping gates at `[B, T, N, G]`
granularity (covering MoE d768 G=64 / D_g=12, MoE d1024 G=16 / D_g=64, and G=1 iHC).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flash_residuals.ops.mhc.fast import (
    _mhc_bwd_k3_dx_add_dproj_kernel,
    _norm_proj_fwd_1pass_kernel,
    _rstd_only_kernel,
)
from flash_residuals.utils.precision import MAX_ROW, is_cuda_bf16


def can_use_more_read_triton(
    streams: torch.Tensor,
    projection: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    u: torch.Tensor,
    v_read: torch.Tensor,
    alpha: torch.Tensor,
    bias_g: torch.Tensor,
    groups: int,
    rank: int,
    *,
    v_write: torch.Tensor | None = None,
    read_only: bool = False,
) -> bool:
    if not (is_cuda_bf16(streams) and streams.ndim == 4):
        return False
    b, t, n, d = streams.shape
    m = b * t
    maps = 1 if read_only else 2
    if n not in (2, 4, 8) or d < 64 or d % 4 != 0 or groups < 1 or d % groups != 0 or rank < 1 or n * d > MAX_ROW or m == 0:
        return False
    if streams.device.index != torch.cuda.current_device():
        return False
    tensors = [projection, scales, bias, u, v_read, alpha, bias_g]
    if not read_only:
        if v_write is None or v_write.numel() != rank * n * groups:
            return False
        tensors.append(v_write)
    if (projection.shape != (n * d, maps * n) or u.numel() != n * d * maps * rank
            or scales.shape != (maps,) or alpha.shape != (maps,) or bias.numel() != maps * n
            or bias_g.numel() != maps * n * groups or v_read.numel() != rank * n * groups
            or maps * (n + rank) > 128):
        return False
    return all(
        p.device == streams.device and p.dtype in (torch.float32, torch.bfloat16)
        for p in tensors
    )


def can_use_more_write_triton(
    streams: torch.Tensor,
    update: torch.Tensor,
    post: torch.Tensor,
) -> bool:
    if not (is_cuda_bf16(streams) and is_cuda_bf16(update) and streams.ndim == 4 and update.ndim == 3 and post.ndim == 4):
        return False
    b, t, n, d = streams.shape
    g = post.shape[-1]
    return (
        n in (2, 4, 8)
        and d > 0 and g >= 1
        and d % g == 0
        and d % 4 == 0
        and b * t > 0
        and streams.device.index == torch.cuda.current_device()
        and update.device == post.device == streams.device
        and update.shape == (b, t, d)
        and post.shape == (b, t, n, g)
        and post.dtype in (torch.float32, torch.bfloat16)
    )


@triton.jit
def _more_group_read_mix_fwd_kernel(
    STREAMS, PRE, OUT,
    M, N: tl.constexpr, D: tl.constexpr, G: tl.constexpr, DG: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fused channel-grouped read without expanding `[M, N, G]` to `[M, N, D]`."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    cmask = cols < D
    mask = live[:, None] & cmask[None, :]
    g_ids = tl.minimum(cols // DG, G - 1)

    acc = tl.zeros((ROWS, BD), dtype=tl.float32)
    for s in tl.static_range(N):
        w = tl.load(PRE + (rows[:, None] * N + s) * G + g_ids[None, :], mask=mask, other=0.0).to(tl.float32)
        v = tl.load(STREAMS + (rows[:, None] * N + s) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        acc += w * v
    tl.store(OUT + rows[:, None] * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _more_group_read_mix_bwd_kernel(
    STREAMS, PRE, G_OUT, D_STREAMS, D_PRE,
    M, N: tl.constexpr, D: tl.constexpr, G: tl.constexpr, DG: tl.constexpr,
    ROWS: tl.constexpr, BDG: tl.constexpr,
):
    """Fused grouped read backward: 1 program per (row_block, group g) accumulates exact d_pre[m,s,g] without atomics."""
    pid_m = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    if N == 4:
        p0 = tl.load(PRE + (rows * 4 + 0) * G + g, mask=live, other=0.0).to(tl.float32)[:, None]
        p1 = tl.load(PRE + (rows * 4 + 1) * G + g, mask=live, other=0.0).to(tl.float32)[:, None]
        p2 = tl.load(PRE + (rows * 4 + 2) * G + g, mask=live, other=0.0).to(tl.float32)[:, None]
        p3 = tl.load(PRE + (rows * 4 + 3) * G + g, mask=live, other=0.0).to(tl.float32)[:, None]
        dp0 = tl.zeros((ROWS,), dtype=tl.float32); dp1 = tl.zeros((ROWS,), dtype=tl.float32)
        dp2 = tl.zeros((ROWS,), dtype=tl.float32); dp3 = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, DG, BDG):
            c_loc = d0 + tl.arange(0, BDG)
            cols = g * DG + c_loc
            mask = live[:, None] & (c_loc < DG)[None, :]
            go = tl.load(G_OUT + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            dp0 += tl.sum(go * s0, axis=1); dp1 += tl.sum(go * s1, axis=1)
            dp2 += tl.sum(go * s2, axis=1); dp3 += tl.sum(go * s3, axis=1)
            tl.store(D_STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], (p0 * go).to(tl.bfloat16), mask=mask)
            tl.store(D_STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], (p1 * go).to(tl.bfloat16), mask=mask)
            tl.store(D_STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], (p2 * go).to(tl.bfloat16), mask=mask)
            tl.store(D_STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], (p3 * go).to(tl.bfloat16), mask=mask)
        tl.store(D_PRE + (rows * 4 + 0) * G + g, dp0, mask=live)
        tl.store(D_PRE + (rows * 4 + 1) * G + g, dp1, mask=live)
        tl.store(D_PRE + (rows * 4 + 2) * G + g, dp2, mask=live)
        tl.store(D_PRE + (rows * 4 + 3) * G + g, dp3, mask=live)
    else:
        for s in tl.static_range(N):
            ps = tl.load(PRE + (rows * N + s) * G + g, mask=live, other=0.0).to(tl.float32)[:, None]
            dps = tl.zeros((ROWS,), dtype=tl.float32)
            for d0 in range(0, DG, BDG):
                c_loc = d0 + tl.arange(0, BDG)
                cols = g * DG + c_loc
                mask = live[:, None] & (c_loc < DG)[None, :]
                go = tl.load(G_OUT + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                vs = tl.load(STREAMS + (rows[:, None] * N + s) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                dps += tl.sum(go * vs, axis=1)
                tl.store(D_STREAMS + (rows[:, None] * N + s) * D + cols[None, :], (ps * go).to(tl.bfloat16), mask=mask)
            tl.store(D_PRE + (rows * N + s) * G + g, dps, mask=live)


@triton.jit
def _more_group_write_fwd_kernel(
    STREAMS, UPD, POST, OUT,
    M, N: tl.constexpr, D: tl.constexpr, G: tl.constexpr, DG: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    cmask = cols < D
    mask = live[:, None] & cmask[None, :]
    g_ids = tl.minimum(cols // DG, G - 1)
    u = tl.load(UPD + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    for s in tl.static_range(N):
        w = tl.load(POST + (rows[:, None] * N + s) * G + g_ids[None, :], mask=mask, other=0.0).to(tl.float32)
        off = (rows[:, None] * N + s) * D + cols[None, :]
        st = tl.load(STREAMS + off, mask=mask, other=0.0).to(tl.float32)
        tl.store(OUT + off, (st + w * u).to(tl.bfloat16), mask=mask)


@triton.jit
def _more_group_write_bwd_kernel(
    G_OUT, UPD, POST, D_UPD, D_POST,
    M, N: tl.constexpr, D: tl.constexpr, G: tl.constexpr, DG: tl.constexpr,
    ROWS: tl.constexpr, BDG: tl.constexpr,
):
    """Fused grouped write backward: computes d_update & d_post[m,s,g] without atomics (d_streams = g_out zero-copy)."""
    pid_m = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    if N == 4:
        w0 = tl.load(POST + (rows * 4 + 0) * G + g, mask=live, other=0.0).to(tl.float32)[:, None]
        w1 = tl.load(POST + (rows * 4 + 1) * G + g, mask=live, other=0.0).to(tl.float32)[:, None]
        w2 = tl.load(POST + (rows * 4 + 2) * G + g, mask=live, other=0.0).to(tl.float32)[:, None]
        w3 = tl.load(POST + (rows * 4 + 3) * G + g, mask=live, other=0.0).to(tl.float32)[:, None]
        dp0 = tl.zeros((ROWS,), dtype=tl.float32); dp1 = tl.zeros((ROWS,), dtype=tl.float32)
        dp2 = tl.zeros((ROWS,), dtype=tl.float32); dp3 = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, DG, BDG):
            c_loc = d0 + tl.arange(0, BDG)
            cols = g * DG + c_loc
            mask = live[:, None] & (c_loc < DG)[None, :]
            u = tl.load(UPD + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            g0 = tl.load(G_OUT + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            g1 = tl.load(G_OUT + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            g2 = tl.load(G_OUT + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            g3 = tl.load(G_OUT + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            dp0 += tl.sum(g0 * u, axis=1); dp1 += tl.sum(g1 * u, axis=1)
            dp2 += tl.sum(g2 * u, axis=1); dp3 += tl.sum(g3 * u, axis=1)
            du = w0 * g0 + w1 * g1 + w2 * g2 + w3 * g3
            tl.store(D_UPD + rows[:, None] * D + cols[None, :], du.to(tl.bfloat16), mask=mask)
        tl.store(D_POST + (rows * 4 + 0) * G + g, dp0, mask=live)
        tl.store(D_POST + (rows * 4 + 1) * G + g, dp1, mask=live)
        tl.store(D_POST + (rows * 4 + 2) * G + g, dp2, mask=live)
        tl.store(D_POST + (rows * 4 + 3) * G + g, dp3, mask=live)
    else:
        for d0 in range(0, DG, BDG):
            c_loc = d0 + tl.arange(0, BDG)
            cols = g * DG + c_loc
            mask = live[:, None] & (c_loc < DG)[None, :]
            u = tl.load(UPD + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            du = tl.zeros((ROWS, BDG), dtype=tl.float32)
            for s in tl.static_range(N):
                ws = tl.load(POST + (rows * N + s) * G + g, mask=live, other=0.0).to(tl.float32)[:, None]
                gs = tl.load(G_OUT + (rows[:, None] * N + s) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                du += ws * gs
                tl.atomic_add(D_POST + (rows * N + s) * G + g, tl.sum(gs * u, axis=1), mask=live)
            tl.store(D_UPD + rows[:, None] * D + cols[None, :], du.to(tl.bfloat16), mask=mask)


class _FastMoreGroupMix(torch.autograd.Function):
    """Fused grouped read mix `einsum('...sg,...sgd->...gd', pre, grouped)` avoiding `[M,N,D]` expansion."""

    @staticmethod
    def forward(ctx, streams, pre):
        s_c = streams if streams.is_contiguous() else streams.contiguous()
        p_c = pre if pre.is_contiguous() else pre.contiguous()
        b, t, n, d = s_c.shape
        g = p_c.shape[-1]
        dg = d // g
        m = b * t
        out = torch.empty((b, t, d), device=s_c.device, dtype=torch.bfloat16)
        rows, bd = 4, (256 if d >= 256 else 128)
        _more_group_read_mix_fwd_kernel[(triton.cdiv(m, rows), triton.cdiv(d, bd))](
            s_c, p_c, out, m, N=n, D=d, G=g, DG=dg, ROWS=rows, BD=bd, num_warps=4,
        )
        ctx.pre_dtype = pre.dtype
        ctx.save_for_backward(s_c, p_c)
        return out

    @staticmethod
    def backward(ctx, g_out):
        s_c, p_c = ctx.saved_tensors
        g_c = g_out if g_out.is_contiguous() else g_out.contiguous()
        b, t, n, d = s_c.shape
        g = p_c.shape[-1]
        dg = d // g
        m = b * t
        d_streams = torch.empty_like(s_c)
        d_pre = torch.empty((b, t, n, g), device=s_c.device, dtype=torch.float32)
        rows = 8 if dg <= 32 else 4
        bdg = min(128, max(16, triton.next_power_of_2(dg)))
        _more_group_read_mix_bwd_kernel[(triton.cdiv(m, rows), g)](
            s_c, p_c, g_c, d_streams, d_pre, m, N=n, D=d, G=g, DG=dg, ROWS=rows, BDG=bdg, num_warps=4,
        )
        return d_streams, d_pre.to(ctx.pre_dtype)


class _FastMoreNormDualProj(torch.autograd.Function):
    """Fused 1-pass RMSNorm + dual projection `(normed @ proj, normed @ u)` without saving `[M, N*D]` normed."""

    @staticmethod
    def forward(ctx, streams, projection, u_mat, norm_eps: float):
        s_c = streams if streams.is_contiguous() else streams.contiguous()
        b, t, n, d = s_c.shape
        m = b * t
        k_tot = n * d
        c1 = projection.shape[1]
        c2 = u_mat.shape[1]
        c_tot = c1 + c2
        # Concatenate tiny projection columns [K, c1+c2] for single 1-pass read of streams!
        w_cat = torch.cat(
            (
                projection if projection.dtype == torch.bfloat16 else projection.to(torch.bfloat16),
                u_mat if u_mat.dtype == torch.bfloat16 else u_mat.to(torch.bfloat16),
            ),
            dim=1,
        ).contiguous()
        x2d = s_c.view(m, k_tot)
        rstd = torch.empty(m, device=s_c.device, dtype=torch.float32)
        if m >= 64 and n <= 4 and c_tot <= 64:
            raw = torch.empty((m, c_tot), device=s_c.device, dtype=torch.float32)
            _norm_proj_fwd_1pass_kernel[(triton.cdiv(m, 64), 1)](
                x2d, w_cat, raw, rstd, m, float(norm_eps),
                K=k_tot, C=c_tot, BM=64, BK=128, BC=max(16, triton.next_power_of_2(c_tot)),
                num_warps=8, num_stages=3,
            )
        else:
            bk = 2048 if k_tot >= 2048 else (1024 if k_tot >= 1024 else 256)
            _rstd_only_kernel[(triton.cdiv(m, 4),)](x2d, rstd, m, float(norm_eps), K=k_tot, ROWS=4, BK=bk)
            raw = torch.mm(x2d, w_cat).float()

        out_all = raw * rstd[:, None]
        common = out_all[:, :c1].view(b, t, c1).contiguous()
        latent = out_all[:, c1:].view(b, t, c2).contiguous()
        ctx.c1 = c1
        ctx.p_dtype = projection.dtype
        ctx.u_dtype = u_mat.dtype
        ctx.save_for_backward(s_c, w_cat, raw, rstd)
        return common, latent

    @staticmethod
    def backward(ctx, g_common, g_latent):
        s_c, w_cat, raw, rstd = ctx.saved_tensors
        b, t, n, d = s_c.shape
        m = b * t
        k_tot = n * d
        c1 = ctx.c1
        c_tot = w_cat.shape[1]
        c2 = c_tot - c1

        gc = g_common.float().reshape(m, c1) if g_common is not None else torch.zeros((m, c1), device=s_c.device, dtype=torch.float32)
        gl = g_latent.float().reshape(m, c2) if g_latent is not None else torch.zeros((m, c2), device=s_c.device, dtype=torch.float32)
        g_all = torch.cat((gc, gl), dim=1)
        g_scaled = (g_all * rstd[:, None]).to(torch.bfloat16).contiguous()
        dot = (g_all * (raw * rstd[:, None])).sum(dim=-1)
        coeff = (-rstd * rstd * (1.0 / k_tot) * dot).contiguous()

        d_streams = torch.zeros_like(s_c)
        d_wcat = torch.zeros((k_tot, c_tot), device=s_c.device, dtype=torch.float32)
        bc = max(16, triton.next_power_of_2(c_tot))
        bm, bk, chunk_m = 64, 128, (24 if m >= 4096 else 4)
        _mhc_bwd_k3_dx_add_dproj_kernel[(triton.cdiv(k_tot, bk), triton.cdiv(m, bm * chunk_m))](
            s_c.view(m, k_tot), g_scaled, w_cat, coeff, d_streams.view(m, k_tot), d_wcat, m,
            K=k_tot, C=c_tot, BM=bm, BK=bk, BC=bc, CHUNK_M=chunk_m, num_warps=4, num_stages=3,
        )
        return d_streams, d_wcat[:, :c1].to(ctx.p_dtype), d_wcat[:, c1:].to(ctx.u_dtype), None


class FastMoreGroupWrite(torch.autograd.Function):
    """Fused MoRE channel-grouped write with zero-copy `d_streams = g_out` backward."""

    @staticmethod
    def forward(ctx, streams, update, post):
        s_c = streams if streams.is_contiguous() else streams.contiguous()
        u_c = update if update.is_contiguous() else update.contiguous()
        p_c = post if post.is_contiguous() else post.contiguous()
        b, t, n, d = s_c.shape
        g = p_c.shape[-1]
        dg = d // g
        m = b * t
        out = torch.empty_like(s_c)
        rows, bd = 4, (256 if d >= 256 else 128)
        _more_group_write_fwd_kernel[(triton.cdiv(m, rows), triton.cdiv(d, bd))](
            s_c, u_c, p_c, out, m, N=n, D=d, G=g, DG=dg, ROWS=rows, BD=bd, num_warps=4,
        )
        ctx.post_dtype = post.dtype
        ctx.save_for_backward(u_c, p_c)
        return out

    @staticmethod
    def backward(ctx, g_out):
        u_c, p_c = ctx.saved_tensors
        g_c = g_out if g_out.is_contiguous() else g_out.contiguous()
        b, t, n, d = g_c.shape
        g = p_c.shape[-1]
        dg = d // g
        m = b * t
        d_upd = torch.empty_like(u_c)
        d_post = torch.empty((b, t, n, g), device=g_c.device, dtype=torch.float32) if n == 4 else torch.zeros((b, t, n, g), device=g_c.device, dtype=torch.float32)
        rows = 8 if dg <= 32 else 4
        bdg = min(128, max(16, triton.next_power_of_2(dg)))
        _more_group_write_bwd_kernel[(triton.cdiv(m, rows), g)](
            g_c, u_c, p_c, d_upd, d_post, m, N=n, D=d, G=g, DG=dg, ROWS=rows, BDG=bdg, num_warps=4,
        )
        return g_out, d_upd, d_post.to(ctx.post_dtype)


def more_group_read_fused(
    streams: torch.Tensor,
    projection: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    u: torch.Tensor,
    v_read: torch.Tensor,
    alpha: torch.Tensor,
    bias_g: torch.Tensor,
    groups: int,
    rank: int,
    *,
    v_write: torch.Tensor | None = None,
    gate_eps: float = 1e-4,
    norm_eps: float = 1e-6,
    norm_z: bool = True,
    read_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    from .naive import more_group_offsets_ref

    b, t, n, d = streams.shape
    maps = 1 if read_only else 2
    u_mat = u.view(n * d, maps * rank)

    # 1. Fused 1-pass RMSNorm + dual projection (saves zero [M, N*D] normed activations!)
    common_flat, latent = _FastMoreNormDualProj.apply(streams, projection, u_mat, norm_eps)

    # 2. Tiny FP32 grouped logits ([B, T, N, G]) — tiny compared to [B, T, N, D]!
    common = common_flat.unflatten(-1, (maps, n))
    bias_v = bias.float().view(maps, n, 1)
    bg = bias_g.float().view(maps, n, groups)
    bg = bg - bg.mean(dim=-1, keepdim=True)
    alpha_f = alpha.float()
    scales_f = scales.float()

    if read_only:
        read_logits = (
            common[..., 0, :, None] * scales_f[0]
            + alpha_f[0] * more_group_offsets_ref(latent, v_read, n, groups, norm_z=norm_z, norm_eps=norm_eps)
            + bias_v[0]
            + bg[0]
        )
        pre = torch.sigmoid(read_logits) + gate_eps
        post = None
    else:
        z_read, z_write = latent.chunk(2, dim=-1)
        read_logits = (
            common[..., 0, :, None] * scales_f[0]
            + alpha_f[0] * more_group_offsets_ref(z_read, v_read, n, groups, norm_z=norm_z, norm_eps=norm_eps)
            + bias_v[0]
            + bg[0]
        )
        write_logits = (
            common[..., 1, :, None] * scales_f[1]
            + alpha_f[1] * more_group_offsets_ref(z_write, v_write, n, groups, norm_z=norm_z, norm_eps=norm_eps)
            + bias_v[1]
            + bg[1]
        )
        pre = torch.sigmoid(read_logits) + gate_eps
        post = 2.0 * torch.sigmoid(write_logits) + gate_eps

    # 3. Fused channel-grouped read without expanding `[B, T, N, G]` to `[B, T, N, D]`
    x = _FastMoreGroupMix.apply(streams, pre)
    return x, post


def more_group_write_fused(
    streams: torch.Tensor,
    update: torch.Tensor,
    post: torch.Tensor,
) -> torch.Tensor:
    return FastMoreGroupWrite.apply(streams, update, post)

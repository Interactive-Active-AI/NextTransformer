"""Fast BF16-parity fused Triton kernels for Identity Hyper-Connections (iHC).

Provides end-to-end fused pre-RMSNorm read (`ihc_read_pre_norm`), cross-sublayer
write + next-read + pre-RMSNorm (`ihc_write_and_read_pre_norm`), and final
write + stream-sum (`ihc_write_sum`). All autograd functions are strictly stateless
and support `torch.are_deterministic_algorithms_enabled()`.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flash_residuals.ops.mhc.fast import _F32_EPS, _mhc_bwd_k3_dx_add_dproj_kernel
from flash_residuals.utils.precision import MAX_ROW, is_cuda_bf16


def _is_valid_streams_shape(streams: torch.Tensor, streams_n: int | None = None) -> tuple[bool, int, int, int, int, bool]:
    """Validate 3D broadcast `[B, T, D]` or 4D `[B, T, N, D]` stream tensor."""
    if not is_cuda_bf16(streams):
        return False, 0, 0, 0, 0, False
    if streams.ndim == 3:
        if streams_n is None:
            return False, 0, 0, 0, 0, False
        b, t, d = streams.shape
        n = streams_n
        is_bcast = True
    elif streams.ndim == 4:
        b, t, n, d = streams.shape
        if streams_n is not None and n != streams_n:
            return False, 0, 0, 0, 0, False
        is_bcast = False
    else:
        return False, 0, 0, 0, 0, False
    if n not in (2, 4, 8) or d < 64 or d > MAX_ROW or d % 4 != 0 or b * t == 0:
        return False, 0, 0, 0, 0, False
    if streams.device.index != torch.cuda.current_device():
        return False, 0, 0, 0, 0, False
    return True, b, t, n, d, is_bcast


def can_use_ihc_fast_triton(
    streams: torch.Tensor,
    projection: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    *,
    read_only: bool = False,
    streams_n: int | None = None,
) -> bool:
    ok, _b, _t, n, d, _is_bcast = _is_valid_streams_shape(streams, streams_n)
    if not ok:
        return False
    maps = 1 if read_only else 2
    c = maps * n
    return (
        projection.device == scales.device == bias.device == streams.device
        and projection.shape == (n * d, c)
        and scales.numel() == maps
        and bias.numel() == c
        and projection.dtype in (torch.float32, torch.bfloat16)
        and scales.dtype in (torch.float32, torch.bfloat16)
        and bias.dtype in (torch.float32, torch.bfloat16)
    )


def can_use_ihc_write_and_read_fast_triton(
    streams: torch.Tensor,
    update: torch.Tensor,
    post_prev: torch.Tensor,
    projection: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    *,
    read_only: bool = False,
    streams_n: int | None = None,
) -> bool:
    ok, b, t, n, d, _is_bcast = _is_valid_streams_shape(streams, streams_n)
    if not ok:
        return False
    if not (is_cuda_bf16(update) and update.ndim == 3 and update.shape == (b, t, d)):
        return False
    if not (
        post_prev.device == update.device == streams.device
        and post_prev.shape == (b, t, n)
        and post_prev.dtype in (torch.float32, torch.bfloat16)
    ):
        return False
    maps = 1 if read_only else 2
    c = maps * n
    return (
        projection.device == scales.device == bias.device == streams.device
        and projection.shape == (n * d, c)
        and scales.numel() == maps
        and bias.numel() == c
        and projection.dtype in (torch.float32, torch.bfloat16)
        and scales.dtype in (torch.float32, torch.bfloat16)
        and bias.dtype in (torch.float32, torch.bfloat16)
    )


def can_use_ihc_write_sum_fast_triton(
    streams: torch.Tensor,
    update: torch.Tensor,
    post: torch.Tensor,
    *,
    streams_n: int | None = None,
) -> bool:
    ok, b, t, n, d, _is_bcast = _is_valid_streams_shape(streams, streams_n)
    if not ok:
        return False
    return (
        is_cuda_bf16(update)
        and update.ndim == 3
        and update.shape == (b, t, d)
        and update.device == post.device == streams.device
        and post.shape == (b, t, n)
        and post.dtype in (torch.float32, torch.bfloat16)
    )


# ---------------------------------------------------------------------------
# Forward Kernels
# ---------------------------------------------------------------------------

@triton.jit
def _ihc_norm_proj_gating_fwd_kernel(
    X, W, SCALES, BIAS,
    RAW_OUT, RSTD_OUT, PRE_OUT, POST_OUT,
    M, NORM_EPS, GATE_EPS,
    N: tl.constexpr, D: tl.constexpr, MAPS: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr, BC: tl.constexpr,
    IS_BCAST: tl.constexpr,
):
    K: tl.constexpr = N * D
    C: tl.constexpr = MAPS * N
    pid_m = tl.program_id(0).to(tl.int64)
    rm = pid_m * BM + tl.arange(0, BM)
    rc = tl.arange(0, BC)
    mask_m = rm < M
    mask_c = rc < C

    acc = tl.zeros((BM, BC), dtype=tl.float32)
    ssq = tl.zeros((BM,), dtype=tl.float32)

    if IS_BCAST:
        for d0 in range(0, D, BK):
            rd = d0 + tl.arange(0, BK)
            mask_d = rd < D
            x = tl.load(X + rm[:, None] * D + rd[None, :], mask=mask_m[:, None] & mask_d[None, :], other=0.0, eviction_policy="evict_first")
            xf = x.to(tl.float32)
            ssq += tl.sum(xf * xf, axis=1)
            w_sum = tl.zeros((BK, BC), dtype=tl.float32)
            for s in tl.static_range(N):
                ws = tl.load(W + (s * D + rd[:, None]) * C + rc[None, :], mask=mask_d[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
                w_sum += ws
            acc = tl.dot(x, w_sum.to(tl.bfloat16), acc=acc)
        rstd = tl.rsqrt(ssq * (1.0 / D) + NORM_EPS)
    else:
        for k0 in range(0, K, BK):
            rk = k0 + tl.arange(0, BK)
            mask_k = rk < K
            x = tl.load(X + rm[:, None] * K + rk[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0, eviction_policy="evict_first")
            xf = x.to(tl.float32)
            ssq += tl.sum(xf * xf, axis=1)
            w = tl.load(W + rk[:, None] * C + rc[None, :], mask=mask_k[:, None] & mask_c[None, :], other=0.0).to(tl.bfloat16)
            acc = tl.dot(x, w, acc=acc)
        rstd = tl.rsqrt(ssq * (1.0 / K) + NORM_EPS)

    tl.store(RSTD_OUT + rm, rstd, mask=mask_m)
    tl.store(RAW_OUT + rm[:, None] * C + rc[None, :], acc, mask=mask_m[:, None] & mask_c[None, :])

    sc0 = tl.load(SCALES + 0).to(tl.float32)
    sc1 = tl.load(SCALES + 1).to(tl.float32) if MAPS == 2 else 0.0
    b_all = tl.load(BIAS + rc, mask=mask_c, other=0.0).to(tl.float32)
    is_post = rc >= N
    sc_vec = tl.where(is_post, sc1, sc0)
    nl = acc * rstd[:, None]
    sig = tl.sigmoid(nl * sc_vec[None, :] + b_all[None, :])
    out_g = tl.where(is_post, 2.0 * sig + GATE_EPS, sig + GATE_EPS)
    tl.store(PRE_OUT + rm[:, None] * N + rc[None, :], out_g, mask=mask_m[:, None] & (rc < N)[None, :])
    if MAPS == 2:
        tl.store(POST_OUT + rm[:, None] * N + (rc - N)[None, :], out_g, mask=mask_m[:, None] & (rc >= N)[None, :] & mask_c[None, :])


@triton.jit
def _ihc_write_and_norm_proj_gating_fwd_kernel(
    S_PREV, POST_PREV, U_PREV, W, SCALES, BIAS,
    S_NEXT, RAW_OUT, RSTD_OUT, PRE_OUT, POST_OUT,
    M, NORM_EPS, GATE_EPS,
    N: tl.constexpr, D: tl.constexpr, MAPS: tl.constexpr,
    BM: tl.constexpr, BD: tl.constexpr, BC: tl.constexpr,
    IS_BCAST: tl.constexpr,
):
    K: tl.constexpr = N * D
    C: tl.constexpr = MAPS * N
    pid_m = tl.program_id(0).to(tl.int64)
    rm = pid_m * BM + tl.arange(0, BM)
    rc = tl.arange(0, BC)
    mask_m = rm < M
    mask_c = rc < C

    acc = tl.zeros((BM, BC), dtype=tl.float32)
    ssq = tl.zeros((BM,), dtype=tl.float32)

    for d0 in range(0, D, BD):
        rd = d0 + tl.arange(0, BD)
        mask_d = rd < D
        mask_md = mask_m[:, None] & mask_d[None, :]
        p_mask = mask_d[:, None] & mask_c[None, :]
        u = tl.load(U_PREV + rm[:, None] * D + rd[None, :], mask=mask_md, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if IS_BCAST:
            s_base = tl.load(S_PREV + rm[:, None] * D + rd[None, :], mask=mask_md, other=0.0, eviction_policy="evict_first").to(tl.float32)
        for s in tl.static_range(N):
            po = tl.load(POST_PREV + rm * N + s, mask=mask_m, other=0.0).to(tl.bfloat16).to(tl.float32)[:, None]
            off = (rm[:, None] * N + s) * D + rd[None, :]
            if IS_BCAST:
                sv = (s_base + po * u).to(tl.bfloat16)
            else:
                sv = (tl.load(S_PREV + off, mask=mask_md, other=0.0, eviction_policy="evict_first").to(tl.float32) + po * u).to(tl.bfloat16)
            tl.store(S_NEXT + off, sv, mask=mask_md)
            svf = sv.to(tl.float32)
            ssq += tl.sum(svf * svf, axis=1)
            ws = tl.load(W + (s * D + rd[:, None]) * C + rc[None, :], mask=p_mask, other=0.0).to(tl.bfloat16)
            acc = tl.dot(sv, ws, acc=acc)

    rstd = tl.rsqrt(ssq * (1.0 / K) + NORM_EPS)
    tl.store(RSTD_OUT + rm, rstd, mask=mask_m)
    tl.store(RAW_OUT + rm[:, None] * C + rc[None, :], acc, mask=mask_m[:, None] & mask_c[None, :])

    sc0 = tl.load(SCALES + 0).to(tl.float32)
    sc1 = tl.load(SCALES + 1).to(tl.float32) if MAPS == 2 else 0.0
    b_all = tl.load(BIAS + rc, mask=mask_c, other=0.0).to(tl.float32)
    is_post = rc >= N
    sc_vec = tl.where(is_post, sc1, sc0)
    nl = acc * rstd[:, None]
    sig = tl.sigmoid(nl * sc_vec[None, :] + b_all[None, :])
    out_g = tl.where(is_post, 2.0 * sig + GATE_EPS, sig + GATE_EPS)
    tl.store(PRE_OUT + rm[:, None] * N + rc[None, :], out_g, mask=mask_m[:, None] & (rc < N)[None, :])
    if MAPS == 2:
        tl.store(POST_OUT + rm[:, None] * N + (rc - N)[None, :], out_g, mask=mask_m[:, None] & (rc >= N)[None, :] & mask_c[None, :])


@triton.jit
def _ihc_read_prenorm_fwd_kernel(
    STREAMS, PRE, NH_OUT, RSTD_H_OUT,
    M, EPS,
    N: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
    IS_BCAST: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    cols = tl.arange(0, BD)
    mask = live[:, None] & (cols < D)[None, :]

    if IS_BCAST:
        wsum = tl.zeros((ROWS,), dtype=tl.float32)
        for s in tl.static_range(N):
            wsum += tl.load(PRE + rows * N + s, mask=live, other=0.0).to(tl.float32)
        x = tl.load(STREAMS + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        h = (wsum[:, None] * x).to(tl.bfloat16).to(tl.float32)
    else:
        acc = tl.zeros((ROWS, BD), dtype=tl.float32)
        for s in tl.static_range(N):
            w = tl.load(PRE + rows * N + s, mask=live, other=0.0).to(tl.float32)[:, None]
            v = tl.load(STREAMS + (rows[:, None] * N + s) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            acc += w * v
        h = acc.to(tl.bfloat16).to(tl.float32)

    rstd = tl.rsqrt(tl.sum(h * h, axis=1) * (1.0 / D) + EPS)
    tl.store(RSTD_H_OUT + rows, rstd, mask=live)
    tl.store(NH_OUT + rows[:, None] * D + cols[None, :], (h * rstd[:, None]).to(tl.bfloat16), mask=mask)


@triton.jit
def _ihc_write_sum_fwd_kernel(
    STREAMS, UPD, POST, Y_OUT,
    M, N: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
    IS_BCAST: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]

    u = tl.load(UPD + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    acc = tl.zeros((ROWS, BD), dtype=tl.float32)
    if IS_BCAST:
        x = tl.load(STREAMS + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        for s in tl.static_range(N):
            po = tl.load(POST + rows * N + s, mask=live, other=0.0).to(tl.bfloat16).to(tl.float32)[:, None]
            acc += (x + po * u).to(tl.bfloat16).to(tl.float32)
    else:
        for s in tl.static_range(N):
            po = tl.load(POST + rows * N + s, mask=live, other=0.0).to(tl.bfloat16).to(tl.float32)[:, None]
            sv = tl.load(STREAMS + (rows[:, None] * N + s) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            acc += (sv + po * u).to(tl.bfloat16).to(tl.float32)
    tl.store(Y_OUT + rows[:, None] * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)


# ---------------------------------------------------------------------------
# Backward Kernels
# ---------------------------------------------------------------------------

@triton.jit
def _ihc_bwd_k1_gh_dpre_1pass_kernel(
    STREAMS, G_NH, NH, RSTD_H, GH_OUT, D_PRE,
    M, N: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
    IS_BCAST: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    cols = tl.arange(0, BD)
    mask = live[:, None] & (cols < D)[None, :]

    rstd_h = tl.load(RSTD_H + rows, mask=live, other=0.0)[:, None]
    gn = tl.load(G_NH + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    nh = tl.load(NH + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    dot_gn = (tl.sum(gn * nh, axis=1) * (1.0 / D))[:, None]
    gh = rstd_h * (gn - nh * dot_gn)
    tl.store(GH_OUT + rows[:, None] * D + cols[None, :], gh.to(tl.bfloat16), mask=mask)

    if IS_BCAST:
        x = tl.load(STREAMS + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        dp = tl.sum(gh * x, axis=1)
        for s in tl.static_range(N):
            tl.store(D_PRE + rows * N + s, dp, mask=live)
    else:
        for s in tl.static_range(N):
            vs = tl.load(STREAMS + (rows[:, None] * N + s) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            tl.store(D_PRE + rows * N + s, tl.sum(gh * vs, axis=1), mask=live)


@triton.jit
def _ihc_gating_bwd_kernel(
    RAW, RSTD, SCALES, PRE, POST, D_PRE, D_POST,
    G_SCALED, COEFF, D_SCALES, D_BIAS,
    M, INV_K, GATE_EPS,
    N: tl.constexpr, MAPS: tl.constexpr, ROWS: tl.constexpr,
    HAS_D_PRE: tl.constexpr, HAS_D_POST: tl.constexpr,
    PARTIALS: tl.constexpr,
):
    C: tl.constexpr = MAPS * N
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * ROWS + tl.arange(0, ROWS)
    live = rows < M
    r = tl.load(RSTD + rows, mask=live, other=0.0)
    sc0 = tl.load(SCALES + 0).to(tl.float32)
    sc1 = tl.load(SCALES + 1).to(tl.float32) if MAPS == 2 else 0.0

    dot_gy = tl.zeros((ROWS,), dtype=tl.float32)
    acc_dsc0 = 0.0
    acc_dsc1 = 0.0

    for j in tl.static_range(N):
        if HAS_D_PRE:
            sig0 = tl.load(PRE + rows * N + j, mask=live, other=0.0).to(tl.float32) - GATE_EPS
            dp0 = tl.load(D_PRE + rows * N + j, mask=live, other=0.0).to(tl.float32)
            dl0 = tl.where(live, dp0 * sig0 * (1.0 - sig0), 0.0)
            nl0 = tl.load(RAW + rows * C + j, mask=live, other=0.0).to(tl.float32) * r
            gl0 = dl0 * sc0
            tl.store(G_SCALED + rows * C + j, (gl0 * r).to(tl.bfloat16), mask=live)
            dot_gy += gl0 * nl0
            db0 = tl.sum(dl0)
            if PARTIALS:
                tl.store(D_BIAS + pid * C + j, db0)
            else:
                tl.atomic_add(D_BIAS + j, db0)
            acc_dsc0 += tl.sum(dl0 * nl0)
        else:
            tl.store(G_SCALED + rows * C + j, tl.zeros((ROWS,), dtype=tl.bfloat16), mask=live)
            if PARTIALS:
                tl.store(D_BIAS + pid * C + j, 0.0)

        if MAPS == 2:
            if HAS_D_POST:
                sig1 = (tl.load(POST + rows * N + j, mask=live, other=0.0).to(tl.float32) - GATE_EPS) * 0.5
                dp1 = tl.load(D_POST + rows * N + j, mask=live, other=0.0).to(tl.float32) * 2.0
                dl1 = tl.where(live, dp1 * sig1 * (1.0 - sig1), 0.0)
                nl1 = tl.load(RAW + rows * C + N + j, mask=live, other=0.0).to(tl.float32) * r
                gl1 = dl1 * sc1
                tl.store(G_SCALED + rows * C + N + j, (gl1 * r).to(tl.bfloat16), mask=live)
                dot_gy += gl1 * nl1
                db1 = tl.sum(dl1)
                if PARTIALS:
                    tl.store(D_BIAS + pid * C + N + j, db1)
                else:
                    tl.atomic_add(D_BIAS + N + j, db1)
                acc_dsc1 += tl.sum(dl1 * nl1)
            else:
                tl.store(G_SCALED + rows * C + N + j, tl.zeros((ROWS,), dtype=tl.bfloat16), mask=live)
                if PARTIALS:
                    tl.store(D_BIAS + pid * C + N + j, 0.0)

    if PARTIALS:
        tl.store(D_SCALES + pid * MAPS + 0, acc_dsc0)
        if MAPS == 2:
            tl.store(D_SCALES + pid * MAPS + 1, acc_dsc1)
    else:
        tl.atomic_add(D_SCALES + 0, acc_dsc0)
        if MAPS == 2:
            tl.atomic_add(D_SCALES + 1, acc_dsc1)
    tl.store(COEFF + rows, (r * r * INV_K) * dot_gy, mask=live)


@triton.jit
def _ihc_bwd_k3_fused_readmix_kernel(
    S_NEXT, G_S_NEXT, GH, PRE, G_SCALED, PROJ, COEFF,
    D_S_OUT, D_PROJ,
    M, D: tl.constexpr, N: tl.constexpr, C: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr, BC: tl.constexpr, CHUNK_M: tl.constexpr,
    HAS_GS: tl.constexpr, GS_BCAST: tl.constexpr, HAS_GH: tl.constexpr,
    PARTIALS: tl.constexpr, SCALAR_S: tl.constexpr,
):
    K: tl.constexpr = N * D
    pid_k = tl.program_id(0).to(tl.int64)
    pid_cm = tl.program_id(1).to(tl.int64)
    cols_k = pid_k * BK + tl.arange(0, BK)
    c_idx = tl.arange(0, BC)
    k_live = cols_k < K
    p_mask = k_live[:, None] & (c_idx < C)[None, :]

    if SCALAR_S:
        s_scalar = (pid_k * BK) // D
        cols_d = (pid_k * BK) - s_scalar * D + tl.arange(0, BK)
    else:
        s_idx = cols_k // D
        cols_d = cols_k - s_idx * D

    pt = tl.trans(tl.load(PROJ + cols_k[:, None] * C + c_idx[None, :], mask=p_mask, other=0.0).to(tl.bfloat16))
    dp = tl.zeros((BK, BC), dtype=tl.float32)

    m_start = pid_cm * (CHUNK_M * BM)
    for cm in range(CHUNK_M):
        rows = m_start + cm * BM + tl.arange(0, BM)
        live = rows < M
        mask = live[:, None] & k_live[None, :]
        g_mask = live[:, None] & (c_idx < C)[None, :]

        g_sc = tl.load(G_SCALED + rows[:, None] * C + c_idx[None, :], mask=g_mask, other=0.0)
        x_bf = tl.load(S_NEXT + rows[:, None] * K + cols_k[None, :], mask=mask, other=0.0, eviction_policy="evict_first")
        dp += tl.dot(tl.trans(x_bf), g_sc, out_dtype=tl.float32)

        dx = tl.dot(g_sc, pt, out_dtype=tl.float32)
        coeff = tl.load(COEFF + rows, mask=live, other=0.0)[:, None]
        out = dx - coeff * x_bf.to(tl.float32)
        if HAS_GH:
            if SCALAR_S:
                pre_s = tl.load(PRE + rows * N + s_scalar, mask=live, other=0.0).to(tl.float32)[:, None]
            else:
                pre_s = tl.load(PRE + rows[:, None] * N + s_idx[None, :], mask=mask, other=0.0).to(tl.float32)
            gh = tl.load(GH + rows[:, None] * D + cols_d[None, :], mask=mask, other=0.0).to(tl.float32)
            out += pre_s * gh
        if HAS_GS:
            if GS_BCAST:
                gs = tl.load(G_S_NEXT + rows[:, None] * D + cols_d[None, :], mask=mask, other=0.0).to(tl.float32)
            else:
                gs = tl.load(G_S_NEXT + rows[:, None] * K + cols_k[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            out += gs
        tl.store(D_S_OUT + rows[:, None] * K + cols_k[None, :], out.to(tl.bfloat16), mask=mask)

    if PARTIALS:
        tl.store(D_PROJ + pid_cm * (K * C) + cols_k[:, None] * C + c_idx[None, :], dp, mask=p_mask)
    else:
        tl.atomic_add(D_PROJ + cols_k[:, None] * C + c_idx[None, :], dp, mask=p_mask)


@triton.jit
def _ihc_write_bwd_kernel(
    G_OUT, UPD, POST, D_UPD, D_POST,
    M, N: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    for s in tl.static_range(N):
        pass

    # Store per-stream d_post in registers using static_range(N) via small accumulator?
    # For N in (2, 4, 8), unroll explicitly per stream or accumulate via D_POST?
    # Using a [ROWS, N] accumulator keeps everything in registers and works cleanly for N=2, 4, 8!
    rn = tl.arange(0, N)
    dg = tl.zeros((ROWS, N), dtype=tl.float32)
    w_all = tl.load(POST + rows[:, None] * N + rn[None, :], mask=live[:, None], other=0.0).to(tl.float32)

    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        u = tl.load(UPD + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        du = tl.zeros((ROWS, BD), dtype=tl.float32)
        for s in tl.static_range(N):
            ws = tl.load(POST + rows * N + s, mask=live, other=0.0).to(tl.bfloat16).to(tl.float32)[:, None]
            gs = tl.load(G_OUT + (rows[:, None] * N + s) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            du += ws * gs
            dot_s = tl.sum(gs * u, axis=1)
            dg = tl.where(rn[None, :] == s, dg + dot_s[:, None], dg)
        tl.store(D_UPD + rows[:, None] * D + cols[None, :], du.to(tl.bfloat16), mask=mask)
    tl.store(D_POST + rows[:, None] * N + rn[None, :], dg, mask=live[:, None])


@triton.jit
def _ihc_write_sum_bwd_kernel(
    G_SUM, UPD, POST, D_UPD, D_POST,
    M, N: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    w_sum = tl.zeros((ROWS,), dtype=tl.float32)
    for s in tl.static_range(N):
        w_sum += tl.load(POST + rows * N + s, mask=live, other=0.0).to(tl.bfloat16).to(tl.float32)

    dot = tl.zeros((ROWS,), dtype=tl.float32)
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        g = tl.load(G_SUM + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        u = tl.load(UPD + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        tl.store(D_UPD + rows[:, None] * D + cols[None, :], (w_sum[:, None] * g).to(tl.bfloat16), mask=mask)
        dot += tl.sum(g * u, axis=1)
    for s in tl.static_range(N):
        tl.store(D_POST + rows * N + s, dot, mask=live)


# ---------------------------------------------------------------------------
# Helper for gating backward (supports deterministic PARTIALS mode)
# ---------------------------------------------------------------------------

def _run_gating_bwd(
    raw: torch.Tensor,
    rstd: torch.Tensor,
    scales: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor | None,
    d_pre: torch.Tensor | None,
    d_post: torch.Tensor | None,
    m: int,
    k_norm: int,
    n: int,
    maps: int,
    gate_eps: float,
    deterministic: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    c = maps * n
    rows = 64
    n_blocks = triton.cdiv(m, rows)
    g_scaled = torch.empty((m, c), device=raw.device, dtype=torch.bfloat16)
    coeff = torch.empty(m, device=raw.device, dtype=torch.float32)
    has_d_pre = d_pre is not None
    has_d_post = (maps == 2) and (d_post is not None)
    d_pre_ptr = d_pre if has_d_pre else pre
    post_ptr = post if maps == 2 else pre
    d_post_ptr = d_post if has_d_post else pre
    if deterministic:
        d_scales_part = torch.empty((n_blocks, maps), device=raw.device, dtype=torch.float32)
        d_bias_part = torch.empty((n_blocks, c), device=raw.device, dtype=torch.float32)
        _ihc_gating_bwd_kernel[(n_blocks,)](
            raw, rstd, scales, pre, post_ptr, d_pre_ptr, d_post_ptr,
            g_scaled, coeff, d_scales_part, d_bias_part,
            m, 1.0 / k_norm, gate_eps, N=n, MAPS=maps, ROWS=rows,
            HAS_D_PRE=has_d_pre, HAS_D_POST=has_d_post, PARTIALS=True, num_warps=2,
        )
        d_scales = d_scales_part.sum(dim=0)
        d_bias = d_bias_part.sum(dim=0)
    else:
        d_sb = torch.zeros(maps + c, device=raw.device, dtype=torch.float32)
        d_scales = d_sb[:maps]
        d_bias = d_sb[maps:]
        _ihc_gating_bwd_kernel[(n_blocks,)](
            raw, rstd, scales, pre, post_ptr, d_pre_ptr, d_post_ptr,
            g_scaled, coeff, d_scales, d_bias,
            m, 1.0 / k_norm, gate_eps, N=n, MAPS=maps, ROWS=rows,
            HAS_D_PRE=has_d_pre, HAS_D_POST=has_d_post, PARTIALS=False, num_warps=2,
        )
    return g_scaled, coeff, d_scales, d_bias


# ---------------------------------------------------------------------------
# Autograd Functions
# ---------------------------------------------------------------------------

class FastIhcReadPreNorm(torch.autograd.Function):
    """Fused iHC read + parameterless RMSNorm(layer_input).

    Accepts 3D `[B, T, D]` (zero-copy Group-0 broadcast) or 4D `[B, T, N, D]` streams.
    Returns `(norm_input [B, T, D], post [B, T, N] or None)`.
    """

    @staticmethod
    def forward(ctx, streams, proj, scales, bias, gate_eps, norm_eps, read_only, streams_n):
        is_bcast = streams.ndim == 3
        if is_bcast:
            b, t, d = streams.shape
            n = streams_n
        else:
            b, t, n, d = streams.shape
        m = b * t
        maps = 1 if read_only else 2
        c = maps * n

        s_c = streams if streams.is_contiguous() else streams.contiguous()
        p_c = proj if proj.is_contiguous() else proj.contiguous()
        p_bf = p_c if p_c.dtype == torch.bfloat16 else p_c.to(torch.bfloat16)
        sc_c = scales if scales.is_contiguous() else scales.contiguous()
        b_c = bias if bias.is_contiguous() else bias.contiguous()

        raw = torch.empty((m, c), device=s_c.device, dtype=torch.float32)
        rstd = torch.empty(m, device=s_c.device, dtype=torch.float32)
        pre = torch.empty((b, t, n), device=s_c.device, dtype=torch.float32)
        post = torch.empty((b, t, n), device=s_c.device, dtype=torch.float32) if maps == 2 else pre
        bc = triton.next_power_of_2(max(c, 16))
        _ihc_norm_proj_gating_fwd_kernel[(triton.cdiv(m, 64),)](
            s_c, p_bf, sc_c, b_c, raw, rstd, pre, post, m, norm_eps, gate_eps,
            N=n, D=d, MAPS=maps, BM=64, BK=128, BC=bc, IS_BCAST=is_bcast, num_warps=4, num_stages=3,
        )

        nh = torch.empty((b, t, d), device=s_c.device, dtype=torch.bfloat16)
        rstd_h = torch.empty(m, device=s_c.device, dtype=torch.float32)
        bd = triton.next_power_of_2(d)
        rows_r = 1 if bd >= 1024 else 4
        nw_r = 8 if bd >= 1024 else 4
        _ihc_read_prenorm_fwd_kernel[(triton.cdiv(m, rows_r),)](
            s_c, pre, nh, rstd_h, m, _F32_EPS,
            N=n, D=d, ROWS=rows_r, BD=bd, IS_BCAST=is_bcast, num_warps=nw_r,
        )

        ctx.is_bcast = is_bcast
        ctx.n = n
        ctx.maps = maps
        ctx.gate_eps = gate_eps
        ctx.proj_dtype = proj.dtype
        ctx.scales_dtype = scales.dtype
        ctx.scales_shape = scales.shape
        ctx.bias_dtype = bias.dtype
        ctx.bias_shape = bias.shape
        ctx.save_for_backward(s_c, p_bf, sc_c, raw, rstd, pre, post if maps == 2 else None, nh, rstd_h)
        return nh, (post if maps == 2 else None)

    @staticmethod
    def backward(ctx, g_nh, g_post):
        s_c, p_bf, sc_c, raw, rstd, pre, post, nh, rstd_h = ctx.saved_tensors
        is_bcast = ctx.is_bcast
        n = ctx.n
        maps = ctx.maps
        c = maps * n
        if is_bcast:
            b, t, d = s_c.shape
        else:
            b, t, _, d = s_c.shape
        m = b * t
        k_tot = n * d
        det = torch.are_deterministic_algorithms_enabled()

        if g_nh is None and g_post is None:
            return None, None, None, None, None, None, None, None

        if g_nh is not None:
            g_nh_c = g_nh if g_nh.is_contiguous() else g_nh.contiguous()
            gh = torch.empty((b, t, d), device=s_c.device, dtype=torch.bfloat16)
            d_pre = torch.empty((m, n), device=s_c.device, dtype=torch.float32)
            bd = triton.next_power_of_2(d)
            rows_k1 = 1 if bd >= 1024 else 4
            nw_k1 = 8 if bd >= 1024 else 4
            _ihc_bwd_k1_gh_dpre_1pass_kernel[(triton.cdiv(m, rows_k1),)](
                s_c, g_nh_c, nh, rstd_h, gh, d_pre, m,
                N=n, D=d, ROWS=rows_k1, BD=bd, IS_BCAST=is_bcast, num_warps=nw_k1,
            )
        else:
            gh = None
            d_pre = None

        g_post_c = (g_post if g_post.is_contiguous() else g_post.contiguous()) if (maps == 2 and g_post is not None) else None
        g_scaled, coeff, d_scales, d_bias = _run_gating_bwd(
            raw, rstd, sc_c, pre, post, d_pre, g_post_c,
            m, d if is_bcast else k_tot, n, maps, ctx.gate_eps, det,
        )

        bc = triton.next_power_of_2(max(c, 16))
        if is_bcast:
            dx = (pre.sum(dim=-1, keepdim=True).to(s_c.dtype) * gh) if gh is not None else torch.zeros_like(s_c)
            proj_sum = p_bf.view(n, d, c).float().sum(dim=0).to(torch.bfloat16).contiguous()
            n_cm = triton.cdiv(m, 64 * 24)
            if det:
                d_proj_part = torch.empty((n_cm, d, c), device=s_c.device, dtype=torch.float32)
                _mhc_bwd_k3_dx_add_dproj_kernel[(triton.cdiv(d, 128), n_cm)](
                    s_c.view(m, d), g_scaled, proj_sum, coeff, dx.view(m, d), d_proj_part, m,
                    K=d, C=c, BM=64, BK=128, BC=bc, CHUNK_M=24, PARTIALS=True, num_warps=4, num_stages=3,
                )
                d_proj_sub = d_proj_part.sum(dim=0)
            else:
                d_proj_sub = torch.zeros((d, c), device=s_c.device, dtype=torch.float32)
                _mhc_bwd_k3_dx_add_dproj_kernel[(triton.cdiv(d, 128), n_cm)](
                    s_c.view(m, d), g_scaled, proj_sum, coeff, dx.view(m, d), d_proj_sub, m,
                    K=d, C=c, BM=64, BK=128, BC=bc, CHUNK_M=24, PARTIALS=False, num_warps=4, num_stages=3,
                )
            d_proj = d_proj_sub.to(ctx.proj_dtype).unsqueeze(0).expand(n, d, c).reshape(k_tot, c).contiguous()
            return dx, d_proj, d_scales.to(ctx.scales_dtype).view(ctx.scales_shape), d_bias.to(ctx.bias_dtype).view(ctx.bias_shape), None, None, None, None

        d_s = torch.empty_like(s_c)
        n_cm = triton.cdiv(m, 64 * 24)
        gh_ptr = gh if gh is not None else s_c
        sc_s = (d % 64 == 0)
        n_cm = triton.cdiv(m, 64 * 32)
        if det:
            d_proj_part = torch.empty((n_cm, k_tot, c), device=s_c.device, dtype=torch.float32)
            _ihc_bwd_k3_fused_readmix_kernel[(triton.cdiv(k_tot, 64), n_cm)](
                s_c, s_c, gh_ptr, pre, g_scaled, p_bf, coeff, d_s, d_proj_part,
                m, D=d, N=n, C=c, BM=64, BK=64, BC=bc, CHUNK_M=32,
                HAS_GS=False, GS_BCAST=False, HAS_GH=(gh is not None), PARTIALS=True, SCALAR_S=sc_s,
                num_warps=4, num_stages=2,
            )
            d_proj = d_proj_part.sum(dim=0)
        else:
            d_proj = torch.zeros((k_tot, c), device=s_c.device, dtype=torch.float32)
            _ihc_bwd_k3_fused_readmix_kernel[(triton.cdiv(k_tot, 64), n_cm)](
                s_c, s_c, gh_ptr, pre, g_scaled, p_bf, coeff, d_s, d_proj,
                m, D=d, N=n, C=c, BM=64, BK=64, BC=bc, CHUNK_M=32,
                HAS_GS=False, GS_BCAST=False, HAS_GH=(gh is not None), PARTIALS=False, SCALAR_S=sc_s,
                num_warps=4, num_stages=2,
            )
        return d_s, d_proj.to(ctx.proj_dtype), d_scales.to(ctx.scales_dtype).view(ctx.scales_shape), d_bias.to(ctx.bias_dtype).view(ctx.bias_shape), None, None, None, None


class FastIhcWriteAndReadPreNorm(torch.autograd.Function):
    """Cross-sublayer fused iHC write + next-sublayer read + parameterless RMSNorm.

    Computes:
      s_next = s_prev + post_prev[..., None] * u_prev[..., None, :]
      nh_next, post_next = ihc_read_pre_norm(s_next, proj_next, scales_next, bias_next)
    Returns `(s_next [B, T, N, D], nh_next [B, T, D], post_next [B, T, N] or None)`.
    """

    @staticmethod
    def forward(ctx, s_prev, u_prev, post_prev, proj_next, scales_next, bias_next, gate_eps, norm_eps, read_only, streams_n):
        is_bcast = s_prev.ndim == 3
        if is_bcast:
            b, t, d = s_prev.shape
            n = streams_n
        else:
            b, t, n, d = s_prev.shape
        m = b * t
        maps = 1 if read_only else 2
        c = maps * n

        s_c = s_prev if s_prev.is_contiguous() else s_prev.contiguous()
        u_c = u_prev if u_prev.is_contiguous() else u_prev.contiguous()
        po_c = post_prev if post_prev.is_contiguous() else post_prev.contiguous()
        p_c = proj_next if proj_next.is_contiguous() else proj_next.contiguous()
        p_bf = p_c if p_c.dtype == torch.bfloat16 else p_c.to(torch.bfloat16)
        sc_c = scales_next if scales_next.is_contiguous() else scales_next.contiguous()
        b_c = bias_next if bias_next.is_contiguous() else bias_next.contiguous()

        s_next = torch.empty((b, t, n, d), device=s_c.device, dtype=torch.bfloat16)
        raw = torch.empty((m, c), device=s_c.device, dtype=torch.float32)
        rstd = torch.empty(m, device=s_c.device, dtype=torch.float32)
        pre = torch.empty((b, t, n), device=s_c.device, dtype=torch.float32)
        post = torch.empty((b, t, n), device=s_c.device, dtype=torch.float32) if maps == 2 else pre
        bc = triton.next_power_of_2(max(c, 16))

        _ihc_write_and_norm_proj_gating_fwd_kernel[(triton.cdiv(m, 64),)](
            s_c, po_c, u_c, p_bf, sc_c, b_c,
            s_next, raw, rstd, pre, post, m, norm_eps, gate_eps,
            N=n, D=d, MAPS=maps, BM=64, BD=64, BC=bc, IS_BCAST=is_bcast, num_warps=4, num_stages=(2 if n >= 8 else 4),
        )

        nh = torch.empty((b, t, d), device=s_c.device, dtype=torch.bfloat16)
        rstd_h = torch.empty(m, device=s_c.device, dtype=torch.float32)
        bd = triton.next_power_of_2(d)
        rows_r = 1 if bd >= 1024 else 4
        nw_r = 8 if bd >= 1024 else 4
        _ihc_read_prenorm_fwd_kernel[(triton.cdiv(m, rows_r),)](
            s_next, pre, nh, rstd_h, m, _F32_EPS,
            N=n, D=d, ROWS=rows_r, BD=bd, IS_BCAST=False, num_warps=nw_r,
        )

        ctx.is_bcast = is_bcast
        ctx.maps = maps
        ctx.gate_eps = gate_eps
        ctx.proj_dtype = proj_next.dtype
        ctx.scales_dtype = scales_next.dtype
        ctx.scales_shape = scales_next.shape
        ctx.bias_dtype = bias_next.dtype
        ctx.bias_shape = bias_next.shape
        ctx.post_prev_dtype = post_prev.dtype
        ctx.save_for_backward(s_next, p_bf, sc_c, raw, rstd, pre, post if maps == 2 else None, nh, rstd_h, u_c, po_c)
        return s_next.view_as(s_next), nh, (post if maps == 2 else None)

    @staticmethod
    def backward(ctx, g_s_next, g_nh, g_post_next):
        s_next, p_bf, sc_c, raw, rstd, pre, post, nh, rstd_h, u_prev, post_prev = ctx.saved_tensors
        b, t, n, d = s_next.shape
        m = b * t
        k_tot = n * d
        maps = ctx.maps
        c = maps * n
        det = torch.are_deterministic_algorithms_enabled()

        if g_s_next is None and g_nh is None and g_post_next is None:
            return None, None, None, None, None, None, None, None, None, None

        has_gs = g_s_next is not None
        if has_gs:
            gs_bcast = g_s_next.ndim == 4 and g_s_next.stride(2) == 0
            if gs_bcast:
                g_s_ptr = g_s_next[:, :, 0, :].contiguous()
            else:
                g_s_ptr = g_s_next if g_s_next.is_contiguous() else g_s_next.contiguous()
        else:
            gs_bcast = False
            g_s_ptr = s_next

        if g_nh is not None:
            g_nh_c = g_nh if g_nh.is_contiguous() else g_nh.contiguous()
            gh = torch.empty((b, t, d), device=s_next.device, dtype=torch.bfloat16)
            d_pre = torch.empty((m, n), device=s_next.device, dtype=torch.float32)
            bd = triton.next_power_of_2(d)
            rows_k1 = 1 if bd >= 1024 else 4
            nw_k1 = 8 if bd >= 1024 else 4
            _ihc_bwd_k1_gh_dpre_1pass_kernel[(triton.cdiv(m, rows_k1),)](
                s_next, g_nh_c, nh, rstd_h, gh, d_pre, m,
                N=n, D=d, ROWS=rows_k1, BD=bd, IS_BCAST=False, num_warps=nw_k1,
            )
        else:
            gh = None
            d_pre = None

        g_post_c = (g_post_next if g_post_next.is_contiguous() else g_post_next.contiguous()) if (maps == 2 and g_post_next is not None) else None
        g_scaled, coeff, d_scales, d_bias = _run_gating_bwd(
            raw, rstd, sc_c, pre, post, d_pre, g_post_c,
            m, k_tot, n, maps, ctx.gate_eps, det,
        )

        bc = triton.next_power_of_2(max(c, 16))
        d_s_mid = torch.empty_like(s_next)
        sc_s = (d % 64 == 0)
        n_cm = triton.cdiv(m, 64 * 32)
        gh_ptr = gh if gh is not None else s_next
        if det:
            d_proj_part = torch.empty((n_cm, k_tot, c), device=s_next.device, dtype=torch.float32)
            _ihc_bwd_k3_fused_readmix_kernel[(triton.cdiv(k_tot, 64), n_cm)](
                s_next, g_s_ptr, gh_ptr, pre, g_scaled, p_bf, coeff, d_s_mid, d_proj_part,
                m, D=d, N=n, C=c, BM=64, BK=64, BC=bc, CHUNK_M=32,
                HAS_GS=has_gs, GS_BCAST=gs_bcast, HAS_GH=(gh is not None), PARTIALS=True, SCALAR_S=sc_s,
                num_warps=4, num_stages=2,
            )
            d_proj = d_proj_part.sum(dim=0)
        else:
            d_proj = torch.zeros((k_tot, c), device=s_next.device, dtype=torch.float32)
            _ihc_bwd_k3_fused_readmix_kernel[(triton.cdiv(k_tot, 64), n_cm)](
                s_next, g_s_ptr, gh_ptr, pre, g_scaled, p_bf, coeff, d_s_mid, d_proj,
                m, D=d, N=n, C=c, BM=64, BK=64, BC=bc, CHUNK_M=32,
                HAS_GS=has_gs, GS_BCAST=gs_bcast, HAS_GH=(gh is not None), PARTIALS=False, SCALAR_S=sc_s,
                num_warps=4, num_stages=2,
            )

        d_u_prev = torch.empty_like(u_prev)
        d_post_prev = torch.empty((b, t, n), device=s_next.device, dtype=torch.float32)
        _ihc_write_bwd_kernel[(triton.cdiv(m, 2),)](
            d_s_mid, u_prev, post_prev, d_u_prev, d_post_prev, m,
            N=n, D=d, ROWS=2, BD=512, num_warps=4,
        )
        d_s_prev = d_s_mid.sum(dim=2).to(torch.bfloat16) if ctx.is_bcast else d_s_mid
        return (
            d_s_prev,
            d_u_prev,
            d_post_prev.to(ctx.post_prev_dtype),
            d_proj.to(ctx.proj_dtype),
            d_scales.to(ctx.scales_dtype).view(ctx.scales_shape),
            d_bias.to(ctx.bias_dtype).view(ctx.bias_shape),
            None,
            None,
            None,
            None,
        )


class FastIhcWriteSum(torch.autograd.Function):
    """Final-sublayer fused iHC write + stream sum returning `[B, T, D]` in BF16."""

    @staticmethod
    def forward(ctx, streams, update, post, streams_n):
        is_bcast = streams.ndim == 3
        if is_bcast:
            b, t, d = streams.shape
            n = streams_n
        else:
            b, t, n, d = streams.shape
        m = b * t
        s_c = streams if streams.is_contiguous() else streams.contiguous()
        u_c = update if update.is_contiguous() else update.contiguous()
        po_c = post if post.is_contiguous() else post.contiguous()
        y = torch.empty((b, t, d), device=s_c.device, dtype=torch.bfloat16)
        _ihc_write_sum_fwd_kernel[(triton.cdiv(m, 2), triton.cdiv(d, 512))](
            s_c, u_c, po_c, y, m, N=n, D=d, ROWS=2, BD=512, IS_BCAST=is_bcast, num_warps=8,
        )
        ctx.is_bcast = is_bcast
        ctx.n = n
        ctx.post_dtype = post.dtype
        ctx.save_for_backward(u_c, po_c)
        return y

    @staticmethod
    def backward(ctx, g_sum):
        if g_sum is None:
            return None, None, None, None
        u_c, po_c = ctx.saved_tensors
        b, t, d = g_sum.shape
        m = b * t
        n = ctx.n
        g_c = g_sum if g_sum.is_contiguous() else g_sum.contiguous()
        d_u = torch.empty_like(u_c)
        d_post = torch.empty((b, t, n), device=g_c.device, dtype=torch.float32)
        _ihc_write_sum_bwd_kernel[(triton.cdiv(m, 4),)](
            g_c, u_c, po_c, d_u, d_post, m, N=n, D=d, ROWS=4, BD=256, num_warps=4,
        )
        if ctx.is_bcast:
            d_streams = (g_c.float() * float(n)).to(torch.bfloat16)
        else:
            d_streams = g_c[:, :, None, :].expand(b, t, n, d)
        return d_streams, d_u, d_post.to(ctx.post_dtype), None


# ---------------------------------------------------------------------------
# Functional Fast Entry Points
# ---------------------------------------------------------------------------

def ihc_read_pre_norm_fast(
    streams: torch.Tensor,
    projection: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    *,
    gate_eps: float = 1e-4,
    norm_eps: float = 1e-6,
    read_only: bool = False,
    streams_n: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    n = streams.shape[-2] if streams.ndim == 4 else (streams_n if streams_n is not None else projection.shape[0] // streams.shape[-1])
    return FastIhcReadPreNorm.apply(streams, projection, scales, bias, gate_eps, norm_eps, read_only, n)


def ihc_write_and_read_pre_norm_fast(
    streams: torch.Tensor,
    update: torch.Tensor,
    post_prev: torch.Tensor,
    projection: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    *,
    gate_eps: float = 1e-4,
    norm_eps: float = 1e-6,
    read_only: bool = False,
    streams_n: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    n = streams.shape[-2] if streams.ndim == 4 else (streams_n if streams_n is not None else post_prev.shape[-1])
    return FastIhcWriteAndReadPreNorm.apply(
        streams, update, post_prev, projection, scales, bias, gate_eps, norm_eps, read_only, n
    )


def ihc_write_sum_fast(
    streams: torch.Tensor,
    update: torch.Tensor,
    post: torch.Tensor,
    *,
    streams_n: int | None = None,
) -> torch.Tensor:
    n = streams.shape[-2] if streams.ndim == 4 else (streams_n if streams_n is not None else post.shape[-1])
    return FastIhcWriteSum.apply(streams, update, post, n)


__all__ = [
    "FastIhcReadPreNorm",
    "FastIhcWriteAndReadPreNorm",
    "FastIhcWriteSum",
    "can_use_ihc_fast_triton",
    "can_use_ihc_write_and_read_fast_triton",
    "can_use_ihc_write_sum_fast_triton",
    "ihc_read_pre_norm_fast",
    "ihc_write_and_read_pre_norm_fast",
    "ihc_write_sum_fast",
]

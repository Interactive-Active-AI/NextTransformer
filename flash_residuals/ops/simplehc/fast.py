"""High-performance fused Triton kernels for SimpleHC (grouped identity Hyper-Connections).

Exploits SimpleHC's identity residual (H_res = I) and K-sublayer gate sharing to amortize
all N*D-wide stream traffic across K consecutive sublayers, while fusing Eq. 4 scalar
corrections with sublayer pre-RMSNorm and Eq. 5 deferred group write-back.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flash_residuals.ops.mhc.fast import (
    _F32_EPS,
    _mhc_bwd_k3_dx_add_dproj_kernel,
    _norm_proj_fwd_1pass_kernel,
    _rstd_only_kernel,
)
from flash_residuals.utils.precision import is_cuda_bf16


@triton.jit
def _simplehc_gating_fwd_kernel(
    RAW, RSTD, ALPHA, BIAS, PRE, POST, DOTS,
    M, N: tl.constexpr, K_GRP: tl.constexpr, K_P2: tl.constexpr, ROWS: tl.constexpr,
):
    """Fused SimpleHC gating: pre = sigmoid(...), post = 2*sigmoid(...), dots = pre @ post^T."""
    KN: tl.constexpr = K_GRP * N
    C: tl.constexpr = 2 * KN
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    r = tl.load(RSTD + rows, mask=live, other=0.0)

    kn = tl.arange(0, K_P2 * N)
    kn_live = kn < KN
    mask_kn = live[:, None] & kn_live[None, :]
    raw_pre = tl.load(RAW + rows[:, None] * C + kn[None, :], mask=mask_kn, other=0.0).to(tl.float32) * r[:, None]
    raw_post = tl.load(RAW + rows[:, None] * C + (KN + kn)[None, :], mask=mask_kn, other=0.0).to(tl.float32) * r[:, None]

    k_idx = kn // N
    a_pre = tl.load(ALPHA + k_idx, mask=kn_live, other=0.0).to(tl.float32)
    a_post = tl.load(ALPHA + K_GRP + k_idx, mask=kn_live, other=0.0).to(tl.float32)
    b_pre = tl.load(BIAS + kn, mask=kn_live, other=0.0).to(tl.float32)
    b_post = tl.load(BIAS + KN + kn, mask=kn_live, other=0.0).to(tl.float32)

    pre = tl.where(mask_kn, tl.sigmoid(raw_pre * a_pre[None, :] + b_pre[None, :]), 0.0)
    post = tl.where(mask_kn, 2.0 * tl.sigmoid(raw_post * a_post[None, :] + b_post[None, :]), 0.0)

    tl.store(PRE + rows[:, None] * KN + kn[None, :], pre, mask=mask_kn)
    tl.store(POST + rows[:, None] * KN + kn[None, :], post, mask=mask_kn)

    # dots[a, b] = sum_n pre[a, n] * post[b, n] in registers (handles K_GRP=1,2,3,4!)
    pre_3d = tl.reshape(pre, (ROWS, K_P2, N))
    post_3d = tl.reshape(post, (ROWS, K_P2, N))
    dots_3d = tl.sum(pre_3d[:, :, None, :] * post_3d[:, None, :, :], axis=3)
    kk = tl.arange(0, K_P2 * K_P2)
    a_kk = kk // K_P2
    b_kk = kk % K_P2
    kk_live = (a_kk < K_GRP) & (b_kk < K_GRP)
    out_kk = a_kk * K_GRP + b_kk
    tl.store(
        DOTS + rows[:, None] * (K_GRP * K_GRP) + out_kk[None, :],
        tl.reshape(dots_3d, (ROWS, K_P2 * K_P2)),
        mask=live[:, None] & kk_live[None, :],
    )


@triton.jit
def _simplehc_read_base_norm0_fwd_kernel(
    STREAMS, PRE, NH0, RSTD0, B1, B2, B3,
    M, EPS, N: tl.constexpr, K_GRP: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Single-pass read of streams: computes RMSNorm(base_0) and raw base_1..base_{K-1}."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M
    cols = tl.arange(0, BD)
    mask = live[:, None] & (cols < D)[None, :]

    # Load pre weights for a=0..K_GRP-1
    b0 = tl.zeros((ROWS, BD), dtype=tl.float32)
    if K_GRP >= 2:
        b1 = tl.zeros((ROWS, BD), dtype=tl.float32)
    if K_GRP >= 3:
        b2 = tl.zeros((ROWS, BD), dtype=tl.float32)
    if K_GRP >= 4:
        b3 = tl.zeros((ROWS, BD), dtype=tl.float32)

    for j in tl.static_range(N):
        sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        p0 = tl.load(PRE + rows * (K_GRP * N) + 0 * N + j, mask=live, other=0.0)[:, None]
        b0 += p0 * sj
        if K_GRP >= 2:
            p1 = tl.load(PRE + rows * (K_GRP * N) + 1 * N + j, mask=live, other=0.0)[:, None]
            b1 += p1 * sj
        if K_GRP >= 3:
            p2 = tl.load(PRE + rows * (K_GRP * N) + 2 * N + j, mask=live, other=0.0)[:, None]
            b2 += p2 * sj
        if K_GRP >= 4:
            p3 = tl.load(PRE + rows * (K_GRP * N) + 3 * N + j, mask=live, other=0.0)[:, None]
            b3 += p3 * sj

    # RMSNorm(b0) in registers (zero unnormalized base_0 HBM!)
    b0_bf = b0.to(tl.bfloat16).to(tl.float32)
    ssq = tl.sum(b0_bf * b0_bf, axis=1)
    rstd0 = tl.rsqrt(ssq * (1.0 / D) + EPS)
    nh0 = (b0_bf * rstd0[:, None]).to(tl.bfloat16)
    tl.store(NH0 + rows[:, None] * D + cols[None, :], nh0, mask=mask)
    tl.store(RSTD0 + rows, rstd0, mask=live)

    if K_GRP >= 2:
        tl.store(B1 + rows[:, None] * D + cols[None, :], b1.to(tl.bfloat16), mask=mask)
    if K_GRP >= 3:
        tl.store(B2 + rows[:, None] * D + cols[None, :], b2.to(tl.bfloat16), mask=mask)
    if K_GRP >= 4:
        tl.store(B3 + rows[:, None] * D + cols[None, :], b3.to(tl.bfloat16), mask=mask)




@triton.jit
def _simplehc_read_base_norm0_bcast_fwd_kernel(
    X, PRE, NH0, RSTD0, B1, B2, B3,
    M, EPS, N: tl.constexpr, K_GRP: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Group-0 broadcast read_base_norm0: reads X (50MB) instead of streams (201MB)."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M
    cols = tl.arange(0, BD)
    mask = live[:, None] & (cols < D)[None, :]

    x = tl.load(X + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    p0 = tl.zeros((ROWS,), dtype=tl.float32)
    for j in tl.static_range(N):
        p0 += tl.load(PRE + rows * (K_GRP * N) + 0 * N + j, mask=live, other=0.0)
    b0_bf = (p0[:, None] * x).to(tl.bfloat16).to(tl.float32)
    ssq = tl.sum(b0_bf * b0_bf, axis=1)
    rstd0 = tl.rsqrt(ssq * (1.0 / D) + EPS)
    tl.store(NH0 + rows[:, None] * D + cols[None, :], (b0_bf * rstd0[:, None]).to(tl.bfloat16), mask=mask)
    tl.store(RSTD0 + rows, rstd0, mask=live)

    if K_GRP >= 2:
        p1 = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p1 += tl.load(PRE + rows * (K_GRP * N) + 1 * N + j, mask=live, other=0.0)
        tl.store(B1 + rows[:, None] * D + cols[None, :], (p1[:, None] * x).to(tl.bfloat16), mask=mask)
    if K_GRP >= 3:
        p2 = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p2 += tl.load(PRE + rows * (K_GRP * N) + 2 * N + j, mask=live, other=0.0)
        tl.store(B2 + rows[:, None] * D + cols[None, :], (p2[:, None] * x).to(tl.bfloat16), mask=mask)
    if K_GRP >= 4:
        p3 = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p3 += tl.load(PRE + rows * (K_GRP * N) + 3 * N + j, mask=live, other=0.0)
        tl.store(B3 + rows[:, None] * D + cols[None, :], (p3[:, None] * x).to(tl.bfloat16), mask=mask)


@triton.jit
def _simplehc_group_write_bcast_fwd_kernel(
    X, POST, O0, O1, O2, O3, Y,
    M, N: tl.constexpr, K_GRP: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Group-0 broadcast group_write_fwd: reads X (50MB) ONCE instead of streams (201MB)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]

    x = tl.load(X + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    if K_GRP >= 2:
        o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    if K_GRP >= 3:
        o2 = tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    if K_GRP >= 4:
        o3 = tl.load(O3 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    for j in tl.static_range(N):
        acc = x + tl.load(POST + rows * (K_GRP * N) + 0 * N + j, mask=live, other=0.0)[:, None] * o0
        if K_GRP >= 2:
            acc += tl.load(POST + rows * (K_GRP * N) + 1 * N + j, mask=live, other=0.0)[:, None] * o1
        if K_GRP >= 3:
            acc += tl.load(POST + rows * (K_GRP * N) + 2 * N + j, mask=live, other=0.0)[:, None] * o2
        if K_GRP >= 4:
            acc += tl.load(POST + rows * (K_GRP * N) + 3 * N + j, mask=live, other=0.0)[:, None] * o3
        tl.store(Y + (rows[:, None] * N + j) * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _simplehc_bwd_k1_bcast_kernel(
    X, G_STREAMS, GN0, NH0, RSTD0, DB1, DB2, DB3, O0, O1, O2, PRE, DX, DPRE, DDOTS,
    M, N: tl.constexpr, K_GRP: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr, COMPUTE_DDOTS: tl.constexpr = False,
):
    """Group-0 broadcast K1: reads X (50MB), writes DX (50MB) directly (eliminates 201MB d_streams + reduce_kernel!)."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    dot_gn = tl.zeros((ROWS,), dtype=tl.float32)
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        gn = tl.load(GN0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        nh = tl.load(NH0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        dot_gn += tl.sum(gn * nh, axis=1)
    dot_gn = (dot_gn * (1.0 / D))[:, None]
    rstd0 = tl.load(RSTD0 + rows, mask=live, other=0.0)[:, None]

    p0_sum = tl.zeros((ROWS,), dtype=tl.float32)
    for j in tl.static_range(N):
        p0_sum += tl.load(PRE + rows * (K_GRP * N) + 0 * N + j, mask=live, other=0.0)
    dp0 = tl.zeros((ROWS,), dtype=tl.float32)
    if K_GRP >= 2:
        p1_sum = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p1_sum += tl.load(PRE + rows * (K_GRP * N) + 1 * N + j, mask=live, other=0.0)
        dp1 = tl.zeros((ROWS,), dtype=tl.float32)
    if K_GRP >= 3:
        p2_sum = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p2_sum += tl.load(PRE + rows * (K_GRP * N) + 2 * N + j, mask=live, other=0.0)
        dp2 = tl.zeros((ROWS,), dtype=tl.float32)
    if K_GRP >= 4:
        p3_sum = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p3_sum += tl.load(PRE + rows * (K_GRP * N) + 3 * N + j, mask=live, other=0.0)
        dp3 = tl.zeros((ROWS,), dtype=tl.float32)

    if COMPUTE_DDOTS and K_GRP == 4:
        dd10 = tl.zeros((ROWS,), dtype=tl.float32)
        dd20 = tl.zeros((ROWS,), dtype=tl.float32); dd21 = tl.zeros((ROWS,), dtype=tl.float32)
        dd30 = tl.zeros((ROWS,), dtype=tl.float32); dd31 = tl.zeros((ROWS,), dtype=tl.float32); dd32 = tl.zeros((ROWS,), dtype=tl.float32)
    elif COMPUTE_DDOTS and K_GRP == 2:
        dd10 = tl.zeros((ROWS,), dtype=tl.float32)

    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        x = tl.load(X + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        gn = tl.load(GN0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        nh = tl.load(NH0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        gh0 = rstd0 * (gn - nh * dot_gn)

        dx = tl.zeros((ROWS, BD), dtype=tl.float32)
        for j in tl.static_range(N):
            dx += tl.load(G_STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

        dp0 += tl.sum(gh0 * x, axis=1)
        dx += p0_sum[:, None] * gh0
        if K_GRP >= 2:
            db1 = tl.load(DB1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dp1 += tl.sum(db1 * x, axis=1)
            dx += p1_sum[:, None] * db1
        if K_GRP >= 3:
            db2 = tl.load(DB2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dp2 += tl.sum(db2 * x, axis=1)
            dx += p2_sum[:, None] * db2
        if K_GRP >= 4:
            db3 = tl.load(DB3 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dp3 += tl.sum(db3 * x, axis=1)
            dx += p3_sum[:, None] * db3

        if COMPUTE_DDOTS and K_GRP == 4:
            o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dd10 += tl.sum(db1 * o0, axis=1); dd20 += tl.sum(db2 * o0, axis=1); dd30 += tl.sum(db3 * o0, axis=1)
            o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dd21 += tl.sum(db2 * o1, axis=1); dd31 += tl.sum(db3 * o1, axis=1)
            o2 = tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dd32 += tl.sum(db3 * o2, axis=1)
        elif COMPUTE_DDOTS and K_GRP == 2:
            o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dd10 += tl.sum(db1 * o0, axis=1)

        tl.store(DX + rows[:, None] * D + cols[None, :], dx.to(tl.bfloat16), mask=mask)

    if COMPUTE_DDOTS and K_GRP == 4:
        tl.store(DDOTS + rows * 16 + 4, dd10, mask=live)
        tl.store(DDOTS + rows * 16 + 8, dd20, mask=live); tl.store(DDOTS + rows * 16 + 9, dd21, mask=live)
        tl.store(DDOTS + rows * 16 + 12, dd30, mask=live); tl.store(DDOTS + rows * 16 + 13, dd31, mask=live); tl.store(DDOTS + rows * 16 + 14, dd32, mask=live)
    elif COMPUTE_DDOTS and K_GRP == 2:
        tl.store(DDOTS + rows * 4 + 2, dd10, mask=live)

    for j in tl.static_range(N):
        tl.store(DPRE + rows * (K_GRP * N) + 0 * N + j, dp0, mask=live)
        if K_GRP >= 2:
            tl.store(DPRE + rows * (K_GRP * N) + 1 * N + j, dp1, mask=live)
        if K_GRP >= 3:
            tl.store(DPRE + rows * (K_GRP * N) + 2 * N + j, dp2, mask=live)
        if K_GRP >= 4:
            tl.store(DPRE + rows * (K_GRP * N) + 3 * N + j, dp3, mask=live)


@triton.jit
def _simplehc_corr_norm_fwd_kernel(
    BASE, DOTS, O0, O1, O2, NH, RSTD,
    M, EPS, K_GRP: tl.constexpr, A_IDX: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fused Eq. 4 scalar correction + RMSNorm for sublayer A_IDX (1, 2, or 3)."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M
    cols = tl.arange(0, BD)
    mask = live[:, None] & (cols < D)[None, :]

    h = tl.load(BASE + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    if A_IDX >= 1:
        d0 = tl.load(DOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 0, mask=live, other=0.0)[:, None]
        o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        h += d0 * o0
    if A_IDX >= 2:
        d1 = tl.load(DOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 1, mask=live, other=0.0)[:, None]
        o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        h += d1 * o1
    if A_IDX >= 3:
        d2 = tl.load(DOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 2, mask=live, other=0.0)[:, None]
        o2 = tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        h += d2 * o2

    h_bf = h.to(tl.bfloat16).to(tl.float32)
    ssq = tl.sum(h_bf * h_bf, axis=1)
    rstd = tl.rsqrt(ssq * (1.0 / D) + EPS)
    nh = (h_bf * rstd[:, None]).to(tl.bfloat16)
    tl.store(NH + rows[:, None] * D + cols[None, :], nh, mask=mask)
    tl.store(RSTD + rows, rstd, mask=live)


@triton.jit
def _simplehc_corr_norm_bwd_kernel(
    GNORM, NH, RSTD, DOTS, O0, O1, O2,
    DBASE, DO0, DO1, DO2, DDOTS,
    M, K_GRP: tl.constexpr, A_IDX: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fused backward for Eq. 4 correction + RMSNorm."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M
    cols = tl.arange(0, BD)
    mask = live[:, None] & (cols < D)[None, :]

    gn = tl.load(GNORM + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    nh = tl.load(NH + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    rstd = tl.load(RSTD + rows, mask=live, other=0.0)[:, None]
    dot_gn = (tl.sum(gn * nh, axis=1) * (1.0 / D))[:, None]
    gh = rstd * (gn - nh * dot_gn)

    tl.store(DBASE + rows[:, None] * D + cols[None, :], gh.to(tl.bfloat16), mask=mask)

    if A_IDX >= 1:
        d0 = tl.load(DOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 0, mask=live, other=0.0)[:, None]
        o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        tl.store(DO0 + rows[:, None] * D + cols[None, :], (d0 * gh).to(tl.bfloat16), mask=mask)
        tl.store(DDOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 0, tl.sum(gh * o0, axis=1), mask=live)
    if A_IDX >= 2:
        d1 = tl.load(DOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 1, mask=live, other=0.0)[:, None]
        o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        tl.store(DO1 + rows[:, None] * D + cols[None, :], (d1 * gh).to(tl.bfloat16), mask=mask)
        tl.store(DDOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 1, tl.sum(gh * o1, axis=1), mask=live)
    if A_IDX >= 3:
        d2 = tl.load(DOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 2, mask=live, other=0.0)[:, None]
        o2 = tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        tl.store(DO2 + rows[:, None] * D + cols[None, :], (d2 * gh).to(tl.bfloat16), mask=mask)
        tl.store(DDOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 2, tl.sum(gh * o2, axis=1), mask=live)


@triton.jit
def _simplehc_corr_norm_bwd_db_only_kernel(
    GNORM, NH, RSTD, O0, O1, O2, DBASE, DDOTS,
    M, K_GRP: tl.constexpr, A_IDX: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr, COMPUTE_DDOTS: tl.constexpr,
):
    """Deferred-do CorrNorm backward: computes d_base (and optionally d_dots) without allocating per-edge d_out."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M
    cols = tl.arange(0, BD)
    mask = live[:, None] & (cols < D)[None, :]

    gn = tl.load(GNORM + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    nh = tl.load(NH + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    rstd = tl.load(RSTD + rows, mask=live, other=0.0)[:, None]
    dot_gn = (tl.sum(gn * nh, axis=1) * (1.0 / D))[:, None]
    gh = rstd * (gn - nh * dot_gn)
    tl.store(DBASE + rows[:, None] * D + cols[None, :], gh.to(tl.bfloat16), mask=mask)

    if COMPUTE_DDOTS:
        if A_IDX >= 1:
            o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            tl.store(DDOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 0, tl.sum(gh * o0, axis=1), mask=live)
        if A_IDX >= 2:
            o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            tl.store(DDOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 1, tl.sum(gh * o1, axis=1), mask=live)
        if A_IDX >= 3:
            o2 = tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            tl.store(DDOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 2, tl.sum(gh * o2, axis=1), mask=live)


@triton.jit
def _simplehc_corr_norm_bwd_fused_do_kernel(
    GNORM, NH, RSTD, DOTS, O0, O1, O2,
    DBASE, DO_PREV, DB_NEXT1, DB_NEXT2, DDOTS,
    M, K_GRP: tl.constexpr, A_IDX: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr, COMPUTE_DDOTS: tl.constexpr,
):
    """Fused linear-chain CorrNorm backward: computes d_base and updates do_{a-1} in-place in 1 pass."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M
    cols = tl.arange(0, BD)
    mask = live[:, None] & (cols < D)[None, :]

    gn = tl.load(GNORM + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    nh = tl.load(NH + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    rstd = tl.load(RSTD + rows, mask=live, other=0.0)[:, None]
    dot_gn = (tl.sum(gn * nh, axis=1) * (1.0 / D))[:, None]
    gh = rstd * (gn - nh * dot_gn)
    tl.store(DBASE + rows[:, None] * D + cols[None, :], gh.to(tl.bfloat16), mask=mask)

    if COMPUTE_DDOTS:
        if A_IDX >= 1:
            o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            tl.store(DDOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 0, tl.sum(gh * o0, axis=1), mask=live)
        if A_IDX >= 2:
            o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            tl.store(DDOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 1, tl.sum(gh * o1, axis=1), mask=live)
        if A_IDX >= 3:
            o2 = tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            tl.store(DDOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 2, tl.sum(gh * o2, axis=1), mask=live)

    PREV: tl.constexpr = A_IDX - 1
    do_cur = tl.load(DO_PREV + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    d_self = tl.load(DOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + PREV, mask=live, other=0.0)[:, None]
    do_cur += d_self * gh
    if A_IDX + 1 < K_GRP:
        d_n1 = tl.load(DOTS + rows * (K_GRP * K_GRP) + (A_IDX + 1) * K_GRP + PREV, mask=live, other=0.0)[:, None]
        db_n1 = tl.load(DB_NEXT1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        do_cur += d_n1 * db_n1
    if A_IDX + 2 < K_GRP:
        d_n2 = tl.load(DOTS + rows * (K_GRP * K_GRP) + (A_IDX + 2) * K_GRP + PREV, mask=live, other=0.0)[:, None]
        db_n2 = tl.load(DB_NEXT2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        do_cur += d_n2 * db_n2
    tl.store(DO_PREV + rows[:, None] * D + cols[None, :], do_cur.to(tl.bfloat16), mask=mask)


@triton.jit
def _simplehc_add_deferred_do_kernel(
    GRAD, OUT, DOTS, DB0, DB1, DB2,
    M, D: tl.constexpr, K_GRP: tl.constexpr, J_IDX: tl.constexpr,
    N_TERMS: tl.constexpr, A0: tl.constexpr, A1: tl.constexpr, A2: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Single-pass fused hook kernel: OUT = GRAD + sum_{k=0..N_TERMS-1} dots[A_k, J_IDX] * DB_k."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]

    acc = tl.load(GRAD + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if N_TERMS >= 1:
        c0 = tl.load(DOTS + rows * (K_GRP * K_GRP) + A0 * K_GRP + J_IDX, mask=live, other=0.0)[:, None]
        b0 = tl.load(DB0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        acc += c0 * b0
    if N_TERMS >= 2:
        c1 = tl.load(DOTS + rows * (K_GRP * K_GRP) + A1 * K_GRP + J_IDX, mask=live, other=0.0)[:, None]
        b1 = tl.load(DB1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        acc += c1 * b1
    if N_TERMS >= 3:
        c2 = tl.load(DOTS + rows * (K_GRP * K_GRP) + A2 * K_GRP + J_IDX, mask=live, other=0.0)[:, None]
        b2 = tl.load(DB2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        acc += c2 * b2
    tl.store(OUT + rows[:, None] * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _simplehc_group_write_fwd_kernel(
    STREAMS, POST, O0, O1, O2, O3, Y,
    M, N: tl.constexpr, K_GRP: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fused Eq. 5 group write-back: Y[m, n, d] = streams[m, n, d] + sum_k post[m, k, n] * o_k[m, d]."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]

    o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if K_GRP >= 2:
        o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if K_GRP >= 3:
        o2 = tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if K_GRP >= 4:
        o3 = tl.load(O3 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    for j in tl.static_range(N):
        acc = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        p0 = tl.load(POST + rows * (K_GRP * N) + 0 * N + j, mask=live, other=0.0)[:, None]
        acc += p0 * o0
        if K_GRP >= 2:
            p1 = tl.load(POST + rows * (K_GRP * N) + 1 * N + j, mask=live, other=0.0)[:, None]
            acc += p1 * o1
        if K_GRP >= 3:
            p2 = tl.load(POST + rows * (K_GRP * N) + 2 * N + j, mask=live, other=0.0)[:, None]
            acc += p2 * o2
        if K_GRP >= 4:
            p3 = tl.load(POST + rows * (K_GRP * N) + 3 * N + j, mask=live, other=0.0)[:, None]
            acc += p3 * o3
        tl.store(Y + (rows[:, None] * N + j) * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _simplehc_group_write_bwd_kernel(
    G, POST, O0, O1, O2, O3, DO0, DO1, DO2, DO3, DPOST,
    M, N: tl.constexpr, K_GRP: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fused Eq. 5 group write backward: computes d_o_0..K-1 and d_post in 1 pass over G."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    # Accumulate d_post[k, j] across D tiles
    if N == 4 and K_GRP == 4:
        po00 = tl.load(POST + rows * 16 + 0, mask=live, other=0.0)[:, None]
        po01 = tl.load(POST + rows * 16 + 1, mask=live, other=0.0)[:, None]
        po02 = tl.load(POST + rows * 16 + 2, mask=live, other=0.0)[:, None]
        po03 = tl.load(POST + rows * 16 + 3, mask=live, other=0.0)[:, None]
        po10 = tl.load(POST + rows * 16 + 4, mask=live, other=0.0)[:, None]
        po11 = tl.load(POST + rows * 16 + 5, mask=live, other=0.0)[:, None]
        po12 = tl.load(POST + rows * 16 + 6, mask=live, other=0.0)[:, None]
        po13 = tl.load(POST + rows * 16 + 7, mask=live, other=0.0)[:, None]
        po20 = tl.load(POST + rows * 16 + 8, mask=live, other=0.0)[:, None]
        po21 = tl.load(POST + rows * 16 + 9, mask=live, other=0.0)[:, None]
        po22 = tl.load(POST + rows * 16 + 10, mask=live, other=0.0)[:, None]
        po23 = tl.load(POST + rows * 16 + 11, mask=live, other=0.0)[:, None]
        po30 = tl.load(POST + rows * 16 + 12, mask=live, other=0.0)[:, None]
        po31 = tl.load(POST + rows * 16 + 13, mask=live, other=0.0)[:, None]
        po32 = tl.load(POST + rows * 16 + 14, mask=live, other=0.0)[:, None]
        po33 = tl.load(POST + rows * 16 + 15, mask=live, other=0.0)[:, None]

        dp00 = tl.zeros((ROWS,), dtype=tl.float32); dp01 = tl.zeros((ROWS,), dtype=tl.float32)
        dp02 = tl.zeros((ROWS,), dtype=tl.float32); dp03 = tl.zeros((ROWS,), dtype=tl.float32)
        dp10 = tl.zeros((ROWS,), dtype=tl.float32); dp11 = tl.zeros((ROWS,), dtype=tl.float32)
        dp12 = tl.zeros((ROWS,), dtype=tl.float32); dp13 = tl.zeros((ROWS,), dtype=tl.float32)
        dp20 = tl.zeros((ROWS,), dtype=tl.float32); dp21 = tl.zeros((ROWS,), dtype=tl.float32)
        dp22 = tl.zeros((ROWS,), dtype=tl.float32); dp23 = tl.zeros((ROWS,), dtype=tl.float32)
        dp30 = tl.zeros((ROWS,), dtype=tl.float32); dp31 = tl.zeros((ROWS,), dtype=tl.float32)
        dp32 = tl.zeros((ROWS,), dtype=tl.float32); dp33 = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            o2 = tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            o3 = tl.load(O3 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

            g0 = tl.load(G + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dp00 += tl.sum(g0 * o0, axis=1); dp10 += tl.sum(g0 * o1, axis=1)
            dp20 += tl.sum(g0 * o2, axis=1); dp30 += tl.sum(g0 * o3, axis=1)
            do0 = po00 * g0; do1 = po10 * g0; do2 = po20 * g0; do3 = po30 * g0

            g1 = tl.load(G + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dp01 += tl.sum(g1 * o0, axis=1); dp11 += tl.sum(g1 * o1, axis=1)
            dp21 += tl.sum(g1 * o2, axis=1); dp31 += tl.sum(g1 * o3, axis=1)
            do0 += po01 * g1; do1 += po11 * g1; do2 += po21 * g1; do3 += po31 * g1

            g2 = tl.load(G + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dp02 += tl.sum(g2 * o0, axis=1); dp12 += tl.sum(g2 * o1, axis=1)
            dp22 += tl.sum(g2 * o2, axis=1); dp32 += tl.sum(g2 * o3, axis=1)
            do0 += po02 * g2; do1 += po12 * g2; do2 += po22 * g2; do3 += po32 * g2

            g3 = tl.load(G + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dp03 += tl.sum(g3 * o0, axis=1); dp13 += tl.sum(g3 * o1, axis=1)
            dp23 += tl.sum(g3 * o2, axis=1); dp33 += tl.sum(g3 * o3, axis=1)
            do0 += po03 * g3; do1 += po13 * g3; do2 += po23 * g3; do3 += po33 * g3

            tl.store(DO0 + rows[:, None] * D + cols[None, :], do0.to(tl.bfloat16), mask=mask)
            tl.store(DO1 + rows[:, None] * D + cols[None, :], do1.to(tl.bfloat16), mask=mask)
            tl.store(DO2 + rows[:, None] * D + cols[None, :], do2.to(tl.bfloat16), mask=mask)
            tl.store(DO3 + rows[:, None] * D + cols[None, :], do3.to(tl.bfloat16), mask=mask)

        tl.store(DPOST + rows * 16 + 0, dp00, mask=live); tl.store(DPOST + rows * 16 + 1, dp01, mask=live)
        tl.store(DPOST + rows * 16 + 2, dp02, mask=live); tl.store(DPOST + rows * 16 + 3, dp03, mask=live)
        tl.store(DPOST + rows * 16 + 4, dp10, mask=live); tl.store(DPOST + rows * 16 + 5, dp11, mask=live)
        tl.store(DPOST + rows * 16 + 6, dp12, mask=live); tl.store(DPOST + rows * 16 + 7, dp13, mask=live)
        tl.store(DPOST + rows * 16 + 8, dp20, mask=live); tl.store(DPOST + rows * 16 + 9, dp21, mask=live)
        tl.store(DPOST + rows * 16 + 10, dp22, mask=live); tl.store(DPOST + rows * 16 + 11, dp23, mask=live)
        tl.store(DPOST + rows * 16 + 12, dp30, mask=live); tl.store(DPOST + rows * 16 + 13, dp31, mask=live)
        tl.store(DPOST + rows * 16 + 14, dp32, mask=live); tl.store(DPOST + rows * 16 + 15, dp33, mask=live)
    elif N == 4 and K_GRP == 2:
        dp00 = tl.zeros((ROWS,), dtype=tl.float32); dp01 = tl.zeros((ROWS,), dtype=tl.float32)
        dp02 = tl.zeros((ROWS,), dtype=tl.float32); dp03 = tl.zeros((ROWS,), dtype=tl.float32)
        dp10 = tl.zeros((ROWS,), dtype=tl.float32); dp11 = tl.zeros((ROWS,), dtype=tl.float32)
        dp12 = tl.zeros((ROWS,), dtype=tl.float32); dp13 = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            g0 = tl.load(G + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dp00 += tl.sum(g0 * o0, axis=1); dp10 += tl.sum(g0 * o1, axis=1)
            do0 = tl.load(POST + rows * 8 + 0, mask=live, other=0.0)[:, None] * g0
            do1 = tl.load(POST + rows * 8 + 4, mask=live, other=0.0)[:, None] * g0
            g1 = tl.load(G + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dp01 += tl.sum(g1 * o0, axis=1); dp11 += tl.sum(g1 * o1, axis=1)
            do0 += tl.load(POST + rows * 8 + 1, mask=live, other=0.0)[:, None] * g1
            do1 += tl.load(POST + rows * 8 + 5, mask=live, other=0.0)[:, None] * g1
            g2 = tl.load(G + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dp02 += tl.sum(g2 * o0, axis=1); dp12 += tl.sum(g2 * o1, axis=1)
            do0 += tl.load(POST + rows * 8 + 2, mask=live, other=0.0)[:, None] * g2
            do1 += tl.load(POST + rows * 8 + 6, mask=live, other=0.0)[:, None] * g2
            g3 = tl.load(G + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dp03 += tl.sum(g3 * o0, axis=1); dp13 += tl.sum(g3 * o1, axis=1)
            do0 += tl.load(POST + rows * 8 + 3, mask=live, other=0.0)[:, None] * g3
            do1 += tl.load(POST + rows * 8 + 7, mask=live, other=0.0)[:, None] * g3
            tl.store(DO0 + rows[:, None] * D + cols[None, :], do0.to(tl.bfloat16), mask=mask)
            tl.store(DO1 + rows[:, None] * D + cols[None, :], do1.to(tl.bfloat16), mask=mask)
        tl.store(DPOST + rows * 8 + 0, dp00, mask=live); tl.store(DPOST + rows * 8 + 1, dp01, mask=live)
        tl.store(DPOST + rows * 8 + 2, dp02, mask=live); tl.store(DPOST + rows * 8 + 3, dp03, mask=live)
        tl.store(DPOST + rows * 8 + 4, dp10, mask=live); tl.store(DPOST + rows * 8 + 5, dp11, mask=live)
        tl.store(DPOST + rows * 8 + 6, dp12, mask=live); tl.store(DPOST + rows * 8 + 7, dp13, mask=live)
    else:
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            do0 = tl.zeros((ROWS, BD), dtype=tl.float32)
            if K_GRP >= 2:
                o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                do1 = tl.zeros((ROWS, BD), dtype=tl.float32)
            if K_GRP >= 3:
                o2 = tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                do2 = tl.zeros((ROWS, BD), dtype=tl.float32)
            if K_GRP >= 4:
                o3 = tl.load(O3 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                do3 = tl.zeros((ROWS, BD), dtype=tl.float32)

            for j in tl.static_range(N):
                gj = tl.load(G + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                do0 += tl.load(POST + rows * (K_GRP * N) + 0 * N + j, mask=live, other=0.0)[:, None] * gj
                tl.atomic_add(DPOST + rows * (K_GRP * N) + 0 * N + j, tl.sum(gj * o0, axis=1), mask=live)
                if K_GRP >= 2:
                    do1 += tl.load(POST + rows * (K_GRP * N) + 1 * N + j, mask=live, other=0.0)[:, None] * gj
                    tl.atomic_add(DPOST + rows * (K_GRP * N) + 1 * N + j, tl.sum(gj * o1, axis=1), mask=live)
                if K_GRP >= 3:
                    do2 += tl.load(POST + rows * (K_GRP * N) + 2 * N + j, mask=live, other=0.0)[:, None] * gj
                    tl.atomic_add(DPOST + rows * (K_GRP * N) + 2 * N + j, tl.sum(gj * o2, axis=1), mask=live)
                if K_GRP >= 4:
                    do3 += tl.load(POST + rows * (K_GRP * N) + 3 * N + j, mask=live, other=0.0)[:, None] * gj
                    tl.atomic_add(DPOST + rows * (K_GRP * N) + 3 * N + j, tl.sum(gj * o3, axis=1), mask=live)

            tl.store(DO0 + rows[:, None] * D + cols[None, :], do0.to(tl.bfloat16), mask=mask)
            if K_GRP >= 2:
                tl.store(DO1 + rows[:, None] * D + cols[None, :], do1.to(tl.bfloat16), mask=mask)
            if K_GRP >= 3:
                tl.store(DO2 + rows[:, None] * D + cols[None, :], do2.to(tl.bfloat16), mask=mask)
            if K_GRP >= 4:
                tl.store(DO3 + rows[:, None] * D + cols[None, :], do3.to(tl.bfloat16), mask=mask)


@triton.jit
def _simplehc_group_write_sum_fwd_kernel(
    STREAMS, POST, O0, O1, O2, O3, Y_SUM,
    M, N: tl.constexpr, K_GRP: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Final-group fused write + sum(dim=2): returns BF16 [B, T, D]."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]

    acc = tl.zeros((ROWS, BD), dtype=tl.float32)
    for j in tl.static_range(N):
        acc += tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    p0_sum = tl.zeros((ROWS,), dtype=tl.float32)
    for j in tl.static_range(N):
        p0_sum += tl.load(POST + rows * (K_GRP * N) + 0 * N + j, mask=live, other=0.0)
    acc += p0_sum[:, None] * tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    if K_GRP >= 2:
        p1_sum = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p1_sum += tl.load(POST + rows * (K_GRP * N) + 1 * N + j, mask=live, other=0.0)
        acc += p1_sum[:, None] * tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if K_GRP >= 3:
        p2_sum = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p2_sum += tl.load(POST + rows * (K_GRP * N) + 2 * N + j, mask=live, other=0.0)
        acc += p2_sum[:, None] * tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if K_GRP >= 4:
        p3_sum = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p3_sum += tl.load(POST + rows * (K_GRP * N) + 3 * N + j, mask=live, other=0.0)
        acc += p3_sum[:, None] * tl.load(O3 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    tl.store(Y_SUM + rows[:, None] * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _simplehc_group_write_sum_bwd_kernel(
    GSUM, POST, O0, O1, O2, O3, DO0, DO1, DO2, DO3, DPOST,
    M, N: tl.constexpr, K_GRP: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fused backward for final-group write_sum."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    p0_sum = tl.zeros((ROWS,), dtype=tl.float32)
    for j in tl.static_range(N):
        p0_sum += tl.load(POST + rows * (K_GRP * N) + 0 * N + j, mask=live, other=0.0)
    dot0 = tl.zeros((ROWS,), dtype=tl.float32)
    if K_GRP >= 2:
        p1_sum = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p1_sum += tl.load(POST + rows * (K_GRP * N) + 1 * N + j, mask=live, other=0.0)
        dot1 = tl.zeros((ROWS,), dtype=tl.float32)
    if K_GRP >= 3:
        p2_sum = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p2_sum += tl.load(POST + rows * (K_GRP * N) + 2 * N + j, mask=live, other=0.0)
        dot2 = tl.zeros((ROWS,), dtype=tl.float32)
    if K_GRP >= 4:
        p3_sum = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p3_sum += tl.load(POST + rows * (K_GRP * N) + 3 * N + j, mask=live, other=0.0)
        dot3 = tl.zeros((ROWS,), dtype=tl.float32)

    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        gs = tl.load(GSUM + rows[:, None] * D + cols[None, :], mask=mask, other=0.0)
        gs_f = gs.to(tl.float32)
        tl.store(DO0 + rows[:, None] * D + cols[None, :], (gs_f * p0_sum[:, None]).to(tl.bfloat16), mask=mask)
        dot0 += tl.sum(gs_f * tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32), axis=1)
        if K_GRP >= 2:
            tl.store(DO1 + rows[:, None] * D + cols[None, :], (gs_f * p1_sum[:, None]).to(tl.bfloat16), mask=mask)
            dot1 += tl.sum(gs_f * tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32), axis=1)
        if K_GRP >= 3:
            tl.store(DO2 + rows[:, None] * D + cols[None, :], (gs_f * p2_sum[:, None]).to(tl.bfloat16), mask=mask)
            dot2 += tl.sum(gs_f * tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32), axis=1)
        if K_GRP >= 4:
            tl.store(DO3 + rows[:, None] * D + cols[None, :], (gs_f * p3_sum[:, None]).to(tl.bfloat16), mask=mask)
            dot3 += tl.sum(gs_f * tl.load(O3 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32), axis=1)

    for j in tl.static_range(N):
        tl.store(DPOST + rows * (K_GRP * N) + 0 * N + j, dot0, mask=live)
        if K_GRP >= 2:
            tl.store(DPOST + rows * (K_GRP * N) + 1 * N + j, dot1, mask=live)
        if K_GRP >= 3:
            tl.store(DPOST + rows * (K_GRP * N) + 2 * N + j, dot2, mask=live)
        if K_GRP >= 4:
            tl.store(DPOST + rows * (K_GRP * N) + 3 * N + j, dot3, mask=live)


@triton.jit
def _simplehc_bwd_k1_rmsnorm0_dpre_dstreams_kernel(
    STREAMS, G_STREAMS, GN0, NH0, RSTD0, DB1, DB2, DB3, O0, O1, O2, PRE, D_STREAMS, DPRE, DDOTS,
    M, N: tl.constexpr, K_GRP: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr, GS_BCAST: tl.constexpr = False, COMPUTE_DDOTS: tl.constexpr = False,
):
    """Fused K1 (ZERO tl.dot, ZERO gh0 HBM): RMSNorm0 bwd + d_pre + d_streams = g_streams + pre^T @ d_base."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    dot_gn = tl.zeros((ROWS,), dtype=tl.float32)
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        gn = tl.load(GN0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        nh = tl.load(NH0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        dot_gn += tl.sum(gn * nh, axis=1)
    dot_gn = (dot_gn * (1.0 / D))[:, None]
    rstd0 = tl.load(RSTD0 + rows, mask=live, other=0.0)[:, None]

    if N == 4 and K_GRP == 4:
        pr00 = tl.load(PRE + rows * 16 + 0, mask=live, other=0.0)[:, None]
        pr01 = tl.load(PRE + rows * 16 + 1, mask=live, other=0.0)[:, None]
        pr02 = tl.load(PRE + rows * 16 + 2, mask=live, other=0.0)[:, None]
        pr03 = tl.load(PRE + rows * 16 + 3, mask=live, other=0.0)[:, None]
        pr10 = tl.load(PRE + rows * 16 + 4, mask=live, other=0.0)[:, None]
        pr11 = tl.load(PRE + rows * 16 + 5, mask=live, other=0.0)[:, None]
        pr12 = tl.load(PRE + rows * 16 + 6, mask=live, other=0.0)[:, None]
        pr13 = tl.load(PRE + rows * 16 + 7, mask=live, other=0.0)[:, None]
        pr20 = tl.load(PRE + rows * 16 + 8, mask=live, other=0.0)[:, None]
        pr21 = tl.load(PRE + rows * 16 + 9, mask=live, other=0.0)[:, None]
        pr22 = tl.load(PRE + rows * 16 + 10, mask=live, other=0.0)[:, None]
        pr23 = tl.load(PRE + rows * 16 + 11, mask=live, other=0.0)[:, None]
        pr30 = tl.load(PRE + rows * 16 + 12, mask=live, other=0.0)[:, None]
        pr31 = tl.load(PRE + rows * 16 + 13, mask=live, other=0.0)[:, None]
        pr32 = tl.load(PRE + rows * 16 + 14, mask=live, other=0.0)[:, None]
        pr33 = tl.load(PRE + rows * 16 + 15, mask=live, other=0.0)[:, None]

        p00 = tl.zeros((ROWS,), dtype=tl.float32); p01 = tl.zeros((ROWS,), dtype=tl.float32)
        p02 = tl.zeros((ROWS,), dtype=tl.float32); p03 = tl.zeros((ROWS,), dtype=tl.float32)
        p10 = tl.zeros((ROWS,), dtype=tl.float32); p11 = tl.zeros((ROWS,), dtype=tl.float32)
        p12 = tl.zeros((ROWS,), dtype=tl.float32); p13 = tl.zeros((ROWS,), dtype=tl.float32)
        p20 = tl.zeros((ROWS,), dtype=tl.float32); p21 = tl.zeros((ROWS,), dtype=tl.float32)
        p22 = tl.zeros((ROWS,), dtype=tl.float32); p23 = tl.zeros((ROWS,), dtype=tl.float32)
        p30 = tl.zeros((ROWS,), dtype=tl.float32); p31 = tl.zeros((ROWS,), dtype=tl.float32)
        p32 = tl.zeros((ROWS,), dtype=tl.float32); p33 = tl.zeros((ROWS,), dtype=tl.float32)
        if COMPUTE_DDOTS:
            dd10 = tl.zeros((ROWS,), dtype=tl.float32)
            dd20 = tl.zeros((ROWS,), dtype=tl.float32); dd21 = tl.zeros((ROWS,), dtype=tl.float32)
            dd30 = tl.zeros((ROWS,), dtype=tl.float32); dd31 = tl.zeros((ROWS,), dtype=tl.float32); dd32 = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            gn = tl.load(GN0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            nh = tl.load(NH0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            gh0 = rstd0 * (gn - nh * dot_gn)

            db1 = tl.load(DB1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            db2 = tl.load(DB2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            db3 = tl.load(DB3 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if COMPUTE_DDOTS:
                o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                dd10 += tl.sum(db1 * o0, axis=1); dd20 += tl.sum(db2 * o0, axis=1); dd30 += tl.sum(db3 * o0, axis=1)
                o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                dd21 += tl.sum(db2 * o1, axis=1); dd31 += tl.sum(db3 * o1, axis=1)
                o2 = tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                dd32 += tl.sum(db3 * o2, axis=1)
            s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p00 += tl.sum(gh0 * s0, axis=1); p10 += tl.sum(db1 * s0, axis=1)
            p20 += tl.sum(db2 * s0, axis=1); p30 += tl.sum(db3 * s0, axis=1)
            gs_shared = tl.load(G_STREAMS + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) if GS_BCAST else tl.load(G_STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            ds0 = gs_shared + pr00 * gh0 + pr10 * db1 + pr20 * db2 + pr30 * db3
            tl.store(D_STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], ds0.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

            s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p01 += tl.sum(gh0 * s1, axis=1); p11 += tl.sum(db1 * s1, axis=1)
            p21 += tl.sum(db2 * s1, axis=1); p31 += tl.sum(db3 * s1, axis=1)
            ds1 = (gs_shared if GS_BCAST else tl.load(G_STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)) + pr01 * gh0 + pr11 * db1 + pr21 * db2 + pr31 * db3
            tl.store(D_STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], ds1.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

            s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p02 += tl.sum(gh0 * s2, axis=1); p12 += tl.sum(db1 * s2, axis=1)
            p22 += tl.sum(db2 * s2, axis=1); p32 += tl.sum(db3 * s2, axis=1)
            ds2 = (gs_shared if GS_BCAST else tl.load(G_STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)) + pr02 * gh0 + pr12 * db1 + pr22 * db2 + pr32 * db3
            tl.store(D_STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], ds2.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

            s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p03 += tl.sum(gh0 * s3, axis=1); p13 += tl.sum(db1 * s3, axis=1)
            p23 += tl.sum(db2 * s3, axis=1); p33 += tl.sum(db3 * s3, axis=1)
            ds3 = (gs_shared if GS_BCAST else tl.load(G_STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)) + pr03 * gh0 + pr13 * db1 + pr23 * db2 + pr33 * db3
            tl.store(D_STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], ds3.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

        tl.store(DPRE + rows * 16 + 0, p00, mask=live); tl.store(DPRE + rows * 16 + 1, p01, mask=live)
        tl.store(DPRE + rows * 16 + 2, p02, mask=live); tl.store(DPRE + rows * 16 + 3, p03, mask=live)
        tl.store(DPRE + rows * 16 + 4, p10, mask=live); tl.store(DPRE + rows * 16 + 5, p11, mask=live)
        tl.store(DPRE + rows * 16 + 6, p12, mask=live); tl.store(DPRE + rows * 16 + 7, p13, mask=live)
        tl.store(DPRE + rows * 16 + 8, p20, mask=live); tl.store(DPRE + rows * 16 + 9, p21, mask=live)
        tl.store(DPRE + rows * 16 + 10, p22, mask=live); tl.store(DPRE + rows * 16 + 11, p23, mask=live)
        tl.store(DPRE + rows * 16 + 12, p30, mask=live); tl.store(DPRE + rows * 16 + 13, p31, mask=live)
        tl.store(DPRE + rows * 16 + 14, p32, mask=live); tl.store(DPRE + rows * 16 + 15, p33, mask=live)
        if COMPUTE_DDOTS:
            tl.store(DDOTS + rows * 16 + 4, dd10, mask=live)
            tl.store(DDOTS + rows * 16 + 8, dd20, mask=live); tl.store(DDOTS + rows * 16 + 9, dd21, mask=live)
            tl.store(DDOTS + rows * 16 + 12, dd30, mask=live); tl.store(DDOTS + rows * 16 + 13, dd31, mask=live); tl.store(DDOTS + rows * 16 + 14, dd32, mask=live)
    elif N == 4 and K_GRP == 2:
        pr00 = tl.load(PRE + rows * 8 + 0, mask=live, other=0.0)[:, None]
        pr01 = tl.load(PRE + rows * 8 + 1, mask=live, other=0.0)[:, None]
        pr02 = tl.load(PRE + rows * 8 + 2, mask=live, other=0.0)[:, None]
        pr03 = tl.load(PRE + rows * 8 + 3, mask=live, other=0.0)[:, None]
        pr10 = tl.load(PRE + rows * 8 + 4, mask=live, other=0.0)[:, None]
        pr11 = tl.load(PRE + rows * 8 + 5, mask=live, other=0.0)[:, None]
        pr12 = tl.load(PRE + rows * 8 + 6, mask=live, other=0.0)[:, None]
        pr13 = tl.load(PRE + rows * 8 + 7, mask=live, other=0.0)[:, None]
        p00 = tl.zeros((ROWS,), dtype=tl.float32); p01 = tl.zeros((ROWS,), dtype=tl.float32)
        p02 = tl.zeros((ROWS,), dtype=tl.float32); p03 = tl.zeros((ROWS,), dtype=tl.float32)
        p10 = tl.zeros((ROWS,), dtype=tl.float32); p11 = tl.zeros((ROWS,), dtype=tl.float32)
        p12 = tl.zeros((ROWS,), dtype=tl.float32); p13 = tl.zeros((ROWS,), dtype=tl.float32)
        if COMPUTE_DDOTS:
            dd10 = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            gn = tl.load(GN0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            nh = tl.load(NH0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            gh0 = rstd0 * (gn - nh * dot_gn)
            db1 = tl.load(DB1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if COMPUTE_DDOTS:
                o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                dd10 += tl.sum(db1 * o0, axis=1)
            if GS_BCAST:
                gs_shared = tl.load(G_STREAMS + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

            s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p00 += tl.sum(gh0 * s0, axis=1); p10 += tl.sum(db1 * s0, axis=1)
            ds0 = (gs_shared if GS_BCAST else tl.load(G_STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)) + pr00 * gh0 + pr10 * db1
            tl.store(D_STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], ds0.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

            s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p01 += tl.sum(gh0 * s1, axis=1); p11 += tl.sum(db1 * s1, axis=1)
            ds1 = (gs_shared if GS_BCAST else tl.load(G_STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)) + pr01 * gh0 + pr11 * db1
            tl.store(D_STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], ds1.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

            s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p02 += tl.sum(gh0 * s2, axis=1); p12 += tl.sum(db1 * s2, axis=1)
            ds2 = (gs_shared if GS_BCAST else tl.load(G_STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)) + pr02 * gh0 + pr12 * db1
            tl.store(D_STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], ds2.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

            s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p03 += tl.sum(gh0 * s3, axis=1); p13 += tl.sum(db1 * s3, axis=1)
            ds3 = (gs_shared if GS_BCAST else tl.load(G_STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)) + pr03 * gh0 + pr13 * db1
            tl.store(D_STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], ds3.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

        tl.store(DPRE + rows * 8 + 0, p00, mask=live); tl.store(DPRE + rows * 8 + 1, p01, mask=live)
        tl.store(DPRE + rows * 8 + 2, p02, mask=live); tl.store(DPRE + rows * 8 + 3, p03, mask=live)
        tl.store(DPRE + rows * 8 + 4, p10, mask=live); tl.store(DPRE + rows * 8 + 5, p11, mask=live)
        tl.store(DPRE + rows * 8 + 6, p12, mask=live); tl.store(DPRE + rows * 8 + 7, p13, mask=live)
        if COMPUTE_DDOTS:
            tl.store(DDOTS + rows * 4 + 2, dd10, mask=live)
    else:
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            gn = tl.load(GN0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            nh = tl.load(NH0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            gh0 = rstd0 * (gn - nh * dot_gn)
            if K_GRP >= 2:
                db1 = tl.load(DB1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            if K_GRP >= 3:
                db2 = tl.load(DB2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            if K_GRP >= 4:
                db3 = tl.load(DB3 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            for j in tl.static_range(N):
                sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                dsj = tl.load(G_STREAMS + (rows[:, None] * D if GS_BCAST else (rows[:, None] * N + j) * D) + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                tl.atomic_add(DPRE + rows * (K_GRP * N) + 0 * N + j, tl.sum(gh0 * sj, axis=1), mask=live)
                dsj += tl.load(PRE + rows * (K_GRP * N) + 0 * N + j, mask=live, other=0.0)[:, None] * gh0
                if K_GRP >= 2:
                    tl.atomic_add(DPRE + rows * (K_GRP * N) + 1 * N + j, tl.sum(db1 * sj, axis=1), mask=live)
                    dsj += tl.load(PRE + rows * (K_GRP * N) + 1 * N + j, mask=live, other=0.0)[:, None] * db1
                if K_GRP >= 3:
                    tl.atomic_add(DPRE + rows * (K_GRP * N) + 2 * N + j, tl.sum(db2 * sj, axis=1), mask=live)
                    dsj += tl.load(PRE + rows * (K_GRP * N) + 2 * N + j, mask=live, other=0.0)[:, None] * db2
                if K_GRP >= 4:
                    tl.atomic_add(DPRE + rows * (K_GRP * N) + 3 * N + j, tl.sum(db3 * sj, axis=1), mask=live)
                    dsj += tl.load(PRE + rows * (K_GRP * N) + 3 * N + j, mask=live, other=0.0)[:, None] * db3
                tl.store(D_STREAMS + (rows[:, None] * N + j) * D + cols[None, :], dsj.to(tl.bfloat16), mask=mask)


@triton.jit
def _simplehc_gating_bwd_kernel(
    RAW, RSTD, ALPHA, PRE, POST, DPRE, DPOST, DDOTS,
    G_SCALED, COEFF, DALPHA, DBIAS,
    M, INV_K, N: tl.constexpr, K_GRP: tl.constexpr, ROWS: tl.constexpr,
):
    """Fused gating + dots backward: produces g_scaled, coeff, d_alpha, d_bias in 1 pass."""
    C: tl.constexpr = 2 * K_GRP * N
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    r = tl.load(RSTD + rows, mask=live, other=0.0)
    dot_gy = tl.zeros((ROWS,), dtype=tl.float32)

    for a in tl.static_range(K_GRP):
        a_pre = tl.load(ALPHA + a).to(tl.float32)
        a_post = tl.load(ALPHA + K_GRP + a).to(tl.float32)
        acc_da_pre = 0.0
        acc_da_post = 0.0
        for j in tl.static_range(N):
            off_aj = rows * (K_GRP * N) + a * N + j
            dp = tl.load(DPRE + off_aj, mask=live, other=0.0)
            dq = tl.load(DPOST + off_aj, mask=live, other=0.0)
            # Add d_dots contributions: dots[a, b] = sum_j pre[a, j] * post[b, j]
            for b in tl.static_range(a):
                dd = tl.load(DDOTS + rows * (K_GRP * K_GRP) + a * K_GRP + b, mask=live, other=0.0)
                q_bj = tl.load(POST + rows * (K_GRP * N) + b * N + j, mask=live, other=0.0)
                dp += dd * q_bj
            for a2 in tl.static_range(a + 1, K_GRP):
                dd = tl.load(DDOTS + rows * (K_GRP * K_GRP) + a2 * K_GRP + a, mask=live, other=0.0)
                p_a2j = tl.load(PRE + rows * (K_GRP * N) + a2 * N + j, mask=live, other=0.0)
                dq += dd * p_a2j

            p_aj = tl.load(PRE + off_aj, mask=live, other=0.0)
            q_aj = tl.load(POST + off_aj, mask=live, other=0.0) * 0.5
            dup = tl.where(live, dp * p_aj * (1.0 - p_aj), 0.0)
            duq = tl.where(live, (dq * 2.0) * q_aj * (1.0 - q_aj), 0.0)

            lp = tl.load(RAW + rows * C + (a * N + j), mask=live, other=0.0).to(tl.float32) * r
            lq = tl.load(RAW + rows * C + (K_GRP * N + a * N + j), mask=live, other=0.0).to(tl.float32) * r

            dl_p = dup * a_pre
            dl_q = duq * a_post
            tl.store(G_SCALED + rows * C + (a * N + j), (dl_p * r).to(tl.bfloat16), mask=live)
            tl.store(G_SCALED + rows * C + (K_GRP * N + a * N + j), (dl_q * r).to(tl.bfloat16), mask=live)

            dot_gy += dl_p * lp + dl_q * lq
            tl.atomic_add(DBIAS + a * N + j, tl.sum(dup))
            tl.atomic_add(DBIAS + K_GRP * N + a * N + j, tl.sum(duq))
            acc_da_pre += tl.sum(dup * lp)
            acc_da_post += tl.sum(duq * lq)

        tl.atomic_add(DALPHA + a, acc_da_pre)
        tl.atomic_add(DALPHA + K_GRP + a, acc_da_post)

    tl.store(COEFF + rows, (r * r * INV_K) * dot_gy, mask=live)



@triton.jit
def _simplehc_gating_bwd_fast_n4k4_kernel(
    RAW, RSTD, ALPHA, PRE, POST, DPRE, DPOST, DDOTS,
    G_SCALED, COEFF, DALPHA, DBIAS,
    M, INV_K, ROWS: tl.constexpr,
):
    """Fast specialized gating_bwd for N=4, K_GRP=4: coalesced (ROWS, 4) loads, no 4D broadcast, vectorized atomics."""
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    j = tl.arange(0, 4)
    m4 = live[:, None]

    r = tl.load(RSTD + rows, mask=live, other=0.0)[:, None]
    p0 = tl.load(PRE + rows[:, None] * 16 + (0 + j)[None, :], mask=m4, other=0.0)
    p1 = tl.load(PRE + rows[:, None] * 16 + (4 + j)[None, :], mask=m4, other=0.0)
    p2 = tl.load(PRE + rows[:, None] * 16 + (8 + j)[None, :], mask=m4, other=0.0)
    p3 = tl.load(PRE + rows[:, None] * 16 + (12 + j)[None, :], mask=m4, other=0.0)

    q0 = tl.load(POST + rows[:, None] * 16 + (0 + j)[None, :], mask=m4, other=0.0)
    q1 = tl.load(POST + rows[:, None] * 16 + (4 + j)[None, :], mask=m4, other=0.0)
    q2 = tl.load(POST + rows[:, None] * 16 + (8 + j)[None, :], mask=m4, other=0.0)
    q3 = tl.load(POST + rows[:, None] * 16 + (12 + j)[None, :], mask=m4, other=0.0)

    dp0 = tl.load(DPRE + rows[:, None] * 16 + (0 + j)[None, :], mask=m4, other=0.0)
    dp1 = tl.load(DPRE + rows[:, None] * 16 + (4 + j)[None, :], mask=m4, other=0.0)
    dp2 = tl.load(DPRE + rows[:, None] * 16 + (8 + j)[None, :], mask=m4, other=0.0)
    dp3 = tl.load(DPRE + rows[:, None] * 16 + (12 + j)[None, :], mask=m4, other=0.0)

    dq0 = tl.load(DPOST + rows[:, None] * 16 + (0 + j)[None, :], mask=m4, other=0.0)
    dq1 = tl.load(DPOST + rows[:, None] * 16 + (4 + j)[None, :], mask=m4, other=0.0)
    dq2 = tl.load(DPOST + rows[:, None] * 16 + (8 + j)[None, :], mask=m4, other=0.0)
    dq3 = tl.load(DPOST + rows[:, None] * 16 + (12 + j)[None, :], mask=m4, other=0.0)

    dd10 = tl.load(DDOTS + rows * 16 + 4, mask=live, other=0.0)[:, None]
    dd20 = tl.load(DDOTS + rows * 16 + 8, mask=live, other=0.0)[:, None]
    dd21 = tl.load(DDOTS + rows * 16 + 9, mask=live, other=0.0)[:, None]
    dd30 = tl.load(DDOTS + rows * 16 + 12, mask=live, other=0.0)[:, None]
    dd31 = tl.load(DDOTS + rows * 16 + 13, mask=live, other=0.0)[:, None]
    dd32 = tl.load(DDOTS + rows * 16 + 14, mask=live, other=0.0)[:, None]

    dp1 += dd10 * q0
    dp2 += dd20 * q0 + dd21 * q1
    dp3 += dd30 * q0 + dd31 * q1 + dd32 * q2
    dq0 += dd10 * p1 + dd20 * p2 + dd30 * p3
    dq1 += dd21 * p2 + dd31 * p3
    dq2 += dd32 * p3

    dup0 = tl.where(m4, dp0 * p0 * (1.0 - p0), 0.0)
    dup1 = tl.where(m4, dp1 * p1 * (1.0 - p1), 0.0)
    dup2 = tl.where(m4, dp2 * p2 * (1.0 - p2), 0.0)
    dup3 = tl.where(m4, dp3 * p3 * (1.0 - p3), 0.0)

    qh0 = q0 * 0.5; qh1 = q1 * 0.5; qh2 = q2 * 0.5; qh3 = q3 * 0.5
    duq0 = tl.where(m4, (dq0 * 2.0) * qh0 * (1.0 - qh0), 0.0)
    duq1 = tl.where(m4, (dq1 * 2.0) * qh1 * (1.0 - qh1), 0.0)
    duq2 = tl.where(m4, (dq2 * 2.0) * qh2 * (1.0 - qh2), 0.0)
    duq3 = tl.where(m4, (dq3 * 2.0) * qh3 * (1.0 - qh3), 0.0)

    lp0 = tl.load(RAW + rows[:, None] * 32 + (0 + j)[None, :], mask=m4, other=0.0).to(tl.float32) * r
    lp1 = tl.load(RAW + rows[:, None] * 32 + (4 + j)[None, :], mask=m4, other=0.0).to(tl.float32) * r
    lp2 = tl.load(RAW + rows[:, None] * 32 + (8 + j)[None, :], mask=m4, other=0.0).to(tl.float32) * r
    lp3 = tl.load(RAW + rows[:, None] * 32 + (12 + j)[None, :], mask=m4, other=0.0).to(tl.float32) * r
    lq0 = tl.load(RAW + rows[:, None] * 32 + (16 + j)[None, :], mask=m4, other=0.0).to(tl.float32) * r
    lq1 = tl.load(RAW + rows[:, None] * 32 + (20 + j)[None, :], mask=m4, other=0.0).to(tl.float32) * r
    lq2 = tl.load(RAW + rows[:, None] * 32 + (24 + j)[None, :], mask=m4, other=0.0).to(tl.float32) * r
    lq3 = tl.load(RAW + rows[:, None] * 32 + (28 + j)[None, :], mask=m4, other=0.0).to(tl.float32) * r

    ap0 = tl.load(ALPHA + 0).to(tl.float32); ap1 = tl.load(ALPHA + 1).to(tl.float32)
    ap2 = tl.load(ALPHA + 2).to(tl.float32); ap3 = tl.load(ALPHA + 3).to(tl.float32)
    aq0 = tl.load(ALPHA + 4).to(tl.float32); aq1 = tl.load(ALPHA + 5).to(tl.float32)
    aq2 = tl.load(ALPHA + 6).to(tl.float32); aq3 = tl.load(ALPHA + 7).to(tl.float32)

    dlp0 = dup0 * ap0; dlp1 = dup1 * ap1; dlp2 = dup2 * ap2; dlp3 = dup3 * ap3
    dlq0 = duq0 * aq0; dlq1 = duq1 * aq1; dlq2 = duq2 * aq2; dlq3 = duq3 * aq3

    tl.store(G_SCALED + rows[:, None] * 32 + (0 + j)[None, :], (dlp0 * r).to(tl.bfloat16), mask=m4)
    tl.store(G_SCALED + rows[:, None] * 32 + (4 + j)[None, :], (dlp1 * r).to(tl.bfloat16), mask=m4)
    tl.store(G_SCALED + rows[:, None] * 32 + (8 + j)[None, :], (dlp2 * r).to(tl.bfloat16), mask=m4)
    tl.store(G_SCALED + rows[:, None] * 32 + (12 + j)[None, :], (dlp3 * r).to(tl.bfloat16), mask=m4)
    tl.store(G_SCALED + rows[:, None] * 32 + (16 + j)[None, :], (dlq0 * r).to(tl.bfloat16), mask=m4)
    tl.store(G_SCALED + rows[:, None] * 32 + (20 + j)[None, :], (dlq1 * r).to(tl.bfloat16), mask=m4)
    tl.store(G_SCALED + rows[:, None] * 32 + (24 + j)[None, :], (dlq2 * r).to(tl.bfloat16), mask=m4)
    tl.store(G_SCALED + rows[:, None] * 32 + (28 + j)[None, :], (dlq3 * r).to(tl.bfloat16), mask=m4)

    dot_gy = tl.sum(
        dlp0 * lp0 + dlp1 * lp1 + dlp2 * lp2 + dlp3 * lp3 +
        dlq0 * lq0 + dlq1 * lq1 + dlq2 * lq2 + dlq3 * lq3,
        axis=1,
    )
    r1d = tl.reshape(r, (ROWS,))
    tl.store(COEFF + rows, (r1d * r1d * INV_K) * dot_gy, mask=live)

    tl.atomic_add(DBIAS + 0 + j, tl.sum(dup0, axis=0))
    tl.atomic_add(DBIAS + 4 + j, tl.sum(dup1, axis=0))
    tl.atomic_add(DBIAS + 8 + j, tl.sum(dup2, axis=0))
    tl.atomic_add(DBIAS + 12 + j, tl.sum(dup3, axis=0))
    tl.atomic_add(DBIAS + 16 + j, tl.sum(duq0, axis=0))
    tl.atomic_add(DBIAS + 20 + j, tl.sum(duq1, axis=0))
    tl.atomic_add(DBIAS + 24 + j, tl.sum(duq2, axis=0))
    tl.atomic_add(DBIAS + 28 + j, tl.sum(duq3, axis=0))
    tl.atomic_add(DALPHA + 0, tl.sum(dup0 * lp0))
    tl.atomic_add(DALPHA + 1, tl.sum(dup1 * lp1))
    tl.atomic_add(DALPHA + 2, tl.sum(dup2 * lp2))
    tl.atomic_add(DALPHA + 3, tl.sum(dup3 * lp3))
    tl.atomic_add(DALPHA + 4, tl.sum(duq0 * lq0))
    tl.atomic_add(DALPHA + 5, tl.sum(duq1 * lq1))
    tl.atomic_add(DALPHA + 6, tl.sum(duq2 * lq2))
    tl.atomic_add(DALPHA + 7, tl.sum(duq3 * lq3))


@triton.jit
def _simplehc_gw_normproj_gating_fwd_kernel(
    STREAMS, POST_PREV, O0, O1, O2, O3, PROJ_NEXT_BF16, ALPHA_NEXT, BIAS_NEXT,
    OUT_STREAMS, RAW_NEXT, RSTD_NEXT, PRE_NEXT, POST_NEXT, DOTS_NEXT,
    M, EPS, D: tl.constexpr, K_NEXT: tl.constexpr,
    BM: tl.constexpr, BD: tl.constexpr, IS_BCAST: tl.constexpr = False,
):
    """Single-pass fused group_write_fwd(g-1, N=4, K=4) + norm_proj_fwd(g) + gating_fwd(g) for K_NEXT in (2, 4)."""
    KN_NEXT: tl.constexpr = K_NEXT * 4
    C_NEXT: tl.constexpr = 2 * KN_NEXT
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BM + tl.arange(0, BM)
    live = rows < M
    rc = tl.arange(0, C_NEXT)

    q00 = tl.load(POST_PREV + rows * 16 + 0, mask=live, other=0.0)[:, None]
    q01 = tl.load(POST_PREV + rows * 16 + 1, mask=live, other=0.0)[:, None]
    q02 = tl.load(POST_PREV + rows * 16 + 2, mask=live, other=0.0)[:, None]
    q03 = tl.load(POST_PREV + rows * 16 + 3, mask=live, other=0.0)[:, None]
    q10 = tl.load(POST_PREV + rows * 16 + 4, mask=live, other=0.0)[:, None]
    q11 = tl.load(POST_PREV + rows * 16 + 5, mask=live, other=0.0)[:, None]
    q12 = tl.load(POST_PREV + rows * 16 + 6, mask=live, other=0.0)[:, None]
    q13 = tl.load(POST_PREV + rows * 16 + 7, mask=live, other=0.0)[:, None]
    q20 = tl.load(POST_PREV + rows * 16 + 8, mask=live, other=0.0)[:, None]
    q21 = tl.load(POST_PREV + rows * 16 + 9, mask=live, other=0.0)[:, None]
    q22 = tl.load(POST_PREV + rows * 16 + 10, mask=live, other=0.0)[:, None]
    q23 = tl.load(POST_PREV + rows * 16 + 11, mask=live, other=0.0)[:, None]
    q30 = tl.load(POST_PREV + rows * 16 + 12, mask=live, other=0.0)[:, None]
    q31 = tl.load(POST_PREV + rows * 16 + 13, mask=live, other=0.0)[:, None]
    q32 = tl.load(POST_PREV + rows * 16 + 14, mask=live, other=0.0)[:, None]
    q33 = tl.load(POST_PREV + rows * 16 + 15, mask=live, other=0.0)[:, None]

    ssq = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, C_NEXT), dtype=tl.float32)

    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask_d = cols < D
        mask = live[:, None] & mask_d[None, :]

        if IS_BCAST:
            x_tile = tl.load(STREAMS + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        o2 = tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        o3 = tl.load(O3 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

        for j in range(4):
            q0 = tl.where(j == 0, q00, tl.where(j == 1, q01, tl.where(j == 2, q02, q03)))
            q1 = tl.where(j == 0, q10, tl.where(j == 1, q11, tl.where(j == 2, q12, q13)))
            q2 = tl.where(j == 0, q20, tl.where(j == 1, q21, tl.where(j == 2, q22, q23)))
            q3 = tl.where(j == 0, q30, tl.where(j == 1, q31, tl.where(j == 2, q32, q33)))
            sj = x_tile if IS_BCAST else tl.load(STREAMS + (rows[:, None] * 4 + j) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            yj = (sj + q0 * o0 + q1 * o1 + q2 * o2 + q3 * o3).to(tl.bfloat16)
            tl.store(OUT_STREAMS + (rows[:, None] * 4 + j) * D + cols[None, :], yj, mask=mask, cache_modifier=".cs")
            yjf = yj.to(tl.float32)
            ssq += tl.sum(yjf * yjf, axis=1)
            wj = tl.load(PROJ_NEXT_BF16 + (j * D + cols)[:, None] * C_NEXT + rc[None, :], mask=mask_d[:, None], other=0.0)
            acc = tl.dot(yj, wj, acc=acc, out_dtype=tl.float32)

    rstd = tl.rsqrt(ssq * (1.0 / (4 * D)) + EPS)
    tl.store(RSTD_NEXT + rows, rstd, mask=live)
    raw_bf = acc.to(tl.bfloat16)
    tl.store(RAW_NEXT + rows[:, None] * C_NEXT + rc[None, :], raw_bf, mask=live[:, None])

    # Split the accumulator in registers. A global reload from RAW_NEXT could
    # race the other warps writing it with a different layout.
    raw_pre, raw_post = tl.split(tl.permute(tl.reshape(raw_bf, (BM, 2, KN_NEXT)), (0, 2, 1)))
    raw_pre = raw_pre.to(tl.float32) * rstd[:, None]
    raw_post = raw_post.to(tl.float32) * rstd[:, None]
    kn = tl.arange(0, KN_NEXT)
    k_idx = kn // 4
    a_pre = tl.load(ALPHA_NEXT + k_idx).to(tl.float32)
    a_post = tl.load(ALPHA_NEXT + K_NEXT + k_idx).to(tl.float32)
    b_pre = tl.load(BIAS_NEXT + kn).to(tl.float32)
    b_post = tl.load(BIAS_NEXT + KN_NEXT + kn).to(tl.float32)
    pre = tl.where(live[:, None], tl.sigmoid(raw_pre * a_pre[None, :] + b_pre[None, :]), 0.0)
    post_n = tl.where(live[:, None], 2.0 * tl.sigmoid(raw_post * a_post[None, :] + b_post[None, :]), 0.0)
    tl.store(PRE_NEXT + rows[:, None] * KN_NEXT + kn[None, :], pre, mask=live[:, None])
    tl.store(POST_NEXT + rows[:, None] * KN_NEXT + kn[None, :], post_n, mask=live[:, None])

    pre_3d = tl.reshape(pre, (BM, K_NEXT, 4))
    post_3d = tl.reshape(post_n, (BM, K_NEXT, 4))
    dots_3d = tl.sum(pre_3d[:, :, None, :] * post_3d[:, None, :, :], axis=3)
    kk = tl.arange(0, K_NEXT * K_NEXT)
    tl.store(DOTS_NEXT + rows[:, None] * (K_NEXT * K_NEXT) + kk[None, :], tl.reshape(dots_3d, (BM, K_NEXT * K_NEXT)), mask=live[:, None])


def _make_deferred_do_hook(dots: torch.Tensor, size: int, j_idx: int, slot: list):
    """Return an autograd tensor hook for sublayer output o_{j_idx}.

    `slot` is `[write_ran: bool, write_do: Tensor | None, deferred_dbs: dict[int, Tensor], fused_inplace: bool]`.
    The hook closure never references `o_{j_idx}` or the group hub, guaranteeing zero
    Python reference cycles and instant tensor deallocation after backward.
    """
    def _hook(grad: torch.Tensor) -> torch.Tensor:
        write_do = slot[1]
        deferred = slot[2]
        fused_inplace = slot[3]
        if fused_inplace:
            slot[0] = False
            slot[1] = None
            slot[3] = False
            deferred.clear()
            if grad is not write_do:
                raise RuntimeError(
                    "SimpleHC linear-chain fast path detected an external gradient branch "
                    "(e.g., an auxiliary loss on a sublayer output). Use "
                    "apply_simplehc_groups_prenormed(..., linear=False) for branching graphs."
                )
            return grad
        if not deferred:
            slot[0] = False
            slot[1] = None
            slot[3] = False
            return grad
        items = sorted(deferred.items())
        deferred.clear()
        slot[0] = False
        slot[1] = None

        n_terms = len(items)
        a0, db0 = items[0]
        a1, db1 = items[1] if n_terms >= 2 else (a0, db0)
        a2, db2 = items[2] if n_terms >= 3 else (a0, db0)

        g_c = grad if grad.is_contiguous() else grad.contiguous()
        if grad is write_do and grad.is_contiguous() and not grad.requires_grad:
            out = grad
        else:
            out = torch.empty_like(g_c)
        b, t, d = g_c.shape
        m = b * t
        rows, bd, warps = (2, 512, 8) if d >= 512 else (4, (256 if d >= 256 else 128), 4)
        _simplehc_add_deferred_do_kernel[(triton.cdiv(m, rows), triton.cdiv(d, bd))](
            g_c, out, dots, db0, db1, db2, m,
            D=d, K_GRP=size, J_IDX=j_idx, N_TERMS=n_terms, A0=a0, A1=a1, A2=a2,
            ROWS=rows, BD=bd, num_warps=warps,
        )
        return out

    return _hook


class _SimpleHCGroupHub:
    """Per-forward-invocation backward coordinator for one SimpleHC group."""

    __slots__ = (
        "size",
        "n",
        "dots",
        "can_defer_ddots",
        "linear_chain",
        "out_ids",
        "k1_outs",
        "can_defer_do",
        "slots",
        "deferred_ddots_rows",
    )

    def __init__(self, size: int, n: int, dots: torch.Tensor, *, can_defer_ddots: bool, linear_chain: bool = False):
        self.size = size
        self.n = n
        self.dots = dots.detach()
        self.can_defer_ddots = can_defer_ddots
        self.linear_chain = linear_chain
        self.out_ids: dict[int, int] = {}
        self.k1_outs: dict[int, torch.Tensor] = {}
        self.can_defer_do: list[bool] = [False] * size
        self.slots: list[list] = [[False, None, {}, False] for _ in range(size)]
        self.deferred_ddots_rows: set[int] = set()

    def register_output(self, j: int, out: torch.Tensor) -> None:
        if j >= self.size - 1:
            return
        oid = id(out)
        prev_id = self.out_ids.get(j)
        if prev_id is None:
            self.out_ids[j] = oid
            self.k1_outs[j] = out.detach()
            if out.requires_grad and out.is_leaf:
                self.can_defer_ddots = False
            elif torch.is_grad_enabled() and out.requires_grad:
                out.register_hook(_make_deferred_do_hook(self.dots, self.size, j, self.slots[j]))
                self.can_defer_do[j] = True
        elif prev_id != oid:
            self.can_defer_do[j] = False
            self.can_defer_ddots = False

    def verify_write_outputs(self, outputs) -> None:
        for j in range(min(len(outputs), self.size - 1)):
            prev_id = self.out_ids.get(j)
            if prev_id is not None and prev_id != id(outputs[j]):
                self.can_defer_do[j] = False
                self.can_defer_ddots = False

    def record_write_grads(self, d_outs, needs_out_grads) -> None:
        for j in range(min(len(d_outs), self.size - 1)):
            if self.can_defer_do[j] and needs_out_grads[j]:
                slot = self.slots[j]
                slot[0] = True
                slot[1] = d_outs[j]
                slot[2].clear()
                slot[3] = False


def _k1_o_tensor(hub: _SimpleHCGroupHub | None, j: int, fallback: torch.Tensor) -> torch.Tensor:
    if hub is None:
        return fallback
    t = hub.k1_outs.get(j)
    if t is None:
        return fallback
    return t if t.is_contiguous() else t.contiguous()


class FastSimpleHCPrepare(torch.autograd.Function):
    """Fused SimpleHC group prepare: RMSNorm+proj + gating+dots + read_base + RMSNorm(base_0)."""

    @staticmethod
    def forward(ctx, streams, projection, alpha, bias, size, hub_box):
        is_3d = streams.ndim == 3
        is_bcast = is_3d or (not streams.requires_grad and streams.stride(2) == 0)
        if is_bcast:
            if is_3d:
                x = streams if streams.is_contiguous() else streams.contiguous()
                b, t, d = x.shape
                n = projection.shape[0] // d
            else:
                b, t, n, d = streams.shape
                x_slice = streams[:, :, 0, :]
                x = x_slice if x_slice.is_contiguous() else x_slice.contiguous()
            m = b * t
            c = projection.shape[1]
            proj_sum = projection.view(n, d, c).sum(dim=0).contiguous()
            x2d = x.view(m, d)
            rstd = torch.empty(m, device=x.device, dtype=torch.float32)
            bc = max(16, triton.next_power_of_2(c))
            if m >= 64:
                raw = torch.empty((m, c), device=x.device, dtype=torch.float32)
                _norm_proj_fwd_1pass_kernel[(triton.cdiv(m, 64), 1)](
                    x2d, proj_sum, raw, rstd, m, _F32_EPS,
                    K=d, C=c, BM=64, BK=128, BC=bc, num_warps=8, num_stages=3,
                )
            else:
                bk = 2048 if d >= 2048 else (1024 if d >= 1024 else 256)
                _rstd_only_kernel[(triton.cdiv(m, 4),)](x2d, rstd, m, _F32_EPS, K=d, ROWS=4, BK=bk)
                raw = torch.mm(x2d, proj_sum if proj_sum.dtype == torch.bfloat16 else proj_sum.to(torch.bfloat16))

            pre = torch.empty((b, t, size, n), device=x.device, dtype=torch.float32)
            post = torch.empty((b, t, size, n), device=x.device, dtype=torch.float32)
            dots = torch.empty((b, t, size, size), device=x.device, dtype=torch.float32)
            rows_g = 16
            _simplehc_gating_fwd_kernel[(triton.cdiv(m, rows_g), 1)](
                raw, rstd, alpha, bias, pre, post, dots, m,
                N=n, K_GRP=size, K_P2=triton.next_power_of_2(size), ROWS=rows_g, num_warps=2,
            )

            nh0 = torch.empty((b, t, d), device=x.device, dtype=torch.bfloat16)
            rstd0 = torch.empty(m, device=x.device, dtype=torch.float32)
            b1 = torch.empty((b, t, d), device=x.device, dtype=torch.bfloat16) if size >= 2 else nh0
            b2 = torch.empty((b, t, d), device=x.device, dtype=torch.bfloat16) if size >= 3 else nh0
            b3 = torch.empty((b, t, d), device=x.device, dtype=torch.bfloat16) if size >= 4 else nh0
            bd_rb = triton.next_power_of_2(d)
            rows_rb = 1 if bd_rb >= 1024 else 4
            warps_rb = 4
            _simplehc_read_base_norm0_bcast_fwd_kernel[(triton.cdiv(m, rows_rb), 1)](
                x, pre, nh0, rstd0, b1, b2, b3, m, _F32_EPS,
                N=n, K_GRP=size, D=d, ROWS=rows_rb, BD=bd_rb, num_warps=warps_rb,
            )

            hub = _SimpleHCGroupHub(size, n, dots, can_defer_ddots=(size in (2, 4)))
            hub_box[0] = hub
            ctx.size = size
            ctx.n = n
            ctx.is_bcast = True
            ctx.hub = hub
            ctx.alpha_shape = alpha.shape
            ctx.bias_shape = bias.shape
            ctx.proj_dtype = projection.dtype
            ctx.alpha_dtype = alpha.dtype
            ctx.bias_dtype = bias.dtype
            ctx.save_for_backward(x, proj_sum, alpha, raw, rstd, pre, post, nh0, rstd0)
            streams_view = x[:, :, None, :].expand(b, t, n, d)
            bases_rest = tuple([b1, b2, b3][: size - 1])
            return (streams_view, post, dots, nh0, *bases_rest)

        streams = streams if streams.is_contiguous() else streams.contiguous()
        b, t, n, d = streams.shape
        m = b * t
        k_tot = n * d
        c = projection.shape[1]
        x2d = streams.view(m, k_tot)

        rstd = torch.empty(m, device=streams.device, dtype=torch.float32)
        if n <= 4 and m >= 64:
            raw = torch.empty((m, c), device=streams.device, dtype=torch.float32)
            bc = max(16, triton.next_power_of_2(c))
            _norm_proj_fwd_1pass_kernel[(triton.cdiv(m, 64), 1)](
                x2d, projection, raw, rstd, m, _F32_EPS,
                K=k_tot, C=c, BM=64, BK=128, BC=bc, num_warps=8, num_stages=3,
            )
        else:
            bk = 2048 if k_tot >= 2048 else (1024 if k_tot >= 1024 else 256)
            _rstd_only_kernel[(triton.cdiv(m, 4),)](x2d, rstd, m, _F32_EPS, K=k_tot, ROWS=4, BK=bk)
            proj_bf = projection if projection.dtype == torch.bfloat16 else projection.to(torch.bfloat16)
            raw = torch.mm(x2d, proj_bf)

        pre = torch.empty((b, t, size, n), device=streams.device, dtype=torch.float32)
        post = torch.empty((b, t, size, n), device=streams.device, dtype=torch.float32)
        dots = torch.empty((b, t, size, size), device=streams.device, dtype=torch.float32)
        rows_g = 16
        _simplehc_gating_fwd_kernel[(triton.cdiv(m, rows_g), 1)](
            raw, rstd, alpha, bias, pre, post, dots, m,
            N=n, K_GRP=size, K_P2=triton.next_power_of_2(size), ROWS=rows_g, num_warps=2,
        )

        nh0 = torch.empty((b, t, d), device=streams.device, dtype=torch.bfloat16)
        rstd0 = torch.empty(m, device=streams.device, dtype=torch.float32)
        b1 = torch.empty((b, t, d), device=streams.device, dtype=torch.bfloat16) if size >= 2 else nh0
        b2 = torch.empty((b, t, d), device=streams.device, dtype=torch.bfloat16) if size >= 3 else nh0
        b3 = torch.empty((b, t, d), device=streams.device, dtype=torch.bfloat16) if size >= 4 else nh0
        bd_rb = triton.next_power_of_2(d)
        rows_rb = 1 if bd_rb >= 1024 else 4
        warps_rb = 4
        _simplehc_read_base_norm0_fwd_kernel[(triton.cdiv(m, rows_rb), 1)](
            streams, pre, nh0, rstd0, b1, b2, b3, m, _F32_EPS,
            N=n, K_GRP=size, D=d, ROWS=rows_rb, BD=bd_rb, num_warps=warps_rb,
        )

        hub = _SimpleHCGroupHub(size, n, dots, can_defer_ddots=(n == 4 and size in (2, 4)))
        hub_box[0] = hub
        ctx.size = size
        ctx.n = n
        ctx.is_bcast = False
        ctx.hub = hub
        ctx.alpha_shape = alpha.shape
        ctx.bias_shape = bias.shape
        ctx.proj_dtype = projection.dtype
        ctx.alpha_dtype = alpha.dtype
        ctx.bias_dtype = bias.dtype
        ctx.save_for_backward(streams, projection, alpha, raw, rstd, pre, post, nh0, rstd0)
        bases_rest = tuple([b1, b2, b3][: size - 1])
        return (streams.view_as(streams), post, dots, nh0, *bases_rest)

    @staticmethod
    def backward(ctx, g_streams, d_post, d_dots, g_norm0, *d_bases_rest):
        hub: _SimpleHCGroupHub = ctx.hub
        if ctx.is_bcast:
            x, proj_sum, alpha, raw, rstd, pre, post, nh0, rstd0 = ctx.saved_tensors
            size = ctx.size
            n = ctx.n
            b, t, d = x.shape
            m = b * t
            c = proj_sum.shape[1]

            gs_c = g_streams if (g_streams is not None and g_streams.is_contiguous()) else (g_streams.contiguous() if g_streams is not None else torch.zeros((b, t, n, d), device=x.device, dtype=x.dtype))
            gn0_c = g_norm0 if (g_norm0 is not None and g_norm0.is_contiguous()) else (g_norm0.contiguous() if g_norm0 is not None else torch.zeros_like(nh0))
            d_post_c = d_post if (d_post is not None and d_post.is_contiguous()) else (d_post.contiguous() if d_post is not None else torch.zeros_like(post))
            zero_btd = None
            if size >= 2 and d_bases_rest[0] is not None:
                db1 = d_bases_rest[0] if d_bases_rest[0].is_contiguous() else d_bases_rest[0].contiguous()
            elif size >= 2:
                zero_btd = torch.zeros_like(nh0)
                db1 = zero_btd
            else:
                db1 = nh0
            if size >= 3 and d_bases_rest[1] is not None:
                db2 = d_bases_rest[1] if d_bases_rest[1].is_contiguous() else d_bases_rest[1].contiguous()
            elif size >= 3:
                if zero_btd is None:
                    zero_btd = torch.zeros_like(nh0)
                db2 = zero_btd
            else:
                db2 = nh0
            if size >= 4 and d_bases_rest[2] is not None:
                db3 = d_bases_rest[2] if d_bases_rest[2].is_contiguous() else d_bases_rest[2].contiguous()
            elif size >= 4:
                if zero_btd is None:
                    zero_btd = torch.zeros_like(nh0)
                db3 = zero_btd
            else:
                db3 = nh0

            dx = torch.empty_like(x)
            d_pre = torch.empty((b, t, size, n), device=x.device, dtype=torch.float32)
            bd_k1 = 256 if d >= 256 else 128
            compute_ddots = bool(hub.can_defer_ddots and hub.deferred_ddots_rows)
            if compute_ddots:
                hub.deferred_ddots_rows.clear()
                o0_d = _k1_o_tensor(hub, 0, nh0)
                o1_d = _k1_o_tensor(hub, 1, nh0)
                o2_d = _k1_o_tensor(hub, 2, nh0)
                d_dots_k1 = torch.zeros((b, t, size, size), device=x.device, dtype=torch.float32) if d_dots is not None else torch.empty((b, t, size, size), device=x.device, dtype=torch.float32)
            else:
                o0_d = o1_d = o2_d = nh0
                d_dots_k1 = d_dots if (d_dots is not None and d_dots.is_contiguous()) else (d_dots.contiguous() if d_dots is not None else torch.zeros((b, t, size, size), device=x.device, dtype=torch.float32))
            _simplehc_bwd_k1_bcast_kernel[(triton.cdiv(m, 4), 1)](
                x, gs_c, gn0_c, nh0, rstd0, db1, db2, db3, o0_d, o1_d, o2_d, pre, dx, d_pre, d_dots_k1, m,
                N=n, K_GRP=size, D=d, ROWS=4, BD=bd_k1, COMPUTE_DDOTS=compute_ddots, num_warps=4,
            )
            d_dots_c = (d_dots_k1 + d_dots).contiguous() if (compute_ddots and d_dots is not None) else d_dots_k1

            d_all = torch.zeros(d * c + 2 * size + c, device=x.device, dtype=torch.float32)
            d_proj_sub = d_all[: d * c].view(d, c)
            d_alpha_f32 = d_all[d * c : d * c + 2 * size]
            d_bias_f32 = d_all[d * c + 2 * size :]

            g_scaled = torch.empty((m, c), device=x.device, dtype=torch.bfloat16)
            coeff = torch.empty(m, device=x.device, dtype=torch.float32)
            rows_gb = 64 if m >= 4096 else 16
            if n == 4 and size == 4:
                _simplehc_gating_bwd_fast_n4k4_kernel[(triton.cdiv(m, rows_gb), 1)](
                    raw, rstd, alpha, pre, post, d_pre, d_post_c, d_dots_c, g_scaled, coeff, d_alpha_f32,
                    d_bias_f32, m, 1.0 / d,
                    ROWS=rows_gb, num_warps=2,
                )
            else:
                _simplehc_gating_bwd_kernel[(triton.cdiv(m, rows_gb), 1)](
                    raw, rstd, alpha, pre, post, d_pre, d_post_c, d_dots_c, g_scaled, coeff, d_alpha_f32,
                    d_bias_f32, m, 1.0 / d,
                    N=n, K_GRP=size, ROWS=rows_gb, num_warps=2,
                )

            bc = max(16, triton.next_power_of_2(c))
            bm, bk, chunk_m = 64, 128, (24 if m >= 4096 else 4)
            _mhc_bwd_k3_dx_add_dproj_kernel[(triton.cdiv(d, bk), triton.cdiv(m, bm * chunk_m))](
                x.view(m, d), g_scaled, proj_sum, coeff, dx.view(m, d), d_proj_sub, m,
                K=d, C=c, BM=bm, BK=bk, BC=bc, CHUNK_M=chunk_m, num_warps=4, num_stages=3,
            )

            d_proj_b = d_proj_sub if ctx.proj_dtype == torch.float32 else d_proj_sub.to(ctx.proj_dtype)
            d_proj = d_proj_b.unsqueeze(0).expand(n, d, c).reshape(n * d, c).contiguous()
            d_alpha = d_alpha_f32.view(ctx.alpha_shape) if ctx.alpha_dtype == torch.float32 else d_alpha_f32.view(ctx.alpha_shape).to(ctx.alpha_dtype)
            d_bias = d_bias_f32.view(ctx.bias_shape) if ctx.bias_dtype == torch.float32 else d_bias_f32.view(ctx.bias_shape).to(ctx.bias_dtype)
            return dx if ctx.needs_input_grad[0] else None, d_proj, d_alpha, d_bias, None, None

        streams, projection, alpha, raw, rstd, pre, post, nh0, rstd0 = ctx.saved_tensors
        size = ctx.size
        b, t, n, d = streams.shape
        m = b * t
        k_tot = n * d
        c = projection.shape[1]
        x2d = streams.view(m, k_tot)

        gs_bcast = g_streams is not None and g_streams.ndim == 4 and g_streams.stride(2) == 0
        if gs_bcast:
            gs_s = g_streams[:, :, 0, :]
            gs_c = gs_s if gs_s.is_contiguous() else gs_s.contiguous()
        else:
            gs_c = g_streams if (g_streams is not None and g_streams.is_contiguous()) else (g_streams.contiguous() if g_streams is not None else torch.zeros_like(streams))
        gn0_c = g_norm0 if (g_norm0 is not None and g_norm0.is_contiguous()) else (g_norm0.contiguous() if g_norm0 is not None else torch.zeros_like(nh0))
        d_post_c = d_post if (d_post is not None and d_post.is_contiguous()) else (d_post.contiguous() if d_post is not None else torch.zeros_like(post))

        zero_btd = None
        if size >= 2 and d_bases_rest[0] is not None:
            db1 = d_bases_rest[0] if d_bases_rest[0].is_contiguous() else d_bases_rest[0].contiguous()
        elif size >= 2:
            zero_btd = torch.zeros_like(nh0)
            db1 = zero_btd
        else:
            db1 = nh0
        if size >= 3 and d_bases_rest[1] is not None:
            db2 = d_bases_rest[1] if d_bases_rest[1].is_contiguous() else d_bases_rest[1].contiguous()
        elif size >= 3:
            if zero_btd is None:
                zero_btd = torch.zeros_like(nh0)
            db2 = zero_btd
        else:
            db2 = nh0
        if size >= 4 and d_bases_rest[2] is not None:
            db3 = d_bases_rest[2] if d_bases_rest[2].is_contiguous() else d_bases_rest[2].contiguous()
        elif size >= 4:
            if zero_btd is None:
                zero_btd = torch.zeros_like(nh0)
            db3 = zero_btd
        else:
            db3 = nh0

        d_streams = torch.empty_like(streams)
        d_pre = torch.empty((b, t, size, n), device=streams.device, dtype=torch.float32) if (n == 4 and size in (2, 4)) else torch.zeros((b, t, size, n), device=streams.device, dtype=torch.float32)
        if n == 4 and size == 4 and d >= 128:
            rows_k1, bd_k1, ns_k1 = 8, 128, 3
        else:
            rows_k1, bd_k1, ns_k1 = 4, (256 if d >= 256 else 128), 2
        compute_ddots = bool(hub.can_defer_ddots and hub.deferred_ddots_rows)
        if compute_ddots:
            hub.deferred_ddots_rows.clear()
            o0_d = _k1_o_tensor(hub, 0, nh0)
            o1_d = _k1_o_tensor(hub, 1, nh0)
            o2_d = _k1_o_tensor(hub, 2, nh0)
            d_dots_k1 = torch.zeros((b, t, size, size), device=streams.device, dtype=torch.float32) if d_dots is not None else torch.empty((b, t, size, size), device=streams.device, dtype=torch.float32)
        else:
            o0_d = o1_d = o2_d = nh0
            d_dots_k1 = d_dots if (d_dots is not None and d_dots.is_contiguous()) else (d_dots.contiguous() if d_dots is not None else torch.zeros((b, t, size, size), device=streams.device, dtype=torch.float32))
        _simplehc_bwd_k1_rmsnorm0_dpre_dstreams_kernel[(triton.cdiv(m, rows_k1), 1)](
            streams, gs_c, gn0_c, nh0, rstd0, db1, db2, db3, o0_d, o1_d, o2_d, pre, d_streams, d_pre, d_dots_k1, m,
            N=n, K_GRP=size, D=d, ROWS=rows_k1, BD=bd_k1, GS_BCAST=gs_bcast, COMPUTE_DDOTS=compute_ddots,
            num_warps=4, num_stages=ns_k1,
        )
        d_dots_c = (d_dots_k1 + d_dots).contiguous() if (compute_ddots and d_dots is not None) else d_dots_k1

        d_all = torch.zeros(k_tot * c + 2 * size + c, device=streams.device, dtype=torch.float32)
        d_proj_f32 = d_all[: k_tot * c].view(k_tot, c)
        d_alpha_f32 = d_all[k_tot * c : k_tot * c + 2 * size]
        d_bias_f32 = d_all[k_tot * c + 2 * size :]

        g_scaled = torch.empty((m, c), device=streams.device, dtype=torch.bfloat16)
        coeff = torch.empty(m, device=streams.device, dtype=torch.float32)
        rows_gb = 64 if m >= 4096 else 16
        if n == 4 and size == 4:
            _simplehc_gating_bwd_fast_n4k4_kernel[(triton.cdiv(m, rows_gb), 1)](
                raw, rstd, alpha, pre, post, d_pre, d_post_c, d_dots_c, g_scaled, coeff, d_alpha_f32, d_bias_f32,
                m, 1.0 / k_tot,
                ROWS=rows_gb, num_warps=2,
            )
        else:
            _simplehc_gating_bwd_kernel[(triton.cdiv(m, rows_gb), 1)](
                raw, rstd, alpha, pre, post, d_pre, d_post_c, d_dots_c, g_scaled, coeff, d_alpha_f32, d_bias_f32,
                m, 1.0 / k_tot,
                N=n, K_GRP=size, ROWS=rows_gb, num_warps=2,
            )

        bc = max(16, triton.next_power_of_2(c))
        bm, bk, chunk_m = 64, 128, (24 if m >= 4096 else 4)
        _mhc_bwd_k3_dx_add_dproj_kernel[(triton.cdiv(k_tot, bk), triton.cdiv(m, bm * chunk_m))](
            x2d, g_scaled, projection, coeff, d_streams.view(m, k_tot), d_proj_f32, m,
            K=k_tot, C=c, BM=bm, BK=bk, BC=bc, CHUNK_M=chunk_m, num_warps=4, num_stages=3,
        )

        d_proj = d_proj_f32 if ctx.proj_dtype == torch.float32 else d_proj_f32.to(ctx.proj_dtype)
        d_alpha = d_alpha_f32.view(ctx.alpha_shape) if ctx.alpha_dtype == torch.float32 else d_alpha_f32.view(ctx.alpha_shape).to(ctx.alpha_dtype)
        d_bias = d_bias_f32.view(ctx.bias_shape) if ctx.bias_dtype == torch.float32 else d_bias_f32.view(ctx.bias_shape).to(ctx.bias_dtype)
        return d_streams, d_proj, d_alpha, d_bias, None, None


class FastSimpleHCCorrNorm(torch.autograd.Function):
    """Fused Eq. 4 scalar correction + RMSNorm for sublayer a >= 1."""

    @staticmethod
    def forward(ctx, base_a, dots, size, a_idx, hub, *outs):
        base_c = base_a if base_a.is_contiguous() else base_a.contiguous()
        outs_c = tuple(o if o.is_contiguous() else o.contiguous() for o in outs)
        b, t, d = base_c.shape
        m = b * t
        o0 = outs_c[0]
        o1 = outs_c[1] if a_idx >= 2 else o0
        o2 = outs_c[2] if a_idx >= 3 else o0

        nh = torch.empty_like(base_c)
        rstd = torch.empty(m, device=base_c.device, dtype=torch.float32)
        bd = triton.next_power_of_2(d)
        rows = 1 if bd >= 1024 else 4
        warps = 8 if bd >= 1024 else 4
        _simplehc_corr_norm_fwd_kernel[(triton.cdiv(m, rows), 1)](
            base_c, dots, o0, o1, o2, nh, rstd, m, _F32_EPS,
            K_GRP=size, A_IDX=a_idx, D=d, ROWS=rows, BD=bd, num_warps=warps,
        )
        ctx.size = size
        ctx.a_idx = a_idx
        ctx.hub = hub
        ctx.save_for_backward(dots, nh, rstd, *outs_c)
        return nh

    @staticmethod
    def backward(ctx, g_norm):
        dots, nh, rstd, *outs = ctx.saved_tensors
        size = ctx.size
        a_idx = ctx.a_idx
        hub: _SimpleHCGroupHub | None = ctx.hub
        gn_c = g_norm if g_norm.is_contiguous() else g_norm.contiguous()
        b, t, d = gn_c.shape
        m = b * t
        o0 = outs[0]
        o1 = outs[1] if a_idx >= 2 else o0
        o2 = outs[2] if a_idx >= 3 else o0

        d_base = torch.empty_like(gn_c)
        bd = triton.next_power_of_2(d)
        rows = 1 if bd >= 1024 else 4
        warps = 4

        need_dots = ctx.needs_input_grad[1]
        defer_ddots = bool(hub is not None and hub.can_defer_ddots and need_dots and ctx.needs_input_grad[0])

        can_defer_all_do = hub is not None and all(
            (not ctx.needs_input_grad[5 + j]) or (hub.can_defer_do[j] and hub.slots[j][0])
            for j in range(a_idx)
        )

        if can_defer_all_do:
            compute_ddots_here = bool(need_dots and not defer_ddots)
            d_dots = torch.zeros_like(dots) if compute_ddots_here else dots
            prev_j = a_idx - 1
            prev_slot = hub.slots[prev_j]
            use_fused_linear_do = (
                hub.linear_chain
                and ctx.needs_input_grad[5 + prev_j]
                and prev_slot[1] is not None
                and prev_slot[1].is_contiguous()
                and not prev_slot[1].requires_grad
                and all(b_i in prev_slot[2] for b_i in range(a_idx + 1, size))
            )
            if use_fused_linear_do:
                db_n1 = prev_slot[2][a_idx + 1] if a_idx + 1 < size else d_base
                db_n2 = prev_slot[2][a_idx + 2] if a_idx + 2 < size else d_base
                _simplehc_corr_norm_bwd_fused_do_kernel[(triton.cdiv(m, rows), 1)](
                    gn_c, nh, rstd, dots, o0, o1, o2,
                    d_base, prev_slot[1], db_n1, db_n2, d_dots, m,
                    K_GRP=size, A_IDX=a_idx, D=d, ROWS=rows, BD=bd, COMPUTE_DDOTS=compute_ddots_here, num_warps=warps,
                )
                prev_slot[3] = True
                prev_slot[2].clear()
                for j in range(prev_j):
                    if ctx.needs_input_grad[5 + j]:
                        hub.slots[j][2][a_idx] = d_base
            else:
                _simplehc_corr_norm_bwd_db_only_kernel[(triton.cdiv(m, rows), 1)](
                    gn_c, nh, rstd, o0, o1, o2, d_base, d_dots, m,
                    K_GRP=size, A_IDX=a_idx, D=d, ROWS=rows, BD=bd, COMPUTE_DDOTS=compute_ddots_here, num_warps=warps,
                )
                for j in range(a_idx):
                    if ctx.needs_input_grad[5 + j]:
                        hub.slots[j][2][a_idx] = d_base
            if defer_ddots:
                hub.deferred_ddots_rows.add(a_idx)
            d_dots_ret = d_dots if compute_ddots_here else None
            return (d_base, d_dots_ret, None, None, None, *(None,) * a_idx)

        do0 = torch.empty_like(gn_c)
        do1 = torch.empty_like(gn_c) if a_idx >= 2 else do0
        do2 = torch.empty_like(gn_c) if a_idx >= 3 else do0
        d_dots = torch.zeros_like(dots)
        _simplehc_corr_norm_bwd_kernel[(triton.cdiv(m, rows), 1)](
            gn_c, nh, rstd, dots, o0, o1, o2, d_base, do0, do1, do2, d_dots, m,
            K_GRP=size, A_IDX=a_idx, D=d, ROWS=rows, BD=bd, num_warps=warps,
        )
        d_outs = [do0, do1, do2][:a_idx]
        return (d_base, d_dots if need_dots else None, None, None, None, *d_outs)


class FastSimpleHCGroupWrite(torch.autograd.Function):
    """Fused Eq. 5 deferred group write-back."""

    @staticmethod
    def forward(ctx, streams_pass, post, size, hub, *outs):
        is_bcast = streams_pass.ndim == 4 and streams_pass.stride(2) == 0
        outs_c = tuple(o if o.is_contiguous() else o.contiguous() for o in outs)
        b, t, n, d = streams_pass.shape
        m = b * t
        o0 = outs_c[0]
        o1 = outs_c[1] if size >= 2 else o0
        o2 = outs_c[2] if size >= 3 else o0
        o3 = outs_c[3] if size >= 4 else o0

        y = torch.empty((b, t, n, d), device=streams_pass.device, dtype=streams_pass.dtype)
        rows_w, bd_w, warps_w = (2, 512, 8) if d >= 512 else (4, (256 if d >= 256 else 128), 4)
        if is_bcast:
            x_slice = streams_pass[:, :, 0, :]
            x_c = x_slice if x_slice.is_contiguous() else x_slice.contiguous()
            _simplehc_group_write_bcast_fwd_kernel[(triton.cdiv(m, rows_w), triton.cdiv(d, bd_w))](
                x_c, post, o0, o1, o2, o3, y, m,
                N=n, K_GRP=size, D=d, ROWS=rows_w, BD=bd_w, num_warps=warps_w,
            )
        else:
            s_c = streams_pass if streams_pass.is_contiguous() else streams_pass.contiguous()
            _simplehc_group_write_fwd_kernel[(triton.cdiv(m, rows_w), triton.cdiv(d, bd_w))](
                s_c, post, o0, o1, o2, o3, y, m,
                N=n, K_GRP=size, D=d, ROWS=rows_w, BD=bd_w, num_warps=warps_w,
            )
        ctx.size = size
        ctx.hub = hub
        ctx.save_for_backward(post, *outs_c)
        return y

    @staticmethod
    def backward(ctx, g_out):
        post, *outs = ctx.saved_tensors
        size = ctx.size
        hub: _SimpleHCGroupHub | None = ctx.hub
        g_c = g_out if g_out.is_contiguous() else g_out.contiguous()
        b, t, n, d = g_c.shape
        m = b * t
        o0 = outs[0]
        o1 = outs[1] if size >= 2 else o0
        o2 = outs[2] if size >= 3 else o0
        o3 = outs[3] if size >= 4 else o0

        do0 = torch.empty_like(o0)
        do1 = torch.empty_like(o0) if size >= 2 else do0
        do2 = torch.empty_like(o0) if size >= 3 else do0
        do3 = torch.empty_like(o0) if size >= 4 else do0
        d_post = torch.empty_like(post) if (n == 4 and size in (2, 4)) else torch.zeros_like(post)

        rows_wb, bd_wb = (4, 256) if d >= 256 else (4, 128)
        _simplehc_group_write_bwd_kernel[(triton.cdiv(m, rows_wb), 1)](
            g_c, post, o0, o1, o2, o3, do0, do1, do2, do3, d_post, m,
            N=n, K_GRP=size, D=d, ROWS=rows_wb, BD=bd_wb, num_warps=4,
        )
        d_outs = (do0, do1, do2, do3)[:size]
        if hub is not None:
            hub.record_write_grads(d_outs, ctx.needs_input_grad[4 : 4 + size])
        return (g_c, d_post, None, None, *d_outs)


class FastSimpleHCGroupWriteSum(torch.autograd.Function):
    """Final-group fused Eq. 5 write-back + stream sum returning BF16 [B, T, D]."""

    @staticmethod
    def forward(ctx, streams_pass, post, size, hub, *outs):
        s_c = streams_pass if streams_pass.is_contiguous() else streams_pass.contiguous()
        outs_c = tuple(o if o.is_contiguous() else o.contiguous() for o in outs)
        b, t, n, d = s_c.shape
        m = b * t
        o0 = outs_c[0]
        o1 = outs_c[1] if size >= 2 else o0
        o2 = outs_c[2] if size >= 3 else o0
        o3 = outs_c[3] if size >= 4 else o0

        y_sum = torch.empty((b, t, d), device=s_c.device, dtype=s_c.dtype)
        rows_w, bd_w, warps_w = (2, 512, 8) if d >= 512 else (4, (256 if d >= 256 else 128), 4)
        _simplehc_group_write_sum_fwd_kernel[(triton.cdiv(m, rows_w), triton.cdiv(d, bd_w))](
            s_c, post, o0, o1, o2, o3, y_sum, m,
            N=n, K_GRP=size, D=d, ROWS=rows_w, BD=bd_w, num_warps=warps_w,
        )
        ctx.size = size
        ctx.n = n
        ctx.hub = hub
        ctx.save_for_backward(post, *outs_c)
        return y_sum

    @staticmethod
    def backward(ctx, g_sum):
        post, *outs = ctx.saved_tensors
        size = ctx.size
        n = ctx.n
        hub: _SimpleHCGroupHub | None = ctx.hub
        gs_c = g_sum if g_sum.is_contiguous() else g_sum.contiguous()
        b, t, d = gs_c.shape
        m = b * t
        o0 = outs[0]
        o1 = outs[1] if size >= 2 else o0
        o2 = outs[2] if size >= 3 else o0
        o3 = outs[3] if size >= 4 else o0

        do0 = torch.empty_like(o0)
        do1 = torch.empty_like(o0) if size >= 2 else do0
        do2 = torch.empty_like(o0) if size >= 3 else do0
        do3 = torch.empty_like(o0) if size >= 4 else do0
        d_post = torch.empty_like(post)

        rows_wb, bd_wb = (2, 512) if d >= 512 else (4, (256 if d >= 256 else 128))
        _simplehc_group_write_sum_bwd_kernel[(triton.cdiv(m, rows_wb), 1)](
            gs_c, post, o0, o1, o2, o3, do0, do1, do2, do3, d_post, m,
            N=n, K_GRP=size, D=d, ROWS=rows_wb, BD=bd_wb, num_warps=4,
        )
        d_outs = (do0, do1, do2, do3)[:size]
        if hub is not None:
            hub.record_write_grads(d_outs, ctx.needs_input_grad[4 : 4 + size])
        g_exp_view = gs_c[:, :, None, :].expand(b, t, n, d)
        return (g_exp_view, d_post, None, None, *d_outs)


def can_use_simplehc_fast_triton(
    streams: torch.Tensor,
    projection: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    size: int,
) -> bool:
    if not (is_cuda_bf16(streams) and streams.ndim in (3, 4) and size in (1, 2, 3, 4)):
        return False
    if projection.ndim != 2 or streams.shape[-1] == 0 or streams.device.index != torch.cuda.current_device():
        return False
    if streams.ndim == 4:
        b, t, n, d = streams.shape
    else:
        b, t, d = streams.shape
        if projection.shape[0] % d != 0:
            return False
        n = projection.shape[0] // d
    if n not in (2, 4, 8) or d % 64 != 0 or d > 4096 or b * t == 0:
        return False
    return (
        all(
            param.device == streams.device and param.is_contiguous()
            and param.dtype in (torch.float32, torch.bfloat16)
            for param in (projection, alpha, bias)
        )
        and alpha.numel() == 2 * size
        and bias.numel() == 2 * size * n
        and projection.shape == (n * d, 2 * size * n)
    )


def simplehc_group_prepare_fast(
    streams: torch.Tensor,
    projection: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    size: int,
    *,
    linear: bool = False,
):
    if not can_use_simplehc_fast_triton(streams, projection, alpha, bias, size):
        raise ValueError("fused simplehc_group_prepare preconditions not met")
    hub_box = [None]
    streams_pass, post, dots, nh0, *bases_rest = FastSimpleHCPrepare.apply(
        streams, projection, alpha, bias, size, hub_box
    )
    if hub_box[0] is not None:
        hub_box[0].linear_chain = bool(linear)
    state = (streams_pass, post, dots, size, tuple(bases_rest), hub_box[0])
    return nh0, state


def _check_outputs(streams, outputs, count):
    b, t, _, d = streams.shape
    if streams.device.index != torch.cuda.current_device():
        raise ValueError("SimpleHC state must be on the active CUDA device")
    if len(outputs) != count:
        raise ValueError(f"expected {count} SimpleHC sublayer outputs, got {len(outputs)}")
    for out in outputs:
        if not is_cuda_bf16(out) or out.shape != (b, t, d) or out.device != streams.device:
            raise ValueError("SimpleHC outputs must match the streams' [B, T, D] shape, device and dtype")


def simplehc_corr_norm_fast(state, a_idx: int, outputs):
    streams_pass, _post, dots, size, bases_rest, hub = state
    if not 1 <= a_idx < size:
        raise ValueError("invalid SimpleHC correction index")
    _check_outputs(streams_pass, outputs, a_idx)
    # Only the explicitly linear API guarantees a single consumer per correction.
    # A general graph can visit the same row twice, with different outputs or
    # gradients. Return each edge to autograd instead of overwriting a hook slot.
    if hub is not None and not hub.linear_chain:
        hub = None
    if hub is not None:
        for j, out in enumerate(outputs):
            hub.register_output(j, out)
    return FastSimpleHCCorrNorm.apply(bases_rest[a_idx - 1], dots, size, a_idx, hub, *outputs)


def simplehc_group_write_fast(state, outputs):
    streams_pass, post, _dots, size, _bases_rest, hub = state
    _check_outputs(streams_pass, outputs, size)
    if hub is not None:
        hub.verify_write_outputs(outputs)
    return FastSimpleHCGroupWrite.apply(streams_pass, post, size, hub, *outputs)


def simplehc_group_write_sum_fast(state, outputs):
    streams_pass, post, _dots, size, _bases_rest, hub = state
    _check_outputs(streams_pass, outputs, size)
    if hub is not None:
        hub.verify_write_outputs(outputs)
    return FastSimpleHCGroupWriteSum.apply(streams_pass, post, size, hub, *outputs)


class FastSimpleHCGroupWriteAndPrepareNext(torch.autograd.Function):
    """Cross-group fused boundary: group_write_fwd(g-1) + norm_proj_fwd(g) + gating_fwd(g) + read_base_norm0(g)."""

    @staticmethod
    def forward(ctx, streams_prev, post_prev, proj_next, alpha_next, bias_next, next_size, prev_hub, next_hub_box, o0, o1, o2, o3):
        is_bcast = streams_prev.ndim == 4 and streams_prev.stride(2) == 0
        b, t, n, d = streams_prev.shape
        if is_bcast:
            x_slice = streams_prev[:, :, 0, :]
            s_prev = x_slice if x_slice.is_contiguous() else x_slice.contiguous()
        else:
            s_prev = streams_prev if streams_prev.is_contiguous() else streams_prev.contiguous()
        o0_c = o0 if o0.is_contiguous() else o0.contiguous()
        o1_c = o1 if o1.is_contiguous() else o1.contiguous()
        o2_c = o2 if o2.is_contiguous() else o2.contiguous()
        o3_c = o3 if o3.is_contiguous() else o3.contiguous()
        m = b * t
        c_next = 2 * next_size * n

        out_streams = torch.empty((b, t, n, d), device=s_prev.device, dtype=s_prev.dtype)
        raw_next = torch.empty((m, c_next), device=s_prev.device, dtype=torch.bfloat16)
        rstd_next = torch.empty(m, device=s_prev.device, dtype=torch.float32)
        pre_next = torch.empty((b, t, next_size, n), device=s_prev.device, dtype=torch.float32)
        post_next = torch.empty((b, t, next_size, n), device=s_prev.device, dtype=torch.float32)
        dots_next = torch.empty((b, t, next_size, next_size), device=s_prev.device, dtype=torch.float32)

        proj_bf16 = proj_next if proj_next.dtype == torch.bfloat16 else proj_next.to(torch.bfloat16)
        bm, bd = 16, 64
        _simplehc_gw_normproj_gating_fwd_kernel[(triton.cdiv(m, bm), 1)](
            s_prev, post_prev, o0_c, o1_c, o2_c, o3_c, proj_bf16, alpha_next, bias_next, out_streams, raw_next,
            rstd_next, pre_next, post_next, dots_next, m, _F32_EPS,
            D=d, K_NEXT=next_size, BM=bm, BD=bd, IS_BCAST=is_bcast, num_warps=4, num_stages=5,
        )

        nh0_next = torch.empty((b, t, d), device=s_prev.device, dtype=s_prev.dtype)
        rstd0_next = torch.empty(m, device=s_prev.device, dtype=torch.float32)
        b1 = torch.empty((b, t, d), device=s_prev.device, dtype=s_prev.dtype) if next_size >= 2 else nh0_next
        b2 = torch.empty((b, t, d), device=s_prev.device, dtype=s_prev.dtype) if next_size >= 3 else nh0_next
        b3 = torch.empty((b, t, d), device=s_prev.device, dtype=s_prev.dtype) if next_size >= 4 else nh0_next
        bd_rb = triton.next_power_of_2(d)
        rows_rb = 1 if bd_rb >= 1024 else 4
        _simplehc_read_base_norm0_fwd_kernel[(triton.cdiv(m, rows_rb), 1)](
            out_streams, pre_next, nh0_next, rstd0_next, b1, b2, b3, m, _F32_EPS,
            N=n, K_GRP=next_size, D=d, ROWS=rows_rb, BD=bd_rb, num_warps=4,
        )

        next_hub = _SimpleHCGroupHub(next_size, n, dots_next, can_defer_ddots=(n == 4 and next_size in (2, 4)))
        next_hub_box[0] = next_hub
        ctx.next_size = next_size
        ctx.prev_hub = prev_hub
        ctx.next_hub = next_hub
        ctx.alpha_shape = alpha_next.shape
        ctx.bias_shape = bias_next.shape
        ctx.proj_dtype = proj_next.dtype
        ctx.alpha_dtype = alpha_next.dtype
        ctx.bias_dtype = bias_next.dtype
        ctx.save_for_backward(
            post_prev, o0_c, o1_c, o2_c, o3_c,
            out_streams, proj_next, alpha_next, raw_next, rstd_next, pre_next, post_next, nh0_next, rstd0_next,
        )
        bases_rest = tuple([b1, b2, b3][: next_size - 1])
        return (out_streams.view_as(out_streams), post_next, dots_next, nh0_next, *bases_rest)

    @staticmethod
    def backward(ctx, g_streams_next, d_post_next, d_dots_next, g_norm0_next, *d_bases_rest):
        (
            post_prev, o0, o1, o2, o3,
            out_streams, proj_next, alpha_next, raw_next, rstd_next, pre_next, post_next, nh0_next, rstd0_next,
        ) = ctx.saved_tensors
        size = ctx.next_size
        prev_hub: _SimpleHCGroupHub | None = ctx.prev_hub
        next_hub: _SimpleHCGroupHub = ctx.next_hub
        b, t, n, d = out_streams.shape
        m = b * t
        k_tot = n * d
        c = proj_next.shape[1]
        x2d = out_streams.view(m, k_tot)

        gs_bcast = g_streams_next is not None and g_streams_next.ndim == 4 and g_streams_next.stride(2) == 0
        if gs_bcast:
            gs_s = g_streams_next[:, :, 0, :]
            gs_c = gs_s if gs_s.is_contiguous() else gs_s.contiguous()
        else:
            gs_c = g_streams_next if (g_streams_next is not None and g_streams_next.is_contiguous()) else (g_streams_next.contiguous() if g_streams_next is not None else torch.zeros_like(out_streams))
        gn0_c = g_norm0_next if (g_norm0_next is not None and g_norm0_next.is_contiguous()) else (g_norm0_next.contiguous() if g_norm0_next is not None else torch.zeros_like(nh0_next))
        d_post_c = d_post_next if (d_post_next is not None and d_post_next.is_contiguous()) else (d_post_next.contiguous() if d_post_next is not None else torch.zeros_like(post_next))

        zero_btd = None
        if size >= 2 and d_bases_rest[0] is not None:
            db1 = d_bases_rest[0] if d_bases_rest[0].is_contiguous() else d_bases_rest[0].contiguous()
        elif size >= 2:
            zero_btd = torch.zeros_like(nh0_next)
            db1 = zero_btd
        else:
            db1 = nh0_next
        if size >= 3 and d_bases_rest[1] is not None:
            db2 = d_bases_rest[1] if d_bases_rest[1].is_contiguous() else d_bases_rest[1].contiguous()
        elif size >= 3:
            if zero_btd is None:
                zero_btd = torch.zeros_like(nh0_next)
            db2 = zero_btd
        else:
            db2 = nh0_next
        if size >= 4 and d_bases_rest[2] is not None:
            db3 = d_bases_rest[2] if d_bases_rest[2].is_contiguous() else d_bases_rest[2].contiguous()
        elif size >= 4:
            if zero_btd is None:
                zero_btd = torch.zeros_like(nh0_next)
            db3 = zero_btd
        else:
            db3 = nh0_next

        d_streams_mid = torch.empty_like(out_streams)
        d_pre_next = torch.empty((b, t, size, n), device=out_streams.device, dtype=torch.float32)
        if n == 4 and size == 4 and d >= 128:
            rows_k1, bd_k1, ns_k1 = 8, 128, 3
        else:
            rows_k1, bd_k1, ns_k1 = 4, (256 if d >= 256 else 128), 2
        compute_ddots = bool(next_hub.can_defer_ddots and next_hub.deferred_ddots_rows)
        if compute_ddots:
            next_hub.deferred_ddots_rows.clear()
            o0_d = _k1_o_tensor(next_hub, 0, nh0_next)
            o1_d = _k1_o_tensor(next_hub, 1, nh0_next)
            o2_d = _k1_o_tensor(next_hub, 2, nh0_next)
            d_dots_k1 = torch.zeros((b, t, size, size), device=out_streams.device, dtype=torch.float32) if d_dots_next is not None else torch.empty((b, t, size, size), device=out_streams.device, dtype=torch.float32)
        else:
            o0_d = o1_d = o2_d = nh0_next
            d_dots_k1 = d_dots_next if (d_dots_next is not None and d_dots_next.is_contiguous()) else (d_dots_next.contiguous() if d_dots_next is not None else torch.zeros((b, t, size, size), device=out_streams.device, dtype=torch.float32))

        _simplehc_bwd_k1_rmsnorm0_dpre_dstreams_kernel[(triton.cdiv(m, rows_k1), 1)](
            out_streams, gs_c, gn0_c, nh0_next, rstd0_next, db1, db2, db3, o0_d, o1_d, o2_d, pre_next, d_streams_mid, d_pre_next, d_dots_k1, m,
            N=n, K_GRP=size, D=d, ROWS=rows_k1, BD=bd_k1, GS_BCAST=gs_bcast, COMPUTE_DDOTS=compute_ddots,
            num_warps=4, num_stages=ns_k1,
        )
        d_dots_c = (d_dots_k1 + d_dots_next).contiguous() if (compute_ddots and d_dots_next is not None) else d_dots_k1

        d_all = torch.zeros(k_tot * c + 2 * size + c, device=out_streams.device, dtype=torch.float32)
        d_proj_f32 = d_all[: k_tot * c].view(k_tot, c)
        d_alpha_f32 = d_all[k_tot * c : k_tot * c + 2 * size]
        d_bias_f32 = d_all[k_tot * c + 2 * size :]

        g_scaled = torch.empty((m, c), device=out_streams.device, dtype=torch.bfloat16)
        coeff = torch.empty(m, device=out_streams.device, dtype=torch.float32)
        rows_gb = 64 if m >= 4096 else 16
        if n == 4 and size == 4:
            _simplehc_gating_bwd_fast_n4k4_kernel[(triton.cdiv(m, rows_gb), 1)](
                raw_next, rstd_next, alpha_next, pre_next, post_next, d_pre_next, d_post_c, d_dots_c, g_scaled,
                coeff, d_alpha_f32, d_bias_f32, m, 1.0 / k_tot,
                ROWS=rows_gb, num_warps=2,
            )
        else:
            _simplehc_gating_bwd_kernel[(triton.cdiv(m, rows_gb), 1)](
                raw_next, rstd_next, alpha_next, pre_next, post_next, d_pre_next, d_post_c, d_dots_c, g_scaled,
                coeff, d_alpha_f32, d_bias_f32, m, 1.0 / k_tot,
                N=n, K_GRP=size, ROWS=rows_gb, num_warps=2,
            )

        bc = max(16, triton.next_power_of_2(c))
        bm, bk, chunk_m = 64, 128, (24 if m >= 4096 else 4)
        _mhc_bwd_k3_dx_add_dproj_kernel[(triton.cdiv(k_tot, bk), triton.cdiv(m, bm * chunk_m))](
            x2d, g_scaled, proj_next, coeff, d_streams_mid.view(m, k_tot), d_proj_f32, m,
            K=k_tot, C=c, BM=bm, BK=bk, BC=bc, CHUNK_M=chunk_m, num_warps=4, num_stages=3,
        )

        do0 = torch.empty_like(o0)
        do1 = torch.empty_like(o0)
        do2 = torch.empty_like(o0)
        do3 = torch.empty_like(o0)
        d_post_prev = torch.empty_like(post_prev)
        rows_wb, bd_wb = (4, 256) if d >= 256 else (4, 128)
        _simplehc_group_write_bwd_kernel[(triton.cdiv(m, rows_wb), 1)](
            d_streams_mid, post_prev, o0, o1, o2, o3, do0, do1, do2, do3, d_post_prev, m,
            N=4, K_GRP=4, D=d, ROWS=rows_wb, BD=bd_wb, num_warps=4,
        )
        if prev_hub is not None:
            prev_hub.record_write_grads((do0, do1, do2, do3), ctx.needs_input_grad[8:12])

        d_proj_next = d_proj_f32 if ctx.proj_dtype == torch.float32 else d_proj_f32.to(ctx.proj_dtype)
        d_alpha_next = d_alpha_f32.view(ctx.alpha_shape) if ctx.alpha_dtype == torch.float32 else d_alpha_f32.view(ctx.alpha_shape).to(ctx.alpha_dtype)
        d_bias_next = d_bias_f32.view(ctx.bias_shape) if ctx.bias_dtype == torch.float32 else d_bias_f32.view(ctx.bias_shape).to(ctx.bias_dtype)
        return (
            d_streams_mid, d_post_prev,
            d_proj_next, d_alpha_next, d_bias_next, None, None, None,
            do0, do1, do2, do3,
        )


def simplehc_group_write_and_prepare_next_fast(
    prev_state,
    prev_outputs,
    next_projection: torch.Tensor,
    next_alpha: torch.Tensor,
    next_bias: torch.Tensor,
    next_size: int,
    *,
    linear: bool = False,
):
    streams_prev, post_prev, _dots_prev, prev_size, _bases_prev, prev_hub = prev_state
    if not can_use_simplehc_fast_triton(streams_prev, next_projection, next_alpha, next_bias, next_size):
        raise ValueError("fused SimpleHC next-group preconditions not met")
    _check_outputs(streams_prev, prev_outputs, prev_size)
    if (
        prev_size == 4
        and next_size in (2, 4)
        and streams_prev.ndim == 4
        and streams_prev.shape[2] == 4
        and streams_prev.shape[3] >= 64
        and streams_prev.shape[3] % 64 == 0
        and streams_prev.shape[0] * streams_prev.shape[1] >= 64
    ):
        if prev_hub is not None:
            prev_hub.verify_write_outputs(prev_outputs)
        next_hub_box = [None]
        streams_pass, post_next, dots_next, nh0_next, *bases_rest = FastSimpleHCGroupWriteAndPrepareNext.apply(
            streams_prev, post_prev,
            next_projection, next_alpha, next_bias, next_size, prev_hub, next_hub_box,
            prev_outputs[0], prev_outputs[1], prev_outputs[2], prev_outputs[3],
        )
        if next_hub_box[0] is not None:
            next_hub_box[0].linear_chain = bool(linear)
        next_state = (streams_pass, post_next, dots_next, next_size, tuple(bases_rest), next_hub_box[0])
        return nh0_next, next_state
    streams = simplehc_group_write_fast(prev_state, prev_outputs)
    return simplehc_group_prepare_fast(streams, next_projection, next_alpha, next_bias, next_size, linear=linear)




@triton.jit
def _simplehc_read_base_raw_fwd_kernel(
    STREAMS, PRE, B0, B1, B2, B3,
    M, N: tl.constexpr, K_GRP: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fused raw read_base without pre-RMSNorm (for sublayers with learned RMSNorm, e.g. MoE)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]

    if N == 4:
        s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        for a in tl.static_range(K_GRP):
            p0 = tl.load(PRE + rows * (K_GRP * 4) + a * 4 + 0, mask=live, other=0.0)[:, None]
            p1 = tl.load(PRE + rows * (K_GRP * 4) + a * 4 + 1, mask=live, other=0.0)[:, None]
            p2 = tl.load(PRE + rows * (K_GRP * 4) + a * 4 + 2, mask=live, other=0.0)[:, None]
            p3 = tl.load(PRE + rows * (K_GRP * 4) + a * 4 + 3, mask=live, other=0.0)[:, None]
            ba = (p0 * s0 + p1 * s1 + p2 * s2 + p3 * s3).to(tl.bfloat16)
            if a == 0:
                tl.store(B0 + rows[:, None] * D + cols[None, :], ba, mask=mask)
            elif a == 1:
                tl.store(B1 + rows[:, None] * D + cols[None, :], ba, mask=mask)
            elif a == 2:
                tl.store(B2 + rows[:, None] * D + cols[None, :], ba, mask=mask)
            elif a == 3:
                tl.store(B3 + rows[:, None] * D + cols[None, :], ba, mask=mask)
    else:
        for a in tl.static_range(K_GRP):
            acc = tl.zeros((ROWS, BD), dtype=tl.float32)
            for j in tl.static_range(N):
                sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                pj = tl.load(PRE + rows * (K_GRP * N) + a * N + j, mask=live, other=0.0)[:, None]
                acc += pj * sj
            ba = acc.to(tl.bfloat16)
            if a == 0:
                tl.store(B0 + rows[:, None] * D + cols[None, :], ba, mask=mask)
            elif a == 1:
                tl.store(B1 + rows[:, None] * D + cols[None, :], ba, mask=mask)
            elif a == 2:
                tl.store(B2 + rows[:, None] * D + cols[None, :], ba, mask=mask)
            elif a == 3:
                tl.store(B3 + rows[:, None] * D + cols[None, :], ba, mask=mask)


@triton.jit
def _simplehc_bwd_k1_raw_kernel(
    STREAMS, G_STREAMS, DB0, DB1, DB2, DB3, PRE, D_STREAMS, DPRE,
    M, N: tl.constexpr, K_GRP: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fused K1 backward for raw prepare (no RMSNorm0): d_pre and d_streams = g_streams + pre^T @ d_base."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    if N == 4 and K_GRP == 2:
        pr00 = tl.load(PRE + rows * 8 + 0, mask=live, other=0.0)[:, None]
        pr01 = tl.load(PRE + rows * 8 + 1, mask=live, other=0.0)[:, None]
        pr02 = tl.load(PRE + rows * 8 + 2, mask=live, other=0.0)[:, None]
        pr03 = tl.load(PRE + rows * 8 + 3, mask=live, other=0.0)[:, None]
        pr10 = tl.load(PRE + rows * 8 + 4, mask=live, other=0.0)[:, None]
        pr11 = tl.load(PRE + rows * 8 + 5, mask=live, other=0.0)[:, None]
        pr12 = tl.load(PRE + rows * 8 + 6, mask=live, other=0.0)[:, None]
        pr13 = tl.load(PRE + rows * 8 + 7, mask=live, other=0.0)[:, None]
        p00 = tl.zeros((ROWS,), dtype=tl.float32); p01 = tl.zeros((ROWS,), dtype=tl.float32)
        p02 = tl.zeros((ROWS,), dtype=tl.float32); p03 = tl.zeros((ROWS,), dtype=tl.float32)
        p10 = tl.zeros((ROWS,), dtype=tl.float32); p11 = tl.zeros((ROWS,), dtype=tl.float32)
        p12 = tl.zeros((ROWS,), dtype=tl.float32); p13 = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            db0 = tl.load(DB0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            db1 = tl.load(DB1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

            s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p00 += tl.sum(db0 * s0, axis=1); p10 += tl.sum(db1 * s0, axis=1)
            ds0 = tl.load(G_STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) + pr00 * db0 + pr10 * db1
            tl.store(D_STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], ds0.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

            s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p01 += tl.sum(db0 * s1, axis=1); p11 += tl.sum(db1 * s1, axis=1)
            ds1 = tl.load(G_STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) + pr01 * db0 + pr11 * db1
            tl.store(D_STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], ds1.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

            s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p02 += tl.sum(db0 * s2, axis=1); p12 += tl.sum(db1 * s2, axis=1)
            ds2 = tl.load(G_STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) + pr02 * db0 + pr12 * db1
            tl.store(D_STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], ds2.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

            s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p03 += tl.sum(db0 * s3, axis=1); p13 += tl.sum(db1 * s3, axis=1)
            ds3 = tl.load(G_STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) + pr03 * db0 + pr13 * db1
            tl.store(D_STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], ds3.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

        tl.store(DPRE + rows * 8 + 0, p00, mask=live); tl.store(DPRE + rows * 8 + 1, p01, mask=live)
        tl.store(DPRE + rows * 8 + 2, p02, mask=live); tl.store(DPRE + rows * 8 + 3, p03, mask=live)
        tl.store(DPRE + rows * 8 + 4, p10, mask=live); tl.store(DPRE + rows * 8 + 5, p11, mask=live)
        tl.store(DPRE + rows * 8 + 6, p12, mask=live); tl.store(DPRE + rows * 8 + 7, p13, mask=live)
    else:
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            db0 = tl.load(DB0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            if K_GRP >= 2:
                db1 = tl.load(DB1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            if K_GRP >= 3:
                db2 = tl.load(DB2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            if K_GRP >= 4:
                db3 = tl.load(DB3 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            for j in tl.static_range(N):
                sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                dsj = tl.load(G_STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                tl.atomic_add(DPRE + rows * (K_GRP * N) + 0 * N + j, tl.sum(db0 * sj, axis=1), mask=live)
                dsj += tl.load(PRE + rows * (K_GRP * N) + 0 * N + j, mask=live, other=0.0)[:, None] * db0
                if K_GRP >= 2:
                    tl.atomic_add(DPRE + rows * (K_GRP * N) + 1 * N + j, tl.sum(db1 * sj, axis=1), mask=live)
                    dsj += tl.load(PRE + rows * (K_GRP * N) + 1 * N + j, mask=live, other=0.0)[:, None] * db1
                if K_GRP >= 3:
                    tl.atomic_add(DPRE + rows * (K_GRP * N) + 2 * N + j, tl.sum(db2 * sj, axis=1), mask=live)
                    dsj += tl.load(PRE + rows * (K_GRP * N) + 2 * N + j, mask=live, other=0.0)[:, None] * db2
                if K_GRP >= 4:
                    tl.atomic_add(DPRE + rows * (K_GRP * N) + 3 * N + j, tl.sum(db3 * sj, axis=1), mask=live)
                    dsj += tl.load(PRE + rows * (K_GRP * N) + 3 * N + j, mask=live, other=0.0)[:, None] * db3
                tl.store(D_STREAMS + (rows[:, None] * N + j) * D + cols[None, :], dsj.to(tl.bfloat16), mask=mask)


class FastSimpleHCPrepareRaw(torch.autograd.Function):
    """Fused SimpleHC prepare returning raw (un-normed) base_0..base_{K-1} for learned-RMSNorm sublayers (MoE)."""

    @staticmethod
    def forward(ctx, streams, projection, alpha, bias, size):
        streams_c = streams if streams.is_contiguous() else streams.contiguous()
        b, t, n, d = streams_c.shape
        m = b * t
        k_tot = n * d
        c = projection.shape[1]
        x2d = streams_c.view(m, k_tot)

        rstd = torch.empty(m, device=streams_c.device, dtype=torch.float32)
        if n <= 4 and m >= 64:
            raw = torch.empty((m, c), device=streams_c.device, dtype=torch.float32)
            bc = max(16, triton.next_power_of_2(c))
            _norm_proj_fwd_1pass_kernel[(triton.cdiv(m, 64), 1)](
                x2d, projection, raw, rstd, m, _F32_EPS,
                K=k_tot, C=c, BM=64, BK=128, BC=bc, num_warps=8, num_stages=3,
            )
        else:
            bk = 2048 if k_tot >= 2048 else (1024 if k_tot >= 1024 else 256)
            _rstd_only_kernel[(triton.cdiv(m, 4),)](x2d, rstd, m, _F32_EPS, K=k_tot, ROWS=4, BK=bk)
            proj_bf = projection if projection.dtype == torch.bfloat16 else projection.to(torch.bfloat16)
            raw = torch.mm(x2d, proj_bf)

        pre = torch.empty((b, t, size, n), device=streams_c.device, dtype=torch.float32)
        post = torch.empty((b, t, size, n), device=streams_c.device, dtype=torch.float32)
        dots = torch.empty((b, t, size, size), device=streams_c.device, dtype=torch.float32)
        rows_g = 16
        _simplehc_gating_fwd_kernel[(triton.cdiv(m, rows_g), 1)](
            raw, rstd, alpha, bias, pre, post, dots, m,
            N=n, K_GRP=size, K_P2=triton.next_power_of_2(size), ROWS=rows_g, num_warps=2,
        )

        b0 = torch.empty((b, t, d), device=streams_c.device, dtype=torch.bfloat16)
        b1 = torch.empty((b, t, d), device=streams_c.device, dtype=torch.bfloat16) if size >= 2 else b0
        b2 = torch.empty((b, t, d), device=streams_c.device, dtype=torch.bfloat16) if size >= 3 else b0
        b3 = torch.empty((b, t, d), device=streams_c.device, dtype=torch.bfloat16) if size >= 4 else b0
        rows_rb, bd_rb, warps_rb = (2, 512, 8) if d >= 512 else (4, (256 if d >= 256 else 128), 4)
        _simplehc_read_base_raw_fwd_kernel[(triton.cdiv(m, rows_rb), triton.cdiv(d, bd_rb))](
            streams_c, pre, b0, b1, b2, b3, m,
            N=n, K_GRP=size, D=d, ROWS=rows_rb, BD=bd_rb, num_warps=warps_rb,
        )

        ctx.size = size
        ctx.alpha_shape = alpha.shape
        ctx.bias_shape = bias.shape
        ctx.proj_dtype = projection.dtype
        ctx.alpha_dtype = alpha.dtype
        ctx.bias_dtype = bias.dtype
        ctx.save_for_backward(streams_c, projection, alpha, raw, rstd, pre, post)
        bases = tuple([b0, b1, b2, b3][:size])
        return (streams_c.view_as(streams_c), post, dots, *bases)

    @staticmethod
    def backward(ctx, g_streams, d_post, d_dots, *d_bases):
        streams, projection, alpha, raw, rstd, pre, post = ctx.saved_tensors
        size = ctx.size
        b, t, n, d = streams.shape
        m = b * t
        k_tot = n * d
        c = projection.shape[1]
        x2d = streams.view(m, k_tot)

        gs_c = g_streams if (g_streams is not None and g_streams.is_contiguous()) else (g_streams.contiguous() if g_streams is not None else torch.zeros_like(streams))
        d_post_c = d_post if (d_post is not None and d_post.is_contiguous()) else (d_post.contiguous() if d_post is not None else torch.zeros_like(post))
        d_dots_c = d_dots if (d_dots is not None and d_dots.is_contiguous()) else (d_dots.contiguous() if d_dots is not None else torch.zeros((b, t, size, size), device=streams.device, dtype=torch.float32))

        zero_btd = None
        dbs = []
        for idx in range(4):
            if idx < size and d_bases[idx] is not None:
                db = d_bases[idx]
                dbs.append(db if db.is_contiguous() else db.contiguous())
            elif idx < size:
                if zero_btd is None:
                    zero_btd = torch.zeros((b, t, d), device=streams.device, dtype=streams.dtype)
                dbs.append(zero_btd)
            else:
                dbs.append(dbs[0])

        d_streams = torch.empty_like(streams)
        d_pre = torch.empty((b, t, size, n), device=streams.device, dtype=torch.float32) if (n == 4 and size == 2) else torch.zeros((b, t, size, n), device=streams.device, dtype=torch.float32)
        rows_k1, bd_k1 = 4, (256 if d >= 256 else 128)
        _simplehc_bwd_k1_raw_kernel[(triton.cdiv(m, rows_k1), 1)](
            streams, gs_c, dbs[0], dbs[1], dbs[2], dbs[3], pre, d_streams, d_pre, m,
            N=n, K_GRP=size, D=d, ROWS=rows_k1, BD=bd_k1, num_warps=4,
        )

        d_all = torch.zeros(k_tot * c + 2 * size + c, device=streams.device, dtype=torch.float32)
        d_proj_f32 = d_all[: k_tot * c].view(k_tot, c)
        d_alpha_f32 = d_all[k_tot * c : k_tot * c + 2 * size]
        d_bias_f32 = d_all[k_tot * c + 2 * size :]

        g_scaled = torch.empty((m, c), device=streams.device, dtype=torch.bfloat16)
        coeff = torch.empty(m, device=streams.device, dtype=torch.float32)
        rows_gb = 64 if m >= 4096 else 16
        if n == 4 and size == 4:
            _simplehc_gating_bwd_fast_n4k4_kernel[(triton.cdiv(m, rows_gb), 1)](
                raw, rstd, alpha, pre, post, d_pre, d_post_c, d_dots_c, g_scaled, coeff, d_alpha_f32, d_bias_f32,
                m, 1.0 / k_tot, ROWS=rows_gb, num_warps=2,
            )
        else:
            _simplehc_gating_bwd_kernel[(triton.cdiv(m, rows_gb), 1)](
                raw, rstd, alpha, pre, post, d_pre, d_post_c, d_dots_c, g_scaled, coeff, d_alpha_f32, d_bias_f32,
                m, 1.0 / k_tot, N=n, K_GRP=size, ROWS=rows_gb, num_warps=2,
            )

        bc = max(16, triton.next_power_of_2(c))
        bm, bk, chunk_m = 64, 128, (24 if m >= 4096 else 4)
        _mhc_bwd_k3_dx_add_dproj_kernel[(triton.cdiv(k_tot, bk), triton.cdiv(m, bm * chunk_m))](
            x2d, g_scaled, projection, coeff, d_streams.view(m, k_tot), d_proj_f32, m,
            K=k_tot, C=c, BM=bm, BK=bk, BC=bc, CHUNK_M=chunk_m, num_warps=4, num_stages=3,
        )

        d_proj = d_proj_f32 if ctx.proj_dtype == torch.float32 else d_proj_f32.to(ctx.proj_dtype)
        d_alpha = d_alpha_f32.view(ctx.alpha_shape) if ctx.alpha_dtype == torch.float32 else d_alpha_f32.view(ctx.alpha_shape).to(ctx.alpha_dtype)
        d_bias = d_bias_f32.view(ctx.bias_shape) if ctx.bias_dtype == torch.float32 else d_bias_f32.view(ctx.bias_shape).to(ctx.bias_dtype)
        return d_streams, d_proj, d_alpha, d_bias, None


def simplehc_group_prepare_raw_fast(
    streams: torch.Tensor,
    projection: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    size: int,
):
    if not can_use_simplehc_fast_triton(streams, projection, alpha, bias, size):
        raise ValueError("fused simplehc_group_prepare_raw preconditions not met")
    if streams.ndim == 3:
        b, t, d = streams.shape
        n = projection.shape[0] // d
        streams_4d = streams[:, :, None, :].expand(b, t, n, d).contiguous()
    else:
        streams_4d = streams
    streams_pass, post, dots, *bases = FastSimpleHCPrepareRaw.apply(
        streams_4d, projection, alpha, bias, size
    )
    state = (streams_pass, post, dots, size, tuple(bases[1:]), None)
    return tuple(bases), dots, state


__all__ = [
    "FastSimpleHCPrepareRaw",
    "simplehc_group_prepare_raw_fast",
    "FastSimpleHCCorrNorm",
    "FastSimpleHCGroupWrite",
    "FastSimpleHCGroupWriteSum",
    "FastSimpleHCPrepare",
    "can_use_simplehc_fast_triton",
    "simplehc_corr_norm_fast",
    "simplehc_group_prepare_fast",
    "simplehc_group_write_fast",
    "simplehc_group_write_sum_fast",
    "simplehc_group_write_and_prepare_next_fast",
    "FastSimpleHCGroupWriteAndPrepareNext",
]

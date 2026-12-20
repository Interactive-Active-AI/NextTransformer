"""High-performance fused Triton kernels for Manifold-Constrained Hyper-Connections (mHC).

Provides CUDA-parity (BF16) fused implementations that eliminate small-matrix BMMs,
intermediate HBM materializations, and redundant passes over the N-stream residual tensor.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flash_residuals.ops.common._primitives import _bf
from flash_residuals.utils.precision import MAX_ROW, is_cuda_bf16

_F32_EPS = torch.finfo(torch.float32).eps


@triton.jit
def _rstd_only_kernel(
    X, RSTD, M, EPS,
    K: tl.constexpr, ROWS: tl.constexpr, BK: tl.constexpr,
):
    """Compute reciprocal RMS per token row without materializing normalized outputs."""
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * ROWS + tl.arange(0, ROWS)
    live = rows < M
    acc = tl.zeros((ROWS,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        cols = k0 + tl.arange(0, BK)
        mask = live[:, None] & (cols < K)[None, :]
        x = tl.load(X + rows[:, None] * K + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(x * x, axis=1)
    rstd = tl.rsqrt(acc * (1.0 / K) + EPS)
    tl.store(RSTD + rows, rstd, mask=live)


@triton.jit
def _norm_proj_fwd_1pass_kernel(
    X, W, RAW_OUT, RSTD_OUT,
    M, EPS, K: tl.constexpr, C: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr, BC: tl.constexpr,
):
    """Single-pass fused rstd + (x @ W): reads the flattened streams once with evict_first."""
    pid_m = tl.program_id(0).to(tl.int64)
    rm = pid_m * BM + tl.arange(0, BM)
    rc = tl.arange(0, BC)
    mask_m = rm < M
    mask_c = rc < C

    acc = tl.zeros((BM, BC), dtype=tl.float32)
    ssq = tl.zeros((BM,), dtype=tl.float32)

    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        mask_k = rk < K
        x = tl.load(X + rm[:, None] * K + rk[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0, eviction_policy="evict_first")
        w = tl.load(W + rk[:, None] * C + rc[None, :], mask=mask_k[:, None] & mask_c[None, :], other=0.0).to(tl.bfloat16)
        xf = x.to(tl.float32)
        ssq += tl.sum(xf * xf, axis=1)
        acc = tl.dot(x, w, acc=acc, out_dtype=tl.float32)

    rstd = tl.rsqrt(ssq * (1.0 / K) + EPS)
    tl.store(RSTD_OUT + rm, rstd, mask=mask_m)
    tl.store(RAW_OUT + rm[:, None] * C + rc[None, :], acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_c[None, :])


@triton.jit
def _norm_proj_bwd_dx_kernel(
    X, G_SCALED, W, COEFF, DX,
    M, K, C,
    BM: tl.constexpr, BK: tl.constexpr, BC: tl.constexpr,
):
    """Fused NormProj backward dx = g_scaled @ W.T - coeff[:, None] * x."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    rm = pid_m * BM + tl.arange(0, BM)
    rk = pid_k * BK + tl.arange(0, BK)
    rc = tl.arange(0, BC)
    mask_m = rm < M
    mask_k = rk < K
    mask_c = rc < C

    g = tl.load(G_SCALED + rm[:, None] * C + rc[None, :], mask=mask_m[:, None] & mask_c[None, :], other=0.0)
    w = tl.load(W + rk[:, None] * C + rc[None, :], mask=mask_k[:, None] & mask_c[None, :], other=0.0)
    du = tl.dot(g, tl.trans(w), out_dtype=tl.float32)

    coeff = tl.load(COEFF + rm, mask=mask_m, other=0.0)[:, None]
    mask_mk = mask_m[:, None] & mask_k[None, :]
    x = tl.load(X + rm[:, None] * K + rk[None, :], mask=mask_mk, other=0.0).to(tl.float32)
    dx = du - coeff * x
    tl.store(DX + rm[:, None] * K + rk[None, :], dx.to(tl.bfloat16), mask=mask_mk)


@triton.jit
def _norm_proj_bwd_dx_add_kernel(
    X, G_SCALED, W, COEFF, DSTREAMS,
    M, K, C,
    BM: tl.constexpr, BK: tl.constexpr, BC: tl.constexpr,
):
    """Fused in-place DSTREAMS += g_scaled @ W.T - coeff[:, None] * x."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    rm = pid_m * BM + tl.arange(0, BM)
    rk = pid_k * BK + tl.arange(0, BK)
    rc = tl.arange(0, BC)
    mask_m = rm < M
    mask_k = rk < K
    mask_c = rc < C

    g = tl.load(G_SCALED + rm[:, None] * C + rc[None, :], mask=mask_m[:, None] & mask_c[None, :], other=0.0)
    w = tl.load(W + rk[:, None] * C + rc[None, :], mask=mask_k[:, None] & mask_c[None, :], other=0.0)
    du = tl.dot(g, tl.trans(w), out_dtype=tl.float32)

    coeff = tl.load(COEFF + rm, mask=mask_m, other=0.0)[:, None]
    mask_mk = mask_m[:, None] & mask_k[None, :]
    x = tl.load(X + rm[:, None] * K + rk[None, :], mask=mask_mk, other=0.0).to(tl.float32)
    cur = tl.load(DSTREAMS + rm[:, None] * K + rk[None, :], mask=mask_mk, other=0.0).to(tl.float32)
    out = cur + (du - coeff * x)
    tl.store(DSTREAMS + rm[:, None] * K + rk[None, :], out.to(tl.bfloat16), mask=mask_mk)


@triton.jit
def _fast_sk_iter_fwd(a):
    """Base-2 log-domain Sinkhorn-Knopp step: column normalize (axis=1) then row normalize (axis=2)."""
    mc = tl.max(a, axis=1, keep_dims=True)
    cc = a - mc
    ec = tl.math.exp2(cc)
    sc = tl.sum(ec, axis=1, keep_dims=True)
    ac = cc - tl.math.log2(sc)

    mr = tl.max(ac, axis=2, keep_dims=True)
    cr = ac - mr
    er = tl.math.exp2(cr)
    sr = tl.sum(er, axis=2, keep_dims=True)
    ar = cr - tl.math.log2(sr)
    return ar, ec / sc, er / sr


@triton.jit
def _fast_sk_iter_bwd(da, pc, pr):
    """Reverse of row normalize (axis=2) then column normalize (axis=1)."""
    da = da - pr * tl.sum(da, axis=2, keep_dims=True)
    da = da - pc * tl.sum(da, axis=1, keep_dims=True)
    return da


@triton.jit
def _fast_mhc_gating_sk_fwd(
    RAW, RSTD, BIAS, GATES, PRE, POST, RES,
    M, ITERS, N: tl.constexpr, ROWS: tl.constexpr,
):
    """Fused (raw * rstd) + gating + base-2 log-domain Sinkhorn-Knopp forward."""
    C: tl.constexpr = 2 * N + N * N
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    r = tl.load(RSTD + rows, mask=live, other=0.0)
    g0 = tl.load(GATES + 0)
    g1 = tl.load(GATES + 1)
    g2 = tl.load(GATES + 2)
    idx = tl.arange(0, N)
    mask_n = live[:, None]

    lp = tl.load(RAW + rows[:, None] * C + idx[None, :], mask=mask_n, other=0.0).to(tl.float32) * r[:, None]
    bp = tl.load(BIAS + idx)[None, :]
    pre = tl.sigmoid(g0 * lp + bp)
    tl.store(PRE + rows[:, None] * N + idx[None, :], pre, mask=mask_n)

    lpo = tl.load(RAW + rows[:, None] * C + (N + idx)[None, :], mask=mask_n, other=0.0).to(tl.float32) * r[:, None]
    bpo = tl.load(BIAS + N + idx)[None, :]
    post = 2.0 * tl.sigmoid(g1 * lpo + bpo)
    tl.store(POST + rows[:, None] * N + idx[None, :], post, mask=mask_n)

    flat_ij = idx[:, None] * N + idx[None, :]
    mask_nn = live[:, None, None]
    lr = tl.load(RAW + rows[:, None, None] * C + (2 * N + flat_ij)[None, :, :], mask=mask_nn, other=0.0).to(tl.float32) * r[:, None, None]
    br = tl.load(BIAS + 2 * N + flat_ij)[None, :, :]
    a = (g2 * lr + br) * 1.4426950408889634
    for _ in range(ITERS):
        a, _pc, _pr = _fast_sk_iter_fwd(a)
    tl.store(RES + rows[:, None, None] * (N * N) + flat_ij[None, :, :], tl.math.exp2(a), mask=mask_nn)


def _get_sk_scratch(device: torch.device, numel: int) -> torch.Tensor:
    # The caching allocator handles stream ordering and graph-pool lifetime.
    # Sharing a mutable tensor by device races concurrent backwards and may
    # leave a captured graph pointing to freed storage after a resize.
    # Sinkhorn normalization must cancel a constant upstream gradient.
    # BF16 probabilities leave a spurious residual after each iteration.
    return torch.empty(numel, device=device, dtype=torch.float32)


@triton.jit
def _sk_accumulate(base, idx, value, WIDTH: tl.constexpr, PARTIALS: tl.constexpr):
    if PARTIALS:
        tl.store(base + tl.program_id(0).to(tl.int64) * WIDTH + idx, value)
    else:
        tl.atomic_add(base + idx, value)


@triton.jit
def _fast_mhc_gating_sk_bwd_l1(
    RAW, RSTD, BIAS, GATES, PRE, POST, RES, GPRE, GPOST, GRES,
    G_SCALED, COEFF, DBIAS, DGATES, SCRATCH,
    M, ITERS, INV_K, N: tl.constexpr, ROWS: tl.constexpr,
    HAS_PRE: tl.constexpr, HAS_POST: tl.constexpr, HAS_RES: tl.constexpr,
    NEED_BIAS: tl.constexpr, NEED_GATES: tl.constexpr, NEED_COEFF: tl.constexpr,
    PARTIALS: tl.constexpr = False,
):
    """Sinkhorn backward: SCRATCH has (M, ITERS, 2, N, N) layout."""
    C: tl.constexpr = 2 * N + N * N
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    r = tl.load(RSTD + rows, mask=live, other=0.0)
    g0 = tl.load(GATES + 0)
    g1 = tl.load(GATES + 1)
    g2 = tl.load(GATES + 2)
    idx = tl.arange(0, N)
    mask_n = live[:, None]
    off_n = rows[:, None] * N + idx[None, :]

    lp = tl.load(RAW + rows[:, None] * C + idx[None, :], mask=mask_n, other=0.0).to(tl.float32) * r[:, None]
    if HAS_PRE:
        pre = tl.load(PRE + off_n, mask=mask_n, other=0.0)
        gp = tl.load(GPRE + off_n, mask=mask_n, other=0.0)
        dup = tl.where(mask_n, gp * pre * (1.0 - pre), 0.0)
    else:
        dup = tl.zeros((ROWS, N), dtype=tl.float32)
    dl_p = dup * g0
    tl.store(G_SCALED + rows[:, None] * C + idx[None, :], (dl_p * r[:, None]).to(tl.bfloat16), mask=mask_n)
    if NEED_COEFF:
        dot_gy = tl.sum(dl_p * lp, axis=1)
    if NEED_BIAS:
        _sk_accumulate(DBIAS, idx, tl.sum(dup, axis=0), C, PARTIALS)
    if NEED_GATES:
        _sk_accumulate(DGATES, 0, tl.sum(dup * lp), 3, PARTIALS)

    lpo = tl.load(RAW + rows[:, None] * C + (N + idx)[None, :], mask=mask_n, other=0.0).to(tl.float32) * r[:, None]
    if HAS_POST:
        ypo = tl.load(POST + off_n, mask=mask_n, other=0.0) * 0.5
        gpo = tl.load(GPOST + off_n, mask=mask_n, other=0.0)
        dupo = tl.where(mask_n, (gpo * 2.0) * ypo * (1.0 - ypo), 0.0)
    else:
        dupo = tl.zeros((ROWS, N), dtype=tl.float32)
    dl_po = dupo * g1
    tl.store(G_SCALED + rows[:, None] * C + (N + idx)[None, :], (dl_po * r[:, None]).to(tl.bfloat16), mask=mask_n)
    if NEED_COEFF:
        dot_gy += tl.sum(dl_po * lpo, axis=1)
    if NEED_BIAS:
        _sk_accumulate(DBIAS, N + idx, tl.sum(dupo, axis=0), C, PARTIALS)
    if NEED_GATES:
        _sk_accumulate(DGATES, 1, tl.sum(dupo * lpo), 3, PARTIALS)

    flat_ij = idx[:, None] * N + idx[None, :]
    mask_nn = live[:, None, None]
    elem_nn = rows[:, None, None] * (N * N) + flat_ij[None, :, :]
    lr = tl.load(RAW + rows[:, None, None] * C + (2 * N + flat_ij)[None, :, :], mask=mask_nn, other=0.0).to(tl.float32) * r[:, None, None]
    if HAS_RES:
        a = (g2 * lr + tl.load(BIAS + 2 * N + flat_ij)[None, :, :]) * 1.4426950408889634
        gr = tl.load(GRES + elem_nn, mask=mask_nn, other=0.0)
        res = tl.load(RES + elem_nn, mask=mask_nn, other=0.0)
        da = gr * res
        nn = N * N
        base_m = rows[:, None, None] * (ITERS * 2 * nn) + flat_ij[None, :, :]
        for it in range(ITERS):
            a, pc, pr = _fast_sk_iter_fwd(a)
            off = base_m + it * (2 * nn)
            tl.store(SCRATCH + off, pc, mask=mask_nn)
            tl.store(SCRATCH + off + nn, pr, mask=mask_nn)
        for rev in range(ITERS):
            it = ITERS - 1 - rev
            off = base_m + it * (2 * nn)
            pr = tl.load(SCRATCH + off + nn, mask=mask_nn, other=0.0).to(tl.float32)
            pc = tl.load(SCRATCH + off, mask=mask_nn, other=0.0).to(tl.float32)
            da = _fast_sk_iter_bwd(da, pc, pr)
        da = tl.where(mask_nn, da, 0.0)
    else:
        da = tl.zeros((ROWS, N, N), dtype=tl.float32)

    dl_r = da * g2
    tl.store(G_SCALED + rows[:, None, None] * C + (2 * N + flat_ij)[None, :, :], (dl_r * r[:, None, None]).to(tl.bfloat16), mask=mask_nn)
    if NEED_COEFF:
        dot_gy += tl.sum(tl.sum(dl_r * lr, axis=2), axis=1)
        tl.store(COEFF + rows, (r * r * INV_K) * dot_gy, mask=live)
    if NEED_BIAS:
        _sk_accumulate(DBIAS, 2 * N + flat_ij, tl.sum(da, axis=0), C, PARTIALS)
    if NEED_GATES:
        _sk_accumulate(DGATES, 2, tl.sum(da * lr), 3, PARTIALS)


@triton.jit
def _mhc_read_mix_fwd_kernel(
    STREAMS, PRE, RES, LAYER_IN, MIXED,
    M,
    N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Single-pass fused mHC read mix: loads streams once, writes layer_input and contiguous mixed."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]

    if N == 4:
        s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

        p0 = tl.load(PRE + rows * 4 + 0, mask=live, other=0.0).to(tl.float32)[:, None]
        p1 = tl.load(PRE + rows * 4 + 1, mask=live, other=0.0).to(tl.float32)[:, None]
        p2 = tl.load(PRE + rows * 4 + 2, mask=live, other=0.0).to(tl.float32)[:, None]
        p3 = tl.load(PRE + rows * 4 + 3, mask=live, other=0.0).to(tl.float32)[:, None]
        li = p0 * s0 + p1 * s1 + p2 * s2 + p3 * s3
        tl.store(LAYER_IN + rows[:, None] * D + cols[None, :], li.to(tl.bfloat16), mask=mask)

        for i in tl.static_range(4):
            r0 = tl.load(RES + (rows * 4 + i) * 4 + 0, mask=live, other=0.0).to(tl.float32)[:, None]
            r1 = tl.load(RES + (rows * 4 + i) * 4 + 1, mask=live, other=0.0).to(tl.float32)[:, None]
            r2 = tl.load(RES + (rows * 4 + i) * 4 + 2, mask=live, other=0.0).to(tl.float32)[:, None]
            r3 = tl.load(RES + (rows * 4 + i) * 4 + 3, mask=live, other=0.0).to(tl.float32)[:, None]
            mi = r0 * s0 + r1 * s1 + r2 * s2 + r3 * s3
            tl.store(MIXED + (rows[:, None] * 4 + i) * D + cols[None, :], mi.to(tl.bfloat16), mask=mask)
    else:
        li = tl.zeros((ROWS, BD), dtype=tl.float32)
        for j in tl.static_range(N):
            sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            pj = tl.load(PRE + rows * N + j, mask=live, other=0.0).to(tl.float32)[:, None]
            li += pj * sj
        tl.store(LAYER_IN + rows[:, None] * D + cols[None, :], li.to(tl.bfloat16), mask=mask)
        for i in tl.static_range(N):
            mi = tl.zeros((ROWS, BD), dtype=tl.float32)
            for j in tl.static_range(N):
                sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                rij = tl.load(RES + (rows * N + i) * N + j, mask=live, other=0.0).to(tl.float32)[:, None]
                mi += rij * sj
            tl.store(MIXED + (rows[:, None] * N + i) * D + cols[None, :], mi.to(tl.bfloat16), mask=mask)


@triton.jit
def _mhc_read_mix_bwd_dstreams_kernel(
    GH, GM, PRE, RES, DSTREAMS,
    M,
    N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    HAS_H: tl.constexpr, HAS_M: tl.constexpr,
):
    """Single-pass d_streams[m, j, d] = pre[m, j]*g_h[m, d] + sum_i res[m, i, j]*g_mixed[m, i, d]."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]

    if HAS_H:
        gh = tl.load(GH + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    else:
        gh = tl.zeros((ROWS, BD), dtype=tl.float32)

    if N == 4:
        if HAS_M:
            gm0 = tl.load(GM + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            gm1 = tl.load(GM + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            gm2 = tl.load(GM + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            gm3 = tl.load(GM + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        for j in tl.static_range(4):
            acc = tl.zeros((ROWS, BD), dtype=tl.float32)
            if HAS_H:
                pj = tl.load(PRE + rows * 4 + j, mask=live, other=0.0).to(tl.float32)[:, None]
                acc += pj * gh
            if HAS_M:
                r0j = tl.load(RES + (rows * 4 + 0) * 4 + j, mask=live, other=0.0).to(tl.float32)[:, None]
                r1j = tl.load(RES + (rows * 4 + 1) * 4 + j, mask=live, other=0.0).to(tl.float32)[:, None]
                r2j = tl.load(RES + (rows * 4 + 2) * 4 + j, mask=live, other=0.0).to(tl.float32)[:, None]
                r3j = tl.load(RES + (rows * 4 + 3) * 4 + j, mask=live, other=0.0).to(tl.float32)[:, None]
                acc += r0j * gm0 + r1j * gm1 + r2j * gm2 + r3j * gm3
            tl.store(DSTREAMS + (rows[:, None] * 4 + j) * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)
    else:
        for j in tl.static_range(N):
            acc = tl.zeros((ROWS, BD), dtype=tl.float32)
            if HAS_H:
                pj = tl.load(PRE + rows * N + j, mask=live, other=0.0).to(tl.float32)[:, None]
                acc += pj * gh
            if HAS_M:
                for i in tl.static_range(N):
                    gmi = tl.load(GM + (rows[:, None] * N + i) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                    rij = tl.load(RES + (rows * N + i) * N + j, mask=live, other=0.0).to(tl.float32)[:, None]
                    acc += rij * gmi
            tl.store(DSTREAMS + (rows[:, None] * N + j) * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _mhc_read_mix_bwd_dpre_dres_kernel(
    STREAMS, GH, GM, DPRE, DRES,
    M,
    N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    HAS_H: tl.constexpr, HAS_M: tl.constexpr,
):
    """Fused reduction over D for d_pre[m, j] and d_res[m, i, j] (specialized for N=2 and N=4)."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M
    ROUNDS: tl.constexpr = (D + BD - 1) // BD

    if N == 4:
        dp0 = tl.zeros((ROWS,), dtype=tl.float32)
        dp1 = tl.zeros((ROWS,), dtype=tl.float32)
        dp2 = tl.zeros((ROWS,), dtype=tl.float32)
        dp3 = tl.zeros((ROWS,), dtype=tl.float32)
        dr00 = tl.zeros((ROWS,), dtype=tl.float32); dr01 = tl.zeros((ROWS,), dtype=tl.float32)
        dr02 = tl.zeros((ROWS,), dtype=tl.float32); dr03 = tl.zeros((ROWS,), dtype=tl.float32)
        dr10 = tl.zeros((ROWS,), dtype=tl.float32); dr11 = tl.zeros((ROWS,), dtype=tl.float32)
        dr12 = tl.zeros((ROWS,), dtype=tl.float32); dr13 = tl.zeros((ROWS,), dtype=tl.float32)
        dr20 = tl.zeros((ROWS,), dtype=tl.float32); dr21 = tl.zeros((ROWS,), dtype=tl.float32)
        dr22 = tl.zeros((ROWS,), dtype=tl.float32); dr23 = tl.zeros((ROWS,), dtype=tl.float32)
        dr30 = tl.zeros((ROWS,), dtype=tl.float32); dr31 = tl.zeros((ROWS,), dtype=tl.float32)
        dr32 = tl.zeros((ROWS,), dtype=tl.float32); dr33 = tl.zeros((ROWS,), dtype=tl.float32)

        for r in range(ROUNDS):
            cols = r * BD + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if HAS_H:
                gh = tl.load(GH + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                dp0 += tl.sum(gh * s0, axis=1)
                dp1 += tl.sum(gh * s1, axis=1)
                dp2 += tl.sum(gh * s2, axis=1)
                dp3 += tl.sum(gh * s3, axis=1)
            if HAS_M:
                gm0 = tl.load(GM + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                dr00 += tl.sum(gm0 * s0, axis=1); dr01 += tl.sum(gm0 * s1, axis=1)
                dr02 += tl.sum(gm0 * s2, axis=1); dr03 += tl.sum(gm0 * s3, axis=1)
                gm1 = tl.load(GM + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                dr10 += tl.sum(gm1 * s0, axis=1); dr11 += tl.sum(gm1 * s1, axis=1)
                dr12 += tl.sum(gm1 * s2, axis=1); dr13 += tl.sum(gm1 * s3, axis=1)
                gm2 = tl.load(GM + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                dr20 += tl.sum(gm2 * s0, axis=1); dr21 += tl.sum(gm2 * s1, axis=1)
                dr22 += tl.sum(gm2 * s2, axis=1); dr23 += tl.sum(gm2 * s3, axis=1)
                gm3 = tl.load(GM + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                dr30 += tl.sum(gm3 * s0, axis=1); dr31 += tl.sum(gm3 * s1, axis=1)
                dr32 += tl.sum(gm3 * s2, axis=1); dr33 += tl.sum(gm3 * s3, axis=1)

        if HAS_H:
            tl.store(DPRE + rows * 4 + 0, dp0, mask=live)
            tl.store(DPRE + rows * 4 + 1, dp1, mask=live)
            tl.store(DPRE + rows * 4 + 2, dp2, mask=live)
            tl.store(DPRE + rows * 4 + 3, dp3, mask=live)
        if HAS_M:
            tl.store(DRES + (rows * 4 + 0) * 4 + 0, dr00, mask=live)
            tl.store(DRES + (rows * 4 + 0) * 4 + 1, dr01, mask=live)
            tl.store(DRES + (rows * 4 + 0) * 4 + 2, dr02, mask=live)
            tl.store(DRES + (rows * 4 + 0) * 4 + 3, dr03, mask=live)
            tl.store(DRES + (rows * 4 + 1) * 4 + 0, dr10, mask=live)
            tl.store(DRES + (rows * 4 + 1) * 4 + 1, dr11, mask=live)
            tl.store(DRES + (rows * 4 + 1) * 4 + 2, dr12, mask=live)
            tl.store(DRES + (rows * 4 + 1) * 4 + 3, dr13, mask=live)
            tl.store(DRES + (rows * 4 + 2) * 4 + 0, dr20, mask=live)
            tl.store(DRES + (rows * 4 + 2) * 4 + 1, dr21, mask=live)
            tl.store(DRES + (rows * 4 + 2) * 4 + 2, dr22, mask=live)
            tl.store(DRES + (rows * 4 + 2) * 4 + 3, dr23, mask=live)
            tl.store(DRES + (rows * 4 + 3) * 4 + 0, dr30, mask=live)
            tl.store(DRES + (rows * 4 + 3) * 4 + 1, dr31, mask=live)
            tl.store(DRES + (rows * 4 + 3) * 4 + 2, dr32, mask=live)
            tl.store(DRES + (rows * 4 + 3) * 4 + 3, dr33, mask=live)
    elif N == 2:
        dp0 = tl.zeros((ROWS,), dtype=tl.float32)
        dp1 = tl.zeros((ROWS,), dtype=tl.float32)
        dr00 = tl.zeros((ROWS,), dtype=tl.float32); dr01 = tl.zeros((ROWS,), dtype=tl.float32)
        dr10 = tl.zeros((ROWS,), dtype=tl.float32); dr11 = tl.zeros((ROWS,), dtype=tl.float32)

        for r in range(ROUNDS):
            cols = r * BD + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            s0 = tl.load(STREAMS + (rows[:, None] * 2 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(STREAMS + (rows[:, None] * 2 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            if HAS_H:
                gh = tl.load(GH + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                dp0 += tl.sum(gh * s0, axis=1)
                dp1 += tl.sum(gh * s1, axis=1)
            if HAS_M:
                gm0 = tl.load(GM + (rows[:, None] * 2 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                dr00 += tl.sum(gm0 * s0, axis=1); dr01 += tl.sum(gm0 * s1, axis=1)
                gm1 = tl.load(GM + (rows[:, None] * 2 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                dr10 += tl.sum(gm1 * s0, axis=1); dr11 += tl.sum(gm1 * s1, axis=1)

        if HAS_H:
            tl.store(DPRE + rows * 2 + 0, dp0, mask=live)
            tl.store(DPRE + rows * 2 + 1, dp1, mask=live)
        if HAS_M:
            tl.store(DRES + (rows * 2 + 0) * 2 + 0, dr00, mask=live)
            tl.store(DRES + (rows * 2 + 0) * 2 + 1, dr01, mask=live)
            tl.store(DRES + (rows * 2 + 1) * 2 + 0, dr10, mask=live)
            tl.store(DRES + (rows * 2 + 1) * 2 + 1, dr11, mask=live)


@triton.jit
def _fast_hc_write_fwd_kernel(
    RES, OUT, W, Y,
    M, N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fused mHC write: Y[m, j, d] = RES[m, j, d] + W[m, j] * OUT[m, d] (safe when Y aliases RES)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]
    o = tl.load(OUT + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    for j in tl.static_range(N):
        w = tl.load(W + rows * N + j, mask=live, other=0.0).to(tl.float32)[:, None]
        r = tl.load(RES + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        tl.store(Y + (rows[:, None] * N + j) * D + cols[None, :], (r + w * o).to(tl.bfloat16), mask=mask)


@triton.jit
def _fast_hc_write_bwd_kernel(
    G, OUT, W, DOUT, DW,
    M, N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    NEED_OUT: tl.constexpr, NEED_W: tl.constexpr,
):
    """Reduce the full D for each row, matching the BF16 write product in backward."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    if NEED_W and N == 4:
        dw0 = tl.zeros((ROWS,), dtype=tl.float32)
        dw1 = tl.zeros((ROWS,), dtype=tl.float32)
        dw2 = tl.zeros((ROWS,), dtype=tl.float32)
        dw3 = tl.zeros((ROWS,), dtype=tl.float32)
    if NEED_OUT and N == 4:
        w0 = _bf(tl.load(W + rows * 4 + 0, mask=live, other=0.0).to(tl.float32))[:, None]
        w1 = _bf(tl.load(W + rows * 4 + 1, mask=live, other=0.0).to(tl.float32))[:, None]
        w2 = _bf(tl.load(W + rows * 4 + 2, mask=live, other=0.0).to(tl.float32))[:, None]
        w3 = _bf(tl.load(W + rows * 4 + 3, mask=live, other=0.0).to(tl.float32))[:, None]

    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        if NEED_W:
            o = tl.load(OUT + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        if N == 4:
            g0 = tl.load(G + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            g1 = tl.load(G + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            g2 = tl.load(G + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            g3 = tl.load(G + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            if NEED_OUT:
                do = _bf(g0 * w0) + _bf(g1 * w1) + _bf(g2 * w2) + _bf(g3 * w3)
                tl.store(DOUT + rows[:, None] * D + cols[None, :], do.to(tl.bfloat16), mask=mask)
            if NEED_W:
                dw0 += tl.sum((g0 * o).to(tl.bfloat16).to(tl.float32), axis=1)
                dw1 += tl.sum((g1 * o).to(tl.bfloat16).to(tl.float32), axis=1)
                dw2 += tl.sum((g2 * o).to(tl.bfloat16).to(tl.float32), axis=1)
                dw3 += tl.sum((g3 * o).to(tl.bfloat16).to(tl.float32), axis=1)
        else:
            if NEED_OUT:
                do = tl.zeros((ROWS, BD), dtype=tl.float32)
            for j in tl.static_range(N):
                gj = tl.load(G + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                if NEED_OUT:
                    wj = _bf(tl.load(W + rows * N + j, mask=live, other=0.0).to(tl.float32))[:, None]
                    do += _bf(gj * wj)
                if NEED_W:
                    dwj = tl.sum((gj * o).to(tl.bfloat16).to(tl.float32), axis=1)
                    tl.atomic_add(DW + rows * N + j, dwj, mask=live)
            if NEED_OUT:
                tl.store(DOUT + rows[:, None] * D + cols[None, :], do.to(tl.bfloat16), mask=mask)

    if NEED_W and N == 4:
        tl.store(DW + rows * 4 + 0, dw0.to(tl.bfloat16), mask=live)
        tl.store(DW + rows * 4 + 1, dw1.to(tl.bfloat16), mask=live)
        tl.store(DW + rows * 4 + 2, dw2.to(tl.bfloat16), mask=live)
        tl.store(DW + rows * 4 + 3, dw3.to(tl.bfloat16), mask=live)


def _launch_write_fwd(residual: torch.Tensor, output: torch.Tensor, weights: torch.Tensor, out_buf: torch.Tensor) -> None:
    b, t, n, d = residual.shape
    m = b * t
    if d >= 512:
        rows_w, bd_w, warps_w = 2, 512, 8
    else:
        rows_w, bd_w, warps_w = 4, (256 if d >= 256 else 128), 4
    _fast_hc_write_fwd_kernel[(triton.cdiv(m, rows_w), triton.cdiv(d, bd_w))](
        residual, output, weights, out_buf,
        m, N=n, D=d, ROWS=rows_w, BD=bd_w, num_warps=warps_w,
    )


def _launch_write_bwd(ctx, g: torch.Tensor):
    output, weights = ctx.saved_tensors
    if not g.is_contiguous():
        g = g.contiguous()
    b, t, n, d = g.shape
    m = b * t
    need_res, need_out, need_w = ctx.needs_input_grad
    d_res = g if need_res else None
    d_out = torch.empty_like(output) if need_out else output
    if need_w:
        d_w = (
            torch.empty((b, t, n), device=g.device, dtype=torch.float32)
            if n == 4
            else torch.zeros((b, t, n), device=g.device, dtype=torch.float32)
        )
    else:
        d_w = weights
    if need_out or need_w:
        bd = 256 if d >= 256 else 128
        _fast_hc_write_bwd_kernel[(triton.cdiv(m, 4),)](
            g, output, weights, d_out, d_w,
            m, N=n, D=d, ROWS=4, BD=bd,
            NEED_OUT=need_out, NEED_W=need_w, num_warps=4,
        )
    if need_w and ctx.w_dtype != torch.float32:
        d_w = d_w.to(ctx.w_dtype)
    return d_res, d_out if need_out else None, d_w if need_w else None


class FastHyperWrite(torch.autograd.Function):
    """Out-of-place fused mHC write."""

    @staticmethod
    def forward(ctx, residual, output, weights):
        residual = residual.contiguous()
        output = output.contiguous()
        weights = weights.contiguous()
        y = torch.empty_like(residual)
        _launch_write_fwd(residual, output, weights, y)
        ctx.w_dtype = weights.dtype
        ctx.save_for_backward(output, weights)
        return y

    @staticmethod
    def backward(ctx, g):
        return _launch_write_bwd(ctx, g)


class FastHyperWriteInplace(torch.autograd.Function):
    """In-place fused mHC write mutating `residual` to save one full N-stream activation buffer."""

    @staticmethod
    def forward(ctx, residual, output, weights):
        if not residual.is_contiguous():
            residual = residual.contiguous()
        output = output.contiguous()
        weights = weights.contiguous()
        _launch_write_fwd(residual, output, weights, residual)
        ctx.mark_dirty(residual)
        ctx.w_dtype = weights.dtype
        ctx.save_for_backward(output, weights)
        return residual

    @staticmethod
    def backward(ctx, g):
        return _launch_write_bwd(ctx, g)


class FastMhcRead(torch.autograd.Function):
    """Unified fused mHC read: NormProj + GatingSinkhorn + ReadMix in one autograd.Function."""

    @staticmethod
    def forward(ctx, streams, projection, bias, gates, iterations):
        if not streams.is_contiguous():
            streams = streams.contiguous()
        b, t, n, d = streams.shape
        m = b * t
        k = n * d
        c = projection.shape[1]
        x2d = streams.view(m, k)
        proj_bf = projection.to(torch.bfloat16)

        # 1. Single-pass fused rstd + (x @ W) for n <= 4; two-step fallback for n > 4
        rstd = torch.empty(m, device=streams.device, dtype=torch.float32)
        if n <= 4 and m >= 64:
            raw = torch.empty((m, c), device=streams.device, dtype=torch.bfloat16)
            bc = max(16, triton.next_power_of_2(c))
            _norm_proj_fwd_1pass_kernel[(triton.cdiv(m, 64),)](
                x2d, proj_bf, raw, rstd,
                m, _F32_EPS, K=k, C=c,
                BM=64, BK=128, BC=bc, num_warps=8, num_stages=3,
            )
        else:
            bk = 2048 if k >= 2048 else (1024 if k >= 1024 else 256)
            rows_r = 2 if k >= 4096 else 4
            _rstd_only_kernel[(triton.cdiv(m, rows_r),)](
                x2d, rstd, m, _F32_EPS, K=k, ROWS=rows_r, BK=bk, num_warps=8,
            )
            raw = x2d @ proj_bf

        # 2. Gating + base-2 log-domain Sinkhorn-Knopp (fused raw * rstd)
        rows_sk = 8 if n <= 4 else 4
        warps_sk = 2 if n <= 4 else 4
        pre = torch.empty((b, t, n), device=streams.device, dtype=torch.float32)
        post = torch.empty((b, t, n), device=streams.device, dtype=torch.float32)
        res = torch.empty((b, t, n, n), device=streams.device, dtype=torch.float32)
        _fast_mhc_gating_sk_fwd[(triton.cdiv(m, rows_sk),)](
            raw, rstd, bias, gates, pre, post, res,
            m, iterations, N=n, ROWS=rows_sk, num_warps=warps_sk,
        )

        # 3. Single-pass ReadMix -> layer_input + contiguous mixed
        layer_input = torch.empty((b, t, d), device=streams.device, dtype=torch.bfloat16)
        mixed = torch.empty((b, t, n, d), device=streams.device, dtype=torch.bfloat16)
        if d >= 512:
            rows_rm, bd_rm, warps_rm = 2, 512, 8
        else:
            rows_rm, bd_rm, warps_rm = 4, (256 if d >= 256 else 128), 4
        _mhc_read_mix_fwd_kernel[(triton.cdiv(m, rows_rm), triton.cdiv(d, bd_rm))](
            streams, pre, res, layer_input, mixed,
            m, N=n, D=d, ROWS=rows_rm, BD=bd_rm, num_warps=warps_rm,
        )

        ctx.n = n
        ctx.iterations = iterations
        ctx.proj_dtype = projection.dtype
        ctx.save_for_backward(streams, proj_bf, bias, gates, rstd, raw, pre, post, res)
        return layer_input, mixed, post

    @staticmethod
    def backward(ctx, g_h, g_mixed, g_post):
        streams, proj_bf, bias, gates, rstd, raw, pre, post, res = ctx.saved_tensors
        b, t, n, d = streams.shape
        m = b * t
        k = n * d
        c = proj_bf.shape[1]
        x2d = streams.view(m, k)
        has_h = g_h is not None
        has_m = g_mixed is not None
        has_post = g_post is not None
        gh_c = g_h.contiguous() if has_h else streams
        gm_c = g_mixed.contiguous() if has_m else streams

        need_s, need_proj, need_bias, need_gates, _ = ctx.needs_input_grad
        need_sk_bwd = need_s or need_proj or need_bias or need_gates
        d_streams = None
        d_proj = d_bias = d_gates = None

        # 1. ReadMix backward -> d_streams_mix, d_pre, d_res
        if need_s and (has_h or has_m):
            d_streams = torch.empty_like(streams)
            if d >= 512:
                rows_rm, bd_rm, warps_rm = 2, 512, 8
            else:
                rows_rm, bd_rm, warps_rm = 4, (256 if d >= 256 else 128), 4
            _mhc_read_mix_bwd_dstreams_kernel[(triton.cdiv(m, rows_rm), triton.cdiv(d, bd_rm))](
                gh_c, gm_c, pre, res, d_streams,
                m, N=n, D=d, ROWS=rows_rm, BD=bd_rm, HAS_H=has_h, HAS_M=has_m, num_warps=warps_rm,
            )
        if need_sk_bwd and (has_h or has_m):
            if n in (2, 4):
                d_pre = torch.empty((b, t, n), device=streams.device, dtype=torch.float32) if has_h else pre
                d_res = torch.empty((b, t, n, n), device=streams.device, dtype=torch.float32) if has_m else res
                bd = 256 if d >= 256 else 128
                _mhc_read_mix_bwd_dpre_dres_kernel[(triton.cdiv(m, 4),)](
                    streams, gh_c, gm_c, d_pre, d_res,
                    m, N=n, D=d, ROWS=4, BD=bd, HAS_H=has_h, HAS_M=has_m, num_warps=4,
                )
            else:
                s_2d = streams.view(m, n, d)
                d_pre = torch.bmm(gh_c.view(m, 1, d), s_2d.transpose(1, 2)).view(b, t, n).float() if has_h else pre
                d_res = torch.bmm(gm_c.view(m, n, d), s_2d.transpose(1, 2)).view(b, t, n, n).float() if has_m else res
        else:
            d_pre, d_res = pre, res

        if need_sk_bwd and (has_h or has_m or has_post):
            # 2. GatingSinkhorn backward -> g_scaled (bf16), coeff (fp32), d_bias, d_gates
            rows_sk = 8 if n <= 4 else 4
            warps_sk = 2 if n <= 4 else 4
            g_scaled = torch.empty((m, c), device=streams.device, dtype=torch.bfloat16)
            coeff = torch.empty(m, device=streams.device, dtype=torch.float32) if need_s else rstd
            d_bias_buf = torch.zeros_like(bias) if need_bias else bias
            d_gates_buf = torch.zeros_like(gates) if need_gates else gates
            sk_scratch = _get_sk_scratch(streams.device, m * ctx.iterations * 2 * n * n) if has_m else res
            rows_l1 = 8 if n <= 4 else 4
            warps_l1 = 1 if n <= 4 else 4
            _fast_mhc_gating_sk_bwd_l1[(triton.cdiv(m, rows_l1),)](
                raw, rstd, bias, gates, pre, post, res,
                d_pre, g_post.contiguous() if has_post else post, d_res,
                g_scaled, coeff, d_bias_buf, d_gates_buf, sk_scratch,
                m, ctx.iterations, 1.0 / k, N=n, ROWS=rows_l1,
                HAS_PRE=has_h, HAS_POST=has_post, HAS_RES=has_m,
                NEED_BIAS=need_bias, NEED_GATES=need_gates, NEED_COEFF=need_s,
                num_warps=warps_l1,
            )
            if need_bias:
                d_bias = d_bias_buf
            if need_gates:
                d_gates = d_gates_buf

            # 3. NormProj backward -> d_proj and in-place d_streams += dx
            if need_proj:
                d_proj = (x2d.T @ g_scaled).to(ctx.proj_dtype)
            if need_s:
                bc = max(16, triton.next_power_of_2(c))
                bm, bk = 64, 128
                if d_streams is None:
                    d_streams = torch.empty_like(streams)
                    _norm_proj_bwd_dx_kernel[(triton.cdiv(m, bm), triton.cdiv(k, bk))](
                        x2d, g_scaled, proj_bf, coeff, d_streams.view(m, k),
                        m, k, c, BM=bm, BK=bk, BC=bc, num_warps=4,
                    )
                else:
                    _norm_proj_bwd_dx_add_kernel[(triton.cdiv(m, bm), triton.cdiv(k, bk))](
                        x2d, g_scaled, proj_bf, coeff, d_streams.view(m, k),
                        m, k, c, BM=bm, BK=bk, BC=bc, num_warps=4,
                    )

        return d_streams, d_proj, d_bias, d_gates, None


def can_use_mhc_fast_triton(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    iterations: int,
) -> bool:
    if not is_cuda_bf16(streams) or streams.ndim != 4:
        return False
    b, t, n, d = streams.shape
    c = 2 * n + n * n
    return (
        n in (2, 4, 8) and 0 < d <= MAX_ROW and d % 4 == 0 and b * t > 0
        and isinstance(iterations, int) and iterations >= 1
        and streams.device.index == torch.cuda.current_device()
        and projection.device == bias.device == gates.device == streams.device
        and projection.shape == (n * d, c) and bias.shape == (c,) and gates.shape == (3,)
        and projection.dtype in (torch.float32, torch.bfloat16)
        and bias.dtype == gates.dtype == torch.float32
        and projection.is_contiguous() and bias.is_contiguous() and gates.is_contiguous()
    )


def can_use_mhc_write_fast_triton(
    residual: torch.Tensor,
    output: torch.Tensor,
    weights: torch.Tensor,
    res: torch.Tensor | None = None,
) -> bool:
    if not is_cuda_bf16(residual) or residual.ndim != 4 or not is_cuda_bf16(output):
        return False
    b, t, n, d = residual.shape
    return (
        n in (2, 4, 8) and d > 0 and d % 4 == 0 and b * t > 0
        and residual.device.index == torch.cuda.current_device()
        and output.device == weights.device == residual.device
        and output.shape == (b, t, d) and weights.shape == (b, t, n)
        and weights.dtype in (torch.float32, torch.bfloat16)
        and (res is None or (
            res.device == residual.device and res.shape == (b, t, n, n)
            and res.dtype in (torch.float32, torch.bfloat16)
        ))
    )


def mhc_read_fast(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return FastMhcRead.apply(streams, projection, bias, gates, iterations)


def mhc_write_fast(
    residual: torch.Tensor,
    output: torch.Tensor,
    weights: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    if inplace:
        return FastHyperWriteInplace.apply(residual, output, weights)
    return FastHyperWrite.apply(residual, output, weights)


@triton.jit
def _mhc_read_pre_fwd_kernel(
    STREAMS, PRE, LAYER_IN,
    M, N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Pre-only mHC read: layer_input = sum_j pre[m, j] * streams[m, j, d] (zero mixed write)."""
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
        p0 = tl.load(PRE + rows * 4 + 0, mask=live, other=0.0).to(tl.float32)[:, None]
        p1 = tl.load(PRE + rows * 4 + 1, mask=live, other=0.0).to(tl.float32)[:, None]
        p2 = tl.load(PRE + rows * 4 + 2, mask=live, other=0.0).to(tl.float32)[:, None]
        p3 = tl.load(PRE + rows * 4 + 3, mask=live, other=0.0).to(tl.float32)[:, None]
        li = p0 * s0 + p1 * s1 + p2 * s2 + p3 * s3
    else:
        li = tl.zeros((ROWS, BD), dtype=tl.float32)
        for j in tl.static_range(N):
            sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            pj = tl.load(PRE + rows * N + j, mask=live, other=0.0).to(tl.float32)[:, None]
            li += pj * sj
    tl.store(LAYER_IN + rows[:, None] * D + cols[None, :], li.to(tl.bfloat16), mask=mask)


@triton.jit
def _mhc_mix_write_fwd_kernel(
    STREAMS, RES, OUT, POST, Y,
    M, N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    REDUCE: tl.constexpr = False,
):
    """Fused F_post_res: Y[m, i, d] = sum_j res[m, i, j] * streams[m, j, d] + post[m, i] * out[m, d]."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]

    o = tl.load(OUT + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    # _bf prevents a compiler from folding BF16 rounding into an FP32 FMA.
    # The final layer sums rounded per-stream outputs, not the coefficients.
    if REDUCE:
        acc = tl.zeros((ROWS, BD), dtype=tl.float32)
    if N == 4:
        s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        for i in tl.static_range(4):
            r0 = _bf(tl.load(RES + (rows * 4 + i) * 4 + 0, mask=live, other=0.0).to(tl.float32))[:, None]
            r1 = _bf(tl.load(RES + (rows * 4 + i) * 4 + 1, mask=live, other=0.0).to(tl.float32))[:, None]
            r2 = _bf(tl.load(RES + (rows * 4 + i) * 4 + 2, mask=live, other=0.0).to(tl.float32))[:, None]
            r3 = _bf(tl.load(RES + (rows * 4 + i) * 4 + 3, mask=live, other=0.0).to(tl.float32))[:, None]
            pi = _bf(tl.load(POST + rows * 4 + i, mask=live, other=0.0).to(tl.float32))[:, None]
            mixed = _bf(r0 * s0 + r1 * s1 + r2 * s2 + r3 * s3)
            yi = _bf(mixed + _bf(pi * o))
            if REDUCE:
                acc += yi
            else:
                tl.store(Y + (rows[:, None] * 4 + i) * D + cols[None, :], yi.to(tl.bfloat16), mask=mask)
    else:
        for i in tl.static_range(N):
            pi = _bf(tl.load(POST + rows * N + i, mask=live, other=0.0).to(tl.float32))[:, None]
            mixed = tl.zeros((ROWS, BD), dtype=tl.float32)
            for j in tl.static_range(N):
                sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                rij = _bf(tl.load(RES + (rows * N + i) * N + j, mask=live, other=0.0).to(tl.float32))[:, None]
                mixed += rij * sj
            yi = _bf(_bf(mixed) + _bf(pi * o))
            if REDUCE:
                acc += yi
            else:
                tl.store(Y + (rows[:, None] * N + i) * D + cols[None, :], yi.to(tl.bfloat16), mask=mask)
    if REDUCE:
        tl.store(Y + rows[:, None] * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _mhc_bwd_dstreams_fused_dx_kernel(
    STREAMS, GH, GM, PRE, RES, G_SCALED, PROJ, COEFF, D_STREAMS,
    M, D: tl.constexpr, N: tl.constexpr, C: tl.constexpr,
    BM: tl.constexpr, BD: tl.constexpr, BC: tl.constexpr,
    HAS_H: tl.constexpr, HAS_M: tl.constexpr,
):
    """Fused d_streams = H_res^T @ gm + H_pre * gh + g_scaled @ proj^T - coeff * streams."""
    pid_d = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)

    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_d * BD + tl.arange(0, BD)
    c_idx = tl.arange(0, BC)
    live = rows < M
    d_live = cols < D
    mask = live[:, None] & d_live[None, :]
    g_mask = live[:, None] & (c_idx < C)[None, :]
    p_mask = d_live[:, None] & (c_idx < C)[None, :]

    g_sc = tl.load(G_SCALED + rows[:, None] * C + c_idx[None, :], mask=g_mask, other=0.0)
    coeff = tl.load(COEFF + rows, mask=live, other=0.0)[:, None]
    if HAS_H:
        gh = tl.load(GH + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    for s in tl.static_range(N):
        xs = tl.load(
            STREAMS + (rows[:, None] * N + s) * D + cols[None, :],
            mask=mask, other=0.0, eviction_policy="evict_first",
        ).to(tl.float32)
        mix = -coeff * xs
        if HAS_H:
            ps = tl.load(PRE + rows * N + s, mask=live, other=0.0).to(tl.float32)[:, None]
            mix += ps * gh
        if HAS_M:
            for i in tl.static_range(N):
                gmi = tl.load(GM + (rows[:, None] * N + i) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                ris = tl.load(RES + (rows * N + i) * N + s, mask=live, other=0.0).to(tl.float32)[:, None]
                mix += ris * gmi
        p_s = tl.load(PROJ + (s * D + cols[:, None]) * C + c_idx[None, :], mask=p_mask, other=0.0)
        dx = tl.dot(g_sc, tl.trans(p_s), out_dtype=tl.float32)
        tl.store(D_STREAMS + (rows[:, None] * N + s) * D + cols[None, :], (dx + mix).to(tl.bfloat16), mask=mask)



@triton.jit
def _mhc_bwd_dstreams_dproj_fused_kernel(
    STREAMS, GH, GM, PRE, RES, G_SCALED, PROJ, COEFF, D_STREAMS, D_PROJ,
    M, D: tl.constexpr, C: tl.constexpr,
    BM: tl.constexpr, BD: tl.constexpr, BC: tl.constexpr,
    CHUNK_M: tl.constexpr,
    HAS_H: tl.constexpr, HAS_M: tl.constexpr, NEED_PROJ: tl.constexpr,
):
    """Fused d_streams + d_proj for N=4: eliminates separate streams.T @ g_scaled read (201 MB)."""
    pid_d = tl.program_id(0).to(tl.int64)
    pid_cm = tl.program_id(1).to(tl.int64)
    cols = pid_d * BD + tl.arange(0, BD)
    c_idx = tl.arange(0, BC)
    d_live = cols < D
    p_mask = d_live[:, None] & (c_idx < C)[None, :]

    dp0 = tl.zeros((BD, BC), dtype=tl.float32)
    dp1 = tl.zeros((BD, BC), dtype=tl.float32)
    dp2 = tl.zeros((BD, BC), dtype=tl.float32)
    dp3 = tl.zeros((BD, BC), dtype=tl.float32)

    m_start = pid_cm * (CHUNK_M * BM)
    for cm in range(CHUNK_M):
        rows = m_start + cm * BM + tl.arange(0, BM)
        live = rows < M
        mask = live[:, None] & d_live[None, :]
        g_mask = live[:, None] & (c_idx < C)[None, :]

        g_sc = tl.load(G_SCALED + rows[:, None] * C + c_idx[None, :], mask=g_mask, other=0.0)
        coeff = tl.load(COEFF + rows, mask=live, other=0.0)[:, None]
        if HAS_H:
            gh = tl.load(GH + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)

        for s in tl.static_range(4):
            xs_bf = tl.load(
                STREAMS + (rows[:, None] * 4 + s) * D + cols[None, :],
                mask=mask, other=0.0, eviction_policy="evict_first",
            )
            if NEED_PROJ:
                dp_inc = tl.dot(tl.trans(xs_bf), g_sc, out_dtype=tl.float32)
                if s == 0:
                    dp0 += dp_inc
                elif s == 1:
                    dp1 += dp_inc
                elif s == 2:
                    dp2 += dp_inc
                else:
                    dp3 += dp_inc

            mix = -coeff * xs_bf.to(tl.float32)
            if HAS_H:
                ps = tl.load(PRE + rows * 4 + s, mask=live, other=0.0).to(tl.float32)[:, None]
                mix += ps * gh
            if HAS_M:
                for i in tl.static_range(4):
                    gmi = tl.load(GM + (rows[:, None] * 4 + i) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                    ris = tl.load(RES + (rows * 4 + i) * 4 + s, mask=live, other=0.0).to(tl.float32)[:, None]
                    mix += ris * gmi
            p_s = tl.load(PROJ + (s * D + cols[:, None]) * C + c_idx[None, :], mask=p_mask, other=0.0)
            dx = tl.dot(g_sc, tl.trans(p_s), out_dtype=tl.float32)
            tl.store(D_STREAMS + (rows[:, None] * 4 + s) * D + cols[None, :], (dx + mix).to(tl.bfloat16), mask=mask)

    if NEED_PROJ:
        tl.atomic_add(D_PROJ + (0 * D + cols[:, None]) * C + c_idx[None, :], dp0, mask=p_mask)
        tl.atomic_add(D_PROJ + (1 * D + cols[:, None]) * C + c_idx[None, :], dp1, mask=p_mask)
        tl.atomic_add(D_PROJ + (2 * D + cols[:, None]) * C + c_idx[None, :], dp2, mask=p_mask)
        tl.atomic_add(D_PROJ + (3 * D + cols[:, None]) * C + c_idx[None, :], dp3, mask=p_mask)


class FastMhcReadPre(torch.autograd.Function):
    """Fused mHC read returning (layer_input, streams_passthrough, res, post) without materializing mixed."""

    @staticmethod
    def forward(ctx, streams, projection, bias, gates, iterations):
        if not streams.is_contiguous():
            streams = streams.contiguous()
        b, t, n, d = streams.shape
        m = b * t
        k = n * d
        c = projection.shape[1]
        x2d = streams.view(m, k)
        proj_bf = projection.to(torch.bfloat16)

        rstd = torch.empty(m, device=streams.device, dtype=torch.float32)
        if n <= 4 and m >= 64:
            raw = torch.empty((m, c), device=streams.device, dtype=torch.bfloat16)
            bc = max(16, triton.next_power_of_2(c))
            _norm_proj_fwd_1pass_kernel[(triton.cdiv(m, 64),)](
                x2d, proj_bf, raw, rstd,
                m, _F32_EPS, K=k, C=c,
                BM=64, BK=128, BC=bc, num_warps=8, num_stages=3,
            )
        else:
            bk = 2048 if k >= 2048 else (1024 if k >= 1024 else 256)
            rows_r = 2 if k >= 4096 else 4
            _rstd_only_kernel[(triton.cdiv(m, rows_r),)](
                x2d, rstd, m, _F32_EPS, K=k, ROWS=rows_r, BK=bk, num_warps=8,
            )
            raw = x2d @ proj_bf

        rows_sk = 8 if n <= 4 else 4
        warps_sk = 2 if n <= 4 else 4
        pre = torch.empty((b, t, n), device=streams.device, dtype=torch.float32)
        post = torch.empty((b, t, n), device=streams.device, dtype=torch.float32)
        res = torch.empty((b, t, n, n), device=streams.device, dtype=torch.float32)
        _fast_mhc_gating_sk_fwd[(triton.cdiv(m, rows_sk),)](
            raw, rstd, bias, gates, pre, post, res,
            m, iterations, N=n, ROWS=rows_sk, num_warps=warps_sk,
        )

        layer_input = torch.empty((b, t, d), device=streams.device, dtype=torch.bfloat16)
        if d >= 512:
            rows_rm, bd_rm, warps_rm = 2, 512, 8
        else:
            rows_rm, bd_rm, warps_rm = 4, (256 if d >= 256 else 128), 4
        _mhc_read_pre_fwd_kernel[(triton.cdiv(m, rows_rm), triton.cdiv(d, bd_rm))](
            streams, pre, layer_input,
            m, N=n, D=d, ROWS=rows_rm, BD=bd_rm, num_warps=warps_rm,
        )

        ctx.n = n
        ctx.iterations = iterations
        ctx.proj_dtype = projection.dtype
        ctx.save_for_backward(streams, proj_bf, bias, gates, rstd, raw, pre, post, res)
        ctx.set_materialize_grads(False)
        return layer_input, streams.view_as(streams), res, post

    @staticmethod
    def backward(ctx, g_h, g_mix_out, g_res, g_post):
        # g_mix_out is `g = dL/d(next_streams)` passed directly from FastMhcMixWrite.backward!
        streams, proj_bf, bias, gates, rstd, raw, pre, post, res = ctx.saved_tensors
        b, t, n, d = streams.shape
        m = b * t
        k = n * d
        c = proj_bf.shape[1]
        x2d = streams.view(m, k)
        has_h = g_h is not None
        has_m = g_mix_out is not None
        has_post = g_post is not None
        gh_c = g_h.contiguous() if has_h else streams
        gm_c = (g_mix_out if g_mix_out.is_contiguous() else g_mix_out.contiguous()) if has_m else streams

        need_s, need_proj, need_bias, need_gates, _ = ctx.needs_input_grad
        need_sk_bwd = need_s or need_proj or need_bias or need_gates
        d_streams = None
        d_proj = d_bias = d_gates = None

        if need_sk_bwd and (has_h or has_m):
            if n in (2, 4):
                d_pre = torch.empty((b, t, n), device=streams.device, dtype=torch.float32) if has_h else pre
                d_res = torch.empty((b, t, n, n), device=streams.device, dtype=torch.float32) if has_m else res
                bd = 256 if d >= 256 else 128
                _mhc_read_mix_bwd_dpre_dres_kernel[(triton.cdiv(m, 4),)](
                    streams, gh_c, gm_c, d_pre, d_res,
                    m, N=n, D=d, ROWS=4, BD=bd, HAS_H=has_h, HAS_M=has_m, num_warps=4,
                )
            else:
                s_2d = streams.view(m, n, d)
                d_pre = torch.bmm(gh_c.view(m, 1, d), s_2d.transpose(1, 2)).view(b, t, n).float() if has_h else pre
                d_res = torch.bmm(gm_c.view(m, n, d), s_2d.transpose(1, 2)).view(b, t, n, n).float() if has_m else res
        else:
            d_pre, d_res = pre, res

        # A reference write or direct use of H_res already differentiated
        # the matmul. Only the private paired-write edge carries unmixed g.
        has_res = has_m or g_res is not None
        if g_res is not None:
            d_res = d_res + g_res if has_m else g_res.contiguous()
        if need_sk_bwd and (has_h or has_res or has_post):
            rows_sk = 8 if n <= 4 else 4
            warps_sk = 2 if n <= 4 else 4
            g_scaled = torch.empty((m, c), device=streams.device, dtype=torch.bfloat16)
            coeff = torch.empty(m, device=streams.device, dtype=torch.float32) if need_s else rstd
            if need_bias and need_gates and bias.dtype == gates.dtype:
                d_bg = torch.zeros(c + 3, device=streams.device, dtype=bias.dtype)
                d_bias_buf, d_gates_buf = d_bg[:c], d_bg[c:]
            else:
                d_bias_buf = torch.zeros_like(bias) if need_bias else bias
                d_gates_buf = torch.zeros_like(gates) if need_gates else gates
            sk_scratch = _get_sk_scratch(streams.device, m * ctx.iterations * 2 * n * n) if has_res else res
            rows_l1 = 8 if n <= 4 else 4
            warps_l1 = 1 if n <= 4 else 4
            _fast_mhc_gating_sk_bwd_l1[(triton.cdiv(m, rows_l1),)](
                raw, rstd, bias, gates, pre, post, res,
                d_pre, g_post.contiguous() if has_post else post, d_res,
                g_scaled, coeff, d_bias_buf, d_gates_buf, sk_scratch,
                m, ctx.iterations, 1.0 / k, N=n, ROWS=rows_l1,
                HAS_PRE=has_h, HAS_POST=has_post, HAS_RES=has_res,
                NEED_BIAS=need_bias, NEED_GATES=need_gates, NEED_COEFF=need_s,
                num_warps=warps_l1,
            )
            if need_bias:
                d_bias = d_bias_buf
            if need_gates:
                d_gates = d_gates_buf

            if need_s and need_proj and (has_h or has_m) and n == 4 and m >= 256:
                bc = max(16, triton.next_power_of_2(c))
                bm, bd, chunk_m = 64, 64, (24 if m >= 4096 else 4)
                d_streams = torch.empty_like(streams)
                d_proj_f32 = torch.zeros((k, c), device=streams.device, dtype=torch.float32)
                _mhc_bwd_dstreams_dproj_fused_kernel[(triton.cdiv(d, bd), triton.cdiv(m, bm * chunk_m))](
                    streams, gh_c, gm_c, pre, res, g_scaled, proj_bf, coeff, d_streams, d_proj_f32,
                    m, D=d, C=c, BM=bm, BD=bd, BC=bc, CHUNK_M=chunk_m,
                    HAS_H=has_h, HAS_M=has_m, NEED_PROJ=True, num_warps=4, num_stages=2,
                )
                d_proj = d_proj_f32 if ctx.proj_dtype == torch.float32 else d_proj_f32.to(ctx.proj_dtype)
            else:
                if need_proj:
                    d_proj = (x2d.T @ g_scaled).to(ctx.proj_dtype)
                if need_s:
                    bc = max(16, triton.next_power_of_2(c))
                    d_streams = torch.empty_like(streams)
                    if (has_h or has_m) and n <= 4 and m >= 64:
                        bm, bd = 64, 64
                        _mhc_bwd_dstreams_fused_dx_kernel[(triton.cdiv(d, bd), triton.cdiv(m, bm))](
                            streams, gh_c, gm_c, pre, res, g_scaled, proj_bf, coeff, d_streams,
                            m, D=d, N=n, C=c, BM=bm, BD=bd, BC=bc,
                            HAS_H=has_h, HAS_M=has_m, num_warps=8, num_stages=1,
                        )
                    else:
                        if has_h or has_m:
                            if d >= 512:
                                rows_rm, bd_rm, warps_rm = 2, 512, 8
                            else:
                                rows_rm, bd_rm, warps_rm = 4, (256 if d >= 256 else 128), 4
                            _mhc_read_mix_bwd_dstreams_kernel[(triton.cdiv(m, rows_rm), triton.cdiv(d, bd_rm))](
                                gh_c, gm_c, pre, res, d_streams,
                                m, N=n, D=d, ROWS=rows_rm, BD=bd_rm, HAS_H=has_h, HAS_M=has_m, num_warps=warps_rm,
                            )
                            _norm_proj_bwd_dx_add_kernel[(triton.cdiv(m, 64), triton.cdiv(k, 128))](
                                x2d, g_scaled, proj_bf, coeff, d_streams.view(m, k),
                                m, k, c, BM=64, BK=128, BC=bc, num_warps=4,
                            )
                        else:
                            _norm_proj_bwd_dx_kernel[(triton.cdiv(m, 64), triton.cdiv(k, 128))](
                                x2d, g_scaled, proj_bf, coeff, d_streams.view(m, k),
                                m, k, c, BM=64, BK=128, BC=bc, num_warps=4,
                            )

        return d_streams, d_proj, d_bias, d_gates, None


class FastMhcMixWrite(torch.autograd.Function):
    """Fused F_post_res write: next_streams = H_res @ streams + H_post * out."""

    @staticmethod
    def forward(ctx, streams_pass, res, output, post):
        streams_c = streams_pass if streams_pass.is_contiguous() else streams_pass.contiguous()
        res_c = res if res.is_contiguous() else res.contiguous()
        output_c = output if output.is_contiguous() else output.contiguous()
        post_c = post if post.is_contiguous() else post.contiguous()
        b, t, n, d = streams_c.shape
        m = b * t
        y = torch.empty_like(streams_c)
        if d >= 512:
            rows_w, bd_w, warps_w = 2, 512, 8
        else:
            rows_w, bd_w, warps_w = 4, (256 if d >= 256 else 128), 4
        _mhc_mix_write_fwd_kernel[(triton.cdiv(m, rows_w), triton.cdiv(d, bd_w))](
            streams_c, res_c, output_c, post_c, y, m,
            N=n, D=d, ROWS=rows_w, BD=bd_w, num_warps=warps_w,
        )
        ctx.w_dtype = post_c.dtype
        ctx.save_for_backward(output_c, post_c)
        return y

    @staticmethod
    def backward(ctx, g):
        output, weights = ctx.saved_tensors
        if not g.is_contiguous():
            g = g.contiguous()
        b, t, n, d = g.shape
        m = b * t
        need_s, _need_res, need_out, need_w = ctx.needs_input_grad
        d_out = torch.empty_like(output) if need_out else output
        if need_w:
            d_w = (
                torch.empty((b, t, n), device=g.device, dtype=torch.float32)
                if n == 4
                else torch.zeros((b, t, n), device=g.device, dtype=torch.float32)
            )
        else:
            d_w = weights
        if need_out or need_w:
            if d >= 512:
                rows_wb, bd_wb = 2, 512
            else:
                rows_wb, bd_wb = 4, (256 if d >= 256 else 128)
            _fast_hc_write_bwd_kernel[(triton.cdiv(m, rows_wb), 1)](
                g, output, weights, d_out, d_w, m,
                N=n, D=d, ROWS=rows_wb, BD=bd_wb, NEED_OUT=need_out, NEED_W=need_w, num_warps=4,
            )
        if need_w and ctx.w_dtype != torch.float32:
            d_w = d_w.to(ctx.w_dtype)
        # Pass `g` directly back to FastMhcReadPre.backward via `streams_pass` slot!
        return g if need_s else None, None, d_out if need_out else None, d_w if need_w else None


class _DeferredState(tuple):
    """Public (streams, H_res) plus a private edge for fused read/write backward.

    Passing the public tuple to an ordinary PyTorch op must give normal
    derivatives for both terms. Only paired fast writes can defer the matmul
    derivative to the read kernel via the private streams alias.
    """

    def __new__(cls, streams, res, alias):
        state = super().__new__(cls, (streams, res))
        state._alias = alias
        return state


def mhc_read_pre_fast(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    iterations: int,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    layer_input, streams_pass, res, post = FastMhcReadPre.apply(streams, projection, bias, gates, iterations)
    return layer_input, _DeferredState(streams, res, streams_pass), post


def mhc_mix_write_fast(
    state: tuple[torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    post: torch.Tensor,
) -> torch.Tensor:
    streams, res = state
    if isinstance(state, _DeferredState):
        return FastMhcMixWrite.apply(state._alias, res, output, post)
    # A plain tuple has no paired read. Differentiate the mixing normally.
    mixed = torch.einsum("btij,btjd->btid", res.to(streams.dtype), streams)
    return mhc_write_fast(mixed, output, post)


@triton.jit
def _mhc_read_pre_norm_fwd_kernel(
    STREAMS, PRE, NORM_OUT, RSTD_OUT,
    M, EPS, N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fused pre-read + RMSNorm: norm_out = rms_norm(sum_j pre_j * streams_j) in 1 pass over streams."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]

    if N == 4:
        s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        p0 = _bf(tl.load(PRE + rows * 4 + 0, mask=live, other=0.0).to(tl.float32))[:, None]
        p1 = _bf(tl.load(PRE + rows * 4 + 1, mask=live, other=0.0).to(tl.float32))[:, None]
        p2 = _bf(tl.load(PRE + rows * 4 + 2, mask=live, other=0.0).to(tl.float32))[:, None]
        p3 = _bf(tl.load(PRE + rows * 4 + 3, mask=live, other=0.0).to(tl.float32))[:, None]
        h = p0 * s0 + p1 * s1 + p2 * s2 + p3 * s3
    else:
        h = tl.zeros((ROWS, BD), dtype=tl.float32)
        for j in tl.static_range(N):
            sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            pj = _bf(tl.load(PRE + rows * N + j, mask=live, other=0.0).to(tl.float32))[:, None]
            h += pj * sj

    # The reference contracts BF16 pre and streams, then normalizes its
    # BF16 result in FP32. Keep both rounding points inside the kernel.
    h = _bf(h)
    rstd = tl.rsqrt(tl.sum(h * h, axis=1) * (1.0 / D) + EPS)
    tl.store(RSTD_OUT + rows, rstd, mask=live)
    tl.store(NORM_OUT + rows[:, None] * D + cols[None, :], (h * rstd[:, None]).to(tl.bfloat16), mask=mask)


@triton.jit
def _mhc_rmsnorm_bwd_from_norm_kernel(
    GNORM, NORM_H, RSTD_H, GH_OUT,
    M, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fast RMSNorm backward using saved norm_h and rstd_h: gh = rstd_h * (gn - nh * mean(gn * nh))."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]
    gn = tl.load(GNORM + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    nh = tl.load(NORM_H + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(RSTD_H + rows, mask=live, other=0.0)[:, None]
    dot = tl.sum(gn * nh, axis=1, keep_dims=True) * (1.0 / D)
    gh = rstd * (gn - nh * dot)
    tl.store(GH_OUT + rows[:, None] * D + cols[None, :], gh.to(tl.bfloat16), mask=mask)


class FastMhcReadPreNorm(torch.autograd.Function):
    """Fused mHC pre-read + RMSNorm(layer_input): eliminates sublayer input _rms_fwd!"""

    @staticmethod
    def forward(ctx, streams, projection, bias, gates, iterations):
        if not streams.is_contiguous():
            streams = streams.contiguous()
        b, t, n, d = streams.shape
        m = b * t
        k = n * d
        c = projection.shape[1]
        x2d = streams.view(m, k)
        rstd = torch.empty(m, device=streams.device, dtype=torch.float32)
        if n <= 4 and m >= 64:
            raw = torch.empty((m, c), device=streams.device, dtype=torch.bfloat16)
            bc = max(16, triton.next_power_of_2(c))
            _norm_proj_fwd_1pass_kernel[(triton.cdiv(m, 64), 1)](
                x2d, projection, raw, rstd, m, _F32_EPS,
                K=k, C=c, BM=64, BK=128, BC=bc, num_warps=8, num_stages=3,
            )
        else:
            bk = 2048 if k >= 2048 else (1024 if k >= 1024 else 256)
            rows_r = 2 if k >= 4096 else 4
            _rstd_only_kernel[(triton.cdiv(m, rows_r),)](
                x2d, rstd, m, _F32_EPS, K=k, ROWS=rows_r, BK=bk, num_warps=8,
            )
            raw = x2d @ projection.to(torch.bfloat16)

        rows_sk = 8 if n <= 4 else 4
        warps_sk = 2 if n <= 4 else 4
        pre = torch.empty((b, t, n), device=streams.device, dtype=torch.float32)
        post = torch.empty((b, t, n), device=streams.device, dtype=torch.float32)
        res = torch.empty((b, t, n, n), device=streams.device, dtype=torch.float32)
        _fast_mhc_gating_sk_fwd[(triton.cdiv(m, rows_sk), 1)](
            raw, rstd, bias, gates, pre, post, res, m, iterations,
            N=n, ROWS=rows_sk, num_warps=warps_sk,
        )

        norm_h = torch.empty((b, t, d), device=streams.device, dtype=torch.bfloat16)
        rstd_h = torch.empty(m, device=streams.device, dtype=torch.float32)
        bd_norm = triton.next_power_of_2(d)
        rows_rn = 1 if bd_norm >= 1024 else 4
        warps_rn = 8 if bd_norm >= 1024 else 4
        _mhc_read_pre_norm_fwd_kernel[(triton.cdiv(m, rows_rn), 1)](
            streams, pre, norm_h, rstd_h, m, _F32_EPS,
            N=n, D=d, ROWS=rows_rn, BD=bd_norm, num_warps=warps_rn,
        )

        ctx.n = n
        ctx.iterations = iterations
        ctx.proj_dtype = projection.dtype
        ctx.save_for_backward(streams, projection, bias, gates, rstd, raw, pre, post, res, norm_h, rstd_h)
        ctx.set_materialize_grads(False)
        return norm_h, streams.view_as(streams), res, post

    @staticmethod
    def backward(ctx, g_norm, g_mix_out, g_res, g_post):
        streams, projection, bias, gates, rstd, raw, pre, post, res, norm_h, rstd_h = ctx.saved_tensors
        b, t, n, d = streams.shape
        m = b * t
        k = n * d
        c = projection.shape[1]
        x2d = streams.view(m, k)
        has_h = g_norm is not None
        has_m = g_mix_out is not None
        has_post = g_post is not None

        gm_c = (g_mix_out if g_mix_out.is_contiguous() else g_mix_out.contiguous()) if has_m else streams
        need_s, need_proj, need_bias, need_gates, _ = ctx.needs_input_grad
        need_sk_bwd = need_s or need_proj or need_bias or need_gates
        d_streams = None
        d_proj = d_bias = d_gates = None

        used_k1 = False
        if need_s and need_proj and (has_h or has_m) and n == 4 and m >= 256:
            gn_c = (g_norm if g_norm.is_contiguous() else g_norm.contiguous()) if has_h else norm_h
            d_streams = torch.empty_like(streams)
            d_pre = torch.empty((b, t, n), device=streams.device, dtype=torch.float32) if has_h else pre
            d_res = torch.empty((b, t, n, n), device=streams.device, dtype=torch.float32) if has_m else res
            bd = 256 if d >= 256 else 128
            _mhc_bwd_k1_rmsnorm_dpre_dres_dstreams_mix[(triton.cdiv(m, 4), 1)](
                streams, gn_c, norm_h, rstd_h, gm_c, pre, res, d_streams, d_pre, d_res, m,
                D=d, ROWS=4, BD=bd, HAS_H=has_h, HAS_M=has_m, num_warps=4,
            )
            gh_c = streams
            used_k1 = True
        elif need_sk_bwd and (has_h or has_m) and n == 4 and has_h:
            gn_c = g_norm.contiguous()
            gh_c = torch.empty_like(norm_h)
            d_pre = torch.empty((b, t, n), device=streams.device, dtype=torch.float32)
            d_res = torch.empty((b, t, n, n), device=streams.device, dtype=torch.float32) if has_m else res
            bd = 256 if d >= 256 else 128
            _mhc_rmsnorm_bwd_dpre_dres_kernel[(triton.cdiv(m, 4),)](
                streams, gn_c, norm_h, rstd_h, gm_c, gh_c, d_pre, d_res,
                m, D=d, ROWS=4, BD=bd, HAS_H=True, HAS_M=has_m, num_warps=4,
            )
        else:
            if has_h:
                gn_c = g_norm.contiguous()
                gh_c = torch.empty_like(norm_h)
                bd_norm = triton.next_power_of_2(d)
                rows_rn = 1 if bd_norm >= 1024 else 4
                warps_rn = 8 if bd_norm >= 1024 else 4
                _mhc_rmsnorm_bwd_from_norm_kernel[(triton.cdiv(m, rows_rn),)](
                    gn_c, norm_h, rstd_h, gh_c, m, D=d, ROWS=rows_rn, BD=bd_norm, num_warps=warps_rn,
                )
            else:
                gh_c = streams
            if need_sk_bwd and (has_h or has_m):
                if n in (2, 4):
                    d_pre = torch.empty((b, t, n), device=streams.device, dtype=torch.float32) if has_h else pre
                    d_res = torch.empty((b, t, n, n), device=streams.device, dtype=torch.float32) if has_m else res
                    bd = 256 if d >= 256 else 128
                    _mhc_read_mix_bwd_dpre_dres_kernel[(triton.cdiv(m, 4),)](
                        streams, gh_c, gm_c, d_pre, d_res,
                        m, N=n, D=d, ROWS=4, BD=bd, HAS_H=has_h, HAS_M=has_m, num_warps=4,
                    )
                else:
                    s_2d = streams.view(m, n, d)
                    d_pre = torch.bmm(gh_c.view(m, 1, d), s_2d.transpose(1, 2)).view(b, t, n).float() if has_h else pre
                    d_res = torch.bmm(gm_c.view(m, n, d), s_2d.transpose(1, 2)).view(b, t, n, n).float() if has_m else res
            else:
                d_pre, d_res = pre, res

        # A reference write or direct use of H_res already differentiated
        # the matmul. Only the private paired-write edge carries unmixed g.
        has_res = has_m or g_res is not None
        if g_res is not None:
            d_res = d_res + g_res if has_m else g_res.contiguous()
        if need_sk_bwd and (has_h or has_res or has_post):
            rows_sk = 8 if n <= 4 else 4
            warps_sk = 2 if n <= 4 else 4
            g_scaled = torch.empty((m, c), device=streams.device, dtype=torch.bfloat16)
            coeff = torch.empty(m, device=streams.device, dtype=torch.float32) if need_s else rstd
            # Avoid schedule-dependent FP32 atomics in deterministic mode.
            # Each CTA writes one partial, then PyTorch reduces in a fixed order.
            deterministic = torch.are_deterministic_algorithms_enabled()
            d_proj_f32 = None
            if deterministic:
                blocks = triton.cdiv(m, rows_sk)
                d_bias_buf = bias.new_empty((blocks, c)) if need_bias else bias
                d_gates_buf = gates.new_empty((blocks, 3)) if need_gates else gates
            elif used_k1 and need_bias and need_gates and bias.dtype == torch.float32 and gates.dtype == torch.float32:
                d_all = torch.zeros(k * c + c + 3, device=streams.device, dtype=torch.float32)
                d_proj_f32 = d_all[:k * c].view(k, c)
                d_bias_buf = d_all[k * c:k * c + c]
                d_gates_buf = d_all[k * c + c:]
            elif need_bias and need_gates and bias.dtype == gates.dtype:
                d_bg = torch.zeros(c + 3, device=streams.device, dtype=bias.dtype)
                d_bias_buf, d_gates_buf = d_bg[:c], d_bg[c:]
            else:
                d_bias_buf = torch.zeros_like(bias) if need_bias else bias
                d_gates_buf = torch.zeros_like(gates) if need_gates else gates
            sk_scratch = _get_sk_scratch(streams.device, m * ctx.iterations * 2 * n * n) if has_res else res
            rows_l1 = 8 if n <= 4 else 4
            warps_l1 = 1 if n <= 4 else 4
            gp_c = (g_post if g_post.is_contiguous() else g_post.contiguous()) if has_post else post
            _fast_mhc_gating_sk_bwd_l1[(triton.cdiv(m, rows_l1), 1)](
                raw, rstd, bias, gates, pre, post, res, d_pre, gp_c, d_res, g_scaled, coeff, d_bias_buf,
                d_gates_buf, sk_scratch, m, ctx.iterations, 1.0 / k,
                N=n, ROWS=rows_l1, HAS_PRE=has_h, HAS_POST=has_post, HAS_RES=has_res, NEED_BIAS=need_bias,
                NEED_GATES=need_gates, NEED_COEFF=need_s, PARTIALS=deterministic, num_warps=warps_l1,
            )
            if need_bias:
                d_bias = d_bias_buf.sum(0) if deterministic else d_bias_buf
            if need_gates:
                d_gates = d_gates_buf.sum(0) if deterministic else d_gates_buf

            if used_k1:
                bc = max(16, triton.next_power_of_2(c))
                bm, bk, chunk_m = 64, 128, (24 if m >= 4096 else 4)
                if deterministic:
                    chunks = triton.cdiv(m, bm * chunk_m)
                    d_proj_f32 = torch.empty((chunks, k, c), device=streams.device, dtype=torch.float32)
                elif d_proj_f32 is None:
                    d_proj_f32 = torch.zeros((k, c), device=streams.device, dtype=torch.float32)
                _mhc_bwd_k3_dx_add_dproj_kernel[(triton.cdiv(k, bk), triton.cdiv(m, bm * chunk_m))](
                    x2d, g_scaled, projection, coeff, d_streams.view(m, k), d_proj_f32, m,
                    K=k, C=c, BM=bm, BK=bk, BC=bc, CHUNK_M=chunk_m, PARTIALS=deterministic, num_warps=4, num_stages=3,
                )
                if deterministic:
                    d_proj_f32 = d_proj_f32.sum(0)
                d_proj = d_proj_f32 if ctx.proj_dtype == torch.float32 else d_proj_f32.to(ctx.proj_dtype)
            else:
                proj_bf = projection.to(torch.bfloat16)
                if need_proj:
                    d_proj = (x2d.T @ g_scaled).to(ctx.proj_dtype)
                if need_s:
                    bc = max(16, triton.next_power_of_2(c))
                    d_streams = torch.empty_like(streams)
                    if (has_h or has_m) and n <= 4 and m >= 64:
                        bm, bd = 64, 64
                        _mhc_bwd_dstreams_fused_dx_kernel[(triton.cdiv(d, bd), triton.cdiv(m, bm))](
                            streams, gh_c, gm_c, pre, res, g_scaled, proj_bf, coeff, d_streams,
                            m, D=d, N=n, C=c, BM=bm, BD=bd, BC=bc,
                            HAS_H=has_h, HAS_M=has_m, num_warps=8, num_stages=1,
                        )
                    else:
                        if has_h or has_m:
                            if d >= 512:
                                rows_rm, bd_rm, warps_rm = 2, 512, 8
                            else:
                                rows_rm, bd_rm, warps_rm = 4, (256 if d >= 256 else 128), 4
                            _mhc_read_mix_bwd_dstreams_kernel[(triton.cdiv(m, rows_rm), triton.cdiv(d, bd_rm))](
                                gh_c, gm_c, pre, res, d_streams,
                                m, N=n, D=d, ROWS=rows_rm, BD=bd_rm, HAS_H=has_h, HAS_M=has_m, num_warps=warps_rm,
                            )
                            _norm_proj_bwd_dx_add_kernel[(triton.cdiv(m, 64), triton.cdiv(k, 128))](
                                x2d, g_scaled, proj_bf, coeff, d_streams.view(m, k),
                                m, k, c, BM=64, BK=128, BC=bc, num_warps=4,
                            )
                        else:
                            _norm_proj_bwd_dx_kernel[(triton.cdiv(m, 64), triton.cdiv(k, 128))](
                                x2d, g_scaled, proj_bf, coeff, d_streams.view(m, k),
                                m, k, c, BM=64, BK=128, BC=bc, num_warps=4,
                            )

        return d_streams, d_proj, d_bias, d_gates, None


def mhc_read_pre_norm_fast(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    iterations: int,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    norm_h, streams_pass, res, post = FastMhcReadPreNorm.apply(streams, projection, bias, gates, iterations)
    return norm_h, _DeferredState(streams, res, streams_pass), post


@triton.jit
def _mhc_rmsnorm_bwd_dpre_dres_kernel(
    STREAMS, GNORM, NORM_H, RSTD_H, GM, GH_OUT, DPRE, DRES,
    M, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    HAS_H: tl.constexpr, HAS_M: tl.constexpr,
):
    """Fused RMSNorm backward + d_pre + d_res for N=4: eliminates separate _mhc_rmsnorm_bwd_from_norm_kernel."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    if HAS_H:
        dot_acc = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            gn = tl.load(GNORM + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            nh = tl.load(NORM_H + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            dot_acc += tl.sum(gn * nh, axis=1)
        dot = (dot_acc * (1.0 / D))[:, None]
        rstd = tl.load(RSTD_H + rows, mask=live, other=0.0)[:, None]

    dp0 = tl.zeros((ROWS,), dtype=tl.float32)
    dp1 = tl.zeros((ROWS,), dtype=tl.float32)
    dp2 = tl.zeros((ROWS,), dtype=tl.float32)
    dp3 = tl.zeros((ROWS,), dtype=tl.float32)
    r00 = tl.zeros((ROWS,), dtype=tl.float32); r01 = tl.zeros((ROWS,), dtype=tl.float32)
    r02 = tl.zeros((ROWS,), dtype=tl.float32); r03 = tl.zeros((ROWS,), dtype=tl.float32)
    r10 = tl.zeros((ROWS,), dtype=tl.float32); r11 = tl.zeros((ROWS,), dtype=tl.float32)
    r12 = tl.zeros((ROWS,), dtype=tl.float32); r13 = tl.zeros((ROWS,), dtype=tl.float32)
    r20 = tl.zeros((ROWS,), dtype=tl.float32); r21 = tl.zeros((ROWS,), dtype=tl.float32)
    r22 = tl.zeros((ROWS,), dtype=tl.float32); r23 = tl.zeros((ROWS,), dtype=tl.float32)
    r30 = tl.zeros((ROWS,), dtype=tl.float32); r31 = tl.zeros((ROWS,), dtype=tl.float32)
    r32 = tl.zeros((ROWS,), dtype=tl.float32); r33 = tl.zeros((ROWS,), dtype=tl.float32)

    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if HAS_H:
            gn = tl.load(GNORM + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            nh = tl.load(NORM_H + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            gh = rstd * (gn - nh * dot)
            tl.store(GH_OUT + rows[:, None] * D + cols[None, :], gh.to(tl.bfloat16), mask=mask)
            dp0 += tl.sum(gh * s0, axis=1)
            dp1 += tl.sum(gh * s1, axis=1)
            dp2 += tl.sum(gh * s2, axis=1)
            dp3 += tl.sum(gh * s3, axis=1)
        if HAS_M:
            g0 = tl.load(GM + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            r00 += tl.sum(g0 * s0, axis=1); r01 += tl.sum(g0 * s1, axis=1)
            r02 += tl.sum(g0 * s2, axis=1); r03 += tl.sum(g0 * s3, axis=1)
            g1 = tl.load(GM + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            r10 += tl.sum(g1 * s0, axis=1); r11 += tl.sum(g1 * s1, axis=1)
            r12 += tl.sum(g1 * s2, axis=1); r13 += tl.sum(g1 * s3, axis=1)
            g2 = tl.load(GM + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            r20 += tl.sum(g2 * s0, axis=1); r21 += tl.sum(g2 * s1, axis=1)
            r22 += tl.sum(g2 * s2, axis=1); r23 += tl.sum(g2 * s3, axis=1)
            g3 = tl.load(GM + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            r30 += tl.sum(g3 * s0, axis=1); r31 += tl.sum(g3 * s1, axis=1)
            r32 += tl.sum(g3 * s2, axis=1); r33 += tl.sum(g3 * s3, axis=1)

    if HAS_H:
        tl.store(DPRE + rows * 4 + 0, dp0, mask=live); tl.store(DPRE + rows * 4 + 1, dp1, mask=live)
        tl.store(DPRE + rows * 4 + 2, dp2, mask=live); tl.store(DPRE + rows * 4 + 3, dp3, mask=live)
    if HAS_M:
        tl.store(DRES + (rows * 4 + 0) * 4 + 0, r00, mask=live); tl.store(DRES + (rows * 4 + 0) * 4 + 1, r01, mask=live)
        tl.store(DRES + (rows * 4 + 0) * 4 + 2, r02, mask=live); tl.store(DRES + (rows * 4 + 0) * 4 + 3, r03, mask=live)
        tl.store(DRES + (rows * 4 + 1) * 4 + 0, r10, mask=live); tl.store(DRES + (rows * 4 + 1) * 4 + 1, r11, mask=live)
        tl.store(DRES + (rows * 4 + 1) * 4 + 2, r12, mask=live); tl.store(DRES + (rows * 4 + 1) * 4 + 3, r13, mask=live)
        tl.store(DRES + (rows * 4 + 2) * 4 + 0, r20, mask=live); tl.store(DRES + (rows * 4 + 2) * 4 + 1, r21, mask=live)
        tl.store(DRES + (rows * 4 + 2) * 4 + 2, r22, mask=live); tl.store(DRES + (rows * 4 + 2) * 4 + 3, r23, mask=live)
        tl.store(DRES + (rows * 4 + 3) * 4 + 0, r30, mask=live); tl.store(DRES + (rows * 4 + 3) * 4 + 1, r31, mask=live)
        tl.store(DRES + (rows * 4 + 3) * 4 + 2, r32, mask=live); tl.store(DRES + (rows * 4 + 3) * 4 + 3, r33, mask=live)


@triton.jit
def _mhc_mix_write_sum_bwd_kernel(
    GSUM, OUT, POST, GEXP, DOUT, DW,
    M, N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    NEED_S: tl.constexpr, NEED_OUT: tl.constexpr, NEED_W: tl.constexpr,
):
    """Fused backward for final-layer mix_write_sum: computes g_exp, d_out, and d_w in 1 pass."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    if NEED_W:
        dot_acc = tl.zeros((ROWS,), dtype=tl.float32)

    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        gs = tl.load(GSUM + rows[:, None] * D + cols[None, :], mask=mask, other=0.0)
        gs_f = gs.to(tl.float32)
        if NEED_S:
            for i in tl.static_range(N):
                tl.store(GEXP + (rows[:, None] * N + i) * D + cols[None, :], gs, mask=mask)
        if NEED_OUT:
            do = tl.zeros((ROWS, BD), dtype=tl.float32)
            for i in tl.static_range(N):
                pi = _bf(tl.load(POST + rows * N + i, mask=live, other=0.0).to(tl.float32))
                do += _bf(gs_f * pi[:, None])
            tl.store(DOUT + rows[:, None] * D + cols[None, :], do.to(tl.bfloat16), mask=mask)
        if NEED_W:
            o = tl.load(OUT + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            # hc_write_ref multiplies and then reduces in the activation dtype.
            dot_acc += tl.sum((gs_f * o).to(tl.bfloat16).to(tl.float32), axis=1)

    if NEED_W:
        for i in tl.static_range(N):
            tl.store(DW + rows * N + i, dot_acc.to(tl.bfloat16), mask=live)


class FastMhcMixWriteSum(torch.autograd.Function):
    """Final-layer fused mix_write + stream reduction returning BF16 [B, T, D]."""

    @staticmethod
    def forward(ctx, streams_pass, res, output, post):
        streams_c = streams_pass if streams_pass.is_contiguous() else streams_pass.contiguous()
        res_c = res if res.is_contiguous() else res.contiguous()
        output_c = output if output.is_contiguous() else output.contiguous()
        post_c = post if post.is_contiguous() else post.contiguous()
        b, t, n, d = streams_c.shape
        m = b * t
        y_sum = torch.empty((b, t, d), device=streams_c.device, dtype=streams_c.dtype)
        rows_w, bd_w, warps_w = (2, 512, 8) if d >= 512 else (4, (256 if d >= 256 else 128), 4)
        _mhc_mix_write_fwd_kernel[(triton.cdiv(m, rows_w), triton.cdiv(d, bd_w))](
            streams_c, res_c, output_c, post_c, y_sum, m,
            N=n, D=d, ROWS=rows_w, BD=bd_w, REDUCE=True, num_warps=warps_w,
        )
        ctx.n = n
        ctx.w_dtype = post_c.dtype
        ctx.save_for_backward(output_c, post_c)
        return y_sum

    @staticmethod
    def backward(ctx, g_sum):
        output, post = ctx.saved_tensors
        g_sum = g_sum if g_sum.is_contiguous() else g_sum.contiguous()
        b, t, d = g_sum.shape
        m = b * t
        n = ctx.n
        need_s, _need_res, need_out, need_w = ctx.needs_input_grad
        g_exp = torch.empty((b, t, n, d), device=g_sum.device, dtype=g_sum.dtype) if need_s else g_sum
        d_out = torch.empty_like(output) if need_out else output
        d_w = torch.empty((b, t, n), device=g_sum.device, dtype=torch.float32) if need_w else post
        if need_s or need_out or need_w:
            rows_wb, bd_wb = (2, 512) if d >= 512 else (4, (256 if d >= 256 else 128))
            _mhc_mix_write_sum_bwd_kernel[(triton.cdiv(m, rows_wb), 1)](
                g_sum, output, post, g_exp, d_out, d_w, m,
                N=n, D=d, ROWS=rows_wb, BD=bd_wb, NEED_S=need_s, NEED_OUT=need_out, NEED_W=need_w, num_warps=4,
            )
        if need_w and ctx.w_dtype != torch.float32:
            d_w = d_w.to(ctx.w_dtype)
        return g_exp if need_s else None, None, d_out if need_out else None, d_w if need_w else None


def mhc_mix_write_sum_fast(
    state: tuple[torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    post: torch.Tensor,
) -> torch.Tensor:
    if isinstance(state, _DeferredState):
        return FastMhcMixWriteSum.apply(state._alias, state[1], output, post)
    return mhc_mix_write_fast(state, output, post).sum(dim=2)


@triton.jit
def _mhc_bwd_k1_rmsnorm_dpre_dres_dstreams_mix(
    STREAMS, GNORM, NORM_H, RSTD_H, GM, PRE, RES, D_STREAMS, DPRE, DRES,
    M, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    HAS_H: tl.constexpr, HAS_M: tl.constexpr,
):
    """Fused K1 (ZERO tl.dot, ZERO gh HBM materialization): computes d_pre, d_res, and d_streams_mix in 1 pass."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    if HAS_H:
        dot_acc = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            gn = tl.load(GNORM + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            nh = tl.load(NORM_H + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            dot_acc += tl.sum(gn * nh, axis=1)
        dot = (dot_acc * (1.0 / D))[:, None]
        rstd = tl.load(RSTD_H + rows, mask=live, other=0.0)[:, None]
        p0 = _bf(tl.load(PRE + rows * 4 + 0, mask=live, other=0.0))[:, None]
        p1 = _bf(tl.load(PRE + rows * 4 + 1, mask=live, other=0.0))[:, None]
        p2 = _bf(tl.load(PRE + rows * 4 + 2, mask=live, other=0.0))[:, None]
        p3 = _bf(tl.load(PRE + rows * 4 + 3, mask=live, other=0.0))[:, None]

    dp0 = tl.zeros((ROWS,), dtype=tl.float32); dp1 = tl.zeros((ROWS,), dtype=tl.float32)
    dp2 = tl.zeros((ROWS,), dtype=tl.float32); dp3 = tl.zeros((ROWS,), dtype=tl.float32)
    r00 = tl.zeros((ROWS,), dtype=tl.float32); r01 = tl.zeros((ROWS,), dtype=tl.float32)
    r02 = tl.zeros((ROWS,), dtype=tl.float32); r03 = tl.zeros((ROWS,), dtype=tl.float32)
    r10 = tl.zeros((ROWS,), dtype=tl.float32); r11 = tl.zeros((ROWS,), dtype=tl.float32)
    r12 = tl.zeros((ROWS,), dtype=tl.float32); r13 = tl.zeros((ROWS,), dtype=tl.float32)
    r20 = tl.zeros((ROWS,), dtype=tl.float32); r21 = tl.zeros((ROWS,), dtype=tl.float32)
    r22 = tl.zeros((ROWS,), dtype=tl.float32); r23 = tl.zeros((ROWS,), dtype=tl.float32)
    r30 = tl.zeros((ROWS,), dtype=tl.float32); r31 = tl.zeros((ROWS,), dtype=tl.float32)
    r32 = tl.zeros((ROWS,), dtype=tl.float32); r33 = tl.zeros((ROWS,), dtype=tl.float32)

    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

        if HAS_H:
            gn = tl.load(GNORM + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            nh = tl.load(NORM_H + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            # Backprop through the two BF16 einsums independently. Rounding
            # only after summing causes a coherent drift across deep stacks.
            gh = _bf(rstd * (gn - nh * dot))
            dp0 += tl.sum(gh * s0, axis=1); dp1 += tl.sum(gh * s1, axis=1)
            dp2 += tl.sum(gh * s2, axis=1); dp3 += tl.sum(gh * s3, axis=1)
        if HAS_M:
            ds0 = tl.zeros((ROWS, BD), dtype=tl.float32); ds1 = tl.zeros((ROWS, BD), dtype=tl.float32)
            ds2 = tl.zeros((ROWS, BD), dtype=tl.float32); ds3 = tl.zeros((ROWS, BD), dtype=tl.float32)

            g0 = tl.load(GM + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            r00 += tl.sum(g0 * s0, axis=1); r01 += tl.sum(g0 * s1, axis=1)
            r02 += tl.sum(g0 * s2, axis=1); r03 += tl.sum(g0 * s3, axis=1)
            ds0 += _bf(tl.load(RES + (rows * 4 + 0) * 4 + 0, mask=live, other=0.0))[:, None] * g0
            ds1 += _bf(tl.load(RES + (rows * 4 + 0) * 4 + 1, mask=live, other=0.0))[:, None] * g0
            ds2 += _bf(tl.load(RES + (rows * 4 + 0) * 4 + 2, mask=live, other=0.0))[:, None] * g0
            ds3 += _bf(tl.load(RES + (rows * 4 + 0) * 4 + 3, mask=live, other=0.0))[:, None] * g0

            g1 = tl.load(GM + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            r10 += tl.sum(g1 * s0, axis=1); r11 += tl.sum(g1 * s1, axis=1)
            r12 += tl.sum(g1 * s2, axis=1); r13 += tl.sum(g1 * s3, axis=1)
            ds0 += _bf(tl.load(RES + (rows * 4 + 1) * 4 + 0, mask=live, other=0.0))[:, None] * g1
            ds1 += _bf(tl.load(RES + (rows * 4 + 1) * 4 + 1, mask=live, other=0.0))[:, None] * g1
            ds2 += _bf(tl.load(RES + (rows * 4 + 1) * 4 + 2, mask=live, other=0.0))[:, None] * g1
            ds3 += _bf(tl.load(RES + (rows * 4 + 1) * 4 + 3, mask=live, other=0.0))[:, None] * g1

            g2 = tl.load(GM + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            r20 += tl.sum(g2 * s0, axis=1); r21 += tl.sum(g2 * s1, axis=1)
            r22 += tl.sum(g2 * s2, axis=1); r23 += tl.sum(g2 * s3, axis=1)
            ds0 += _bf(tl.load(RES + (rows * 4 + 2) * 4 + 0, mask=live, other=0.0))[:, None] * g2
            ds1 += _bf(tl.load(RES + (rows * 4 + 2) * 4 + 1, mask=live, other=0.0))[:, None] * g2
            ds2 += _bf(tl.load(RES + (rows * 4 + 2) * 4 + 2, mask=live, other=0.0))[:, None] * g2
            ds3 += _bf(tl.load(RES + (rows * 4 + 2) * 4 + 3, mask=live, other=0.0))[:, None] * g2

            g3 = tl.load(GM + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            r30 += tl.sum(g3 * s0, axis=1); r31 += tl.sum(g3 * s1, axis=1)
            r32 += tl.sum(g3 * s2, axis=1); r33 += tl.sum(g3 * s3, axis=1)
            ds0 += _bf(tl.load(RES + (rows * 4 + 3) * 4 + 0, mask=live, other=0.0))[:, None] * g3
            ds1 += _bf(tl.load(RES + (rows * 4 + 3) * 4 + 1, mask=live, other=0.0))[:, None] * g3
            ds2 += _bf(tl.load(RES + (rows * 4 + 3) * 4 + 2, mask=live, other=0.0))[:, None] * g3
            ds3 += _bf(tl.load(RES + (rows * 4 + 3) * 4 + 3, mask=live, other=0.0))[:, None] * g3

            ds0 = _bf(ds0); ds1 = _bf(ds1); ds2 = _bf(ds2); ds3 = _bf(ds3)
        else:
            ds0 = tl.zeros((ROWS, BD), dtype=tl.float32)
            ds1 = tl.zeros((ROWS, BD), dtype=tl.float32)
            ds2 = tl.zeros((ROWS, BD), dtype=tl.float32)
            ds3 = tl.zeros((ROWS, BD), dtype=tl.float32)
        if HAS_H:
            ds0 += _bf(p0 * gh); ds1 += _bf(p1 * gh)
            ds2 += _bf(p2 * gh); ds3 += _bf(p3 * gh)
        tl.store(D_STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], ds0.to(tl.bfloat16), mask=mask)
        tl.store(D_STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], ds1.to(tl.bfloat16), mask=mask)
        tl.store(D_STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], ds2.to(tl.bfloat16), mask=mask)
        tl.store(D_STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], ds3.to(tl.bfloat16), mask=mask)

    if HAS_H:
        tl.store(DPRE + rows * 4 + 0, _bf(dp0), mask=live); tl.store(DPRE + rows * 4 + 1, _bf(dp1), mask=live)
        tl.store(DPRE + rows * 4 + 2, _bf(dp2), mask=live); tl.store(DPRE + rows * 4 + 3, _bf(dp3), mask=live)
    if HAS_M:
        tl.store(DRES + (rows * 4 + 0) * 4 + 0, _bf(r00), mask=live); tl.store(DRES + (rows * 4 + 0) * 4 + 1, _bf(r01), mask=live)
        tl.store(DRES + (rows * 4 + 0) * 4 + 2, _bf(r02), mask=live); tl.store(DRES + (rows * 4 + 0) * 4 + 3, _bf(r03), mask=live)
        tl.store(DRES + (rows * 4 + 1) * 4 + 0, _bf(r10), mask=live); tl.store(DRES + (rows * 4 + 1) * 4 + 1, _bf(r11), mask=live)
        tl.store(DRES + (rows * 4 + 1) * 4 + 2, _bf(r12), mask=live); tl.store(DRES + (rows * 4 + 1) * 4 + 3, _bf(r13), mask=live)
        tl.store(DRES + (rows * 4 + 2) * 4 + 0, _bf(r20), mask=live); tl.store(DRES + (rows * 4 + 2) * 4 + 1, _bf(r21), mask=live)
        tl.store(DRES + (rows * 4 + 2) * 4 + 2, _bf(r22), mask=live); tl.store(DRES + (rows * 4 + 2) * 4 + 3, _bf(r23), mask=live)
        tl.store(DRES + (rows * 4 + 3) * 4 + 0, _bf(r30), mask=live); tl.store(DRES + (rows * 4 + 3) * 4 + 1, _bf(r31), mask=live)
        tl.store(DRES + (rows * 4 + 3) * 4 + 2, _bf(r32), mask=live); tl.store(DRES + (rows * 4 + 3) * 4 + 3, _bf(r33), mask=live)


@triton.jit
def _mhc_bwd_k3_dx_add_dproj_kernel(
    X, G_SCALED, PROJ, COEFF, D_STREAMS, D_PROJ,
    M, K: tl.constexpr, C: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr, BC: tl.constexpr, CHUNK_M: tl.constexpr,
    PARTIALS: tl.constexpr = False,
):
    """Fused K3: D_STREAMS += g_scaled @ proj^T - coeff * X AND D_PROJ += X^T @ g_scaled (2.72 TB/s)."""
    pid_k = tl.program_id(0).to(tl.int64)
    pid_cm = tl.program_id(1).to(tl.int64)
    cols = pid_k * BK + tl.arange(0, BK)
    c_idx = tl.arange(0, BC)
    k_live = cols < K
    p_mask = k_live[:, None] & (c_idx < C)[None, :]

    pt = tl.trans(tl.load(PROJ + cols[:, None] * C + c_idx[None, :], mask=p_mask, other=0.0).to(tl.bfloat16))
    dp = tl.zeros((BK, BC), dtype=tl.float32)

    m_start = pid_cm * (CHUNK_M * BM)
    for cm in range(CHUNK_M):
        rows = m_start + cm * BM + tl.arange(0, BM)
        live = rows < M
        mask = live[:, None] & k_live[None, :]
        g_mask = live[:, None] & (c_idx < C)[None, :]

        g_sc = tl.load(G_SCALED + rows[:, None] * C + c_idx[None, :], mask=g_mask, other=0.0)
        x_bf = tl.load(X + rows[:, None] * K + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first")
        dp += tl.dot(tl.trans(x_bf), g_sc, out_dtype=tl.float32)

        dx = tl.dot(g_sc, pt, out_dtype=tl.float32)
        coeff = tl.load(COEFF + rows, mask=live, other=0.0)[:, None]
        cur = tl.load(D_STREAMS + rows[:, None] * K + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        out = cur + dx - coeff * x_bf.to(tl.float32)
        tl.store(D_STREAMS + rows[:, None] * K + cols[None, :], out.to(tl.bfloat16), mask=mask)

    dst = D_PROJ + cols[:, None] * C + c_idx[None, :]
    if PARTIALS:
        tl.store(dst + pid_cm * K * C, dp, mask=p_mask)
    else:
        tl.atomic_add(dst, dp, mask=p_mask)


__all__ = [
    "FastHyperWrite",
    "FastHyperWriteInplace",
    "FastMhcMixWrite",
    "FastMhcMixWriteSum",
    "FastMhcRead",
    "FastMhcReadPre",
    "FastMhcReadPreNorm",
    "can_use_mhc_fast_triton",
    "can_use_mhc_write_fast_triton",
    "mhc_mix_write_fast",
    "mhc_mix_write_sum_fast",
    "mhc_read_fast",
    "mhc_read_pre_fast",
    "mhc_read_pre_norm_fast",
    "mhc_write_fast",
]

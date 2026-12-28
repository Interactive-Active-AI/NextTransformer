"""Fused Triton kernels and SM90 native dispatch for xHC (multi-stream read and active sparse mix & write)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from flash_residuals.ops.common._launch import current_raw_stream, is_sm90
from flash_residuals.ops.common._primitives import _eager_ops, _launch_cached, _unpack_dense
from flash_residuals.ops.msar import temporal as msar_temporal
from flash_residuals.utils.precision import MAX_ROW, is_cuda_bf16
from ._native import (
    _native_xhc,
    _restore_projection,
    _try_native_eager_read,
    _try_native_paired_write,
)


def can_use_xhc_triton(
    streams: torch.Tensor,
    active_idx: torch.Tensor,
) -> bool:
    if not (is_cuda_bf16(streams) and streams.ndim == 4):
        return False
    b, t, n, d = streams.shape
    k = active_idx.numel()
    return (
        n in (4, 8, 16)
        and active_idx.ndim == 1 and active_idx.dtype in (torch.int32, torch.int64)
        and k in (2, 4, 8)
        and k <= n
        and d >= 64
        and d % 4 == 0
        and k * d <= MAX_ROW
        and b * t > 0
        and streams.device.index == torch.cuda.current_device()
        and active_idx.device == streams.device
    )


@triton.jit
def _indices_in_range(idx, N: tl.constexpr, K: tl.constexpr):
    return tl.sum(((idx >= 0) & (idx < N)).to(tl.int32), 0) == K


@triton.jit
def _prepare_write(idx, VALID, NARROW, in_range, K: tl.constexpr):
    # Validate full-width integers before narrowing to contiguous int32.
    same = idx[:, None] == idx[None, :]
    ok = in_range & (tl.sum(same.to(tl.int32)) == K)
    tl.store(NARROW + tl.arange(0, K), tl.where(ok, idx, 0).to(tl.int32))
    tl.store(VALID, ok)


@triton.jit
def _write_indices(IDX, VALID, NARROW, STRIDE, N: tl.constexpr, K: tl.constexpr):
    idx = tl.load(IDX + tl.arange(0, K).to(tl.int64) * STRIDE)
    _prepare_write(idx, VALID, NARROW, _indices_in_range(idx, N, K), K)


@triton.jit
def _mix_operand(w, D: tl.constexpr):
    # The paired SM90 projection keeps FP32 coefficients throughout.
    # Preserve that convention for its hook and strided fallbacks.
    # Other widths mirror the casts in the BF16 einsum and broadcast
    # product, keeping the saved gates and all accumulators in FP32.
    if D == 1024 or D == 1536:
        return w.to(tl.float32)
    return w.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _xhc_full_read_fwd_kernel(
    STREAMS, H_PRE, OUT,
    M, N: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Single-pass read across all N (e.g. 16) streams -> `[M, D]`."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]
    acc = tl.zeros((ROWS, BD), dtype=tl.float32)
    for s in tl.static_range(N):
        w = tl.load(H_PRE + rows * N + s, mask=live, other=0.0).to(tl.float32)[:, None]
        v = tl.load(STREAMS + (rows[:, None] * N + s) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        acc += _mix_operand(w, D) * v
    tl.store(OUT + rows[:, None] * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _xhc_full_read_bwd_kernel(
    STREAMS, H_PRE, G_OUT, D_STREAMS, D_PRE, D_RESIDUAL, MIX_IDX,
    M, N: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr, EARLY_PROJECT: tl.constexpr = False,
):
    """Single-pass backward for N-stream read -> d_streams `[M, N, D]` and d_pre `[M, N]`."""
    # Adjacent blocks consume the same rows of G_OUT across different
    # streams. A flat grid keeps large token counts off CUDA's smaller y axis.
    pid = tl.program_id(0).to(tl.int64)
    pid_m = pid // N
    # End with the first tokens consumed by the active-stream VJP.
    if EARLY_PROJECT:
        pid_m = tl.cdiv(M, ROWS) - 1 - pid_m
    reuse: tl.constexpr = "evict_last" if EARLY_PROJECT else ""
    s = pid % N
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M
    w = tl.load(H_PRE + rows * N + s, mask=live, other=0.0).to(tl.float32)[:, None]
    # The active RMS backward will add the local mix gradient for these streams.
    if MIX_IDX is not None:
        inactive = (s != tl.load(MIX_IDX)) & (s != tl.load(MIX_IDX + 1))
        inactive = inactive & (s != tl.load(MIX_IDX + 2)) & (s != tl.load(MIX_IDX + 3))
    dp = tl.zeros((ROWS,), dtype=tl.float32)
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        g = tl.load(G_OUT + rows[:, None] * D + cols[None, :], mask=mask,
                    other=0.0, eviction_policy=reuse).to(tl.float32)
        v = tl.load(STREAMS + (rows[:, None] * N + s) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        dp += tl.sum(g * v, axis=1)
        off = (rows[:, None] * N + s) * D + cols[None, :]
        dx = (_mix_operand(w, D) * g).to(tl.bfloat16)
        if MIX_IDX is not None:
            # Active rows still contribute to dp above. Their only gradient
            # store will be in the active RMS kernel once dflat is available.
            mask = mask & inactive
        if D_RESIDUAL is not None:
            dx += tl.load(D_RESIDUAL + off, mask, other=0.)
        tl.store(D_STREAMS + off, dx, mask=mask)
    tl.store(D_PRE + rows * N + s, _mix_operand(dp, D), mask=live)


@triton.jit
def _read_prefill(
    STREAMS, H_PRE, OUT, DEST, IDX, N: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
    NARROW: tl.constexpr = False,
):
    """Read a single token tile and prefill the paired write's inactive streams."""
    tiles: tl.constexpr = tl.cdiv(D, BD)
    pid = tl.program_id(0) if NARROW else tl.program_id(0).to(tl.int64)
    row = pid // tiles
    cols = pid % tiles * BD + tl.arange(0, BD)
    # The full-width indices have passed the bounds check. Membership in
    # a set of at most 16 streams needs only one bit per stream.
    active = tl.full((), 0, tl.int32)
    for i in tl.static_range(4):
        active = active | (1 << tl.load(IDX + i).to(tl.int32))
    # Stage all stream loads before the predicated stores. At four
    # BF16 elements per lane the whole 16-stream tile fits in registers.
    weights = ()
    values = ()
    for s in tl.static_range(N):
        weights += (tl.load(H_PRE + row * N + s),)
        off = (row * N + s) * D + cols
        values += (tl.load(STREAMS + off, cols < D, other=0.),)
    acc = tl.zeros((BD,), dtype=tl.float32)
    for s in tl.static_range(N):
        off = (row * N + s) * D + cols
        inactive = (active & (1 << s)) == 0
        # Preserve BF16 bits before converting for the FP32 read.
        if D % BD == 0:
            tl.store(DEST + off, values[s], inactive)
        else:
            tl.store(DEST + off, values[s], (cols < D) & inactive)
        acc += _mix_operand(weights[s], D) * values[s].to(tl.float32)
    tl.store(OUT + row * D + cols, acc.to(tl.bfloat16), cols < D)


@triton.jit
def _xhc_sparse_mix_write_fwd_kernel(
    STREAMS, OUTPUT, ACT_IDX, H_LOCAL, H_POST, OUT,
    M, N: tl.constexpr, K_ACT: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr, PREFILLED: tl.constexpr,
):
    """Sparse write: copies unselected streams bit-exactly and fuses K_ACT x K_ACT local mix + write on active streams."""
    block = tl.program_id(0)
    pid_d = tl.program_id(1).to(tl.int64)
    if PREFILLED:
        # Visit the last tokens from the read first. Adjacent blocks reuse
        # the same coefficients, and the VJP will start at the other end.
        tl.static_assert(ROWS == 1)
        tiles: tl.constexpr = tl.cdiv(D, BD)
        pid_m = (M - 1 - block // tiles).to(tl.int64)
        pid_d = (block % tiles).to(tl.int64)
    elif K_ACT == 4:
        pid_m = (block // N).to(tl.int64)
        stream = block % N
    else:
        pid_m = block.to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = tl.full((ROWS,), True, tl.int1) if PREFILLED else rows < M
    mask = live[:, None] & (cols < D)[None, :]

    # Load active stream indices
    a0 = tl.load(ACT_IDX + 0)
    a1 = tl.load(ACT_IDX + 1) if K_ACT >= 2 else 0
    a2 = tl.load(ACT_IDX + 2) if K_ACT >= 3 else 0
    a3 = tl.load(ACT_IDX + 3) if K_ACT >= 4 else 0

    if K_ACT == 4 and not PREFILLED:
        # Interleave copies and mixing. Only the first active stream's
        # program writes the four active tiles, reusing the inputs below.
        if stream != a0:
            if (stream != a1) & (stream != a2) & (stream != a3):
                off = (rows[:, None] * N + stream) * D + cols[None, :]
                tl.store(OUT + off, tl.load(STREAMS + off, mask, other=0.), mask)
            return
    elif not PREFILLED:
        for s in tl.static_range(N):
            off = (rows[:, None] * N + s) * D + cols[None, :]
            tl.store(OUT + off, tl.load(STREAMS + off, mask, other=0.), mask)

    # Now compute local mix + sparse write for the K_ACT active streams
    y = tl.load(OUTPUT + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if K_ACT == 4:
        s0 = tl.load(STREAMS + (rows[:, None] * N + a0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(STREAMS + (rows[:, None] * N + a1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(STREAMS + (rows[:, None] * N + a2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(STREAMS + (rows[:, None] * N + a3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        for i in tl.static_range(4):
            ai = a0 if i == 0 else (a1 if i == 1 else (a2 if i == 2 else a3))
            r0 = _mix_operand(tl.load(H_LOCAL + rows * 16 + i * 4 + 0, mask=live, other=0.0), D)[:, None]
            r1 = _mix_operand(tl.load(H_LOCAL + rows * 16 + i * 4 + 1, mask=live, other=0.0), D)[:, None]
            r2 = _mix_operand(tl.load(H_LOCAL + rows * 16 + i * 4 + 2, mask=live, other=0.0), D)[:, None]
            r3 = _mix_operand(tl.load(H_LOCAL + rows * 16 + i * 4 + 3, mask=live, other=0.0), D)[:, None]
            po = _mix_operand(tl.load(H_POST + rows * 4 + i, mask=live, other=0.0), D)[:, None]
            mixed = r0 * s0 + r1 * s1 + r2 * s2 + r3 * s3
            val = (_mix_operand(mixed, D) + _mix_operand(po * y, D)).to(tl.bfloat16)
            tl.store(OUT + (rows[:, None] * N + ai) * D + cols[None, :], val, mask=mask)
    else:
        for i in tl.static_range(K_ACT):
            ai = tl.load(ACT_IDX + i)
            acc = tl.load(H_POST + rows * K_ACT + i, mask=live, other=0.0).to(tl.float32)[:, None] * y
            for j in tl.static_range(K_ACT):
                aj = tl.load(ACT_IDX + j)
                rij = tl.load(H_LOCAL + rows * (K_ACT * K_ACT) + i * K_ACT + j, mask=live, other=0.0).to(tl.float32)[:, None]
                sj = tl.load(STREAMS + (rows[:, None] * N + aj) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                acc += rij * sj
            tl.store(OUT + (rows[:, None] * N + ai) * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _xhc_sparse_mix_write_bwd_kernel(
    STREAMS, OUTPUT, ACT_IDX, H_LOCAL, H_POST, G_OUT,
    D_STREAMS, D_OUT, D_LOCAL, D_POST,
    M, N: tl.constexpr, K_ACT: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Sparse write backward: unselected streams pass g_out bit-identically; active streams compute local mix+write grads."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = tl.full((ROWS,), True, tl.int1) if ROWS == 1 else rows < M

    if K_ACT == 4:
        a0 = tl.load(ACT_IDX + 0); a1 = tl.load(ACT_IDX + 1)
        a2 = tl.load(ACT_IDX + 2); a3 = tl.load(ACT_IDX + 3)
        po0 = _mix_operand(tl.load(H_POST + rows * 4 + 0, mask=live, other=0.0), D)[:, None]
        po1 = _mix_operand(tl.load(H_POST + rows * 4 + 1, mask=live, other=0.0), D)[:, None]
        po2 = _mix_operand(tl.load(H_POST + rows * 4 + 2, mask=live, other=0.0), D)[:, None]
        po3 = _mix_operand(tl.load(H_POST + rows * 4 + 3, mask=live, other=0.0), D)[:, None]

        r00 = _mix_operand(tl.load(H_LOCAL + rows * 16 + 0, mask=live, other=0.0), D)[:, None]
        r01 = _mix_operand(tl.load(H_LOCAL + rows * 16 + 1, mask=live, other=0.0), D)[:, None]
        r02 = _mix_operand(tl.load(H_LOCAL + rows * 16 + 2, mask=live, other=0.0), D)[:, None]
        r03 = _mix_operand(tl.load(H_LOCAL + rows * 16 + 3, mask=live, other=0.0), D)[:, None]
        r10 = _mix_operand(tl.load(H_LOCAL + rows * 16 + 4, mask=live, other=0.0), D)[:, None]
        r11 = _mix_operand(tl.load(H_LOCAL + rows * 16 + 5, mask=live, other=0.0), D)[:, None]
        r12 = _mix_operand(tl.load(H_LOCAL + rows * 16 + 6, mask=live, other=0.0), D)[:, None]
        r13 = _mix_operand(tl.load(H_LOCAL + rows * 16 + 7, mask=live, other=0.0), D)[:, None]
        r20 = _mix_operand(tl.load(H_LOCAL + rows * 16 + 8, mask=live, other=0.0), D)[:, None]
        r21 = _mix_operand(tl.load(H_LOCAL + rows * 16 + 9, mask=live, other=0.0), D)[:, None]
        r22 = _mix_operand(tl.load(H_LOCAL + rows * 16 + 10, mask=live, other=0.0), D)[:, None]
        r23 = _mix_operand(tl.load(H_LOCAL + rows * 16 + 11, mask=live, other=0.0), D)[:, None]
        r30 = _mix_operand(tl.load(H_LOCAL + rows * 16 + 12, mask=live, other=0.0), D)[:, None]
        r31 = _mix_operand(tl.load(H_LOCAL + rows * 16 + 13, mask=live, other=0.0), D)[:, None]
        r32 = _mix_operand(tl.load(H_LOCAL + rows * 16 + 14, mask=live, other=0.0), D)[:, None]
        r33 = _mix_operand(tl.load(H_LOCAL + rows * 16 + 15, mask=live, other=0.0), D)[:, None]

        # One lane holds a partial sum for each of the twenty dot products.
        # Reduce across the warp only after all the channel tiles are processed.
        lanes: tl.constexpr = 32
        sums = ()
        for i in tl.static_range(20):
            sums += (tl.full((ROWS, lanes), 0., tl.float32),)

        # With a full row per warp, expose two independent channel loads
        # while preserving the order of all twenty FP32 accumulations.
        UNROLL: tl.constexpr = 2 if ROWS == 1 else 1
        for d0 in tl.range(0, D, BD, loop_unroll_factor=UNROLL):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            y = tl.load(OUTPUT + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            s0 = tl.load(STREAMS + (rows[:, None] * N + a0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(STREAMS + (rows[:, None] * N + a1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            s2 = tl.load(STREAMS + (rows[:, None] * N + a2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            s3 = tl.load(STREAMS + (rows[:, None] * N + a3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            g0 = tl.load(G_OUT + (rows[:, None] * N + a0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            g1 = tl.load(G_OUT + (rows[:, None] * N + a1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            g2 = tl.load(G_OUT + (rows[:, None] * N + a2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            g3 = tl.load(G_OUT + (rows[:, None] * N + a3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)

            src = (s0, s1, s2, s3, y)
            grad = (g0, g1, g2, g3)
            updated = ()
            for i in tl.static_range(4):
                for j in tl.static_range(5):
                    # Only the post branch differentiates an elementwise
                    # product. The local branch differentiates a BF16 GEMM.
                    term = grad[i] * src[j]
                    prod = tl.reshape(_mix_operand(term, D) if j == 4 else term, (ROWS, lanes, BD // lanes))
                    updated += (sums[5 * i + j] + tl.sum(prod, 2),)
            sums = updated

            dy = (_mix_operand(po0 * g0, D) + _mix_operand(po1 * g1, D)
                  + _mix_operand(po2 * g2, D) + _mix_operand(po3 * g3, D))
            tl.store(D_OUT + rows[:, None] * D + cols[None, :], dy.to(tl.bfloat16), mask=mask)

            if D_STREAMS is not None:
                ds0 = r00 * g0 + r10 * g1 + r20 * g2 + r30 * g3
                ds1 = r01 * g0 + r11 * g1 + r21 * g2 + r31 * g3
                ds2 = r02 * g0 + r12 * g1 + r22 * g2 + r32 * g3
                ds3 = r03 * g0 + r13 * g1 + r23 * g2 + r33 * g3
                tl.store(D_STREAMS + (rows[:, None] * N + a0) * D + cols[None, :], ds0.to(tl.bfloat16), mask=mask)
                tl.store(D_STREAMS + (rows[:, None] * N + a1) * D + cols[None, :], ds1.to(tl.bfloat16), mask=mask)
                tl.store(D_STREAMS + (rows[:, None] * N + a2) * D + cols[None, :], ds2.to(tl.bfloat16), mask=mask)
                tl.store(D_STREAMS + (rows[:, None] * N + a3) * D + cols[None, :], ds3.to(tl.bfloat16), mask=mask)

        for i in tl.static_range(4):
            for j in tl.static_range(4):
                tl.store(D_LOCAL + rows * 16 + i * 4 + j, _mix_operand(tl.sum(sums[5 * i + j], 1), D), mask=live)
            tl.store(D_POST + rows * 4 + i, _mix_operand(tl.sum(sums[5 * i + 4], 1), D), mask=live)
    else:
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            y = tl.load(OUTPUT + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            dy = tl.zeros((ROWS, BD), dtype=tl.float32)
            for i in tl.static_range(K_ACT):
                ai = tl.load(ACT_IDX + i)
                gi = tl.load(G_OUT + (rows[:, None] * N + ai) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                poi = tl.load(H_POST + rows * K_ACT + i, mask=live, other=0.0).to(tl.float32)[:, None]
                dy += poi * gi
                tl.atomic_add(D_POST + rows * K_ACT + i, tl.sum(gi * y, axis=1), mask=live)
                for j in tl.static_range(K_ACT):
                    aj = tl.load(ACT_IDX + j)
                    sj = tl.load(STREAMS + (rows[:, None] * N + aj) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                    tl.atomic_add(D_LOCAL + rows * (K_ACT * K_ACT) + i * K_ACT + j, tl.sum(gi * sj, axis=1), mask=live)
            tl.store(D_OUT + rows[:, None] * D + cols[None, :], dy.to(tl.bfloat16), mask=mask)
            for j in tl.static_range(K_ACT):
                aj = tl.load(ACT_IDX + j)
                dsj = tl.zeros((ROWS, BD), dtype=tl.float32)
                for i in tl.static_range(K_ACT):
                    ai = tl.load(ACT_IDX + i)
                    gi = tl.load(G_OUT + (rows[:, None] * N + ai) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                    rij = tl.load(H_LOCAL + rows * (K_ACT * K_ACT) + i * K_ACT + j, mask=live, other=0.0).to(tl.float32)[:, None]
                    dsj += rij * gi
                tl.store(D_STREAMS + (rows[:, None] * N + aj) * D + cols[None, :], dsj.to(tl.bfloat16), mask=mask)


class _FastXhcFullRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, streams, h_pre):
        s_c = streams.resolve_neg().contiguous()
        p_c = h_pre.resolve_neg().contiguous()
        b, t, n, d = s_c.shape
        m = b * t
        out = torch.empty((b, t, d), device=s_c.device, dtype=torch.bfloat16)
        rows, bd = 4, (256 if d >= 256 else 128)
        _xhc_full_read_fwd_kernel[(triton.cdiv(m, rows), triton.cdiv(d, bd))](
            s_c, p_c, out, m, N=n, D=d, ROWS=rows, BD=bd, num_warps=4,
        )
        ctx.pre_dtype = h_pre.dtype
        ctx.save_for_backward(s_c, p_c)
        return out

    @staticmethod
    def backward(ctx, g_out):
        s_c, p_c = _unpack_dense(ctx)
        g_c = g_out.resolve_neg().contiguous()
        b, t, n, d = s_c.shape
        m = b * t
        d_streams = torch.empty_like(s_c)
        d_pre = torch.empty((b, t, n), device=s_c.device, dtype=torch.float32)
        rows, bd = 4, (256 if d >= 256 else 128)
        _xhc_full_read_bwd_kernel[(triton.cdiv(m, rows) * n,)](
            s_c, p_c, g_c, d_streams, d_pre, None, None, m, N=n, D=d, ROWS=rows, BD=bd, num_warps=4,
        )
        return d_streams, d_pre.to(ctx.pre_dtype)


class FastXhcSparseWrite(torch.autograd.Function):
    """Fused sparse write updating only active_idx streams and preserving unselected streams bit-exactly."""

    @staticmethod
    def forward(ctx, streams, output, active_idx, h_local, h_post):
        ops = _eager_ops(streams) if streams.is_cuda else None
        ready = (ops is not None and streams.get_device() == torch.cuda.current_device()
                 and ops.write_ready(streams, active_idx, MAX_ROW, output, h_local, h_post))
        if not ready and not can_use_xhc_triton(streams, active_idx):
            raise ValueError("expected CUDA BF16 streams and an integer vector of active indices")
        b, t, n, d = streams.shape
        k = active_idx.numel()
        if ready:
            s_c, o_c, hl_c, hp_c = streams, output, h_local, h_post
        else:
            if (output.shape != (b, t, d) or output.dtype != streams.dtype
                    or h_local.shape != (b, t, k, k) or h_post.shape != (b, t, k)
                    or any(x.device != streams.device for x in (output, h_local, h_post))
                    or any(x.dtype not in (torch.float32, torch.bfloat16) for x in (h_local, h_post))):
                raise ValueError("xHC output or mixing coefficients do not match the active streams")
            s_c, o_c = streams.resolve_neg().contiguous(), output.resolve_neg().contiguous()
            hl_c, hp_c = h_local.resolve_neg().contiguous(), h_post.resolve_neg().contiguous()
        k_act = k
        m = b * t
        # Consume the destination only once. Other writes from this read,
        # including writes on another CUDA stream, use the ordinary copy.
        ctx.defer_mix = k == 4 and streams is getattr(h_local, "_xhc_residual", None)
        staged = streams.__dict__.pop("_xhc_prefill", None) if ctx.defer_mix else None
        prefilled = False
        if staged is not None:
            dest, version, idx_version, producer, write_check, _ = staged
            prefilled = (active_idx is h_local._xhc_idx and streams._version == version
                         and active_idx._version == idx_version
                         and current_raw_stream(streams.get_device()) == producer)
        if prefilled:
            valid, idx_c = write_check
        else:
            idx_c = active_idx.new_empty((k,), dtype=torch.int32)
            valid = active_idx.new_empty((), dtype=torch.bool)
            indices = active_idx.resolve_neg()
            _launch_cached(
                _write_indices, (1, 1, 1), (indices, valid, idx_c),
                (indices.stride(0), n, k), num_warps=1,
            )
        torch._assert_async(valid, "xHC active indices must be distinct and in range")
        out = dest if prefilled else torch.empty_like(s_c)
        rows, bd, warps = 4, (256 if d >= 256 else 128), 4
        if prefilled:
            rows, bd, warps = 1, 512, 2
        elif k_act == 4 and d % 512 == 0:
            rows, bd = (1, 1024) if d % 1024 == 0 else (2, 512)
        tiles = triton.cdiv(d, bd)
        if prefilled:
            grid = (m * tiles, 1, 1)
        else:
            grid = (triton.cdiv(m, rows) * (n if k_act == 4 else 1), tiles, 1)
        _launch_cached(
            _xhc_sparse_mix_write_fwd_kernel, grid,
            (s_c, o_c, idx_c, hl_c, hp_c, out),
            (m, n, k_act, d, rows, bd, prefilled), num_warps=warps,
        )
        ctx.save_for_backward(s_c, o_c, idx_c, hl_c, hp_c)
        return out

    @staticmethod
    def backward(ctx, g_out):
        s_c, o_c, idx_c, hl_c, hp_c = _unpack_dense(ctx)
        g_c = g_out.resolve_neg().contiguous()
        b, t, n, d = s_c.shape
        k_act = idx_c.numel()
        m = b * t
        d_streams = None if ctx.defer_mix else g_c.clone()
        ops = _eager_ops(s_c) if k_act == 4 else None
        if ops is not None:
            d_out, d_local, d_post = ops.write_grads(o_c, hl_c, hp_c)
        else:
            d_out = torch.empty_like(o_c)
            if k_act == 4:
                d_local = torch.empty_like(hl_c, dtype=torch.float32)
                d_post = torch.empty_like(hp_c, dtype=torch.float32)
            else:
                # The general kernel atomically accumulates across tiles.
                d_local = torch.zeros((b, t, k_act, k_act), device=s_c.device, dtype=torch.float32)
                d_post = torch.zeros((b, t, k_act), device=s_c.device, dtype=torch.float32)
        bd = 256 if d >= 256 else 128
        rows = 4
        if ctx.defer_mix:
            rows = 1 if d >= 6 * bd and d % (2 * bd) == 0 else 2
        _launch_cached(
            _xhc_sparse_mix_write_bwd_kernel, (triton.cdiv(m, rows), 1, 1),
            (s_c, o_c, idx_c, hl_c, hp_c, g_c, d_streams, d_out, d_local, d_post),
            (m, n, k_act, d, rows, bd), num_warps=rows,
        )
        if ctx.defer_mix:
            d_streams = g_c
        if hl_c.dtype != torch.float32:
            d_local = d_local.to(hl_c.dtype)
        if hp_c.dtype != torch.float32:
            d_post = d_post.to(hp_c.dtype)
        return d_streams, d_out, None, d_local, d_post


@triton.jit
def _active_rms_kernel(
    STREAMS, IDX, FLAT, RSTD, DFLAT, DS, eps,
    N: tl.constexpr, K: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    """One token per program. Keep the selected vectors in registers across the reduction."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BD)
    live = cols < D
    stat = tl.zeros((BD,), tl.float32)
    values = ()
    gradients = ()
    offsets = ()
    for j in tl.static_range(K):
        s = tl.load(IDX + j)
        off = (row * N + s) * D + cols
        x = tl.load(STREAMS + off, live, other=0.).to(tl.float32)
        values += (x,)
        offsets += (off,)
        if BACKWARD:
            g = tl.load(DFLAT + (row * K + j) * D + cols, live, other=0.).to(tl.float32)
            stat += x * g
            gradients += (g,)
        else:
            stat += x * x
    mean = tl.sum(stat, axis=0) / (K * D)
    if BACKWARD:
        r = tl.load(RSTD + row)
        projection = mean * r * r
        for j in tl.static_range(K):
            dx = (gradients[j] - values[j] * projection) * r
            # DS is private to this backward. Accumulate in index order in case
            # a caller supplied repeated indices to the standalone read.
            if j > 0:
                tl.debug_barrier()
            direct = tl.load(DS + offsets[j], live, other=0.)
            tl.store(DS + offsets[j], direct + dx.to(tl.bfloat16), live)
    else:
        r = tl.rsqrt(mean + eps)
        tl.store(RSTD + row, r)
        for j in tl.static_range(K):
            tl.store(FLAT + (row * K + j) * D + cols, values[j] * r, live)


@triton.jit
def _paired_dot(x, g, acc):
    # Unpack each pair of BF16 operands only for the FP32 product.
    return tl.inline_asm_elementwise(
        """{
        .reg .b16 x0,x1,g0,g1;
        .reg .f32 a,b,c,d;
        mov.b32 {x0,x1},$2;
        mov.b32 {g0,g1},$3;
        cvt.f32.bf16 a,x0;
        cvt.f32.bf16 b,g0;
        cvt.f32.bf16 c,x1;
        cvt.f32.bf16 d,g1;
        fma.rn.f32 $0,a,b,$4;
        fma.rn.f32 $1,c,d,$5;
        }""", constraints="=f,=f,r,r,f,f", args=[x, g, acc], dtype=tl.float32,
        is_pure=True, pack=2,
    )


@triton.jit
def _paired_rms_bwd(
    STREAMS, IDX, RSTD, DFLAT, DS, D_RESIDUAL, LOCAL, PRE, DOUT,
    N: tl.constexpr, K: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
    PACK: tl.constexpr = False,
):
    """Reduce the active projection while forming the paired direct gradient."""
    row = tl.program_id(0).to(tl.int64)
    stat = tl.zeros((BD,), tl.float32)
    values = ()
    gradients = ()
    direct = ()
    for c in tl.static_range(0, D, BD):
        cols = c + tl.arange(0, BD)
        live = cols < D
        residual = ()
        for j in tl.static_range(K):
            off = (row * N + tl.load(IDX + j)) * D + cols
            x = tl.load(STREAMS + off, live, 0.)
            g = tl.load(DFLAT + (row * K + j) * D + cols, live, 0.)
            if PACK:
                stat = _paired_dot(x, g, stat)
            else:
                stat += x.to(tl.float32) * g.to(tl.float32)
            values += (x.to(tl.float32),)
            gradients += (g.to(tl.float32),)
            residual += (tl.load(D_RESIDUAL + off, live, 0.).to(tl.float32),)
        # A paired write guarantees distinct indices. Finish H_local.T
        # while this tile is live and carry only its BF16 sum with the
        # direct read gradient across the normalization reduction.
        dout = tl.load(DOUT + row * D + cols, live, 0.).to(tl.float32)
        for j in tl.static_range(K):
            mix = tl.zeros((BD,), tl.float32)
            for i in tl.static_range(K):
                mix += residual[i] * _mix_operand(tl.load(LOCAL + row * K * K + i * K + j), D)
            weight = tl.load(PRE + row * N + tl.load(IDX + j))
            direct += ((_mix_operand(weight, D) * dout).to(tl.bfloat16) + mix.to(tl.bfloat16),)
    mean = tl.sum(stat, axis=0) / (K * D)
    r = tl.load(RSTD + row)
    projection = mean * r * r
    for c in tl.static_range(0, D, BD):
        cols = c + tl.arange(0, BD)
        for j in tl.static_range(K):
            off = (row * N + tl.load(IDX + j)) * D + cols
            dx = (gradients[c // BD * K + j] - values[c // BD * K + j] * projection) * r
            tl.store(DS + off, direct[c // BD * K + j] + dx.to(tl.bfloat16), cols < D)


@triton.jit
def _read_gates_fwd(
    LOGITS, GATES, BP, BO, BL, PRE, POST, LOCAL, M, STRIDE: tl.constexpr,
    N: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr,
):
    """Transform the three contiguous regions of the packed projection in FP32."""
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    mask = rows[:, None] < M
    base = rows[:, None] * STRIDE
    i = tl.arange(0, N)
    j = tl.arange(0, K)
    l = tl.arange(0, K * K)
    p = tl.load(LOGITS + base + i[None, :], mask, other=0.).to(tl.float32)
    o = tl.load(LOGITS + base + N + j[None, :], mask, other=0.).to(tl.float32)
    a = tl.load(LOGITS + base + N + K + l[None, :], mask, other=0.).to(tl.float32)
    pre = tl.sigmoid(p * tl.load(GATES) + tl.load(BP + i)[None, :])
    post = 2.0 * tl.sigmoid(o * tl.load(GATES + 1) + tl.load(BO + j)[None, :])
    a = tl.reshape(a * tl.load(GATES + 2) + tl.load(BL + l)[None, :], (ROWS * K, K))
    ex = tl.exp(a - tl.max(a, 1)[:, None])
    local = ex / tl.sum(ex, 1)[:, None]
    tl.store(PRE + rows[:, None] * N + i[None, :], pre, mask)
    tl.store(POST + rows[:, None] * K + j[None, :], post, mask)
    tl.store(LOCAL + rows[:, None] * K * K + l[None, :], tl.reshape(local, (ROWS, K * K)), mask)


@triton.jit
def _read_gate_branch_bwd(
    LOGITS, GATES, coeff, grad, DLOGITS, dst, rows, mask, base, grad_base,
    branch: tl.constexpr, size: tl.constexpr, start: tl.constexpr, width: tl.constexpr,
    K: tl.constexpr, ROWS: tl.constexpr,
):
    i = tl.arange(0, size)
    off = rows[:, None] * size + i[None, :]
    h = tl.load(coeff + off, mask, other=0.)
    g = tl.load(grad + off, mask, other=0.)
    if branch == 2:
        gh = tl.reshape(g * h, (ROWS * K, K))
        dot = tl.sum(gh, 1)
        da = tl.reshape(gh - tl.reshape(h, (ROWS * K, K)) * dot[:, None], (ROWS, K * K))
    elif branch == 1:
        da = g * h * (1. - 0.5 * h)
    else:
        da = g * h * (1. - h)
    col = start + i[None, :]
    z = tl.load(LOGITS + base + col, mask, other=0.).to(tl.float32)
    tl.store(DLOGITS + grad_base + col, da * tl.load(GATES + branch), mask)
    tl.store(dst + start + i, tl.sum(da, 0))
    tl.store(dst + width + branch, tl.sum(da * z))


@triton.jit
def _xhc_temporal_reduce_kernel(
    DW, FILTER_GRADS, DG, GATE_GRAD, FIRST,
    TILES: tl.constexpr, PARTS: tl.constexpr, D: tl.constexpr,
    BT: tl.constexpr, BD: tl.constexpr, BG: tl.constexpr, AMP: tl.constexpr,
):
    """Reduce FP32 partials into native filter and gate parameter layouts."""
    pid = tl.program_id(0) - FIRST
    # Each of the four extra blocks owns a complete gate reduction.
    if pid >= 24 * tl.cdiv(D, BD):
        gate = pid - 24 * tl.cdiv(D, BD)
        partial = tl.zeros((BG,), tl.float32)
        for start_g in range(0, PARTS, BG):
            rows = start_g + tl.arange(0, BG)
            partial += tl.load(DG + rows * 4 + gate, rows < PARTS, 0.)
        result = tl.sum(partial)
        if AMP:
            result = result.to(tl.bfloat16).to(tl.float32)
        tl.store(GATE_GRAD + gate, result)
        return
    tap = pid // tl.cdiv(D, BD)
    cols = (pid % tl.cdiv(D, BD)) * BD + tl.arange(0, BD)
    valid = cols < D
    acc = tl.zeros((BT, BD), tl.float32)
    for start in range(0, TILES, BT):
        tiles = start + tl.arange(0, BT)
        offsets = (tiles[:, None] * 24 + tap) * D + cols[None, :]
        acc += tl.load(DW + offsets, (tiles[:, None] < TILES) & valid[None, :], 0.0)
    grad = tl.sum(acc, axis=0).to(tl.bfloat16)
    if tap < 4:
        tl.store(FILTER_GRADS[0] + cols * 4 + tap, grad, valid)
    elif tap < 12:
        tl.store(FILTER_GRADS[1] + cols * 8 + (tap - 4), grad, valid)
    else:
        tl.store(FILTER_GRADS[2] + cols * 12 + (tap - 12), grad, valid)


@triton.jit
def _read_gates_bwd(
    LOGITS, GATES, PRE, POST, LOCAL, DP, DO, DL, DLOGITS, PARTIAL, TEMP, M,
    STRIDE: tl.constexpr, DSTRIDE: tl.constexpr,
    N: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr,
    TILES: tl.constexpr, PARTS: tl.constexpr, D: tl.constexpr,
    BT: tl.constexpr, BD: tl.constexpr, BG: tl.constexpr, AMP: tl.constexpr,
):
    # Both reductions use four warps. Give the independent temporal
    # gradients the remaining blocks, retaining the standalone sum order.
    if TEMP is not None:
        first = tl.cdiv(M, ROWS)
        if tl.program_id(0) >= first:
            _xhc_temporal_reduce_kernel(TEMP[0], TEMP[1], TEMP[2], TEMP[3], first,
                                        TILES, PARTS, D, BT, BD, BG, AMP)
            return
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    mask = rows[:, None] < M
    width: tl.constexpr = N + K + K * K
    base = rows[:, None] * STRIDE
    dst = PARTIAL + tl.program_id(0) * (width + 3)
    grad_base = rows[:, None] * DSTRIDE
    if DSTRIDE > width:
        tail = width + tl.arange(0, 32)[None, :]
        tl.store(DLOGITS + grad_base + tail, 0., mask & (tail < DSTRIDE))
    _read_gate_branch_bwd(LOGITS, GATES, PRE, DP, DLOGITS, dst, rows, mask, base, grad_base, 0, N, 0, width, K, ROWS)
    _read_gate_branch_bwd(LOGITS, GATES, POST, DO, DLOGITS, dst, rows, mask, base, grad_base, 1, K, N, width, K, ROWS)
    _read_gate_branch_bwd(LOGITS, GATES, LOCAL, DL, DLOGITS, dst, rows, mask, base, grad_base, 2, K * K, N + K, width, K, ROWS)


@triton.jit
def _copy_projection_region(
    W, PACK, rows, mask, WIDTH: tl.constexpr, OFFSET: tl.constexpr,
    STRIDE: tl.constexpr, UNPACK: tl.constexpr,
):
    c = tl.arange(0, WIDTH)[None, :]
    src = W + rows * WIDTH + c
    dst = PACK + rows * STRIDE + OFFSET + c
    if UNPACK:
        tl.store(src, tl.load(dst, mask, other=0.), mask)
    else:
        tl.store(dst, tl.load(src, mask, other=0.), mask)


@triton.jit
def _pack_filter_tile(PACK, WEIGHTS, block, D: tl.constexpr, BD: tl.constexpr):
    """Transpose and round each filter once for contiguous per-tap loads."""
    tap = block // tl.cdiv(D, BD)
    cols = (block % tl.cdiv(D, BD)) * BD + tl.arange(0, BD)
    valid = cols < D
    if tap < 4:
        w = tl.load(WEIGHTS[0] + cols * 4 + tap, valid, 0.).to(tl.bfloat16)
    elif tap < 12:
        w = tl.load(WEIGHTS[1] + cols * 8 + tap - 4, valid, 0.).to(tl.bfloat16)
    else:
        w = tl.load(WEIGHTS[2] + cols * 12 + tap - 12, valid, 0.).to(tl.bfloat16)
    tl.store(PACK + tap * D + cols, w, valid)


@triton.jit
def _pack_temporal_filters(PACK, WEIGHTS, D: tl.constexpr, BD: tl.constexpr):
    _pack_filter_tile(PACK, WEIGHTS, tl.program_id(0), D, BD)


@triton.jit
def _pack_projection(
    WP, WO, WL, PACK, IDX, VALID, WRITE_CHECK, FILTERS, TAPS,
    M, N: tl.constexpr, K: tl.constexpr, STRIDE: tl.constexpr, ROWS: tl.constexpr, D: tl.constexpr,
):
    """Pack the three projections and optional temporal filters in a single launch."""
    if TAPS is not None:
        tile = tl.program_id(0) - tl.cdiv(M, ROWS)
        if tile >= 0:
            _pack_filter_tile(TAPS, FILTERS, tile, D, 64)
            return
    rows = (tl.program_id(0) * ROWS + tl.arange(0, ROWS))[:, None]
    live = rows < M
    _copy_projection_region(WP, PACK, rows, live, N, 0, STRIDE, False)
    _copy_projection_region(WO, PACK, rows, live, K, N, STRIDE, False)
    _copy_projection_region(WL, PACK, rows, live, K * K, N + K, STRIDE, False)
    # Reads permit repeated indices. Check bounds before the first gather.
    if tl.program_id(0) == 0:
        idx = tl.load(IDX + tl.arange(0, K))
        in_range = _indices_in_range(idx, N, K)
        tl.store(VALID, in_range)
        # A standalone read may repeat an index. Defer the stronger
        # assertion to the paired write and keep its own index snapshot.
        if WRITE_CHECK is not None:
            _prepare_write(idx, WRITE_CHECK[0], WRITE_CHECK[1], in_range, K)
    col = tl.arange(0, 32)[None, :] + N + K + K * K
    tl.store(PACK + rows * STRIDE + col, 0., live & (col < STRIDE))


@triton.jit
def _unpack_projection_grad(
    WP, WO, WL, PACK, PARTIAL, BP, BO, BL, GATES, M, GROUPS,
    N: tl.constexpr, K: tl.constexpr, STRIDE: tl.constexpr,
    ROWS: tl.constexpr, BLOCK: tl.constexpr,
):
    """Finish the FP32 bias/gate sums in the same grid as the weight gradients."""
    pid = tl.program_id(0)
    blocks = tl.cdiv(M, ROWS)
    if pid < blocks:
        rows = (pid * ROWS + tl.arange(0, ROWS))[:, None]
        live = rows < M
        _copy_projection_region(WP, PACK, rows, live, N, 0, STRIDE, True)
        _copy_projection_region(WO, PACK, rows, live, K, N, STRIDE, True)
        _copy_projection_region(WL, PACK, rows, live, K * K, N + K, STRIDE, True)
    else:
        width: tl.constexpr = N + K + K * K
        col = pid - blocks
        group = tl.arange(0, BLOCK)
        values = tl.load(PARTIAL + group * (width + 3) + col, group < GROUPS, 0.)
        for start in range(BLOCK, GROUPS, BLOCK):
            offset = start + group
            values += tl.load(PARTIAL + offset * (width + 3) + col, offset < GROUPS, 0.)
        total = tl.sum(values, 0)
        if col < N:
            tl.store(BP + col, total)
        elif col < N + K:
            tl.store(BO + col - N, total)
        elif col < width:
            tl.store(BL + col - N - K, total)
        else:
            tl.store(GATES + col - width, total)


class _XhcRead(torch.autograd.Function):
    """Run the projection and full read with a single stream gradient allocation."""

    @staticmethod
    def forward(ctx, streams, idx, wp, wo, wl, bp, bo, bl, gates, eps, prefill, *temporal):
        b, t, n, d = streams.shape
        m, k = b * t, idx.numel()
        if prefill:
            # Capture the source versions before staging either the indices
            # or the inactive stream copies for the private write buffer.
            stream_version, idx_version = streams._version, idx._version
            producer = current_raw_stream(streams.get_device())
        # Keep the original index tensor for version checks and the paired
        # edge. Kernels must see its logical values even for negative views.
        index_source = idx
        idx = idx.resolve_neg()
        ctx.proj_dtypes = (wp.dtype, wo.dtype, wl.dtype)
        ops = _eager_ops(streams) if prefill else None
        filters = temporal[1:] if temporal else None
        if temporal:
            conv_gate = temporal[0]
            ctx.amp = torch.is_autocast_enabled("cuda")
        # The native gather uses the same reduction tree and projection
        # layout as the aligned Triton kernels below.
        projected = None
        ctx.active_dots = None
        if (ops is not None and n == 16 and d in (1024, 1536)
                and type(eps) is float and is_sm90(streams.get_device())):
            native = _native_xhc()
            if native is not None:
                projected = native.project_forward(
                    streams, idx, wp, wo, wl, bp, bo, bl, gates, temporal, eps, ctx.amp if temporal else False,
                )
        if projected is not None:
            (weights, write_check, flat, rstd, taps, logits, pre, post, local,
             out, dest, filtered, ctx.active_dots) = projected
        else:
            stride = triton.cdiv(n + k + k * k, 32) * 32
            if ops is not None:
                weights, valid, write_check, flat, rstd, pre, post, local, out = ops.read_buffers(streams, k, stride)
            else:
                weights = streams.new_empty((k * d, stride))
                valid = idx.new_empty((), dtype=torch.bool)
                write_check = (torch.empty_like(valid), idx.new_empty((k,), dtype=torch.int32)) if prefill else None
                flat = streams.new_empty((m, k * d))
                rstd = streams.new_empty(m, dtype=torch.float32)
                pre = rstd.new_empty((b, t, n))
                post = rstd.new_empty((b, t, k))
                local = rstd.new_empty((b, t, k, k))
                out = streams.new_empty((b, t, d))
            blocks = triton.cdiv(k * d, 32)
            if temporal:
                taps = streams.new_empty((24, d))
                blocks += 24 * triton.cdiv(d, 64)
            else:
                taps = None
            _launch_cached(
                _pack_projection, (blocks, 1, 1),
                (wp, wo, wl, weights, idx, valid, write_check, filters, taps), (k * d, n, k, stride, 32, d),
            )
            torch._assert_async(valid, "xHC active index out of range")
            _launch_cached(
                _active_rms_kernel, (m, 1, 1),
                (streams, idx, flat, rstd, None, None),
                (eps, n, k, d, triton.next_power_of_2(d), False), num_warps=8,
            )
            logits = flat @ weights
            _launch_cached(
                _read_gates_fwd, (triton.cdiv(m, 32), 1, 1),
                (logits, gates, bp, bo, bl, pre, post, local),
                (m, logits.stride(0), n, k, 32), enable_fp_fusion=False,
            )
            filtered = None
        residual = streams.view_as(streams)
        if prefill and projected is None:
            # Keep the two launches together when the temporal kernel can
            # consume the output directly on this stream.
            pair = None
            if (temporal and ops is not None and n == 16 and d % 128 == 0 and t % 128 == 0
                    and m * d >= 2**21 and is_sm90(streams.get_device())):
                native = _native_xhc()
                if native is not None:
                    read_pre = pre if d in (1024, 1536) else pre.bfloat16().float()
                    pair = native.read_temporal(streams, read_pre, idx, out, conv_gate, taps, ctx.amp)
            if pair is not None:
                dest, filtered = pair
            else:
                dest = torch.empty_like(streams)
                bd = min(triton.next_power_of_2(d), 128)
                # Include masked lanes of the final tile in the offset bound.
                narrow = m * n * d + bd <= 2**31
                _launch_cached(
                    _read_prefill, (m * triton.cdiv(d, bd), 1, 1),
                    (streams, pre, out, dest, idx), (n, d, bd, narrow), num_warps=1,
                )
        if prefill:
            # The private edge owns the destination until a matching write.
            residual._xhc_prefill = (
                dest, stream_version, idx_version, producer, write_check, ctx.active_dots,
            )
        else:
            _launch_cached(
                _xhc_full_read_fwd_kernel, (triton.cdiv(m, 4), triton.cdiv(d, 256), 1),
                (streams, pre, out), (m, n, d, 4, 256), num_warps=4,
            )
        if temporal:
            saved = (out, conv_gate, taps, *filters)
            out = filtered if filtered is not None else _temporal_forward(out, conv_gate, taps, ctx.amp)
        else:
            saved = ()
        ctx.compact_weights = projected is not None and weights.size(1) == 36
        # Only dW needs the normalized activation. The stream gradient
        # uses the original data and rstd even when all projections freeze.
        if not any(ctx.needs_input_grad[2:5]):
            flat = None
        ctx.save_for_backward(streams, index_source, flat, rstd, weights, logits, gates, pre, post, local, *saved)
        # Private view for the matching write. We split its VJP across
        # the two functions so its upstream gradient can be shared unchanged.
        ctx.set_materialize_grads(False)
        return out, local, post, residual

    @staticmethod
    def backward(ctx, dout, dlocal, dpost, dresidual):
        streams, idx, flat, rstd, weights, logits, gates, pre, post, local, *temporal = _unpack_dense(ctx)
        # A loss using only the mixing coefficients has no temporal derivative.
        temporal_vjp = bool(temporal) and dout is not None
        b, t, n, d = streams.shape
        m, k = b * t, idx.numel()
        if dout is None:
            dout = streams.new_zeros((b, t, d))
        if dlocal is None:
            dlocal = torch.zeros_like(local)
        if dpost is None:
            dpost = torch.zeros_like(post)
        # Gradient hooks can return a negative view with contiguous
        # strides. Check the usual paired case in one native call.
        ops = _eager_ops(streams)
        if ops is None or not ops.dense_storage((dout, dlocal, dpost)):
            dout = dout.resolve_neg().contiguous()
            dlocal = dlocal.resolve_neg().contiguous()
            dpost = dpost.resolve_neg().contiguous()
        defer_mix = k == 4 and dresidual is not None
        groups = triton.cdiv(m, 32)
        cols = n + k + k * k + 3
        early_project = (
            ctx.needs_input_grad[0] and defer_mix and n == 16 and d in (1024, 1536)
            and m >= 1024 and m % 8 == 0 and not torch.compiler.is_compiling()
            and not torch.is_grad_enabled() and is_sm90(streams.get_device())
        )
        native = _native_xhc() if early_project else None
        read_grads = None
        if native is not None and ops is not None:
            projection = ()
            if (flat is not None and 64 < groups <= 256 and m % 32 == 0
                    and ctx.proj_dtypes == (torch.float32,) * 3 and type(flat) is torch.Tensor
                    and (not torch.is_autocast_enabled("cuda")
                         or torch.get_autocast_dtype("cuda") == torch.bfloat16)):
                projection = (weights, rstd, local, flat, gates, post, dpost, dlocal, ctx.compact_weights)
            read_grads = native.read_gradients(
                streams, pre, dout, dresidual, idx, logits, tuple(temporal) if temporal_vjp else (),
                ctx.amp if temporal_vjp else False, ctx.active_dots, projection,
            )
        if read_grads is not None:
            # Complete projections need no Python wrappers for scratch.
            # Partial projections return the inputs to the generic kernels.
            if len(read_grads) == 3:
                ds, params, temporal_grads = read_grads
                if temporal and not temporal_vjp:
                    temporal_grads = (None,) * 4
                return ds, None, *params, None, None, *temporal_grads
            ds, dpre, dlogits, partial, dout, temp = read_grads
            del read_grads
            if temporal_vjp:
                extra, reduce_args = _temporal_reduce_args(m // 128, d // 64, d, ctx.amp)
        else:
            # The native read accepts one vector shared by all streams.
            # Only the generic kernels require a dense residual gradient.
            if dresidual is not None:
                dresidual = dresidual.resolve_neg().contiguous()
            if temporal_vjp:
                dout, temp, extra, reduce_args = _temporal_partials(dout, ctx.amp, *temporal)
            if ops is not None:
                ds, dpre, dlogits, partial = ops.read_grads(streams, pre, logits, groups, cols)
            else:
                ds = torch.empty_like(streams)
                dpre = torch.empty_like(pre)
                dlogits = logits.new_empty((m, triton.cdiv(n + k + k * k, 32) * 32))
                partial = rstd.new_empty((groups, cols))
            rows, bd = (1, 512) if defer_mix and d % 512 == 0 else (4, 256)
            _launch_cached(
                _xhc_full_read_bwd_kernel, (triton.cdiv(m, rows) * n, 1, 1),
                (streams, pre, dout, ds, dpre, dresidual, idx if defer_mix else None),
                (m, n, d, rows, bd, early_project), num_warps=rows,
            )
        if temporal_vjp:
            temporal_grads = (temp[3], *temp[1])
        else:
            temp, extra, reduce_args = None, 0, (None,) * 7
            temporal_grads = (None,) * 4 if temporal else ()
        _launch_cached(
            _read_gates_bwd, (groups + extra, 1, 1),
            (logits, gates, pre, post, local, dpre, dpost, dlocal, dlogits, partial, temp),
            (m, logits.stride(0), dlogits.stride(0), n, k, 32, *reduce_args),
        )
        del temp
        projected = False
        if native is not None:
            projected = native.backward(
                weights, dlogits, streams, idx, rstd, dresidual, local, pre, dout, ds, ctx.compact_weights,
            )
        if flat is not None:
            dw = flat.T @ dlogits
            if ops is not None:
                dwp, dwo, dwl, dbp, dbo, dbl, dgates = ops.projection_grads(
                    streams, k * d, n, k, *ctx.proj_dtypes,
                )
            else:
                wp_type, wo_type, wl_type = ctx.proj_dtypes
                dwp = streams.new_empty((k * d, n), dtype=wp_type)
                dwo = streams.new_empty((k * d, k), dtype=wo_type)
                dwl = streams.new_empty((k * d, k * k), dtype=wl_type)
                dbp, dbo = rstd.new_empty(n), rstd.new_empty(k)
                dbl, dgates = rstd.new_empty(k * k), rstd.new_empty(3)
            blocks = triton.cdiv(k * d, 32) + n + k + k * k + 3
            _launch_cached(
                _unpack_projection_grad, (blocks, 1, 1),
                (dwp, dwo, dwl, dw, partial, dbp, dbo, dbl, dgates),
                (k * d, groups, n, k, dw.stride(0), 32, min(512, triton.next_power_of_2(groups))),
            )
        else:
            dwp = dwo = dwl = None
            dbp, dbo, dbl, dgates = partial.sum(0).split((n, k, k * k, 3))
        if ctx.needs_input_grad[0] and not projected:
            if ctx.compact_weights:
                weights = _restore_projection(weights)
            dflat = dlogits @ weights.T
            if defer_mix:
                dresidual = dresidual.contiguous()
                # Keep two or three full tiles resident on four warps.
                tiled = d % 512 == 0 and 512 < d <= 3 * 512
                bd = 512 if tiled else triton.next_power_of_2(d)
                # Three live tiles benefit from packed BF16 operands in
                # the dot product. Keep shorter rows on the plain path.
                pack = torch.version.cuda is not None and d > 2 * bd and dflat.dtype == torch.bfloat16
                _launch_cached(
                    _paired_rms_bwd, (m, 1, 1),
                    (streams, idx, rstd, dflat, ds, dresidual, local, pre, dout),
                    (n, k, d, bd, pack), num_warps=4 if tiled else 8,
                )
            else:
                _launch_cached(
                    _active_rms_kernel, (m, 1, 1),
                    (streams, idx, None, rstd, dflat, ds),
                    (None, n, k, d, triton.next_power_of_2(d), True), num_warps=8,
                )
        return ds, None, dwp, dwo, dwl, dbp, dbo, dbl, dgates, None, None, *temporal_grads


def _read_with_residual(streams, active_idx, params, eps, prefill, temporal):
    out, local, post, residual = _XhcRead.apply(
        streams if prefill else streams.contiguous(), active_idx if prefill else active_idx.contiguous(),
        *params, eps, prefill, *temporal,
    )
    # Keep the public three-tensor API. The optional view travels with this
    # particular read, without shared module state or input mutation.
    if (not torch.compiler.is_compiling() and streams.requires_grad
            and residual.grad_fn is not None and residual._base is streams):
        local._xhc_residual = residual
        local._xhc_idx = active_idx
    return out, local, post


def _read_vjp(saved, grads, amp):
    """Reuse the ordinary VJP for a partial or transformed native read."""
    from types import SimpleNamespace

    ctx = SimpleNamespace(saved_tensors=saved, amp=amp, compact_weights=True, active_dots=None,
                          needs_input_grad=(True,), proj_dtypes=(torch.float32,) * 3)
    result = _XhcRead.backward(ctx, *grads)
    # The native Function takes its two non-tensor arguments last.
    return result[:9] + result[11:] + (None, None)


def _try_paired_read(streams, active_idx, params, filters, gate, eps):
    """Check ordinary paired reads in one pass before the general dispatcher."""
    if (not is_cuda_bf16(streams) or not torch.is_grad_enabled() or not isinstance(eps, (float, int))
            or torch.compiler.is_compiling() or streams.get_device() != torch.cuda.current_device()
            or (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != torch.bfloat16)):
        return None
    ops = _eager_ops(streams)
    if ops is None or not ops.read_ready(streams, active_idx, MAX_ROW, params, filters, gate):
        return None
    temporal = () if filters is None else (gate, *filters)
    native_out = _try_native_eager_read(streams, active_idx, params, temporal, eps)
    if native_out is not None:
        return native_out
    return _read_with_residual(streams, active_idx, params, eps, True, temporal)


def xhc_read_fused(
    streams: torch.Tensor,
    active_idx: torch.Tensor,
    proj_pre: torch.Tensor,
    bias_pre: torch.Tensor,
    proj_local: torch.Tensor,
    bias_local: torch.Tensor,
    proj_post: torch.Tensor,
    bias_post: torch.Tensor,
    gates: torch.Tensor,
    *,
    conv_weight: torch.Tensor | None = None,
    conv_gate: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, t, n, d = streams.shape
    k = active_idx.numel()
    eligible = (
        is_cuda_bf16(streams) and isinstance(norm_eps, (float, int))
        and n in (4, 8, 16) and k in (2, 4, 8) and 0 < k * d <= MAX_ROW
        and active_idx.ndim == 1 and active_idx.dtype in (torch.int32, torch.int64)
        and active_idx.device == streams.device
        and (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") == streams.dtype)
    )
    prefill = (eligible and k == 4 and n > k and not torch.compiler.is_compiling()
               and torch.is_grad_enabled() and streams.requires_grad
               and streams.is_contiguous() and streams._base is None and not streams.is_inference()
               and not streams.is_neg()
               and active_idx.is_contiguous() and not active_idx.is_inference())
    params = (proj_pre, proj_post, proj_local, bias_pre, bias_post, bias_local, gates)
    temporal = ()
    gated = False
    if conv_weight is not None:
        if len(conv_weight) != 3 or any(w.shape != (d, 1, size) or w.device != streams.device
                                        for w, size in zip(conv_weight, (4, 8, 12))):
            raise ValueError("xHC temporal weights must have widths 4, 8 and 12 on the streams device")
        gated = (conv_gate is not None and conv_gate.shape == (4,) and conv_gate.device == streams.device
                and all(w.dtype in (torch.float32, torch.bfloat16) for w in conv_weight)
                and (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") == torch.bfloat16))
    if (
        eligible and proj_pre.shape == (k * d, n) and proj_post.shape == (k * d, k)
        and proj_local.shape == (k * d, k * k)
        and all(p.dtype in (torch.bfloat16, torch.float32) for p in (proj_pre, proj_post, proj_local))
        and bias_pre.shape == (n,) and bias_post.shape == (k,)
        and bias_local.shape == (k * k,) and gates.shape == (3,)
        and all(x.device == streams.device for x in params)
    ):
        params = tuple(p.resolve_neg().contiguous() for p in (
            proj_pre, proj_post, proj_local, bias_pre.float(), bias_post.float(), bias_local.float(), gates.float(),
        ))
        if gated and prefill:
            temporal = (conv_gate.float().resolve_neg().contiguous(),
                        *(w.resolve_neg().contiguous() for w in conv_weight))
        layer_input, h_local, h_post = _read_with_residual(
            streams.resolve_neg(), active_idx, params, norm_eps, prefill, temporal,
        )
    else:
        active_streams = streams.index_select(2, active_idx).contiguous()
        flat_act = F.rms_norm(active_streams.view(b, t, k * d), (k * d,), eps=norm_eps)

        # Fuse projection matmul by concatenating [proj_pre, proj_post, proj_local]
        w_all = torch.cat((proj_pre, proj_post, proj_local), dim=1).to(flat_act.dtype)
        logits = (flat_act @ w_all).float()
        pre_l, post_l, loc_l = logits.split((n, k, k * k), dim=-1)
        h_pre = torch.sigmoid(gates[0].float() * pre_l + bias_pre.float())
        h_post = 2.0 * torch.sigmoid(gates[1].float() * post_l + bias_post.float())
        h_local = F.softmax(gates[2].float() * loc_l.unflatten(-1, (k, k)) + bias_local.float().view(k, k), dim=-1)

        if h_pre.shape != (b, t, n):
            raise ValueError("xHC read coefficients must match the full stream count")
        layer_input = _FastXhcFullRead.apply(streams, h_pre)
    if conv_weight is not None and not temporal:
        if gated:
            layer_input = _gated_temporal(layer_input, conv_gate, conv_weight)
        else:
            branches = msar_temporal(layer_input, tuple(w.resolve_neg().contiguous() for w in conv_weight), fused=True)  # [B, T, 4, D]
            if conv_gate is not None:
                layer_input = torch.einsum("k,btkd->btd", conv_gate.float(), branches.float()).to(branches.dtype)
            else:
                layer_input = branches.mean(dim=2)
    return layer_input, h_local, h_post


def xhc_sparse_write_fused(
    streams: torch.Tensor,
    output: torch.Tensor,
    active_idx: torch.Tensor,
    h_local: torch.Tensor,
    h_post: torch.Tensor,
) -> torch.Tensor:
    # Reuse only the exact same input and intact autograd edge. Standalone
    # writes, different streams and detached coefficients use the ordinary path.
    residual = getattr(h_local, "_xhc_residual", None)
    if (
        residual is not None
        and residual._base is streams
        and residual.grad_fn is h_local.grad_fn
        and active_idx.is_contiguous()
        and h_local._xhc_idx is active_idx
    ):
        streams = residual
        result = _try_native_paired_write(streams, output, active_idx, h_local, h_post)
        if result is not None:
            return result
    return FastXhcSparseWrite.apply(streams, output, active_idx, h_local, h_post)


@triton.jit
def _temporal_gate(ptr, AMP: tl.constexpr):
    # Mirror the gate operand of the original float einsum. Under CUDA
    # autocast both its input and its gradient have a BF16 boundary.
    gate = tl.load(ptr)
    if AMP:
        gate = gate.to(tl.bfloat16).to(tl.float32)
    return gate


@triton.jit
def _xhc_temporal_fwd_kernel(
    X, GATE, WEIGHTS, Y,
    T: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr,
    AMP: tl.constexpr,
):
    """Load one causal window per channel and apply each tap to the whole tile."""
    tile = tl.program_id(0) // tl.cdiv(D, BD)
    channel = tl.program_id(0) % tl.cdiv(D, BD)
    batch = tile // tl.cdiv(T, BT)
    start = (tile % tl.cdiv(T, BT)) * BT
    cols = channel * BD + tl.arange(0, BD)
    valid = cols < D
    offsets = (batch.to(tl.int64) * T + start) * D + cols
    window = ()
    for j in tl.static_range(-11, BT):
        if j < 0:
            x = tl.load(X + offsets + j * D, valid & (start + j >= 0), 0.)
        elif T % BT == 0:
            x = tl.load(X + offsets + j * D, valid, 0.)
        else:
            x = tl.load(X + offsets + j * D, valid & (start + j < T), 0.)
        window += (x.to(tl.float32),)

    out = ()
    for j in tl.static_range(BT):
        out += (window[j + 11] * _temporal_gate(GATE, AMP),)
    for i in tl.static_range(3):
        branch = (tl.zeros((BD,), tl.float32),) * BT
        for r in tl.static_range(4 * (i + 1)):
            w = tl.load(WEIGHTS + (2 * i * (i + 1) + r) * D + cols, valid, 0.).to(tl.float32)
            next_branch = ()
            for j in tl.static_range(BT):
                x = window[j + 12 - 4 * (i + 1) + r]
                next_branch += (branch[j] + x * w,)
            branch = next_branch
        gate = _temporal_gate(GATE + i + 1, AMP)
        next_out = ()
        for j in tl.static_range(BT):
            next_out += (out[j] + branch[j].to(tl.bfloat16).to(tl.float32) * gate,)
        out = next_out
    for j in tl.static_range(BT):
        if T % BT == 0:
            tl.store(Y + offsets + j * D, out[j], valid)
        else:
            tl.store(Y + offsets + j * D, out[j], valid & (start + j < T))


@triton.jit
def _tap_fma(w, x, acc):
    # Expand two BF16 taps with integer operations. Keep x and the
    # accumulator in FP32 throughout the causal convolution.
    return tl.inline_asm_elementwise(
        """{
        .reg .b32 low,high;
        shl.b32 low,$2,16;
        and.b32 high,$2,0xffff0000;
        fma.rn.f32 $0,low,$3,$5;
        fma.rn.f32 $1,high,$4,$6;
        }""", constraints="=f,=f,r,f,f,f,f", args=[w, x, acc], dtype=tl.float32,
        is_pure=True, pack=2,
    )


@triton.jit
def _xhc_temporal_dw_kernel(
    X, GATE, WEIGHTS, DY, DW, DG,
    T: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr,
    AMP: tl.constexpr, LOOKAHEAD: tl.constexpr, PACK: tl.constexpr = False,
):
    """Accumulate filter and gate gradients over a long temporal tile."""
    tile = tl.program_id(0)
    channel = tl.program_id(1)
    batch = tile // tl.cdiv(T, BT)
    start = (tile % tl.cdiv(T, BT)) * BT
    cols = channel * BD + tl.arange(0, BD)
    valid = cols < D
    offsets = (batch.to(tl.int64) * T + start) * D + cols
    zero = tl.zeros((BD,), tl.float32)
    history = ()
    for j in tl.static_range(11):
        history += (tl.load(X + offsets + (j - 11) * D, valid & (start + j >= 11), 0.0).to(tl.float32),)

    # Filters start at taps 0, 4 and 12, i.e. 2*i*(i+1).
    weights = ()
    for i in tl.static_range(3):
        for r in tl.static_range(4 * (i + 1)):
            w = tl.load(WEIGHTS + (2 * i * (i + 1) + r) * D + cols, valid, 0.0)
            weights += (w,)
    dw = (zero,) * 24
    dg = (zero,) * 4
    # Keep upcoming samples in BF16 until consumption, overlapping
    # their loads with the current group of filter gradients.
    future = ()
    for j in tl.static_range(LOOKAHEAD):
        live = valid & (start + j < T)
        future += ((tl.load(X + offsets + j * D, live, 0.0),
                    tl.load(DY + offsets + j * D, live, 0.0)),)
    # Overlap each eight-sample group with the next set of loads.
    unroll: tl.constexpr = 8 if PACK else 4
    for step in tl.range(0, BT, num_stages=1, loop_unroll_factor=unroll):
        ahead = step + LOOKAHEAD
        mask = valid & (ahead < BT)
        if T % BT != 0:
            mask &= start + ahead < T
        raw = future[0][0].to(tl.float32)
        dy = future[0][1].to(tl.float32)
        future = future[1:] + ((tl.load(X + offsets + ahead * D, mask, 0.0),
                                tl.load(DY + offsets + ahead * D, mask, 0.0)),)
        next_dg = (dg[0] + raw * dy,)
        next_dw = ()
        window = history + (raw,)
        for i in tl.static_range(3):
            gate = _temporal_gate(GATE + i + 1, AMP)
            grad = (dy * gate).to(tl.bfloat16).to(tl.float32)
            branch = zero
            for r in tl.static_range(4 * (i + 1)):
                x = window[12 - 4 * (i + 1) + r]
                w = weights[2 * i * (i + 1) + r]
                if PACK:
                    branch = _tap_fma(w, x, branch)
                else:
                    branch += x * w.to(tl.float32)
                next_dw += (dw[2 * i * (i + 1) + r] + x * grad,)
            branch = branch.to(tl.bfloat16).to(tl.float32)
            next_dg += (dg[i + 1] + dy * branch,)
        history = window[1:]
        dw = next_dw
        dg = next_dg
    for tap_id in tl.static_range(24):
        tl.store(DW + (tile * 24 + tap_id) * D + cols, dw[tap_id], valid)
    for gate_id in tl.static_range(4):
        tl.store(DG + (tile * tl.cdiv(D, BD) + channel) * 4 + gate_id, tl.sum(dg[gate_id]))

@triton.jit
def _xhc_temporal_dx_kernel(
    DY, GATE, WEIGHTS, DX,
    T: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr,
    AMP: tl.constexpr,
):
    """Accumulate adjacent input gradients in parallel, in filter and tap order."""
    tile = tl.program_id(0) // tl.cdiv(D, BD)
    channel = tl.program_id(0) % tl.cdiv(D, BD)
    batch = tile // tl.cdiv(T, BT)
    start = (tile % tl.cdiv(T, BT)) * BT
    cols = channel * BD + tl.arange(0, BD)
    valid = cols < D
    offsets = (batch.to(tl.int64) * T + start) * D + cols

    # All three causal filters share the same future samples. Mask the
    # eleven-sample halo at each sequence boundary, even on full tiles.
    window = ()
    for j in tl.static_range(BT + 11):
        if j < BT and T % BT == 0:
            dy = tl.load(DY + offsets + j * D, valid, 0.)
        else:
            dy = tl.load(DY + offsets + j * D, valid & (start + j < T), 0.)
        window += (dy.to(tl.float32),)

    dx = (tl.zeros((BD,), tl.float32),) * BT
    for i in tl.static_range(3):
        gate = _temporal_gate(GATE + i + 1, AMP)
        grads = ()
        for j in tl.static_range(BT + 4 * (i + 1) - 1):
            grads += ((window[j] * gate).to(tl.bfloat16).to(tl.float32),)
        # Each tap contributes to the entire tile. Keep a single
        # branch's rounded gradients live at a time.
        for r in tl.static_range(4 * (i + 1)):
            w = tl.load(WEIGHTS + (2 * i * (i + 1) + r) * D + cols, valid, 0.).to(tl.float32)
            next_dx = ()
            for j in tl.static_range(BT):
                g = grads[j + 4 * (i + 1) - 1 - r]
                next_dx += (tl.fma(g, w, dx[j]),)
            dx = next_dx
    direct = _temporal_gate(GATE, AMP)
    for j in tl.static_range(BT):
        val = dx[j].to(tl.bfloat16) + (window[j] * direct).to(tl.bfloat16)
        if T % BT == 0:
            tl.store(DX + offsets + j * D, val, valid)
        else:
            tl.store(DX + offsets + j * D, val, valid & (start + j < T))


def _temporal_forward(x, gate, packed, amp):
    b, t, d = x.shape
    if (t % 128 == 0 and d % 64 == 0 and x.numel() >= 2**21 and _eager_ops(x) is not None
            and is_sm90(x.get_device())):
        native = _native_xhc()
        if native is not None:
            y = native.temporal_forward(x, gate, packed, amp)
            if y is not None:
                return y
    y = torch.empty_like(x)
    bt, bd = 16, 64
    _launch_cached(
        _xhc_temporal_fwd_kernel, (b * triton.cdiv(t, bt) * triton.cdiv(d, bd), 1, 1),
        (x, gate, packed, y),
        (t, d, bt, bd, amp), num_warps=1,
    )
    return y


def _temporal_partials(dy, amp, x, gate, packed, *weights):
    b, t, d = x.shape
    dy = dy.resolve_neg().contiguous()
    dx = torch.empty_like(x)
    bt, bd = (32 if t >= 512 else 8), 32
    # Keep the direct path's product rounded before the final BF16 add.
    _launch_cached(
        _xhc_temporal_dx_kernel, (b * triton.cdiv(t, bt) * triton.cdiv(d, bd), 1, 1),
        (dy, gate, packed, dx),
        (t, d, bt, bd, amp), num_warps=1, enable_fp_fusion=False,
    )
    # Larger blocks halve the filter-gradient scratch on long sequences.
    bt, bd = (128 if t >= 128 else 64), 64
    tiles, blocks = b * triton.cdiv(t, bt), triton.cdiv(d, bd)
    # Recompute the forward branches for dgate while accumulating the
    # filter gradients, avoiding a saved [B,T,4,D] activation.
    ops = _eager_ops(x)
    if ops is not None:
        dw, dg, grads, dgate = ops.temporal_grads(x, gate, *weights, tiles, blocks)
    else:
        dw = torch.empty((tiles, 24, d), device=x.device, dtype=torch.float32)
        dg = torch.empty((tiles * blocks, 4), device=x.device, dtype=torch.float32)
        grads = tuple(torch.empty_like(w) for w in weights)
        dgate = torch.empty_like(gate)
    # Deeper prefetch trades occupancy for latency hiding on small grids.
    pack = torch.version.cuda is not None and t % bt == 0 and d % bd == 0 and packed.dtype == torch.bfloat16
    native = None
    if (pack and bt == 128 and ops is not None and not torch.is_grad_enabled()
            and is_sm90(x.get_device())):
        native = _native_xhc()
    if native is None or not native.temporal_partials(x, gate, packed, dy, dw, dg, amp):
        lookahead = 8 if pack else (16 if tiles * blocks < 1024 else 4)
        _launch_cached(
            _xhc_temporal_dw_kernel, (tiles, blocks, 1),
            (x, gate, packed, dy, dw, dg),
            (t, d, bt, bd, amp, lookahead, pack), num_warps=1,
        )
    extra, args = _temporal_reduce_args(tiles, blocks, d, amp)
    return dx, (dw, grads, dg, dgate), extra, args


def _temporal_reduce_args(tiles, blocks, d, amp):
    bt = min(triton.next_power_of_2(tiles), 128)
    bg = min(triton.next_power_of_2(tiles * blocks), 4096)
    args = (tiles, tiles * blocks, d, bt, 32, bg, amp)
    return 24 * triton.cdiv(d, 32) + 4, args


class _GatedTemporal(torch.autograd.Function):
    """Separate temporal node for reads without the paired projection path."""

    @staticmethod
    def forward(ctx, x, gate, *weights):
        d = x.shape[-1]
        ctx.amp = torch.is_autocast_enabled("cuda")
        packed = x.new_empty((24, d), dtype=torch.bfloat16)
        _launch_cached(
            _pack_temporal_filters, (24 * triton.cdiv(d, 64), 1, 1),
            (packed, weights), (d, 64), num_warps=2,
        )
        ctx.save_for_backward(x, gate, packed, *weights)
        return _temporal_forward(x, gate, packed, ctx.amp)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        dx, temp, blocks, args = _temporal_partials(dy, ctx.amp, *_unpack_dense(ctx))
        _launch_cached(_xhc_temporal_reduce_kernel, (blocks, 1, 1), temp, (0, *args), num_warps=4)
        return dx, temp[3], *temp[1]


def _gated_temporal(x, gate, weights):
    return _GatedTemporal.apply(
        x.resolve_neg().contiguous(), gate.float().resolve_neg().contiguous(),
        *(w.resolve_neg().contiguous() for w in weights),
    )


__all__ = [
    "FastXhcSparseWrite",
    "_read_vjp",
    "_try_paired_read",
    "can_use_xhc_triton",
    "xhc_read_fused",
    "xhc_sparse_write_fused",
]


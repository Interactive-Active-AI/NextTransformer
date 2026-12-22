"""Fused Triton kernels for xHC (16-stream read, 4-stream active sparse mix & write)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from flash_residuals.ops.msar import temporal as msar_temporal
from flash_residuals.utils.precision import MAX_ROW, is_cuda_bf16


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
        acc += w * v
    tl.store(OUT + rows[:, None] * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _xhc_full_read_bwd_kernel(
    STREAMS, H_PRE, G_OUT, D_STREAMS, D_PRE,
    M, N: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Single-pass backward for N-stream read -> d_streams `[M, N, D]` and d_pre `[M, N]`."""
    pid_m = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M
    w = tl.load(H_PRE + rows * N + s, mask=live, other=0.0).to(tl.float32)[:, None]
    dp = tl.zeros((ROWS,), dtype=tl.float32)
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        g = tl.load(G_OUT + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        v = tl.load(STREAMS + (rows[:, None] * N + s) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        dp += tl.sum(g * v, axis=1)
        tl.store(D_STREAMS + (rows[:, None] * N + s) * D + cols[None, :], (w * g).to(tl.bfloat16), mask=mask)
    tl.store(D_PRE + rows * N + s, dp, mask=live)


@triton.jit
def _xhc_sparse_mix_write_fwd_kernel(
    STREAMS, OUTPUT, ACT_IDX, H_LOCAL, H_POST, OUT,
    M, N: tl.constexpr, K_ACT: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Sparse write: copies unselected streams bit-exactly and fuses K_ACT x K_ACT local mix + write on active streams."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]

    # Load active stream indices
    a0 = tl.load(ACT_IDX + 0)
    a1 = tl.load(ACT_IDX + 1) if K_ACT >= 2 else 0
    a2 = tl.load(ACT_IDX + 2) if K_ACT >= 3 else 0
    a3 = tl.load(ACT_IDX + 3) if K_ACT >= 4 else 0

    # Copy all streams first (bit-exact preservation of unselected streams!)
    for s in tl.static_range(N):
        off = (rows[:, None] * N + s) * D + cols[None, :]
        v = tl.load(STREAMS + off, mask=mask, other=0.0)
        tl.store(OUT + off, v, mask=mask)

    # Now compute local mix + sparse write for the K_ACT active streams
    y = tl.load(OUTPUT + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if K_ACT == 4:
        s0 = tl.load(STREAMS + (rows[:, None] * N + a0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(STREAMS + (rows[:, None] * N + a1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(STREAMS + (rows[:, None] * N + a2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(STREAMS + (rows[:, None] * N + a3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        for i in tl.static_range(4):
            ai = a0 if i == 0 else (a1 if i == 1 else (a2 if i == 2 else a3))
            r0 = tl.load(H_LOCAL + rows * 16 + i * 4 + 0, mask=live, other=0.0).to(tl.float32)[:, None]
            r1 = tl.load(H_LOCAL + rows * 16 + i * 4 + 1, mask=live, other=0.0).to(tl.float32)[:, None]
            r2 = tl.load(H_LOCAL + rows * 16 + i * 4 + 2, mask=live, other=0.0).to(tl.float32)[:, None]
            r3 = tl.load(H_LOCAL + rows * 16 + i * 4 + 3, mask=live, other=0.0).to(tl.float32)[:, None]
            po = tl.load(H_POST + rows * 4 + i, mask=live, other=0.0).to(tl.float32)[:, None]
            val = (r0 * s0 + r1 * s1 + r2 * s2 + r3 * s3 + po * y).to(tl.bfloat16)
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
    live = rows < M

    if K_ACT == 4:
        a0 = tl.load(ACT_IDX + 0); a1 = tl.load(ACT_IDX + 1)
        a2 = tl.load(ACT_IDX + 2); a3 = tl.load(ACT_IDX + 3)
        po0 = tl.load(H_POST + rows * 4 + 0, mask=live, other=0.0).to(tl.float32)[:, None]
        po1 = tl.load(H_POST + rows * 4 + 1, mask=live, other=0.0).to(tl.float32)[:, None]
        po2 = tl.load(H_POST + rows * 4 + 2, mask=live, other=0.0).to(tl.float32)[:, None]
        po3 = tl.load(H_POST + rows * 4 + 3, mask=live, other=0.0).to(tl.float32)[:, None]

        r00 = tl.load(H_LOCAL + rows * 16 + 0, mask=live, other=0.0).to(tl.float32)[:, None]
        r01 = tl.load(H_LOCAL + rows * 16 + 1, mask=live, other=0.0).to(tl.float32)[:, None]
        r02 = tl.load(H_LOCAL + rows * 16 + 2, mask=live, other=0.0).to(tl.float32)[:, None]
        r03 = tl.load(H_LOCAL + rows * 16 + 3, mask=live, other=0.0).to(tl.float32)[:, None]
        r10 = tl.load(H_LOCAL + rows * 16 + 4, mask=live, other=0.0).to(tl.float32)[:, None]
        r11 = tl.load(H_LOCAL + rows * 16 + 5, mask=live, other=0.0).to(tl.float32)[:, None]
        r12 = tl.load(H_LOCAL + rows * 16 + 6, mask=live, other=0.0).to(tl.float32)[:, None]
        r13 = tl.load(H_LOCAL + rows * 16 + 7, mask=live, other=0.0).to(tl.float32)[:, None]
        r20 = tl.load(H_LOCAL + rows * 16 + 8, mask=live, other=0.0).to(tl.float32)[:, None]
        r21 = tl.load(H_LOCAL + rows * 16 + 9, mask=live, other=0.0).to(tl.float32)[:, None]
        r22 = tl.load(H_LOCAL + rows * 16 + 10, mask=live, other=0.0).to(tl.float32)[:, None]
        r23 = tl.load(H_LOCAL + rows * 16 + 11, mask=live, other=0.0).to(tl.float32)[:, None]
        r30 = tl.load(H_LOCAL + rows * 16 + 12, mask=live, other=0.0).to(tl.float32)[:, None]
        r31 = tl.load(H_LOCAL + rows * 16 + 13, mask=live, other=0.0).to(tl.float32)[:, None]
        r32 = tl.load(H_LOCAL + rows * 16 + 14, mask=live, other=0.0).to(tl.float32)[:, None]
        r33 = tl.load(H_LOCAL + rows * 16 + 15, mask=live, other=0.0).to(tl.float32)[:, None]

        dpo0 = tl.zeros((ROWS,), dtype=tl.float32); dpo1 = tl.zeros((ROWS,), dtype=tl.float32)
        dpo2 = tl.zeros((ROWS,), dtype=tl.float32); dpo3 = tl.zeros((ROWS,), dtype=tl.float32)
        dr00 = tl.zeros((ROWS,), dtype=tl.float32); dr01 = tl.zeros((ROWS,), dtype=tl.float32)
        dr02 = tl.zeros((ROWS,), dtype=tl.float32); dr03 = tl.zeros((ROWS,), dtype=tl.float32)
        dr10 = tl.zeros((ROWS,), dtype=tl.float32); dr11 = tl.zeros((ROWS,), dtype=tl.float32)
        dr12 = tl.zeros((ROWS,), dtype=tl.float32); dr13 = tl.zeros((ROWS,), dtype=tl.float32)
        dr20 = tl.zeros((ROWS,), dtype=tl.float32); dr21 = tl.zeros((ROWS,), dtype=tl.float32)
        dr22 = tl.zeros((ROWS,), dtype=tl.float32); dr23 = tl.zeros((ROWS,), dtype=tl.float32)
        dr30 = tl.zeros((ROWS,), dtype=tl.float32); dr31 = tl.zeros((ROWS,), dtype=tl.float32)
        dr32 = tl.zeros((ROWS,), dtype=tl.float32); dr33 = tl.zeros((ROWS,), dtype=tl.float32)

        for d0 in range(0, D, BD):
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

            dpo0 += tl.sum(g0 * y, axis=1); dpo1 += tl.sum(g1 * y, axis=1)
            dpo2 += tl.sum(g2 * y, axis=1); dpo3 += tl.sum(g3 * y, axis=1)
            dr00 += tl.sum(g0 * s0, axis=1); dr01 += tl.sum(g0 * s1, axis=1); dr02 += tl.sum(g0 * s2, axis=1); dr03 += tl.sum(g0 * s3, axis=1)
            dr10 += tl.sum(g1 * s0, axis=1); dr11 += tl.sum(g1 * s1, axis=1); dr12 += tl.sum(g1 * s2, axis=1); dr13 += tl.sum(g1 * s3, axis=1)
            dr20 += tl.sum(g2 * s0, axis=1); dr21 += tl.sum(g2 * s1, axis=1); dr22 += tl.sum(g2 * s2, axis=1); dr23 += tl.sum(g2 * s3, axis=1)
            dr30 += tl.sum(g3 * s0, axis=1); dr31 += tl.sum(g3 * s1, axis=1); dr32 += tl.sum(g3 * s2, axis=1); dr33 += tl.sum(g3 * s3, axis=1)

            dy = po0 * g0 + po1 * g1 + po2 * g2 + po3 * g3
            tl.store(D_OUT + rows[:, None] * D + cols[None, :], dy.to(tl.bfloat16), mask=mask)

            ds0 = r00 * g0 + r10 * g1 + r20 * g2 + r30 * g3
            ds1 = r01 * g0 + r11 * g1 + r21 * g2 + r31 * g3
            ds2 = r02 * g0 + r12 * g1 + r22 * g2 + r32 * g3
            ds3 = r03 * g0 + r13 * g1 + r23 * g2 + r33 * g3
            tl.store(D_STREAMS + (rows[:, None] * N + a0) * D + cols[None, :], ds0.to(tl.bfloat16), mask=mask)
            tl.store(D_STREAMS + (rows[:, None] * N + a1) * D + cols[None, :], ds1.to(tl.bfloat16), mask=mask)
            tl.store(D_STREAMS + (rows[:, None] * N + a2) * D + cols[None, :], ds2.to(tl.bfloat16), mask=mask)
            tl.store(D_STREAMS + (rows[:, None] * N + a3) * D + cols[None, :], ds3.to(tl.bfloat16), mask=mask)

        tl.store(D_POST + rows * 4 + 0, dpo0, mask=live); tl.store(D_POST + rows * 4 + 1, dpo1, mask=live)
        tl.store(D_POST + rows * 4 + 2, dpo2, mask=live); tl.store(D_POST + rows * 4 + 3, dpo3, mask=live)
        tl.store(D_LOCAL + rows * 16 + 0, dr00, mask=live); tl.store(D_LOCAL + rows * 16 + 1, dr01, mask=live)
        tl.store(D_LOCAL + rows * 16 + 2, dr02, mask=live); tl.store(D_LOCAL + rows * 16 + 3, dr03, mask=live)
        tl.store(D_LOCAL + rows * 16 + 4, dr10, mask=live); tl.store(D_LOCAL + rows * 16 + 5, dr11, mask=live)
        tl.store(D_LOCAL + rows * 16 + 6, dr12, mask=live); tl.store(D_LOCAL + rows * 16 + 7, dr13, mask=live)
        tl.store(D_LOCAL + rows * 16 + 8, dr20, mask=live); tl.store(D_LOCAL + rows * 16 + 9, dr21, mask=live)
        tl.store(D_LOCAL + rows * 16 + 10, dr22, mask=live); tl.store(D_LOCAL + rows * 16 + 11, dr23, mask=live)
        tl.store(D_LOCAL + rows * 16 + 12, dr30, mask=live); tl.store(D_LOCAL + rows * 16 + 13, dr31, mask=live)
        tl.store(D_LOCAL + rows * 16 + 14, dr32, mask=live); tl.store(D_LOCAL + rows * 16 + 15, dr33, mask=live)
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
        s_c = streams if streams.is_contiguous() else streams.contiguous()
        p_c = h_pre if h_pre.is_contiguous() else h_pre.contiguous()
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
        s_c, p_c = ctx.saved_tensors
        g_c = g_out if g_out.is_contiguous() else g_out.contiguous()
        b, t, n, d = s_c.shape
        m = b * t
        d_streams = torch.empty_like(s_c)
        d_pre = torch.empty((b, t, n), device=s_c.device, dtype=torch.float32)
        rows, bd = 4, (256 if d >= 256 else 128)
        _xhc_full_read_bwd_kernel[(triton.cdiv(m, rows), n)](
            s_c, p_c, g_c, d_streams, d_pre, m, N=n, D=d, ROWS=rows, BD=bd, num_warps=4,
        )
        return d_streams, d_pre.to(ctx.pre_dtype)


class FastXhcSparseWrite(torch.autograd.Function):
    """Fused sparse write updating only active_idx streams and preserving unselected streams bit-exactly."""

    @staticmethod
    def forward(ctx, streams, output, active_idx, h_local, h_post):
        s_c = streams if streams.is_contiguous() else streams.contiguous()
        o_c = output if output.is_contiguous() else output.contiguous()
        if not can_use_xhc_triton(streams, active_idx):
            raise ValueError("expected CUDA BF16 streams and an integer vector of active indices")
        b, t, n, d = streams.shape
        k = active_idx.numel()
        if (output.shape != (b, t, d) or output.dtype != streams.dtype
                or h_local.shape != (b, t, k, k) or h_post.shape != (b, t, k)
                or any(x.device != streams.device for x in (output, h_local, h_post))
                or any(x.dtype not in (torch.float32, torch.bfloat16) for x in (h_local, h_post))):
            raise ValueError("xHC output or mixing coefficients do not match the active streams")
        # Check before narrowing to int32 and indexing raw device pointers.
        ordered = active_idx.sort().values
        torch._assert_async((ordered[0] >= 0) & (ordered[-1] < n) & (ordered[1:] > ordered[:-1]).all(),
                            "xHC active indices must be distinct and in range")
        idx_c = active_idx.to(torch.int32).contiguous()
        hl_c = h_local if h_local.is_contiguous() else h_local.contiguous()
        hp_c = h_post if h_post.is_contiguous() else h_post.contiguous()
        k_act = k
        m = b * t
        out = torch.empty_like(s_c)
        rows, bd = 4, (256 if d >= 256 else 128)
        _xhc_sparse_mix_write_fwd_kernel[(triton.cdiv(m, rows), triton.cdiv(d, bd))](
            s_c, o_c, idx_c, hl_c, hp_c, out, m, N=n, K_ACT=k_act, D=d, ROWS=rows, BD=bd, num_warps=4,
        )
        ctx.hl_dtype = h_local.dtype
        ctx.hp_dtype = h_post.dtype
        ctx.save_for_backward(s_c, o_c, idx_c, hl_c, hp_c)
        return out

    @staticmethod
    def backward(ctx, g_out):
        s_c, o_c, idx_c, hl_c, hp_c = ctx.saved_tensors
        g_c = g_out if g_out.is_contiguous() else g_out.contiguous()
        b, t, n, d = s_c.shape
        k_act = idx_c.numel()
        m = b * t
        # Start with clone of g_c so ALL unselected streams have bit-exact identity pass-through grad!
        d_streams = g_c.clone()
        d_out = torch.empty_like(o_c)
        d_local = torch.empty((b, t, k_act, k_act), device=s_c.device, dtype=torch.float32) if k_act == 4 else torch.zeros((b, t, k_act, k_act), device=s_c.device, dtype=torch.float32)
        d_post = torch.empty((b, t, k_act), device=s_c.device, dtype=torch.float32) if k_act == 4 else torch.zeros((b, t, k_act), device=s_c.device, dtype=torch.float32)
        rows, bd = 4, (256 if d >= 256 else 128)
        _xhc_sparse_mix_write_bwd_kernel[(triton.cdiv(m, rows),)](
            s_c, o_c, idx_c, hl_c, hp_c, g_c,
            d_streams, d_out, d_local, d_post, m, N=n, K_ACT=k_act, D=d, ROWS=rows, BD=bd, num_warps=4,
        )
        return d_streams, d_out, None, d_local.to(ctx.hl_dtype), d_post.to(ctx.hp_dtype)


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
    if conv_weight is not None:
        if len(conv_weight) != 3 or any(w.shape != (d, 1, size) or w.device != streams.device
                                        for w, size in zip(conv_weight, (4, 8, 12))):
            raise ValueError("xHC temporal weights must have widths 4, 8 and 12 on the streams device")
        branches = msar_temporal(layer_input, tuple(w.contiguous() for w in conv_weight), fused=True)  # [B, T, 4, D]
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
    return FastXhcSparseWrite.apply(streams, output, active_idx, h_local, h_post)

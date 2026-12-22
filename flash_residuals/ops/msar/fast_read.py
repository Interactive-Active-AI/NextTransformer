"""Memory-saving fused MSAR depth read & partial merge eliminating FP32 key stacking (fixes B=8 OOM)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from flash_residuals.ops.common._primitives import _ptr_tensor
from flash_residuals.utils.precision import HAS_TRITON, is_cuda_bf16


def can_use_msar_fast_read_triton(queries: torch.Tensor, sources: Sequence[torch.Tensor]) -> bool:
    if not (HAS_TRITON and len(sources) >= 1 and is_cuda_bf16(sources[0]) and sources[0].ndim == 4):
        return False
    b, t, n, d = sources[0].shape
    if n != 4 or d < 64 or d % 4 != 0 or b * t == 0 or queries.ndim != 3:
        return False
    q, qn, qd = queries.shape
    if q < 1 or q > 8 or qn != 4 or qd != d or queries.dtype not in (torch.float32, torch.bfloat16):
        return False
    dev = sources[0].device
    if dev.index != torch.cuda.current_device() or queries.device != dev:
        return False
    return all(is_cuda_bf16(s) and s.device == dev and s.shape == (b, t, 4, d) for s in sources)


@triton.jit
def _msar_logits_fwd_kernel(
    SRC_PTRS, Q_PTR, LOGITS, RSTD,
    M, EPS,
    C: tl.constexpr, Q: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fused MSAR depth scoring without stacking keys: reads each source[c, m, n, :] ONCE across all Q queries."""
    pid_mn = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    n = pid_mn % 4
    pid_m = pid_mn // 4
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    src_ptr = tl.load(SRC_PTRS + c).to(tl.pointer_type(tl.bfloat16))
    ss = tl.zeros((ROWS,), dtype=tl.float32)
    d0 = tl.zeros((ROWS,), dtype=tl.float32); d1 = tl.zeros((ROWS,), dtype=tl.float32)
    d2 = tl.zeros((ROWS,), dtype=tl.float32); d3 = tl.zeros((ROWS,), dtype=tl.float32)
    d4 = tl.zeros((ROWS,), dtype=tl.float32); d5 = tl.zeros((ROWS,), dtype=tl.float32)
    d6 = tl.zeros((ROWS,), dtype=tl.float32); d7 = tl.zeros((ROWS,), dtype=tl.float32)

    for col0 in range(0, D, BD):
        cols = col0 + tl.arange(0, BD)
        cmask = cols < D
        mask = live[:, None] & cmask[None, :]
        v = tl.load(src_ptr + (rows[:, None] * 4 + n) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        ss += tl.sum(v * v, axis=1)
        if Q >= 1:
            d0 += tl.sum(v * tl.load(Q_PTR + (0 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :], axis=1)
        if Q >= 2:
            d1 += tl.sum(v * tl.load(Q_PTR + (1 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :], axis=1)
        if Q >= 3:
            d2 += tl.sum(v * tl.load(Q_PTR + (2 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :], axis=1)
        if Q >= 4:
            d3 += tl.sum(v * tl.load(Q_PTR + (3 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :], axis=1)
        if Q >= 5:
            d4 += tl.sum(v * tl.load(Q_PTR + (4 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :], axis=1)
        if Q >= 6:
            d5 += tl.sum(v * tl.load(Q_PTR + (5 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :], axis=1)
        if Q >= 7:
            d6 += tl.sum(v * tl.load(Q_PTR + (6 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :], axis=1)
        if Q >= 8:
            d7 += tl.sum(v * tl.load(Q_PTR + (7 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :], axis=1)

    rstd = tl.rsqrt(ss * (1.0 / D) + EPS)
    # RSTD: [C, M, 4]; LOGITS: [Q, C, M, 4]
    tl.store(RSTD + (c * M + rows) * 4 + n, rstd, mask=live)
    stride_q = C * M * 4
    base_cm = (c * M + rows) * 4 + n
    if Q >= 1: tl.store(LOGITS + 0 * stride_q + base_cm, d0 * rstd, mask=live)
    if Q >= 2: tl.store(LOGITS + 1 * stride_q + base_cm, d1 * rstd, mask=live)
    if Q >= 3: tl.store(LOGITS + 2 * stride_q + base_cm, d2 * rstd, mask=live)
    if Q >= 4: tl.store(LOGITS + 3 * stride_q + base_cm, d3 * rstd, mask=live)
    if Q >= 5: tl.store(LOGITS + 4 * stride_q + base_cm, d4 * rstd, mask=live)
    if Q >= 6: tl.store(LOGITS + 5 * stride_q + base_cm, d5 * rstd, mask=live)
    if Q >= 7: tl.store(LOGITS + 6 * stride_q + base_cm, d6 * rstd, mask=live)
    if Q >= 8: tl.store(LOGITS + 7 * stride_q + base_cm, d7 * rstd, mask=live)


@triton.jit
def _msar_key_bwd_kernel(
    SRC_PTRS, Q_PTR, DLOGITS, RSTD, DSRC_PTRS, DQ_PTR,
    M, C: tl.constexpr, Q: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fused key/query RMSNorm backward adding key grad directly into DSRC[c] without saving stacked FP32 keys."""
    pid_mn = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    n = pid_mn % 4
    pid_m = pid_mn // 4
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    src_ptr = tl.load(SRC_PTRS + c).to(tl.pointer_type(tl.bfloat16))
    dsrc_ptr = tl.load(DSRC_PTRS + c).to(tl.pointer_type(tl.bfloat16))
    rstd = tl.load(RSTD + (c * M + rows) * 4 + n, mask=live, other=0.0)[:, None]
    stride_q = C * M * 4
    base_cm = (c * M + rows) * 4 + n

    dl0 = tl.load(DLOGITS + 0 * stride_q + base_cm, mask=live, other=0.0)[:, None] if Q >= 1 else 0.0
    dl1 = tl.load(DLOGITS + 1 * stride_q + base_cm, mask=live, other=0.0)[:, None] if Q >= 2 else 0.0
    dl2 = tl.load(DLOGITS + 2 * stride_q + base_cm, mask=live, other=0.0)[:, None] if Q >= 3 else 0.0
    dl3 = tl.load(DLOGITS + 3 * stride_q + base_cm, mask=live, other=0.0)[:, None] if Q >= 4 else 0.0
    dl4 = tl.load(DLOGITS + 4 * stride_q + base_cm, mask=live, other=0.0)[:, None] if Q >= 5 else 0.0
    dl5 = tl.load(DLOGITS + 5 * stride_q + base_cm, mask=live, other=0.0)[:, None] if Q >= 6 else 0.0
    dl6 = tl.load(DLOGITS + 6 * stride_q + base_cm, mask=live, other=0.0)[:, None] if Q >= 7 else 0.0
    dl7 = tl.load(DLOGITS + 7 * stride_q + base_cm, mask=live, other=0.0)[:, None] if Q >= 8 else 0.0

    dot_dk_k = tl.zeros((ROWS,), dtype=tl.float32)
    for col0 in range(0, D, BD):
        cols = col0 + tl.arange(0, BD)
        cmask = cols < D
        mask = live[:, None] & cmask[None, :]
        v = tl.load(src_ptr + (rows[:, None] * 4 + n) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        k = v * rstd
        dk = tl.zeros((ROWS, BD), dtype=tl.float32)
        if Q >= 1:
            dk += dl0 * tl.load(Q_PTR + (0 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            tl.atomic_add(DQ_PTR + (0 * 4 + n) * D + cols, tl.sum(dl0 * k, axis=0), mask=cmask)
        if Q >= 2:
            dk += dl1 * tl.load(Q_PTR + (1 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            tl.atomic_add(DQ_PTR + (1 * 4 + n) * D + cols, tl.sum(dl1 * k, axis=0), mask=cmask)
        if Q >= 3:
            dk += dl2 * tl.load(Q_PTR + (2 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            tl.atomic_add(DQ_PTR + (2 * 4 + n) * D + cols, tl.sum(dl2 * k, axis=0), mask=cmask)
        if Q >= 4:
            dk += dl3 * tl.load(Q_PTR + (3 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            tl.atomic_add(DQ_PTR + (3 * 4 + n) * D + cols, tl.sum(dl3 * k, axis=0), mask=cmask)
        if Q >= 5:
            dk += dl4 * tl.load(Q_PTR + (4 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            tl.atomic_add(DQ_PTR + (4 * 4 + n) * D + cols, tl.sum(dl4 * k, axis=0), mask=cmask)
        if Q >= 6:
            dk += dl5 * tl.load(Q_PTR + (5 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            tl.atomic_add(DQ_PTR + (5 * 4 + n) * D + cols, tl.sum(dl5 * k, axis=0), mask=cmask)
        if Q >= 7:
            dk += dl6 * tl.load(Q_PTR + (6 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            tl.atomic_add(DQ_PTR + (6 * 4 + n) * D + cols, tl.sum(dl6 * k, axis=0), mask=cmask)
        if Q >= 8:
            dk += dl7 * tl.load(Q_PTR + (7 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            tl.atomic_add(DQ_PTR + (7 * 4 + n) * D + cols, tl.sum(dl7 * k, axis=0), mask=cmask)
        dot_dk_k += tl.sum(dk * k, axis=1)

    mean_dk_k = (dot_dk_k * (1.0 / D))[:, None]
    for col0 in range(0, D, BD):
        cols = col0 + tl.arange(0, BD)
        cmask = cols < D
        mask = live[:, None] & cmask[None, :]
        off = (rows[:, None] * 4 + n) * D + cols[None, :]
        v = tl.load(src_ptr + off, mask=mask, other=0.0).to(tl.float32)
        k = v * rstd
        dk = tl.zeros((ROWS, BD), dtype=tl.float32)
        if Q >= 1: dk += dl0 * tl.load(Q_PTR + (0 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
        if Q >= 2: dk += dl1 * tl.load(Q_PTR + (1 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
        if Q >= 3: dk += dl2 * tl.load(Q_PTR + (2 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
        if Q >= 4: dk += dl3 * tl.load(Q_PTR + (3 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
        if Q >= 5: dk += dl4 * tl.load(Q_PTR + (4 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
        if Q >= 6: dk += dl5 * tl.load(Q_PTR + (5 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
        if Q >= 7: dk += dl6 * tl.load(Q_PTR + (6 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
        if Q >= 8: dk += dl7 * tl.load(Q_PTR + (7 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
        dv_k = rstd * (dk - k * mean_dk_k)
        prev = tl.load(dsrc_ptr + off, mask=mask, other=0.0).to(tl.float32)
        tl.store(dsrc_ptr + off, (prev + dv_k).to(tl.bfloat16), mask=mask)


class _FastMsarScores(torch.autograd.Function):
    """Fused MSAR depth scores `(weights, lse)` directly from BF16 sources (zero stacked FP32 keys!)."""

    @staticmethod
    def forward(ctx, queries, eps: float, *sources):
        q_c = queries.float().contiguous()
        srcs = tuple(s if s.is_contiguous() else s.contiguous() for s in sources)
        c_cnt = len(srcs)
        b, t, _, d = srcs[0].shape
        m = b * t
        q_cnt = q_c.shape[0]

        src_ptrs = _ptr_tensor(srcs, srcs[0].device)
        logits = torch.empty((q_cnt, c_cnt, m, 4), device=srcs[0].device, dtype=torch.float32)
        rstd = torch.empty((c_cnt, m, 4), device=srcs[0].device, dtype=torch.float32)
        rows, bd = 4, (256 if d >= 256 else 128)
        _msar_logits_fwd_kernel[(triton.cdiv(m, rows) * 4, c_cnt)](
            src_ptrs, q_c, logits, rstd, m, float(eps),
            C=c_cnt, Q=q_cnt, D=d, ROWS=rows, BD=bd, num_warps=4,
        )
        maximum = logits.amax(1, keepdim=True)
        exps = (logits - maximum).exp()
        denom = exps.sum(1, keepdim=True)
        weights = (exps / denom).view(q_cnt, c_cnt, b, t, 4)
        lse = (maximum + denom.log()).squeeze(1).view(q_cnt, b, t, 4)

        ctx.q_dtype = queries.dtype
        ctx.save_for_backward(q_c, weights, rstd, *srcs)
        return weights.to(srcs[0].dtype), lse

    @staticmethod
    def backward(ctx, g_weights, g_lse):
        q_c, weights, rstd, *srcs = ctx.saved_tensors
        c_cnt = len(srcs)
        b, t, _, d = srcs[0].shape
        m = b * t
        q_cnt = q_c.shape[0]

        w_f = weights.view(q_cnt, c_cnt, m, 4)
        if g_weights is not None:
            gw = g_weights.float().reshape(q_cnt, c_cnt, m, 4)
            dl = w_f * (gw - (w_f * gw).sum(dim=1, keepdim=True))
        else:
            dl = torch.zeros_like(w_f)
        if g_lse is not None:
            dl = dl + w_f * g_lse.float().reshape(q_cnt, 1, m, 4)
        dl = dl.contiguous()

        src_ptrs = _ptr_tensor(srcs, srcs[0].device)
        d_srcs = tuple(torch.zeros_like(s) for s in srcs)
        dsrc_ptrs = _ptr_tensor(d_srcs, srcs[0].device)
        d_q = torch.zeros_like(q_c)
        rows, bd = 4, (256 if d >= 256 else 128)
        _msar_key_bwd_kernel[(triton.cdiv(m, rows) * 4, c_cnt)](
            src_ptrs, q_c, dl, rstd, dsrc_ptrs, d_q, m,
            C=c_cnt, Q=q_cnt, D=d, ROWS=rows, BD=bd, num_warps=4,
        )
        return (d_q.to(ctx.q_dtype), None, *d_srcs)


def completed_read_fused(
    queries: torch.Tensor,
    sources: Sequence[torch.Tensor],
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Memory-saving MSAR completed_read without FP32 history-key stack (`keys` recomputed on-the-fly)."""
    from .fused import completed_values as _completed_values_fused

    if not can_use_msar_fast_read_triton(queries, sources):
        raise ValueError("fused MSAR completed read requires matching CUDA BF16 [B, T, 4, D] sources and Q=1..8")
    # Both scores and values use flat pointers, including when sources are expanded views.
    sources = tuple(s.contiguous() for s in sources)
    weights, lse = _FastMsarScores.apply(queries, eps, *sources)
    values = _completed_values_fused(weights, sources)
    return values, lse


if HAS_TRITON:
    @triton.jit
    def _msar_merge_score_fwd_kernel(
        P_PTR, Q_PTR, LSE_PTR, WP_PTR, RSTD_PTR,
        M, EPS, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        live = rows < M
        ss = tl.zeros((ROWS,), dtype=tl.float32)
        dot0 = tl.zeros((ROWS,), dtype=tl.float32)
        dot1 = tl.zeros((ROWS,), dtype=tl.float32)
        dot2 = tl.zeros((ROWS,), dtype=tl.float32)
        dot3 = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            cmask = cols < D
            mask = live[:, None] & cmask[None, :]
            p = tl.load(P_PTR + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            ss += tl.sum(p * p, axis=1)
            q0 = tl.load(Q_PTR + 0 * D + cols, mask=cmask, other=0.0).to(tl.float32)
            q1 = tl.load(Q_PTR + 1 * D + cols, mask=cmask, other=0.0).to(tl.float32)
            q2 = tl.load(Q_PTR + 2 * D + cols, mask=cmask, other=0.0).to(tl.float32)
            q3 = tl.load(Q_PTR + 3 * D + cols, mask=cmask, other=0.0).to(tl.float32)
            dot0 += tl.sum(p * q0[None, :], axis=1)
            dot1 += tl.sum(p * q1[None, :], axis=1)
            dot2 += tl.sum(p * q2[None, :], axis=1)
            dot3 += tl.sum(p * q3[None, :], axis=1)
        rstd = tl.rsqrt(ss * (1.0 / D) + EPS)
        tl.store(RSTD_PTR + rows, rstd, mask=live)
        lse0 = tl.load(LSE_PTR + rows * 4 + 0, mask=live, other=0.0)
        lse1 = tl.load(LSE_PTR + rows * 4 + 1, mask=live, other=0.0)
        lse2 = tl.load(LSE_PTR + rows * 4 + 2, mask=live, other=0.0)
        lse3 = tl.load(LSE_PTR + rows * 4 + 3, mask=live, other=0.0)
        tl.store(WP_PTR + rows * 4 + 0, tl.sigmoid(dot0 * rstd - lse0), mask=live)
        tl.store(WP_PTR + rows * 4 + 1, tl.sigmoid(dot1 * rstd - lse1), mask=live)
        tl.store(WP_PTR + rows * 4 + 2, tl.sigmoid(dot2 * rstd - lse2), mask=live)
        tl.store(WP_PTR + rows * 4 + 3, tl.sigmoid(dot3 * rstd - lse3), mask=live)

    @triton.jit
    def _msar_merge_blend_fwd_kernel(
        RET_PTR, P_PTR, WP_PTR, OUT_PTR,
        M, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        cols = pid_d * BD + tl.arange(0, BD)
        live = rows < M
        mask = live[:, None] & (cols < D)[None, :]
        p = tl.load(P_PTR + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        for n in tl.static_range(4):
            wp = tl.load(WP_PTR + rows * 4 + n, mask=live, other=0.0)[:, None]
            off = (rows[:, None] * 4 + n) * D + cols[None, :]
            ret = tl.load(RET_PTR + off, mask=mask, other=0.0).to(tl.float32)
            out = (1.0 - wp) * ret + wp * p
            tl.store(OUT_PTR + off, out.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _msar_merge_bwd_reduce_kernel(
        GO_PTR, RET_PTR, P_PTR, Q_PTR, WP_PTR, RSTD_PTR,
        DPL_PTR, DLSE_PTR, DQ_PTR, MEAN_DKK_PTR,
        M, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        live = rows < M
        rstd = tl.load(RSTD_PTR + rows, mask=live, other=0.0)
        wp0 = tl.load(WP_PTR + rows * 4 + 0, mask=live, other=0.0)
        wp1 = tl.load(WP_PTR + rows * 4 + 1, mask=live, other=0.0)
        wp2 = tl.load(WP_PTR + rows * 4 + 2, mask=live, other=0.0)
        wp3 = tl.load(WP_PTR + rows * 4 + 3, mask=live, other=0.0)

        dwp0 = tl.zeros((ROWS,), dtype=tl.float32)
        dwp1 = tl.zeros((ROWS,), dtype=tl.float32)
        dwp2 = tl.zeros((ROWS,), dtype=tl.float32)
        dwp3 = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            p = tl.load(P_PTR + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            off0 = (rows[:, None] * 4 + 0) * D + cols[None, :]
            off1 = (rows[:, None] * 4 + 1) * D + cols[None, :]
            off2 = (rows[:, None] * 4 + 2) * D + cols[None, :]
            off3 = (rows[:, None] * 4 + 3) * D + cols[None, :]
            dwp0 += tl.sum(tl.load(GO_PTR + off0, mask=mask, other=0.0).to(tl.float32) * (p - tl.load(RET_PTR + off0, mask=mask, other=0.0).to(tl.float32)), axis=1)
            dwp1 += tl.sum(tl.load(GO_PTR + off1, mask=mask, other=0.0).to(tl.float32) * (p - tl.load(RET_PTR + off1, mask=mask, other=0.0).to(tl.float32)), axis=1)
            dwp2 += tl.sum(tl.load(GO_PTR + off2, mask=mask, other=0.0).to(tl.float32) * (p - tl.load(RET_PTR + off2, mask=mask, other=0.0).to(tl.float32)), axis=1)
            dwp3 += tl.sum(tl.load(GO_PTR + off3, mask=mask, other=0.0).to(tl.float32) * (p - tl.load(RET_PTR + off3, mask=mask, other=0.0).to(tl.float32)), axis=1)

        dpl0 = dwp0 * wp0 * (1.0 - wp0)
        dpl1 = dwp1 * wp1 * (1.0 - wp1)
        dpl2 = dwp2 * wp2 * (1.0 - wp2)
        dpl3 = dwp3 * wp3 * (1.0 - wp3)
        tl.store(DPL_PTR + rows * 4 + 0, dpl0, mask=live)
        tl.store(DPL_PTR + rows * 4 + 1, dpl1, mask=live)
        tl.store(DPL_PTR + rows * 4 + 2, dpl2, mask=live)
        tl.store(DPL_PTR + rows * 4 + 3, dpl3, mask=live)
        tl.store(DLSE_PTR + rows * 4 + 0, -dpl0, mask=live)
        tl.store(DLSE_PTR + rows * 4 + 1, -dpl1, mask=live)
        tl.store(DLSE_PTR + rows * 4 + 2, -dpl2, mask=live)
        tl.store(DLSE_PTR + rows * 4 + 3, -dpl3, mask=live)

        dot_dkk = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            cmask = cols < D
            mask = live[:, None] & cmask[None, :]
            p = tl.load(P_PTR + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            k = p * rstd[:, None]
            q0 = tl.load(Q_PTR + 0 * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            q1 = tl.load(Q_PTR + 1 * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            q2 = tl.load(Q_PTR + 2 * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            q3 = tl.load(Q_PTR + 3 * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            tl.atomic_add(DQ_PTR + 0 * D + cols, tl.sum(dpl0[:, None] * k, axis=0), mask=cmask)
            tl.atomic_add(DQ_PTR + 1 * D + cols, tl.sum(dpl1[:, None] * k, axis=0), mask=cmask)
            tl.atomic_add(DQ_PTR + 2 * D + cols, tl.sum(dpl2[:, None] * k, axis=0), mask=cmask)
            tl.atomic_add(DQ_PTR + 3 * D + cols, tl.sum(dpl3[:, None] * k, axis=0), mask=cmask)
            dk = dpl0[:, None] * q0 + dpl1[:, None] * q1 + dpl2[:, None] * q2 + dpl3[:, None] * q3
            dot_dkk += tl.sum(dk * k, axis=1)
        tl.store(MEAN_DKK_PTR + rows, dot_dkk * (1.0 / D), mask=live)

    @triton.jit
    def _msar_merge_bwd_scatter_kernel(
        GO_PTR, P_PTR, Q_PTR, WP_PTR, RSTD_PTR, DPL_PTR, MEAN_DKK_PTR,
        DRET_PTR, DP_PTR,
        M, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        cols = pid_d * BD + tl.arange(0, BD)
        live = rows < M
        cmask = cols < D
        mask = live[:, None] & cmask[None, :]

        p = tl.load(P_PTR + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD_PTR + rows, mask=live, other=0.0)[:, None]
        mean_dkk = tl.load(MEAN_DKK_PTR + rows, mask=live, other=0.0)[:, None]
        k = p * rstd

        dk = tl.zeros((ROWS, BD), dtype=tl.float32)
        dp_val = tl.zeros((ROWS, BD), dtype=tl.float32)
        for n in tl.static_range(4):
            wp = tl.load(WP_PTR + rows * 4 + n, mask=live, other=0.0)[:, None]
            dpl = tl.load(DPL_PTR + rows * 4 + n, mask=live, other=0.0)[:, None]
            qn = tl.load(Q_PTR + n * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            off = (rows[:, None] * 4 + n) * D + cols[None, :]
            g = tl.load(GO_PTR + off, mask=mask, other=0.0).to(tl.float32)
            tl.store(DRET_PTR + off, ((1.0 - wp) * g).to(tl.bfloat16), mask=mask)
            dp_val += wp * g
            dk += dpl * qn
        dp = rstd * (dk - k * mean_dkk) + dp_val
        tl.store(DP_PTR + rows[:, None] * D + cols[None, :], dp.to(tl.bfloat16), mask=mask)


class _FastMsarMergePartial(torch.autograd.Function):
    """Zero-FP32-copy fused Triton merge_partial: saves only BF16 (ret, partial) + tiny [B,T,4] weights."""

    @staticmethod
    def forward(ctx, retrieved, completed_lse, query, partial, eps: float):
        ret_c = retrieved if retrieved.is_contiguous() else retrieved.contiguous()
        p_c = partial if partial.is_contiguous() else partial.contiguous()
        lse_c = completed_lse.float().contiguous()
        q_c = query.float().contiguous()
        b, t, _, d = ret_c.shape
        m = b * t

        wp = torch.empty((m, 4), device=p_c.device, dtype=torch.float32)
        rstd = torch.empty(m, device=p_c.device, dtype=torch.float32)
        out = torch.empty_like(ret_c)
        rows, bd = 4, (256 if d >= 256 else 128)
        _msar_merge_score_fwd_kernel[(triton.cdiv(m, rows),)](
            p_c, q_c, lse_c, wp, rstd, m, float(eps),
            D=d, ROWS=rows, BD=bd, num_warps=4,
        )
        _msar_merge_blend_fwd_kernel[(triton.cdiv(m, rows), triton.cdiv(d, bd))](
            ret_c, p_c, wp, out, m, D=d, ROWS=rows, BD=bd, num_warps=4,
        )
        ctx.q_dtype = query.dtype
        ctx.lse_dtype = completed_lse.dtype
        ctx.save_for_backward(ret_c, p_c, q_c, wp, rstd)
        return out

    @staticmethod
    def backward(ctx, g_out):
        ret_c, p_c, q_c, wp, rstd = ctx.saved_tensors
        go_c = g_out if g_out.is_contiguous() else g_out.contiguous()
        b, t, _, d = ret_c.shape
        m = b * t

        dpl = torch.empty((m, 4), device=p_c.device, dtype=torch.float32)
        dlse = torch.empty((m, 4), device=p_c.device, dtype=torch.float32)
        dq = torch.zeros_like(q_c)
        mean_dkk = torch.empty(m, device=p_c.device, dtype=torch.float32)
        dret = torch.empty_like(ret_c)
        dp = torch.empty_like(p_c)

        rows, bd = 4, (256 if d >= 256 else 128)
        _msar_merge_bwd_reduce_kernel[(triton.cdiv(m, rows),)](
            go_c, ret_c, p_c, q_c, wp, rstd, dpl, dlse, dq, mean_dkk, m,
            D=d, ROWS=rows, BD=bd, num_warps=4,
        )
        _msar_merge_bwd_scatter_kernel[(triton.cdiv(m, rows), triton.cdiv(d, bd))](
            go_c, p_c, q_c, wp, rstd, dpl, mean_dkk, dret, dp, m,
            D=d, ROWS=rows, BD=bd, num_warps=4,
        )
        return dret, dlse.view(b, t, 4).to(ctx.lse_dtype), dq.to(ctx.q_dtype), dp, None


def merge_partial_fused(
    retrieved: torch.Tensor,
    completed_lse: torch.Tensor,
    query: torch.Tensor,
    partial: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused incremental merge of completed MSAR read + live partial sum (zero FP32 [B,T,4,D] copies!)."""
    if (
        HAS_TRITON
        and is_cuda_bf16(retrieved)
        and is_cuda_bf16(partial)
        and retrieved.ndim == 4
        and retrieved.shape[2] == 4
        and retrieved.numel() > 0
        and retrieved.device.index == torch.cuda.current_device()
        and retrieved.device == partial.device == query.device == completed_lse.device
        and completed_lse.shape == retrieved.shape[:-1]
        and partial.shape == (retrieved.shape[0], retrieved.shape[1], retrieved.shape[3])
        and query.shape == (4, retrieved.shape[3])
    ):
        return _FastMsarMergePartial.apply(retrieved, completed_lse, query, partial, float(eps))
    pf = partial.float()
    rstd = torch.rsqrt(pf.pow(2).mean(dim=-1, keepdim=True) + eps)
    p_logit = torch.einsum("nd,btd->btn", query.float(), pf * rstd)
    w_p = torch.sigmoid(p_logit - completed_lse.float())
    w_c = 1.0 - w_p
    return (w_c.unsqueeze(-1) * retrieved.float() + w_p.unsqueeze(-1) * pf.unsqueeze(-2)).to(partial.dtype)


__all__ = [
    "can_use_msar_fast_read_triton",
    "completed_read_fused",
    "merge_partial_fused",
]

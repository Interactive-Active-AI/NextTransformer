"""Inkling 2 Multi-Query Block AttnRes & Channel-Grouped Depth Attention.

Supports:
- `num_queries` (`Q = 1, 3, 4`, or arbitrary): shares ONE historical block load and RMSNorm
  across all queries in forward and merges gradients from all queries in backward.
- `num_groups` (`G >= 1`): `G=1` gives full-width depth attention (Inkling 2 / Block AttnRes);
  `G > 1` partitions channels into `G` independent heads/groups (MHAR / M3Former).
- `normalize_values: bool`:
  - `False`: NextT / Kimi AttnRes rule (normalized keys for logits, raw values in weighted sum).
  - `True`: Inkling 2 rule (normalized keys for logits AND normalized values in weighted sum).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from flash_residuals.utils.precision import HAS_TRITON, is_cuda_bf16


def _normalize_queries(queries: torch.Tensor, width: int, num_groups: int) -> tuple[torch.Tensor, bool]:
    """Normalize queries to `[Q, G, D_g]` and return `(q_3d, squeezed_q1)`."""
    if num_groups < 1 or width % num_groups != 0:
        raise ValueError(f"width {width} must be divisible by num_groups {num_groups}")
    d_g = width // num_groups
    if queries.ndim == 1:
        if num_groups != 1 or queries.shape[0] != width:
            raise ValueError(f"1D query shape {tuple(queries.shape)} incompatible with width={width}, num_groups={num_groups}")
        return queries.view(1, 1, width), True
    if queries.ndim == 2:
        if num_groups == 1 and queries.shape[1] == width:
            return queries.view(queries.shape[0], 1, width), False
        if queries.shape == (num_groups, d_g):
            return queries.view(1, num_groups, d_g), True
        if queries.shape[1] == width:
            return queries.view(queries.shape[0], num_groups, d_g), False
        raise ValueError(f"2D query shape {tuple(queries.shape)} incompatible with width={width}, num_groups={num_groups}")
    if queries.ndim == 3 and queries.shape[1:] == (num_groups, d_g):
        return queries, False
    raise ValueError(f"invalid query shape {tuple(queries.shape)} for width={width}, num_groups={num_groups}")


def multi_query_depth_attention_ref(
    queries: torch.Tensor,
    sources: Sequence[torch.Tensor],
    *,
    num_groups: int = 1,
    normalize_values: bool = False,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Pure-PyTorch reference for multi-query, channel-grouped depth attention.

    Returns `[Q, B, T, D]` if `queries` has an explicit query dimension, or `[B, T, D]` for a single 1D query.
    """
    if len(sources) == 0:
        raise ValueError("sources must be non-empty")
    b, t, d = sources[0].shape
    q_3d, squeezed = _normalize_queries(queries, d, num_groups)
    q_cnt, g_cnt, d_g = q_3d.shape

    v_stack = torch.stack([s.view(b, t, g_cnt, d_g) for s in sources], dim=0)  # [S, B, T, G, D_g]
    v_f32 = v_stack.float()
    rstd = torch.rsqrt(v_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    k_stack = (v_f32 * rstd).to(sources[0].dtype)  # [S, B, T, G, D_g]

    logits = torch.einsum("qgd,sbtgd->sbtqg", q_3d.float(), k_stack.float())
    weights = F.softmax(logits, dim=0)  # [S, B, T, Q, G]
    vals = k_stack if normalize_values else v_stack
    out = torch.einsum("sbtqg,sbtgd->qbtgd", weights.to(vals.dtype), vals).reshape(q_cnt, b, t, d)
    return out[0] if squeezed else out


def can_use_multi_query_attnres_triton(
    queries: torch.Tensor,
    sources: Sequence[torch.Tensor],
    *,
    num_groups: int = 1,
) -> bool:
    if not (HAS_TRITON and len(sources) >= 1 and is_cuda_bf16(sources[0]) and sources[0].ndim == 3):
        return False
    b, t, d = sources[0].shape
    m = b * t
    if num_groups < 1 or d % num_groups != 0 or m == 0:
        return False
    d_g = d // num_groups
    if d_g < 16 or d_g % 4 != 0 or d_g > 4096:
        return False
    try:
        q_3d, _ = _normalize_queries(queries, d, num_groups)
    except ValueError:
        return False
    q_cnt = q_3d.shape[0]
    if q_cnt < 1 or q_cnt > 8:
        return False
    dev = sources[0].device
    if dev.index != torch.cuda.current_device():
        return False
    if queries.device != dev or queries.dtype not in (torch.float32, torch.bfloat16):
        return False
    return all(
        is_cuda_bf16(s) and s.device == dev and s.shape == (b, t, d)
        for s in sources
    )


if HAS_TRITON:
    import triton
    import triton.language as tl

    from flash_residuals.ops.common._primitives import _ptr_tensor

    @triton.jit
    def _mq_attnres_logits_fwd_kernel(
        SRC_PTRS, Q_PTR, LOGITS, RSTD,
        M, EPS,
        S: tl.constexpr, Q: tl.constexpr, G: tl.constexpr, DG: tl.constexpr,
        ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        """Shared-load multi-query depth logits: reads each source[s] ONCE for all Q queries and computes rstd."""
        pid_mg = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1).to(tl.int64)
        g = pid_mg % G
        pid_m = pid_mg // G
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        live = rows < M

        src_ptr = tl.load(SRC_PTRS + s).to(tl.pointer_type(tl.bfloat16))
        D = G * DG

        # Pass 1: row sum-of-squares (and dot products with all Q queries simultaneously!)
        ss = tl.zeros((ROWS,), dtype=tl.float32)
        dot0 = tl.zeros((ROWS,), dtype=tl.float32)
        dot1 = tl.zeros((ROWS,), dtype=tl.float32)
        dot2 = tl.zeros((ROWS,), dtype=tl.float32)
        dot3 = tl.zeros((ROWS,), dtype=tl.float32)
        dot4 = tl.zeros((ROWS,), dtype=tl.float32)
        dot5 = tl.zeros((ROWS,), dtype=tl.float32)
        dot6 = tl.zeros((ROWS,), dtype=tl.float32)
        dot7 = tl.zeros((ROWS,), dtype=tl.float32)

        for d0 in range(0, DG, BD):
            cols = d0 + tl.arange(0, BD)
            cmask = cols < DG
            mask = live[:, None] & cmask[None, :]
            v = tl.load(src_ptr + rows[:, None] * D + g * DG + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            ss += tl.sum(v * v, axis=1)
            if Q >= 1:
                q0 = tl.load(Q_PTR + (0 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)
                dot0 += tl.sum(v * q0[None, :], axis=1)
            if Q >= 2:
                q1 = tl.load(Q_PTR + (1 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)
                dot1 += tl.sum(v * q1[None, :], axis=1)
            if Q >= 3:
                q2 = tl.load(Q_PTR + (2 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)
                dot2 += tl.sum(v * q2[None, :], axis=1)
            if Q >= 4:
                q3 = tl.load(Q_PTR + (3 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)
                dot3 += tl.sum(v * q3[None, :], axis=1)
            if Q >= 5:
                q4 = tl.load(Q_PTR + (4 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)
                dot4 += tl.sum(v * q4[None, :], axis=1)
            if Q >= 6:
                q5 = tl.load(Q_PTR + (5 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)
                dot5 += tl.sum(v * q5[None, :], axis=1)
            if Q >= 7:
                q6 = tl.load(Q_PTR + (6 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)
                dot6 += tl.sum(v * q6[None, :], axis=1)
            if Q >= 8:
                q7 = tl.load(Q_PTR + (7 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)
                dot7 += tl.sum(v * q7[None, :], axis=1)

        rstd = tl.rsqrt(ss * (1.0 / DG) + EPS)
        # RSTD layout: [S, M, G]
        tl.store(RSTD + (s * M + rows) * G + g, rstd, mask=live)
        # LOGITS layout: [S, M, Q, G]
        base_l = ((s * M + rows) * Q) * G + g
        if Q >= 1:
            tl.store(LOGITS + base_l + 0 * G, dot0 * rstd, mask=live)
        if Q >= 2:
            tl.store(LOGITS + base_l + 1 * G, dot1 * rstd, mask=live)
        if Q >= 3:
            tl.store(LOGITS + base_l + 2 * G, dot2 * rstd, mask=live)
        if Q >= 4:
            tl.store(LOGITS + base_l + 3 * G, dot3 * rstd, mask=live)
        if Q >= 5:
            tl.store(LOGITS + base_l + 4 * G, dot4 * rstd, mask=live)
        if Q >= 6:
            tl.store(LOGITS + base_l + 5 * G, dot5 * rstd, mask=live)
        if Q >= 7:
            tl.store(LOGITS + base_l + 6 * G, dot6 * rstd, mask=live)
        if Q >= 8:
            tl.store(LOGITS + base_l + 7 * G, dot7 * rstd, mask=live)


    @triton.jit
    def _mq_attnres_mix_fwd_kernel(
        SRC_PTRS, W_PTR, RSTD, OUT,
        M,
        S: tl.constexpr, Q: tl.constexpr, G: tl.constexpr, DG: tl.constexpr,
        NORM_VAL: tl.constexpr,
        ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        """Shared-load multi-query value aggregation: reads each source[s] ONCE and writes all Q outputs."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_gd = tl.program_id(1).to(tl.int64)
        tiles_per_g = (DG + BD - 1) // BD
        g = pid_gd // tiles_per_g
        t_d = pid_gd % tiles_per_g

        rows = pid_m * ROWS + tl.arange(0, ROWS)
        cols = t_d * BD + tl.arange(0, BD)
        live = rows < M
        mask = live[:, None] & (cols < DG)[None, :]
        D = G * DG
        off = rows[:, None] * D + g * DG + cols[None, :]

        acc0 = tl.zeros((ROWS, BD), dtype=tl.float32)
        acc1 = tl.zeros((ROWS, BD), dtype=tl.float32)
        acc2 = tl.zeros((ROWS, BD), dtype=tl.float32)
        acc3 = tl.zeros((ROWS, BD), dtype=tl.float32)
        acc4 = tl.zeros((ROWS, BD), dtype=tl.float32)
        acc5 = tl.zeros((ROWS, BD), dtype=tl.float32)
        acc6 = tl.zeros((ROWS, BD), dtype=tl.float32)
        acc7 = tl.zeros((ROWS, BD), dtype=tl.float32)

        for s in range(S):
            src_ptr = tl.load(SRC_PTRS + s).to(tl.pointer_type(tl.bfloat16))
            v = tl.load(src_ptr + off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if NORM_VAL:
                rstd = tl.load(RSTD + (s * M + rows) * G + g, mask=live, other=0.0)[:, None]
                v = (v * rstd).to(tl.bfloat16).to(tl.float32)
            base_w = ((s * M + rows) * Q) * G + g
            if Q >= 1:
                acc0 += tl.load(W_PTR + base_w + 0 * G, mask=live, other=0.0)[:, None] * v
            if Q >= 2:
                acc1 += tl.load(W_PTR + base_w + 1 * G, mask=live, other=0.0)[:, None] * v
            if Q >= 3:
                acc2 += tl.load(W_PTR + base_w + 2 * G, mask=live, other=0.0)[:, None] * v
            if Q >= 4:
                acc3 += tl.load(W_PTR + base_w + 3 * G, mask=live, other=0.0)[:, None] * v
            if Q >= 5:
                acc4 += tl.load(W_PTR + base_w + 4 * G, mask=live, other=0.0)[:, None] * v
            if Q >= 6:
                acc5 += tl.load(W_PTR + base_w + 5 * G, mask=live, other=0.0)[:, None] * v
            if Q >= 7:
                acc6 += tl.load(W_PTR + base_w + 6 * G, mask=live, other=0.0)[:, None] * v
            if Q >= 8:
                acc7 += tl.load(W_PTR + base_w + 7 * G, mask=live, other=0.0)[:, None] * v

        stride_q = M * D
        if Q >= 1:
            tl.store(OUT + 0 * stride_q + off, acc0.to(tl.bfloat16), mask=mask)
        if Q >= 2:
            tl.store(OUT + 1 * stride_q + off, acc1.to(tl.bfloat16), mask=mask)
        if Q >= 3:
            tl.store(OUT + 2 * stride_q + off, acc2.to(tl.bfloat16), mask=mask)
        if Q >= 4:
            tl.store(OUT + 3 * stride_q + off, acc3.to(tl.bfloat16), mask=mask)
        if Q >= 5:
            tl.store(OUT + 4 * stride_q + off, acc4.to(tl.bfloat16), mask=mask)
        if Q >= 6:
            tl.store(OUT + 5 * stride_q + off, acc5.to(tl.bfloat16), mask=mask)
        if Q >= 7:
            tl.store(OUT + 6 * stride_q + off, acc6.to(tl.bfloat16), mask=mask)
        if Q >= 8:
            tl.store(OUT + 7 * stride_q + off, acc7.to(tl.bfloat16), mask=mask)


    @triton.jit
    def _mq_attnres_bwd_pass1_kernel(
        SRC_PTRS, G_OUT, RSTD, DW,
        M,
        S: tl.constexpr, Q: tl.constexpr, G: tl.constexpr, DG: tl.constexpr,
        NORM_VAL: tl.constexpr,
        ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        """Backward Pass 1: loads source[s] ONCE and computes d_w[s, m, q, g] for all Q queries."""
        pid_mg = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1).to(tl.int64)
        g = pid_mg % G
        pid_m = pid_mg // G
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        live = rows < M

        src_ptr = tl.load(SRC_PTRS + s).to(tl.pointer_type(tl.bfloat16))
        D = G * DG
        stride_q = M * D
        rstd = tl.load(RSTD + (s * M + rows) * G + g, mask=live, other=0.0)[:, None]

        dw0 = tl.zeros((ROWS,), dtype=tl.float32)
        dw1 = tl.zeros((ROWS,), dtype=tl.float32)
        dw2 = tl.zeros((ROWS,), dtype=tl.float32)
        dw3 = tl.zeros((ROWS,), dtype=tl.float32)
        dw4 = tl.zeros((ROWS,), dtype=tl.float32)
        dw5 = tl.zeros((ROWS,), dtype=tl.float32)
        dw6 = tl.zeros((ROWS,), dtype=tl.float32)
        dw7 = tl.zeros((ROWS,), dtype=tl.float32)

        for d0 in range(0, DG, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < DG)[None, :]
            off = rows[:, None] * D + g * DG + cols[None, :]
            v = tl.load(src_ptr + off, mask=mask, other=0.0).to(tl.float32)
            if NORM_VAL:
                v = (v * rstd).to(tl.bfloat16).to(tl.float32)
            if Q >= 1:
                g0 = tl.load(G_OUT + 0 * stride_q + off, mask=mask, other=0.0).to(tl.float32)
                dw0 += tl.sum(g0 * v, axis=1)
            if Q >= 2:
                g1 = tl.load(G_OUT + 1 * stride_q + off, mask=mask, other=0.0).to(tl.float32)
                dw1 += tl.sum(g1 * v, axis=1)
            if Q >= 3:
                g2 = tl.load(G_OUT + 2 * stride_q + off, mask=mask, other=0.0).to(tl.float32)
                dw2 += tl.sum(g2 * v, axis=1)
            if Q >= 4:
                g3 = tl.load(G_OUT + 3 * stride_q + off, mask=mask, other=0.0).to(tl.float32)
                dw3 += tl.sum(g3 * v, axis=1)
            if Q >= 5:
                g4 = tl.load(G_OUT + 4 * stride_q + off, mask=mask, other=0.0).to(tl.float32)
                dw4 += tl.sum(g4 * v, axis=1)
            if Q >= 6:
                g5 = tl.load(G_OUT + 5 * stride_q + off, mask=mask, other=0.0).to(tl.float32)
                dw5 += tl.sum(g5 * v, axis=1)
            if Q >= 7:
                g6 = tl.load(G_OUT + 6 * stride_q + off, mask=mask, other=0.0).to(tl.float32)
                dw6 += tl.sum(g6 * v, axis=1)
            if Q >= 8:
                g7 = tl.load(G_OUT + 7 * stride_q + off, mask=mask, other=0.0).to(tl.float32)
                dw7 += tl.sum(g7 * v, axis=1)

        base_w = ((s * M + rows) * Q) * G + g
        if Q >= 1:
            tl.store(DW + base_w + 0 * G, dw0, mask=live)
        if Q >= 2:
            tl.store(DW + base_w + 1 * G, dw1, mask=live)
        if Q >= 3:
            tl.store(DW + base_w + 2 * G, dw2, mask=live)
        if Q >= 4:
            tl.store(DW + base_w + 3 * G, dw3, mask=live)
        if Q >= 5:
            tl.store(DW + base_w + 4 * G, dw4, mask=live)
        if Q >= 6:
            tl.store(DW + base_w + 5 * G, dw5, mask=live)
        if Q >= 7:
            tl.store(DW + base_w + 6 * G, dw6, mask=live)
        if Q >= 8:
            tl.store(DW + base_w + 7 * G, dw7, mask=live)


    @triton.jit
    def _mq_attnres_bwd_pass2_kernel(
        SRC_PTRS, G_OUT, Q_PTR, W_PTR, DLOGITS, RSTD,
        DSRC_PTRS, DQ_PTR,
        M,
        S: tl.constexpr, Q: tl.constexpr, G: tl.constexpr, DG: tl.constexpr,
        NORM_VAL: tl.constexpr,
        ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        """Backward Pass 2: merges gradients from all Q queries into d_sources[s] and d_queries[q] with exact RMSNorm bwd."""
        pid_mg = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1).to(tl.int64)
        g = pid_mg % G
        pid_m = pid_mg // G
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        live = rows < M

        src_ptr = tl.load(SRC_PTRS + s).to(tl.pointer_type(tl.bfloat16))
        dsrc_ptr = tl.load(DSRC_PTRS + s).to(tl.pointer_type(tl.bfloat16))
        D = G * DG
        stride_q = M * D
        rstd = tl.load(RSTD + (s * M + rows) * G + g, mask=live, other=0.0)[:, None]
        base_w = ((s * M + rows) * Q) * G + g

        # Load per-query weights and d_logits for this (s, rows, g)
        dl0 = tl.load(DLOGITS + base_w + 0 * G, mask=live, other=0.0)[:, None] if Q >= 1 else 0.0
        dl1 = tl.load(DLOGITS + base_w + 1 * G, mask=live, other=0.0)[:, None] if Q >= 2 else 0.0
        dl2 = tl.load(DLOGITS + base_w + 2 * G, mask=live, other=0.0)[:, None] if Q >= 3 else 0.0
        dl3 = tl.load(DLOGITS + base_w + 3 * G, mask=live, other=0.0)[:, None] if Q >= 4 else 0.0
        dl4 = tl.load(DLOGITS + base_w + 4 * G, mask=live, other=0.0)[:, None] if Q >= 5 else 0.0
        dl5 = tl.load(DLOGITS + base_w + 5 * G, mask=live, other=0.0)[:, None] if Q >= 6 else 0.0
        dl6 = tl.load(DLOGITS + base_w + 6 * G, mask=live, other=0.0)[:, None] if Q >= 7 else 0.0
        dl7 = tl.load(DLOGITS + base_w + 7 * G, mask=live, other=0.0)[:, None] if Q >= 8 else 0.0

        w0 = tl.load(W_PTR + base_w + 0 * G, mask=live, other=0.0)[:, None] if Q >= 1 else 0.0
        w1 = tl.load(W_PTR + base_w + 1 * G, mask=live, other=0.0)[:, None] if Q >= 2 else 0.0
        w2 = tl.load(W_PTR + base_w + 2 * G, mask=live, other=0.0)[:, None] if Q >= 3 else 0.0
        w3 = tl.load(W_PTR + base_w + 3 * G, mask=live, other=0.0)[:, None] if Q >= 4 else 0.0
        w4 = tl.load(W_PTR + base_w + 4 * G, mask=live, other=0.0)[:, None] if Q >= 5 else 0.0
        w5 = tl.load(W_PTR + base_w + 5 * G, mask=live, other=0.0)[:, None] if Q >= 6 else 0.0
        w6 = tl.load(W_PTR + base_w + 6 * G, mask=live, other=0.0)[:, None] if Q >= 7 else 0.0
        w7 = tl.load(W_PTR + base_w + 7 * G, mask=live, other=0.0)[:, None] if Q >= 8 else 0.0

        # First sweep over DG: compute dot = sum_d (d_k * k) for RMSNorm backward, and accumulate d_queries!
        dot_dk_k = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, DG, BD):
            cols = d0 + tl.arange(0, BD)
            cmask = cols < DG
            mask = live[:, None] & cmask[None, :]
            off = rows[:, None] * D + g * DG + cols[None, :]
            v = tl.load(src_ptr + off, mask=mask, other=0.0).to(tl.float32)
            k = v * rstd

            dk = tl.zeros((ROWS, BD), dtype=tl.float32)
            if Q >= 1:
                q0 = tl.load(Q_PTR + (0 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)
                dk += dl0 * q0[None, :]
                tl.atomic_add(DQ_PTR + (0 * G + g) * DG + cols, tl.sum(dl0 * k, axis=0), mask=cmask)
                if NORM_VAL:
                    dk += w0 * tl.load(G_OUT + 0 * stride_q + off, mask=mask, other=0.0).to(tl.float32)
            if Q >= 2:
                q1 = tl.load(Q_PTR + (1 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)
                dk += dl1 * q1[None, :]
                tl.atomic_add(DQ_PTR + (1 * G + g) * DG + cols, tl.sum(dl1 * k, axis=0), mask=cmask)
                if NORM_VAL:
                    dk += w1 * tl.load(G_OUT + 1 * stride_q + off, mask=mask, other=0.0).to(tl.float32)
            if Q >= 3:
                q2 = tl.load(Q_PTR + (2 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)
                dk += dl2 * q2[None, :]
                tl.atomic_add(DQ_PTR + (2 * G + g) * DG + cols, tl.sum(dl2 * k, axis=0), mask=cmask)
                if NORM_VAL:
                    dk += w2 * tl.load(G_OUT + 2 * stride_q + off, mask=mask, other=0.0).to(tl.float32)
            if Q >= 4:
                q3 = tl.load(Q_PTR + (3 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)
                dk += dl3 * q3[None, :]
                tl.atomic_add(DQ_PTR + (3 * G + g) * DG + cols, tl.sum(dl3 * k, axis=0), mask=cmask)
                if NORM_VAL:
                    dk += w3 * tl.load(G_OUT + 3 * stride_q + off, mask=mask, other=0.0).to(tl.float32)
            if Q >= 5:
                q4 = tl.load(Q_PTR + (4 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)
                dk += dl4 * q4[None, :]
                tl.atomic_add(DQ_PTR + (4 * G + g) * DG + cols, tl.sum(dl4 * k, axis=0), mask=cmask)
                if NORM_VAL:
                    dk += w4 * tl.load(G_OUT + 4 * stride_q + off, mask=mask, other=0.0).to(tl.float32)
            if Q >= 6:
                q5 = tl.load(Q_PTR + (5 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)
                dk += dl5 * q5[None, :]
                tl.atomic_add(DQ_PTR + (5 * G + g) * DG + cols, tl.sum(dl5 * k, axis=0), mask=cmask)
                if NORM_VAL:
                    dk += w5 * tl.load(G_OUT + 5 * stride_q + off, mask=mask, other=0.0).to(tl.float32)
            if Q >= 7:
                q6 = tl.load(Q_PTR + (6 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)
                dk += dl6 * q6[None, :]
                tl.atomic_add(DQ_PTR + (6 * G + g) * DG + cols, tl.sum(dl6 * k, axis=0), mask=cmask)
                if NORM_VAL:
                    dk += w6 * tl.load(G_OUT + 6 * stride_q + off, mask=mask, other=0.0).to(tl.float32)
            if Q >= 8:
                q7 = tl.load(Q_PTR + (7 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)
                dk += dl7 * q7[None, :]
                tl.atomic_add(DQ_PTR + (7 * G + g) * DG + cols, tl.sum(dl7 * k, axis=0), mask=cmask)
                if NORM_VAL:
                    dk += w7 * tl.load(G_OUT + 7 * stride_q + off, mask=mask, other=0.0).to(tl.float32)

            dot_dk_k += tl.sum(dk * k, axis=1)

        mean_dk_k = (dot_dk_k * (1.0 / DG))[:, None]

        # Second sweep over DG: compute final d_sources[s] = rstd * (dk - k * mean_dk_k) + (direct mix grad if not NORM_VAL)
        for d0 in range(0, DG, BD):
            cols = d0 + tl.arange(0, BD)
            cmask = cols < DG
            mask = live[:, None] & cmask[None, :]
            off = rows[:, None] * D + g * DG + cols[None, :]
            v = tl.load(src_ptr + off, mask=mask, other=0.0).to(tl.float32)
            k = v * rstd

            dk = tl.zeros((ROWS, BD), dtype=tl.float32)
            dmix = tl.zeros((ROWS, BD), dtype=tl.float32)
            if Q >= 1:
                dk += dl0 * tl.load(Q_PTR + (0 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
                dmix += w0 * tl.load(G_OUT + 0 * stride_q + off, mask=mask, other=0.0).to(tl.float32)
            if Q >= 2:
                dk += dl1 * tl.load(Q_PTR + (1 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
                dmix += w1 * tl.load(G_OUT + 1 * stride_q + off, mask=mask, other=0.0).to(tl.float32)
            if Q >= 3:
                dk += dl2 * tl.load(Q_PTR + (2 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
                dmix += w2 * tl.load(G_OUT + 2 * stride_q + off, mask=mask, other=0.0).to(tl.float32)
            if Q >= 4:
                dk += dl3 * tl.load(Q_PTR + (3 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
                dmix += w3 * tl.load(G_OUT + 3 * stride_q + off, mask=mask, other=0.0).to(tl.float32)
            if Q >= 5:
                dk += dl4 * tl.load(Q_PTR + (4 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
                dmix += w4 * tl.load(G_OUT + 4 * stride_q + off, mask=mask, other=0.0).to(tl.float32)
            if Q >= 6:
                dk += dl5 * tl.load(Q_PTR + (5 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
                dmix += w5 * tl.load(G_OUT + 5 * stride_q + off, mask=mask, other=0.0).to(tl.float32)
            if Q >= 7:
                dk += dl6 * tl.load(Q_PTR + (6 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
                dmix += w6 * tl.load(G_OUT + 6 * stride_q + off, mask=mask, other=0.0).to(tl.float32)
            if Q >= 8:
                dk += dl7 * tl.load(Q_PTR + (7 * G + g) * DG + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
                dmix += w7 * tl.load(G_OUT + 7 * stride_q + off, mask=mask, other=0.0).to(tl.float32)

            if NORM_VAL:
                dk = dk + dmix
                dv = rstd * (dk - k * mean_dk_k)
            else:
                dv = rstd * (dk - k * mean_dk_k) + dmix
            tl.store(dsrc_ptr + off, dv.to(tl.bfloat16), mask=mask)


class FastMultiQueryDepthAttention(torch.autograd.Function):
    """Fused multi-query, channel-grouped Block AttnRes without materializing normalized keys."""

    @staticmethod
    def forward(ctx, queries_3d, num_groups: int, normalize_values: bool, eps: float, *sources):
        q_c = queries_3d.float().contiguous()
        srcs = tuple(s if s.is_contiguous() else s.contiguous() for s in sources)
        s_cnt = len(srcs)
        b, t, d = srcs[0].shape
        m = b * t
        q_cnt, g_cnt, d_g = q_c.shape

        src_ptrs = _ptr_tensor(srcs, srcs[0].device)
        logits = torch.empty((s_cnt, m, q_cnt, g_cnt), device=srcs[0].device, dtype=torch.float32)
        rstd = torch.empty((s_cnt, m, g_cnt), device=srcs[0].device, dtype=torch.float32)

        rows = 4
        bd = 256 if d_g >= 256 else (128 if d_g >= 128 else triton.next_power_of_2(d_g))
        _mq_attnres_logits_fwd_kernel[(triton.cdiv(m, rows) * g_cnt, s_cnt)](
            src_ptrs, q_c, logits, rstd, m, float(eps),
            S=s_cnt, Q=q_cnt, G=g_cnt, DG=d_g, ROWS=rows, BD=bd, num_warps=4,
        )

        weights = F.softmax(logits, dim=0)  # [S, M, Q, G] in FP32
        out = torch.empty((q_cnt, b, t, d), device=srcs[0].device, dtype=torch.bfloat16)
        tiles_per_g = triton.cdiv(d_g, bd)
        _mq_attnres_mix_fwd_kernel[(triton.cdiv(m, rows), g_cnt * tiles_per_g)](
            src_ptrs, weights, rstd, out, m,
            S=s_cnt, Q=q_cnt, G=g_cnt, DG=d_g, NORM_VAL=normalize_values,
            ROWS=rows, BD=bd, num_warps=4,
        )

        ctx.num_groups = g_cnt
        ctx.normalize_values = normalize_values
        ctx.q_dtype = queries_3d.dtype
        ctx.save_for_backward(q_c, weights, rstd, *srcs)
        return out

    @staticmethod
    def backward(ctx, g_out):
        q_c, weights, rstd, *srcs = ctx.saved_tensors
        s_cnt = len(srcs)
        b, t, d = srcs[0].shape
        m = b * t
        q_cnt, g_cnt, d_g = q_c.shape
        g_c = g_out if g_out.is_contiguous() else g_out.contiguous()

        src_ptrs = _ptr_tensor(srcs, srcs[0].device)
        dw = torch.empty_like(weights)
        rows = 4
        bd = 256 if d_g >= 256 else (128 if d_g >= 128 else triton.next_power_of_2(d_g))
        _mq_attnres_bwd_pass1_kernel[(triton.cdiv(m, rows) * g_cnt, s_cnt)](
            src_ptrs, g_c, rstd, dw, m,
            S=s_cnt, Q=q_cnt, G=g_cnt, DG=d_g, NORM_VAL=ctx.normalize_values,
            ROWS=rows, BD=bd, num_warps=4,
        )

        # Softmax backward in FP32 over S
        dot_w_dw = (weights * dw).sum(dim=0, keepdim=True)
        d_logits = (weights * (dw - dot_w_dw)).contiguous()

        d_srcs = tuple(torch.empty_like(s) for s in srcs)
        dsrc_ptrs = _ptr_tensor(d_srcs, srcs[0].device)
        d_q = torch.zeros_like(q_c)
        _mq_attnres_bwd_pass2_kernel[(triton.cdiv(m, rows) * g_cnt, s_cnt)](
            src_ptrs, g_c, q_c, weights, d_logits, rstd, dsrc_ptrs, d_q, m,
            S=s_cnt, Q=q_cnt, G=g_cnt, DG=d_g, NORM_VAL=ctx.normalize_values,
            ROWS=rows, BD=bd, num_warps=4,
        )
        return (d_q.to(ctx.q_dtype), None, None, None, *d_srcs)


def multi_query_depth_attention(
    queries: torch.Tensor,
    sources: Sequence[torch.Tensor],
    *,
    num_groups: int = 1,
    normalize_values: bool = False,
    eps: float = 1e-6,
    fused: bool | None = None,
) -> torch.Tensor:
    """Multi-query, channel-grouped depth attention (Inkling 2 / Block AttnRes / MHAR / M3Former)."""
    if len(sources) == 0:
        raise ValueError("sources must be non-empty")
    d = sources[0].shape[-1]
    q_3d, squeezed = _normalize_queries(queries, d, num_groups)
    ok = can_use_multi_query_attnres_triton(queries, sources, num_groups=num_groups)
    if fused is True:
        if not ok:
            raise ValueError("fused multi_query_depth_attention preconditions not met")
        out = FastMultiQueryDepthAttention.apply(q_3d, num_groups, normalize_values, eps, *sources)
        return out[0] if squeezed else out
    if fused is None and ok:
        out = FastMultiQueryDepthAttention.apply(q_3d, num_groups, normalize_values, eps, *sources)
        return out[0] if squeezed else out
    return multi_query_depth_attention_ref(
        queries, sources, num_groups=num_groups, normalize_values=normalize_values, eps=eps,
    )


__all__ = [
    "FastMultiQueryDepthAttention",
    "can_use_multi_query_attnres_triton",
    "multi_query_depth_attention",
    "multi_query_depth_attention_ref",
]

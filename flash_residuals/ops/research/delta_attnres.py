"""Delta AttnRes (arXiv:2605.18855): fused adjacent state-delta and depth aggregation.

Avoids materializing `[S, B, T, D]` delta tensors (`d_0 = b_0, d_s = b_s - b_{s-1}`) in HBM by
computing adjacent differences on the fly in registers during both forward and backward passes:
- Short-history fast path (`S <= 8, D <= 2048`): single-pass register-resident forward and reverse-sweep backward.
- General-depth path: fused telescoping mix `sum_{s=0}^{S-2} (w_s - w_{s+1}) * b_s + w_{S-1} * b_{S-1}`.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import torch
import torch.nn.functional as F

from flash_residuals.utils.precision import HAS_TRITON, is_cuda_bf16


def delta_attnres_ref(
    query: torch.Tensor,
    states: Sequence[torch.Tensor],
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reference Delta AttnRes: explicit adjacent deltas `d_0 = b_0, d_s = b_s - b_{s-1}` + depth attention."""
    if len(states) == 0:
        raise ValueError("states must be non-empty")
    deltas = [states[0]] + [states[i] - states[i - 1] for i in range(1, len(states))]
    v_stack = torch.stack(deltas, dim=0)  # [S, B, T, D]
    vf = v_stack.float()
    k_stack = (vf * torch.rsqrt(vf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(states[0].dtype)
    logits = torch.einsum("d,sbtd->sbt", query.float(), k_stack.float())
    w = F.softmax(logits, dim=0)
    return torch.einsum("sbt,sbtd->btd", w.to(v_stack.dtype), v_stack)


def can_use_delta_attnres_triton(query: torch.Tensor, states: Sequence[torch.Tensor]) -> bool:
    if not (HAS_TRITON and len(states) >= 1 and is_cuda_bf16(states[0]) and states[0].ndim == 3):
        return False
    shape = states[0].shape
    b, t, d = shape
    dev = states[0].device
    if d < 16 or d % 4 != 0 or b * t == 0 or dev.index != torch.cuda.current_device():
        return False
    if not (
        query.device == dev
        and query.shape == (d,)
        and query.dtype in (torch.float32, torch.bfloat16)
    ):
        return False
    for s in states:
        if type(s) is not torch.Tensor or s.dtype != torch.bfloat16 or s.device != dev or s.shape != shape:
            return False
    return True


if HAS_TRITON:
    import triton
    import triton.language as tl

    from flash_residuals.ops.common._primitives import _ptr_tensor

    from ._common import _HistoryLaunch

    @triton.jit
    def _deltas(X, off, mask, S: tl.constexpr, KEEP_BF: tl.constexpr = False):
        # Match the reference's BF16 adjacent differences before FP32 reductions.
        prev = tl.load(X[0] + off, mask, 0.)
        values = (prev if KEEP_BF else prev.to(tl.float32),)
        for s in tl.static_range(1, S):
            x = tl.load(X[s] + off, mask, 0.)
            delta = x - prev
            values += (delta if KEEP_BF else delta.to(tl.float32),)
            prev = x
        return values

    @triton.jit
    def _expand_delta(x):
        # Expand two BF16 lanes to FP32 by placing their bits in the upper
        # halves. Keep the two uses separate across the weight reduction.
        return tl.inline_asm_elementwise(
            "{ shl.b32 $0, $2, 16; and.b32 $1, $2, 0xffff0000; }",
            "=r,=r,r", [x], dtype=tl.float32, is_pure=False, pack=2,
        )

    @triton.jit
    def _sum_pair(x0, x1, y0, y1):
        return x0 + y0, x1 + y1

    @triton.jit
    def _sum_eight(x0, x1, x2, x3, x4, x5, x6, x7, y0, y1, y2, y3, y4, y5, y6, y7):
        return x0 + y0, x1 + y1, x2 + y2, x3 + y3, x4 + y4, x5 + y5, x6 + y6, x7 + y7

    @triton.jit
    def _sum_sixteen(
        a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15,
        b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15,
    ):
        return (
            a0 + b0, a1 + b1, a2 + b2, a3 + b3, a4 + b4, a5 + b5, a6 + b6, a7 + b7,
            a8 + b8, a9 + b9, a10 + b10, a11 + b11, a12 + b12, a13 + b13, a14 + b14, a15 + b15,
        )

    @triton.jit
    def _store_stats4(ptr, a, b, c, d):
        # The reduction broadcasts each scalar to the CTA. One lane
        # stores the full aligned vector, matching _stats4 in backward.
        tl.inline_asm_elementwise(
            "{ .reg .pred p; .reg .u32 tid; mov.u32 tid, %tid.x; "
            "setp.eq.u32 p, tid, 0; @p st.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0; }",
            "=r,l,f,f,f,f", [ptr.to(tl.uint64), a, b, c, d], dtype=tl.int32, is_pure=False, pack=1,
        )

    @triton.jit
    def _short_delta_fwd(
        Q, X, Y, STATS, EPS, D: tl.constexpr, BD: tl.constexpr, S: tl.constexpr, BAND: tl.constexpr,
        PACK_STATS: tl.constexpr,
    ):
        # End on the rows consumed first by backward. Within each band,
        # consecutive programs still read neighboring tokens.
        row = tl.program_id(0)
        if BAND:
            row = tl.num_programs(0) - BAND - row // BAND * BAND + row % BAND
        tiles: tl.constexpr = (D + BD - 1) // BD
        values = ()
        queries = ()
        for t in tl.static_range(tiles):
            cols = t * BD + tl.arange(0, BD)
            queries += (tl.load(Q + cols, cols < D, 0.).to(tl.float32),)
            values += (_deltas(X, row * D + cols, cols < D, S),)

        inv_rms = ()
        logits = ()
        maximum = tl.full((), -float("inf"), tl.float32)
        # Three equal tiles leave room for all eight norm/dot pairs in one
        # exchange. Keep smaller groups for other channel layouts.
        group: tl.constexpr = 8 if S == 8 and tiles == 3 else (4 if S % 4 == 0 else 1)
        for start in tl.static_range(0, S, group):
            local_sums = ()
            for j in tl.static_range(group):
                ss = tl.full((BD,), 0., tl.float32)
                dot = tl.full((BD,), 0., tl.float32)
                for t in tl.static_range(tiles):
                    x = values[t][start + j]
                    ss += x * x
                    dot += x * queries[t]
                local_sums += (ss, dot)
            if group == 8:
                sums = tl.reduce(local_sums, 0, _sum_sixteen)
            elif group == 4:
                sums = tl.reduce(local_sums, 0, _sum_eight)
            else:
                sums = tl.reduce(local_sums, 0, _sum_pair)
            for j in tl.static_range(group):
                r = tl.rsqrt(sums[2 * j] * (1.0 / D) + EPS)
                z = sums[2 * j + 1] * r
                maximum = tl.maximum(maximum, z)
                inv_rms += (r,)
                logits += (z,)

        numerators = ()
        denom = tl.full((), 0., tl.float32)
        for s in tl.static_range(S):
            a = tl.exp(logits[s] - maximum)
            denom += a
            numerators += (a,)
        inv_sum = 1.0 / denom
        if not PACK_STATS:
            for s in tl.static_range(S):
                w = numerators[s] * inv_sum
                # Save the coefficient of the rank-one RMSNorm correction. This
                # removes a second dot product per state from the backward pass.
                stats = STATS + (row * S + s) * 3
                tl.store(stats, w)
                tl.store(stats + 1, inv_rms[s])
                tl.store(stats + 2, logits[s] * inv_rms[s] * (1.0 / D))
        for t in tl.static_range(tiles):
            cols = t * BD + tl.arange(0, BD)
            out = tl.full((BD,), 0., tl.float32)
            for s in tl.static_range(S):
                out += numerators[s] * inv_sum * values[t][s]
            tl.store(Y + row * D + cols, out, cols < D)

        # Finish the mix before packing the statistics so the full
        # channel values need not stay live across vector stores.
        if PACK_STATS:
            # A group of four states occupies three aligned FP32 vectors.
            for s in tl.static_range(0, S, 4):
                ptr = STATS + (row * S + s) * 3
                vals = ()
                for j in tl.static_range(s, s + 4):
                    w = numerators[j] * inv_sum
                    corr = logits[j] * inv_rms[j] * (1.0 / D)
                    vals += (w, inv_rms[j], corr)
                for i in tl.static_range(0, 12, 4):
                    _store_stats4(ptr + i, vals[i], vals[i + 1], vals[i + 2], vals[i + 3])

    @triton.jit
    def _prefetch_history(X, D: tl.constexpr):
        # The four warps each cover two sources, one 128-byte BF16 line
        # per active lane. Stay within the current batch of token rows.
        future = tl.program_id(0) + 288
        if future < tl.num_programs(0):
            tid = tl.arange(0, 128)
            col = (tid % 32) * 64
            warp = tid // 32
            for start in tl.static_range(0, 8, 4):
                ptr = X[start]
                for i in tl.static_range(1, 4):
                    ptr = tl.where(warp == i, X[start + i], ptr)
                tl.inline_asm_elementwise(
                    "{ .reg .pred p; setp.ne.s32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.u32 $0, 0; }",
                    constraints="=r,l,r", args=[ptr + future * D + col, (col < D).to(tl.int32)],
                    dtype=tl.int32, is_pure=False, pack=1,
                )

    @triton.jit
    def _stats4(ptr):
        return tl.inline_asm_elementwise(
            "ld.global.v4.f32 {$0,$1,$2,$3}, [$4];",
            "=f,=f,=f,=f,l", [ptr],
            dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
            is_pure=False, pack=1,
        )

    @triton.jit
    def _short_delta_bwd(
        Q, X, STATS, DY, DQ, DX, D: tl.constexpr, BD: tl.constexpr, S: tl.constexpr,
        CUDA: tl.constexpr,
    ):
        row = tl.program_id(0)
        tiles: tl.constexpr = (D + BD - 1) // BD
        # The three-tile path keeps 96 delta elements per thread live
        # across the reduction. Holding them in their original BF16 pairs
        # allows four resident blocks per SM90. Dot products stay FP32.
        compact: tl.constexpr = CUDA and (S == 8 and (D > 1024 and tiles == 3))
        values = ()
        grads = ()
        for t in tl.static_range(tiles):
            cols = t * BD + tl.arange(0, BD)
            off = row * D + cols
            grads += (tl.load(DY + off, cols < D, 0.).to(tl.float32),)
            values += (_deltas(X, off, cols < D, S, compact),)

        # Issue the hints after the current row's loads, before reducing it.
        if CUDA and (S == 8 and D > 1024):
            _prefetch_history(X, D)
        weights = ()
        dweights = ()
        center = tl.full((), 0., tl.float32)
        # The same eight-way sum covers all weight gradients for S=8.
        dots = ()
        for s in tl.static_range(S):
            dot = tl.full((BD,), 0., tl.float32)
            for t in tl.static_range(tiles):
                v = _expand_delta(values[t][s]) if compact else values[t][s]
                dot += v * grads[t]
            dots += (dot,)
        # Load the 24 interleaved coefficients before the warp exchange.
        # These FP32 rows are contiguous and aligned in the short path.
        packed: tl.constexpr = CUDA and (S == 8 and D > 1024)
        coeffs = ()
        if packed:
            for start in tl.static_range(0, 3 * S, 4):
                coeffs += _stats4(STATS + row * 3 * S + start)
        if S == 8:
            dweights = tl.reduce(dots, 0, _sum_eight)
        else:
            for s in tl.static_range(S):
                dweights += (tl.sum(dots[s], 0),)
        for s in tl.static_range(S):
            w = coeffs[3 * s] if packed else tl.load(STATS + (row * S + s) * 3)
            center += w * dweights[s]
            weights += (w,)

        # Read shared coefficients before any tile writes its gradients.
        scales = ()
        corrections = ()
        for s in tl.static_range(S):
            stats = STATS + (row * S + s) * 3
            inv = coeffs[3 * s + 1] if packed else tl.load(stats + 1)
            corr = coeffs[3 * s + 2] if packed else tl.load(stats + 2)
            scales += (weights[s] * (dweights[s] - center) * inv,)
            corrections += (corr,)

        # d_state[s] = d_delta[s] - d_delta[s+1]. Traverse in reverse so
        # that only one previous delta gradient needs to stay live.
        for t in tl.static_range(tiles):
            cols = t * BD + tl.arange(0, BD)
            off = row * D + cols
            q = tl.load(Q + cols, cols < D, 0.).to(tl.float32)
            dq = tl.full((BD,), 0., tl.float32)
            following = tl.full((BD,), 0., tl.float32)
            for s in tl.static_range(S - 1, -1, -1):
                scale = scales[s]
                corr = corrections[s]
                v = _expand_delta(values[t][s]) if compact else values[t][s]
                dd = weights[s] * grads[t] + scale * (q - corr * v)
                tl.store(DX + s * tl.num_programs(0).to(tl.int64) * D + off, dd - following, cols < D)
                following = dd
                dq += scale * v
            tl.store(DQ + off, dq, cols < D)

    def _tile_width(d):
        # Fold three equal chunks in registers to avoid padding widths such
        # as 1536 to 2048. Other widths use one masked power-of-two block.
        bd = triton.next_power_of_2(d)
        return bd // 4 if 4 * d == 3 * bd else bd

    @triton.jit
    def _dq_rows(X, Y, D: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr):
        col = tl.program_id(0) * COLS + tl.arange(0, COLS)
        block = tl.program_id(1)
        row = block * ROWS + tl.arange(0, ROWS)
        x = tl.load(X + row[:, None] * D + col[None, :], col[None, :] < D, 0.)
        tl.store(Y + block * D + col, tl.sum(x, 0), col < D)

    @triton.jit
    def _dq_strip(X, Y, D: tl.constexpr, M: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr):
        # Revisit the most recently written rows first. Reduce a full
        # column strip in FP32 without materializing an intermediate sum.
        col = tl.program_id(0) * COLS + tl.arange(0, COLS)
        row = tl.arange(0, ROWS)
        acc = tl.zeros((ROWS, COLS), tl.float32)
        for i in tl.range(0, M, ROWS, num_stages=1, loop_unroll_factor=1):
            pos = (M - ROWS - i + row[:, None]) * D + col[None, :]
            # Each partial is consumed once. Evict finished rows first to
            # keep the remaining FP32 strips from backward resident in L2.
            acc += tl.load(X + pos, col[None, :] < D, 0., eviction_policy="evict_first")
        # Preserve the sixteen warps' reduction layout (eight rows
        # per warp). Only row zero writes the FP32 sums, avoiding a
        # second shared-memory exchange to redistribute the columns.
        sums = tl.sum(acc, 0)
        lanes = tl.arange(0, 128)[:, None]
        ptr = Y + tl.broadcast_to(col[None, :], 128, COLS)
        tl.store(ptr, tl.broadcast_to(sums[None, :], 128, COLS), (lanes == 0) & (col[None, :] < D))

    @lru_cache(maxsize=64)
    def _short_plan(device, dtype, shape, s):
        """Bind geometry and compiled launches for one short history signature."""
        b, t, d = shape
        m = b * t
        bd = _tile_width(d)
        dims = (d, bd, s)
        # Three equal tiles allow one exchange across two warps in the
        # forward pass. Backward also needs room for live gradients.
        compact = s == 8 and d == 3 * bd
        band = 64 if compact and m % 64 == 0 else 0
        pack_stats = compact and d > 1024 and torch.version.cuda is not None
        fwd = _HistoryLaunch(
            _short_delta_fwd, m, (*dims, band, pack_stats), 4 if d > 1024 and not compact else 2,
        )
        bwd = _HistoryLaunch(_short_delta_bwd, m, (*dims, torch.version.cuda is not None), 4 if d > 1024 else 2)
        reduction = None
        if 4096 <= m <= 16384 and m % 2048 == 0 and d >= 1024 and torch.version.cuda is not None:
            last = _HistoryLaunch(_dq_strip, triton.cdiv(d, 16), (d, m, 2048, 16), warps=16)
            reduction = None, last, None
        elif 2048 <= m <= 32768 and triton.next_power_of_2(m) == m:
            count = m // 128
            first = _HistoryLaunch(_dq_rows, triton.cdiv(d, 32), (d, 128, 32), warps=2, blocks=count)
            last = _HistoryLaunch(_dq_rows, triton.cdiv(d, 16), (d, count, 16))
            reduction = first, last, (count, d)
        return fwd, (m, s, 3), (bwd, (s, *shape), (m, d), reduction)

    class _ShortDeltaAttnRes(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, eps, *states):
            q = query.contiguous()
            x = tuple(map(torch.Tensor.contiguous, states))
            fwd, stats_shape, ctx.backward_plan = _short_plan(q.device, q.dtype, x[0].shape, len(x))
            stats = q.new_empty(stats_shape, dtype=torch.float32)
            y = torch.empty_like(x[0])
            fwd.launch_read(q, x, y, stats, float(eps))
            ctx.save_for_backward(q, stats, *x)
            return y

        @staticmethod
        def backward(ctx, grad_out):
            saved = tuple(map(torch.Tensor.contiguous, ctx.saved_tensors))
            q, stats, x = saved[0], saved[1], saved[2:]
            # Saved-tensor hooks may return a contiguous but offset view.
            if stats.data_ptr() & 15:
                stats = stats.clone()
            bwd, dx_shape, dq_shape, reduction = ctx.backward_plan
            dx = x[0].new_empty(dx_shape)
            dq = stats.new_empty(dq_shape)
            bwd.launch_backward(q, x, stats, grad_out.contiguous(), dq, dx)
            if reduction is not None:
                first, last, partial_shape = reduction
                if first is not None:
                    partial = dq.new_empty(partial_shape)
                    first.launch_sum(dq, partial)
                    dq = partial
                grad = torch.empty_like(q)
                last.launch_sum(dq, grad)
            else:
                m, d = dq_shape
                if m >= 2048 and m % 128 == 0:
                    dq = dq.view(-1, 128, d).sum(1)
                grad = dq.sum(0).to(q.dtype)
            return (grad, None, *dx.unbind(0))

    @triton.jit
    def _delta_logits_fwd_kernel(
        ST_PTRS, Q_PTR, LOGITS, RSTD,
        M, EPS, S: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1).to(tl.int64)
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        live = rows < M
        cur_ptr = tl.load(ST_PTRS + s).to(tl.pointer_type(tl.bfloat16))
        prev_ptr = tl.load(ST_PTRS + tl.maximum(s - 1, 0)).to(tl.pointer_type(tl.bfloat16))
        ss = tl.zeros((ROWS,), dtype=tl.float32)
        dot = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            cmask = cols < D
            mask = live[:, None] & cmask[None, :]
            off = rows[:, None] * D + cols[None, :]
            cur = tl.load(cur_ptr + off, mask=mask, other=0.0).to(tl.float32)
            if s > 0:
                prev = tl.load(prev_ptr + off, mask=mask, other=0.0).to(tl.float32)
                delta = (cur - prev).to(tl.bfloat16).to(tl.float32)
            else:
                delta = cur
            q = tl.load(Q_PTR + cols, mask=cmask, other=0.0).to(tl.float32)
            ss += tl.sum(delta * delta, axis=1)
            dot += tl.sum(delta * q[None, :], axis=1)
        rstd = tl.rsqrt(ss * (1.0 / D) + EPS)
        tl.store(RSTD + s * M + rows, rstd, mask=live)
        tl.store(LOGITS + s * M + rows, dot * rstd, mask=live)

    @triton.jit
    def _delta_mix_fwd_kernel(
        ST_PTRS, W_PTR, OUT,
        M, S: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        """Fused telescoping mix: sum_s w_s * (b_s - b_{s-1}) = sum_{s=0}^{S-2} (w_s - w_{s+1}) * b_s + w_{S-1} * b_{S-1}!"""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        cols = pid_d * BD + tl.arange(0, BD)
        live = rows < M
        mask = live[:, None] & (cols < D)[None, :]
        off = rows[:, None] * D + cols[None, :]
        acc = tl.zeros((ROWS, BD), dtype=tl.float32)
        for s in range(S):
            ptr = tl.load(ST_PTRS + s).to(tl.pointer_type(tl.bfloat16))
            bs = tl.load(ptr + off, mask=mask, other=0.0).to(tl.float32)
            ws = tl.load(W_PTR + s * M + rows, mask=live, other=0.0)
            w_next = tl.load(W_PTR + (s + 1) * M + rows, mask=live & (s + 1 < S), other=0.0)
            acc += (ws - w_next)[:, None] * bs
        tl.store(OUT + off, acc.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _delta_bwd_dw_kernel(
        ST_PTRS, G_OUT, DW,
        M, S: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1).to(tl.int64)
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        live = rows < M
        cur_ptr = tl.load(ST_PTRS + s).to(tl.pointer_type(tl.bfloat16))
        prev_ptr = tl.load(ST_PTRS + tl.maximum(s - 1, 0)).to(tl.pointer_type(tl.bfloat16))
        acc = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            off = rows[:, None] * D + cols[None, :]
            g = tl.load(G_OUT + off, mask=mask, other=0.0).to(tl.float32)
            cur = tl.load(cur_ptr + off, mask=mask, other=0.0).to(tl.float32)
            if s > 0:
                prev = tl.load(prev_ptr + off, mask=mask, other=0.0).to(tl.float32)
                delta = (cur - prev).to(tl.bfloat16).to(tl.float32)
            else:
                delta = cur
            acc += tl.sum(g * delta, axis=1)
        tl.store(DW + s * M + rows, acc, mask=live)

    @triton.jit
    def _delta_bwd_ddelta_kernel(
        ST_PTRS, G_OUT, Q_PTR, W_PTR, DLOGITS, RSTD, DDELTA_PTRS, DQ_PTR,
        M, S: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1).to(tl.int64)
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        live = rows < M
        cur_ptr = tl.load(ST_PTRS + s).to(tl.pointer_type(tl.bfloat16))
        prev_ptr = tl.load(ST_PTRS + tl.maximum(s - 1, 0)).to(tl.pointer_type(tl.bfloat16))
        dd_ptr = tl.load(DDELTA_PTRS + s).to(tl.pointer_type(tl.float32))
        rstd = tl.load(RSTD + s * M + rows, mask=live, other=0.0)[:, None]
        dl = tl.load(DLOGITS + s * M + rows, mask=live, other=0.0)[:, None]
        ws = tl.load(W_PTR + s * M + rows, mask=live, other=0.0)[:, None]

        dot_dk_k = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            cmask = cols < D
            mask = live[:, None] & cmask[None, :]
            off = rows[:, None] * D + cols[None, :]
            cur = tl.load(cur_ptr + off, mask=mask, other=0.0).to(tl.float32)
            if s > 0:
                prev = tl.load(prev_ptr + off, mask=mask, other=0.0).to(tl.float32)
                delta = (cur - prev).to(tl.bfloat16).to(tl.float32)
            else:
                delta = cur
            k = delta * rstd
            q = tl.load(Q_PTR + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            tl.atomic_add(DQ_PTR + cols, tl.sum(dl * k, axis=0), mask=cmask)
            dot_dk_k += tl.sum((dl * q) * k, axis=1)
        mean_dk_k = (dot_dk_k * (1.0 / D))[:, None]

        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            cmask = cols < D
            mask = live[:, None] & cmask[None, :]
            off = rows[:, None] * D + cols[None, :]
            cur = tl.load(cur_ptr + off, mask=mask, other=0.0).to(tl.float32)
            if s > 0:
                prev = tl.load(prev_ptr + off, mask=mask, other=0.0).to(tl.float32)
                delta = (cur - prev).to(tl.bfloat16).to(tl.float32)
            else:
                delta = cur
            k = delta * rstd
            q = tl.load(Q_PTR + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            g = tl.load(G_OUT + off, mask=mask, other=0.0).to(tl.float32)
            dd = rstd * (dl * q - k * mean_dk_k) + ws * g
            tl.store(dd_ptr + off, dd, mask=mask)

    class FastDeltaAttnRes(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, eps: float, *states):
            q_c = query.float().contiguous()
            sts = tuple(s if s.is_contiguous() else s.contiguous() for s in states)
            s_cnt = len(sts)
            b, t, d = sts[0].shape
            m = b * t
            st_ptrs = _ptr_tensor(sts, sts[0].device)
            logits = torch.empty((s_cnt, m), device=sts[0].device, dtype=torch.float32)
            rstd = torch.empty((s_cnt, m), device=sts[0].device, dtype=torch.float32)
            rows, bd = 4, (256 if d >= 256 else 128)
            _delta_logits_fwd_kernel[(triton.cdiv(m, rows), s_cnt)](
                st_ptrs, q_c, logits, rstd, m, float(eps), S=s_cnt, D=d, ROWS=rows, BD=bd, num_warps=4,
            )
            w = F.softmax(logits, dim=0).contiguous()
            out = torch.empty((b, t, d), device=sts[0].device, dtype=torch.bfloat16)
            _delta_mix_fwd_kernel[(triton.cdiv(m, rows), triton.cdiv(d, bd))](
                st_ptrs, w, out, m, S=s_cnt, D=d, ROWS=rows, BD=bd, num_warps=4,
            )
            ctx.q_dtype = query.dtype
            ctx.save_for_backward(q_c, w, rstd, *sts)
            return out

        @staticmethod
        def backward(ctx, g_out):
            q_c, w, rstd, *sts = ctx.saved_tensors
            s_cnt = len(sts)
            b, t, d = sts[0].shape
            m = b * t
            g_c = g_out if g_out.is_contiguous() else g_out.contiguous()
            st_ptrs = _ptr_tensor(sts, sts[0].device)
            dw = torch.empty_like(w)
            rows, bd = 4, (256 if d >= 256 else 128)
            _delta_bwd_dw_kernel[(triton.cdiv(m, rows), s_cnt)](
                st_ptrs, g_c, dw, m, S=s_cnt, D=d, ROWS=rows, BD=bd, num_warps=4,
            )
            d_logits = (w * (dw - (w * dw).sum(dim=0, keepdim=True))).contiguous()
            d_deltas = tuple(torch.empty((b, t, d), device=sts[0].device, dtype=torch.float32) for _ in range(s_cnt))
            dd_ptrs = _ptr_tensor(d_deltas, sts[0].device)
            d_q = torch.zeros_like(q_c)
            _delta_bwd_ddelta_kernel[(triton.cdiv(m, rows), s_cnt)](
                st_ptrs, g_c, q_c, w, d_logits, rstd, dd_ptrs, d_q, m,
                S=s_cnt, D=d, ROWS=rows, BD=bd, num_warps=4,
            )
            # Adjoint of adjacent difference: d_b[s] = d_delta[s] - d_delta[s+1] (last: d_delta[S-1])
            d_states = []
            for s in range(s_cnt):
                if s + 1 < s_cnt:
                    d_states.append((d_deltas[s] - d_deltas[s + 1]).to(sts[s].dtype))
                else:
                    d_states.append(d_deltas[s].to(sts[s].dtype))
            return (d_q.to(ctx.q_dtype), None, *d_states)


def delta_attnres(
    query: torch.Tensor,
    states: Sequence[torch.Tensor],
    *,
    eps: float = 1e-6,
    fused: bool | None = None,
) -> torch.Tensor:
    ok = can_use_delta_attnres_triton(query, states)
    if fused is True and not ok:
        raise ValueError("fused delta_attnres preconditions not met")
    if (fused is True or fused is None) and ok:
        if len(states) <= 8 and query.numel() <= 2048 and states[0].numel() < 2**31:
            return _ShortDeltaAttnRes.apply(query, eps, *states)
        return FastDeltaAttnRes.apply(query, eps, *states)
    return delta_attnres_ref(query, states, eps=eps)


__all__ = ["can_use_delta_attnres_triton", "delta_attnres", "delta_attnres_ref"]

"""TPHC (arXiv:2611.23026): Tensor-Parallel Hyper-Connections.

Shards the hidden dimension `D` across `tp_size` ranks (`D_local = D // tp_size`). Each rank:
1. Computes local squared-norm and local logit partial sums `flat_local @ proj_local` (`[B, T, 1 + C]`),
2. All-reduces ONLY the tiny `[B, T, 1 + C]` summary across TP ranks (instead of `[B, T, N, D]` streams!),
3. Locally combines its sharded sublayer input `u_shard = H_pre @ S_shard`,
4. Keeps sublayer output sharded `y_shard` and locally mixes+writes `S_shard_next = H_res @ S_shard + H_post * y_shard`
   using the shared mHC mix-write kernels.
"""

from __future__ import annotations

from functools import lru_cache, reduce
from operator import or_

import torch

from flash_residuals.ops.mhc import mhc_mix_write, sinkhorn_knopp
from flash_residuals.utils.precision import HAS_TRITON

from ._common import compiled_triton_runner

if HAS_TRITON:
    import triton
    import triton.language as tl

    from flash_residuals.ops.common._primitives import _bf
    from flash_residuals.ops.research.dar import _mix_packed
    from flash_residuals.ops.mhc.fast import (
        _fast_mhc_gating_sk_fwd,
        _fast_sk_iter_bwd,
        _fast_sk_iter_fwd,
        _mhc_bwd_k3_dx_add_dproj_kernel,
        _mhc_mix_write_fwd_kernel,
    )

    @triton.jit
    def _tp_ptr(shards, rank):
        # The pointers are kernel arguments. No packing of the shard data.
        ptr = shards[0]
        for i in tl.static_range(1, len(shards)):
            ptr = tl.where(rank == i, shards[i], ptr)
        return ptr

    @triton.jit
    def _tp_project(X, P, SUMMARY, M, K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
        """Each rank computes its squared norms and projection in one pass."""
        # One FP32 allocation holds 24 BF16 logits and one FP32 squared
        # norm per row per rank. Put the aligned logit matrix first.
        RAW = SUMMARY.to(tl.pointer_type(tl.bfloat16))
        SS = SUMMARY + len(X) * 12 * M
        rank = tl.program_id(1)
        x_ptr = _tp_ptr(X, rank)
        p_ptr = _tp_ptr(P, rank)
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        col = tl.arange(0, 32)
        acc = tl.zeros((BM, 32), tl.float32)
        ss = tl.zeros((BM, BK), tl.float32)
        for k0 in range(0, K, BK):
            k = k0 + tl.arange(0, BK)
            x = tl.load(x_ptr + rows[:, None] * K + k[None, :],
                        mask=(rows[:, None] < M) & (k[None, :] < K), other=0.0)
            p = tl.load(p_ptr + k[:, None] * 24 + col[None, :],
                        mask=(k[:, None] < K) & (col[None, :] < 24), other=0.0)
            xf = x.to(tl.float32)
            ss += xf * xf
            acc = tl.dot(x, p.to(tl.bfloat16), acc)
        offset = rank * M + rows
        # Accumulate FP32 squares across K tiles before one row reduction.
        tl.store(SS + offset, tl.sum(ss, axis=1), mask=rows < M)
        # Match the local BF16 matmul result before the FP32 collective.
        tl.store(RAW + offset[:, None] * 24 + col[None, :], acc.to(tl.bfloat16),
                 mask=(rows[:, None] < M) & (col[None, :] < 24))

    @triton.jit
    def _tp_gate_fwd(SUMMARY, SAVED, BIAS, GATES,
                     M, EPS, ITERS, FULL_K: tl.constexpr, TP: tl.constexpr,
                     BLOCK: tl.constexpr):
        RAW = SUMMARY.to(tl.pointer_type(tl.bfloat16))
        SS = SUMMARY + TP * 12 * M
        # The pre map is also read directly by the activation and mix kernels.
        RES = SAVED
        PRE = SAVED + M * 16
        TOTAL = SAVED + M * 20
        POST = SAVED + M * 44
        RSTD = SAVED + M * 48
        rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        col = tl.arange(0, 32)
        live = rows < M
        mask = live[:, None] & (col[None, :] < 24)
        ss = tl.zeros((BLOCK,), tl.float32)
        total = tl.zeros((BLOCK, 32), tl.float32)
        for i in tl.static_range(TP):
            offset = i * M + rows
            ss += tl.load(SS + offset, mask=live, other=0.0)
            total += tl.load(RAW + offset[:, None] * 24 + col[None, :],
                             mask=mask, other=0.0).to(tl.float32)
        tl.store(RSTD + rows, tl.rsqrt(ss / FULL_K + EPS), mask=live)
        tl.store(TOTAL + rows[:, None] * 24 + col[None, :], total, mask=mask)

        # This block is the sole producer and consumer of its summary rows.
        # Keep the FP32 totals for backward, and feed the same rows into gating.
        tl.debug_barrier()
        _fast_mhc_gating_sk_fwd(TOTAL, RSTD, BIAS, GATES, PRE, POST, RES,
                                M, ITERS, 4, BLOCK)

    @triton.jit
    def _tp_gate_bwd(SAVED, BIAS, GATES, DMAPS, DP, DR,
                     TEMP_SIZE, M, ITERS, INV_K,
                     TP: tl.constexpr, ROWS: tl.constexpr,
                     HAS_POST: tl.constexpr, EXTRA_RES: tl.constexpr,
                     UNROLL: tl.constexpr):
        """Reduce shard gradients directly into the shared gate derivatives."""
        RES = SAVED
        PRE = SAVED + M * 16
        TOTAL = SAVED + M * 20
        POST = SAVED + M * 44
        RSTD = SAVED + M * 48
        # Store the 24 BF16 projection derivatives just before the
        # FP32 coefficients. They remain live until projection finishes.
        SCALED = (DMAPS + (TEMP_SIZE - 12 * M)).to(tl.pointer_type(tl.bfloat16))
        coeff = DMAPS + TEMP_SIZE
        db = coeff + M + tl.program_id(0) * 24
        dg = coeff + M + tl.num_programs(0) * 24 + tl.program_id(0) * 3

        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        live = rows < M
        r = tl.load(RSTD + rows, live, 0.0)
        idx = tl.arange(0, 4)
        v = rows[:, None] * 4 + idx[None, :]
        flat = idx[:, None] * 4 + idx[None, :]
        a = rows[:, None, None] * 16 + flat[None, :, :]
        vm = live[:, None]
        am = live[:, None, None]
        dpre = tl.zeros((ROWS, 4), tl.float32)
        dpost = tl.zeros((ROWS, 4), tl.float32)
        dres = tl.zeros((ROWS, 4, 4), tl.float32)
        for i in tl.static_range(TP):
            src = DMAPS + i * (20 * M)
            dpre += tl.load(src + v, vm, 0.0)
            dres += tl.load(src + 4 * M + a, am, 0.0)
            if HAS_POST:
                dpost += tl.load(DP + i * M * 4 + v, vm, 0.0)
        if EXTRA_RES:
            dres += tl.load(DR + a, am, 0.0)

        # The pre and post maps use the same sigmoid derivative with
        # respective output scales 1 and 2.
        dot = tl.zeros((ROWS,), tl.float32)
        for j in tl.static_range(2):
            off = rows[:, None] * 24 + j * 4 + idx[None, :]
            logit = tl.load(TOTAL + off, vm, 0.0) * r[:, None]
            if j == 0:
                p = tl.load(PRE + v, vm, 0.0)
                dup = dpre * p * (1.0 - p)
            else:
                p = tl.load(POST + v, vm, 0.0) * 0.5
                dup = (dpost * 2.0) * p * (1.0 - p)
            grad = dup * tl.load(GATES + j)
            tl.store(SCALED + off, grad * r[:, None], vm)
            dot += tl.sum(grad * logit, axis=1)
            tl.store(db + j * 4 + idx, tl.sum(dup, axis=0))
            tl.store(dg + j, tl.sum(dup * logit))

        off_r = rows[:, None, None] * 24 + 8 + flat[None, :, :]
        lr = tl.load(TOTAL + off_r, am, 0.0) * r[:, None, None]
        g = tl.load(GATES + 2)
        mix = (g * lr + tl.load(BIAS + 8 + flat)[None, :, :]) * 1.4426950408889634
        da = dres * tl.load(RES + a, am, 0.0)
        # Keep the full FP32 probability history in registers for short
        # recurrences. Longer runs use the same iterations with global scratch.
        if UNROLL:
            probs = ()
            for _ in tl.static_range(UNROLL):
                mix, pc, pr = _fast_sk_iter_fwd(mix)
                probs += ((pc, pr),)
            for j in tl.static_range(UNROLL):
                pc, pr = probs[UNROLL - 1 - j]
                da = _fast_sk_iter_bwd(da, pc, pr)
        else:
            scratch = DMAPS + TP * M * 20
            base = rows[:, None, None].to(tl.int64) * (ITERS * 32) + flat[None, :, :]
            for it in range(ITERS):
                mix, pc, pr = _fast_sk_iter_fwd(mix)
                tl.store(scratch + base + it * 32, pc, am)
                tl.store(scratch + base + it * 32 + 16, pr, am)
            for rev in range(ITERS):
                it = ITERS - 1 - rev
                pc = tl.load(scratch + base + it * 32, am, 0.0)
                pr = tl.load(scratch + base + it * 32 + 16, am, 0.0)
                da = _fast_sk_iter_bwd(da, pc, pr)
        da = tl.where(am, da, 0.0)
        dl = da * g
        tl.store(SCALED + off_r, dl * r[:, None, None], am)
        dot += tl.sum(tl.sum(dl * lr, axis=2), axis=1)
        tl.store(coeff + rows, (r * r * INV_K) * dot, live)
        tl.store(db + 8 + flat, tl.sum(da, axis=0))
        tl.store(dg + 2, tl.sum(da * lr))

    @triton.jit
    def _tp_read(X, SAVED, U, M, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr):
        PRE = SAVED + M * 16
        # Revisit the most recently projected shards first. Cast coefficients
        # as they are consumed instead of launching a separate conversion.
        rank = len(X) - 1 - tl.program_id(2)
        x_ptr = _tp_ptr(X, rank)
        rows = (tl.num_programs(0) - 1 - tl.program_id(0)) * ROWS + tl.arange(0, ROWS)
        cols = tl.program_id(1) * BD + tl.arange(0, BD)
        live = rows < M
        mask = live[:, None] & (cols[None, :] < D)
        u = tl.zeros((ROWS, BD), tl.float32)
        for j in tl.static_range(4):
            x = tl.load(x_ptr + (rows[:, None] * 4 + j) * D + cols[None, :],
                        mask=mask, other=0.0)
            p = _bf(tl.load(PRE + rows * 4 + j, mask=live, other=0.0))
            u += p[:, None] * x.to(tl.float32)
        tl.store(_tp_ptr(U, rank) + rows[:, None] * D + cols[None, :], u, mask=mask)

    @triton.jit
    def _tp_write(X, RES, Y, OUT, M, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr):
        rank = tl.program_id(2)
        _mhc_mix_write_fwd_kernel(_tp_ptr(X, rank), RES, _tp_ptr(Y, rank), RES + M * 44,
                                  _tp_ptr(OUT, rank), None, None, M, 4, D, ROWS, BD)

    @triton.jit
    def _tp_write_group(X, RES, Y, OUT, D: tl.constexpr, BD: tl.constexpr):
        """Share one token's four mixing rows over three complete channel tiles."""
        POST = RES + tl.num_programs(0) * 44
        row = tl.program_id(0)
        rank = tl.program_id(2)
        cols = tl.program_id(1) * (3 * BD) + tl.arange(0, BD)
        xp = _tp_ptr(X, rank) + row * 4 * D
        yp = _tp_ptr(Y, rank) + row * D
        op = _tp_ptr(OUT, rank) + row * 4 * D
        x = ()
        y = ()
        for h in tl.static_range(3):
            off = cols + h * BD
            y += (tl.load(yp + off),)
            for j in tl.static_range(4):
                x += (tl.load(xp + j * D + off).to(tl.float32),)
        for i in tl.static_range(4):
            p = tl.load(POST + row * 4 + i)
            r = ()
            for j in tl.static_range(4):
                r += (_bf(tl.load(RES + row * 16 + i * 4 + j)),)
            for h in tl.static_range(3):
                v = r[0] * x[h * 4]
                for j in tl.static_range(1, 4):
                    v += r[j] * x[h * 4 + j]
                # Preserve both BF16 rounding steps following the FP32 mix.
                value = _mix_packed(v.to(tl.bfloat16), y[h], p)
                tl.store(op + i * D + cols + h * BD, value)

    @triton.jit
    def _tp_write_bwd(G, Y, SAVED, DY, DPOST, M, STRIDE: tl.constexpr, D: tl.constexpr,
                      ROWS: tl.constexpr, BD: tl.constexpr):
        """Read the original gradient slices directly, including cat's strided views."""
        rank = tl.program_id(1)
        POST = SAVED + M * 44
        g_ptr = _tp_ptr(G, rank)
        y_ptr = _tp_ptr(Y, rank)
        dy_ptr = DY + rank * M * D
        PARTS: tl.constexpr = (D + BD - 1) // BD
        tl.static_assert(PARTS == 1 or PARTS * BD == D)
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        cols = tl.arange(0, BD)
        live = rows < M
        mask = live[:, None] & (cols[None, :] < D)
        post = ()
        dp = ()
        for i in tl.static_range(4):
            post += (_bf(tl.load(POST + rows * 4 + i, mask=live, other=0.0)),)
            dp += (tl.zeros((ROWS, BD), tl.float32),)
        for h in tl.static_range(PARTS):
            off = rows[:, None] * D + h * BD + cols[None, :]
            y = tl.load(y_ptr + off, mask=mask, other=0.0).to(tl.float32)
            dy = tl.zeros((ROWS, BD), tl.float32)
            next_dp = ()
            for i in tl.static_range(4):
                go = (rows[:, None] * 4 + i) * STRIDE + h * BD + cols[None, :]
                g = tl.load(g_ptr + go, mask=mask, other=0.0).to(tl.float32)
                dy += _bf(g * post[i][:, None])
                next_dp += (dp[i] + _bf(g * y),)
            dp = next_dp
            tl.store(dy_ptr + off, dy, mask=mask)
        for i in tl.static_range(4):
            tl.store(DPOST + (rank * M + rows) * 4 + i, _bf(tl.sum(dp[i], axis=1)), mask=live)

    @triton.jit
    def _tp_mix_bwd(X, DU, G, RES, DX, DMAPS, M, STRIDE: tl.constexpr,
                    D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr, PACK: tl.constexpr):
        """Differentiate both four-stream einsums together after the sublayer backward."""
        rank = tl.program_id(1)
        x_ptr = _tp_ptr(X, rank)
        dx_ptr = DX + rank * M * 4 * D
        # Lay out both map gradients consecutively for a single FP32 TP reduction.
        dpre = DMAPS + rank * M * 20
        dres = dpre + M * 4
        g_ptr = _tp_ptr(G, rank)
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        # For widths of 3 * 2^k, accumulate three equal pieces before each
        # warp reduction, avoiding 25% padding on the long-lived registers.
        PARTS: tl.constexpr = (D + BD - 1) // BD
        tl.static_assert(PARTS == 1 or PARTS * BD == D)
        cols = tl.arange(0, BD)
        live = rows < M
        mask = live[:, None] & (cols[None, :] < D)
        du_ptr = _tp_ptr(DU, rank)
        du = ()
        gs = ()
        for h in tl.static_range(PARTS):
            off = rows[:, None] * D + h * BD + cols[None, :]
            du += (tl.load(du_ptr + off, mask=mask, other=0.0).to(tl.float32),)
            for i in tl.static_range(4):
                go = (rows[:, None] * 4 + i) * STRIDE + h * BD + cols[None, :]
                gs += (tl.load(g_ptr + go, mask=mask, other=0.0).to(tl.float32),)
        # In a single warp keep the three complete channel tiles in BF16
        # until their dots. Issue all stream reads before the first reduction.
        x_tiles = ()
        if PACK:
            for j in tl.static_range(4):
                off = (rows[:, None] * 4 + j) * D + cols[None, :]
                for h in tl.static_range(PARTS):
                    x_tiles += (tl.load(x_ptr + off + h * BD, mask=mask, other=0.0),)
        dp_all = ()
        dr_all = ()
        for j in tl.static_range(4):
            off = (rows[:, None] * 4 + j) * D + cols[None, :]
            x = ()
            dp = tl.zeros((ROWS, BD), tl.float32)
            dx = ()
            for h in tl.static_range(PARTS):
                if PACK:
                    v = x_tiles[j * PARTS + h].to(tl.float32)
                else:
                    v = tl.load(x_ptr + off + h * BD, mask=mask, other=0.0).to(tl.float32)
                x += (v,)
                dp += du[h] * v
                dx += (tl.zeros((ROWS, BD), tl.float32),)
            if PACK:
                dp_all += (tl.sum(dp, axis=1),)
            else:
                tl.store(dpre + rows * 4 + j, _bf(tl.sum(dp, axis=1)), mask=live)
            for i in tl.static_range(4):
                rij = _bf(tl.load(RES + rows * 16 + i * 4 + j, mask=live, other=0.0))
                dr = tl.zeros((ROWS, BD), tl.float32)
                next_dx = ()
                for h in tl.static_range(PARTS):
                    g = gs[h * 4 + i]
                    next_dx += (dx[h] + rij[:, None] * g,)
                    dr += g * x[h]
                dx = next_dx
                if PACK:
                    dr_all += (tl.sum(dr, axis=1),)
                else:
                    tl.store(dres + rows * 16 + i * 4 + j, _bf(tl.sum(dr, axis=1)), mask=live)
            # The pre map starts immediately after the 4x4 residual maps.
            pre = _bf(tl.load(RES + (M * 16 + rows * 4 + j), mask=live, other=0.0))
            for h in tl.static_range(PARTS):
                if PACK:
                    value = _mix_packed(dx[h].to(tl.bfloat16), du[h].to(tl.bfloat16), pre[:, None])
                else:
                    value = _bf(dx[h]) + _bf(pre[:, None] * du[h])
                tl.store(dx_ptr + off + h * BD, value, mask=mask, eviction_policy="evict_last")
        if PACK:
            # The stream loop produces columns. Collect four at a time to
            # write each row contiguously, retaining the BF16 rounding point.
            lanes = tl.arange(0, 4)
            dp4 = tl.join(tl.join(dp_all[0], dp_all[2]), tl.join(dp_all[1], dp_all[3]))
            tl.store(dpre + rows[:, None] * 4 + lanes[None, :],
                     _bf(tl.reshape(dp4, (ROWS, 4))), live[:, None])
            for i in tl.static_range(4):
                dr4 = tl.join(tl.join(dr_all[i], dr_all[8 + i]), tl.join(dr_all[4 + i], dr_all[12 + i]))
                tl.store(dres + rows[:, None] * 16 + i * 4 + lanes[None, :],
                         _bf(tl.reshape(dr4, (ROWS, 4))), live[:, None])

    @triton.jit
    def _tp_proj_bwd(X, P, DX, DP, TEMP_SIZE, M, K: tl.constexpr, BM: tl.constexpr,
                     BK: tl.constexpr, CHUNK: tl.constexpr):
        GRAD = (DP + (TEMP_SIZE - 12 * M)).to(tl.pointer_type(tl.bfloat16))
        # Revisit the newest mix gradients first. For a ragged column tile
        # keep the generic masked projection, including its partial layout.
        rank = len(X) - 1 - tl.program_id(2)
        xp = _tp_ptr(X, rank)
        wp = _tp_ptr(P, rank)
        dxp = DX + rank * M * K
        if K % BK:
            _mhc_bwd_k3_dx_add_dproj_kernel(
                xp, GRAD, wp, DP + TEMP_SIZE, dxp, DP + rank * tl.num_programs(1) * K * 24,
                M, K, 24, BM, BK, 32, CHUNK, PARTIALS=True,
            )
            return

        # Full columns use 32-bit element offsets, bounded by _can_fuse.
        # Visit chunks in reverse but preserve the order of accumulation
        # within each chunk and the final reduction across chunks.
        chunk = tl.num_programs(1) - 1 - tl.program_id(1)
        cols = tl.program_id(0) * BK + tl.arange(0, BK)
        c = tl.arange(0, 32)
        woff = cols[:, None] * 24 + c[None, :]
        w = tl.load(wp + woff, c[None, :] < 24, 0.).to(tl.bfloat16)
        dp = tl.zeros((BK, 32), tl.float32)
        for j in range(CHUNK):
            rows = (chunk * CHUNK + j) * BM + tl.arange(0, BM)
            off = rows[:, None] * K + cols[None, :]
            live = rows < M
            # Issue the direct gradient read and RMS coefficient before
            # starting either tensor-core product.
            cur = tl.load(dxp + off, live[:, None], 0.)
            coeff = tl.load(DP + TEMP_SIZE + rows, live, 0.)
            dl = tl.load(GRAD + rows[:, None] * 24 + c[None, :], live[:, None] & (c[None, :] < 24), 0.)
            x = tl.load(xp + off, live[:, None], 0., eviction_policy="evict_first")
            dp += tl.dot(tl.trans(x), dl)
            g = tl.dot(dl, tl.trans(w))
            out = cur.to(tl.float32) + g - x.to(tl.float32) * coeff[:, None]
            tl.store(dxp + off, out, live[:, None])
        part = (rank * tl.num_programs(1) + chunk) * K * 24
        tl.store(DP + part + woff, dp, c[None, :] < 24)

    @triton.jit
    def _tp_finish_grads(DP, PROJ, BIAS, GATES, TEMP_SIZE, M, BLOCKS,
                         K: tl.constexpr, CHUNKS: tl.constexpr,
                         WIDTH: tl.constexpr, ROWS: tl.constexpr):
        """One reduction launch for projection, bias, and gate partials."""
        pid = tl.program_id(0)
        if pid < 27:
            db = DP + TEMP_SIZE + M
            dg = db + BLOCKS * 24
            i = tl.arange(0, ROWS)
            if pid < 24:
                x = tl.load(db + i * 24 + pid, mask=i < BLOCKS, other=0.0)
                tl.store(BIAS + pid, tl.sum(x, axis=0))
            else:
                x = tl.load(dg + i * 3 + pid - 24, mask=i < BLOCKS, other=0.0)
                tl.store(GATES + pid - 24, tl.sum(x, axis=0))
        else:
            # Every valid K is a multiple of 16. Each block reduces a full
            # strip of columns belonging to a single rank.
            tl.static_assert((K * 24) % WIDTH == 0)
            per_rank: tl.constexpr = K * 24 // WIDTH
            rank = (pid - 27) // per_rank
            cols = (pid - 27) % per_rank * WIDTH + tl.arange(0, WIDTH)
            # Sum four interleaved groups in registers. This reproduces the
            # FP32 reduction order of four warps without a shared-memory exchange.
            base = DP + rank * CHUNKS * K * 24 + cols
            groups = ()
            for j in tl.static_range(4):
                part = tl.zeros((WIDTH,), tl.float32)
                for chunk in tl.static_range(j, CHUNKS, 4):
                    part += tl.load(base + chunk * K * 24)
                groups += (part,)
            total = (groups[0] + groups[2]) + (groups[1] + groups[3])
            # The local projection weights were cast to BF16 before matmul.
            tl.store(PROJ + rank * K * 24 + cols, _bf(total))


class _TPLaunch:
    """One device-specific launch configuration for a fixed tuple signature."""

    def __init__(self, kernel, grid, sizes, warps):
        self.kernel, self.grid = kernel, grid
        self.sizes, self.warps = sizes, warps
        self.runner = None

    def __call__(self, *tensors):
        if torch.compiler.is_compiling():
            self.kernel[self.grid](*tensors, *self.sizes, num_warps=self.warps, num_stages=3)
            return

        # Save only launch metadata. Resolve addresses after every autograd
        # unpack, keeping the owners alive until submission on the live stream.
        pointers = []
        alignment = 0
        for arg in tensors:
            if isinstance(arg, tuple):
                group = []
                for t in arg:
                    ptr = t.data_ptr()
                    alignment |= ptr
                    group.append(ptr)
                pointers.append(tuple(group))
            else:
                ptr = arg.data_ptr()
                alignment |= ptr
                pointers.append(ptr)

        if self.runner is not None and alignment % 16 == 0:
            self.runner(*pointers, *self.sizes)
        else:
            compiled = self.kernel[self.grid](*tensors, *self.sizes, num_warps=self.warps, num_stages=3)
            if compiled is not None and alignment % 16 == 0:
                first = tensors[0]
                t = first[0] if isinstance(first, tuple) else first
                self.runner = compiled_triton_runner(compiled, self.grid, t.device.index)


# Include the device in every key. All tensor dtypes are fixed by _can_fuse.
@lru_cache(maxsize=32)
def _read_plan(device, m, d, tp, iterations, eps):
    k = 4 * d
    blocks = triton.cdiv(m, 4)
    project = _TPLaunch(_tp_project, (triton.cdiv(m, 128), tp, 1), (m, k, 128, 64), 8)
    gate_rows = 16 if m >= 4096 else 4
    gate = _TPLaunch(_tp_gate_fwd, (triton.cdiv(m, gate_rows), 1, 1),
                     (m, eps, iterations, k * tp, tp, gate_rows), 1)
    read = _TPLaunch(_tp_read, (blocks, triton.cdiv(d, 128), tp), (m, d, 4, 128), 4)
    return project, gate, read


@lru_cache(maxsize=32)
def _write_plan(device, m, d, tp):
    tile = 128
    if d % (3 * tile) == 0 and torch.cuda.get_device_capability(device)[0] >= 9:
        return _TPLaunch(_tp_write_group, (m, d // (3 * tile), tp), (d, tile), 1)
    return _TPLaunch(_tp_write, (triton.cdiv(m, 4), triton.cdiv(d, 128), tp), (m, d, 4, 128), 4)


@lru_cache(maxsize=64)
def _map_backward(kernel, device, m, d, tp, stride):
    tile = _backward_tile(d)
    sizes = (m, stride, d, 1, tile)
    if kernel is _tp_mix_bwd:
        packed = d == 3 * tile and 64 <= tile <= 128 and torch.cuda.get_device_capability(device)[0] >= 9
        sizes += (packed,)
    return _TPLaunch(kernel, (m, tp, 1), sizes, 1 if d <= 512 else 4)


@lru_cache(maxsize=32)
def _backward_plan(device, m, d, tp, iterations, has_post, extra_res):
    k = 4 * d
    blocks, chunks = triton.cdiv(m, 4), triton.cdiv(m, 512)
    proj_size = tp * chunks * k * 24
    # Two 4x4 FP32 maps per iteration, four rows per warp. Bound the
    # register history to 96 floats per lane.
    unroll = iterations if iterations <= 24 else 0
    scratch = 0 if unroll else iterations * 32
    # Projection partials overwrite the maps and Sinkhorn scratch once
    # gating has consumed them. Reserve 12 FP32 slots per token for
    # BF16 projection derivatives before the coeff, db and dg suffix.
    temp_size = max((tp * 20 + scratch) * m, proj_size) + 12 * m
    work_size = temp_size + m + blocks * 27
    gate = _TPLaunch(_tp_gate_bwd, (blocks, 1, 1),
                     (temp_size, m, iterations, 1.0 / (k * tp), tp, 4, has_post, extra_res, unroll), 1)
    project = _TPLaunch(_tp_proj_bwd, (triton.cdiv(k, 64), chunks, tp), (temp_size, m, k, 64, 64, 8), 4)
    finish = None
    if chunks <= 32:
        # Keep short reductions at 128 columns to preserve the layout of
        # the bias and gate sums. Widen only full tiles with enough blocks
        # across the TP ranks to keep the GPU occupied.
        width = 512 if chunks > 4 and k % 64 == 0 and tp * k * 24 >= 128 * 512 else 128
        finish = _TPLaunch(_tp_finish_grads, (27 + tp * k * 24 // width, 1, 1),
                           (temp_size, m, blocks, k, chunks, width, triton.next_power_of_2(blocks)), 4)
    return work_size, gate, project, finish, (blocks, chunks, proj_size, temp_size)


def _backward_tile(d):
    tile = triton.next_power_of_2(d)
    return tile // 4 if d * 4 == tile * 3 and d >= 96 else tile


class _TPPlan:
    """Fixed allocation shapes and launches. Tensor owners stay local to each step."""

    def __init__(self, device, shape, tp, iterations, eps):
        b, t, _, d = shape
        m = b * t
        self.device, self.tp, self.m, self.d = device, tp, m, d
        self.iterations = iterations
        self.activation = (b, t, d)
        self.projection = (tp, 4 * d, 24)
        self.summary = (tp, m, 13)
        self.saved = (m * 49,)
        # The same four post weights apply to every TP rank.
        self.post_stride = (0, t * 4, 4, 1)
        self.post_offset = 44 * m
        self.res = (b, t, 4, 4)
        self.dpost = (tp, b, t, 4)
        self.dy = (tp, b, t, d)
        self.dx = (tp, b, t, 4, d)
        self.read_ops = _read_plan(device, m, d, tp, iterations, eps)
        self.write = _write_plan(device, m, d, tp)
        self.backward = _backward_plan(device, m, d, tp, iterations, True, False)

        # The common gradients are dense or views from a concatenation
        # over all ranks. Cache only their layout and launch metadata.
        self.grad_layouts = {}
        for stride in (d, d * tp):
            layout = (t * 4 * stride, 4 * stride, stride, 1)
            self.grad_layouts[(layout,) * tp] = {
                kernel: _map_backward(kernel, device, m, d, tp, stride)
                for kernel in (_tp_write_bwd, _tp_mix_bwd)
            }

    def map_grads(self, kernel, grads):
        # Upstream layouts can change even across retained backwards.
        strides = tuple(map(torch.Tensor.stride, grads))
        ops = self.grad_layouts.get(strides)
        if ops is not None:
            return grads, ops[kernel]

        stride = strides[0][2]
        layout = (self.activation[1] * 4 * stride, 4 * stride, stride, 1)
        if self.m * 4 * stride >= 2**31 or strides != (layout,) * self.tp:
            grads = tuple(map(torch.Tensor.contiguous, grads))
            stride = self.d
        op = _map_backward(kernel, self.device, self.m, self.d, self.tp, stride)
        return grads, op


_plan = lru_cache(maxsize=32)(_TPPlan)


def _contiguous(tensors):
    # Saved hooks may change strides. Keep the original tuple in the common case.
    if all(map(torch.Tensor.is_contiguous, tensors)):
        return tensors
    return tuple(map(torch.Tensor.contiguous, tensors))


class _TPWrite(torch.autograd.Function):
    """Paired write. Its private stream edges defer the mix derivative to _TPRead."""

    @staticmethod
    def forward(ctx, plan, post, saved, *args):
        ctx.plan = plan
        xs, ys = args[:plan.tp], args[plan.tp:]
        out = tuple(map(torch.empty_like, xs))
        # Both write kernels address the shared post weights from the
        # same saved buffer as the residual map. The broadcast post input
        # carries a separate gradient for each rank back to _TPRead.
        op = plan.write
        if not torch.compiler.is_compiling() and op.runner is not None:
            xptr = tuple(map(torch.Tensor.data_ptr, xs))
            yptr = tuple(map(torch.Tensor.data_ptr, ys))
            sp = saved.data_ptr()
            aligned = (reduce(or_, xptr + yptr, sp) & 15) == 0
        else:
            aligned = False
        if aligned:
            op.runner(xptr, sp, yptr, tuple(map(torch.Tensor.data_ptr, out)), *op.sizes)
        else:
            op(xs, saved, ys, out)
        ctx.save_for_backward(saved, *ys)
        return out

    @staticmethod
    def backward(ctx, *grads):
        tensors = _contiguous(ctx.saved_tensors)
        saved, ys = tensors[0], tensors[1:]
        plan = ctx.plan
        gs, write_bwd = plan.map_grads(_tp_write_bwd, grads)
        dy = ys[0].new_empty(plan.dy)
        dp = saved.new_empty(plan.dpost)
        if not torch.compiler.is_compiling() and write_bwd.runner is not None:
            gptr = tuple(map(torch.Tensor.data_ptr, gs))
            yptr = tuple(map(torch.Tensor.data_ptr, ys))
            sp = saved.data_ptr()
            aligned = (reduce(or_, gptr + yptr, sp) & 15) == 0
        else:
            aligned = False
        if aligned:
            write_bwd.runner(gptr, yptr, sp, dy.data_ptr(), dp.data_ptr(), *write_bwd.sizes)
        else:
            write_bwd(gs, ys, saved, dy, dp)
        return None, dp, None, *gs, *dy.unbind()


class _TPRead(torch.autograd.Function):
    """Use a single shared coefficient map, with independent sublayer graphs."""

    @staticmethod
    def forward(ctx, plan, bias, gates, *args):
        ctx.plan = plan
        xs, ps = args[:plan.tp], args[plan.tp:]
        summary = bias.new_empty(plan.summary)
        project, gate, read = plan.read_ops
        # Keep independent storage for activations passed to arbitrary sublayers.
        saved = bias.new_empty(plan.saved)
        us = tuple(x.new_empty(plan.activation) for x in xs)
        # Resolve and check the shard addresses once for this sequence.
        # The summary, maps and activations are all fresh allocations.
        if (not torch.compiler.is_compiling() and project.runner is not None and gate.runner is not None
                and read.runner is not None):
            xptr = tuple(map(torch.Tensor.data_ptr, xs))
            pptr = tuple(map(torch.Tensor.data_ptr, ps))
            bp, gp = bias.data_ptr(), gates.data_ptr()
            aligned = (reduce(or_, xptr + pptr, bp | gp) & 15) == 0
        else:
            aligned = False
        if aligned:
            sm, sp = summary.data_ptr(), saved.data_ptr()
            project.runner(xptr, pptr, sm, *project.sizes)
            gate.runner(sm, sp, bp, gp, *gate.sizes)
            read.runner(xptr, sp, tuple(map(torch.Tensor.data_ptr, us)), *read.sizes)
        else:
            project(xs, ps, summary)
            gate(summary, saved, bias, gates)
            read(xs, saved, us)
        ctx.save_for_backward(bias, gates, saved, *args)
        ctx.set_materialize_grads(False)
        # A broadcast view lets the write pass return a separate post gradient
        # per rank. The backward gate kernel reduces it alongside the other maps.
        post = saved.as_strided(plan.dpost, plan.post_stride, plan.post_offset)
        return post, saved, *us, *xs

    @staticmethod
    def backward(ctx, dpost, dres_extra, *grads):
        tensors = _contiguous(ctx.saved_tensors)
        bias, gates, saved = tensors[:3]
        plan = ctx.plan
        tp = plan.tp
        xs, ps = tensors[3:3 + tp], tensors[3 + tp:]
        # A sublayer may ignore its input, or a caller may use only some outputs.
        du = grads[:tp]
        if any(g is None for g in du):
            du = tuple(g if g is not None else xs[0].new_zeros(plan.activation) for g in du)
        du = _contiguous(du)
        gs = grads[tp:]
        if any(g is None for g in gs):
            gs = tuple(g if g is not None else torch.zeros_like(x) for g, x in zip(gs, xs))
        gs, mix = plan.map_grads(_tp_mix_bwd, gs)
        dx = xs[0].new_empty(plan.dx)
        ops = plan.backward
        if dpost is None or dres_extra is not None:
            ops = _backward_plan(plan.device, plan.m, plan.d, tp, plan.iterations,
                                 dpost is not None, dres_extra is not None)
        work_size, gate, project, finish, layout = ops
        work = bias.new_empty(work_size)
        # A saved-tensor hook can relocate even the original inputs. Resolve
        # their addresses again after unpacking and reuse them only within
        # this backward call, across mix, gating and projection.
        grad_post = dpost.contiguous() if dpost is not None else saved
        grad_res = dres_extra.contiguous() if dres_extra is not None else saved
        if (not torch.compiler.is_compiling() and mix.runner is not None and gate.runner is not None
                and project.runner is not None):
            xptr = tuple(map(torch.Tensor.data_ptr, xs))
            pptr = tuple(map(torch.Tensor.data_ptr, ps))
            uptr = tuple(map(torch.Tensor.data_ptr, du))
            gptr = tuple(map(torch.Tensor.data_ptr, gs))
            sp, bp, gp = saved.data_ptr(), bias.data_ptr(), gates.data_ptr()
            dp, dr = grad_post.data_ptr(), grad_res.data_ptr()
            aligned = (reduce(or_, xptr + pptr + uptr + gptr, sp | bp | gp | dp | dr) & 15) == 0
        else:
            aligned = False
        if aligned:
            xp, wp = dx.data_ptr(), work.data_ptr()
            mix.runner(xptr, uptr, gptr, sp, xp, wp, *mix.sizes)
            gate.runner(sp, bp, gp, wp, dp, dr, *gate.sizes)
            project.runner(xptr, pptr, xp, wp, *project.sizes)
        else:
            mix(xs, du, gs, saved, dx, work)
            gate(saved, bias, gates, work, grad_post, grad_res)
            project(xs, ps, dx, work)
        if finish is not None:
            grad_p = bias.new_empty(plan.projection)
            grad_b = torch.empty_like(bias)
            grad_g = torch.empty_like(gates)
            # Work and all three parameter gradients are freshly allocated.
            if not torch.compiler.is_compiling() and finish.runner is not None:
                finish.runner(work.data_ptr(), grad_p.data_ptr(), grad_b.data_ptr(), grad_g.data_ptr(),
                              *finish.sizes)
            else:
                finish(work, grad_p, grad_b, grad_g)
        else:
            m, k = plan.m, 4 * plan.d
            blocks, chunks, proj_size, temp_size = layout
            dproj = work[:proj_size].view(tp, chunks, k, 24)
            db, dg = work[temp_size + m:].split((blocks * 24, blocks * 3))
            grad_p = dproj.sum(1).to(torch.bfloat16).float()
            grad_b = db.view(blocks, 24).sum(0)
            grad_g = dg.view(blocks, 3).sum(0)
        return None, grad_b, grad_g, *dx.unbind(), *grad_p.unbind()


def _can_fuse(xs, ps, bias, gates, iterations):
    x = xs[0]
    b, t, n, d = x.shape
    device = x.device
    return (
        HAS_TRITON and x.is_cuda and x.dtype == torch.bfloat16 and n == 4
        and (not torch.is_autocast_enabled() or torch.get_autocast_dtype("cuda") == torch.bfloat16)
        and 0 < b * t <= 65535 * 512 and 0 < d <= 1024 and d % 4 == 0 and len(xs) <= 8
        and x.numel() * len(xs) < 2**31 and iterations >= 1
        and b * t * (20 * len(xs) + 24) < 2**31
        and device.index == torch.cuda.current_device()
        and bias.shape == (24,) and gates.shape == (3,)
        and bias.dtype == gates.dtype == torch.float32
        and bias.device == gates.device == device
        and all(map(torch.Tensor.is_contiguous, (*xs, *ps, bias, gates)))
        and all(s.device == p.device == device and p.shape == (4 * d, 24)
                and p.dtype == torch.float32 for s, p in zip(xs, ps))
    )


def _tp_step(xs, fns, ps, bias, gates, iterations, eps, fused):
    plan = _plan(bias.device, xs[0].shape, len(xs), iterations, float(eps))
    post, saved, *edges = _TPRead.apply(plan, bias, gates, *xs, *ps)
    ys = [fn(u) for fn, u in zip(fns, edges)]
    if all(y.shape == plan.activation and y.device == plan.device and y.dtype == torch.bfloat16 for y in ys):
        return list(_TPWrite.apply(plan, post, saved, *edges[plan.tp:], *map(torch.Tensor.contiguous, ys)))
    # Other output dtypes use the ordinary write. Its slice gradient
    # puts dres at the front of the buffer consumed by gate backward.
    res = saved[:plan.m * 16].view(plan.res)
    return [mhc_mix_write((x, res), y, p, fused=fused) for x, y, p in zip(xs, ys, post.unbind())]


def tphc_sharded_step(
    streams_shards: list[torch.Tensor],
    sublayer_shard_fns,
    proj_shards: list[torch.Tensor],
    bias: torch.Tensor,
    gates: torch.Tensor,
    *,
    iterations: int = 20,
    eps: float = 1e-6,
    fused: bool | None = None,
) -> tuple[list[torch.Tensor], dict[str, int | float]]:
    """Simulate TP-sharded Hyper-Connection step across `tp_size = len(streams_shards)` shards.

    The byte counts compare collective payload sizes, excluding transport
    overhead and the number of transfers required by the collective algorithm.
    """
    tp_size = len(streams_shards)
    if not tp_size or len(proj_shards) != tp_size or len(sublayer_shard_fns) != tp_size:
        raise ValueError("expected one projection and sublayer per non-empty stream shard")
    shape, dtype = streams_shards[0].shape, streams_shards[0].dtype
    b, t, n, d_local = shape
    if not d_local or any(s.shape != shape or s.dtype != dtype for s in streams_shards):
        raise ValueError("TPHC requires equal-sized stream shards of the same dtype")
    d_full = tp_size * d_local
    c = 2 * n + n * n

    # Compare FP32 summary and full-stream collective payloads.
    tphc_reduce_bytes = b * t * (1 + c) * 4
    naive_allgather_bytes = b * t * n * d_full * streams_shards[0].element_size()
    comm_stats = {
        "tp_size": tp_size,
        "tphc_allreduce_bytes": tphc_reduce_bytes,
        "naive_allgather_bytes": naive_allgather_bytes,
        "comm_reduction_ratio": round(naive_allgather_bytes / max(tphc_reduce_bytes, 1), 2),
    }

    if (
        fused is not False and type(eps) in (float, int) and type(iterations) is int
        and _can_fuse(streams_shards, proj_shards, bias, gates, iterations)
    ):
        next_shards = _tp_step(streams_shards, sublayer_shard_fns, proj_shards, bias,
                               gates, iterations, eps, fused)
        return next_shards, comm_stats

    # 1. Per-shard local sum-of-squares and local projection partial sums (no full-stream all-gather!)
    local_ss = [s.float().pow(2).sum(dim=(-2, -1)) for s in streams_shards]  # each [B, T]
    local_raw = [
        (s.reshape(b, t, n * d_local) @ p.to(s.dtype)).float()
        for s, p in zip(streams_shards, proj_shards)
    ]  # each [B, T, C]

    # 2. Tiny all-reduce across TP shards on [B, T, 1 + C] FP32
    total_ss = sum(local_ss)
    total_raw = sum(local_raw)
    rstd = torch.rsqrt(total_ss / (n * d_full) + eps)  # [B, T]
    logits = total_raw * rstd.unsqueeze(-1)  # [B, T, C]

    pre_l, post_l, res_l = logits.split((n, n, n * n), dim=-1)
    b_pre, b_post, b_res = bias.float().split((n, n, n * n), dim=-1)
    g = gates.float()
    h_pre = torch.sigmoid(g[0] * pre_l + b_pre)
    h_post = 2.0 * torch.sigmoid(g[1] * post_l + b_post)
    h_res = sinkhorn_knopp((g[2] * res_l + b_res).unflatten(-1, (n, n)), iterations, fused=fused)

    # 3. Local per-shard combine -> sharded sublayer -> local fused mix+write (reusing mhc_mix_write!)
    next_shards = []
    for s_shard, fn in zip(streams_shards, sublayer_shard_fns):
        u_shard = torch.einsum("btj,btjd->btd", h_pre.to(s_shard.dtype), s_shard)
        y_shard = fn(u_shard)
        next_shards.append(mhc_mix_write((s_shard, h_res), y_shard, h_post, fused=fused))

    return next_shards, comm_stats


__all__ = ["tphc_sharded_step"]

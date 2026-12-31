"""Triton forward, backward, and cross-read reduction kernels for multi-query depth attention.

Includes:
- Channel-grouped single-warp forward and backward kernels (`_grouped_fwd`,
  `_grouped_shared_bwd`, `_grouped_bwd`).
- Full-width single-CTA forward and normalized-value backward kernels
  (`_mq_attnres_full_fwd_kernel`, `_mq_dlogits_kernel`, `_mq_norm_bwd`).
- General tiled multi-query forward and backward kernels (`_mq_attnres_logits_fwd_kernel`,
  `_mq_attnres_mix_fwd_kernel`, `_mq_attnres_bwd_pass1_kernel`,
  `_mq_attnres_dsrc_kernel`, `_mq_attnres_dq_kernel`).
- Deferred-adjoint expansion and multi-read BF16 gradient reduction kernels
  (`_expand_factors`, `_sum_source_grads`).
"""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    from flash_residuals.ops.common._primitives import _ptr_tensor

    # Bound launch argument count for unusually deep source lists.
    _DIRECT_LIMIT = tl.constexpr(16)

    @triton.jit
    def _store_source_ptrs(PTRS, TABLE, COUNT: tl.constexpr):
        for i in tl.static_range(COUNT):
            tl.store(TABLE + i, PTRS[i].to(tl.int64))

    def _source_args(tensors):
        if len(tensors) <= _DIRECT_LIMIT.value:
            return tuple(tensors)
        # For deep histories the asynchronous host copy costs less in
        # eager mode than passing all the pointers to another kernel.
        if not torch.cuda.is_current_stream_capturing():
            return _ptr_tensor(tensors, tensors[0].device)
        # Build the table on the current device stream. Pinned host
        # allocations and copies cannot be relied on in a captured graph.
        table = torch.empty(len(tensors), device=tensors[0].device, dtype=torch.int64)
        for start in range(0, len(tensors), 64):
            chunk = tuple(tensors[start : start + 64])
            _store_source_ptrs[(1,)](chunk, table[start:], len(chunk), num_warps=1)
        return table

    @triton.jit
    def _source_ptr(PTRS, s, S: tl.constexpr):
        if S <= _DIRECT_LIMIT:
            # All threads in the program select the same kernel argument.
            ptr = PTRS[0]
            for i in tl.static_range(1, S):
                ptr = tl.where(s == i, PTRS[i], ptr)
            return ptr
        else:
            return tl.load(PTRS + s).to(tl.pointer_type(tl.bfloat16))

    @triton.jit
    def _save_coeffs(PTR, vals, S: tl.constexpr):
        """Use adjacent lanes to coalesce pairs of scalar weights or inverse RMS values."""
        for i in tl.static_range(0, S - 1, 2):
            pair = tl.where(tl.arange(0, 2) == 0, vals[i], vals[i + 1])
            tl.store(PTR + i + tl.arange(0, 2), pair)
        if S % 2:
            tl.store(PTR + (S - 1), vals[S - 1])

    @triton.jit
    def _reduce_queries(dots, LEVELS: tl.constexpr):
        """Reduce dot products across the warp, leaving query j in lanes j mod 2**LEVELS."""
        lanes = tl.arange(0, 32)
        # Each exchange halves the number of partials kept by each lane.
        # Neighboring lanes keep opposite projections and swap the others.
        for level in tl.static_range(LEVELS):
            reduced = ()
            even = (lanes & (1 << level)) == 0
            for k in tl.static_range(1 << (LEVELS - level - 1)):
                a = dots[2 * k]
                b = dots[2 * k + 1]
                keep = tl.where(even, a, b)
                send = tl.where(even, b, a)
                reduced += (keep + tl.gather(send, lanes ^ (1 << level), 0),)
            dots = reduced
        # Lanes for the same query now sum their independent chunks.
        merged = dots[0]
        for level in tl.static_range(LEVELS, 5):
            merged += tl.gather(merged, lanes ^ (1 << level), 0)
        return merged

    @triton.jit
    def _add2(a, b, x, y):
        return a + x, b + y

    @triton.jit
    def _add3(a, b, c, x, y, z):
        return a + x, b + y, c + z

    @triton.jit
    def _add4(a, b, c, d, x, y, z, t):
        return a + x, b + y, c + z, d + t

    @triton.jit
    def _add6(a0, a1, a2, a3, a4, a5, b0, b1, b2, b3, b4, b5):
        return a0 + b0, a1 + b1, a2 + b2, a3 + b3, a4 + b4, a5 + b5

    @triton.jit
    def _grouped_fwd(
        SRC, QUERIES, OUT, RSTD, WEIGHTS, RAW_DOTS, N, EPS,
        S: tl.constexpr, Q: tl.constexpr, G: tl.constexpr, DG: tl.constexpr, BD: tl.constexpr,
    ):
        """One warp per token and group. Vectorize the softmax for long query lists."""
        row = tl.program_id(0)
        # Avoid padding when the channels split evenly into three power-of-two stripes.
        T: tl.constexpr = 3 if DG * 4 == BD * 3 else 1
        C: tl.constexpr = DG // 3 if T == 3 else BD
        d = tl.arange(0, C)
        mask = d < DG
        off = row * DG + d
        values = ()
        inv = ()
        for i in tl.static_range(S):
            sq = tl.full((C,), 0., tl.float32)
            for t in tl.static_range(T):
                v = tl.load(SRC[i] + off + t * C, mask, 0.).to(tl.float32)
                values += (v,)
                sq += v * v
            inv += (tl.rsqrt(tl.sum(sq, 0) * (1.0 / DG) + EPS),)
        _save_coeffs(RSTD + row * S, inv, S)

        # Reduce the projections together when each lane gets one or more
        # elements. Keeping every query live is costly on 512-wide tiles.
        PARALLEL: tl.constexpr = Q >= 4 and (C >= 32 and C <= 256)
        STEP: tl.constexpr = Q if PARALLEL else 1
        LEVELS: tl.constexpr = 3 if Q > 4 else 2
        lanes = tl.arange(0, 32)
        for j0 in tl.static_range(0, Q, STEP):
            queries = ()
            for j in tl.static_range(STEP):
                for t in tl.static_range(T):
                    qoff = ((j0 + j) * G + row % G) * DG + d + t * C
                    queries += (tl.load(QUERIES + qoff, mask, 0.),)

            scores = ()
            for i in tl.static_range(S):
                dots = ()
                for j in tl.static_range(STEP):
                    # Combine both FP32 channels in each pair with the same
                    # accumulator to reduce the number of final additions.
                    if PARALLEL and (Q > 4 and C >= 64):
                        dot = tl.full((C // 2,), 0., tl.float32)
                        for t in tl.static_range(T):
                            a, b = tl.split(tl.reshape(queries[j * T + t], (C // 2, 2)))
                            x, y = tl.split(tl.reshape(values[i * T + t], (C // 2, 2)))
                            dot += a * x
                            dot += b * y
                        dots += (tl.sum(tl.reshape(dot, (32, C // 64)), 1),)
                    else:
                        dot = tl.full((C,), 0., tl.float32)
                        for t in tl.static_range(T):
                            dot += queries[j * T + t] * values[i * T + t]
                        if PARALLEL:
                            dots += (tl.sum(tl.reshape(dot, (32, C // 32)), 1),)
                        else:
                            dots += (tl.sum(dot, 0),)
                if PARALLEL:
                    for j in tl.static_range(Q, 1 << LEVELS):
                        dots += (tl.full((32,), 0., tl.float32),)
                    projected = _reduce_queries(dots, LEVELS)
                    if RAW_DOTS is not None:
                        # The narrow emitter consumes one source pair per
                        # query lane. The wide merge reads one dot per lane.
                        if Q == 8:
                            idx = (row * Q + lanes) * S + i
                        else:
                            idx = (row * S + i) * Q + lanes
                        tl.store(RAW_DOTS + idx, projected, lanes < Q)
                    scores += (projected * inv[i],)
                else:
                    # A 512-channel group reduces queries individually.
                    # Its paired backward still needs the raw projection
                    # in source-major order for the RMS correction.
                    if RAW_DOTS is not None:
                        tl.store(RAW_DOTS + (row * S + i) * Q + j0, dots[0])
                    scores += (dots[0] * inv[i],)

            peak = scores[0]
            for i in tl.static_range(1, S):
                peak = tl.maximum(peak, scores[i])
            exps = ()
            denom = 0.
            for i in tl.static_range(S):
                e = tl.exp(scores[i] - peak)
                exps += (e,)
                denom += e
            scale = 1.0 / denom
            weights = ()
            for i in tl.static_range(S):
                w = exps[i] * scale
                weights += (w,)
                if PARALLEL:
                    tl.store(WEIGHTS + (row * Q + lanes) * S + i, w, lanes < Q)

            for j in tl.static_range(STEP):
                coeffs = ()
                for i in tl.static_range(S):
                    if PARALLEL:
                        lane = tl.full((1,), j, tl.int32)
                        coeffs += (tl.sum(tl.gather(weights[i], lane, 0), 0),)
                    else:
                        coeffs += (weights[i],)
                if not PARALLEL:
                    _save_coeffs(WEIGHTS + (row * Q + j0) * S, coeffs, S)
                for t in tl.static_range(T):
                    out = tl.full((C,), 0., tl.float32)
                    for i in tl.static_range(S):
                        out += coeffs[i] * values[i * T + t]
                    tl.store(OUT + (j0 + j) * N * DG + off + t * C, out, mask)

    @triton.jit
    def _grouped_shared_bwd(
        SRC, QUERIES, GRAD, RSTD, WEIGHTS, DSRC, DQ, N,
        S: tl.constexpr, Q: tl.constexpr, G: tl.constexpr, DG: tl.constexpr,
        BD: tl.constexpr, PARALLEL: tl.constexpr,
    ):
        """Accumulate query gradients across tokens when all queries receive the same gradient."""
        pid = tl.program_id(0)
        group = pid % G
        col = tl.arange(0, BD)
        TILES: tl.constexpr = DG // BD
        partials = ()
        for j in tl.static_range(Q * TILES):
            partials += (tl.full((BD,), 0., tl.float32),)

        # Keep short query lists in registers across tokens. Larger lists
        # reduce occupancy too much, so load them one query at a time.
        HOIST: tl.constexpr = Q if Q <= 4 else 0
        queries = ()
        for j in tl.static_range(HOIST):
            for t in tl.static_range(TILES):
                queries += (tl.load(QUERIES + (j * G + group) * DG + t * BD + col),)

        # Stride by complete tokens to keep the same group throughout.
        for row in tl.range(pid, N, tl.num_programs(0), num_stages=1):
            off = row * DG + col
            dy = ()
            for t in tl.static_range(TILES):
                dy += (tl.load(GRAD + off + t * BD).to(tl.float32),)

            # Recompute keys after using each raw value in the shared dot product.
            dw = ()
            keys = ()
            dk = ()
            mix = ()
            for i in tl.static_range(S):
                inv = tl.load(RSTD + row * S + i)
                dot = tl.full((BD,), 0., tl.float32)
                for t in tl.static_range(TILES):
                    v = tl.load(SRC[i] + off + t * BD).to(tl.float32)
                    dot += dy[t] * v
                    keys += (v * inv,)
                    dk += (tl.full((BD,), 0., tl.float32),)
                dw += (tl.sum(dot, 0),)
                mix += (0.,)

            if PARALLEL:
                # Compute one softmax Jacobian per lane, sharing dw across queries.
                lanes = tl.arange(0, 8)
                weights = ()
                dot_w = tl.full((8,), 0., tl.float32)
                mix = ()
                for i in tl.static_range(S):
                    w = tl.load(WEIGHTS + (row * Q + lanes) * S + i, lanes < Q, 0.)
                    weights += (w,)
                    dot_w += dw[i] * w
                    mix += (tl.sum(w, 0),)
                dlogits = ()
                for i in tl.static_range(S):
                    dlogits += (weights[i] * (dw[i] - dot_w),)

            next_partials = ()
            for j in tl.static_range(Q):
                dl = ()
                if PARALLEL:
                    # Extract a scalar so each shuffle feeds all channel tiles.
                    lane = tl.full((1,), j, tl.int32)
                    for i in tl.static_range(S):
                        dl += (tl.sum(tl.gather(dlogits[i], lane, axis=0), 0),)
                else:
                    weights = ()
                    dot_w = 0.
                    for i in tl.static_range(S):
                        w = tl.load(WEIGHTS + (row * Q + j) * S + i)
                        weights += (w,)
                        dot_w += dw[i] * w
                    next_mix = ()
                    for i in tl.static_range(S):
                        dl += (weights[i] * (dw[i] - dot_w),)
                        next_mix += (mix[i] + weights[i],)
                    mix = next_mix
                next_dk = ()
                for t in tl.static_range(TILES):
                    if j < HOIST:
                        q = queries[j * TILES + t]
                    else:
                        q = tl.load(QUERIES + (j * G + group) * DG + t * BD + col)
                    dq = partials[j * TILES + t]
                    for i in tl.static_range(S):
                        dq += dl[i] * keys[i * TILES + t]
                        next_dk += (dk[t * S + i] + dl[i] * q,)
                    next_partials += (dq,)
                dk = next_dk
            partials = next_partials

            for i in tl.static_range(S):
                inv = tl.load(RSTD + row * S + i)
                dot = tl.full((BD,), 0., tl.float32)
                for t in tl.static_range(TILES):
                    dot += dk[t * S + i] * keys[i * TILES + t]
                mean = tl.sum(dot, 0) * (1.0 / DG)
                for t in tl.static_range(TILES):
                    dv = inv * (dk[t * S + i] - keys[i * TILES + t] * mean) + mix[i] * dy[t]
                    tl.store(DSRC[i] + off + t * BD, dv)

        for j in tl.static_range(Q):
            out = ((pid // G * Q + j) * G + group) * DG + col
            for t in tl.static_range(TILES):
                tl.store(DQ + out + t * BD, partials[j * TILES + t])

    @triton.jit
    def _grouped_bwd(
        SRC, QUERIES, GRAD, RSTD, WEIGHTS, DSRC, DQ, N,
        S: tl.constexpr, Q: tl.constexpr, G: tl.constexpr, DG: tl.constexpr, BD: tl.constexpr,
        SHARED: tl.constexpr, SHARDS: tl.constexpr,
    ):
        """Fuse the source softmax Jacobian, value gradient and RMSNorm gradient."""
        row = tl.program_id(0)
        d = tl.arange(0, BD)
        mask = d < DG
        off = row * DG + d
        values = ()
        inv = ()
        dk = ()
        mix = ()
        for i in tl.static_range(S):
            values += (tl.load(SRC[i] + off, mask, 0.).to(tl.float32),)
            inv += (tl.load(RSTD + row * S + i),)
            dk += (tl.full((BD,), 0., tl.float32),)
            if SHARED:
                mix += (0.,)
            else:
                mix += (tl.full((BD,), 0., tl.float32),)

        for j in tl.static_range(Q):
            # A reduction over queries propagates the same gradient to every query.
            if not SHARED or j == 0:
                dy = tl.load(GRAD + j * N * DG + off, mask, 0.).to(tl.float32)
                dw = ()
                for i in tl.static_range(S):
                    dw += (tl.sum(dy * values[i], 0),)
            weights = ()
            dot = 0.0
            for i in tl.static_range(S):
                w = tl.load(WEIGHTS + (row * Q + j) * S + i)
                weights += (w,)
                dot += dw[i] * w

            qoff = (j * G + row % G) * DG + d
            query = tl.load(QUERIES + qoff, mask, 0.)
            dq = tl.full((BD,), 0., tl.float32)
            next_dk = ()
            next_mix = ()
            for i in tl.static_range(S):
                dl = weights[i] * (dw[i] - dot)
                dq += dl * (values[i] * inv[i])
                next_dk += (dk[i] + dl * query,)
                if SHARED:
                    next_mix += (mix[i] + weights[i],)
                else:
                    next_mix += (mix[i] + weights[i] * dy,)
            dk = next_dk
            mix = next_mix
            # First reduce over sources locally, then spread token updates across L2.
            shard = (row // G) % SHARDS
            tl.atomic_add(DQ + shard * Q * G * DG + qoff, dq, mask, sem="relaxed")

        for i in tl.static_range(S):
            k = values[i] * inv[i]
            mean = tl.sum(dk[i] * k, 0) * (1.0 / DG)
            direct = mix[i] * dy if SHARED else mix[i]
            dv = inv[i] * (dk[i] - k * mean) + direct
            tl.store(DSRC[i] + off, dv, mask)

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

        src_ptr = _source_ptr(SRC_PTRS, s, S)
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
            src_ptr = _source_ptr(SRC_PTRS, s, S)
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
    def _mq_attnres_full_fwd_kernel(
        SOURCES, QUERIES, WEIGHTS, RSTD, OUT, M, EPS,
        S: tl.constexpr, Q: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
        NORM_VAL: tl.constexpr,
    ):
        """One full-width row per block. Keep source values live through the softmax."""
        row = tl.program_id(0)
        col = tl.arange(0, BD)
        off = row * D + col
        # Accumulate channel tiles before reducing to avoid padding the whole row.
        N: tl.constexpr = (D + BD - 1) // BD

        queries = ()
        for q in tl.static_range(Q):
            for j in tl.static_range(N):
                queries += (tl.load(QUERIES + q * D + j * BD + col, mask=j * BD + col < D, other=0.),)

        # Issue all source loads ahead of the row reductions.
        sources = ()
        for s in tl.static_range(S):
            for j in tl.static_range(N):
                sources += (tl.load(SOURCES[s] + off + j * BD, mask=j * BD + col < D, other=0.),)

        values = ()
        logits = ()
        # Share a cross-warp reduction across up to six statistics. With more
        # queries, keep one source per reduction to limit register pressure.
        BATCH: tl.constexpr = 3 if Q == 1 else 1
        for first in tl.static_range(0, S, BATCH):
            partials = ()
            for s in tl.static_range(first, S if first + BATCH > S else first + BATCH):
                ss = tl.full((BD,), 0., tl.float32)
                for j in tl.static_range(N):
                    x = sources[s * N + j].to(tl.float32)
                    ss += x * x
                partials += (ss,)
                for q in tl.static_range(Q):
                    dot = tl.full((BD,), 0., tl.float32)
                    for j in tl.static_range(N):
                        dot += sources[s * N + j].to(tl.float32) * queries[q * N + j]
                    partials += (dot,)
            if len(partials) == 2:
                stats = tl.reduce(partials, 0, _add2)
            elif len(partials) == 3:
                stats = tl.reduce(partials, 0, _add3)
            elif len(partials) == 4:
                stats = tl.reduce(partials, 0, _add4)
            else:
                stats = tl.reduce(partials, 0, _add6)
            for s in tl.static_range(first, S if first + BATCH > S else first + BATCH):
                r = tl.rsqrt(stats[(s - first) * (Q + 1)] * (1.0 / D) + EPS)
                tl.store(RSTD + s * M + row, r)
                for q in tl.static_range(Q):
                    logits += (stats[(s - first) * (Q + 1) + 1 + q] * r,)
                for j in tl.static_range(N):
                    if NORM_VAL:
                        values += ((sources[s * N + j].to(tl.float32) * r).to(tl.bfloat16),)
                    else:
                        values += (sources[s * N + j],)

        for q in tl.static_range(Q):
            high = logits[q]
            for s in tl.static_range(1, S):
                high = tl.maximum(high, logits[s * Q + q])
            exps = ()
            total = 0.
            for s in tl.static_range(S):
                e = tl.exp(logits[s * Q + q] - high)
                exps += (e,)
                total += e
            weights = ()
            for s in tl.static_range(S):
                w = exps[s] / total
                weights += (w,)
                tl.store(WEIGHTS + (s * M + row) * Q + q, w)
            for j in tl.static_range(N):
                out = tl.full((BD,), 0., tl.float32)
                for s in tl.static_range(S):
                    out += weights[s] * values[s * N + j].to(tl.float32)
                tl.store(OUT + q * M * D + off + j * BD, out, mask=j * BD + col < D)

    @triton.jit
    def _mq_dlogits_kernel(
        SRCS, G_OUT, RSTD, WEIGHTS, DLOGITS, M,
        S: tl.constexpr, Q: tl.constexpr, D: tl.constexpr,
        NORM_VAL: tl.constexpr, SHARED_GRAD: tl.constexpr, BD: tl.constexpr,
    ):
        """Keep upstream gradients live across sources and apply the softmax Jacobian in FP32."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BD)
        mask = cols < D
        off = row * D + cols
        grads = ()
        for q in tl.static_range(1 if SHARED_GRAD else Q):
            grad = tl.load(G_OUT + off + q * tl.cast(M, tl.int64) * D, mask, other=0.0)
            grads += (grad.to(tl.float32),)
        sums = ()
        for q in tl.static_range(Q):
            sums += (tl.full((), 0.0, tl.float32),)

        weights = ()
        dw = ()
        for s in tl.static_range(S):
            v = tl.load(SRCS[s] + off, mask, other=0.0).to(tl.float32)
            if NORM_VAL:
                rstd = tl.load(RSTD + s * M + row)
                v = (v * rstd).to(tl.bfloat16).to(tl.float32)
            if SHARED_GRAD or Q == 1:
                dots = (tl.sum(v * grads[0], axis=0),)
            elif Q == 2:
                dots = tl.reduce((v * grads[0], v * grads[1]), 0, _add2)
            else:
                dots = tl.reduce((v * grads[0], v * grads[1], v * grads[2]), 0, _add3)
            updated = ()
            for q in tl.static_range(Q):
                w = tl.load(WEIGHTS + (s * M + row) * Q + q)
                dot = dots[0] if SHARED_GRAD else dots[q]
                weights += (w,)
                dw += (dot,)
                updated += (sums[q] + w * dot,)
            sums = updated

        for s in tl.static_range(S):
            for q in tl.static_range(Q):
                dl = weights[s * Q + q] * (dw[s * Q + q] - sums[q])
                tl.store(DLOGITS + (s * M + row) * Q + q, dl)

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
        src_ptr = _source_ptr(SRC_PTRS, s, S)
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
    def _mq_attnres_dsrc_kernel(
        SRC_PTRS, G_OUT, Q_PTR, W_PTR, DLOGITS, RSTD, DSRC_PTRS,
        M, S: tl.constexpr, Q: tl.constexpr, G: tl.constexpr, DG: tl.constexpr,
        NORM_VAL: tl.constexpr, SHARED_GRAD: tl.constexpr, BD: tl.constexpr, ALIGNED: tl.constexpr,
    ):
        """Keep the entire group in registers through the RMSNorm backward reduction."""
        # Adjacent CTAs reuse the same incoming gradient across sources.
        tile = tl.program_id(0) + tl.program_id(1).to(tl.int64) * tl.num_programs(0)
        mg = tile // tl.num_programs(1)
        s = tile % tl.num_programs(1)
        g = mg % G
        row = mg // G
        cols = tl.arange(0, BD)
        mask = cols < DG
        off = mg * DG + cols
        src_ptr = _source_ptr(SRC_PTRS, s, S)
        dsrc_ptr = _source_ptr(DSRC_PTRS, s, S)
        if ALIGNED:
            src_ptr = tl.multiple_of(src_ptr, 16)
            dsrc_ptr = tl.multiple_of(dsrc_ptr, 16)
        rstd = tl.load(RSTD + (s * M + row) * G + g)
        k = tl.load(src_ptr + off, mask=mask, other=0.).to(tl.float32) * rstd
        dk = tl.zeros((BD,), tl.float32)
        dmix = tl.zeros((BD,), tl.float32)
        grad_stride = 0 if SHARED_GRAD else tl.cast(M, tl.int64) * G * DG
        for q in tl.static_range(Q):
            idx = ((s * M + row) * Q + q) * G + g
            dl = tl.load(DLOGITS + idx)
            w = tl.load(W_PTR + idx)
            query = tl.load(Q_PTR + (q * G + g) * DG + cols, mask=mask, other=0.)
            grad = tl.load(G_OUT + q * grad_stride + off, mask=mask, other=0.).to(tl.float32)
            dk += dl * query
            dmix += w * grad
        if NORM_VAL:
            dk += dmix
        mean_dk_k = tl.sum(dk * k, axis=0) * (1.0 / DG)
        dv = rstd * (dk - k * mean_dk_k)
        if not NORM_VAL:
            dv += dmix
        tl.store(dsrc_ptr + off, dv.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _mq_attnres_dq_kernel(
        SRC_PTRS, RSTD, DLOGITS, PARTIALS,
        M, S: tl.constexpr, Q: tl.constexpr, G: tl.constexpr, DG: tl.constexpr,
        ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        """Reduce dQ over rows in FP32, sharing each recomputed key across all queries."""
        # Channel tiles can exceed the grid.y limit for many narrow groups.
        tiles_per_group: tl.constexpr = (DG + BD - 1) // BD
        tiles: tl.constexpr = G * tiles_per_group
        tile = tl.program_id(0) % tiles
        block = (tl.program_id(0) // tiles).to(tl.int64)
        s = tl.program_id(1).to(tl.int64)
        g = tile // tiles_per_group
        cols = (tile % tiles_per_group) * BD + tl.arange(0, BD)
        rows = block * ROWS + tl.arange(0, ROWS)
        live = rows < M
        mask = live[:, None] & (cols < DG)[None, :]
        src_ptr = _source_ptr(SRC_PTRS, s, S)
        off = (rows * G + g)[:, None] * DG + cols[None, :]
        v = tl.load(src_ptr + off, mask=mask, other=0.).to(tl.float32)
        rstd = tl.load(RSTD + (s * M + rows) * G + g, mask=live, other=0.)
        k = v * rstd[:, None]
        part = s * (tl.num_programs(0) // tiles) + block
        for q in tl.static_range(Q):
            dl = tl.load(DLOGITS + ((s * M + rows) * Q + q) * G + g, mask=live, other=0.)
            dq = tl.sum(k * dl[:, None], axis=0)
            tl.store(PARTIALS + ((part * Q + q) * G + g) * DG + cols, dq, mask=cols < DG)

    @triton.jit
    def _mq_norm_bwd(
        SRC, GRAD, QUERIES, WEIGHTS, RSTD, DSRC, DQ, M,
        S: tl.constexpr, Q: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
        SHARDS: tl.constexpr, SHARED: tl.constexpr,
    ):
        """One token per block. Recompute keys once for the entire normalized backward."""
        row = tl.program_id(0)
        # Split three-quarter-full tiles into exact, power-of-two stripes.
        P: tl.constexpr = 3 if D * 4 == BD * 3 else 1
        C: tl.constexpr = D // P if P == 3 else BD
        col = tl.arange(0, C)
        live = col < D
        off = row * D + col
        grads = ()
        for j in tl.static_range(Q):
            if j == 0 or not SHARED:
                for p in tl.static_range(P):
                    grads += (tl.load(GRAD + j * M * D + off + p * C, live, 0.).to(tl.float32),)

        # dW uses BF16-rounded values. dQ and the RMSNorm Jacobian use FP32 keys.
        keys = ()
        inv = ()
        for i in tl.static_range(S):
            r = tl.load(RSTD + i * M + row)
            inv += (r,)
            for p in tl.static_range(P):
                v = tl.load(SRC[i] + off + p * C, live, 0.).to(tl.float32)
                keys += (v * r,)

        # Reduce all distinct gradient projections across warps together per source.
        dw = ()
        for i in tl.static_range(S):
            prods = ()
            for j in tl.static_range(1 if SHARED else Q):
                prod = tl.full((C,), 0., tl.float32)
                for p in tl.static_range(P):
                    val = keys[i * P + p].to(tl.bfloat16).to(tl.float32)
                    prod += grads[j * P + p] * val
                prods += (prod,)
            if SHARED or Q == 1:
                dw += (tl.sum(prods[0], 0),)
            elif Q == 2:
                dw += tl.reduce(prods, 0, _add2)
            else:
                dw += tl.reduce(prods, 0, _add3)

        weights = ()
        dlogits = ()
        for j in tl.static_range(Q):
            dot = 0.
            for i in tl.static_range(S):
                w = tl.load(WEIGHTS + (i * M + row) * Q + j)
                weights += (w,)
                dot += dw[i if SHARED else i * Q + j] * w
            for i in tl.static_range(S):
                dlogits += (weights[j * S + i] * (dw[i if SHARED else i * Q + j] - dot),)
            # Sum over sources before reducing over tokens into independent FP32 shards.
            qoff = ((row % SHARDS) * Q + j) * D + col
            for p in tl.static_range(P):
                dq = tl.full((C,), 0., tl.float32)
                for i in tl.static_range(S):
                    dq += dlogits[j * S + i] * keys[i * P + p]
                tl.atomic_add(DQ + qoff + p * C, dq, live, sem="relaxed")

        for i in tl.static_range(S):
            dk = ()
            prod = tl.full((C,), 0., tl.float32)
            for p in tl.static_range(P):
                acc = tl.full((C,), 0., tl.float32)
                for j in tl.static_range(Q):
                    q = tl.load(QUERIES + j * D + p * C + col, live, 0.)
                    acc += dlogits[j * S + i] * q
                    acc += weights[j * S + i] * grads[(0 if SHARED else j) * P + p]
                prod += acc * keys[i * P + p]
                dk += (acc,)
            mean = tl.sum(prod, 0) * (1.0 / D)
            for p in tl.static_range(P):
                ds = inv[i] * (dk[p] - keys[i * P + p] * mean)
                tl.store(DSRC[i] + off + p * C, ds, live)

    @triton.jit
    def _expand_factors(SRC, DY, FACTORS, DST, S: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
        """Expand a deferred single-query normalized adjoint into dense source gradients."""
        row = tl.program_id(0)
        i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        offset = row * D + i
        dy = tl.load(DY + offset).to(tl.float32)
        q = tl.load(FACTORS + i)
        coef = FACTORS + D + row * 3 * S
        for s in tl.static_range(S):
            x = tl.load(SRC[s] + offset).to(tl.float32)
            a = tl.load(coef + s)
            b = tl.load(coef + S + s)
            c = tl.load(coef + 2 * S + s)
            g = tl.fma(b, dy, a * q)
            tl.store(DST[s] + offset, tl.fma(-c, x, g))

    @triton.jit
    def _sum_source_grads(GRADS, OUT, S: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
        """Sum multiple per-read BF16 source gradient tuples in reverse read order."""
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        for s in tl.static_range(S):
            if tl.program_id(1) == s:
                acc = tl.load(GRADS[0][s] + i)
                for j in tl.static_range(1, N):
                    # Preserve rounding after each BF16 add, in reverse read order.
                    acc = (acc + tl.load(GRADS[j][s] + i)).to(tl.bfloat16)
                tl.store(OUT[s] + i, acc)

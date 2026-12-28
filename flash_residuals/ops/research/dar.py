"""Dual Attention Residuals / DAR (arXiv:2607.18730): cross-stream depth scoring and dual-stream write.

Scores stream A depth weights from RMS-normalized `history_b` keys while reading `history_a`
values (and symmetrically for stream B), paired with a shared-update scalar-gated dual write.
Includes cooperative SM90 two-stream Triton kernels that exchange only scalar depth weights and
adjoints across warps while keeping BF16 history vectors register-local.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache, reduce
from operator import or_

import torch
import torch.nn.functional as F

from flash_residuals.ops.attnres import depth_attention
from flash_residuals.ops.scaled import can_use_scaled_triton, scaled_residual_add
from flash_residuals.utils.precision import HAS_TRITON, MAX_DEPTH_ROW


def dual_attnres_read_ref(
    query_a: torch.Tensor,
    query_b: torch.Tensor,
    history_a: Sequence[torch.Tensor],
    history_b: Sequence[torch.Tensor],
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-stream depth attention:
    - Stream A depth weights are scored from normalized `history_b` keys, reading values from `history_a`.
    - Stream B depth weights are scored from normalized `history_a` keys, reading values from `history_b`.
    """
    if len(history_a) != len(history_b) or len(history_a) == 0:
        raise ValueError("history_a and history_b must be non-empty and have equal length")
    keys_a = [F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(x.dtype) for x in history_a]
    keys_b = [F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(x.dtype) for x in history_b]
    out_a = depth_attention(query_a, history_a, keys_b, fused=False)
    out_b = depth_attention(query_b, history_b, keys_a, fused=False)
    return out_a, out_b


if HAS_TRITON:
    import triton
    import triton.language as tl

    from flash_residuals.ops.common._primitives import _bf

    from ._common import _HistoryLaunch

    @triton.jit
    def _mix_packed(y, x, w):
        # BF16 multiply and add have separate rounding boundaries.
        return tl.inline_asm_elementwise(
            "{ .reg .b32 p; mul.rn.bf16x2 p, $2, $3; add.rn.bf16x2 $0, $1, p; }",
            "=r,r,r,r", [y, x, w.to(tl.bfloat16)], dtype=tl.bfloat16, is_pure=True, pack=2,
        )

    @triton.jit
    def _sum4(a, b, c, d, e, f, g, h):
        return a + e, b + f, c + g, d + h

    @triton.jit
    def _add8(a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p):
        return a + i, b + j, c + k, d + l, e + m, f + n, g + o, h + p

    @triton.jit
    def _add16(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15,
               b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15):
        return (a0 + b0, a1 + b1, a2 + b2, a3 + b3, a4 + b4, a5 + b5, a6 + b6, a7 + b7,
                a8 + b8, a9 + b9, a10 + b10, a11 + b11, a12 + b12, a13 + b13, a14 + b14, a15 + b15)

    @triton.jit
    def _softmax8(logits):
        peak = -float("inf")
        for i in tl.static_range(8):
            peak = tl.maximum(peak, _bf(logits[i]))
        exps = ()
        denom = 0.
        for i in tl.static_range(8):
            e = tl.exp(_bf(logits[i]) - peak)
            exps += (e,)
            denom += e
        return exps, denom

    @triton.jit
    def _expand_pair(x):
        # Each BF16 is exactly the upper half of its FP32 representation.
        # Widen pairs only when consumed, retaining packed histories
        # across the norm, score and cross-stream reductions.
        return tl.inline_asm_elementwise(
            "{ shl.b32 $0, $2, 16; and.b32 $1, $2, 0xffff0000; }",
            "=r,=r,r", [x], dtype=tl.float32, is_pure=False, pack=2,
        )

    @triton.jit
    def _squares(H, row, D: tl.constexpr, BD: tl.constexpr):
        c0 = tl.arange(0, BD)
        c1 = BD + tl.arange(0, BD // 2)
        vals = ()
        squares = ()
        for i in tl.static_range(8):
            h0 = tl.load(H[i] + row * D + c0)
            h1 = tl.load(H[i] + row * D + c1)
            vals += (h0, h1)
            u, v = tl.split(tl.reshape(_expand_pair(h0), (BD // 2, 2)))
            w = _expand_pair(h1)
            squares += (u * u + v * v + w * w,)
        return vals, squares

    @triton.jit
    def _store_stats_pair(ptr, first, second):
        # Each source pair has four FP32 entries. Pack adjacent
        # values into one aligned store without changing their bits.
        pair = tl.inline_asm_elementwise(
            "mov.b64 $0, {$1,$2};", "=l,f,f", [first, second],
            dtype=tl.uint64, is_pure=True, pack=1,
        )
        tl.store(ptr.to(tl.pointer_type(tl.uint64)), pair)

    @triton.jit
    def _dots(Q, vals, ss, R, eps, D: tl.constexpr, BD: tl.constexpr):
        q0 = _bf(tl.load(Q + tl.arange(0, BD)).to(tl.float32))
        q1 = _bf(tl.load(Q + BD + tl.arange(0, BD // 2)).to(tl.float32))
        dots = ()
        for i in tl.static_range(8):
            r = tl.rsqrt(ss[i] * (1. / D) + eps)
            if i % 2 == 0:
                prev = r
            else:
                _store_stats_pair(R + 2 * (i - 1), prev, r)
            u, v = tl.split(tl.reshape(_bf(_expand_pair(vals[i * 2]) * r) * q0, (BD // 2, 2)))
            w = _bf(_expand_pair(vals[i * 2 + 1]) * r) * q1
            dots += (u + v + w,)
        return dots

    @triton.jit
    def _history_hint(H, row, D: tl.constexpr, DIST: tl.constexpr):
        # Four warps cover two sources each, one 128-byte line per lane.
        if row >= DIST:
            lanes = tl.arange(0, 128)
            channel = (lanes % 32) * 64
            warp = lanes // 32
            for start in tl.static_range(0, 8, 4):
                ptr = H[start]
                for i in tl.static_range(1, 4):
                    ptr = tl.where(warp == i, H[start + i], ptr)
                tl.inline_asm_elementwise(
                    "{ .reg .pred p; setp.ne.s32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.u32 $0, 0; }",
                    constraints="=r,l,r", args=[ptr + (row - DIST) * D + channel, (channel < D).to(tl.int32)],
                    dtype=tl.int32, is_pure=False, pack=1,
                )

    # Both cooperative kernels assign four adjacent FP32 terms to
    # each lane. Reduce two sources together, in the same order as
    # Triton's per-thread sum and descending XOR shuffle tree.
    # At XOR-16 each lane sends the source its partner needs and
    # retains the other. The two subgroups finish independently,
    # so the rest of the tree needs only one shuffle per level.
    _PAIR_BUTTERFLY = tl.constexpr("""
                .reg .pred high;
                .reg .u32 offset;
                mov.u32 tid, %tid.x;
                shr.u32 warp, tid, 5;
                and.b32 offset, tid, 16;
                setp.ne.u32 high, offset, 0;
                and.b32 lane, tid, 31;
                add.rn.f32 a, $8, $9;
                add.rn.f32 b, $12, $13;
                add.rn.f32 a, a, $10;
                add.rn.f32 b, b, $14;
                add.rn.f32 a, a, $11;
                add.rn.f32 b, b, $15;

                selp.f32 c, a, b, high;
                selp.f32 d, b, a, high;
                shfl.sync.bfly.b32 c, c, 16, 31, -1;
                add.rn.f32 a, d, c;
                shfl.sync.bfly.b32 c, a, 8, 31, -1;
                add.rn.f32 a, a, c;
                shfl.sync.bfly.b32 c, a, 4, 31, -1;
                add.rn.f32 a, a, c;
                shfl.sync.bfly.b32 c, a, 2, 31, -1;
                add.rn.f32 a, a, c;
                shfl.sync.bfly.b32 c, a, 1, 31, -1;
                add.rn.f32 a, a, c;
    """)

    @triton.jit
    def _forward_sums(values, row, NAMES: tl.constexpr):
        # Four warps per row. Use a distinct 32-byte buffer per source
        # pair and stage. All sources in a stage share one barrier.
        for i in tl.static_range(len(NAMES)):
            tl.inline_asm_elementwise(
                ".shared .align 16 .b8 " + NAMES[i] + """[32];
                {
                    .reg .f32 a, b, c, d;
                    .reg .u32 tid, warp, lane, pos, ptr;
                    .reg .pred leader;
                """ + _PAIR_BUTTERFLY + """
                    shl.b32 pos, warp, 2;
                    mov.u32 ptr, """ + NAMES[i] + """;
                    add.u32 pos, pos, ptr;
                    add.u32 pos, pos, offset;
                    and.b32 lane, lane, 15;
                    setp.eq.u32 leader, lane, 0;
                    @leader st.shared.f32 [pos], a;
                    mov.f32 $0, a;
                    mov.f32 $1, a;
                    mov.f32 $2, a;
                    mov.f32 $3, a;
                    mov.f32 $4, a;
                    mov.f32 $5, a;
                    mov.f32 $6, a;
                    mov.f32 $7, a;
                }
                """,
                constraints="=f,=f,=f,=f,=f,=f,=f,=f,f,f,f,f,f,f,f,f",
                args=[values[2 * i], values[2 * i + 1]],
                dtype=(tl.float32, tl.float32), is_pure=False, pack=4,
            )
        tl.debug_barrier()
        totals = ()
        for i in tl.static_range(2 * len(NAMES)):
            totals += (tl.inline_asm_elementwise(
                """
                {
                    .reg .f32 a, b, c, d;
                    ld.shared.v4.f32 {a,b,c,d}, [""" + NAMES[i // 2] + ("+16" if i % 2 else "") + """];
                    add.rn.f32 a, a, c;
                    add.rn.f32 b, b, d;
                    add.rn.f32 $0, a, b;
                }
                """,
                constraints="=f,r", args=[row], dtype=tl.float32, is_pure=False, pack=1,
            ),)
        return totals

    @triton.jit
    def _pair_split(QA, QB, A, B, STATS, OA, OB, eps, S: tl.constexpr,
                    D: tl.constexpr, BD: tl.constexpr, BAND: tl.constexpr, WARP_SUMS: tl.constexpr):
        # Visit bands in reverse, keeping consecutive rows within each band.
        # This leaves the first outputs hot for forward-order consumers.
        # A 128-row lookahead always lands at the same offset in a band.
        tl.static_assert(128 % BAND == 0)
        pid = tl.program_id(0)
        row = (tl.num_programs(0) - BAND) - pid + 2 * (pid % BAND)
        # Per token and stream, store [weight0, weight1, rstd0, rstd1]
        # for each source pair. Backward consumes two sources at a time.
        wa_ptr = STATS + row * 4 * S
        wb_ptr = wa_ptr + 2 * S
        col = tl.arange(0, BD)
        off = row * D + col
        # Pipeline three reductions. Once A's norms are known, the
        # scores for B and B's own norms can share a single warp exchange.
        # Defer loading B until after computing the first set of dot
        # products to limit register pressure.
        a, squares_a = _squares(A, row, D, BD)
        # Bring this token's B history and a later token's A history
        # into L2 while reducing A, without keeping B in registers yet.
        _history_hint(B, row, D, 0)
        _history_hint(A, row, D, 128)
        if WARP_SUMS:
            ss_a = _forward_sums(squares_a, row, ("norm0", "norm1", "norm2", "norm3"))
        else:
            ss_a = tl.reduce(squares_a, 0, _add8)
        dots_b = _dots(QB, a, ss_a, wa_ptr + 2, eps, D, BD)
        b, squares_b = _squares(B, row, D, BD)
        if WARP_SUMS:
            # Send the earlier score products first so their registers
            # are available while reducing the second set of squares.
            joint = _forward_sums(
                dots_b + squares_b, row,
                ("score0", "score1", "score2", "score3", "sq0", "sq1", "sq2", "sq3"),
            )
            scores_b, ss_b = joint[:8], joint[8:]
        else:
            joint = tl.reduce(squares_b + dots_b, 0, _add16)
            ss_b, scores_b = joint[:8], joint[8:]
        dots_a = _dots(QA, b, ss_b, wb_ptr + 2, eps, D, BD)
        exps_b, denom_b = _softmax8(scores_b)
        if WARP_SUMS:
            scores_a = _forward_sums(dots_a, row, ("dot0", "dot1", "dot2", "dot3"))
        else:
            scores_a = tl.reduce(dots_a, 0, _add8)
        exps_a, denom_a = _softmax8(scores_a)
        ya = tl.full((BD,), 0., tl.bfloat16)
        yb = tl.full((BD,), 0., tl.bfloat16)
        ya1 = tl.full((BD // 2,), 0., tl.bfloat16)
        yb1 = tl.full((BD // 2,), 0., tl.bfloat16)
        for i in tl.static_range(S):
            wa = exps_a[i] / denom_a
            wb = exps_b[i] / denom_b
            if i % 2 == 0:
                prev_a, prev_b = wa, wb
            else:
                _store_stats_pair(wa_ptr + 2 * (i - 1), prev_a, wa)
                _store_stats_pair(wb_ptr + 2 * (i - 1), prev_b, wb)
            ya = _mix_packed(ya, a[i * 2], wa)
            yb = _mix_packed(yb, b[i * 2], wb)
            ya1 = _mix_packed(ya1, a[i * 2 + 1], wa)
            yb1 = _mix_packed(yb1, b[i * 2 + 1], wb)
        tl.store(OA + off, ya)
        tl.store(OB + off, yb)
        tail = row * D + BD + tl.arange(0, BD // 2)
        tl.store(OA + tail, ya1)
        tl.store(OB + tail, yb1)

    @triton.jit
    def _product_bf16(x, y):
        return tl.inline_asm_elementwise(
            "mul.rn.bf16x2 $0, $1, $2;", "=r,r,r", [x.to(tl.bfloat16), y.to(tl.bfloat16)],
            dtype=tl.bfloat16, is_pure=True, pack=2,
        )

    @triton.jit
    def _mul_packed(x, y):
        return _product_bf16(x, y).to(tl.float32)

    @triton.jit
    def _cross_weights(QA, QB, A, B, STATS, eps, S: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
        """Each program scores a token of A as keys for B, or vice versa."""
        side = tl.program_id(1)
        size = tl.num_programs(0) * S
        R = STATS + (2 + side) * size
        W = STATS + (1 - side) * size
        Q = tl.where(side == 0, QB, QA)
        row = tl.program_id(0)
        col = tl.arange(0, BD)
        q = _bf(tl.load(Q + col, col < D, 0.).to(tl.float32))
        logits = ()
        peak = -float("inf")
        for i in tl.static_range(S):
            src = tl.where(side == 0, A[i], B[i])
            h = tl.load(src + row * D + col, col < D, 0.)
            x = h.to(tl.float32)
            r = tl.rsqrt(tl.sum(x * x, 0) * (1. / D) + eps)
            tl.store(R + row * S + i, r)
            logit = _bf(tl.sum(_bf(x * r) * q, 0))
            logits += (logit,)
            peak = tl.maximum(peak, logit)

        exps = ()
        denom = 0.
        for i in tl.static_range(S):
            e = tl.exp(logits[i] - peak)
            exps += (e,)
            denom += e

        for i in tl.static_range(S):
            tl.store(W + row * S + i, exps[i] / denom)

    @triton.jit
    def _read_mix(A, B, STATS, OA, OB, S: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
        side = tl.program_id(1)
        W = STATS + side * tl.num_programs(0) * S
        O = tl.where(side == 0, OA, OB)
        row = tl.program_id(0)
        col = tl.arange(0, BD)
        off = row * D + col
        # Eager depth_attention rounds each multiply and addition to BF16.
        y = tl.full((BD,), 0., tl.float32)
        for i in tl.static_range(S):
            w = _bf(tl.load(W + row * S + i))
            src = tl.where(side == 0, A[i], B[i])
            x = tl.load(src + off, col < D, 0.).to(tl.float32)
            y = _bf(y + _bf(x * w))
        tl.store(O + off, y, col < D)

    @triton.jit
    def _xor8(a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p):
        return a ^ i, b ^ j, c ^ k, d ^ l, e ^ m, f ^ n, g ^ o, h ^ p

    @triton.jit
    def _load_stats_pair(ptr):
        # The cooperative kernel requires aligned inputs. Load each
        # pair separately to keep rstd and direct weight lifetimes short.
        return tl.inline_asm_elementwise(
            "ld.global.v2.f32 {$0, $1}, [$2];", "=f,=f,l", [ptr],
            dtype=(tl.float32, tl.float32), is_pure=True, pack=1,
        )

    @triton.jit
    def _warp_sums(x, y, CROSS: tl.constexpr):
        # Two rows of 512 FP32 products, four adjacent channels per lane.
        # Each row occupies four consecutive warps. Keep the same summation
        # order as reduce(_sum2): channels, XOR butterfly, then warps 2/1.
        # Each unrolled call has private scratch for its two warp sums.
        # Lanes 0 and 16 write the two planes at constant offsets.
        # For dW, swap rows before the final sum. The block synchronizes
        # once per source pair. For RMS, each side uses its own barrier.
        read_row: tl.constexpr = "xor.b32 beg, beg, 16;" if CROSS else ""
        sync: tl.constexpr = "bar.sync 0;" if CROSS else """
                shr.u32 group, tid, 7;
                add.u32 group, group, 1;
                barrier.sync group, 128;
        """
        return tl.inline_asm_elementwise(
            """
            {
                .reg .f32 a, b, c, d, e, f, g, h;
                .reg .u32 tid, warp, lane, pos, beg, group, ptr;
                .reg .pred leader;
                .shared .align 16 .b8 parts[64];

            """ + _PAIR_BUTTERFLY + """
                shl.b32 pos, warp, 2;
                and.b32 beg, pos, 16;
            """ + read_row + """
                mov.u32 ptr, parts;
                add.u32 pos, pos, ptr;
                add.u32 beg, beg, ptr;
                setp.eq.u32 leader, lane, 0;
                @leader st.shared.f32 [pos], a;
                setp.eq.u32 leader, lane, 16;
                @leader st.shared.f32 [pos+32], a;
            """ + sync + """

                ld.shared.v4.f32 {a,c,e,g}, [beg];
                ld.shared.v4.f32 {b,d,f,h}, [beg+32];
                add.rn.f32 a, a, e;
                add.rn.f32 b, b, f;
                add.rn.f32 c, c, g;
                add.rn.f32 d, d, h;
                add.rn.f32 a, a, c;
                add.rn.f32 b, b, d;
                mov.f32 $0, a;
                mov.f32 $1, a;
                mov.f32 $2, a;
                mov.f32 $3, a;
                mov.f32 $4, b;
                mov.f32 $5, b;
                mov.f32 $6, b;
                mov.f32 $7, b;
            }
            """,
            constraints="=f,=f,=f,=f,=f,=f,=f,=f,f,f,f,f,f,f,f,f",
            args=[x, y], dtype=(tl.float32, tl.float32), is_pure=False, pack=4,
        )

    @triton.jit
    def _coop_bwd(A, B, GA, GB, STATS, QA, QB, DX, DQ,
                  S: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, WARP_SUMS: tl.constexpr):
        # Warps in a block split over the two streams of the same token.
        # Only dweights cross between the streams, leaving BF16 values local.
        row = tl.program_id(0)
        m = tl.num_programs(0)
        tl.static_assert(S == 8 and D == 3 * BD)
        GROUP: tl.constexpr = 2
        side = tl.arange(0, 2)
        G = tl.where(side == 0, GA, GB)
        Q = tl.where(side == 0, QB, QA)
        W = STATS + (row * 2 + side) * 2 * S
        R = W + 2
        WC = STATS + (row * 2 + (1 - side)) * 2 * S
        DQC = DQ + ((1 - side) * m + row) * D
        col = tl.arange(0, BD)
        tiles: tl.constexpr = D // BD
        off = row * D + col
        g = ()
        for t in tl.static_range(tiles):
            g += (tl.load(G[:, None] + off[None, :] + t * BD),)
        dots = ()
        vals = ()
        for i in tl.static_range(S):
            H = tl.where(side == 0, A[i], B[i])
            dot = tl.full((2, BD), 0., tl.float32)
            for t in tl.static_range(tiles):
                x = tl.load(H[:, None] + off[None, :] + t * BD)
                dot += _expand_pair(_product_bf16(x, g[t]))
                vals += (x,)
            dots += (dot,)
        if WARP_SUMS:
            # Send the four FP32 warp partials directly to the other
            # stream. Round only after completing its sum there.
            cross_dw = ()
            for i in tl.static_range(0, S, 2):
                cross_dw += _warp_sums(dots[i], dots[i + 1], True)
        else:
            dw = tl.reduce(dots, 1, _add8)
            # Round dW once after the full FP32 reduction, before exchanging
            # it. The two streams share one collective across all sources.
            # XOR with our own bits recovers the other row exactly, avoiding
            # a separate shared-memory layout conversion per source.
            bits = ()
            for i in tl.static_range(S):
                bits += (dw[i].to(tl.bfloat16).to(tl.uint16, bitcast=True),)
            combined = tl.reduce(bits, 0, _xor8)
        weights = ()
        inner = tl.full((2, 1), 0., tl.float32)
        grads = ()
        for i in tl.static_range(S):
            w = tl.load(WC + 4 * (i // 2) + i % 2)
            if WARP_SUMS:
                other = _bf(cross_dw[i])
            else:
                swapped = (bits[i] ^ combined[i]).to(tl.bfloat16, bitcast=True)
                other = swapped.to(tl.float32)[:, None]
            grads += (other,)
            inner += w[:, None] * other
            weights += (w,)

        # Finish the softmax derivative before expanding channels.
        # This releases both eight-element rows during the RMS gradient.
        dlogits = ()
        for i in tl.static_range(S):
            dlogits += (_bf(weights[i][:, None] * (grads[i] - inner)),)

        q = ()
        dq = ()
        for t in tl.static_range(tiles):
            q += (tl.load(Q[:, None] + col[None, :] + t * BD).to(tl.bfloat16),)
            dq += (tl.full((2, BD), 0., tl.float32),)

        for base in tl.static_range(0, S, GROUP):
            inv_rms = _load_stats_pair(R + 2 * base)
            norms = ()
            keys = ()
            prods = ()
            for i in tl.static_range(base, base + GROUP):
                r = inv_rms[i - base]
                dl = dlogits[i]
                updated = ()
                products = tl.full((2, BD), 0., tl.float32)
                for j in tl.static_range(tiles):
                    x = _expand_pair(vals[i * tiles + j])
                    dk = _mul_packed(dl, q[j])
                    norm = x * r[:, None]
                    norms += (norm,)
                    keys += (dk.to(tl.bfloat16),)
                    updated += (dq[j] + _bf(norm) * dl,)
                    products += norm * dk
                dq = updated
                prods += (products,)
            if WARP_SUMS:
                sums = _warp_sums(prods[0], prods[1], False)
            else:
                sums = tl.reduce(prods, 1, _sum2)
            direct = _load_stats_pair(W + 2 * base)
            for i in tl.static_range(GROUP):
                mean = sums[i] * (1. / D)
                if not WARP_SUMS:
                    mean = mean[:, None]
                w = _bf(direct[i])
                dst = DX + (side * S + base + i).to(tl.int64) * m * D
                for j in tl.static_range(tiles):
                    dx = inv_rms[i][:, None] * (keys[i * tiles + j].to(tl.float32) - norms[i * tiles + j] * mean)
                    out = _mix_packed(dx.to(tl.bfloat16), g[j], w[:, None])
                    tl.store(dst[:, None] + off[None, :] + j * BD, out)
        for j in tl.static_range(tiles):
            tl.store(DQC[:, None] + col[None, :] + j * BD, dq[j])

    @triton.jit
    def _sum2(a, b, c, d):
        return a + c, b + d

    @triton.jit
    def _neighbor_bwd(A, B, GA, GB, STATS, QA, QB, DX, DQ, PACKED: tl.constexpr,
                      S: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
        # Adjacent programs visit the same two histories in opposite order.
        # Each computes the opposite stream's score gradient first, then
        # combines its contribution as a key with the direct value gradient.
        side = tl.program_id(0) % 2
        row = tl.program_id(0) // 2
        m = tl.num_programs(0) // 2
        size = m * S
        G = tl.where(side == 0, GA, GB)
        GC = tl.where(side == 0, GB, GA)
        Q_CROSS = tl.where(side == 0, QB, QA)
        # An offset saved-tensor hook or upstream gradient can force
        # this path even when forward used the paired layout.
        PAIRED: tl.constexpr = PACKED and S == 8
        if PAIRED:
            W = STATS + (row * 2 + side) * 2 * S
            WC = STATS + (row * 2 + (1 - side)) * 2 * S
            R = W + 2
        else:
            W = STATS + side * size + row * S
            WC = STATS + (1 - side) * size + row * S
            R = STATS + (2 + side) * size + row * S
        DQ_CROSS = DQ + (1 - side) * m * D
        tiles: tl.constexpr = (D + BD - 1) // BD
        col = tl.arange(0, BD)
        off = row * D + col
        gc = ()
        for t in tl.static_range(tiles):
            gc += (tl.load(GC + off + t * BD, col + t * BD < D, 0.).to(tl.float32),)
        dots = ()
        for i in tl.static_range(S):
            other = tl.where(side == 0, B[i], A[i])
            dot = tl.full((BD,), 0., tl.float32)
            for t in tl.static_range(tiles):
                x = tl.load(other + off + t * BD, col + t * BD < D, 0.).to(tl.float32)
                # SM90 can multiply a pair of BF16 values in one instruction.
                # Widen the rounded products before the FP32 reduction.
                if PACKED:
                    dot += _mul_packed(x, gc[t])
                else:
                    dot += _bf(x * gc[t])
            dots += (dot,)
        if S == 8:
            dw = tl.reduce(dots, 0, _add8)
        else:
            dw = ()
            for i in tl.static_range(S):
                dw += (tl.sum(dots[i], 0),)
        weights = ()
        inner = 0.
        for i in tl.static_range(S):
            index = 4 * (i // 2) + i % 2 if PAIRED else i
            w = tl.load(WC + index)
            inner += w * _bf(dw[i])
            weights += (w,)

        q = ()
        g = ()
        dq = ()
        for j in tl.static_range(tiles):
            q += (_bf(tl.load(Q_CROSS + col + j * BD, col + j * BD < D, 0.).to(tl.float32)),)
            g += (tl.load(G + off + j * BD, col + j * BD < D, 0.).to(tl.float32),)
            dq += (tl.full((BD,), 0., tl.float32),)

        # Amortize inter-warp synchronization over four RMS corrections
        # when packed input gradients leave enough registers available.
        GROUP: tl.constexpr = 4 if PACKED and S % 4 == 0 else 1
        for base in tl.static_range(0, S, GROUP):
            norms = ()
            keys = ()
            prods = ()
            rs = ()
            for i in tl.static_range(base, base + GROUP):
                src = tl.where(side == 0, A[i], B[i])
                idx = 4 * (i // 2) + i % 2 if PAIRED else i
                r = tl.load(R + idx)
                dl = _bf(weights[i] * (_bf(dw[i]) - inner))
                updated = ()
                products = tl.full((BD,), 0., tl.float32)
                for j in tl.static_range(tiles):
                    x = tl.load(src + off + j * BD, col + j * BD < D, 0.).to(tl.float32)
                    if PACKED:
                        dk = _mul_packed(dl, q[j])
                    else:
                        dk = _bf(dl * q[j])
                    norm = x * r
                    norms += (norm,)
                    keys += (dk,)
                    updated += (dq[j] + _bf(norm) * dl,)
                    products += norm * dk
                dq = updated
                prods += (products,)
                rs += (r,)
            if GROUP == 4:
                sums = tl.reduce(prods, 0, _sum4)
            else:
                sums = (tl.sum(prods[0], 0),)
            for i in tl.static_range(GROUP):
                mean = sums[i] * (1. / D)
                idx = 2 * base + 4 * (i // 2) + i % 2 if PAIRED else base + i
                w = _bf(tl.load(W + idx))
                dst = DX + (side * S + base + i).to(tl.int64) * m * D
                for j in tl.static_range(tiles):
                    dx = rs[i] * (keys[i * tiles + j] - norms[i * tiles + j] * mean)
                    if PACKED:
                        out = _mix_packed(dx.to(tl.bfloat16), g[j].to(tl.bfloat16), w)
                    else:
                        out = _bf(dx) + _bf(g[j] * w)
                    tl.store(dst + off + j * BD, out, col + j * BD < D)
        for j in tl.static_range(tiles):
            tl.store(DQ_CROSS + off + j * BD, dq[j], col + j * BD < D)

    @triton.jit
    def _query_strip(X, OUT, D: tl.constexpr, M: tl.constexpr, ROWS: tl.constexpr,
                     COLS: tl.constexpr):
        # Read the newest rows first and unroll by two to overlap loads.
        # Release the partials after use as each belongs to one strip.
        side = tl.program_id(1)
        col = tl.program_id(0) * COLS + tl.arange(0, COLS)
        row = tl.arange(0, ROWS)
        acc = tl.zeros((ROWS, COLS), tl.float32)
        for i in tl.range(0, M, ROWS, num_stages=1, loop_unroll_factor=2):
            start = M - ROWS - i
            off = (side * M + start + row[:, None]) * D + col[None, :]
            acc += tl.load(X + off, col[None, :] < D, 0., eviction_policy="evict_first")
        tl.store(OUT + side * D + col, _bf(tl.sum(acc, 0)), col < D)

    @triton.jit
    def _sum_queries(X, OUT, D: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr, FINAL: tl.constexpr):
        block = tl.program_id(1)
        col = tl.program_id(0) * COLS + tl.arange(0, COLS)
        row = block * ROWS + tl.arange(0, ROWS)
        x = tl.load(X + row[:, None] * D + col[None, :], col[None, :] < D, 0.)
        val = tl.sum(x, 0)
        if FINAL:
            val = _bf(val)
        tl.store(OUT + block * D + col, val, col < D)

    @lru_cache(maxsize=32)
    def _read_plan(device, dtype, shape, s):
        d = shape[-1]
        m = shape.numel() // d
        bd = triton.next_power_of_2(d)
        tile = bd // 4 if 4 * d == 3 * bd else bd
        packed = (d >= 768 and 4 * d == 3 * bd and torch.version.cuda is not None
                  and torch.cuda.get_device_capability(device)[0] >= 9)
        mix = coop = reduction = None
        if packed and s == 8:
            # Three four-warp blocks or two eight-warp blocks per SM.
            band = 64 if m % 64 == 0 else 1
            # Both custom reductions need four adjacent channels per
            # lane and four consecutive warps per row in Triton 3.3.
            warp_sums = tile == 512 and triton.__version__.startswith("3.3.")
            score = _HistoryLaunch(_pair_split, m, (s, d, bd // 2, band, warp_sums), 4, maxnreg=168)
            coop = _HistoryLaunch(_coop_bwd, m, (s, d, tile, warp_sums), 8, maxnreg=128)
        else:
            score = _HistoryLaunch(_cross_weights, m, (s, d, bd), 2, blocks=2)
            mix = _HistoryLaunch(_read_mix, m, (s, d, bd), 4, blocks=2)
        neighbor = _HistoryLaunch(_neighbor_bwd, 2 * m, (packed, s, d, tile), 4)
        if 4096 <= m <= 16384 and m % 1024 == 0 and d >= 1024 and torch.version.cuda is not None:
            # Two independent queries provide enough parallelism for wider
            # strips than Delta. Round once after the complete FP32 sum.
            last = _HistoryLaunch(_query_strip, triton.cdiv(d, 32), (d, m, 1024, 32), 16, blocks=2)
            reduction = None, last, None
        elif 1024 <= m <= 32768 and triton.next_power_of_2(m) == m:
            count = m // 128
            first = _HistoryLaunch(_sum_queries, triton.cdiv(d, 64), (d, 128, 64, False), 4, blocks=2 * count)
            last = _HistoryLaunch(_sum_queries, triton.cdiv(d, 16), (d, count, 16, True), blocks=2)
            reduction = first, last, (2, count, d)
        backward = coop, neighbor, reduction, (2 * s, *shape), (2, m, d)
        stats_shape = (m, 2, s // 2, 4) if coop is not None else (4, m, s)
        return score, mix, stats_shape, backward

    class _DualRead(torch.autograd.Function):
        @staticmethod
        def forward(ctx, qa, qb, eps, history_ptrs, *history):
            s = len(history) // 2
            score, mix, stats_shape, ctx.plan = _read_plan(qa.device, qa.dtype, history[0].shape, s)
            oa, ob = torch.empty_like(history[0]), torch.empty_like(history[0])
            stats = qa.new_empty(stats_shape, dtype=torch.float32)
            ap, bp = qa.data_ptr(), qb.data_ptr()
            aligned = ((ap | bp) & 15) == 0
            if mix is None:
                if aligned and score.runner is not None:
                    score.runner(ap, bp, *history_ptrs, stats.data_ptr(), oa.data_ptr(), ob.data_ptr(),
                                 float(eps), *score.args)
                else:
                    score.compile_and_launch(aligned, qa, qb, history[:s], history[s:], stats, oa, ob, float(eps))
            else:
                if aligned and score.runner is not None:
                    score.runner(ap, bp, *history_ptrs, stats.data_ptr(), float(eps), *score.args)
                else:
                    score.compile_and_launch(aligned, qa, qb, history[:s], history[s:], stats, float(eps))
                if mix.runner is not None:
                    mix.runner(*history_ptrs, stats.data_ptr(), oa.data_ptr(), ob.data_ptr(), *mix.args)
                else:
                    mix.compile_and_launch(True, history[:s], history[s:], stats, oa, ob)
            ctx.set_materialize_grads(False)
            ctx.save_for_backward(qa, qb, stats, *history)
            return oa, ob

        @staticmethod
        def backward(ctx, ga, gb):
            qa, qb, stats, *history = ctx.saved_tensors
            qa, qb, stats = qa.contiguous(), qb.contiguous(), stats.contiguous()
            coop, neighbor, reduction, dx_shape, dq_shape = ctx.plan
            s = len(history) // 2
            x = tuple(map(torch.Tensor.contiguous, history))
            use_a, use_b = ga is not None, gb is not None
            ga = ga.contiguous() if use_a else torch.zeros_like(x[0])
            gb = gb.contiguous() if use_b else torch.zeros_like(x[s])
            # Re-resolve every saved tensor here. Hooks can change both storage and alignment.
            ptrs = tuple(map(torch.Tensor.data_ptr, (ga, gb, stats, qa, qb, *x)))
            aligned = (reduce(or_, ptrs) & 15) == 0
            kernel = coop if aligned and coop is not None else neighbor
            dx = x[0].new_empty(dx_shape)
            dq = stats.new_empty(dq_shape)
            if aligned and kernel.runner is not None:
                kernel.runner(ptrs[5:5 + s], ptrs[5 + s:], *ptrs[:5], dx.data_ptr(), dq.data_ptr(), *kernel.args)
            else:
                kernel.compile_and_launch(aligned, x[:s], x[s:], ga, gb, stats, qa, qb, dx, dq)
            _, m, d = dq_shape
            if reduction is not None:
                first, last, shape = reduction
                if first is not None:
                    partial = stats.new_empty(shape)
                    first.launch_sum(dq, partial)
                    dq = partial
                grad = qa.new_empty((2, d))
                last.launch_sum(dq, grad)
                dqa, dqb = grad.unbind()
            else:
                if m >= 1024 and m % 128 == 0:
                    dq = dq.view(2, -1, 128, d).sum(2)
                dqa, dqb = dq.sum(1).to(torch.bfloat16).to(qa.dtype).unbind()
            return (dqa if use_a else None, dqb if use_b else None, None, None, *dx.unbind())

    @triton.jit
    def _write_fwd(A, B, U, GA, GB, OA, OB, N, BLOCK: tl.constexpr):
        # Read the most recently produced update tiles first. This also
        # leaves the start of each output hot for a forward-order consumer.
        pid = tl.num_programs(0) - 1 - tl.program_id(0)
        off = pid * BLOCK + tl.arange(0, BLOCK)
        mask = off < N
        a = tl.load(A + off, mask, 0.).to(tl.float32)
        b = tl.load(B + off, mask, 0.).to(tl.float32)
        u = tl.load(U + off, mask, 0.).to(tl.float32)
        ga = tl.load(GA).to(tl.float32)
        gb = tl.load(GB).to(tl.float32)
        tl.store(OA + off, a + ga * u, mask)
        tl.store(OB + off, b + gb * u, mask)

    @triton.jit
    def _write_bwd(DA, DB, U, GA, GB, DU, PARTIAL, N, BLOCK: tl.constexpr):
        # Reverse scheduling only. Index gate partials by the original tile
        # so the FP32 reduction order is unchanged.
        pid = tl.num_programs(0) - 1 - tl.program_id(0)
        off = pid * BLOCK + tl.arange(0, BLOCK)
        mask = off < N
        da = tl.load(DA + off, mask, 0.).to(tl.float32)
        db = tl.load(DB + off, mask, 0.).to(tl.float32)
        u = tl.load(U + off, mask, 0.).to(tl.float32)
        ga = tl.load(GA).to(tl.float32)
        gb = tl.load(GB).to(tl.float32)
        tl.store(DU + off, _bf(ga * da) + _bf(gb * db), mask)
        a, b = tl.reduce((u * da, u * db), 0, _sum2)
        tl.store(PARTIAL + pid, a)
        tl.store(PARTIAL + tl.num_programs(0) + pid, b)

    @triton.jit
    def _finish_gates(PARTIAL, OUT, BLOCKS: tl.constexpr):
        # One block per gate. Match the FP32 sum on a contiguous row:
        # 256 threads, four independent accumulators per thread.
        base = PARTIAL + tl.program_id(0) * BLOCKS
        cols = tl.arange(0, 1024)
        x = tl.full((1024,), 0., tl.float32)
        for k in tl.static_range(0, BLOCKS, 1024):
            x += tl.load(base + k + cols)
        even, odd = tl.split(tl.reshape(x, (256, 2, 2)))
        x0, x2 = tl.split(even)
        x1, x3 = tl.split(odd)
        totals = x0 + x1 + x2 + x3

        # Combine corresponding lanes across warps, then adjacent
        # pairs within the remaining warp in increasing stride order.
        lanes = tl.sum(tl.reshape(totals, (8, 32)), 0)
        for level in tl.static_range(4):
            lo, hi = tl.split(tl.reshape(lanes, (16 >> level, 2)))
            lanes = lo + hi
        tl.store(OUT + tl.program_id(0), tl.sum(lanes, 0))

    @lru_cache(maxsize=32)
    def _write_plan(device, dtype_a, dtype_b, n):
        blocks = triton.cdiv(n, 2048)
        # Eight BF16 elements per lane in the streaming write. Keep the
        # gate reduction on four warps to preserve the FP32 sum order.
        forward = _HistoryLaunch(_write_fwd, blocks, (n, 2048), 8)
        backward = _HistoryLaunch(_write_bwd, blocks, (n, 2048), 4)
        finish = None
        if torch.version.cuda is not None and blocks % 1024 == 0 and 1024 <= blocks < 8192:
            # Only full 1024-element stripes with fewer than 32 inputs
            # per thread use this eight-warp reduction.
            finish = _HistoryLaunch(_finish_gates, 2, (blocks,), 8)
        return forward, (backward, (2, blocks), finish)

    def _write(kernel, a, b, u, ga, gb, out, other):
        ptrs = a.data_ptr(), b.data_ptr(), u.data_ptr(), ga.data_ptr(), gb.data_ptr()
        aligned = (reduce(or_, ptrs) & 15) == 0
        if aligned and kernel.runner is not None:
            kernel.runner(*ptrs, out.data_ptr(), other.data_ptr(), *kernel.args)
        else:
            kernel.compile_and_launch(aligned, a, b, u, ga, gb, out, other)

    class _DualWrite(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a, b, u, ga, gb):
            oa, ob = torch.empty_like(a), torch.empty_like(b)
            fwd, ctx.plan = _write_plan(u.device, ga.dtype, gb.dtype, u.numel())
            _write(fwd, a, b, u, ga, gb, oa, ob)
            ctx.set_materialize_grads(False)
            ctx.save_for_backward(u, ga, gb)
            return oa, ob

        @staticmethod
        def backward(ctx, da, db):
            u, ga, gb = ctx.saved_tensors
            bwd, partial_shape, finish = ctx.plan
            partial = u.new_empty(partial_shape, dtype=torch.float32)
            du = torch.empty_like(u, memory_format=torch.contiguous_format)
            a = da.contiguous() if da is not None else torch.zeros_like(du)
            b = db.contiguous() if db is not None else torch.zeros_like(du)
            _write(bwd, a, b, u.contiguous(), ga, gb, du, partial)
            if finish is None:
                gates = partial.sum(1)
            else:
                gates = partial.new_empty(2)
                finish.launch_sum(partial, gates)
            dga, dgb = gates.unbind()
            return (da, db, du, dga.reshape_as(ga).to(ga.dtype) if da is not None else None,
                    dgb.reshape_as(gb).to(gb.dtype) if db is not None else None)


def _read_addresses(qa, qb, a, b):
    """Check the shared depth-attention contract once and retain addresses only for this call."""
    d = qa.numel()
    device = qa.device
    if not (torch.is_grad_enabled() and qa.is_cuda and qa.ndim == 1
            and qa.dtype in (torch.bfloat16, torch.float32) and qa.dtype == qb.dtype
            and device == qb.device and qa.shape == qb.shape and qa.is_contiguous() and qb.is_contiguous()
            and 128 < d <= min(MAX_DEPTH_ROW, 2048) and d % 4 == 0 and device.index == torch.cuda.current_device()):
        return None
    shape = a[0].shape
    if not (len(shape) >= 2 and shape[-1] == d and 16 * d <= a[0].numel() < 1 << 30):
        return None
    if not all(type(x) is torch.Tensor and x.device == device and x.dtype == torch.bfloat16
               and x.shape == shape and x.is_contiguous() for x in (*a, *b)):
        return None
    if len(set(map(id, a))) != len(a) or len(set(map(id, b))) != len(b):
        return None
    pa = tuple(map(torch.Tensor.data_ptr, a))
    pb = tuple(map(torch.Tensor.data_ptr, b))
    if reduce(or_, (*pa, *pb)) & 15:
        return None
    return pa, pb


def dual_attnres_read(
    query_a: torch.Tensor,
    query_b: torch.Tensor,
    history_a: Sequence[torch.Tensor],
    history_b: Sequence[torch.Tensor],
    *,
    eps: float = 1e-6,
    fused: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-stream read using the requested RMSNorm epsilon and optional fused depth attention."""
    if len(history_a) != len(history_b) or len(history_a) == 0:
        raise ValueError("history_a and history_b must be non-empty and have equal length")
    if fused is not False and HAS_TRITON and 2 <= len(history_a) <= 8 and isinstance(eps, (int, float)):
        # Keep the same tensors alive through both validation and launch,
        # including when a Sequence creates a view on each access.
        history_a, history_b = tuple(history_a), tuple(history_b)
        ptrs = _read_addresses(query_a, query_b, history_a, history_b)
        if ptrs is not None:
            return _DualRead.apply(query_a, query_b, eps, ptrs, *history_a, *history_b)
    # The shared fused RMSNorm uses a fixed epsilon. Preserve the requested
    # epsilon for both key sets while still fusing the depth attention reads.
    keys_a = [F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(x.dtype) for x in history_a]
    keys_b = [F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(x.dtype) for x in history_b]
    out_a = depth_attention(query_a, history_a, keys_b, fused=fused)
    out_b = depth_attention(query_b, history_b, keys_a, fused=fused)
    return out_a, out_b


def dual_attnres_write(
    state_a: torch.Tensor,
    state_b: torch.Tensor,
    update: torch.Tensor,
    gate_a: torch.Tensor,
    gate_b: torch.Tensor,
    *,
    fused: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gated dual-stream write with a shared update for scalar gates."""
    if (
        fused is not False and HAS_TRITON and gate_a.numel() == gate_b.numel() == 1
        and update.numel() < 2**31 and update.is_contiguous()
        and state_a.is_contiguous() and state_b.is_contiguous()
        and can_use_scaled_triton(state_a, update, gate_a)
        and can_use_scaled_triton(state_b, update, gate_b)
    ):
        return _DualWrite.apply(state_a, state_b, update, gate_a, gate_b)
    next_a = scaled_residual_add(state_a, update, gate_a, fused=fused)
    next_b = scaled_residual_add(state_b, update, gate_b, fused=fused)
    return next_a, next_b


__all__ = ["dual_attnres_read", "dual_attnres_read_ref", "dual_attnres_write"]

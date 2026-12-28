"""M3Former (arXiv:2611.02436): 4-branch (Q, K, V, residual) channel-grouped depth mixing.

Computes 4-query channel-grouped depth attention over historical representations with an optional
zero-initialized residual gate `latest + gate * (depth_mix - latest)`. For short histories
(`2 <= S <= 8`), provides a warp-specialized SM90 `m16n8k16` MMA path sharing history loads
across all four branches.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache, reduce
from operator import or_

import torch

from flash_residuals.ops.attnres import (
    can_use_multi_query_attnres_triton,
    multi_query_depth_attention,
    multi_query_depth_attention_ref,
)
from flash_residuals.utils.precision import HAS_TRITON


def m3former_read_ref(
    queries: torch.Tensor,
    sources: Sequence[torch.Tensor],
    *,
    num_groups: int = 4,
    residual_init_gate: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reference M3Former 4-branch (Q, K, V, residual) channel-grouped depth mixing `[4, B, T, D]`.

    When `residual_init_gate` is provided (zero-initialized learnable gate `[4]`), outputs
    `sources[-1] + gate * (depth_mix - sources[-1])`, recovering standard residual identically at init!
    """
    mixed = multi_query_depth_attention_ref(queries, sources, num_groups=num_groups, normalize_values=False, eps=eps)
    if residual_init_gate is None:
        return mixed
    latest = sources[-1].unsqueeze(0)
    g = residual_init_gate.to(mixed.dtype).view(-1, 1, 1, 1)
    return latest + g * (mixed - latest)


if HAS_TRITON:
    import triton
    import triton.language as tl

    from flash_residuals.ops.common._launch import device_properties

    from ._common import compiled_triton_runner

    @triton.jit
    def _source_rows(ptrs, rows, S: tl.constexpr):
        # Select a source base per row directly from the kernel arguments.
        base = ptrs[0].to(tl.int64)
        for i in tl.static_range(1, S):
            base = tl.where(rows == i, ptrs[i].to(tl.int64), base)
        return tl.multiple_of(base.to(tl.pointer_type(tl.bfloat16)), 8)

    @triton.jit
    def _prefetch_line(addr, mask):
        return tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.ne.s32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.u32 $0, 0; }",
            "=r,l,r", [addr, mask.to(tl.int32)], dtype=tl.int32, is_pure=False, pack=1,
        )

    @triton.jit
    def _prefetch(X, DY, pid, M, G: tl.constexpr, H: tl.constexpr, S: tl.constexpr, live=True):
        # Eight lanes per source, sixteen per branch. Issue one request
        # per 128-byte line and mask off channels past the end of the group.
        lane = tl.arange(0, 64)
        src = _source_rows(X, lane // 8, S)
        offset = (lane % 8) * 64
        _prefetch_line(src + pid * H + offset, (offset < H) & (lane // 8 < S) & live)
        if DY is not None:
            j = lane // 16
            d = (lane % 16) * 64
            _prefetch_line(DY + j * M * (G * H) + pid * H + d, (d < H) & live)

    @triton.jit
    def _m3_mix(
        X, Q, Gate, Out, Weights, Inv, DY, DL, DGate, M, eps,
        G: tl.constexpr, H: tl.constexpr, S: tl.constexpr,
        BH: tl.constexpr, BS: tl.constexpr, BACKWARD: tl.constexpr, AHEAD: tl.constexpr,
    ):
        # A warp shares the short history across all four queries. Process
        # channels in subtiles so widths like 384 need no power-of-two padding.
        pid = tl.program_id(0)
        if AHEAD > 0:
            next_pid = tl.where(pid + AHEAD < tl.num_programs(0), pid + AHEAD, pid)
            _prefetch(X, DY, next_pid, M, G, H, S)
        s = tl.arange(0, BS)
        cols = tl.arange(0, BH)
        src = _source_rows(X, s, S)
        values = ()
        latest = ()
        ss = tl.full((BS, BH), 0., tl.float32)
        for block in tl.static_range(0, H, BH):
            h = block + cols
            off = pid * H + h
            x = tl.load(src[:, None] + off[None, :], h[None, :] < H, 0.).to(tl.float32)
            values += (x,)
            latest += (tl.load(X[S - 1] + off, h < H, 0.).to(tl.float32),)
            if not BACKWARD:
                ss += x * x
        if not BACKWARD:
            inv = tl.rsqrt(tl.sum(ss, 1) * (1.0 / H) + eps)
            tl.store(Inv + pid * BS + s, inv)
            keys = ()
            for block in tl.static_range(0, H, BH):
                k = values[block // BH] * inv[:, None]
                keys += (k.to(tl.bfloat16).to(tl.float32),)

        for j in tl.static_range(4):
            gate = tl.load(Gate + j).to(tl.bfloat16).to(tl.float32)
            w_idx = (pid * 4 + j) * BS + s
            if BACKWARD:
                p = tl.load(Weights + w_idx)
                dp_partial = tl.full((BS, BH), 0., tl.float32)
                dg = tl.full((BH,), 0., tl.float32)
            else:
                dot = tl.full((BS, BH), 0., tl.float32)
                for block in tl.static_range(0, H, BH):
                    h = block + cols
                    query = tl.load(Q + (j * G + pid % G) * H + h, h < H, 0.).to(tl.float32)
                    dot += keys[block // BH] * query[None, :]
                logits = tl.where(s < S, tl.sum(dot, 1), -float("inf"))
                p = tl.softmax(logits)
                tl.store(Weights + w_idx, p)

            # Recompute the difference in backward instead of saving four
            # full activations. Match the BF16 rounding points in the blend.
            w = p.to(tl.bfloat16).to(tl.float32)
            for block in tl.static_range(0, H, BH):
                h = block + cols
                out_off = j * M * (G * H) + pid * H + h
                x = values[block // BH]
                last = latest[block // BH]
                mix = tl.sum(w[:, None] * x, 0).to(tl.bfloat16).to(tl.float32)
                delta = (mix - last).to(tl.bfloat16).to(tl.float32)
                if BACKWARD:
                    dy = tl.load(DY + out_off, h < H, 0.).to(tl.float32)
                    dg += (dy * delta).to(tl.bfloat16).to(tl.float32)
                    dm = (dy * gate).to(tl.bfloat16).to(tl.float32)
                    dp_partial += x * dm[None, :]
                else:
                    y = last + (gate * delta).to(tl.bfloat16).to(tl.float32)
                    tl.store(Out + out_off, y, h < H)

            if BACKWARD:
                dp = tl.sum(dp_partial, 1).to(tl.bfloat16).to(tl.float32)
                dl = p * (dp - tl.sum(p * dp, 0))
                tl.store(DL + w_idx, dl)
                tl.store(DGate + j * M * G + pid, tl.sum(dg, 0))

    @triton.jit
    def _butterfly(x, distance: tl.constexpr):
        return tl.inline_asm_elementwise(
            "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
            "=r,r,r",
            [x, tl.full((32,), distance, tl.int32)],
            dtype=x.dtype,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _pack_pair(a, b):
        return tl.inline_asm_elementwise(
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            [a, b],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _mul_pair(x, y):
        return tl.inline_asm_elementwise(
            "mul.rn.bf16x2 $0, $1, $2;",
            "=r,r,r",
            [x, y],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _mm_mix(x, y, p0, p1, u, v):
        # Two independent four-branch blends in the same warp.
        return tl.inline_asm_elementwise(
            """{
                .reg .b32 a,b;
                .reg .f32 c<4>,zero;
                mov.f32 zero, 0f00000000;
                movmatrix.sync.aligned.m8n8.trans.b16 a, $2;
                movmatrix.sync.aligned.m8n8.trans.b16 b, $3;
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
                    {c0,c1,c2,c3}, {$4,$6,$5,$7}, {a,b}, {zero,zero,zero,zero};
                cvt.rn.bf16x2.f32 $0, c1, c0;
                cvt.rn.bf16x2.f32 $1, c3, c2;
            }""",
            "=r,=r,r,r,r,r,r,r",
            [x, y, p0, p1, u, v],
            dtype=(tl.uint32, tl.uint32),
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _gate_dy(mix, last, dy):
        return tl.inline_asm_elementwise(
            """{
                .reg .b32 z,w;
                .reg .b16 lo, hi;
                .reg .f32 a,b;
                sub.rn.bf16x2 z, $1, $2;
                mul.rn.bf16x2 w, z, $3;
                mov.b32 {lo,hi}, w;
                cvt.f32.bf16 a, lo;
                cvt.f32.bf16 b, hi;
                add.f32 $0, a, b;
            }""",
            "=f,r,r,r",
            [mix, last, dy],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _unpack(bits):
        return tl.inline_asm_elementwise(
            """{
                .reg .b16 lo, hi;
                mov.b32 {lo,hi}, $2;
                cvt.f32.bf16 $0, lo;
                cvt.f32.bf16 $1, hi;
            }""",
            "=f,=f,r",
            [bits],
            dtype=(tl.float32, tl.float32),
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _shuffle(x, idx):
        return tl.inline_asm_elementwise(
            "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
            "=r,r,r",
            [x, idx],
            dtype=x.dtype,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _blend(mix, last, gate):
        return tl.inline_asm_elementwise(
            """{
                .reg .b32 delta, scaled;
                sub.rn.bf16x2 delta, $1, $2;
                mul.rn.bf16x2 scaled, delta, $3;
                add.rn.bf16x2 $0, $2, scaled;
            }""",
            "=r,r,r,r",
            [mix, last, gate],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _floats4(ptr):
        # These FP32 arrays are read-only for the duration of the kernel.
        return tl.inline_asm_elementwise(
            "ld.global.nc.v4.f32 {$0,$1,$2,$3}, [$4];",
            "=f,=f,=f,=f,l",
            [ptr],
            dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
            is_pure=False,
            pack=1,
        )

    @triton.jit
    def _xvec(ptr):
        # A warp reads 64 bytes per source at a time. Ask L2 to bring in
        # neighboring slices for the next iterations of the channel loop.
        return tl.inline_asm_elementwise(
            "ld.global.L2::256B.v4.b32 {$0,$1,$2,$3}, [$4];",
            "=r,=r,=r,=r,l",
            [ptr],
            dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
            is_pure=False,
            pack=1,
        )

    @triton.jit
    def _blend_weights(Gate, p, row, col):
        j = row % 4
        p0 = tl.where(row < 4, p, 0)
        p1 = tl.where(row >= 4, p, 0)
        g = tl.load(Gate + j).to(tl.float32)
        gg = _pack_pair(g, g)
        # First eight MMA rows blend the two channel slices separately.
        # The spare eight rows select the latest source in each slice.
        # The high half of the final pair is source 7, with BF16 weight 1.
        one = tl.where(col == 3, 0x3F800000, 0)
        u = tl.where(row < 4, one, 0)
        v = tl.where(row >= 4, one, 0)
        return p0, p1, u, v, gg

    @triton.jit
    def _fwd_mma(X, Q, Gate, Out, Weights, Inv, M, eps, G: tl.constexpr, H: tl.constexpr,
                 AHEAD: tl.constexpr, BAND: tl.constexpr):
        # The eight source rows use four lanes apiece. Keep the source
        # pairs packed for the final blend while computing FP32 RMS and
        # normalized BF16 keys for all four FP32 queries.
        ACC: tl.constexpr = 4
        pid = tl.program_id(0)
        if BAND > 1:
            # Reuse each FP32 query across a short run of tokens. AHEAD
            # spans complete bands, so the same ordering covers prefetch.
            span: tl.constexpr = G * BAND
            pid = (pid // span) * span + (pid % BAND) * G + (pid // BAND) % G
        if AHEAD > 0:
            next_pid = tl.where(pid + AHEAD < tl.num_programs(0), pid + AHEAD, pid)
            _prefetch(X, None, next_pid, M, G, H, 8)
        lane = tl.arange(0, 32)
        row = lane // 4
        col = lane % 4
        src = _source_rows(X, row, 8)
        xs = ()
        ss = ()
        zero = tl.full((32,), 0.0, tl.float32)
        for c in tl.static_range(8):
            ss += (zero,)
        for k in tl.static_range(0, H, 32):
            off = pid * H + k + col * 8
            x = _xvec(src + off)
            xs += (x,)
            vals = ()
            for a in tl.static_range(4):
                t0, t1 = _unpack(x[a])
                vals += (t0, t1)
            next_ss = ()
            for c in tl.static_range(8):
                next_ss += (ss[c] + vals[c] * vals[c],)
            ss = next_ss
        norm = ((ss[0] + ss[4]) + (ss[2] + ss[6])) + ((ss[1] + ss[5]) + (ss[3] + ss[7]))
        norm += _butterfly(norm, 2)
        norm += _butterfly(norm, 1)
        inv = tl.rsqrt(norm * (1.0 / H) + eps)
        tl.store(Inv + pid * 8 + row, inv, col == 0)
        accum = ()
        for j in tl.static_range(4 * ACC):
            accum += (zero,)
        for k in tl.static_range(0, H, 32):
            x = xs[k // 32]
            # Consume a 128-bit query vector at a time across all four
            # branches. Both halves update the same four FP32 accumulators
            # in channel order, with each normalized key rounded only once.
            for part in tl.static_range(2):
                keys = ()
                for a in tl.static_range(2):
                    v0, v1 = _unpack(x[2 * part + a])
                    keys += _unpack(_pack_pair(v0 * inv, v1 * inv))
                next_acc = ()
                for j in tl.static_range(4):
                    qptr = Q + (j * G + pid % G) * H + k + col * 8 + part * 4
                    qs = _floats4(qptr)
                    for a in tl.static_range(ACC):
                        next_acc += (accum[j * ACC + a] + keys[a] * qs[a],)
                accum = next_acc
        # Distribute the four reductions so lane i owns query i.
        parts = ()
        for j in tl.static_range(4):
            z = accum[j * ACC]
            for a in tl.static_range(1, ACC):
                z += accum[j * ACC + a]
            parts += (z,)
        x02 = tl.where(col < 2, parts[0], parts[2])
        x20 = tl.where(col < 2, parts[2], parts[0])
        x13 = tl.where(col < 2, parts[1], parts[3])
        x31 = tl.where(col < 2, parts[3], parts[1])
        even = x02 + _butterfly(x20, 2)
        odd = x13 + _butterfly(x31, 2)
        logits = tl.where(col % 2 == 0, even, odd) + _butterfly(tl.where(col % 2 == 0, odd, even), 1)
        # One softmax per column, reducing across the eight source rows.
        mx = tl.maximum(logits, _butterfly(logits, 4))
        mx = tl.maximum(mx, _butterfly(mx, 8))
        mx = tl.maximum(mx, _butterfly(mx, 16))
        e = tl.exp(logits - mx)
        total = e + _butterfly(e, 4)
        total += _butterfly(total, 8)
        total += _butterfly(total, 16)
        prob = e / total
        tl.store(Weights + (pid * 4 + col) * 8 + row, prob)
        j = row % 4
        # Transpose [source, branch] probabilities into the two
        # block-diagonal weight fragments shared with backward.
        idx = col * 8 + j
        p = _pack_pair(_shuffle(prob, idx), _shuffle(prob, idx + 4))
        p0, p1, u, v, gg = _blend_weights(Gate, p, row, col)
        # Each slice maps to one half-warp. Pair neighboring 32-channel
        # slices to issue one aligned 128-bit store per lane.
        if H % 64 == 0:
            for k in tl.static_range(0, H, 64):
                x = xs[k // 32]
                y = xs[k // 32 + 1]
                outs = ()
                for i in tl.static_range(4):
                    mix, last = _mm_mix(x[i], y[i], p0, p1, u, v)
                    outs += (_blend(mix, last, gg),)
                addr = Out + j * M * (G * H) + pid * H + k + col * 8 + (row // 4) * 32
                tl.inline_asm_elementwise(
                    "st.global.L1::evict_first.v4.b32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;",
                    "=r,l,r,r,r,r", [addr, outs[0], outs[1], outs[2], outs[3]],
                    dtype=tl.uint32, is_pure=False, pack=1,
                )
        else:
            for k in tl.static_range(0, H, 32):
                x0, x2, x1, x3 = xs[k // 32]
                y0, last0 = _mm_mix(x0, x1, p0, p1, u, v)
                y1, last1 = _mm_mix(x2, x3, p0, p1, u, v)
                out0 = _blend(y0, last0, gg)
                out1 = _blend(y1, last1, gg)
                addr = Out + j * M * (G * H) + pid * H + k + col * 8 + (row // 4) * 4
                packed = out0.to(tl.uint64) | (out1.to(tl.uint64) << 32)
                tl.store(addr.to(tl.pointer_type(tl.uint64)), packed, eviction_policy="evict_first")

    @triton.jit
    def _m3_dlogits(X, Gate, Weights, DY, DL, DGate, M, G: tl.constexpr, H: tl.constexpr):
        # One warp handles an eight-source group. Each set of four lanes
        # reads one source and a different four-channel slice of dY for
        # each branch. The warp processes 32 channels per iteration.
        # Start with the most recent forward rows and finish with
        # the first stripe consumed by the source-gradient kernel.
        pid = tl.num_programs(0) - 1 - tl.program_id(0)
        lane = tl.arange(0, 32)
        row = lane // 4
        col = lane % 4
        j = row % 4
        src = _source_rows(X, row, 8)
        w = Weights + (pid * 4 + j) * 8 + 2 * col
        p = _pack_pair(tl.load(w), tl.load(w + 1))
        p0, p1, u, v, gg = _blend_weights(Gate, p, row, col)
        acc = tl.full((32,), 0.0, tl.float32)
        a, b, c, d = acc, acc, acc, acc
        dg = acc
        # For whole 256-byte prefetch spans, expose all independent
        # loads to the scheduler. Keep each tile packed until its MMA.
        # For partial spans, interleave loads with compute as before.
        CHUNK: tl.constexpr = H if H % 128 == 0 else 32
        for base in tl.static_range(0, H, CHUNK):
            tiles = ()
            for k in tl.static_range(base, base + CHUNK, 32):
                off = pid * H + k + col * 8
                # Pair 0 and 1 use the low/high halves of K. Pairs 2 and 3
                # repeat this layout in the second row block of the MMA.
                x0, x2, x1, x3 = _xvec(src + off)
                yp = DY + j * M * (G * H) + off + (row // 4) * 4
                # Each of the four gradient branches has the same 64-byte stride.
                dy0, dy1 = tl.inline_asm_elementwise(
                    "ld.global.L2::256B.v2.b32 {$0,$1}, [$2];",
                    "=r,=r,l",
                    [yp],
                    dtype=(tl.uint32, tl.uint32),
                    is_pure=False,
                    pack=1,
                )
                tiles += ((x0, x1, x2, x3, dy0, dy1),)
            for i in tl.static_range(CHUNK // 32):
                x0, x1, x2, x3, dy0, dy1 = tiles[i]
                dm0 = _mul_pair(dy0, gg)
                dm1 = _mul_pair(dy1, gg)
                a, b, c, d = tl.inline_asm_elementwise(
                    """mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
                       {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};""",
                    "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
                    [x0, x1, x2, x3, dm0, dm1, a, b, c, d],
                    dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
                    is_pure=True,
                    pack=1,
                )
                y0, last0 = _mm_mix(x0, x1, p0, p1, u, v)
                y1, last1 = _mm_mix(x2, x3, p0, p1, u, v)
                dg += _gate_dy(y0, last0, dy0)
                dg += _gate_dy(y1, last1, dy1)
        # Only the two diagonal 8x4 blocks of dP contain corresponding
        # source/dY slices. Add them before the original BF16 rounding.
        partial = tl.where(col < 2, a + _butterfly(c, 2), _butterfly(b, 2) + d)
        dp = partial.to(tl.bfloat16).to(tl.float32)
        # Eight sources per query, with one query per lane in the quartet.
        q = (col % 2) * 2 + col // 2
        wi = (pid * 4 + q) * 8 + row
        prob = tl.load(Weights + wi)
        r = dp * prob
        r = r + _butterfly(r, 4)
        r = r + _butterfly(r, 8)
        r = r + _butterfly(r, 16)
        # The source-gradient kernel consumes all four branches together.
        # Each row has 32 FP32 dlogits and the 32 BF16 blend weights.
        # Keep the full FP32 probabilities for the softmax derivative above.
        di = row * 4 + q
        dlbase = DL + pid * 48
        tl.store(dlbase + di, prob * (dp - r))
        tl.store((dlbase + 32).to(tl.pointer_type(tl.bfloat16)) + di, prob)
        dg = dg + _butterfly(dg, 16)
        dg = dg + _butterfly(dg, 2)
        dg = dg + _butterfly(dg, 1)
        tl.store(DGate + j * (M * G) + pid, dg, (row < 4) & (col == 0))

    @triton.jit
    def _load_stats(ptr, count: tl.constexpr):
        values = ()
        for i in tl.static_range(count):
            values += (tl.load(ptr + i),)
        return values

    @triton.jit
    def _sum4(x0, x1, x2, x3, y0, y1, y2, y3):
        return x0 + y0, x1 + y1, x2 + y2, x3 + y3

    @triton.jit
    def _add_grad(x, y, PAIRED: tl.constexpr):
        # Both operands have already been rounded. Keep the sum in BF16
        # and process two channels per instruction on SM90 and newer.
        if not PAIRED:
            return x + y
        return tl.inline_asm_elementwise(
            "add.rn.bf16x2 $0, $1, $2;",
            "=r,r,r", [x, y], dtype=tl.bfloat16, is_pure=True, pack=2,
        )

    @triton.jit
    def _round_key_grad(dk, PACKED: tl.constexpr):
        # The RMS correction uses the BF16-rounded key gradient in FP32.
        # Round adjacent channels together and restore their FP32 bit patterns.
        if not PACKED:
            return dk.to(tl.bfloat16).to(tl.float32)
        return tl.inline_asm_elementwise(
            """{
                .reg .b32 pair;
                cvt.rn.bf16x2.f32 pair, $3, $2;
                shl.b32 $0, pair, 16;
                and.b32 $1, pair, 0xffff0000;
            }""",
            "=f,=f,f,f", [dk], dtype=tl.float32, is_pure=True, pack=2,
        )

    @triton.jit
    def _m3_dx(
        X, Q, Gate, Weights, Inv, DY, DL, DX, DQ, M,
        G: tl.constexpr, H: tl.constexpr, S: tl.constexpr,
        BH: tl.constexpr, BS: tl.constexpr, ROWS: tl.constexpr, PAIRED: tl.constexpr, PACKED: tl.constexpr,
    ):
        PACK: tl.constexpr = 4 if S % 4 == 0 and H > 256 else 1
        tid = tl.program_id(0)
        stride = tl.num_programs(0).to(tl.int64) * ROWS * H
        tile = tid // G
        group = tid % G
        cols = tl.arange(0, BH)
        queries = ()
        dq = ()
        for block in tl.static_range(0, H, BH):
            h = block + cols
            for j in tl.static_range(4):
                queries += (tl.load(Q + (j * G + group) * H + h, h < H, 0.).to(tl.float32),)
                dq += (tl.full((BH,), 0., tl.float32),)

        # Keep queries and their partial gradients in registers across tokens.
        for row in tl.range(0, ROWS, num_stages=1):
            pid = tid + row * tl.num_programs(0)
            if PAIRED and ROWS > 1:
                # On the final stripe suppress both the activation and
                # statistics prefetches with the same predicate.
                has_next = row + 1 < ROWS
                next_pid = pid + tl.num_programs(0)
                _prefetch(X, DY, next_pid, M, G, H, S, has_next)
                first = (tl.arange(0, 64) == 0) & has_next
                if PACKED:
                    _prefetch_line(DL + next_pid * 48, first)
                    _prefetch_line(DL + next_pid * 48 + 32, first)
                else:
                    _prefetch_line(Weights + next_pid * 4 * BS, first)
                    _prefetch_line(DL + next_pid * 4 * BS, first)
                _prefetch_line(Inv + next_pid * BS, first)
            dms = ()
            residuals = ()
            for block in tl.static_range(0, H, BH):
                h = block + cols
                off = pid * H + h
                sum_dy = tl.full((BH,), 0., tl.float32)
                sum_dm = tl.full((BH,), 0., tl.float32)
                for j in tl.static_range(4):
                    dy = tl.load(DY + j * M * (G * H) + off, h < H, 0.)
                    gate = tl.load(Gate + j).to(tl.bfloat16)
                    dm = (dy * gate).to(tl.float32)
                    sum_dy += dy
                    sum_dm += dm
                    dms += (dm,)
                residual = sum_dy.to(tl.bfloat16) - sum_dm.to(tl.bfloat16)
                residuals += (residual,)

            # Four RMSNorm corrections share one cross-warp reduction.
            # Keep dQ in source order, and limit the number of live vectors.
            for start in tl.static_range(0, S, PACK):
                # Hoist the FP32 statistics out of the channel loop.
                scales = _load_stats(Inv + pid * BS + start, PACK)
                probs = ()
                gradients = ()
                if PACKED:
                    dlbase = DL + pid * 48
                    pbase = (dlbase + 32).to(tl.pointer_type(tl.bfloat16))
                    for r in tl.static_range(PACK):
                        idx = (start + r) * 4
                        gradients += (_floats4(dlbase + idx),)
                        probs += (_load_stats(pbase + idx, 4),)
                else:
                    for j in tl.static_range(4):
                        offset = (pid * 4 + j) * BS + start
                        probs += (_load_stats(Weights + offset, PACK),)
                        gradients += (_load_stats(DL + offset, PACK),)
                dots = ()
                parts = ()
                for r in tl.static_range(PACK):
                    inv = scales[r]
                    dot = tl.full((BH,), 0., tl.float32)
                    next_dq = ()
                    keys = ()
                    dks = ()
                    dvs = ()
                    for block in tl.static_range(0, H, BH):
                        h = block + cols
                        x = tl.load(X[start + r] + pid * H + h, h < H, 0.).to(tl.float32)
                        k = x * inv
                        key = k.to(tl.bfloat16).to(tl.float32)
                        dk = tl.full((BH,), 0., tl.float32)
                        dv = tl.full((BH,), 0., tl.float32)
                        for j in tl.static_range(4):
                            if PACKED:
                                p = probs[r][j].to(tl.float32)
                                dl = gradients[r][j]
                            else:
                                p = probs[j][r].to(tl.bfloat16).to(tl.float32)
                                dl = gradients[j][r]
                            dk += dl * queries[block // BH * 4 + j]
                            dv += p * dms[block // BH * 4 + j]
                            next_dq += (dq[block // BH * 4 + j] + dl * key,)
                        dk = _round_key_grad(dk, PACKED)
                        dot += dk * k
                        keys += (k,)
                        dks += (dk,)
                        dvs += (dv.to(tl.bfloat16),)
                    dq = next_dq
                    dots += (dot,)
                    parts += ((keys, dks, dvs),)
                if PACK == 4:
                    sums = tl.reduce(dots, 0, _sum4)
                else:
                    sums = (tl.sum(dots[0], 0),)
                for r in tl.static_range(PACK):
                    inv = scales[r]
                    keys, dks, dvs = parts[r]
                    dot_mean = sums[r] * (1.0 / H)
                    for block in tl.static_range(0, H, BH):
                        h = block + cols
                        drms = inv * (dks[block // BH] - keys[block // BH] * dot_mean)
                        dx = _add_grad(drms.to(tl.bfloat16), dvs[block // BH], PAIRED)
                        if start + r == S - 1:
                            dx = _add_grad(dx, residuals[block // BH], PAIRED)
                        tl.store(DX + (start + r) * stride + pid * H + h, dx, h < H, eviction_policy="evict_first")
        for block in tl.static_range(0, H, BH):
            h = block + cols
            for j in tl.static_range(4):
                idx = ((tile * 4 + j) * G + group) * H + h
                tl.store(DQ + idx, dq[block // BH * 4 + j], h < H)

    @triton.jit
    def _m3_reduce(
        DQ, DG, QOut, GOut, D: tl.constexpr, R: tl.constexpr,
        N: tl.constexpr, BR: tl.constexpr, C: tl.constexpr, BN: tl.constexpr,
    ):
        # The four gates have many more partials than a query channel.
        # Reduce both layouts in one launch and round dgate through BF16.
        pid = tl.program_id(0)
        if pid < 4:
            acc = tl.full((BN,), 0., tl.float32)
            for block in tl.static_range(0, N, BN):
                i = block + tl.arange(0, BN)
                acc += tl.load(DG + pid * N + i, i < N, 0.)
            tl.store(GOut + pid, tl.sum(acc, 0).to(tl.bfloat16))
        else:
            r = tl.arange(0, BR)
            d = (pid - 4) * C + tl.arange(0, C)
            partial = tl.load(DQ + r[:, None] * D + d[None, :],
                              (r[:, None] < R) & (d[None, :] < D), 0.)
            tl.store(QOut + d, tl.sum(partial, 0), d < D)

    class _Launch:
        """Keep compiled metadata only. Resolve current pointers and stream on each call."""

        def __init__(self, kernel, size, args, warps=1):
            self.kernel = kernel
            self.grid = (size, 1, 1)
            self.args = args
            self.warps = warps
            self.runner = None

        def __call__(self, aligned, tensors, source_ptrs=None, scalars=()):
            if self.runner is not None and aligned:
                if source_ptrs is None:
                    self.runner(*map(torch.Tensor.data_ptr, tensors), *self.args)
                else:
                    ptrs = (x.data_ptr() if x is not None else None for x in tensors[1:])
                    self.runner(source_ptrs, *ptrs, *scalars, *self.args)
                return
            # Allow three resident warps per SM partition for the FP32 query dots.
            opts = {"maxnreg": 160} if self.kernel is _fwd_mma else {}
            compiled = self.kernel[self.grid](*tensors, *scalars, *self.args, num_warps=self.warps, **opts)
            if aligned and compiled is not None:
                first = tensors[0] if source_ptrs is None else tensors[0][0]
                self.runner = compiled_triton_runner(compiled, self.grid, first.device.index)

    @lru_cache(maxsize=64)
    def _plan(device, q_dtype, gate_dtype, shape, groups, depth, aligned):
        # Both parameter dtypes are part of the compiled kernel signature.
        b, t, d = shape
        width = d // groups
        m = b * t
        n = m * groups
        bs = triton.next_power_of_2(depth)
        bh = min(triton.next_power_of_2(width), 128)
        paired = width > 256 and torch.version.cuda is not None and torch.cuda.get_device_capability(device)[0] >= 9
        ahead = 1024 if paired and n >= 16384 else 0
        packed = paired and aligned and depth == 8 and width % 32 == 0
        if packed and q_dtype == torch.float32:
            lookahead = ahead // 2
            band = 4 if lookahead and m % 4 == 0 and lookahead % (4 * groups) == 0 else 1
            forward = _Launch(_fwd_mma, n, (groups, width, lookahead, band))
        else:
            forward = _Launch(_m3_mix, n, (groups, width, depth, bh, bs, False, ahead))
        if packed:
            dlogits = _Launch(_m3_dlogits, n, (groups, width))
        else:
            dlogits = _Launch(_m3_mix, n, (groups, width, depth, bh, bs, True, 0))

        # Accumulate partial dQ in registers over multiple tokens on large grids.
        rows = 16 if m % 16 == 0 and n >= 16384 else 1
        # Amortize the query loads and FP32 partial writes over a longer
        # stripe. Avoid a thin last wave of long-running blocks. On SM90
        # the wide packed kernel fits four two-warp CTAs per SM.
        if packed and m % 32 == 0 and n >= 32768:
            rows = 32
            if q_dtype == torch.float32 and m % 64 == 0:
                wave = 4 * device_properties(device).multi_processor_count
                blocks = n // 64
                if blocks >= 0.9 * triton.cdiv(blocks, wave) * wave:
                    rows = 64
        r = m // rows
        dx = _Launch(_m3_dx, r * groups, (groups, width, depth, bh, bs, rows, paired, packed),
                     warps=2 if width > 256 else 1)
        finalize = None
        # Limit the static reduction tile and the unrolled gate loop.
        if rows > 1 and r <= 1024 and n <= 65536:
            # With fewer query partials, use wider channel tiles. A larger
            # CTA also shortens the four long reductions over gate gradients.
            wide = rows == 64 and r <= 256
            cols, gate_tile, warps = (64, 16384, 16) if wide else (16, 4096, 4)
            finalize = _Launch(_m3_reduce, 4 + triton.cdiv(4 * d, cols),
                               (4 * d, r, n, triton.next_power_of_2(r), cols, gate_tile), warps=warps)
        backward = (m, dlogits, dx, finalize, (r, 4, groups, width), (4, n), (depth, *shape), (n, 48))
        return m, forward, (4, *shape), (n, 4, bs), (n, bs), backward


class _GroupedRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, queries, gate, eps, source_ptrs, *sources):
        q = queries.contiguous()
        gate = gate.contiguous()
        ctx.aligned = (q.data_ptr() | gate.data_ptr()) % 16 == 0
        m, forward, out_shape, w_shape, inv_shape, ctx.backward_plan = _plan(
            q.device, q.dtype, gate.dtype, sources[0].shape, q.shape[1], len(sources), ctx.aligned,
        )
        out = sources[0].new_empty(out_shape)
        weights = out.new_empty(w_shape, dtype=torch.float32)
        inv = out.new_empty(inv_shape, dtype=torch.float32)
        args = (sources, q, gate, out, weights, inv)
        if forward.kernel is _m3_mix:
            args += (None, None, None)
        forward(ctx.aligned, args, source_ptrs, (m, float(eps)))
        ctx.save_for_backward(q, gate, weights, inv, *sources)
        return out

    @staticmethod
    def backward(ctx, grad):
        # Unpacking saved tensors may change storage, strides or alignment.
        saved = ctx.saved_tensors
        ptrs = tuple(map(torch.Tensor.data_ptr, saved))
        if reduce(or_, ptrs) & 15 or not all(map(torch.Tensor.is_contiguous, saved)):
            saved = tuple(
                t if t.is_contiguous() and t.data_ptr() % 16 == 0
                else t.clone(memory_format=torch.contiguous_format)
                for t in saved
            )
            ptrs = tuple(map(torch.Tensor.data_ptr, saved))
        q, gate, weights, inv = saved[:4]
        sources = saved[4:]
        source_ptrs = ptrs[4:]
        dy = grad.contiguous()
        aligned = ctx.aligned and dy.data_ptr() % 16 == 0
        plan = ctx.backward_plan
        if ctx.aligned and not aligned:
            # Unaligned dY requires scalar-safe loads and unpacked logits.
            plan = _plan(q.device, q.dtype, gate.dtype, sources[0].shape, q.shape[1], len(sources), False)[-1]
        m, dlogits, dx_kernel, finalize, dq_shape, dg_shape, dx_shape, dl_shape = plan
        dq = weights.new_empty(dq_shape)
        dg = weights.new_empty(dg_shape)
        dx = sources[0].new_empty(dx_shape)
        if dlogits.kernel is _m3_dlogits:
            dl = weights.new_empty(dl_shape)
            dlogits(aligned, (sources, gate, weights, dy, dl, dg), source_ptrs, (m,))
        else:
            dl = torch.empty_like(weights)
            dlogits(aligned, (sources, None, gate, None, weights, None, dy, dl, dg), source_ptrs, (m, 0.))
        dx_kernel(aligned, (sources, q, gate, weights, inv, dy, dl, dx, dq), source_ptrs, (m,))
        if finalize is not None:
            q_grad = torch.empty_like(q)
            gate_grad = torch.empty_like(gate)
            finalize(aligned, (dq, dg, q_grad, gate_grad))
            return q_grad, gate_grad, None, None, *dx.unbind(0)
        return dq.sum(0).to(q.dtype), dg.sum(1).bfloat16().to(gate.dtype), None, None, *dx.unbind(0)


def m3former_read(
    queries: torch.Tensor,
    sources: Sequence[torch.Tensor],
    *,
    num_groups: int = 4,
    residual_init_gate: torch.Tensor | None = None,
    eps: float = 1e-6,
    fused: bool | None = None,
) -> torch.Tensor:
    """Read all four branches together for short gated histories."""
    if (
        (fused is None or fused is True) and residual_init_gate is not None
        and queries.ndim == 3 and queries.shape[0] == 4 and queries.shape[-1] <= 512
        and residual_init_gate.shape == (4,) and residual_init_gate.device == queries.device
        and residual_init_gate.dtype in (torch.float32, torch.bfloat16)
        and 2 <= len(sources) <= 8
        and can_use_multi_query_attnres_triton(queries, sources, num_groups=num_groups)
        and sources[0].numel() < 2**29
        and all(x.is_contiguous() for x in sources)
    ):
        source_ptrs = tuple(map(torch.Tensor.data_ptr, sources))
        if reduce(or_, source_ptrs) % 16 == 0:
            return _GroupedRead.apply(queries, residual_init_gate, eps, source_ptrs, *sources)
    mixed = multi_query_depth_attention(queries, sources, num_groups=num_groups, normalize_values=False, eps=eps, fused=fused)
    if residual_init_gate is None:
        return mixed
    latest = sources[-1].unsqueeze(0)
    g = residual_init_gate.to(mixed.dtype).view(-1, 1, 1, 1)
    return latest + g * (mixed - latest)


__all__ = ["m3former_read", "m3former_read_ref"]

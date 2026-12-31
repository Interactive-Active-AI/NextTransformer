"""mHC-lite (arXiv:2601.05732): Birkhoff convex combination of all 24 4x4 permutation matrices.

Replaces iterative Sinkhorn-Knopp normalization with an exact Birkhoff-von Neumann convex
combination over `S_4` (`|S_4| = 24`), pairing fused RMS-projected gate + `S_4` mix kernels and
sparse paired-transposition backward gathers with `flash_residuals.ops.mhc` deferred mix-write.
"""

from __future__ import annotations

import itertools
from functools import lru_cache, reduce
from operator import or_

import torch
import torch.nn.functional as F

from flash_residuals.ops.mhc import mhc_mix_write, mhc_mix_write_sum
from flash_residuals.utils.precision import HAS_TRITON, coefficient_precision, is_cuda_bf16, rms_norm_ref

_PERM_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_MAX_PERM_CACHE = 32


@torch.inference_mode(False)
def permutation_matrices_4(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return all 24 4x4 permutation matrices `[24, 4, 4]` on `(device, dtype)`."""
    key = (device, dtype)
    mat = _PERM_CACHE.get(key)
    if mat is None:
        perms = list(itertools.permutations(range(4)))
        t = torch.zeros((24, 4, 4), dtype=dtype)
        for p_idx, perm in enumerate(perms):
            for row, col in enumerate(perm):
                t[p_idx, row, col] = 1.0
        mat = t.to(device)
        if len(_PERM_CACHE) >= _MAX_PERM_CACHE:
            _PERM_CACHE.clear()
        _PERM_CACHE[key] = mat
    return mat


def mhc_lite_maps_ref(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(H_pre [B,T,4], H_post [B,T,4], H_res [B,T,4,4])` via convex combo of 24 permutation matrices."""
    b, t, n, d = streams.shape
    if n != 4:
        raise ValueError(f"mHC-lite uses 4 streams (24 permutations in S_4), got n={n}")
    flat = rms_norm_ref(streams.reshape(b, t, n * d))
    logits = coefficient_precision(flat @ projection.to(flat.dtype))
    pre_l, post_l, perm_l = logits.split((4, 4, 24), dim=-1)
    b_pre, b_post, b_perm = bias.float().split((4, 4, 24), dim=-1)
    g = gates.float()
    h_pre = torch.sigmoid(g[0] * pre_l + b_pre)
    h_post = 2.0 * torch.sigmoid(g[1] * post_l + b_post)
    perm_w = F.softmax(g[2] * perm_l + b_perm, dim=-1)  # [B, T, 24]
    perms = permutation_matrices_4(streams.device, perm_w.dtype)  # [24, 4, 4]
    h_res = torch.einsum("btp,pij->btij", perm_w, perms)
    return h_pre, h_post, h_res


if HAS_TRITON:
    import triton
    import triton.language as tl

    from flash_residuals.ops.common._launch import device_properties
    from flash_residuals.ops.common._primitives import _bf
    from flash_residuals.ops.mhc.fast import (
        _DeferredState,
        _fast_hc_write_bwd_kernel,
        _mhc_mix_write_fwd_kernel,
    )

    from ._common import compiled_triton_runner

    def _lite_permutations(device, dtype=torch.float32):
        # The matrix is constant. Reuse its storage directly on cache hits
        # so the inference-mode context is only needed to create it.
        mat = _PERM_CACHE.get((device, dtype))
        if mat is None:
            mat = permutation_matrices_4(device, dtype)
        return mat

    def _bind_lite(kernel, grid, scalars, warps, *, layout=None, fallback_scalars=None, **options):
        """Bind one kernel specialization. Only code and launch metadata persist."""
        runner = None
        if layout is not None:
            # Workspace offsets are in FP32 slots. Only relative offsets,
            # never tensor addresses, may persist between launches.
            byte_offsets = tuple(4 * offset for offset, _ in layout)
            assert all(offset % 16 == 0 for offset in byte_offsets)

        def launch(*args):
            nonlocal runner
            # Retain the owning tensors through submission. Saved-tensor hooks
            # can relocate storage, so recheck all addresses on every call.
            ptrs = tuple(map(torch.Tensor.data_ptr, args))
            aligned = not (reduce(or_, ptrs) & 15)
            if aligned and runner is not None:
                if layout is not None:
                    base = ptrs[-1]
                    ptrs = ptrs[:-1] + tuple(base + offset for offset in byte_offsets)
                runner(*ptrs, *scalars)
            else:
                if layout is not None:
                    work = args[-1]
                    args = args[:-1] + tuple(work[offset:].view(dtype) for offset, dtype in layout)
                values = scalars if aligned or fallback_scalars is None else fallback_scalars
                compiled = kernel[grid](*args, *values, num_warps=warps, **options)
                if aligned and compiled is not None:
                    runner = compiled_triton_runner(compiled, grid, args[0].device.index)

        return launch

    @triton.jit
    def _lite_project(X, P, LOGITS, RSTD, M, EPS, K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
        """Scale the small FP32 product, avoiding a full normalized stream buffer."""
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        live = rows < M
        cols = tl.arange(0, 32)
        acc = tl.full((BM, 32), 0., tl.float32)
        sq = tl.full((BM, BK), 0., tl.float32)
        for i in range(0, K, BK):
            off = i + tl.arange(0, BK)
            w = tl.load(P + off[:, None] * 32 + cols[None, :])
            x = tl.load(X + rows[:, None] * K + off[None, :], live[:, None], 0.)
            xf = x.to(tl.float32)
            sq += xf * xf
            acc = tl.dot(x, w, acc=acc)
            # Consume the accumulator before the pipeline can reuse the
            # operand tiles. With an outstanding WGMMA group on SM90 the
            # fused gate launch can otherwise produce intermittent logits.
            acc = tl.inline_asm_elementwise(
                "mov.f32 $0, $1;", "=f,f", [acc],
                dtype=tl.float32, is_pure=False, pack=1,
            )
        r = tl.rsqrt(tl.sum(sq, 1) * (1. / K) + EPS)
        tl.store(RSTD + rows, r, live)
        tl.store(LOGITS + rows[:, None] * 32 + cols[None, :], acc * r[:, None], live[:, None])

    @triton.jit
    def _lite_norm(X, NORM, RSTD, EPS, K: tl.constexpr, BK: tl.constexpr):
        row = tl.program_id(0)
        col = tl.arange(0, BK)
        off = row * K + col
        x = tl.load(X + off, col < K, 0.).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, 0) * (1. / K) + EPS)
        tl.store(RSTD + row, r)
        tl.store(NORM + off, x * r, col < K)

    @triton.jit
    def _lite_gates(LOGITS, BIAS, GATES, POST, MAT, RES, PRE, PERM, M, ROWS: tl.constexpr):
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        live = row < M
        col = tl.arange(0, 4)
        for i in tl.static_range(2):
            c = col + i * 4
            x = tl.load(LOGITS + row[:, None] * 32 + c[None, :], live[:, None], 0.).to(tl.float32)
            b = tl.load(BIAS + c)
            y = tl.sigmoid(x * tl.load(GATES + i) + b[None, :])
            if i == 0:
                tl.store(PRE + row[:, None] * 4 + col[None, :], y, live[:, None])
            else:
                tl.store(POST + row[:, None] * 4 + col[None, :], 2. * y, live[:, None])

        p = tl.arange(0, 32)
        mask = live[:, None] & (p[None, :] < 24)
        x = tl.load(LOGITS + row[:, None] * 32 + 8 + p[None, :], mask, 0.).to(tl.float32)
        bias = tl.load(BIAS + 8 + p, p < 24, -float("inf"))
        v = x * tl.load(GATES + 2) + bias[None, :]
        e = tl.exp(v - tl.max(v, axis=1)[:, None])
        if ROWS == 64:
            # The wider projection block loads eight logits per lane.
            # Preserve the four-logit groups of the 16-row gate kernel,
            # then combine groups at distances four, two and one.
            grouped = tl.reshape(e, (ROWS, 2, 2, 2, 4))
            sums = tl.sum(grouped, 4)
            denom = tl.sum(tl.sum(tl.sum(sums, 1), 1), 1)
        else:
            denom = tl.sum(e, axis=1)
        w = e / denom[:, None]
        tl.store(PERM + row[:, None] * 24 + p[None, :], w, mask)

        # Mix the 24 permutation matrices while the probabilities are live.
        j = tl.arange(0, 16)
        mat = tl.load(MAT + p[:, None] * 16 + j[None, :], p[:, None] < 24, 0.)
        if RES.dtype.element_ty == tl.bfloat16:
            mix = tl.dot(w.to(tl.bfloat16), mat.to(tl.bfloat16))
        else:
            mix = tl.dot(w, mat, input_precision="ieee")
        tl.store(RES + row[:, None] * 16 + j[None, :], mix, live[:, None])

    @triton.jit
    def _lite_project_gates(X, P, LOGITS, BIAS, GATES, POST, MAT, RES, PRE, PERM, RSTD,
                            M, EPS, K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
        # Both phases own the same token rows. Read the BF16 copy needed
        # by backward after every warp has stored its projection fragment.
        _lite_project(X, P, LOGITS, RSTD, M, EPS, K, BM, BK)
        tl.debug_barrier()
        _lite_gates(LOGITS, BIAS, GATES, POST, MAT, RES, PRE, PERM, M, BM)

    @triton.jit
    def _lite_read(X, PRE, U, M, D: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr,
                   STREAM: tl.constexpr):
        # Walk token blocks backward between the projection and the mix,
        # keeping all channel tiles of a block together to reuse L2 lines.
        tiles: tl.constexpr = (D + BD - 1) // BD
        pid = tl.program_id(0)
        row = tl.cdiv(M, BM) - 1 - pid // tiles
        tile = pid % tiles
        rows = row * BM + tl.arange(0, BM)
        cols = tile * BD + tl.arange(0, BD)
        live = rows < M
        mask = live[:, None] & (cols[None, :] < D)
        acc = tl.full((BM, BD), 0., tl.float32)
        # On SM90 the projection leaves the last stream tiles in L2.
        # Stream the rereads so these tiles and the sublayer input can
        # survive until the write.
        policy: tl.constexpr = "evict_first" if STREAM else ""
        for j in tl.static_range(4):
            x = tl.load(X + (rows[:, None] * 4 + j) * D + cols[None, :], mask, 0.,
                        eviction_policy=policy)
            p = tl.load(PRE + rows * 4 + j, live, 0.)
            acc += _bf(p)[:, None] * x.to(tl.float32)
        tl.store(U + rows[:, None] * D + cols[None, :], acc, mask)

    @triton.jit
    def _lite_add_product(x, weight, mix):
        # Keep product and sum as separate BF16 operations on both passes.
        return tl.inline_asm_elementwise(
            "{ .reg .b32 r; mul.rn.bf16x2 r, $1, $2; add.rn.bf16x2 $0, r, $3; }",
            "=r,r,r,r", [x.to(tl.bfloat16), weight, mix.to(tl.bfloat16)],
            dtype=tl.bfloat16, is_pure=True, pack=2,
        )

    @triton.jit
    def _lite_write(X, RES, OUT, POST, Y, D: tl.constexpr, BD: tl.constexpr):
        # Visit all tiles of a token together, starting where _lite_read
        # finished. Give the freshly read streams priority over the output.
        tiles: tl.constexpr = tl.cdiv(D, BD)
        pid = tl.program_id(0)
        row = pid // tiles
        col = (pid % tiles) * BD + tl.arange(0, BD)
        off = row * (4 * D) + col
        out = tl.load(OUT + row * D + col, col < D, 0.)
        x = ()
        for j in tl.static_range(4):
            x += (tl.load(X + off + j * D, col < D, 0.).to(tl.float32),)
        for i in tl.static_range(4):
            mix = tl.full((BD,), 0., tl.float32)
            for j in tl.static_range(4):
                r = tl.load(RES + row * 16 + i * 4 + j)
                mix += x[j] * _bf(r.to(tl.float32))
            p = tl.load(POST + row * 4 + i).to(tl.bfloat16)
            y = _lite_add_product(out, p, mix)
            tl.store(Y + off + i * D, y, col < D, eviction_policy="evict_first")

    @triton.jit
    def _lite_pair_product(a, b):
        return tl.inline_asm_elementwise(
            "mul.rn.bf16x2 $0, $1, $2;", "=r,r,r", [a, b],
            dtype=tl.bfloat16, is_pure=True, pack=2,
        ).to(tl.float32)

    @triton.jit
    def _lite_dwrite(G, OUT, POST, DOUT, DPOST, D: tl.constexpr, BD: tl.constexpr):
        """Differentiate both write products with the original 256-channel reduction order."""
        tl.static_assert(D % BD == 0)
        # Read the last sublayer outputs first, just after _lite_write.
        row = tl.num_programs(0) - 1 - tl.program_id(0)
        post = ()
        for j in tl.static_range(4):
            post += (tl.load(POST + row * 4 + j).to(tl.bfloat16),)
        dw0 = tl.full((), 0., tl.float32)
        dw1 = tl.full((), 0., tl.float32)
        dw2 = tl.full((), 0., tl.float32)
        dw3 = tl.full((), 0., tl.float32)
        for tile in tl.range(D // BD, loop_unroll_factor=2, num_stages=1):
            col = tile * BD + tl.arange(0, BD)
            off = row * D + col
            out = tl.load(OUT + off, eviction_policy="evict_first")
            grads = ()
            # Each incoming gradient tile is used once in this pass.
            # Keep the smaller DOUT working set hot for sublayer backward.
            for j in tl.static_range(4):
                grads += (tl.load(G + row * 4 * D + j * D + col, eviction_policy="evict_first"),)
            # Each product rounds to BF16 before the FP32 sum.
            dout = tl.full((BD,), 0., tl.float32)
            for j in tl.static_range(4):
                dout += _lite_pair_product(grads[j], post[j])
            tl.store(DOUT + off, dout)
            dw0 += tl.sum(_lite_pair_product(grads[0], out), 0)
            dw1 += tl.sum(_lite_pair_product(grads[1], out), 0)
            dw2 += tl.sum(_lite_pair_product(grads[2], out), 0)
            dw3 += tl.sum(_lite_pair_product(grads[3], out), 0)
        tl.store(DPOST + row * 4, _bf(dw0))
        tl.store(DPOST + row * 4 + 1, _bf(dw1))
        tl.store(DPOST + row * 4 + 2, _bf(dw2))
        tl.store(DPOST + row * 4 + 3, _bf(dw3))

    @triton.jit
    def _add_five(a, b, c, d, e, v, w, x, y, z):
        return a + v, b + w, c + x, d + y, e + z

    @triton.jit
    def _add_ten(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9,
                 b0, b1, b2, b3, b4, b5, b6, b7, b8, b9):
        return (a0 + b0, a1 + b1, a2 + b2, a3 + b3, a4 + b4,
                a5 + b5, a6 + b6, a7 + b7, a8 + b8, a9 + b9)

    @triton.jit
    def _lite_prefetch(X, row, D: tl.constexpr, START: tl.constexpr):
        # One lane per 128-byte line with four warps.
        line = tl.arange(0, 128) * 64 + START * D
        tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.ne.s32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.u32 $0, 0; }",
            constraints="=r,l,r", args=[X + row * 4 * D + line, (line < 4 * D).to(tl.int32)],
            dtype=tl.int32, is_pure=False, pack=1,
        )

    @triton.jit
    def _lite_map_partial(x, pos):
        # Four FP32 values per lane. Match the original per-thread
        # additions and descending XOR tree, then keep one sum per warp.
        tl.inline_asm_elementwise(
            """
            {
                .reg .u32 tid, lane, warp, ptr;
                .reg .pred leader;
                .reg .f32 a, b;
                mov.u32 tid, %tid.x;
                and.b32 lane, tid, 31;
                shr.u32 warp, tid, 5;
                setp.eq.u32 leader, lane, 0;
                add.rn.f32 a, $4, $5;
                add.rn.f32 a, a, $6;
                add.rn.f32 a, a, $7;
                shfl.sync.bfly.b32 b, a, 16, 31, -1;
                add.rn.f32 a, a, b;
                shfl.sync.bfly.b32 b, a, 8, 31, -1;
                add.rn.f32 a, a, b;
                shfl.sync.bfly.b32 b, a, 4, 31, -1;
                add.rn.f32 a, a, b;
                shfl.sync.bfly.b32 b, a, 2, 31, -1;
                add.rn.f32 a, a, b;
                shfl.sync.bfly.b32 b, a, 1, 31, -1;
                add.rn.f32 a, a, b;
                mad.lo.u32 ptr, $8, 4, warp;
                shl.b32 ptr, ptr, 2;
                mov.u32 lane, map_partials;
                add.u32 ptr, ptr, lane;
                @leader st.shared.f32 [ptr], a;
                mov.f32 $0, a;
                mov.f32 $1, a;
                mov.f32 $2, a;
                mov.f32 $3, a;
            }
            """,
            "=f,=f,=f,=f,f,f,f,f,r,r,r,r", [x, pos],
            dtype=tl.float32, is_pure=False, pack=4,
        )

    @triton.jit
    def _lite_finish_maps(DPRE, DRES, row):
        # All 20 columns share one barrier. Combine the four warp sums
        # in the same (0 + 2) + (1 + 3) order as the block reduction.
        tl.debug_barrier()
        col = tl.arange(0, 128)
        sums = tl.inline_asm_elementwise(
            """
            {
                .reg .u32 ptr, off;
                .reg .f32 a, b, c, d;
                mov.u32 ptr, map_partials;
                shl.b32 off, $1, 4;
                add.u32 ptr, ptr, off;
                ld.shared.v4.f32 {a,b,c,d}, [ptr];
                add.rn.f32 a, a, c;
                add.rn.f32 b, b, d;
                add.rn.f32 $0, a, b;
            }
            """,
            "=f,r", [tl.minimum(col, 19)], dtype=tl.float32, is_pure=False, pack=1,
        )
        tl.store(DPRE + row * 4 + col, sums, col < 4)
        tl.store(DRES + row * 16 + col - 4, _bf(sums), (col >= 4) & (col < 20))

    @triton.jit
    def _lite_dmaps(X, DU, DY, PRE, RES, DX, DPRE, DRES, D: tl.constexpr, BD: tl.constexpr,
                    MIX: tl.constexpr, INTERLEAVE: tl.constexpr, WARP_MAPS: tl.constexpr):
        """Compute dpre and dres together, reusing the four streams across all five dot products."""
        # Traverse token blocks from the end of the batch.
        row = tl.num_programs(0) - 1 - tl.program_id(0)
        if INTERLEAVE:
            # _lite_dual starts each 512-row chunk at its low end. Finish
            # the low 256 rows of four chunks together to keep X and DX
            # in L2 for the first projection gradient blocks.
            block = row // 2048 * 2048
            within = row % 2048
            chunk = (within // 256) % 4
            stripe = within // 1024
            row = block + chunk * 512 + stripe * 256 + within % 256
        col = tl.arange(0, BD)
        off = row * 4 * D + col
        NT: tl.constexpr = (D + BD - 1) // BD
        # The warp-local path needs only the first stream in registers.
        # Request the other streams from L2 before loading the gradients.
        STAGE: tl.constexpr = 1 if WARP_MAPS else (2 if MIX and D == 3 * BD else 0)
        if WARP_MAPS:
            tl.static_assert(BD == 4 * 32 * 4 and NT == 3)
            # Four sums for each of 4 pre and 16 residual coefficients.
            tl.inline_asm_elementwise(
                ".shared .align 16 .b8 map_partials[320]; mov.u32 $0, $1;",
                "=r,r", [row], dtype=tl.int32, is_pure=False, pack=1,
            )
        if STAGE > 0:
            _lite_prefetch(X, row, D, STAGE)
        grad = ()
        for t in tl.static_range(NT):
            c = col + t * BD
            grad += (tl.load(DU + row * D + c, c < D, 0.).to(tl.float32),)
            for i in tl.static_range(4):
                grad += (tl.load(DY + off + t * BD + i * D, c < D, 0.).to(tl.float32),)
        if MIX and STAGE == 0:
            _lite_prefetch(X, row, D, 0)
        staged = ()
        for j in tl.static_range(STAGE):
            for t in tl.static_range(NT):
                staged += (tl.load(X + off + j * D + t * BD),)
        # The two-stream fallback combines ten sums in one inter-warp
        # reduction without changing the order of additions in each dot.
        GROUP: tl.constexpr = 2 if STAGE == 2 else 1
        for start in tl.static_range(0, 4, GROUP):
            together = ()
            for j in tl.static_range(start, start + GROUP):
                zero = tl.full((BD,), 0., tl.float32)
                sums = (zero, zero, zero, zero, zero)
                for t in tl.static_range(NT):
                    if j < STAGE:
                        x = staged[j * NT + t].to(tl.float32)
                    else:
                        x = tl.load(X + off + j * D + t * BD, col + t * BD < D, 0.).to(tl.float32)
                    partial = ()
                    for i in tl.static_range(5):
                        partial += (sums[i] + x * grad[t * 5 + i],)
                    sums = partial
                if MIX:
                    # Reuse the upstream gradients before the inter-warp reduction.
                    # Preserve the separate BF16 rounding of read, mix and their sum.
                    pre = tl.load(PRE + row * 4 + j).to(tl.bfloat16)
                    h = ()
                    for i in tl.static_range(4):
                        h += (_bf(tl.load(RES + row * 16 + i * 4 + j).to(tl.float32)),)
                    for t in tl.static_range(NT):
                        mix = tl.full((BD,), 0., tl.float32)
                        for i in tl.static_range(4):
                            mix += grad[t * 5 + i + 1] * h[i]
                        result = _lite_add_product(grad[t * 5], pre, mix)
                        tl.store(DX + off + j * D + t * BD, result, col + t * BD < D)
                together += sums
            if WARP_MAPS:
                for i in tl.static_range(5):
                    _lite_map_partial(together[i], tl.full((BD,), start + i * 4, tl.int32))
            else:
                if GROUP == 2:
                    dots = tl.reduce(together, 0, _add_ten)
                else:
                    dots = tl.reduce(together, 0, _add_five)
                for stream in tl.static_range(GROUP):
                    tl.store(DPRE + row * 4 + start + stream, dots[stream * 5])
                    for i in tl.static_range(4):
                        tl.store(DRES + row * 16 + i * 4 + start + stream, _bf(dots[stream * 5 + i + 1]))
        if WARP_MAPS:
            _lite_finish_maps(DPRE, DRES, row)

    @triton.jit
    def _lite_dual(X, PROJ, DX, DL, COEFF, DP, M, K: tl.constexpr,
                   BM: tl.constexpr, BK: tl.constexpr, STEPS: tl.constexpr):
        """Accumulate dP and finish the input gradient over the same stream tiles."""
        tl.static_assert(K % BK == 0)
        pid = tl.program_id(0)
        chunk = tl.program_id(1)
        cols = pid * BK + tl.arange(0, BK)
        c = tl.arange(0, 32)
        w = tl.load(PROJ + cols[:, None] * 32 + c[None, :])
        dp = tl.full((BK, 32), 0., tl.float32)
        for j in range(STEPS):
            rows = (chunk * STEPS + j) * BM + tl.arange(0, BM)
            live = rows < M
            off = rows[:, None] * K + cols[None, :]
            dl = tl.load(DL + rows[:, None] * 32 + c[None, :], live[:, None], 0.)
            x = tl.load(X + off, live[:, None], 0., eviction_policy="evict_first")
            dp += tl.dot(tl.trans(x), dl)
            g = tl.dot(dl, tl.trans(w))
            coeff = tl.load(COEFF + rows, live, 0.)
            cur = tl.load(DX + off, live[:, None], 0., eviction_policy="evict_first")
            update = g - x.to(tl.float32) * coeff[:, None]
            # The direct gradient is already BF16. Round the projection
            # update once, then add each pair at the BF16 output precision.
            out = tl.inline_asm_elementwise(
                "add.rn.bf16x2 $0, $1, $2;", "=r,r,r",
                [cur, update.to(tl.bfloat16)], dtype=tl.bfloat16, is_pure=True, pack=2,
            )
            tl.store(DX + off, out, live[:, None])
        tl.store(DP + (chunk * K + cols[:, None]) * 32 + c[None, :], dp)

    @triton.jit
    def _lite_perm_grad(PERM, DRES, M):
        """Differentiate adjacent S4 permutations together for a 32-row gate block."""
        # Order each half-block as even rows then odd rows. Each lane
        # accumulates rows 0, 1, 16, 17 (plus its own offset), matching
        # the bias reduction order of the dense FP32 dot.
        lane = tl.arange(0, 32)
        row = tl.program_id(0) * 32 + (lane // 16) * 16 + (lane % 8) * 2 + (lane // 8) % 2
        off = row[:, None] * 24 + lane[None, :]
        w = tl.load(PERM + off, (row[:, None] < M) & (lane[None, :] < 24), 0.)
        dr = tl.load(DRES + row[:, None] * 16 + tl.arange(0, 16)[None, :], row[:, None] < M, 0.)

        # itertools.permutations lists (a,b,c,d) next to (a,b,d,c).
        # Select b among the three remaining columns, then c as the
        # first unused column. The four padded pairs have zero weight.
        pair = tl.arange(0, 16)
        rank = tl.where(pair < 12, pair, 0)
        a = rank // 3
        rem = rank % 3
        b = rem + (rem >= a).to(tl.int32)
        c = (tl.minimum(a, b) == 0).to(tl.int32)
        c += (c == tl.maximum(a, b)).to(tl.int32)
        d = 6 - a - b - c

        # Each permutation selects one dRES entry from each matrix row.
        idx = tl.full((32, 1), 0, tl.int32)
        ab = tl.gather(dr, idx + a[None, :], 1) + tl.gather(dr, idx + 4 + b[None, :], 1)
        even = ab + tl.gather(dr, idx + 8 + c[None, :], 1) + tl.gather(dr, idx + 12 + d[None, :], 1)
        odd = ab + tl.gather(dr, idx + 8 + d[None, :], 1) + tl.gather(dr, idx + 12 + c[None, :], 1)
        w0, w1 = tl.split(tl.reshape(w, (32, 16, 2)))
        # Keep the FP32 pairwise FMA and butterfly order of the dense path.
        center = tl.sum(tl.fma(even, w0, odd * w1), 1)
        grads = tl.join(w0 * (even - center[:, None]), w1 * (odd - center[:, None]))
        db = tl.reshape(tl.sum(grads, 0), (32,))
        dl = tl.reshape(tl.permute(tl.reshape(grads, (2, 2, 8, 32)), (0, 2, 1, 3)), (32, 32))
        return dl, db

    @triton.jit
    def _lite_dgates(LOGITS, GATES, PRE, DPOST, DRES, MAT,
                     DPRE, DLOGITS, PARTIAL, COEFF, M, K: tl.constexpr, ROWS: tl.constexpr, NEED_DOT: tl.constexpr,
                     RAW: tl.constexpr, SPARSE: tl.constexpr):
        pid = tl.program_id(0)
        row = pid * ROWS + tl.arange(0, ROWS)
        live = row < M
        col = tl.arange(0, 4)
        POST = PRE + 4 * M
        PERM = PRE + 8 * M
        RSTD = PRE + 32 * tl.cast(M, tl.int64)
        # For Z = r * (X @ proj), <Z, dZ> gives the RMS correction.
        # Accumulate it in FP32 over 32 logits and store r * dZ for both
        # matrix products, avoiding a normalized copy of the streams.
        dot = tl.full((ROWS,), 0., tl.float32)
        if RAW:
            r = tl.load(RSTD + row, live, 0.)
        idx = row[:, None] * 4 + col[None, :]
        for i in tl.static_range(2):
            if i == 0:
                y = tl.load(PRE + idx, live[:, None], 0.)
                dy = tl.load(DPRE + idx, live[:, None], 0.).to(tl.float32)
            else:
                y = 0.5 * tl.load(POST + idx, live[:, None], 0.)
                dy = 2. * tl.load(DPOST + idx, live[:, None], 0.).to(tl.float32)
            dv = dy * y * (1. - y)
            c = col + i * 4
            k = row[:, None] * 32 + c[None, :]
            x = tl.load(LOGITS + k, live[:, None], 0.).to(tl.float32)
            dz = dv * tl.load(GATES + i)
            if RAW:
                tl.store(DLOGITS + k, _bf(dz) * r[:, None], live[:, None])
            else:
                tl.store(DLOGITS + k, dz, live[:, None])
            if NEED_DOT:
                dot += tl.sum(x * _bf(dz), 1)
            tl.store(PARTIAL + pid * 35 + c, tl.sum(dv, axis=0))
            tl.store(PARTIAL + pid * 35 + 32 + i, tl.sum(dv * x))

        p = tl.arange(0, 32)
        mask = live[:, None] & (p[None, :] < 24)
        if SPARSE and DRES.dtype.element_ty == tl.float32:
            dl, db = _lite_perm_grad(PERM, DRES, M)
        else:
            off = row[:, None] * 24 + p[None, :]
            w = tl.load(PERM + off, mask, 0.)
            j = tl.arange(0, 16)
            mat = tl.load(MAT + p[:, None] * 16 + j[None, :], p[:, None] < 24, 0.)
            dr = tl.load(DRES + row[:, None] * 16 + j[None, :], live[:, None], 0.)
            if DRES.dtype.element_ty == tl.bfloat16:
                dw = _bf(tl.dot(dr, tl.trans(mat).to(tl.bfloat16)))
            else:
                dw = tl.dot(dr, tl.trans(mat), input_precision="ieee")
            dl = w * (dw - tl.sum(w * dw, axis=1)[:, None])
            db = tl.sum(dl, 0)
        off_l = row[:, None] * 32 + 8 + p[None, :]
        v = tl.load(LOGITS + off_l, mask, 0.).to(tl.float32)
        dz = dl * tl.load(GATES + 2)
        if RAW:
            tl.store(DLOGITS + off_l, _bf(dz) * r[:, None], mask)
        else:
            tl.store(DLOGITS + off_l, dz, mask)
        if NEED_DOT:
            dot += tl.sum(v * _bf(dz), 1)
            # All projection tiles of this row use the same RMS correction.
            tl.store(COEFF + row, (r * r) * (dot * (1. / K)), live)
        tl.store(PARTIAL + pid * 35 + 8 + p, db, p < 24)
        tl.store(PARTIAL + pid * 35 + 32 + 2, tl.sum(dl * v))

    @triton.jit
    def _lite_dx(X, RSTD, DNORM, DU, DY, PRE, RES, DX, D: tl.constexpr, BD: tl.constexpr):
        """Three-way channel tiling keeps all lanes active for non-power-of-two widths."""
        row = tl.program_id(0)
        col = tl.arange(0, BD)
        off = row * 4 * D + col
        r = tl.load(RSTD + row)
        dot = tl.full((BD,), 0., tl.float32)
        norm = ()
        dn = ()
        NT: tl.constexpr = (D + BD - 1) // BD
        for t in tl.static_range(NT):
            for j in tl.static_range(4):
                k = off + j * D + t * BD
                n = tl.load(X + k, col + t * BD < D, 0.).to(tl.float32) * r
                g = tl.load(DNORM + k, col + t * BD < D, 0.).to(tl.float32)
                dot += n * g
                norm += (n,)
                dn += (g,)
        mean = tl.sum(dot, 0) * (1. / (4 * D))
        for t in tl.static_range(NT):
            du = tl.load(DU + row * D + col + t * BD, col + t * BD < D, 0.).to(tl.float32)
            dy = ()
            for i in tl.static_range(4):
                dy += (tl.load(DY + off + i * D + t * BD, col + t * BD < D, 0.).to(tl.float32),)
            for j in tl.static_range(4):
                dnorm = r * (dn[t * 4 + j] - norm[t * 4 + j] * mean)
                read = _bf(tl.load(PRE + row * 4 + j)) * du
                mix = tl.full((BD,), 0., tl.float32)
                for i in tl.static_range(4):
                    h = _bf(tl.load(RES + row * 16 + i * 4 + j).to(tl.float32))
                    mix += dy[i] * h
                dx = _bf(_bf(mix) + _bf(read)) + _bf(dnorm)
                tl.store(DX + off + j * D + t * BD, dx, col + t * BD < D)

    @triton.jit
    def _lite_mma_dx(X, DL, PROJ, COEFF, DU, DY, PRE, RES, DX, M,
                     D: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr,
                     PAIR: tl.constexpr):
        """Fuse the projection gradient with the two direct stream gradients."""
        # Four neighboring programs share the same upstream gradients via L2.
        rows = tl.program_id(0) // 4 * BM + tl.arange(0, BM)
        cols = tl.program_id(1) * BD + tl.arange(0, BD)
        live = rows < M
        k = tl.arange(0, 32)
        off = rows[:, None] * 4 * D + cols[None, :]
        coeff = tl.load(COEFF + rows, live, 0.)
        dl = tl.load(DL + rows[:, None] * 32 + k[None, :], live[:, None], 0.)
        du = tl.load(DU + rows[:, None] * D + cols[None, :], live[:, None], 0.)
        dy = ()
        for i in tl.static_range(4):
            dy += (tl.load(DY + off + i * D, live[:, None], 0.).to(tl.float32),)
        j = tl.program_id(0) % 4
        w = tl.load(PROJ + (cols + j * D)[:, None] * 32 + k[None, :])
        g = tl.dot(dl, tl.trans(w))
        x = tl.load(X + off + j * D, live[:, None], 0.).to(tl.float32)
        # dl already includes the reciprocal RMS from the forward pass.
        dnorm = g - x * coeff[:, None]
        pre = tl.load(PRE + rows * 4 + j, live, 0.).to(tl.bfloat16)
        if PAIR:
            # Round the product once, exactly as in the scalar read path.
            read = tl.inline_asm_elementwise(
                "mul.rn.bf16x2 $0, $1, $2;", "=r,r,r", [du, pre[:, None]],
                dtype=tl.bfloat16, is_pure=True, pack=2,
            )
        else:
            read = pre.to(tl.float32)[:, None] * du.to(tl.float32)
        mix = tl.full((BM, BD), 0., tl.float32)
        for i in tl.static_range(4):
            h = _bf(tl.load(RES + rows * 16 + i * 4 + j, live, 0.).to(tl.float32))
            mix += dy[i] * h[:, None]
        # These three terms each round once to BF16 before the two adds.
        if PAIR:
            dx = tl.inline_asm_elementwise(
                "{ .reg .b32 p; add.rn.bf16x2 p, $1, $2; add.rn.bf16x2 $0, p, $3; }",
                "=r,r,r,r", [mix.to(tl.bfloat16), read, dnorm.to(tl.bfloat16)],
                dtype=tl.bfloat16, is_pure=True, pack=2,
            )
        else:
            dx = _bf(_bf(mix) + _bf(read)) + _bf(dnorm)
        tl.store(DX + off + j * D, dx, live[:, None])

    @triton.jit
    def _lite_finish(DP, DB, DG, DP_SRC, PARTIAL, N, BLOCKS,
                     TILE: tl.constexpr, ROWS: tl.constexpr, CHUNKS: tl.constexpr):
        """Restore the FP32 projection gradient and reduce bias and gate partials."""
        pid = tl.program_id(0)
        if pid < 35:
            rows = tl.arange(0, ROWS)
            x = tl.load(PARTIAL + rows * 35 + pid, rows < BLOCKS, 0.)
            total = tl.sum(x, 0)
            if pid < 32:
                tl.store(DB + pid, total)
            else:
                tl.store(DG + (pid - 32), total)
        else:
            off = (pid - 35) * TILE + tl.arange(0, TILE)
            if CHUNKS:
                # Assign each projection weight to a single lane. Preserve
                # the four-warp reduction order without a shared-memory exchange.
                groups = ()
                for j in tl.static_range(4):
                    subtotal = tl.full((TILE,), 0., tl.float32)
                    for k in tl.static_range(j, CHUNKS, 4):
                        subtotal += tl.load(DP_SRC + k * N + off)
                    groups += (subtotal,)
                v = _bf((groups[0] + groups[2]) + (groups[1] + groups[3]))
            else:
                v = tl.load(DP_SRC + off, off < N, 0.)
            tl.store(DP + off, v, off < N)

    class _LitePlan:
        """Fixed launch shapes for the paired read and write, including their derivatives."""

        def __init__(self, device, shape, autocast):
            b, t, _, d = shape
            m = b * t
            self.device = device
            self.m = m
            self.d = d
            self.post_shape = (b, t, 4)
            self.res_shape = (b, t, 4, 4)
            self.u_shape = (b, t, d)
            self.autocast = autocast
            self.fused_proj = m >= 64 and d % 64 == 0
            eps = torch.finfo(torch.float32).eps
            bd = triton.next_power_of_2(d)
            if 4 * d == 3 * bd:
                bd //= 4
            # The read and map kernels consume pre directly at the start
            # of the FP32 allocation. Logits retain their own BF16 storage.
            pre = (0, torch.float32)
            perm = (8 * m, torch.float32)
            rstd = (32 * m, torch.float32)
            self.saved_size = 33 * m
            self.post_stride = (4 * t, 4, 1)
            self.post_offset = 4 * m
            self.project_gates = False
            paired = False
            if self.fused_proj:
                grid_m = triton.cdiv(m, 64)
                major = torch.cuda.get_device_capability(device)[0] if torch.version.cuda is not None else 0
                paired = major >= 9
                self.project_gates = major == 9 and d >= 1024 and grid_m <= 256
                options = {}
                if self.project_gates:
                    # Six stages need 128 KiB per block on SM90. Use them
                    # only when one resident block per SM covers the grid.
                    sms = device_properties(device).multi_processor_count
                    options["num_stages"] = 6 if grid_m <= sms else 5
                kernel = _lite_project_gates if self.project_gates else _lite_project
                layout = (pre, perm, rstd) if self.project_gates else (rstd,)
                self.project = _bind_lite(kernel, (grid_m, 1, 1), (m, eps, 4 * d, 64, 128), 4,
                                          layout=layout, **options)
                self.dx = _bind_lite(_lite_mma_dx, (4 * grid_m, d // 64, 1), (m, d, 64, 64, paired), 4)
            else:
                self.norm = _bind_lite(_lite_norm, (m, 1, 1), (eps, 4 * d, triton.next_power_of_2(4 * d)), 4,
                                       layout=(rstd,))
                self.dx = _bind_lite(_lite_dx, (m, 1, 1), (d, bd), 8)
            if not self.project_gates:
                self.gates = _bind_lite(_lite_gates, (triton.cdiv(m, 16), 1, 1), (m, 16), 4,
                                        layout=(pre, perm))
            self.read = _bind_lite(_lite_read, (triton.cdiv(m, 2) * triton.cdiv(d, 512), 1, 1),
                                   (m, d, 2, 512, self.project_gates), 4)
            if paired:
                self.write = _bind_lite(_lite_write, (m * triton.cdiv(d, 512), 1, 1), (d, 512), 4)
            else:
                self.write = _bind_lite(_mhc_mix_write_fwd_kernel, (triton.cdiv(m, 2), triton.cdiv(d, 512), 1),
                                        (m, 4, d, 2, 512, False), 4)
            self.dwrite = {
                (y, p): _bind_lite(_fast_hc_write_bwd_kernel, (m, 1, 1), (m, 4, d, 1, 256, y, p), 1)
                for y, p in ((True, True), (True, False), (False, True))
            }
            if paired and d % 256 == 0:
                self.dwrite[True, True] = _bind_lite(_lite_dwrite, (m, 1, 1), (d, 256), 1)
            self.dmaps = _bind_lite(_lite_dmaps, (m, 1, 1), (d, bd, False, False, False), 2)
            blocks = triton.cdiv(m, 32)
            self.blocks = blocks
            self.dgates = tuple(
                _bind_lite(_lite_dgates, (blocks, 1, 1), (m, 4 * d, 32, need_dot, self.fused_proj, False), 4)
                for need_dot in (False, True)
            )
            n = 4 * d * 32
            self.finish = _bind_lite(_lite_finish, (35 + triton.cdiv(n, 512), 1, 1),
                                     (n, blocks, 512, triton.next_power_of_2(blocks), 0), 2)
            # Keep the FP32 projection workspace bounded and use the single-product
            # kernels for short inputs and when either derivative is unnecessary.
            self.chunks = triton.cdiv(m, 512)
            self.joint = self.fused_proj and paired and d >= 512 and m >= 1024 and self.chunks <= 32
            if self.joint:
                # Only permute complete groups of four chunks.
                interleave = m % 2048 == 0 and d >= 1024
                # dP partials overwrite both temporary map gradients. The
                # suffix holds 32 BF16 logits and one FP32 RMS coefficient
                # per token followed by the bias and gate reductions.
                fp, bf = torch.float32, torch.bfloat16
                parts = (0, fp)
                dres = (0, bf if autocast else fp)
                dpre = (16 * m, bf)
                size = self.chunks * n
                dl = (size, bf)
                coeff = (size + 16 * m, fp)
                partial = (size + triton.cdiv(17 * m, 4) * 4, fp)
                self.work_size = partial[0] + blocks * 35
                # A misaligned input can change the lane layout and hence
                # the FP32 summation order. Keep the generic path for it.
                warp_maps = major == 9 and d == 3 * bd and bd == 4 * 32 * 4
                mix_args = (d, bd, True, interleave)
                self.mix = _bind_lite(_lite_dmaps, (m, 1, 1), (*mix_args, warp_maps), 4,
                                      layout=(dpre, dres), fallback_scalars=(*mix_args, False))
                sparse = major == 9 and not autocast and hasattr(tl, "gather")
                self.joint_gates = _bind_lite(_lite_dgates, (blocks, 1, 1), (m, 4 * d, 32, True, True, sparse), 4,
                                              layout=(dpre, dl, partial, coeff))
                self.dual = _bind_lite(_lite_dual, (4 * d // 128, self.chunks, 1),
                                       (m, 4 * d, 64, 128, 8), 4, layout=(dl, coeff, parts))
                self.reduce = _bind_lite(_lite_finish, (35 + n // 128, 1, 1),
                                         (n, blocks, 128, triton.next_power_of_2(blocks), self.chunks), 4,
                                         layout=(parts, partial))

    # The fast path fixes activation, projected weight and logit dtypes to BF16.
    # Only the permutation result and its derivative vary with autocast.
    _lite_plan = lru_cache(maxsize=32)(_LitePlan)

    class _LiteRead(torch.autograd.Function):
        """Pair with the mHC deferred write so the mix and pre-read share their backward."""

        @staticmethod
        def forward(ctx, streams, projection, bias, gates, plan):
            ctx.plan = plan
            m, d = plan.m, plan.d
            saved = bias.new_empty(plan.saved_size)
            proj = projection.to(streams.dtype)
            if plan.fused_proj:
                norm = None
                logits = streams.new_empty((m, 32))
                if not plan.project_gates:
                    plan.project(streams, proj, logits, saved)
            else:
                norm = streams.new_empty((m, 4 * d))
                plan.norm(streams, norm, saved)
                logits = norm @ proj
            post = saved.as_strided(plan.post_shape, plan.post_stride, plan.post_offset)
            mat = _lite_permutations(plan.device)
            # The reference matmul autocasts to BF16 when enabled.
            res = (streams if plan.autocast else bias).new_empty(plan.res_shape)
            if plan.project_gates:
                plan.project(streams, proj, logits, bias, gates, post, mat, res, saved)
            else:
                plan.gates(logits, bias, gates, post, mat, res, saved)
            u = streams.new_empty(plan.u_shape)
            plan.read(streams, saved, u)
            if plan.fused_proj or not ctx.needs_input_grad[1]:
                ctx.save_for_backward(streams, proj, gates, logits, saved, res)
            else:
                ctx.save_for_backward(streams, proj, gates, logits, saved, res, norm)
            ctx.proj_dtype = projection.dtype
            ctx.set_materialize_grads(False)
            return u, streams.view_as(streams), res, post

        @staticmethod
        def backward(ctx, du, dy, dres_direct, dpost):
            streams, proj, gates, logits, saved, res, *norm = map(torch.Tensor.contiguous, ctx.saved_tensors)
            plan = ctx.plan
            m, d = plan.m, plan.d
            du = du.contiguous() if du is not None else streams.new_zeros(plan.u_shape)
            # The paired write passes dy via the private alias. A fallback
            # write differentiates res and streams itself instead.
            dy = dy.contiguous() if dy is not None else torch.zeros_like(streams)
            dpost = dpost.contiguous() if dpost is not None else saved.new_zeros(plan.post_shape)
            mat = _lite_permutations(plan.device)
            if (plan.joint and ctx.needs_input_grad[0] and ctx.needs_input_grad[1]
                    and ctx.proj_dtype == torch.float32):
                work = gates.new_empty(plan.work_size)
                dx = torch.empty_like(streams)
                plan.mix(streams, du, dy, saved, res, dx, work)
                if dres_direct is not None:
                    dres = dres_direct.contiguous()
                else:
                    dres = work.view(torch.bfloat16) if plan.autocast else work
                plan.joint_gates(logits, gates, saved, dpost, dres, mat, work)
                # Add the projection contribution to the direct gradient in place.
                plan.dual(streams, proj, dx, work)
                dp = gates.new_empty((4 * d, 32))
                db = gates.new_empty(32)
                dg = torch.empty_like(gates)
                plan.reduce(dp, db, dg, work)
                return dx, dp, db, dg, None

            dpre = streams.new_empty((m, 4))
            dres = res.new_empty((m, 16))
            plan.dmaps(streams, du, dy, saved, res, streams, dpre, dres)
            if dres_direct is not None:
                dres = dres_direct.contiguous().view(m, 16)
            dlogits = torch.empty_like(logits)
            blocks = plan.blocks
            use_mma = ctx.needs_input_grad[0] and plan.fused_proj
            coeff = gates.new_empty(m) if use_mma else saved
            partial = gates.new_empty((blocks, 35))
            plan.dgates[use_mma](logits, gates, saved, dpost, dres,
                                 mat, dpre, dlogits, partial, coeff)
            dx = dp = None
            if ctx.needs_input_grad[1]:
                x = streams.view(m, 4 * d) if plan.fused_proj else norm[0]
                dp = x.T @ dlogits
            if dp is not None and ctx.proj_dtype == torch.float32 and blocks <= 1024:
                dp_bf = dp
                dp = gates.new_empty(dp_bf.shape)
                db = gates.new_empty(32)
                dg = torch.empty_like(gates)
                plan.finish(dp, db, dg, dp_bf, partial)
                del dp_bf  # The full stream gradient is allocated next.
            else:
                if dp is not None:
                    dp = dp.to(ctx.proj_dtype)
                db, dg = partial.sum(0).split((32, 3))
            if use_mma:
                dx = torch.empty_like(streams)
                plan.dx(streams, dlogits, proj, coeff, du, dy, saved, res, dx)
            elif ctx.needs_input_grad[0]:
                dnorm = F.linear(dlogits, proj)
                dx = torch.empty_like(streams)
                plan.dx(streams, saved[32 * m:], dnorm, du, dy, saved, res, dx)
            return dx, dp, db, dg, None

    class _LiteWrite(torch.autograd.Function):
        """Replay the mHC write kernels and pass the incoming gradient to _LiteRead."""

        @staticmethod
        def forward(ctx, alias, res, output, post, plan):
            ctx.plan = plan
            y = torch.empty_like(alias)
            output = output.contiguous()
            plan.write(alias, res, output, post, y)
            ctx.save_for_backward(output, post)
            return y

        @staticmethod
        def backward(ctx, dy):
            output, post = ctx.saved_tensors
            dy = dy.contiguous()
            need_s, _, need_y, need_post, _ = ctx.needs_input_grad
            dout = torch.empty_like(output, memory_format=torch.contiguous_format) if need_y else output
            dpost = torch.empty_like(post, memory_format=torch.contiguous_format) if need_post else post
            if need_y or need_post:
                ctx.plan.dwrite[need_y, need_post](dy, output.contiguous(), post.contiguous(), dout, dpost)
            return dy if need_s else None, None, dout if need_y else None, dpost if need_post else None, None


def _can_fuse_lite(streams, projection, bias, gates):
    if not (HAS_TRITON and is_cuda_bf16(streams) and streams.ndim == 4 and streams.is_contiguous()):
        return False
    b, t, n, d = streams.shape
    return (
        n == 4 and 0 < d <= 2048 and d % 4 == 0 and b * t > 0 and streams.numel() < 2**31
        and streams.device.index == torch.cuda.current_device()
        and projection.device == bias.device == gates.device == streams.device
        and projection.shape == (4 * d, 32) and bias.shape == (32,) and gates.shape == (3,)
        and projection.dtype in (torch.float32, torch.bfloat16)
        and bias.dtype == gates.dtype == torch.float32
        and projection.is_contiguous() and bias.is_contiguous() and gates.is_contiguous()
        and (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") == torch.bfloat16)
    )


def mhc_lite_step(
    streams: torch.Tensor,
    sublayer_fn,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    *,
    final_sum: bool = False,
    fused: bool | None = None,
) -> torch.Tensor:
    """One mHC-lite sublayer step reusing `mhc_mix_write` / `mhc_mix_write_sum`."""
    if fused is not False and _can_fuse_lite(streams, projection, bias, gates):
        plan = _lite_plan(streams.device, streams.shape, torch.is_autocast_enabled("cuda"))
        u, alias, res, post = _LiteRead.apply(streams, projection, bias, gates, plan)
        y = sublayer_fn(u)
        # The paired read creates both maps with the plan's layout and dtype.
        # Only the sublayer result and current device can change between calls.
        if (not final_sum and plan.d >= 512 and is_cuda_bf16(y) and y.shape == plan.u_shape
                and y.device == plan.device and torch.cuda.current_device() == plan.device.index):
            return _LiteWrite.apply(alias, res, y, post, plan)
        state = _DeferredState(streams, res, alias)
    else:
        pre, post, res = mhc_lite_maps_ref(streams, projection, bias, gates)
        u = torch.einsum("btj,btjd->btd", pre.to(streams.dtype), streams)
        state = (streams, res)
        y = sublayer_fn(u)
    write = mhc_mix_write_sum if final_sum else mhc_mix_write
    return write(state, y, post, fused=fused)


__all__ = ["mhc_lite_maps_ref", "mhc_lite_step", "permutation_matrices_4"]

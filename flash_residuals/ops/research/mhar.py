"""MHAR (arXiv:2607.27230): Multi-Head Attention Residuals.

Partitions channels into `heads` independent groups, each computing depth attention
over historical layers. Small heads can attend to the entire history in one kernel.
When `heads=1`, reduces identically to standard AttnRes.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import torch

from flash_residuals.ops.attnres import (
    multi_query_depth_attention,
    multi_query_depth_attention_ref,
)
from flash_residuals.utils.precision import HAS_TRITON


if HAS_TRITON:
    import triton
    import triton.language as tl

    from ._common import _HistoryLaunch

    @triton.jit
    def _select8(values, lane):
        # Each half-warp holds all eight coefficients for one head.
        # A balanced selection tree shares the same three lane predicates
        # across weights, inverse RMS and the RMS gradient correction.
        pairs = ()
        for i in tl.static_range(4):
            pairs += (tl.where((lane & 1) == 0, values[2 * i][:, None], values[2 * i + 1][:, None]),)
        lo = tl.where((lane & 2) == 0, pairs[0], pairs[1])
        hi = tl.where((lane & 2) == 0, pairs[2], pairs[3])
        return tl.where((lane & 4) == 0, lo, hi)

    @triton.jit
    def _mhar_forward(Q, X, OUT, STATS, EPS, H: tl.constexpr, D: tl.constexpr, S: tl.constexpr,
                    BD: tl.constexpr, ROWS: tl.constexpr):
        # When two heads fit in one warp, each half-warp handles one head.
        # Visit the first backward token band last to improve L2 reuse.
        p = (tl.num_programs(0) - 1 - tl.program_id(0)) * ROWS + tl.arange(0, ROWS)
        cols = tl.arange(0, BD)
        NT: tl.constexpr = (D + BD - 1) // BD
        queries = ()
        for t in tl.static_range(NT):
            c = cols + t * BD
            q = tl.load(Q + (p % H)[:, None] * D + c[None, :], c[None, :] < D, 0.)
            queries += (q.to(tl.float32),)
        values = ()
        inv_rms = ()
        scores = ()
        maximum = tl.full((ROWS,), -float("inf"), tl.float32)
        for s in tl.static_range(S):
            sq = tl.full((ROWS, BD), 0., tl.float32)
            dot = tl.full((ROWS, BD), 0., tl.float32)
            for t in tl.static_range(NT):
                c = cols + t * BD
                x = tl.load(X[s] + p[:, None] * D + c[None, :], c[None, :] < D, 0.).to(tl.float32)
                sq += x * x
                dot += x * queries[t]
                values += (x,)
            r = tl.rsqrt(tl.sum(sq, 1) * (1. / D) + EPS)
            z = tl.sum(dot, 1) * r
            maximum = tl.maximum(maximum, z)
            inv_rms += (r,)
            scores += (z,)
        numerators = ()
        denom = tl.full((ROWS,), 0., tl.float32)
        for s in tl.static_range(S):
            a = tl.exp(scores[s] - maximum)
            numerators += (a,)
            denom += a
        inv_sum = 1. / denom
        weights = ()
        corrections = ()
        for s in tl.static_range(S):
            weights += (numerators[s] * inv_sum,)
            corrections += (scores[s] * inv_rms[s] * (1. / D),)
        stats = STATS + p.to(tl.int64)[:, None] * (S * 3)
        if ROWS == 2 and S == 8:
            # Keep each head's statistics in its own half-warp. The first
            # store writes weights and rstd, the second only the corrections.
            lane = tl.arange(0, 16)[None, :]
            w = _select8(weights, lane)
            r = _select8(inv_rms, lane)
            corr = _select8(corrections, lane)
            saved = tl.where(lane < S, w, r)
            tl.store(stats + lane, saved)
            tl.store(stats + 2 * S + lane, corr, lane < S)
        else:
            lane = tl.arange(0, 32)[None, :]
            saved = tl.full((ROWS, 32), 0., tl.float32)
            for s in tl.static_range(S):
                saved = tl.where(lane == s, weights[s][:, None], saved)
                saved = tl.where(lane == s + S, inv_rms[s][:, None], saved)
                saved = tl.where(lane == s + 2 * S, corrections[s][:, None], saved)
            tl.store(stats + lane, saved, lane < 3 * S)
        for t in tl.static_range(NT):
            acc = tl.full((ROWS, BD), 0., tl.float32)
            for s in tl.static_range(S):
                acc += weights[s][:, None] * values[s * NT + t]
            c = cols + t * BD
            tl.store(OUT + p[:, None] * D + c[None, :], acc, c[None, :] < D)

    @triton.jit
    def _mhar_backward(
        Q, X, STATS, DY, DQ, DX,
        H: tl.constexpr, D: tl.constexpr, S: tl.constexpr,
        BD: tl.constexpr, TOKENS: tl.constexpr, BAND: tl.constexpr, WARPS: tl.constexpr,
    ):
        # One warp handles a single head over a band of tokens.
        pid = tl.program_id(0) * WARPS + tl.arange(0, WARPS)
        head = pid % H
        cols = tl.arange(0, BD)
        channels = head[:, None] * D + cols[None, :]
        offsets = pid[:, None] * D + cols[None, :]
        mask = cols[None, :] < D
        q = tl.load(Q + channels, mask, 0.).to(tl.float32)
        acc = tl.full((WARPS, BD), 0., tl.float32)
        # Each pass through the loop covers a disjoint band of tokens.
        # Reduce their query gradients in registers before the final sum.
        stride = tl.num_programs(0).to(tl.int64) * WARPS * TOKENS * D
        if BAND:
            # A wave of warps consumes consecutive token rows left in L2
            # by the reversed forward traversal. BAND spans whole heads.
            start = (pid // BAND) * (BAND * TOKENS) + pid % BAND
            # Carry the next token's BF16 upstream gradient in registers
            # so its load can overlap the current token's FP32 dot products.
            first = start[:, None] * D + cols[None, :]
            ahead = tl.load(DY + first, mask, 0.)
        for i in tl.range(TOKENS, num_stages=1, loop_unroll_factor=1):
            if BAND:
                row = start + i * BAND
            else:
                row = pid + i * tl.num_programs(0) * WARPS
            off = row[:, None] * D + cols[None, :]
            saved = STATS + row.to(tl.int64) * (S * 3)
            if BAND:
                dy = ahead.to(tl.float32)
                ahead = tl.load(DY + off + BAND * D, mask & (i + 1 < TOKENS), 0.)
            else:
                dy = tl.load(DY + off, mask, 0.).to(tl.float32)
            values = ()
            weights = ()
            dweights = ()
            center = tl.full((WARPS,), 0., tl.float32)
            for s in tl.static_range(S):
                x = tl.load(X[s] + off, mask, 0.).to(tl.float32)
                w = tl.load(saved + s)
                dw = tl.sum(x * dy, 1)
                center += w * dw
                values += (x,)
                weights += (w,)
                dweights += (dw,)
            for s in tl.static_range(S):
                dz = weights[s] * (dweights[s] - center)
                scale = dz * tl.load(saved + S + s)
                corr = tl.load(saved + 2 * S + s)
                dx = weights[s][:, None] * dy + scale[:, None] * (q - corr[:, None] * values[s])
                tl.store(DX + s * stride + off, dx, mask)
                acc += scale[:, None] * values[s]
        if WARPS > 1 and D % 8 == 0:
            # Keep each warp's eight adjacent values per lane together.
            # Two FP32 vector stores avoid passing the partial sums
            # through shared memory to change the thread layout.
            tiles = tl.reshape(acc, (WARPS, BD // 8, 2, 4))
            lo, hi = tl.split(tl.permute(tiles, (0, 1, 3, 2)))
            col = tl.arange(0, BD // 2)
            c = (col // 4) * 8 + col % 4
            ptr = DQ + pid[:, None] * D + c[None, :]
            tl.store(ptr, tl.reshape(lo, (WARPS, BD // 2)), c[None, :] < D)
            tl.store(ptr + 4, tl.reshape(hi, (WARPS, BD // 2)), c[None, :] < D)
        else:
            tl.store(DQ + offsets, acc, mask)

    @triton.jit
    def _mhar_sum_query(PARTIAL, DQ, M: tl.constexpr, K: tl.constexpr,
                        ROWS: tl.constexpr, WIDTH: tl.constexpr):
        # Keep the reduction in FP32 until the store to the query dtype.
        cols = tl.program_id(0) * WIDTH + tl.arange(0, WIDTH)
        rows = tl.arange(0, ROWS)
        offsets = rows[:, None] * K + cols[None, :]
        mask = (rows[:, None] < M) & (cols[None, :] < K)
        partial = tl.load(PARTIAL + offsets, mask=mask, other=0.)
        # Eight warps reduce eight rows each across four lanes of
        # four columns. Keep that layout through the store so the first
        # row can write directly without another shared-memory exchange.
        sums = tl.sum(partial, axis=0)
        lanes = tl.arange(0, 64)[:, None]
        ptr = DQ + tl.broadcast_to(cols[None, :], 64, WIDTH)
        tl.store(ptr, tl.broadcast_to(sums[None, :], 64, WIDTH), (lanes == 0) & (cols[None, :] < K))

    @lru_cache(maxsize=64)
    def _plan(device, dtype, shape, h, d, s):
        """Prepare all three launch configurations for one input signature."""
        # Device and dtype distinguish compiled kernels with the same geometry.
        m = shape[0] * shape[1]
        bd = triton.next_power_of_2(d)
        tiled = 4 * d == 3 * bd and d >= 96
        rows = 2 if tiled and h % 2 == 0 else 1
        # Leave room for sixteen resident warps on SM90 with paired heads.
        paired_sm90 = (rows == 2 and s == 8 and torch.version.cuda is not None
                       and torch.cuda.get_device_capability(device)[0] >= 9)
        options = {"maxnreg": 128} if paired_sm90 else {}
        forward = _HistoryLaunch(_mhar_forward, m * h // rows, (h, d, s, bd // 4 if tiled else bd, rows), **options)
        tokens = 8 if m * h >= 32768 and m % 8 == 0 else 1
        if m * h >= 65536 and m % 16 == 0:
            tokens = 16
        count = m // tokens
        # With 128 registers per thread, SM90 can keep 16 warps per SM
        # resident. Group full waves in powers of two for cheap indexing.
        band = 0
        if (tokens == 16 and paired_sm90 and dtype == torch.float32
                and count * h > 2048 and (count * h) % 2048 == 0 and 2048 % h == 0):
            band = 2048
        # Group adjacent independent heads within each complete band.
        # Each warp keeps its original reduction order and query partial.
        warps = 4 if band else 1
        backward = _HistoryLaunch(_mhar_backward, count * h // warps,
                                  (h, d, s, bd, tokens, band, warps), warps=warps)
        query_sum = None
        if 128 <= count <= 2048:
            # Provide more concurrent blocks than a generic reduction over
            # a few hundred partials per channel.
            k = h * d
            query_sum = _HistoryLaunch(_mhar_sum_query, triton.cdiv(k, 16),
                                       (count, k, triton.next_power_of_2(count), 16), warps=8)
        return forward, (m, h, s * 3), (backward, query_sum, (s, *shape), (count, h, d))

    class _MHAR(torch.autograd.Function):
        @staticmethod
        def forward(ctx, queries, eps, *sources):
            q = queries.contiguous()
            src = tuple(map(torch.Tensor.contiguous, sources))
            forward, shape, ctx.backward_plan = _plan(q.device, q.dtype, src[0].shape, *q.shape, len(src))
            stats = src[0].new_empty(shape, dtype=torch.float32)
            out = torch.empty_like(src[0])
            forward.launch_read(q, src, out, stats, eps)
            ctx.save_for_backward(q, stats, *src)
            return out

        @staticmethod
        def backward(ctx, grad_out):
            saved = tuple(map(torch.Tensor.contiguous, ctx.saved_tensors))
            q, stats, sources = saved[0], saved[1], saved[2:]
            backward, query_sum, dx_shape, dq_shape = ctx.backward_plan
            dx = sources[0].new_empty(dx_shape)
            partial = stats.new_empty(dq_shape)
            backward.launch_backward(q, sources, stats, grad_out.contiguous(), partial, dx)
            if query_sum is None:
                dq = partial.sum(0).to(q.dtype)
            else:
                dq = torch.empty_like(q)
                query_sum.launch_sum(partial, dq)
            return (dq, None, *dx.unbind(0))


def _can_fuse(q, sources, heads):
    if not (HAS_TRITON and q.ndim == 2 and 2 <= len(sources) <= 8 and q.is_cuda):
        return False
    h, d = q.shape
    shape = sources[0].shape
    device = q.device
    # Single query with equal-sized heads. Validate this layout directly
    # without creating a normalized query view for the multi-query operator.
    if not (
        h == heads and h > 1 and 16 <= d <= 256 and d % 4 == 0
        and len(shape) == 3 and shape[-1] == h * d and 0 < sources[0].numel() < 2**31
        and q.dtype in (torch.float32, torch.bfloat16)
        and device.index == torch.cuda.current_device()
    ):
        return False
    for x in sources:
        if type(x) is not torch.Tensor or x.dtype != torch.bfloat16 or x.device != device or x.shape != shape:
            return False
    return True


def mhar_read_ref(
    queries: torch.Tensor,
    sources: Sequence[torch.Tensor],
    *,
    heads: int = 4,
    eps: float = 1e-6,
) -> torch.Tensor:
    if queries.ndim == 2 and heads == 1:
        return multi_query_depth_attention_ref(
            queries.unsqueeze(0), sources, num_groups=1, normalize_values=False, eps=eps
        ).squeeze(0)
    return multi_query_depth_attention_ref(queries, sources, num_groups=heads, normalize_values=False, eps=eps)


def mhar_read(
    queries: torch.Tensor,
    sources: Sequence[torch.Tensor],
    *,
    heads: int = 4,
    eps: float = 1e-6,
    fused: bool | None = None,
) -> torch.Tensor:
    if queries.ndim == 2 and heads == 1:
        return multi_query_depth_attention(
            queries.unsqueeze(0), sources, num_groups=1, normalize_values=False, eps=eps, fused=fused
        ).squeeze(0)
    if (fused is None or fused is True) and _can_fuse(queries, sources, heads):
        return _MHAR.apply(queries, float(eps), *sources)
    return multi_query_depth_attention(queries, sources, num_groups=heads, normalize_values=False, eps=eps, fused=fused)


__all__ = ["mhar_read", "mhar_read_ref"]

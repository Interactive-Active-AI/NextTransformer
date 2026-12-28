"""Quantile-balanced top-two router dispatch, combine, and sm_90 TMA grouped expert SwiGLU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flash_residuals.ops.common._primitives import _bf
from moe.speedups._state import _capture_dw, _capture_single_document, _count
from moe.speedups.norm import _paired_weight_grads, _silu, _silu_grad
from moe.speedups._tma import _add_bf16x2, _bf16x2, _can_map_tiles, _tile_map


# Grouped expert dispatch for the standard QB router and top-two routing.
@triton.jit
def _rank_routes(Index, Rank, Counts, N, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    # One contiguous chunk of routes per expert. The inclusive scan preserves
    # the same token order as a stable argsort, including across tile boundaries.
    chunk, expert = tl.program_id(0), tl.program_id(1)
    i = chunk * BLOCK + tl.arange(0, BLOCK)
    chosen = tl.load(Index + (i // 2) * STRIDE + i % 2, i < N, -1)
    match = chosen == expert
    rank = tl.cumsum(match.to(tl.int32), axis=0)
    tl.store(Rank + i, rank - 1, match)
    tl.store(Counts + expert * tl.num_programs(0) + chunk, tl.sum(match.to(tl.int32), 0))


@triton.jit
def _route_offsets(Counts, Bases, Ends, Totals, E: tl.constexpr, CHUNKS: tl.constexpr,
                   NE: tl.constexpr, NC: tl.constexpr, ALIGN: tl.constexpr, CAPACITY: tl.constexpr):
    expert = tl.arange(0, NE)
    chunk = tl.arange(0, NC)
    idx = expert[:, None] * CHUNKS + chunk[None, :]
    mask = (expert[:, None] < E) & (chunk[None, :] < CHUNKS)
    counts = tl.load(Counts + idx, mask, 0)
    total = tl.sum(counts, 1)
    if ALIGN == 1:
        padded = total
    else:
        # Native grouped_mm needs one zero-filled tile even for empty experts.
        padded = tl.maximum(1, (total + ALIGN - 1) // ALIGN) * ALIGN
    ends = tl.cumsum(padded, 0)
    bases = (ends - padded)[:, None] + tl.cumsum(counts, 1) - counts
    tl.store(Bases + idx, bases, mask)
    # Give the last expert the remaining zero padding. This makes the allocation
    # size independent of GPU counts while covering all rows for grouped_mm.
    tl.store(Ends + expert, tl.where(expert == E - 1, CAPACITY, ends), expert < E)
    tl.store(Totals + expert, total, expert < E)


@triton.jit
def _route_slots(Index, Rank, Bases, N, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    chunk = tl.program_id(0)
    i = chunk * BLOCK + tl.arange(0, BLOCK)
    expert = tl.load(Index + (i // 2) * STRIDE + i % 2, i < N, 0).to(tl.int32)
    start = tl.load(Bases + expert * tl.num_programs(0) + chunk)
    rank = tl.load(Rank + i, i < N, 0)
    tl.store(Rank + i, start + rank, i < N)


def _expert_slots(index, experts, align):
    routes = index.numel()
    block = 512
    chunks = triton.cdiv(routes, block)
    # At most one extra tile per expert, strictly less for nonempty experts.
    capacity = routes if align == 1 else ((routes - 1) // align + experts) * align
    slots = index.new_empty(routes, dtype=torch.int32)
    counts = slots.new_empty((experts, chunks))
    ends = slots.new_empty(experts)
    totals = slots.new_empty(experts)
    bases = torch.empty_like(counts)
    _rank_routes[(chunks, experts)](index, slots, counts, routes, index.stride(0), block)
    _route_offsets[(1,)](counts, bases, ends, totals, experts, chunks,
                         triton.next_power_of_2(experts), triton.next_power_of_2(chunks), align, capacity)
    _route_slots[(chunks,)](index, slots, bases, routes, index.stride(0), block)
    return slots, ends, totals, capacity


@triton.jit
def _qb_rank(x):
    # Signed radix keys give the same FP32 ordering as CUDA topk, including
    # signed zero. Reserve the smallest int for masked-out experts.
    bits = x.to(tl.int32, bitcast=True)
    return tl.where(x != x, 0x7fffffff, tl.where(bits < 0, bits ^ 0x7fffffff, bits))


@triton.jit
def _qb_value(rank):
    return tl.where(rank < 0, rank ^ 0x7fffffff, rank).to(tl.float32, bitcast=True)


@triton.jit
def _qb_routes(Scores, Bias, Index, Diff, N, E: tl.constexpr, R: tl.constexpr,
               X=None, W=None, D: tl.constexpr = 0):
    row = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.arange(0, E)
    idx = row[:, None] * E + col[None, :]
    if X is None:
        logits = tl.load(Scores + idx, row[:, None] < N, 0).to(tl.float32)
    else:
        # The router selects using rounded logits. Keep exactly this BF16
        # boundary before adding the bias and before quantile balancing.
        acc = tl.zeros((R, E), tl.float32)
        for j in range(D // 64):
            k = j * 64 + tl.arange(0, 64)
            x = tl.load(X + row[:, None] * D + k[None, :])
            w = tl.load(W + col[None, :] * D + k[:, None])
            acc = tl.dot(x, w, acc)
        logits = _bf(acc)
        tl.store(Scores + idx, logits)
    bias = tl.load(Bias + col).to(tl.float32)
    ranks = _qb_rank(logits + bias[None, :])
    a, ia = tl.max(ranks, 1, return_indices=True)
    ranks = tl.where(col[None, :] == ia[:, None], -2147483648, ranks)
    b, ib = tl.max(ranks, 1, return_indices=True)
    ranks = tl.where(col[None, :] == ib[:, None], -2147483648, ranks)
    c, ic = tl.max(ranks, 1, return_indices=True)
    # CUDA gathers leftmost ties at the cutoff, then its three-element
    # bitonic sort reverses ties within the selected set.
    # The sort treats the two signed zeros as equal. Values strictly above
    # the cutoff were gathered in index order, regardless of their signs.
    ab = (a == b) | ((a == 0) & (b == -1))
    bc = (b == c) | ((b == 0) & (c == -1))
    first = tl.where(ab, tl.where(bc, ic, tl.maximum(ia, ib)), ia)
    second = tl.where(ab, tl.where(bc, ib, tl.minimum(ia, ib)), tl.where(bc, ic, ib))
    third = tl.where(bc, tl.where(ab, a, b), c)
    tl.store(Index + row * 2, first, row < N)
    tl.store(Index + row * 2 + 1, second, row < N)
    tl.store(Diff + idx, logits - _qb_value(third)[:, None], row[:, None] < N)


@triton.jit
def _qb_quantile(Diff, Beta, E: tl.constexpr, GROUP: tl.constexpr, Q: tl.constexpr):
    g = tl.program_id(0)
    lane = tl.arange(0, GROUP)
    diff = tl.load(Diff + (g // E * GROUP + lane) * E + g % E)
    ranks = _qb_rank(diff)
    # Select the Q-th largest signed key, one bit at a time.
    key = tl.where(tl.sum((ranks >= 0).to(tl.int32), 0) >= Q, 0, -2147483648)
    for i in tl.static_range(31):
        trial = key | (1 << (30 - i))
        count = tl.sum((ranks >= trial).to(tl.int32), 0)
        key = tl.where(count >= Q, trial, key)
    tl.store(Beta + g, _qb_value(key))


def _qb_select(x, weight, bias, group):
    n, d = x.shape
    e = weight.size(0)
    project = (_capture_single_document.get() and e == 16 and d == 768 and n >= 4096 and n % 32 == 0
               and bias.is_contiguous() and _can_map_tiles(x, weight))
    scores = x.new_empty((n, e)) if project else torch.nn.functional.linear(x, weight)
    q = max(1, group * 2 // e)
    if e in (4, 8, 16, 32) and scores.is_contiguous() and bias.is_contiguous():
        index = scores.new_empty((n, 2), dtype=torch.int32)
        diff = scores.new_empty((n, e), dtype=torch.float32)
        if project:
            _count("routed.project")
            _qb_routes[(n // 32,)](scores, bias, index, diff, n, e, 32, x, weight, d,
                                    num_warps=2, num_stages=4)
        else:
            _qb_routes[(triton.cdiv(n, 32),)](scores, bias, index, diff, n, e, 32)
        if 64 <= group <= 2048 and group & (group - 1) == 0:
            beta = diff.new_empty((n // group, e))
            if project and group >= 1024:
                return scores, index, beta, diff
            _qb_quantile[(beta.numel(),)](diff, beta, e, group, q)
            return scores, index, beta, None
    else:
        logits = scores.float()
        values, chosen = torch.topk(logits + bias.float(), 3, dim=-1)
        index = chosen[:, :2]
        diff = logits - values[:, 2:]
    return scores, index, torch.topk(diff.view(-1, group, e), q, dim=1).values[:, -1], None


@triton.jit
def _dispatch_two(X, Slots, Buffer, D: tl.constexpr, BLOCK: tl.constexpr,
                  Diff=None, Beta=None, quantiles=0, E: tl.constexpr = 0, GROUP: tl.constexpr = 0):
    row = tl.program_id(0)
    if Diff is not None:
        # Quantile balancing needs the logits, but not the dispatched
        # tokens. Let its small grid run alongside the row copies.
        if row < quantiles:
            _qb_quantile(Diff, Beta, E, GROUP, GROUP * 2 // E)
            return
        row -= quantiles
    col = tl.arange(0, BLOCK)
    i = tl.load(Slots + 2 * row) * D + col
    j = tl.load(Slots + 2 * row + 1) * D + col
    x = tl.load(X + row * D + col, col < D, 0)
    tl.store(Buffer + i, x, col < D)
    tl.store(Buffer + j, x, col < D)


@triton.jit
def _dispatch_input_grad(Buffer, Slots, Shared, DS, W, DX, N, D: tl.constexpr, E: tl.constexpr,
                         BE: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr):
    # Visit adjacent columns of the same routed rows together.
    row = tl.program_id(1) * BM + tl.arange(0, BM)
    col = tl.program_id(0) * BD + tl.arange(0, BD)
    valid = (row[:, None] < N) & (col[None, :] < D)
    offset = row[:, None] * D + col[None, :]
    i = tl.load(Slots + 2 * row, row < N, 0)
    j = tl.load(Slots + 2 * row + 1, row < N, 0)
    expert = tl.arange(0, BE)
    scores = tl.load(DS + row[:, None] * E + expert[None, :],
                     (row[:, None] < N) & (expert[None, :] < E), 0.)
    weight = tl.load(W + expert[:, None] * D + col[None, :],
                     (expert[:, None] < E) & (col[None, :] < D), 0.)
    router = tl.dot(scores, weight).to(tl.bfloat16)
    # Autograd adds the shared and dispatched branches first, then the
    # router projection. Each addition and the projection round to BF16.
    a = tl.load(Buffer + i[:, None] * D + col[None, :], valid, 0.)
    b = tl.load(Buffer + j[:, None] * D + col[None, :], valid, 0.)
    dx = a + b
    if Shared is not None:
        dx = tl.load(Shared + offset, valid, 0.) + dx
    tl.store(DX + offset, dx + router, valid)


class _DispatchTwo(torch.autograd.Function):
    """Route the original rows and gather all three input gradients in one pass."""

    @staticmethod
    def forward(ctx, x, weight, bias, group, align):
        n, d = x.shape
        scores, index, beta, diff = _qb_select(x, weight, bias, group)
        slots, ends, totals, capacity = _expert_slots(index, weight.size(0), align)
        buf = x.new_empty(capacity, d) if capacity == slots.numel() else x.new_zeros(capacity, d)
        block = triton.next_power_of_2(d)
        if diff is None:
            _dispatch_two[(n,)](x, slots, buf, d, block, num_warps=1 if d <= 1024 else 4)
        else:
            _count("routed.qb_dispatch")
            _dispatch_two[(n + beta.numel(),)](
                x, slots, buf, d, block, diff, beta, beta.numel(), weight.size(0), group, num_warps=4,
            )
        ctx.save_for_backward(x, weight, slots)
        ctx.mark_non_differentiable(beta)
        ctx.set_materialize_grads(False)
        return buf, x, scores, index, beta, slots, ends, totals

    @staticmethod
    def backward(ctx, grad, shared_grad, ds, *_):
        x, weight, slots = ctx.saved_tensors
        n, d = x.shape
        e = weight.size(0)
        dw = ds.t().mm(x) if ds is not None and ctx.needs_input_grad[1] else None
        dx = None
        if ctx.needs_input_grad[0]:
            if grad is None:
                dx = ds.mm(weight) if ds is not None else torch.zeros_like(x)
                if shared_grad is not None:
                    dx = dx + shared_grad
            else:
                if shared_grad is not None:
                    shared_grad = shared_grad.contiguous()
                ds = ds.contiguous() if ds is not None else x.new_zeros(n, e)
                dx = torch.empty_like(x)
                # For a single MMA step the two gathers dominate. Limit
                # the live elements per thread to keep more warps resident.
                rows, warps = (16, 8) if e <= 16 else (32, 4)
                _dispatch_input_grad[(triton.cdiv(d, 128), triton.cdiv(n, rows))](
                    grad.contiguous(), slots, shared_grad, ds, weight.contiguous(), dx, n, d, e,
                    max(16, triton.next_power_of_2(e)), rows, 128, num_warps=warps,
                )
        return dx, dw, None, None, None


@triton.jit
def _combine_two(Y, Gates, Slots, Out, DY, DG, Shared, D: tl.constexpr, BLOCK: tl.constexpr,
                 BACKWARD: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    i = tl.load(Slots + 2 * row) * D + col
    j = tl.load(Slots + 2 * row + 1) * D + col
    a = tl.load(Y + i, col < D, 0).to(tl.float32)
    b = tl.load(Y + j, col < D, 0).to(tl.float32)
    ga = tl.load(Gates + 2 * row).to(tl.float32)
    gb = tl.load(Gates + 2 * row + 1).to(tl.float32)
    if BACKWARD:
        grad = tl.load(Out + row * D + col, col < D, 0).to(tl.float32)
        tl.store(DY + i, grad * ga, col < D)
        tl.store(DY + j, grad * gb, col < D)
        # As in MulBackward, round products in BF16 before the FP32 reduction.
        da = (grad * a).to(tl.bfloat16).to(tl.float32)
        db = (grad * b).to(tl.bfloat16).to(tl.float32)
        tl.store(DG + 2 * row, tl.sum(da, 0))
        tl.store(DG + 2 * row + 1, tl.sum(db, 0))
    else:
        ya = (a * ga).to(tl.bfloat16).to(tl.float32)
        yb = (b * gb).to(tl.bfloat16).to(tl.float32)
        y = (ya + yb).to(tl.bfloat16)
        if Shared is not None:
            y += tl.load(Shared + row * D + col, col < D, 0)
        tl.store(Out + row * D + col, y, col < D)


@triton.jit
def _combine_grad_rows(Y, Gates, Slots, G, DY, DG, ROWS: tl.constexpr):
    # One warp per token. Each of the three vectors retains the same
    # per-warp reduction as in the padded four-warp kernel.
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    i = tl.load(Slots + 2 * rows)
    j = tl.load(Slots + 2 * rows + 1)
    ga = tl.load(Gates + 2 * rows)
    gb = tl.load(Gates + 2 * rows + 1)
    da, db = (), ()
    for k in tl.static_range(3):
        col = k * 256 + tl.arange(0, 256)
        a = i[:, None] * 768 + col[None, :]
        b = j[:, None] * 768 + col[None, :]
        ya = tl.load(Y + a)
        yb = tl.load(Y + b)
        grad = tl.load(G + rows[:, None] * 768 + col[None, :])
        tl.store(DY + a, grad * ga[:, None])
        tl.store(DY + b, grad * gb[:, None])
        da += (tl.sum((grad * ya).to(tl.float32), 1),)
        db += (tl.sum((grad * yb).to(tl.float32), 1),)
    # Match the inter-warp tree, including the zero from the padded warp.
    tl.store(DG + 2 * rows, (da[0] + da[2]) + (da[1] + 0.))
    tl.store(DG + 2 * rows + 1, (db[0] + db[2]) + (db[1] + 0.))


def _combine_backward(y, gates, slots, grad):
    n, d = grad.shape
    dy = torch.empty_like(y) if y.size(0) == slots.numel() else torch.zeros_like(y)
    dg = torch.empty_like(gates)
    grad = grad.contiguous()
    if (d == 768 and n % 2 == 0 and y.dtype == grad.dtype == gates.dtype == torch.bfloat16
            and y.data_ptr() % 16 == grad.data_ptr() % 16 == 0
            and torch.cuda.get_device_capability(y.device) == (9, 0)):
        _count("routed.combine_rows")
        _combine_grad_rows[(n // 2,)](y, gates, slots, grad, dy, dg, 2, num_warps=2)
    else:
        _combine_two[(n,)](y, gates, slots, grad, dy, dg, None, d, triton.next_power_of_2(d), True)
    return dy, dg


class _CombineTwo(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, gates, slots, shared):
        n, d = gates.size(0), y.size(1)
        out = y.new_empty(n, d)
        # Preserve the two BF16 products before summing the routed outputs.
        _combine_two[(n,)](y, gates, slots, out, None, None, shared, d, triton.next_power_of_2(d), False,
                           enable_fp_fusion=False)
        ctx.save_for_backward(y, gates, slots)
        return out

    @staticmethod
    def backward(ctx, grad):
        y, gates, slots = ctx.saved_tensors
        dy, dg = _combine_backward(y, gates, slots, grad)
        return dy, dg, None, grad if ctx.needs_input_grad[3] else None


@triton.jit
def _two_gates(Logits, Index, G, Saved, Grad, DLogits, N, scale, E: tl.constexpr,
               STRIDE: tl.constexpr, BLOCK: tl.constexpr, BACKWARD: tl.constexpr, BE: tl.constexpr = 0):
    # Keep the normalization and its gradient in FP32 just like Router.forward.
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = row < N
    ia = tl.load(Index + row * STRIDE, mask, 0).to(tl.int32)
    ib = tl.load(Index + row * STRIDE + 1, mask, 0).to(tl.int32)
    if BACKWARD:
        a = tl.load(Saved + row, mask, 0.)
        b = tl.load(Saved + N + row, mask, 0.)
        inv = tl.load(Saved + 2 * N + row, mask, 0.)
        da = tl.load(Grad + 2 * row, mask, 0).to(tl.float32)
        db = tl.load(Grad + 2 * row + 1, mask, 0).to(tl.float32)
        common = -((da * a + db * b) * scale) * (inv * inv)
        dla = (da * (inv * scale) + common) * (1.0 - a) * a
        dlb = (db * (inv * scale) + common) * (1.0 - b) * b
        # Routing has at most 32 experts. Write unselected gradients
        # as positive zero alongside the two selected derivatives.
        col = tl.arange(0, BE)
        val = tl.where(col[None, :] == ia[:, None], dla[:, None],
                       tl.where(col[None, :] == ib[:, None], dlb[:, None], 0.))
        tl.store(DLogits + row[:, None] * E + col[None, :], val, mask[:, None] & (col[None, :] < E))
    else:
        la = tl.load(Logits + row * E + ia, mask, 0).to(tl.float32)
        lb = tl.load(Logits + row * E + ib, mask, 0).to(tl.float32)
        one = tl.full((BLOCK,), 1., tl.float32)
        a = tl.div_rn(one, 1.0 + libdevice.exp(-la))
        b = tl.div_rn(one, 1.0 + libdevice.exp(-lb))
        inv = tl.div_rn(one, (a + b) + 1e-9)
        tl.store(G + 2 * row, a * (inv * scale), mask)
        tl.store(G + 2 * row + 1, b * (inv * scale), mask)
        tl.store(Saved + row, a, mask)
        tl.store(Saved + N + row, b, mask)
        tl.store(Saved + 2 * N + row, inv, mask)


class _TwoGates(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, index, scale):
        n, e = logits.shape
        gates = logits.new_empty((n, 2), dtype=torch.bfloat16)
        saved = logits.new_empty((3, n), dtype=torch.float32)
        _two_gates[(triton.cdiv(n, 128),)](logits, index, gates, saved, None, None, n, scale,
                                           e, index.stride(0), 128, False, enable_fp_fusion=False)
        ctx.save_for_backward(index, saved)
        ctx.scale, ctx.experts, ctx.dtype = scale, e, logits.dtype
        return gates

    @staticmethod
    def backward(ctx, grad):
        index, saved = ctx.saved_tensors
        n = index.size(0)
        dlogits = grad.new_empty((n, ctx.experts), dtype=ctx.dtype)
        _two_gates[(triton.cdiv(n, 128),)](None, index, None, saved, grad.contiguous(), dlogits,
                                           n, ctx.scale, ctx.experts, index.stride(0), 128, True,
                                           triton.next_power_of_2(ctx.experts), num_warps=2,
                                           enable_fp_fusion=False)
        return dlogits, None, None


@triton.jit
def _expert_schedule(Ends, Plan, E: tl.constexpr, Order=None):
    # One warp per row tile, shared by every column tile of all the
    # expert products. Rebuild both tile heights from live route counts.
    tile, size = tl.program_id(0), tl.program_id(1)
    bm = 64 << size
    expert = tl.arange(0, E)
    stop = tl.load(Ends + expert)
    start = tl.load(Ends + expert - 1, expert > 0, 0)
    if Order is not None:
        # The longest weight reductions run first. Use one warp for each
        # expert's rank, breaking ties by ID, including empty experts.
        if (size == 0) & (tile < E):
            lo = tl.load(Ends + tile - 1, tile > 0, 0)
            hi = tl.load(Ends + tile)
            other = stop - start
            before = (other > hi - lo) | ((other == hi - lo) & (expert < tile))
            rank = tl.sum(before.to(tl.int32), 0)
            # Empty groups can start at the one-past-the-end row 2**17.
            tl.store(Order + rank * 2, (tile << 18) | lo)
            tl.store(Order + rank * 2 + 1, hi)
    count = (stop - start + bm - 1) >> (6 + size)
    end = tl.cumsum(count, 0)
    active = (tile < end) & (tile >= end - count)
    row = start + (tile - (end - count)) * bm
    valid = tl.minimum(stop - row, bm)
    # Top-two routing admits at most 2**17 rows and 32 experts. Zero
    # live rows marks an unused tile at the end of the static grid.
    entry = row | (expert << 17) | (valid << 22)
    tl.store(Plan + size * tl.num_programs(0) + tile, tl.sum(tl.where(active, entry, 0), 0))


@triton.jit
def _combine_packed(a, ga, b, gb, proj):
    # Both routed products, their sum and the shared projection
    # round to BF16 independently before the last addition.
    return tl.inline_asm_elementwise(
        """{
            .reg .b32 x, y, s;
            mul.rn.bf16x2 x, $1, $2;
            mul.rn.bf16x2 y, $3, $4;
            add.rn.bf16x2 x, x, y;
            cvt.rn.bf16x2.f32 s, $6, $5;
            add.rn.bf16x2 $0, x, s;
        }""",
        constraints="=r,r,r,r,r,f,f", args=[a, ga, b, gb, proj],
        dtype=tl.bfloat16, is_pure=True, pack=2,
    )


@triton.jit
def _expert_mm(A, B, Plan, Y, V, U, Z, MODE: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
               TRANS: tl.constexpr, TMA: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
               OutMap=None):
    pid = tl.program_id(0)
    if MODE == 6:
        # Neighbouring CTAs share an input tile in L2. Each CTA computes
        # a single gate or up tile with its own FP32 accumulator.
        up = pid % 2 != 0
        B = tl.where(up, V, B)
        Y = tl.where(up, U, Y)
        OutMap = tl.where(up, Z, OutMap)
        pid = pid // 2
    tile = pid // (N // BN)
    if Plan is None:
        # The shared expert covers all rows, with no partial tiles.
        group, row, live = 0, tile * BM, BM
    else:
        entry = tl.load(Plan + tile)
        if entry == 0:
            return
        group = (entry >> 17) & 31
        row = entry & 0x1ffff
        live = entry >> 22
    r = row + tl.arange(0, BM)
    c = pid % (N // BN) * BN + tl.arange(0, BN)
    if MODE == 5:
        # Fetch both route destinations while the shared projection runs.
        i = tl.load(Z + r * 2)
        j = tl.load(Z + r * 2 + 1)
        ga = tl.load(U + r * 2)
        gb = tl.load(U + r * 2 + 1)
    if TMA:
        # One map covers all groups. On every replay the live counts select
        # the start row and weight slice. A tail can read into the next
        # group, but never contributes to any of its outputs.
        col = pid % (N // BN) * BN
        acc = tl.zeros((BM, BN), tl.float32)
        for t in range(K // BK):
            x = tl._experimental_descriptor_load(A, [row, t * BK], [BM, BK], tl.bfloat16)
            if TRANS:
                w = tl._experimental_descriptor_load(B, [group * N + col, t * BK], [BN, BK], tl.bfloat16)
                acc = tl.dot(x, tl.trans(w), acc)
            else:
                w = tl._experimental_descriptor_load(B, [group * K + t * BK, col], [BK, BN], tl.bfloat16)
                acc = tl.dot(x, w, acc)
    else:
        k = tl.arange(0, BK)
        rows = tl.where(tl.arange(0, BM) < live, r, row)
        a = A + rows[:, None] * K + k[None, :]
        b = B + group * K * N
        if TRANS:
            b = b + c[None, :] * K + k[:, None]
        else:
            b = b + k[:, None] * N + c[None, :]
        acc = tl.zeros((BM, BN), tl.float32)
        for _ in range(K // BK):
            acc = tl.dot(tl.load(a), tl.load(b), acc)
            a += BK
            if TRANS:
                b += BK
            else:
                b += N * BK
    offset = r[:, None] * N + c[None, :]
    valid = tl.arange(0, BM)[:, None] < live
    # Round each dot product separately before the pointwise operations.
    if MODE == 4:
        y = _bf16x2(acc)
    else:
        y = acc.to(tl.bfloat16)
    if MODE == 1:  # forward: store up and the gated hidden state
        gate = tl.load(V + offset, valid, 0.)
        tl.store(Z + offset, gate * y, valid)
    elif MODE == 2:  # backward: split dh into d(silu(gate)) and dup
        gate = tl.load(V + offset, valid, 0.)
        up = tl.load(U + offset, valid, 0.)
        tl.store(Z + offset, y * up, valid)
        y = y * gate
    elif MODE == 5:
        # Shared down projection. Preserve both BF16 products and their
        # rounded sum before adding the separately rounded shared output.
        a = tl.load(V + i[:, None] * N + c[None, :])
        b = tl.load(V + j[:, None] * N + c[None, :])
        y = _combine_packed(a, tl.broadcast_to(ga[:, None], (BM, BN)),
                            b, tl.broadcast_to(gb[:, None], (BM, BN)), acc)
    elif MODE == 4:
        # The up and gate paths share the expert and tile, but each dot
        # must round to BF16 before the two input gradients are added.
        gate_dx = tl.zeros((BM, BN), tl.float32)
        for t in range(K // BK):
            dg = tl._experimental_descriptor_load(V, [row, t * BK], [BM, BK], tl.bfloat16)
            wg = tl._experimental_descriptor_load(U, [group * K + t * BK, col], [BK, BN], tl.bfloat16)
            gate_dx = tl.dot(dg, wg, gate_dx)
        y = _add_bf16x2(y, gate_dx)
    elif MODE == 3:  # add the two rounded input gradients
        y = tl.load(V + offset, valid, 0.) + y
    # Use TMA for complete, single-output tiles. Preserve the
    # exact tail mask so a store never crosses into the next expert.
    if OutMap is not None:
        if live == BM:
            tl._experimental_descriptor_store(OutMap, y, [row, col])
            return
    tl.store(Y + offset, y, valid)


@triton.jit
def _expert_dw_tail(DY, X, acc, start, hi, row, col, M: tl.constexpr, N: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, K: tl.constexpr):
    k = start + tl.arange(0, K)
    i = row + tl.arange(0, BM)
    j = col + tl.arange(0, BN)
    a = tl.load(DY + k[:, None] * M + i[None, :], k[:, None] < hi, 0.)
    b = tl.load(X + k[:, None] * N + j[None, :], k[:, None] < hi, 0.)
    return tl.dot(tl.trans(a), b, acc)


@triton.jit
def _expert_dw_tma(A, B, DY, X, Ends, DW, Dests, slot, M: tl.constexpr, N: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   A2=None, DY2=None, DW2=None, slot2=None, Order=None):
    pid = tl.program_id(0)
    if A2 is not None:
        # Pair tiles with the same X slice. Each CTA still owns a whole
        # weight tile and sums the routed tokens in dispatch order.
        gate = pid % 2 == 1
        pid = pid // 2
        A = tl.where(gate, A2, A)
        # Both BF16 sources were checked for 16-byte alignment. Retain
        # vector loads for the masked tail after selecting a source.
        DY = tl.multiple_of(tl.where(gate, DY2, DY), 8)
        DW = tl.where(gate, DW2, DW)
        slot = tl.where(gate, slot2, slot)
    group = pid // (M // BM * (N // BN))
    if Order is None:
        lo = tl.load(Ends + group - 1, group > 0, 0)
        hi = tl.load(Ends + group)
    else:
        entry = tl.load(Order + group * 2)
        hi = tl.load(Order + group * 2 + 1)
        lo = entry & 0x3ffff
        group = entry >> 18
    row = pid // (N // BN) % (M // BM) * BM
    col = pid % (N // BN) * BN
    # The maps span all experts, but the reduction must stop at this
    # expert's last token. Stream full tiles in stable dispatch order.
    acc = tl.zeros((BM, BN), tl.float32)
    full = (hi - lo) // BK
    for t in range(full):
        a = tl._experimental_descriptor_load(A, [lo + t * BK, row], [BK, BM], tl.bfloat16)
        b = tl._experimental_descriptor_load(B, [lo + t * BK, col], [BK, BN], tl.bfloat16)
        acc = tl.dot(tl.trans(a), b, acc)
    start = lo + full * BK
    if Dests is not None and (A2 is None or Order is not None):
        # Feed each remaining 16-row MMA in order, reducing live operands
        # in the down projection and scheduled gate/up weight gradients.
        for t in range(start, hi, 16):
            acc = _expert_dw_tail(DY, X, acc, t, hi, row, col, M, N, BM, BN, 16)
    elif start < hi:
        acc = _expert_dw_tail(DY, X, acc, start, hi, row, col, M, N, BM, BN, BK)
    # Also overwrite empty experts with zero on every replay.
    if Dests is None:
        tl._experimental_descriptor_store(DW, acc.to(tl.bfloat16), [group * M + row, col])
    else:
        # A zero entry selects the original captured output. Only final
        # parameter gradients can be redirected to independent storage.
        ptr = tl.load(Dests + slot)
        out = tl.where(ptr == 0, DW, ptr.to(tl.pointer_type(tl.bfloat16)))
        rows = group * M + row + tl.arange(0, BM)
        cols = col + tl.arange(0, BN)
        tl.store(tl.multiple_of(out, 8) + rows[:, None] * N + cols[None, :], acc)


@triton.jit
def _expert_dw(DY, X, Ends, DW, E: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    group = pid // (M // BM * (N // BN))
    lo = tl.load(Ends + group - 1, group > 0, 0)
    hi = tl.load(Ends + group)
    i = pid // (N // BN) % (M // BM) * BM + tl.arange(0, BM)
    j = pid % (N // BN) * BN + tl.arange(0, BN)
    k = lo + tl.arange(0, BK)
    dy = DY + i[:, None] + k[None, :] * M
    x = X + j[None, :] + k[:, None] * N
    acc = tl.zeros((BM, BN), tl.float32)
    # The reduction follows the original stable token order. An empty
    # expert skips every dot and stores an all-zero gradient.
    for t in range(tl.cdiv(hi - lo, BK)):
        valid = t * BK + k < hi
        da = tl.load(dy, valid[None, :], 0.)
        xb = tl.load(x, valid[:, None], 0.)
        acc = tl.dot(da, xb, acc)
        dy += BK * M
        x += BK * N
    tl.store(DW + group * M * N + i[:, None] * N + j[None, :], acc)


def _expert_projections(x, wg, wu, plan):
    """Interleave gate and up projections without packing weights or outputs."""
    rows, k = x.shape
    n = wg.size(-2)
    gate = x.new_empty((rows, n))
    up = torch.empty_like(gate)
    # Shared rows are complete. Routed experts use the 128-row schedule
    # with room for one partial tile per group and a masked final store.
    tiles = None if plan is None else plan[1]
    count = rows // 128 if plan is None else triton.cdiv(rows, 128) + wg.size(0) - 1
    _expert_mm[(count * (n // 128) * 2,)](
        _tile_map(x, 128, 64), _tile_map(wg, 128, 64), tiles, gate,
        _tile_map(wu, 128, 64), up, _tile_map(up, 128, 128), 6, k, n, True, True,
        128, 128, 64, _tile_map(gate, 128, 128), num_warps=4 if plan is None else 8, num_stages=3,
    )
    return gate, up


def _expert_product(x, weight, plan, transpose, mode=0, v=None, u=None, z=None):
    rows, k = x.shape
    e = 1 if plan is None else weight.size(0)
    n = weight.size(-2 if transpose else -1)
    if plan is None and mode == 0:
        return torch.nn.functional.linear(x, weight) if transpose else x.mm(weight)
    out = x.new_empty((rows, n))
    tma = _can_map_tiles(x, weight)
    # Short tiles keep several CTAs resident for the hidden and input
    # gradients, and give narrow TMA projections more parallelism.
    can_store = tma and hasattr(tl, "_experimental_descriptor_store")
    use_store = can_store and (mode == 5 or (mode in (0, 4) and plan is not None))
    bm = 64 if use_store or mode in (2, 4, 5) or (tma and k > n) else 128
    bn = 128
    warps = 4 if bm == 64 or mode == 0 else 8
    a, b = x, weight
    if tma:
        a = _tile_map(x, bm, 64)
        b = _tile_map(weight, bn, 64) if transpose else _tile_map(weight, 64, 128)
        if mode == 4:
            v, u = _tile_map(v, bm, 64), _tile_map(u, 64, 128)
    # Rounding group sizes up separately adds at most E - 1 row tiles.
    grid = (triton.cdiv(rows, bm) + e - 1) * (n // bn)
    tiles = None if plan is None else plan[0 if bm == 64 else 1]
    out_map = _tile_map(out, bm, bn) if use_store else None
    _expert_mm[(grid,)](a, b, tiles, out, v, u, z, mode, k, n, transpose, tma, bm, bn, 64, out_map,
                         num_warps=warps, num_stages=3, enable_fp_fusion=mode != 5)
    return out


def _expert_weight_grad(dy, x, weight, ends, capture=None, order=None):
    if ends is None:
        return dy.t().mm(x)
    dw = torch.empty_like(weight)
    e, m, n = weight.shape
    grid = (e * (m // 128) * (n // 128),)
    if (x.size(0) >= 256 * e and hasattr(tl, "_experimental_descriptor_store")
            and _can_map_tiles(dy, x, dw)):
        _count("routed.tma_dw")
        slot = capture.slots.get(weight.data_ptr()) if capture is not None else None
        if slot is None:
            output, dests = _tile_map(dw, 128, 128), None
        else:
            output, dests = dw, capture.addresses
            capture.writes.append((slot, dw))
        _expert_dw_tma[grid](
            _tile_map(dy, 32, 128), _tile_map(x, 32, 128), dy, x, ends, output, dests, slot,
            # Three 4-warp CTAs per sm_90, even with the indirect store.
            m, n, 128, 128, 32, Order=order, num_warps=4, num_stages=4, maxnreg=168,
        )
    else:
        _expert_dw[grid](dy, x, ends, dw, e, m, n, 128, 128, 32, num_warps=4, num_stages=4)
    return dw


def _expert_input_weight_grads(du, dg, x, wu, wg, ends, capture, order=None):
    """Schedule matching up and gate tiles together when both can write direct gradients."""
    if ends is None:
        grads = _paired_weight_grads(du, dg, x, wu, wg, capture)
        if grads is not None:
            _count("shared.paired_dw")
            return grads
    if (ends is not None and capture is not None and x.size(0) >= 256 * ends.numel()
            and _can_map_tiles(du, dg, x)):
        e, m, n = wu.shape
        up = capture.slots.get(wu.data_ptr())
        gate = capture.slots.get(wg.data_ptr())
        if up is not None and gate is not None:
            _count("routed.paired_dw")
            dwu, dwg = torch.empty_like(wu), torch.empty_like(wg)
            capture.writes.extend(((up, dwu), (gate, dwg)))
            _expert_dw_tma[(2 * e * (m // 128) * (n // 128),)](
                _tile_map(du, 32, 128), _tile_map(x, 32, 128), du, x, ends, dwu, capture.addresses, up,
                m, n, 128, 128, 32, _tile_map(dg, 32, 128), dg, dwg, gate, order,
                # One fewer stage limits register pressure from the two
                # source descriptors and the dynamic destination indices.
                num_warps=4, num_stages=3, maxnreg=168,
            )
            return dwu, dwg
    return (_expert_weight_grad(du, x, wu, ends, capture),
            _expert_weight_grad(dg, x, wg, ends, capture))


@triton.jit
def _expert_swiglu(Gate, Up, H, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    gate = tl.load(Gate + off).to(tl.float32)
    up = tl.load(Up + off)
    act = _silu(gate).to(tl.bfloat16)
    tl.store(H + off, act * up)


@triton.jit
def _expert_swiglu_grad(DH, Up, Gate, DU, DG, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    gate = tl.load(Gate + off).to(tl.float32)
    dh = tl.load(DH + off)
    up = tl.load(Up + off)
    # The activation and its derivative share the FP32 exponential.
    # Keep ATen's division for the activation, including for subnormals.
    act = _silu(gate).to(tl.bfloat16)
    # ATen rounds dAct to BF16 before differentiating SiLU in FP32.
    da = (dh * up).to(tl.float32)
    tl.store(DU + off, dh * act)
    tl.store(DG + off, _silu_grad(gate, da))


class _ExpertFFN(torch.autograd.Function):
    """BF16 expert projections with FP32 accumulators.

    Routed experts use group-major weights and GPU end offsets. The
    shared expert uses ordinary matrices and covers every row.
    """

    @staticmethod
    def forward(ctx, x, wg, wu, wd, ends, routed=None, gates=None, slots=None):
        ctx.dw_capture = _capture_dw.get()
        plan = order = None
        if ends is not None:
            _count("routed.schedule")
            tiles = triton.cdiv(x.size(0), 64) + ends.numel() - 1
            plan = ends.new_empty((2, tiles))
            if ctx.dw_capture is not None and 256 * ends.numel() <= x.size(0) <= 2**17:
                _count("routed.dw_order")
                order = ends.new_empty((ends.numel(), 2))
            _expert_schedule[(tiles, 2)](ends, plan, ends.numel(), order, num_warps=1)
        # On sm_90, keep the wide projection tiles single-output and
        # pair the SiLU and product in a separate bandwidth-bound kernel.
        # Narrower shared products retain the unsplit reduction.
        pair_activations = (
            torch.cuda.is_current_stream_capturing() and x.size(0) >= 8192
            and (x.size(0) * wg.size(-2)) % 512 == 0
            and 512 <= wg.size(-2) <= 1024 and 512 <= x.size(1) <= 1024
            and _can_map_tiles(x, wg, wu, wd) and hasattr(tl, "_experimental_descriptor_store")
        )
        if pair_activations:
            _count("routed.swiglu" if plan is not None else "shared.swiglu")
            _count("routed.twin" if plan is not None else "shared.twin")
            gate, up = _expert_projections(x, wg, wu, plan)
            # Save the gate logits and recover their SiLU alongside the
            # derivative. None marks the omitted activation on the tape.
            a = None
            h = torch.empty_like(gate)
            _expert_swiglu[(gate.numel() // 512,)](
                gate, up, h, 512, num_warps=4, enable_fp_fusion=False,
            )
        else:
            gate = _expert_product(x, wg, plan, True)
            a = torch.nn.functional.silu(gate)
            h = torch.empty_like(a)
            up = _expert_product(x, wu, plan, True, 1, v=a, z=h)
        ctx.save_for_backward(x, wg, wu, wd, ends, plan, order, gate, a, up, h, routed, gates, slots)
        if routed is not None:
            _count("shared.combine")
            return _expert_product(h, wd, None, True, 5, v=routed, u=gates, z=slots)
        return _expert_product(h, wd, plan, True)

    @staticmethod
    def backward(ctx, grad):
        x, wg, wu, wd, ends, plan, order, gate, a, up, h, routed, gates, slots = ctx.saved_tensors
        dy = grad.contiguous()
        # Read the token gradient for both branches while it is still hot.
        if routed is not None:
            drouted, dgates = _combine_backward(routed, gates, slots, dy)
        dwd = _expert_weight_grad(dy, h, wd, ends, ctx.dw_capture, order)
        # As in forward, keep both pointwise branches together. dAct is
        # rounded once in registers and never written to global memory.
        if a is None and _can_map_tiles(dy):
            _count("routed.swiglu_grad" if plan is not None else "shared.swiglu_grad")
            dh = _expert_product(dy, wd, plan, False)
            du, dg = torch.empty_like(up), torch.empty_like(gate)
            _expert_swiglu_grad[(gate.numel() // 512,)](
                dh, up, gate, du, dg, 512, num_warps=4, enable_fp_fusion=False,
            )
        else:
            if a is None:
                a = torch.nn.functional.silu(gate)
            da = torch.empty_like(gate)
            du = _expert_product(dy, wd, plan, False, 2, v=a, u=up, z=da)
            dg = torch.ops.aten.silu_backward(da, gate)
        # Reuse the just-produced gate gradients for both weight products
        # before writing the large input gradient for the dispatch VJP.
        dwu, dwg = _expert_input_weight_grads(du, dg, x, wu, wg, ends, ctx.dw_capture, order)
        if _can_map_tiles(du, wu, dg, wg):
            _count("shared.paired_dx" if ends is None else "routed.paired_dx")
            dx = _expert_product(du, wu, plan, False, 4, v=dg, u=wg)
        else:
            dx_up = _expert_product(du, wu, plan, False)
            dx = _expert_product(dg, wg, plan, False, 3, v=dx_up)
        if routed is not None:
            return dx, dwg, dwu, dwd, None, drouted, dgates, None
        return dx, dwg, dwu, dwd, None


@triton.jit
def _update_router(Beta, Totals, Sum, Count, Load, E: tl.constexpr, G: tl.constexpr):
    expert = tl.arange(0, E)
    # ATen accumulates up to four contiguous groups serially in FP32.
    # Round only after adding their sum to the running buffer.
    value = tl.full((E,), 0., tl.float32)
    for i in tl.static_range(G):
        value += tl.load(Beta + i * E + expert)
    total = tl.load(Totals + expert).to(tl.float32)
    tl.store(Sum + expert, tl.load(Sum + expert).to(tl.float32) + value)
    tl.store(Load + expert, tl.load(Load + expert).to(tl.float32) + total)
    tl.store(Count, tl.load(Count).to(tl.float32) + G)


def _record_routes(router, beta, totals):
    groups, experts = beta.shape
    buffers = router.beta_sum, router.beta_count, router.load
    if (1 <= groups <= 4 and experts in (4, 8, 16, 32) and beta.is_contiguous()
            and beta.dtype == torch.float32 and router.beta_count.numel() == 1
            and router.beta_sum.shape == router.load.shape == totals.shape == (experts,)
            and all(type(t) is torch.Tensor and t.is_contiguous() and t.device == beta.device
                    and t.dtype in (torch.bfloat16, torch.float32) for t in buffers)):
        _update_router[(1,)](beta, totals, *buffers, experts, groups, num_warps=1)
        torch.autograd.graph.increment_version(buffers)
    else:
        router.beta_sum += beta.sum(0)
        router.beta_count += groups
        router.load += totals.float()


def _shared_tiles(shared, x):
    from moe.model import SwiGLU

    # Only called during local graph capture, after the training graph
    # guard has excluded hooks, overrides and nonstandard parameters.
    # On small outputs and long reductions cuBLAS may split K and round
    # the partials differently. Keep those shapes on the module path.
    if (type(shared) is not SwiGLU or x.size(0) < 4096 or x.size(0) % 128
            or not 512 <= x.size(1) <= 1024 or x.size(1) % 128):
        return False
    layers = shared.gate, shared.up, shared.down
    if any(type(layer) is not torch.nn.Linear or layer.bias is not None for layer in layers):
        return False
    gate, up, down = (layer.weight for layer in layers)
    return (256 <= gate.size(0) <= 1024 and gate.size(0) % 128 == 0 and gate.size(1) == x.size(1)
            and gate.shape == up.shape and gate.shape[::-1] == down.shape
            and _can_map_tiles(x, gate, up, down))


def _routed_ffn(router, experts, x, shared=None):
    """Fast trainer path for the standard QB router and dropless top-two experts."""
    c = router.config
    weights = tuple(w.to(x.dtype) for w in (experts.w_gate, experts.w_up, experts.w_down))
    # Every projection must accept unpadded groups, including empty ones.
    use_tiles = (c.routed_experts in (4, 8, 16, 32)
                 and torch.cuda.get_device_capability(x.device)[0] == 9
                 and all(type(w) in (torch.Tensor, torch.nn.Parameter)
                         and w.device == x.device and w.ndim == 3 and w.size(0) == c.routed_experts
                         and w.is_contiguous() and w.data_ptr() % 16 == 0
                         and all(0 < d <= 4096 and d % 128 == 0 for d in w.shape[1:])
                         for w in weights)
                 and weights[0].shape == weights[1].shape and weights[0].size(2) == x.size(1)
                 and weights[2].shape[1:] == weights[0].shape[1:][::-1])
    group = c.qb_group_rows * router.tokens_per_row
    if x.size(0) % group:
        raise ValueError("a micro-batch must hold whole quantile-balancing groups")
    buf, shared_x, scores, index, beta, slots, ends, totals = _DispatchTwo.apply(
        x, router.weight.to(x.dtype), router.bias.to(x.dtype), group, 1 if use_tiles else experts.ALIGN,
    )
    with torch.no_grad():
        _record_routes(router, beta, totals)

    gates = _TwoGates.apply(scores, index, c.routing_renorm_sum)
    wg, wu, wd = weights
    if use_tiles:
        _count("routed.mlp")
        y = _ExpertFFN.apply(buf, wg, wu, wd, ends)
    else:
        def mm(h, w):
            return torch._grouped_mm(h, w.transpose(-2, -1), offs=ends)

        h = torch.nn.functional.silu(mm(buf, wg)) * mm(buf, wu)
        y = mm(h, wd)
    if shared is not None and _capture_single_document.get() and _shared_tiles(shared, shared_x):
        _count("shared.tiles")
        return _ExpertFFN.apply(shared_x, shared.gate.weight, shared.up.weight, shared.down.weight,
                                None, y, gates, slots)
    extra = shared(shared_x) if shared is not None else None
    if extra is not None and (extra.dtype != x.dtype or extra.device != x.device
                              or extra.shape != x.shape or not extra.is_contiguous()):
        return _CombineTwo.apply(y, gates, slots, None) + extra
    return _CombineTwo.apply(y, gates, slots, extra)

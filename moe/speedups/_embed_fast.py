"""Vectorized BF16 embedding gather and ATen-order sorted row-gradient kernels for MoE speedups."""

from __future__ import annotations

from functools import lru_cache

import torch
import triton
import triton.language as tl

_EMBED_GROUP = 10


@triton.jit
def _embedding_ranges(TOKENS, START, END, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(TOKENS + i, i < n, -1)
    prev = tl.load(TOKENS + i - 1, (i > 0) & (i < n), -1)
    nxt = tl.load(TOKENS + i + 1, i + 1 < n, -1)
    tl.store(START + token, i, (i < n) & (token != prev))
    tl.store(END + token, i + 1, (i < n) & (token != nxt))


@triton.jit
def _embedding_chunks(
    Tokens, Start, End, Perm, Grad, Partials, D: tl.constexpr, GROUP: tl.constexpr, BD: tl.constexpr
):
    index = tl.program_id(0)
    token = tl.load(Tokens + index * GROUP)
    begin = tl.load(Start + token)
    end = tl.load(End + token)
    base = begin + (index * GROUP - begin) // GROUP * GROUP
    if base + GROUP > end:
        return
    cols = tl.program_id(1) * BD + tl.arange(0, BD)
    acc = tl.full((BD,), 0.0, tl.float32)
    for j in tl.static_range(GROUP):
        row = tl.load(Perm + base + j)
        acc += tl.load(Grad + row * D + cols, cols < D, 0.0).to(tl.float32)
    tl.store(Partials + index * D + cols, acc, cols < D)


@triton.jit
def _embedding_rows(
    Tokens,
    Start,
    End,
    Perm,
    Grad,
    Partials,
    Out,
    D: tl.constexpr,
    GROUP: tl.constexpr,
    BD: tl.constexpr,
    LONG: tl.constexpr,
    Dest=None,
):
    LIMIT: tl.constexpr = 8 * GROUP
    pid = tl.program_id(0)
    if LONG:
        token = tl.load(Tokens + pid * LIMIT)
    else:
        token = pid
    begin = tl.load(Start + token)
    end = tl.load(End + token)
    n = end - begin
    if LONG:
        if n < LIMIT or pid != tl.cdiv(begin, LIMIT):
            return
    elif n >= LIMIT:
        return
    cols = tl.program_id(1) * BD + tl.arange(0, BD)
    if Dest is not None:
        addr = tl.load(Dest)
        Out = tl.multiple_of(tl.where(addr == 0, Out, addr.to(tl.pointer_type(tl.bfloat16))), 8)
    out = Out + token.to(tl.int64) * D + cols
    if n == 0:
        tl.store(out, 0.0, cols < D)
        return
    acc = tl.full((BD,), 0.0, tl.float32)
    if n >= GROUP:
        first = tl.cdiv(begin, GROUP)
        for j in range(n // GROUP):
            acc += tl.load(Partials + (first + j) * D + cols, cols < D, 0.0)
    tail = tl.full((BD,), 0.0, tl.float32)
    for j in range(n % GROUP):
        row = tl.load(Perm + begin + n // GROUP * GROUP + j)
        tail += tl.load(Grad + row * D + cols, cols < D, 0.0).to(tl.float32)
    tl.store(out, acc + tail, cols < D)


@triton.jit
def _embedding_counts(Ids, Totals, Counts, n, GROUPS: tl.constexpr, TILE: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    token = tl.load(Ids + i, i < n, 0).to(tl.int32)
    tl.atomic_add(Totals + token + 1, 1, i < n, sem="relaxed")
    tl.atomic_add(Counts + token * GROUPS + i // TILE, 1, i < n, sem="relaxed")


@triton.jit
def _embedding_scatter(
    Ids, Bounds, Counts, Tokens, Perm, n, GROUPS: tl.constexpr, TILE: tl.constexpr, B: tl.constexpr
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    group = tl.program_id(0) // (TILE // B)
    token = tl.load(Ids + i, i < n, 0).to(tl.int32)
    start = tl.load(Bounds + token)

    j = tl.arange(0, GROUPS)
    prev = tl.load(Counts + token[:, None] * GROUPS + j[None, :], j[None, :] < group, 0)
    offset = tl.sum(prev, 1)
    k = group * TILE + tl.arange(0, TILE)
    other = tl.load(Ids + k, k < n, -1).to(tl.int32)
    earlier = (token[:, None] == other[None, :]) & (k[None, :] < i[:, None])
    idx = start + offset + tl.sum(earlier.to(tl.int32), 1)
    tl.store(Tokens + idx, token, i < n)
    tl.store(Perm + idx, i, i < n)


class _RowPlan:
    """Stable GPU grouping in ATen's accumulation order, including long runs."""

    def __init__(self, ids: torch.Tensor, rows: int):
        n = ids.numel()
        tile = 256
        groups = triton.next_power_of_2(triton.cdiv(n, tile))
        if groups <= 64 and rows * groups <= 2**20 and ids.is_contiguous():
            counts = ids.new_zeros((rows, groups), dtype=torch.int32)
            totals = ids.new_zeros((rows + 1,), dtype=torch.int32)
            _embedding_counts[(triton.cdiv(n, 128),)](ids, totals, counts, n, groups, tile, 128)
            bounds = totals.cumsum(0, dtype=torch.int32)
            self.tokens, self.perm = ids.new_empty((2, n), dtype=torch.int32).unbind()
            _embedding_scatter[(triton.cdiv(n, 16),)](
                ids, bounds, counts, self.tokens, self.perm, n, groups, tile, 16, num_warps=2
            )
            self.start, self.end = bounds[:-1], bounds[1:]
            return

        keys = ids.reshape(-1).int()
        self.tokens, self.perm = torch.sort(keys, stable=True)
        self.start, self.end = ids.new_zeros((2, rows), dtype=torch.int32).unbind()
        _embedding_ranges[(triton.cdiv(n, 256),)](self.tokens, self.start, self.end, n, 256)

    def backward(self, grad: torch.Tensor, redirect=None) -> torch.Tensor:
        grad = grad.contiguous()
        d = grad.size(-1)
        bd = min(2048, triton.next_power_of_2(d))
        chunks = triton.cdiv(self.tokens.numel(), _EMBED_GROUP)
        partials = grad.new_empty((chunks, d), dtype=torch.float32)
        out = grad.new_empty((self.start.numel(), d))
        dest = None
        if redirect is not None:
            capture, slot = redirect
            capture.writes.append((slot, out))
            dest = capture.addresses[slot : slot + 1]
        grid = triton.cdiv(d, bd)
        _embedding_chunks[(chunks, grid)](
            self.tokens, self.start, self.end, self.perm, grad, partials, d, _EMBED_GROUP, bd, num_warps=4
        )
        args = self.tokens, self.start, self.end, self.perm, grad, partials, out, d, _EMBED_GROUP
        _embedding_rows[(out.size(0), grid)](*args, bd, False, dest, num_warps=4)
        _embedding_rows[(triton.cdiv(chunks, 8), triton.cdiv(d, 128))](*args, 128, True, dest, num_warps=1)
        return out


@lru_cache(maxsize=1)
def _shared_row_plan(indices: torch.Tensor, rows: int, version: int, stream: int) -> _RowPlan:
    return _RowPlan(indices, rows)


def can_pack_rows(w: torch.Tensor, indices: torch.Tensor) -> bool:
    """Four BF16 elements per 64-bit word, with aligned storage and whole rows."""
    return (
        type(w) in (torch.Tensor, torch.nn.Parameter)
        and w.dtype == torch.bfloat16
        and w.is_cuda
        and w.ndim == 2
        and w.size(0) < 2**31
        and w.size(1) >= 128
        and w.size(1) % 4 == 0
        and w.is_contiguous()
        and w.stride(0) % 4 == 0
        and w.storage_offset() % 4 == 0
        and indices.dtype == torch.long
        and indices.device == w.device
        and w.device.index == torch.cuda.current_device()
        and not indices.is_inference()
        and indices.numel() * w.size(1) < 2**31
    )


class PackedLookup(torch.autograd.Function):
    """Vectorized row gather for plain, dense training embeddings."""

    @staticmethod
    def forward(ctx, weight: torch.Tensor, indices: torch.Tensor, shared: bool, redirect=None) -> torch.Tensor:
        ctx.redirect = redirect
        ctx.rows = weight.size(0)
        ctx.shared = shared
        ctx.save_for_backward(indices)
        wide = (
            weight.size(1) % 8 == 0
            and weight.stride(0) % 8 == 0
            and weight.storage_offset() % 8 == 0
            and weight.data_ptr() % 16 == 0
        )
        packed = weight.view(torch.complex128 if wide else torch.int64)
        rows = indices.reshape(-1, 1).expand(-1, packed.size(1))
        return packed.gather(0, rows).view(weight.dtype).view(*indices.shape, weight.size(1))

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (indices,) = ctx.saved_tensors
        if ctx.shared and not torch.cuda.is_current_stream_capturing():
            stream = torch.cuda.current_stream(indices.device).cuda_stream
            plan = _shared_row_plan(indices, ctx.rows, indices._version, stream)
        else:
            plan = _RowPlan(indices, ctx.rows)
        dw = plan.backward(grad, ctx.redirect)
        return (dw, None, None, None)[: len(ctx.needs_input_grad)]

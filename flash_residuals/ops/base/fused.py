"""Bit-exact fused Triton kernels for base residual connections.

Provides autograd functions reproducing ATen's vectorized BF16/FP32 reduction trees:
- `ResidualMix`: fused `a * x + b * x0`
- `AddNorm`: fused `(x + d, rms_norm(x + d))`
- `MixNorm` / `AddMixNorm` + `GradSum`: fused residual mix and RMSNorm with shared `x0` gradient accumulation
- `ValueResidual`: fused `v + gate.unsqueeze(-1) * e`
"""

from __future__ import annotations

import weakref
from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flash_residuals.ops.common._launch import device_properties, is_sm90
from flash_residuals.ops.common._primitives import (
    _bf,
    _block_tree,
    _dot_lanes,
    _eager_ops,
    _launch_cached,
    _quad,
    _shape,
    _sq_lanes,
    _unpack_dense,
)


def _launch_base(kernel, blocks, warps, tensors, *args):
    _launch_cached(kernel, (blocks, 1, 1), tensors, args, num_warps=warps)


def _norm_buffers(x, m, save_input=False):
    """Allocate independent residuals, normalized values and statistics."""
    ops = _eager_ops(x)
    if ops is not None:
        return ops.norm_buffers(x, m, save_input)
    saved = torch.empty_like(x) if save_input else None
    return saved, torch.empty_like(x), torch.empty_like(x), torch.empty(m, device=x.device, dtype=torch.float32)


def _base_shape(m, n):
    """Return reduction lanes, rounds, rows per program and warps."""
    # The PyTorch 2.8 composite RMSNorm reduces contiguous float4 vectors
    # with one warp per row for this layout. Keep the previous 128-lane
    # implementation for other layouts and versions.
    if (m >= 16 and 128 < n <= 2048 and n % 128 == 0
            and torch.version.cuda and torch.__version__.startswith("2.8.")):
        # Keep the 512-element tile within one warp to avoid a shared
        # memory transpose when combining the four stripes.
        return 32, triton.cdiv(n, 512), 1, 1
    return (*_shape(n), 2, 4)


def _forward_shape(x, m, n):
    lanes, rounds, rows, warps = _base_shape(m, n)
    packed = lanes == 32 and n % 512 == 0 and is_sm90(x.get_device())
    # Two independent warps share a block at intermediate widths.
    # Keep the one-warp layout for short grids, incomplete pairs and
    # the widest rows, whose packed inputs already limit occupancy.
    if packed and 1024 <= n <= 1536 and m >= 8192 and m % 2 == 0:
        rows = warps = 2
    return lanes, rounds, rows, warps, packed


@triton.jit
def _sum32_pairs(s):
    """ATen's shuffle tree with increasing offsets 1, 2, 4, 8, 16."""
    R: tl.constexpr = s.shape[0]
    for j in tl.static_range(5):
        s = tl.sum(tl.reshape(s, (R, 16 >> j, 2)), axis=2)
    return tl.reshape(s, (R,))


@triton.jit
def _accumulate_vectors(acc, x, y):
    # Load full 512-value tiles, then consume four vectors per lane.
    rows: tl.constexpr = x.shape[0]
    p = tl.reshape(libdevice.mul_rn(x, y), (rows, 2, 2, 128))
    even, odd = tl.split(tl.permute(p, (0, 3, 1, 2)))
    p0, p2 = tl.split(even)
    p1, p3 = tl.split(odd)
    return (((acc+p0)+p1)+p2)+p3


@triton.jit
def _sum_warp_vectors(acc):
    # Combine per-position vector sums in ATen's left-to-right order.
    a, b, c, d = _quad(acc, 32)
    return _sum32_pairs(((a+b)+c)+d)


@triton.jit
def _composite_grad(g, v, rstd, dot, N: tl.constexpr):
    # Keep each multiplication rounded before the final addition, as in
    # the eager FP32 graph for x * rsqrt(mean(x**2) + eps).
    coeff = (-0.5*dot) * (rstd*rstd*rstd) * tl.div_rn(1., N*1.)
    return _bf(libdevice.mul_rn(g, rstd[:, None]) + libdevice.mul_rn(2.*v, coeff[:, None]))


# These operators have BF16 operands and an explicit BF16 rounding
# boundary in eager mode. On SM90 compute two at once, keeping multiply
# and add separate. Expand again before any norm or gradient reduction.
@triton.jit
def _bf_mul(x, y, PACKED: tl.constexpr):
    if PACKED:
        return tl.inline_asm_elementwise(
            "mul.rn.bf16x2 $0, $1, $2;", constraints="=r,r,r",
            args=[x.to(tl.bfloat16), y.to(tl.bfloat16)], dtype=tl.bfloat16, is_pure=True, pack=2,
        ).to(tl.float32)
    else:
        return _bf(x * y)


@triton.jit
def _bf_add(x, y, PACKED: tl.constexpr):
    if PACKED:
        return tl.inline_asm_elementwise(
            "add.rn.bf16x2 $0, $1, $2;", constraints="=r,r,r",
            args=[x.to(tl.bfloat16), y.to(tl.bfloat16)], dtype=tl.bfloat16, is_pure=True, pack=2,
        ).to(tl.float32)
    else:
        return _bf(x + y)


@triton.jit
def _bf_mix(a, x, b, x0, PACKED: tl.constexpr):
    return _bf_add(_bf_mul(a, x, PACKED), _bf_mul(b, x0, PACKED), PACKED)


@triton.jit
def _base_norm_fwd(A, U, D, B_, X0, X, S, Y, RSTD, M, eps, N: tl.constexpr, L: tl.constexpr,
                   ROUNDS: tl.constexpr, ROWS: tl.constexpr, PACKED: tl.constexpr = False):
    # Keep the normalized result at ordinary L2 priority for the
    # next layer. Consumed operands and residual side outputs have
    # longer reuse distances, so evict them first.
    # Alternate the traversal of mix and add stages. Start the next
    # stage with the last rows produced, while they are still in L2.
    pid = tl.program_id(0)
    if D is not None:
        pid = tl.num_programs(0) - 1 - pid
    rows = pid*ROWS + tl.arange(0, ROWS)
    live = rows < M
    if A is not None:
        a = _bf(tl.load(A))
        b = _bf(tl.load(B_))
    composite: tl.constexpr = L == 32 and N > 128
    # One warp owns a full packed row. Read four contiguous BF16 values
    # per lane, matching ATen's FP32 accumulators without a transpose.
    striped: tl.constexpr = (PACKED and composite) and (N % 128 == 0)
    tile: tl.constexpr = 128 if striped else (512 if composite else 4*L)
    count: tl.constexpr = N // 128 if striped else ROUNDS
    acc = tl.zeros((ROWS, 128 if composite else L), tl.float32)
    values = ()
    us, ds, x0s = (), (), ()
    if striped:
        if pid * ROWS >= M:
            return
        # Issue the entire row before the first store. Keep the source
        # operands packed until the corresponding add or mix.
        for c in tl.static_range(count):
            offset = rows[:, None].to(tl.int64)*N + c*tile + tl.arange(0, tile)[None, :]
            us += (tl.load(U+offset, eviction_policy="evict_first"),)
            if D is not None:
                ds += (tl.load(D+offset, eviction_policy="evict_first"),)
            if A is not None:
                x0s += (tl.load(X0+offset, eviction_policy="evict_first"),)
    for c in tl.static_range(count):
        cols = c*tile+tl.arange(0, tile)
        mask = None if striped else live[:, None] & (cols < N)[None, :]
        offset = rows[:, None].to(tl.int64)*N+cols[None, :]
        x = us[c] if striped else tl.load(U+offset, mask=mask, other=0., eviction_policy="evict_first").to(tl.float32)
        if D is not None:
            delta = ds[c] if striped else tl.load(D+offset, mask=mask, other=0., eviction_policy="evict_first").to(tl.float32)
            x = _bf_add(x, delta, PACKED)
            if X is not None:
                tl.store(X+offset, x.to(tl.bfloat16), mask=mask, eviction_policy="evict_first")
        if A is not None:
            x0 = x0s[c] if striped else tl.load(X0+offset, mask=mask, other=0., eviction_policy="evict_first").to(tl.float32)
            v = _bf_mix(a, x, b, x0, PACKED)
        else:
            v = x
        tl.store(S+offset, v.to(tl.bfloat16), mask=mask, eviction_policy="evict_first")
        if composite:
            values += (v,)
            if striped:
                acc += libdevice.mul_rn(v, v)
            else:
                acc = _accumulate_vectors(acc, v, v)
        else:
            acc = _sq_lanes(v, acc, L)
    if composite:
        mean = libdevice.mul_rn(_sum_warp_vectors(acc), tl.div_rn(1., N*1.))
    else:
        mean = tl.div_rn(_block_tree(acc, L), N*1.)
    rstd = libdevice.rsqrt(mean+eps)
    tl.store(RSTD+rows, rstd, mask=live)
    for c in tl.static_range(count):
        cols = c*tile+tl.arange(0, tile)
        mask = None if striped else live[:, None] & (cols < N)[None, :]
        offset = rows[:, None].to(tl.int64)*N+cols[None, :]
        if composite:
            v = values[c]
        else:
            v = tl.load(S+offset, mask=mask, other=0.).to(tl.float32)
        tl.store(Y+offset, (rstd[:, None]*v).to(tl.bfloat16), mask=mask)


@triton.jit
def _add_rms_fwd(X, D, S, Y, RSTD, M, eps, N: tl.constexpr, L: tl.constexpr,
                 ROUNDS: tl.constexpr, ROWS: tl.constexpr, PACKED: tl.constexpr = False):
    _base_norm_fwd(None, X, D, None, None, None, S, Y, RSTD, M, eps, N, L, ROUNDS, ROWS, PACKED)


@triton.jit
def _norm_stat(G, X, rows, rstd, live, N: tl.constexpr, L: tl.constexpr, ROUNDS: tl.constexpr):
    """ATen's backward statistic of one row, in its order."""
    R: tl.constexpr = rows.shape[0]
    composite: tl.constexpr = L == 32 and N > 128
    tile: tl.constexpr = 512 if composite else 4*L
    s = tl.zeros((R, 128 if composite else L), tl.float32)
    r = tl.broadcast_to(rstd[:, None], (R, L))
    for c in tl.static_range(ROUNDS):
        cols = c*tile+tl.arange(0, tile)
        mask = live[:, None] & (cols < N)[None, :]
        offset = rows[:, None].to(tl.int64)*N+cols[None, :]
        g = tl.load(G+offset, mask=mask, other=0.).to(tl.float32)
        x = tl.load(X+offset, mask=mask, other=0.).to(tl.float32)
        if composite:
            s = _accumulate_vectors(s, g, x)
        else:
            s = _dot_lanes(g, x, r, s, L)
    if composite:
        return _sum_warp_vectors(s)
    else:
        return _block_tree(s, L)


def _row_stride(g, *, padded=False):
    """Dense (-1), scalar (0), per-row (1), feature (2) or a physical row pitch."""
    if g is None or g.is_contiguous():
        return -1
    if g.stride(-1) == 0:
        if all(i == 0 or n == 1 for n, i in zip(g.shape, g.stride())):
            return 0
        if g[..., 0].is_contiguous():
            return 1
    elif g.stride(-1) == 1:
        # A regular slice with padding and a shared feature vector
        # both give dense products against the contiguous activation.
        # Keep transposes and partially broadcast batches on ATen.
        pitch, rows = None, 1
        for size, stride in zip(reversed(g.shape[:-1]), reversed(g.stride()[:-1])):
            if size == 1:
                continue
            if pitch is None:
                pitch = stride
            if stride != pitch * rows:
                return None
            rows *= size
        if pitch == 0:
            return 2
        if padded and pitch is not None and pitch > g.shape[-1]:
            return pitch
    return None


@triton.jit
def _upstream(P, rows, offset, STRIDE: tl.constexpr, N: tl.constexpr):
    # Both callers own whole, in-bounds rows. A loss may consume only
    # one output, or supply one scalar for a complete reduction.
    if P is None:
        return tl.full(offset.shape, 0., tl.bfloat16)
    elif STRIDE == -1:
        return tl.load(P + offset)
    elif STRIDE >= 2:
        pitch: tl.constexpr = 0 if STRIDE == 2 else STRIDE
        return tl.load(P + offset + rows[:, None].to(tl.int64) * (pitch - N))
    else:
        value = tl.load(P + rows * STRIDE)
        return tl.broadcast_to(value[:, None], offset.shape)


@triton.jit
def _add_stripes(X, G, R, RSTD, DX, PREV, DD, M, N: tl.constexpr,
                 G_STRIDE: tl.constexpr, R_STRIDE: tl.constexpr):
    """One warp per row, matching the four-value lanes of the forward."""
    rows = tl.program_id(0) + tl.arange(0, 1)
    live = rows < M
    rstd = tl.load(RSTD+rows, mask=live, other=0.)
    values = ()
    updates = ()
    s = tl.zeros((1, 128), tl.float32)
    base = rows[:, None].to(tl.int64)*N + tl.arange(0, 128)[None, :]
    # Keep each full stripe across the dot product. The gradient
    # products and the reduction must round independently in FP32.
    for c in tl.static_range(N//128):
        i = base + c*128
        g = _upstream(G, rows, i, G_STRIDE, N)
        res = _upstream(R, rows, i, R_STRIDE, N)
        x = tl.load(X+i, mask=live[:, None], other=0.)
        values += ((g, x, res),)
        if PREV is not None:
            updates += (tl.load(PREV+i, mask=live[:, None], other=0.),)
        s += libdevice.mul_rn(g.to(tl.float32), x.to(tl.float32))
    dot = _sum_warp_vectors(s)
    for c in tl.static_range(N//128):
        g, x, res = values[c]
        dx = _composite_grad(g.to(tl.float32), x.to(tl.float32), rstd, dot, N)
        d = _bf_add(dx, res, True)
        tl.store(DX+base+c*128, d.to(tl.bfloat16), mask=live[:, None])
        if PREV is not None:
            dd = _bf_add(updates[c], d, True)
            tl.store(DD+base+c*128, dd.to(tl.bfloat16), mask=live[:, None])


@triton.jit
def _add_rms_bwd(G, R, X, RSTD, DX, M, N: tl.constexpr, L: tl.constexpr, ROUNDS: tl.constexpr, ROWS: tl.constexpr,
                 NORMED: tl.constexpr):
    """Norm backward plus the residual gradient, which autograd would add in a kernel of its own.

    NORMED: X is already the norm's output, x*rstd rounded to BF16.
    """
    rows = tl.program_id(0)*ROWS+tl.arange(0, ROWS)
    live = rows < M
    rstd = tl.load(RSTD+rows, mask=live, other=0.)
    unit = tl.where(live, 1., 0.) if NORMED else rstd
    tile: tl.constexpr = 512 if (L == 32 and N > 128) else 4*L
    stat = _norm_stat(G, X, rows, unit, live, N, L, ROUNDS)
    fh: tl.constexpr = N*1.
    term = tl.div_rn(1., fh)*rstd
    for c in tl.static_range(ROUNDS):
        cols = c*tile+tl.arange(0, tile)
        mask = live[:, None] & (cols < N)[None, :]
        offset = rows[:, None].to(tl.int64)*N+cols[None, :]
        g = tl.load(G+offset, mask=mask, other=0.).to(tl.float32)
        x = tl.load(X+offset, mask=mask, other=0.).to(tl.float32)
        if (L == 32 and N > 128) and not NORMED:
            dx = _composite_grad(g, x, rstd, stat, N)
        else:
            f = fh*g-libdevice.mul_rn(x*unit[:, None], tl.broadcast_to(stat[:, None], (ROWS, tile)))
            dx = _bf(f*term[:, None])
        d = dx+tl.load(R+offset, mask=mask, other=0.).to(tl.float32)
        tl.store(DX+offset, d.to(tl.bfloat16), mask=mask)


def _strided_norm_grad(gs, gy, s, rstd):
    # Keep the gradient's stride until the reduction. Changing it first
    # can make ATen use a different thread order for a transposed input.
    r = rstd.view(*s.shape[:-1], 1)
    x = s.float()
    g = gy.float()
    dot = (g*x).sum(-1, keepdim=True)
    coeff = (-0.5*dot) * (r*r*r) / s.shape[-1]
    dy = (g*r + 2*x*coeff).bfloat16()
    # Adding a materialized zero here would change the stride of dy
    # and hence the reduction order of the previous layer.
    return dy if gs is None else gs + dy


def _take_pending(ctx, name):
    # A retained or reentrant graph task must never consume another
    # task's buffer. Release each reference as soon as the node runs.
    token = getattr(ctx, name, None)
    if token is not None and token[0] == torch._C._current_graph_task_id():
        delattr(ctx, name)
        return token[1]
    return None


# The joint VJP amortizes the ownership checks once the activation is
# large enough for the vectorized scalar reduction. _sum_ctas also
# verifies the exact device-specific reduction geometry at backward.
_MIN_CHAIN_ELEMENTS = 1024 * 1024


class AddNorm(torch.autograd.Function):
    """s = x+d and norm(s) in one pass; backward also adds the gradient arriving through s.

    `keep_output` differentiates from norm(s) instead of s, which frees s for ResidualLinear to
    overwrite, at the price of the rounding of norm(s).
    """
    keep_output = False

    @staticmethod
    def forward(ctx, x, d):
        n = x.shape[-1]; m = x.numel()//n
        lanes, rounds, rows, warps, ctx.packed = _forward_shape(x, m, n)
        _, s, y, rstd = _norm_buffers(x, m)
        _launch_base(_add_rms_fwd, triton.cdiv(m, rows), warps, (x, d, s, y, rstd),
                     m, torch.finfo(torch.float32).eps, n, lanes, rounds, rows, ctx.packed)
        ctx.normed = AddNorm.keep_output
        # On smaller activations dispatch costs can outweigh one saved read and write.
        if (ctx.packed and not ctx.normed and x.numel() >= _MIN_CHAIN_ELEMENTS
                and not torch.compiler.is_compiling() and type(x) is torch.Tensor):
            ctx._source = weakref.ref(x)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(y if ctx.normed else s, rstd)
        return s, y

    @staticmethod
    def backward(ctx, gs, gy):
        s, rstd, gs, gy = _unpack_dense(ctx, gs, gy)
        n = s.shape[-1]; m = s.numel()//n
        lanes, rounds, rows, warps = _base_shape(m, n)
        prev = _take_pending(ctx, "_update")
        if gy is None:
            dx = torch.zeros_like(s) if gs is None else gs
            return dx, dx if prev is None else prev + dx
        if ctx.packed and not ctx.normed:
            g_stride, r_stride = _row_stride(gy, padded=True), _row_stride(gs, padded=True)
            if g_stride is not None:
                if r_stride is None:
                    gs, r_stride = gs.contiguous(), -1
                elif prev is not None and hasattr(ctx, "_source"):
                    joined = _join_mix(ctx, gs, gy, s, rstd, prev)
                    if joined is not None:
                        return None, joined
                dx = torch.empty_like(s)
                dd = torch.empty_like(dx) if prev is not None else None
                _launch_base(_add_stripes, m, 1, (s, gy, gs, rstd, dx, prev, dd),
                             m, n, g_stride, r_stride)
                return dx, dd if prev is not None else dx
        if lanes == 32 and not ctx.normed and not gy.is_contiguous():
            dx = _strided_norm_grad(gs, gy, s, rstd)
            return dx, dx if prev is None else prev + dx
        if gs is None:
            gs = torch.zeros_like(s)
        dx = torch.empty_like(s)
        tensors = (gy.contiguous(), gs.contiguous(), s, rstd, dx)
        _launch_base(_add_rms_bwd, triton.cdiv(m, rows), warps, tensors, m, n, lanes, rounds, rows, ctx.normed)
        return dx, dx


@triton.jit
def _mix_rms_fwd(A, X, B_, X0, S, Y, RSTD, M, eps, N: tl.constexpr, L: tl.constexpr,
                 ROUNDS: tl.constexpr, ROWS: tl.constexpr, PACKED: tl.constexpr = False):
    _base_norm_fwd(A, X, None, B_, X0, None, S, Y, RSTD, M, eps, N, L, ROUNDS, ROWS, PACKED)


@triton.jit
def _add_mix_rms_fwd(A, U, D, B_, X0, X, S, Y, RSTD, M, eps, N: tl.constexpr, L: tl.constexpr, ROUNDS: tl.constexpr,
                     ROWS: tl.constexpr, PACKED: tl.constexpr = False):
    _base_norm_fwd(A, U, D, B_, X0, X, S, Y, RSTD, M, eps, N, L, ROUNDS, ROWS, PACKED)


@triton.jit
def _mix_rms_bwd(G, R, A, X, B_, X0, RSTD, DX, DX0, PX, PX0, M, N: tl.constexpr, L: tl.constexpr, ROUNDS: tl.constexpr,
                 ROWS: tl.constexpr, PARTIAL: tl.constexpr, ACCUMULATE: tl.constexpr):
    rows = tl.program_id(0)*ROWS+tl.arange(0, ROWS)
    sa = 0.; sb = 0.
    live = rows < M
    a = _bf(tl.load(A)); b = _bf(tl.load(B_))
    rstd = tl.load(RSTD+rows, mask=live, other=0.)
    composite: tl.constexpr = L == 32 and N > 128
    tile: tl.constexpr = 512 if composite else 4*L
    acc = tl.zeros((ROWS, 128 if composite else L), tl.float32)
    r = tl.broadcast_to(rstd[:, None], (ROWS, L))
    for c in tl.static_range(ROUNDS):
        cols = c*tile+tl.arange(0, tile)
        mask = live[:, None] & (cols < N)[None, :]
        offset = rows[:, None].to(tl.int64)*N+cols[None, :]
        g = tl.load(G+offset, mask=mask, other=0.).to(tl.float32)
        x = tl.load(X+offset, mask=mask, other=0.).to(tl.float32)
        x0 = tl.load(X0+offset, mask=mask, other=0.).to(tl.float32)
        v = tl.where(mask, _bf(_bf(a*x)+_bf(b*x0)), 0.)
        if composite:
            acc = _accumulate_vectors(acc, g, v)
        else:
            acc = _dot_lanes(g, v, r, acc, L)
    if composite:
        stat = _sum_warp_vectors(acc)
    else:
        stat = _block_tree(acc, L)
    fh: tl.constexpr = N*1.
    term = tl.div_rn(1., fh)*rstd
    for c in tl.static_range(ROUNDS):
        cols = c*tile+tl.arange(0, tile)
        mask = live[:, None] & (cols < N)[None, :]
        offset = rows[:, None].to(tl.int64)*N+cols[None, :]
        g = tl.load(G+offset, mask=mask, other=0.).to(tl.float32)
        x = tl.load(X+offset, mask=mask, other=0.).to(tl.float32)
        x0 = tl.load(X0+offset, mask=mask, other=0.).to(tl.float32)
        v = _bf(_bf(a*x)+_bf(b*x0))
        if composite:
            dx = _composite_grad(g, v, rstd, stat, N)
        else:
            f = fh*g-libdevice.mul_rn(v*rstd[:, None], tl.broadcast_to(stat[:, None], (ROWS, tile)))
            dx = _bf(f*term[:, None])
        t = _bf(dx+tl.load(R+offset, mask=mask, other=0.).to(tl.float32))
        tl.store(DX+offset, (t*a).to(tl.bfloat16), mask=mask)
        if ACCUMULATE:
            tl.store(DX0+offset, (tl.load(DX0+offset, mask=mask, other=0.).to(tl.float32)+_bf(t*b)).to(tl.bfloat16), mask=mask)
        else:
            tl.store(DX0+offset, (t*b).to(tl.bfloat16), mask=mask)
        if PARTIAL:
            sa += tl.sum(_bf(t*x)); sb += tl.sum(_bf(t*x0))
        else:
            tl.store(PX+offset, (t*x).to(tl.bfloat16), mask=mask)
            tl.store(PX0+offset, (t*x0).to(tl.bfloat16), mask=mask)
    if PARTIAL:
        tl.store(PX+tl.program_id(0), sa)
        tl.store(PX0+tl.program_id(0), sb)


@lru_cache(maxsize=16)
def _sum_wave(device):
    props = device_properties(device)
    return props.multi_processor_count * (props.max_threads_per_multi_processor // 512)


def _sum_ctas(x):
    """Match ATen Reduce.cuh for large contiguous BF16 sums on CUDA.

    ATen splits the reduction over 512-thread blocks before vectorizing
    each load. The grid targets one wave, subject to a minimum of 16
    and maximum of 256 scalar elements per thread. Keep torch.sum for
    tails, less common small grids and unverified ATen versions.
    """
    size = x.numel()
    if (size % 2048 or size < 2048 * 512 or x.dtype != torch.bfloat16
            or not torch.version.cuda or not torch.__version__.startswith("2.8.")):
        return 0
    wave = _sum_wave(x.get_device())
    if size > 256 * 512 * wave or size >= 2**30:
        return 0
    if size >= 16 * 512 * wave:
        return wave
    # STEP and CTAS specialize three kernels. Bound the number of
    # variants for short inputs by allowing multiples of 64 blocks.
    return size // (16 * 512) if size % (16 * 512 * 64) == 0 else 0


@triton.jit
def _aten_block_sum(s):
    """ATen's 512-thread contiguous sum: halve down to one warp, then
    shuffle with increasing offsets 1, 2, 4, 8, 16.
    """
    if s.shape[0] == 512:
        s = tl.sum(tl.reshape(s, (2, 256)), axis=0)
        s = tl.sum(tl.reshape(s, (2, 128)), axis=0)
    s = tl.sum(tl.reshape(s, (2, 64)), axis=0)
    s = tl.sum(tl.reshape(s, (2, 32)), axis=0)
    for j in tl.static_range(5):
        s = tl.sum(tl.reshape(s, (16 >> j, 2)), axis=1)
    return tl.sum(s, axis=0)


@triton.jit
def _vec4_sums(s):
    """Sequentially combine the four FP32 accumulators of each ATen lane."""
    a, b, c, d = _quad(s, s.shape[1] // 4)
    return ((a+b)+c)+d


@triton.jit
def _sum_vec4(s):
    lanes = _vec4_sums(tl.reshape(s, (1, 2048)))
    return _aten_block_sum(tl.reshape(lanes, (512,)))


@triton.jit
def _reduce_coefficient(P, CTAS: tl.constexpr, FP32_SUM: tl.constexpr):
    """Final block of the ATen scalar reduction, one program per coefficient."""
    offsets = tl.arange(0, 512)
    base = P + tl.program_id(0) * CTAS
    s = tl.zeros((512,), tl.float32)
    for i in tl.static_range((CTAS + 511) // 512):
        k = offsets + 512*i
        s += tl.load(base+k, mask=k < CTAS, other=0.)
    # Under CUDA autocast, ATen promotes BF16 sum to FP32. In ordinary
    # backward it rounds the sum before returning the scalar gradient.
    total = _aten_block_sum(s)
    return total if FP32_SUM else _bf(total)


@triton.jit
def _reduce_pairs(P, S, CTAS: tl.constexpr, FP32_SUM: tl.constexpr = False):
    tl.store(S+tl.program_id(0), _reduce_coefficient(P, CTAS, FP32_SUM))


@triton.jit
def _reduce_chain(S, PARTS, CTAS: tl.constexpr, FP32_SUM: tl.constexpr):
    # Round each independent reduction before the ordered FP32 additions.
    total = _reduce_coefficient(PARTS[0], CTAS, FP32_SUM)
    for i in tl.static_range(1, len(PARTS)):
        total += _reduce_coefficient(PARTS[i], CTAS, FP32_SUM)
    tl.store(S+tl.program_id(0), total)


@triton.jit
def _mix_gradient(G, i, live, MODE: tl.constexpr, WIDTH: tl.constexpr):
    """Index a dense gradient or one shared scalar, row value or feature vector."""
    if MODE == 0:
        return tl.load(G).to(tl.float32)
    else:
        j = i if MODE == -1 else (i // WIDTH if MODE == 1 else i % WIDTH)
        # The tail kernel masks its stores with the same predicate.
        return tl.load(G+j, mask=live).to(tl.float32)


@triton.jit
def _mix_bwd_reduce(G, A, X, B_, X0, DX, DX0, P, n, CTAS: tl.constexpr, ACCUMULATE: tl.constexpr,
                    MODE: tl.constexpr, WIDTH: tl.constexpr):
    """Fuse the contiguous BF16 product reduction into mix backward."""
    pid = tl.program_id(0)
    a = _bf(tl.load(A))
    b = _bf(tl.load(B_))
    sa = tl.zeros((2048,), tl.float32)
    sb = tl.zeros((2048,), tl.float32)
    cols = tl.arange(0, 2048)
    # Prefetch the next tile of all three inputs. Each lane still sums
    # every CTAS-th tile in increasing order, as in the ATen reduction.
    for block in tl.range(pid, tl.cdiv(n, 2048), CTAS, num_stages=2):
        i = block*2048 + cols
        g = _mix_gradient(G, i, None, MODE, WIDTH)
        x = tl.load(X+i).to(tl.float32)
        x0 = tl.load(X0+i).to(tl.float32)
        tl.store(DX+i, (g*a).to(tl.bfloat16))
        dx0 = (g*b).to(tl.bfloat16)
        if ACCUMULATE:
            dx0 = tl.load(DX0+i) + dx0
        tl.store(DX0+i, dx0)
        sa += _bf(g*x)
        sb += _bf(g*x0)
    tl.store(P+pid, _sum_vec4(sa))
    tl.store(P+CTAS+pid, _sum_vec4(sb))


@triton.jit
def _sum_accumulators(ACC, P):
    pid = tl.program_id(0)
    lanes = tl.load(ACC+pid*512+tl.arange(0, 512))
    tl.store(P+pid, _aten_block_sum(lanes))


@triton.jit
def _sum_chain(ACC, P, OTHERS):
    # A warp reduces the same 512-lane group from each mix. The
    # per-mix reductions are independent and share the block index.
    _sum_accumulators(ACC, P)
    for i in tl.static_range(len(OTHERS)):
        _sum_accumulators(OTHERS[i][0], OTHERS[i][1])


@triton.jit
def _slice_sum(sums, ROUNDS: tl.constexpr):
    """Reduce 2048 consecutive elements, arranged in 512-element stripes."""
    # Each stripe contributes 128 lanes. Combine opposite stripes
    # first (0+2 and 1+3) in the order of the contiguous ATen block.
    if ROUNDS == 1:
        return _aten_block_sum(tl.reshape(_vec4_sums(sums[0]), (512,)))
    elif ROUNDS == 2:
        even = tl.sum(_vec4_sums(sums[0]), axis=0)
        odd = tl.sum(_vec4_sums(sums[1]), axis=0)
        return _aten_block_sum(even + odd)
    else:
        even = _vec4_sums(sums[0]) + _vec4_sums(sums[2])
        odd = _vec4_sums(sums[1]) + _vec4_sums(sums[3])
        return _aten_block_sum(tl.reshape(even + odd, (128,)))


@triton.jit
def _load_direct(ptr, row, N: tl.constexpr, C: tl.constexpr):
    """Read one aligned BF16 quad per lane without staging the tile in shared memory."""
    addr = ptr + row*N + C*512 + tl.arange(0, 128)*4
    a, b, c, d = tl.inline_asm_elementwise(
        "ld.global.v4.b16 {$0,$1,$2,$3}, [$4];", constraints="=h,=h,=h,=h,l",
        args=[addr.to(tl.uint64)], dtype=(tl.bfloat16, tl.bfloat16, tl.bfloat16, tl.bfloat16),
        is_pure=False, pack=1,
    )
    return tl.reshape(tl.join(tl.join(a, c), tl.join(b, d)), (1, 512))


@triton.jit
def _mix_rms_acc(X, G, R, A, B_, X0, RSTD, DX, DX0, ACC, Z, PREV, DD, M,
                 N: tl.constexpr, ROUNDS: tl.constexpr, STEP: tl.constexpr, ACCUMULATE: tl.constexpr,
                 PACKED: tl.constexpr = False, ROWS: tl.constexpr = 1, STAGES: tl.constexpr = 2,
                 FUSE: tl.constexpr = False, DIRECT: tl.constexpr = False,
                 G_STRIDE: tl.constexpr = -1, R_STRIDE: tl.constexpr = -1):
    """Assign rows with a stride of CTAS * 2048 elements to each program.

    Keep two FP32 accumulators per column across rows, in the same
    order as ATen's strided vector loads. The same 512-value tiles
    each contribute four consecutive vectors per lane to the RMS sum.
    """
    pid = tl.program_id(0)
    a = _bf(tl.load(A))
    b = _bf(tl.load(B_))
    sa = ()
    sb = ()
    for c in tl.static_range(ROUNDS):
        sa += (tl.zeros((ROWS, 512), tl.float32),)
        sb += (tl.zeros((ROWS, 512), tl.float32),)
    # Stage the residual gradient alongside the three inputs to the
    # dot product. With packed arithmetic a second stage is enough
    # to overlap the loads with the reduction, even for wide rows.
    # With only a broadcast residual, t*a and t*b can be scalars.
    # Reserve packed BF16x2 arithmetic for per-channel products.
    pairs: tl.constexpr = PACKED and G is not None
    for row in tl.range(pid*ROWS, M, STEP, num_stages=STAGES):
        rows = row + tl.arange(0, ROWS)
        rstd = tl.load(RSTD+rows)
        acc = tl.zeros((ROWS, 128), tl.float32)
        inputs = ()
        for c in tl.static_range(ROUNDS):
            offset = rows[:, None]*N + c*512 + tl.arange(0, 512)[None, :]
            res = _upstream(R, rows, offset, R_STRIDE, N)
            g = _upstream(G, rows, offset, G_STRIDE, N).to(tl.float32)
            if DIRECT:
                # For AddNorm after a mix the dot product uses only G and
                # the saved sum. Stage these with R, leaving space for more
                # concurrent blocks by fetching the other operands later.
                v = tl.load(Z+offset).to(tl.float32)
                if ROUNDS == 3:
                    inputs += ((g, v, res),)
                else:
                    inputs += ((g, v, res, tl.load(PREV+offset), tl.load(DX0+offset)),)
            else:
                x = tl.load(X+offset).to(tl.float32)
                x0 = tl.load(X0+offset).to(tl.float32)
                if Z is None:
                    v = _bf_mix(a, x, b, x0, PACKED)
                    inputs += ((x, x0, g, v, res),)
                else:
                    v = tl.load(Z+offset).to(tl.float32)
                    inputs += ((x, x0, g, v, res, tl.load(PREV+offset), tl.load(DX0+offset)),)
            acc = _accumulate_vectors(acc, g, v)
        stat = _sum_warp_vectors(acc)
        next_a = ()
        next_b = ()
        for c in tl.static_range(ROUNDS):
            offset = rows[:, None]*N + c*512 + tl.arange(0, 512)[None, :]
            if DIRECT:
                x = _load_direct(X, row, N, c).to(tl.float32)
                x0 = _load_direct(X0, row, N, c).to(tl.float32)
                if ROUNDS == 3:
                    g, v, res = inputs[c]
                    prev = _load_direct(PREV, row, N, c)
                    old = _load_direct(DX0, row, N, c)
                else:
                    g, v, res, prev, old = inputs[c]
            elif Z is None:
                x, x0, g, v, res = inputs[c]
            else:
                x, x0, g, v, res, prev, old = inputs[c]
            if G is None:
                t = res.to(tl.float32)
            else:
                norm_grad = _composite_grad(g, v, rstd, stat, N)
                t = _bf_add(norm_grad, res.to(tl.float32), PACKED)
            dx = _bf_mul(t, a, pairs) if pairs else t*a
            dx0 = _bf_mul(t, b, pairs) if pairs or ACCUMULATE else t*b
            tl.store(DX+offset, dx.to(tl.bfloat16))
            if Z is not None:
                tl.store(DD+offset, _bf_add(prev, t, PACKED).to(tl.bfloat16))
                dx0 = old.to(tl.float32) + dx0
            elif ACCUMULATE:
                dx0 = tl.load(DX0+offset).to(tl.float32) + dx0
            tl.store(DX0+offset, dx0.to(tl.bfloat16))
            next_a += (sa[c] + _bf_mul(t, x, PACKED),)
            next_b += (sb[c] + _bf_mul(t, x0, PACKED),)
        sa = next_a
        sb = next_b
    if FUSE:
        tl.static_assert(ROWS * N == 2048)
        tl.store(ACC + pid, _slice_sum(sa, ROUNDS))
        tl.store(ACC + STEP // ROWS + pid, _slice_sum(sb, ROUNDS))
    else:
        # The stride is an exact multiple of 2048 elements, so all four
        # components of an ATen lane are already local. Write one value
        # per lane, leaving only the block reduction for the next kernel.
        for c in tl.static_range(ROUNDS):
            k = pid*(N//4) + c*128 + tl.arange(0, 128)[None, :]
            tl.store(ACC+k, _vec4_sums(sa[c]))
            tl.store(ACC+(N//4)*STEP+k, _vec4_sums(sb[c]))


def _finish_sums(partials, ctas, result=None):
    if result is None:
        result = torch.empty(2, device=partials.device, dtype=torch.float32)
    _launch_base(_reduce_pairs, 2, 1, (partials, result), ctas, torch.is_autocast_enabled("cuda"))
    return result.unbind()


def _finish_chain(shared, partials=None, result=None):
    """Flush the small private coefficient reductions in backward order."""
    parts = shared.coefficients
    if partials is not None:
        parts.append(partials)
        if shared.pending > 1:
            return None, None
    shared.coefficients = None
    if result is None:
        result = parts[0].new_empty(2)
    ctas = parts[0].shape[1]
    if shared.stripes:
        acc, dest = shared.stripes[0]
        if len(shared.stripes) == 1:
            _launch_base(_sum_accumulators, 2 * ctas, 1, (acc, dest))
        else:
            _launch_base(_sum_chain, 2 * ctas, 1, (acc, dest, tuple(shared.stripes[1:])))
        shared.stripes.clear()
    _launch_base(_reduce_chain, 2, 1, (result, tuple(parts)), ctas, shared.fp32)
    return result.unbind()


class GradSum:
    """The gradient of x0 across the blocks that share it, kept here instead of in autograd's buffer."""
    __slots__ = ("total", "pending", "coefficients", "fp32", "stripes")

    def __init__(self):
        self.total, self.pending = None, 0
        self.coefficients = None


def _chain_sum(ctx, x0, update=False):
    """Find residual and update sums whose order is fixed by data flow."""
    if ctx.shared is not None or torch.compiler.is_compiling():
        return ctx.shared, None
    shared = _take_pending(ctx, "_leaf_sum")
    if (type(x0) is not torch.Tensor or x0.numel() < _MIN_CHAIN_ELEMENTS
            or not torch.__version__.startswith("2.8.") or MixNorm.partial_sums
            or x0.shape[-1] % 512 or x0.shape[-1] > 2048):
        return shared, None
    mix = shared is None and x0.is_leaf and x0.requires_grad and x0.is_contiguous()
    if not (mix or update) or not _sum_ctas(x0):
        return shared, None
    ops = _eager_ops(x0)
    if ops is None:
        return shared, None
    types = (AddNorm._backward_cls, MixNorm._backward_cls,
             AddMixNorm._backward_cls, ResidualMix._backward_cls)
    chain = ops.residual_chain(types, mix, update)
    if chain is None:
        return shared, None
    sources, add, task, pair = chain
    if sources:
        shared = GradSum()
        shared.pending = 1 + len(sources)
        if pair:
            shared.coefficients = []
            shared.stripes = []
            shared.fp32 = torch.is_autocast_enabled("cuda")
        token = (task, shared)
        for source in sources:
            source._leaf_sum = token
    return shared, (add, task) if add is not None and add.packed and not add.normed else None


def _join_mix(ctx, gs, gy, s, rstd, prev):
    """Consume the private mix gradient in registers, before adding prev."""
    ops = _eager_ops(s)
    if ops is None:
        return None
    source = ops.private_mix(ResidualMix._backward_cls, ctx._source())
    if source is None:
        return None
    token = getattr(source, "_leaf_sum", None)
    if token is None or token[0] != torch._C._current_graph_task_id():
        return None
    shared = token[1]
    if shared.pending != 1 or shared.total is None:
        return None
    b, x0, a, x = _unpack_dense(source)
    n = s.shape[-1]
    ctas = _sum_ctas(x)
    if (not ctas or (ctas*2048) % n or x.shape != s.shape or x0.shape != s.shape
            or n < 1024 or MixNorm.partial_sums):
        return None
    dd = torch.empty_like(s)
    result = _mix_norm_backward(b, x0, a, x, rstd, shared, gs, gy, s, prev, dd)
    del source._leaf_sum
    source._mix_grads = (token[0], result)
    return dd


def _mix_norm_backward(b, x0, a, x, rstd, shared, gs, gy, z=None, prev=None, dd=None):
    if shared is not None and shared.pending <= 0:
        raise RuntimeError("GradSum backward called more times than forward (retain_graph double-backward is unsupported)")
    n = x.shape[-1]; m = x.numel()//n
    lanes, rounds, rows, warps = _base_shape(m, n)
    accumulate = shared is not None and shared.total is not None
    partial = MixNorm.partial_sums
    ctas = _sum_ctas(x) if not partial and n % 512 == 0 and n <= 2048 else 0
    vectorized = ctas and (ctas * 2048) % n == 0
    if vectorized:
        g_stride, r_stride = _row_stride(gy, padded=True), _row_stride(gs, padded=True)
        vectorized = g_stride is not None and r_stride is not None
    strided = (not vectorized and lanes == 32 and not partial
               and ((gs is not None and not gs.is_contiguous())
                    or (gy is not None and not gy.is_contiguous())))
    batch = shared is not None and shared.coefficients is not None
    prior = None
    if batch and (not vectorized or shared.fp32 != torch.is_autocast_enabled("cuda")):
        # Strided products require their native reduction layout. Finish
        # earlier contributions and return their sum on this edge.
        if shared.coefficients:
            prior = _finish_chain(shared)
        shared.coefficients = None
        batch = False
    if strided:
        t = gs if gy is None else _strided_norm_grad(gs, gy, a*x + b*x0, rstd)
        dx = t*a
        dx0 = shared.total.add_(t*b) if accumulate else t*b
        da, db = (t*x).sum().float(), (t*x0).sum().float()
    elif vectorized:
        step = ctas * 2048 // n
        packed = is_sm90(x.get_device())
        # When whole rows fill one ATen block, reduce both coefficients
        # here. A width that crosses block boundaries needs a second pass.
        fuse = packed and 2048 % n == 0
        rows_per_block = 2048 // n if fuse else 1
        warps = 4 if fuse and rows_per_block > 1 else 2
        stages = 3 if rounds >= 3 and (not packed or (rounds == 4 and m < 20*step)) else 2
        if z is not None:
            # Three tiles need another pipeline stage. Four tiles use
            # nearly twice the shared memory, so keep two stages there.
            warps, stages = (4, 3) if rounds == 3 else (2, 2)
        ops = _eager_ops(x)
        if ops is not None:
            dx, dx0, partials, acc, result = ops.mix_grads(x, ctas, accumulate, fuse)
            if accumulate:
                dx0 = shared.total
        else:
            dx = torch.empty_like(x)
            dx0 = shared.total if accumulate else torch.empty_like(x)
            partials = torch.empty((2, ctas), device=x.device, dtype=torch.float32)
            acc = partials if fuse else partials.new_empty((2, ctas, 512))
            result = None
        direct = (z is not None and packed and rounds >= 3
                  and (x.data_ptr() | x0.data_ptr() | prev.data_ptr() | dx0.data_ptr()) % 8 == 0)
        _launch_cached(
            _mix_rms_acc, (step // rows_per_block, 1, 1),
            (x, gy, gs, a, b, x0, rstd, dx, dx0, acc, z, prev, dd),
            (m, n, rounds, step, accumulate, packed, rows_per_block, stages, fuse, direct,
             g_stride, r_stride),
            num_warps=warps, _slot=(accumulate, z is not None),
        )
        if batch and not fuse:
            shared.stripes.append((acc, partials))
        elif not fuse:
            _launch_base(_sum_accumulators, 2 * ctas, 1, (acc, partials))
        if batch:
            da, db = _finish_chain(shared, partials, result)
        else:
            da, db = _finish_sums(partials, ctas, result)
    else:
        dx, dx0 = torch.empty_like(x), shared.total if accumulate else torch.empty_like(x)
        grid = triton.cdiv(m, rows)
        px, px0 = (torch.empty(grid, device=x.device, dtype=torch.float32) if partial else torch.empty_like(x)
                   for _ in range(2))
        if gs is None:
            gs = torch.zeros_like(x)
        if gy is None:
            gy = torch.zeros_like(x)
        _launch_base(_mix_rms_bwd, grid, warps,
                     (gy.contiguous(), gs.contiguous(), a, x, b, x0, rstd, dx, dx0, px, px0),
                     m, n, lanes, rounds, rows, partial, accumulate)
        if partial:
            da, db = px.sum().bfloat16().float(), px0.sum().bfloat16().float()
        else:
            da, db = px.sum().float(), px0.sum().float()
    if shared is not None:
        # A transposed upstream can produce a strided first derivative.
        # Subsequent Triton kernels address the accumulation buffer linearly.
        shared.total = dx0.contiguous()
        shared.pending -= 1
        if shared.pending: dx0 = None
    if prior is not None:
        da, db = prior[0] + da, prior[1] + db
    return db, dx0, da, dx


class MixNorm(torch.autograd.Function):
    """ResidualMix followed by the block's first norm; returns both. Same argument order as ResidualMix.

    With a GradSum, each block adds its x0 gradient in place, in the order autograd would add them,
    and the last one hands over the total.

    `partial_sums` reduces the two scalar gradients in the kernel, which saves two full-size tensors
    but leaves ATen's summation order, so those scalars can differ in the last BF16 place.
    """
    partial_sums = False

    @staticmethod
    def forward(ctx, b, x0, a, x, shared=None):
        n = x.shape[-1]; m = x.numel()//n
        lanes, rounds, rows, warps, packed = _forward_shape(x, m, n)
        ctx.shared = shared
        ctx._grad_sum_consumed = False
        if shared is not None: shared.pending += 1
        _, s, y, rstd = _norm_buffers(x, m)
        _launch_base(_mix_rms_fwd, triton.cdiv(m, rows), warps, (a, x, b, x0, s, y, rstd),
                     m, torch.finfo(torch.float32).eps, n, lanes, rounds, rows, packed)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(b, x0, a, x, rstd)
        return s, y

    @staticmethod
    def backward(ctx, gs, gy):
        if ctx.shared is not None:
            if ctx._grad_sum_consumed or ctx.shared.pending <= 0:
                raise RuntimeError("GradSum backward called more times than forward (retain_graph double-backward is unsupported)")
            ctx._grad_sum_consumed = True
        b, x0, a, x, rstd, gs, gy = _unpack_dense(ctx, gs, gy)
        shared, _ = _chain_sum(ctx, x0)
        db, dx0, da, dx = _mix_norm_backward(b, x0, a, x, rstd, shared, gs, gy)
        return db, dx0, da, dx, None


class AddMixNorm(torch.autograd.Function):
    """Fused x = u + d followed by MixNorm(b, x0, a, x), eliminating the inter-block residual add kernel."""
    @staticmethod
    def forward(ctx, b, x0, a, u, d, shared=None):
        n = u.shape[-1]; m = u.numel()//n
        lanes, rounds, rows, warps, packed = _forward_shape(u, m, n)
        ctx.shared = shared
        ctx._grad_sum_consumed = False
        if shared is not None: shared.pending += 1
        x, s, y, rstd = _norm_buffers(u, m, True)
        _launch_base(_add_mix_rms_fwd, triton.cdiv(m, rows), warps, (a, u, d, b, x0, x, s, y, rstd),
                     m, torch.finfo(torch.float32).eps, n, lanes, rounds, rows, packed)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(b, x0, a, x, rstd)
        return s, y

    @staticmethod
    def backward(ctx, gs, gy):
        if ctx.shared is not None:
            if ctx._grad_sum_consumed or ctx.shared.pending <= 0:
                raise RuntimeError("GradSum backward called more times than forward (retain_graph double-backward is unsupported)")
            ctx._grad_sum_consumed = True
        b, x0, a, x, rstd, gs, gy = _unpack_dense(ctx, gs, gy)
        shared, update = _chain_sum(ctx, x0, update=True)
        db, dx0, da, dx = _mix_norm_backward(b, x0, a, x, rstd, shared, gs, gy)
        if update is not None and dx.is_contiguous():
            # Keep the first update gradient live and read-only for AddNorm.
            add, task = update
            add._update = (task, dx)
            return db, dx0, da, dx, None, None
        return db, dx0, da, dx, dx, None


@triton.jit
def _mix_fwd(A, X, B_, X0, Y, n, BLOCK: tl.constexpr):
    # Leave space in L2 for the mix passed to the next norm.
    i = tl.program_id(0).to(tl.int64)*BLOCK+tl.arange(0, BLOCK)
    m = i < n
    a = _bf(tl.load(A)); b = _bf(tl.load(B_))
    x = tl.load(X+i, mask=m, other=0., eviction_policy="evict_first").to(tl.float32)
    x0 = tl.load(X0+i, mask=m, other=0., eviction_policy="evict_first").to(tl.float32)
    tl.store(Y+i, (_bf(a*x)+_bf(b*x0)).to(tl.bfloat16), mask=m)


@triton.jit
def _mix_bwd(G, A, X, B_, X0, DX, DX0, PX, PX0, n, BLOCK: tl.constexpr,
             MODE: tl.constexpr, WIDTH: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)*BLOCK+tl.arange(0, BLOCK)
    m = i < n
    a = _bf(tl.load(A)); b = _bf(tl.load(B_))
    g = _mix_gradient(G, i, m, MODE, WIDTH)
    x = tl.load(X+i, mask=m, other=0.).to(tl.float32)
    x0 = tl.load(X0+i, mask=m, other=0.).to(tl.float32)
    tl.store(DX+i, (g*a).to(tl.bfloat16), mask=m)
    tl.store(DX0+i, (g*b).to(tl.bfloat16), mask=m)
    tl.store(PX+i, (g*x).to(tl.bfloat16), mask=m)
    tl.store(PX0+i, (g*x0).to(tl.bfloat16), mask=m)


class ResidualMix(torch.autograd.Function):
    """b*x0 + a*x for 0-dim FP32 parameters a, b and BF16 streams.

    Arguments put x0 first so autograd delivers the two gradients in eager's order when x is x0.
    Large aligned scalar-gradient reductions reproduce ATen's sum in the backward kernel.
    """
    @staticmethod
    def forward(ctx, b, x0, a, x):
        y = torch.empty_like(x); n = x.numel()
        _launch_base(_mix_fwd, triton.cdiv(n, 1024), 4, (a, x, b, x0, y), n, 1024)
        ctx.save_for_backward(b, x0, a, x)
        ctx.set_materialize_grads(False)
        return y

    @staticmethod
    def backward(ctx, g):
        if g is None:
            result = _take_pending(ctx, "_mix_grads")
            if result is not None:
                # Still check for mutations since the fused AddNorm VJP.
                _ = ctx.saved_tensors
                return result
        b, x0, a, x, g = _unpack_dense(ctx, g)
        if g is None:
            g = torch.zeros_like(x)
        n = x.numel()
        ctas = _sum_ctas(x)
        shared = _take_pending(ctx, "_leaf_sum") if ctas else None
        mode = _row_stride(g)
        if mode is None:
            # Keep the layout of the products for ATen's coefficient
            # reductions, including FP32 sums under autocast.
            dx, dx0 = g*a, g*b
            da, db = (g*x).sum().float(), (g*x0).sum().float()
            if shared is not None:
                if shared.coefficients:
                    pa, pb = _finish_chain(shared)
                    da, db = pa + da, pb + db
                shared.total.add_(dx0)
                shared.pending -= 1
                dx0 = None if shared.pending else shared.total
            return db, dx0, da, dx
        width = g.shape[-1] if mode > 0 else 1
        if ctas:
            dx = torch.empty_like(x)
            dx0 = torch.empty_like(x) if shared is None else shared.total
            partials = torch.empty((2, ctas), device=x.device, dtype=torch.float32)
            _launch_base(_mix_bwd_reduce, ctas, 4, (g, a, x, b, x0, dx, dx0, partials), n, ctas,
                         shared is not None, mode, width)
            if shared is not None and shared.coefficients is not None:
                da, db = _finish_chain(shared, partials)
            else:
                da, db = _finish_sums(partials, ctas)
            if shared is not None:
                shared.pending -= 1
                if shared.pending:
                    dx0 = None
            return db, dx0, da, dx
        dx, dx0, px, px0 = (torch.empty_like(x) for _ in range(4))
        _launch_base(_mix_bwd, triton.cdiv(n, 8192), 8, (g, a, x, b, x0, dx, dx0, px, px0),
                     n, 8192, mode, width)
        return px0.sum().float(), dx0, px.sum().float(), dx


@triton.jit
def _value_fwd(V, E, GATE, Y, n, D: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)*B+tl.arange(0, B)
    m = i < n
    v = tl.load(V+i, mask=m, other=0., eviction_policy="evict_first").to(tl.float32)
    e = tl.load(E+i, mask=m, other=0., eviction_policy="evict_first").to(tl.float32)
    g = tl.load(GATE+i//D, mask=m, other=0.).to(tl.float32)
    tl.store(Y+i, (v+_bf(g*e)).to(tl.bfloat16), mask=m)


@triton.jit
def _value_bwd(G, E, GATE, DE, P, n, D: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)*B+tl.arange(0, B)
    m = i < n
    d = tl.load(G+i, mask=m, other=0.).to(tl.float32)
    e = tl.load(E+i, mask=m, other=0.).to(tl.float32)
    g = tl.load(GATE+i//D, mask=m, other=0.).to(tl.float32)
    tl.store(DE+i, (d*g).to(tl.bfloat16), mask=m)
    tl.store(P+i, (d*e).to(tl.bfloat16), mask=m)


@triton.jit
def _sum128(p):
    """ATen's BF16 sum over a row of 128: 32 threads each add x[l], x[l+32], x[l+64], x[l+96], then offsets 1, 2, 4, 8, 16."""
    R: tl.constexpr = p.shape[0]
    a, b = tl.split(tl.permute(tl.reshape(p, (R, 2, 2, 32)), (0, 3, 1, 2)))
    t0, t2 = tl.split(a)
    t1, t3 = tl.split(b)
    s = ((t0+t1)+t2)+t3
    return _sum32_pairs(s)


@triton.jit
def _value_bwd_rows(G, E, GATE, DE, DG, M, ROWS: tl.constexpr):
    # Mirror ATen's four 32-element stripes directly in the load layout.
    # This avoids a shared-memory transpose of all 128 rounded products.
    rows = tl.program_id(0)*ROWS + tl.arange(0, ROWS)
    live = rows < M
    offsets = rows[:, None].to(tl.int64)*128 + tl.arange(0, 32)[None, :]
    gate = tl.load(GATE+rows, mask=live, other=0.).to(tl.float32)
    for j in tl.static_range(4):
        i = offsets + j*32
        d = tl.load(G+i, mask=live[:, None], other=0.).to(tl.float32)
        e = tl.load(E+i, mask=live[:, None], other=0.).to(tl.float32)
        tl.store(DE+i, (d*gate[:, None]).to(tl.bfloat16), mask=live[:, None])
        prod = _bf(d*e)
        if j == 0:
            s = prod
        else:
            s = s + prod
    tl.store(DG+rows, _sum32_pairs(s).to(tl.bfloat16), mask=live)


@triton.jit
def _value_bwd_packed(G, E, GATE, DE, DG, M, ROWS: tl.constexpr, D: tl.constexpr, STRIDE: tl.constexpr):
    # For at least 16 heads ATen 2.8 reduces up to 128 contiguous values
    # in 32-element stripes. Keep the FP32 order after BF16 rounding.
    # Load full heads except at 96, where three 32-wide loads avoid padding.
    TILE: tl.constexpr = 32 if D == 96 else D
    rows = tl.program_id(0)*ROWS + tl.arange(0, ROWS)
    live = rows < M
    gate = tl.load(GATE+rows, mask=live, other=0.)
    if STRIDE == 0 or STRIDE == 1:
        uniform = tl.load(G+rows*STRIDE, mask=live, other=0.)
    for j in tl.static_range(0, D, TILE):
        cols = j + tl.arange(0, TILE)
        i = rows[:, None].to(tl.int64)*D + cols[None, :]
        if STRIDE == -1:
            d = tl.load(G+i, mask=live[:, None], other=0.)
        elif STRIDE == 2:
            d = tl.broadcast_to(tl.load(G+cols)[None, :], i.shape)
        elif STRIDE > 2:
            offset = rows[:, None].to(tl.int64)*STRIDE + cols[None, :]
            d = tl.load(G+offset, mask=live[:, None], other=0.)
        else:
            d = tl.broadcast_to(uniform[:, None], i.shape)
        e = tl.load(E+i, mask=live[:, None], other=0.)
        tl.store(DE+i, _bf_mul(d, gate[:, None], True).to(tl.bfloat16), mask=live[:, None])
        p = _bf_mul(d, e, True)
        if TILE == 128:
            s = _sum128(p)
        elif TILE == 64:
            lo, hi = tl.split(tl.permute(tl.reshape(p, (ROWS, 2, 32)), (0, 2, 1)))
            s = lo + hi
        else:
            if j == 0:
                s = p
            else:
                s = s + p
    if TILE != 128:
        s = _sum32_pairs(s)
    tl.store(DG+rows, s.to(tl.bfloat16), mask=live)


class ValueResidual(torch.autograd.Function):
    """v + gate.unsqueeze(-1) * e with an ATen-ordered sum over each head."""
    @staticmethod
    def forward(ctx, v, gate, e):
        y = torch.empty_like(v); n = v.numel(); d = v.shape[-1]
        _launch_base(_value_fwd, triton.cdiv(n, 1024), 4, (v, e, gate, y), n, d, 1024)
        ctx.save_for_backward(gate, e)
        return y

    @staticmethod
    def backward(ctx, g):
        gate, e, g = _unpack_dense(ctx, g)
        n = e.numel(); d = e.shape[-1]
        m = gate.numel()
        if (d in (32, 64, 96, 128) and m >= 16 and e.dtype == torch.bfloat16
                and is_sm90(e.get_device()) and not torch.is_grad_enabled()):
            stride = _row_stride(g, padded=True)
            if stride is not None:
                rows = 8 if d == 128 else 32 if d == 32 else 16
                de, dgate = torch.empty_like(e), torch.empty_like(gate)
                _launch_base(_value_bwd_packed, triton.cdiv(m, rows), 4,
                             (g, e, gate, de, dgate), m, rows, d, stride)
                return g, dgate, de
        if not g.is_contiguous() or m < 16 or torch.is_grad_enabled():
            # Strided products or few heads can change ATen's reduction tree.
            # Keep differentiable ATen operations for higher-order gradients.
            return g, (g * e).sum(-1), g * gate.unsqueeze(-1)
        if d == 128:
            de, dgate = torch.empty_like(e), torch.empty_like(gate)
            _launch_base(_value_bwd_rows, triton.cdiv(m, 16), 4, (g, e, gate, de, dgate), m, 16)
            return g, dgate, de
        de, p = torch.empty_like(e), torch.empty_like(e)
        _value_bwd[(triton.cdiv(n, 8192),)](g, e, gate, de, p, n, D=d, B=8192, num_warps=8)
        return g, p.sum(-1), de


__all__ = [
    "AddMixNorm",
    "AddNorm",
    "GradSum",
    "MixNorm",
    "ResidualMix",
    "ValueResidual",
    "_add_mix_rms_fwd",
    "_add_rms_bwd",
    "_add_rms_fwd",
    "_mix_bwd",
    "_mix_fwd",
    "_mix_norm_backward",
    "_mix_rms_bwd",
    "_mix_rms_fwd",
    "_norm_stat",
    "_sum128",
    "_value_bwd",
    "_value_bwd_rows",
    "_value_fwd",
]

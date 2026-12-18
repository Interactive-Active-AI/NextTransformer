"""Bit-exact fused Triton kernels for base residual connections.

Extracted from `nexttransformer/runtime/speedups/kernels.py` (commits 99a69bf, 0973007, e43373b):
- `ResidualMix`: fused `a * x + b * x0`
- `AddNorm`: fused `(x + d, rms_norm(x + d))`
- `MixNorm` / `AddMixNorm` + `GradSum`: fused residual mix and RMSNorm with shared `x0` gradient accumulation
- `ValueResidual`: fused `v + gate.unsqueeze(-1) * e`
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flash_residuals.ops.common._primitives import (
    _bf,
    _block_tree,
    _dot_lanes,
    _half,
    _quad,
    _rms_bwd,
    _rms_fwd,
    _shape,
    _sq_lanes,
    _warp_tree,
)


@triton.jit
def _add_rms_fwd(X, D, S, Y, RSTD, M, eps, N: tl.constexpr, L: tl.constexpr, ROUNDS: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0)*ROWS+tl.arange(0, ROWS)
    live = rows < M
    s = tl.zeros((ROWS, L), tl.float32)
    for c in tl.static_range(ROUNDS):
        cols = c*4*L+tl.arange(0, 4*L)
        mask = live[:, None] & (cols < N)[None, :]
        offset = rows[:, None].to(tl.int64)*N+cols[None, :]
        v = _bf(tl.load(X+offset, mask=mask, other=0.).to(tl.float32)+tl.load(D+offset, mask=mask, other=0.).to(tl.float32))
        tl.store(S+offset, v.to(tl.bfloat16), mask=mask)
        s = _sq_lanes(v, s, L)
    rstd = libdevice.rsqrt(tl.div_rn(_block_tree(s, L), N*1.)+eps)
    tl.store(RSTD+rows, rstd, mask=live)
    for c in tl.static_range(ROUNDS):
        cols = c*4*L+tl.arange(0, 4*L)
        mask = live[:, None] & (cols < N)[None, :]
        offset = rows[:, None].to(tl.int64)*N+cols[None, :]
        v = tl.load(S+offset, mask=mask, other=0.).to(tl.float32)
        tl.store(Y+offset, (rstd[:, None]*v).to(tl.bfloat16), mask=mask)


@triton.jit
def _norm_stat(G, X, rows, rstd, live, N: tl.constexpr, L: tl.constexpr, ROUNDS: tl.constexpr):
    """ATen's backward statistic of one row, in its order."""
    R: tl.constexpr = rows.shape[0]
    s = tl.zeros((R, L), tl.float32)
    r = tl.broadcast_to(rstd[:, None], (R, L))
    for c in tl.static_range(ROUNDS):
        cols = c*4*L+tl.arange(0, 4*L)
        mask = live[:, None] & (cols < N)[None, :]
        offset = rows[:, None].to(tl.int64)*N+cols[None, :]
        g = tl.load(G+offset, mask=mask, other=0.).to(tl.float32)
        x = tl.load(X+offset, mask=mask, other=0.).to(tl.float32)
        s = _dot_lanes(g, x, r, s, L)
    return _block_tree(s, L)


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
    stat = _norm_stat(G, X, rows, unit, live, N, L, ROUNDS)
    fh: tl.constexpr = N*1.
    term = tl.div_rn(1., fh)*rstd
    for c in tl.static_range(ROUNDS):
        cols = c*4*L+tl.arange(0, 4*L)
        mask = live[:, None] & (cols < N)[None, :]
        offset = rows[:, None].to(tl.int64)*N+cols[None, :]
        g = tl.load(G+offset, mask=mask, other=0.).to(tl.float32)
        x = tl.load(X+offset, mask=mask, other=0.).to(tl.float32)
        f = fh*g-libdevice.mul_rn(x*unit[:, None], tl.broadcast_to(stat[:, None], (ROWS, 4*L)))
        d = _bf(f*term[:, None])+tl.load(R+offset, mask=mask, other=0.).to(tl.float32)
        tl.store(DX+offset, d.to(tl.bfloat16), mask=mask)


class AddNorm(torch.autograd.Function):
    """s = x+d and norm(s) in one pass; backward also adds the gradient arriving through s.

    `keep_output` differentiates from norm(s) instead of s, which frees s for ResidualLinear to
    overwrite, at the price of the rounding of norm(s).
    """
    keep_output = False

    @staticmethod
    def forward(ctx, x, d):
        n = x.shape[-1]; m = x.numel()//n
        lanes, rounds = _shape(n)
        s = torch.empty_like(x); y = torch.empty_like(x); rstd = torch.empty(m, device=x.device, dtype=torch.float32)
        _add_rms_fwd[(triton.cdiv(m, 2),)](x, d, s, y, rstd, m, torch.finfo(torch.float32).eps, N=n, L=lanes, ROUNDS=rounds,
                                           ROWS=2, num_warps=4)
        ctx.normed = AddNorm.keep_output
        ctx.save_for_backward(y if ctx.normed else s, rstd)
        return s, y

    @staticmethod
    def backward(ctx, gs, gy):
        s, rstd = ctx.saved_tensors
        n = s.shape[-1]; m = s.numel()//n
        lanes, rounds = _shape(n)
        dx = torch.empty_like(s)
        _add_rms_bwd[(triton.cdiv(m, 2),)](gy.contiguous(), gs.contiguous(), s, rstd, dx, m, N=n, L=lanes, ROUNDS=rounds,
                                           ROWS=2, NORMED=ctx.normed, num_warps=4)
        return dx, dx


@triton.jit
def _mix_rms_fwd(A, X, B_, X0, S, Y, RSTD, M, eps, N: tl.constexpr, L: tl.constexpr, ROUNDS: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0)*ROWS+tl.arange(0, ROWS)
    live = rows < M
    a = _bf(tl.load(A)); b = _bf(tl.load(B_))
    s = tl.zeros((ROWS, L), tl.float32)
    for c in tl.static_range(ROUNDS):
        cols = c*4*L+tl.arange(0, 4*L)
        mask = live[:, None] & (cols < N)[None, :]
        offset = rows[:, None].to(tl.int64)*N+cols[None, :]
        x = tl.load(X+offset, mask=mask, other=0.).to(tl.float32)
        x0 = tl.load(X0+offset, mask=mask, other=0.).to(tl.float32)
        v = _bf(_bf(a*x)+_bf(b*x0))
        tl.store(S+offset, v.to(tl.bfloat16), mask=mask)
        s = _sq_lanes(v, s, L)
    rstd = libdevice.rsqrt(tl.div_rn(_block_tree(s, L), N*1.)+eps)
    tl.store(RSTD+rows, rstd, mask=live)
    for c in tl.static_range(ROUNDS):
        cols = c*4*L+tl.arange(0, 4*L)
        mask = live[:, None] & (cols < N)[None, :]
        offset = rows[:, None].to(tl.int64)*N+cols[None, :]
        v = tl.load(S+offset, mask=mask, other=0.).to(tl.float32)
        tl.store(Y+offset, (rstd[:, None]*v).to(tl.bfloat16), mask=mask)


@triton.jit
def _add_mix_rms_fwd(A, U, D, B_, X0, X, S, Y, RSTD, M, eps, N: tl.constexpr, L: tl.constexpr, ROUNDS: tl.constexpr,
                     ROWS: tl.constexpr):
    rows = tl.program_id(0)*ROWS+tl.arange(0, ROWS)
    live = rows < M
    a = _bf(tl.load(A)); b = _bf(tl.load(B_))
    s = tl.zeros((ROWS, L), tl.float32)
    for c in tl.static_range(ROUNDS):
        cols = c*4*L+tl.arange(0, 4*L)
        mask = live[:, None] & (cols < N)[None, :]
        offset = rows[:, None].to(tl.int64)*N+cols[None, :]
        x = _bf(tl.load(U+offset, mask=mask, other=0.).to(tl.float32)
                +tl.load(D+offset, mask=mask, other=0.).to(tl.float32))
        tl.store(X+offset, x.to(tl.bfloat16), mask=mask)
        x0 = tl.load(X0+offset, mask=mask, other=0.).to(tl.float32)
        v = _bf(_bf(a*x)+_bf(b*x0))
        tl.store(S+offset, v.to(tl.bfloat16), mask=mask)
        s = _sq_lanes(v, s, L)
    rstd = libdevice.rsqrt(tl.div_rn(_block_tree(s, L), N*1.)+eps)
    tl.store(RSTD+rows, rstd, mask=live)
    for c in tl.static_range(ROUNDS):
        cols = c*4*L+tl.arange(0, 4*L)
        mask = live[:, None] & (cols < N)[None, :]
        offset = rows[:, None].to(tl.int64)*N+cols[None, :]
        v = tl.load(S+offset, mask=mask, other=0.).to(tl.float32)
        tl.store(Y+offset, (rstd[:, None]*v).to(tl.bfloat16), mask=mask)


@triton.jit
def _mix_rms_bwd(G, R, A, X, B_, X0, RSTD, DX, DX0, PX, PX0, M, N: tl.constexpr, L: tl.constexpr, ROUNDS: tl.constexpr,
                 ROWS: tl.constexpr, PARTIAL: tl.constexpr, ACCUMULATE: tl.constexpr):
    rows = tl.program_id(0)*ROWS+tl.arange(0, ROWS)
    sa = 0.; sb = 0.
    live = rows < M
    a = _bf(tl.load(A)); b = _bf(tl.load(B_))
    rstd = tl.load(RSTD+rows, mask=live, other=0.)
    acc = tl.zeros((ROWS, L), tl.float32)
    r = tl.broadcast_to(rstd[:, None], (ROWS, L))
    for c in tl.static_range(ROUNDS):
        cols = c*4*L+tl.arange(0, 4*L)
        mask = live[:, None] & (cols < N)[None, :]
        offset = rows[:, None].to(tl.int64)*N+cols[None, :]
        g = tl.load(G+offset, mask=mask, other=0.).to(tl.float32)
        x = tl.load(X+offset, mask=mask, other=0.).to(tl.float32)
        x0 = tl.load(X0+offset, mask=mask, other=0.).to(tl.float32)
        v = tl.where(mask, _bf(_bf(a*x)+_bf(b*x0)), 0.)
        acc = _dot_lanes(g, v, r, acc, L)
    stat = _block_tree(acc, L)
    fh: tl.constexpr = N*1.
    term = tl.div_rn(1., fh)*rstd
    for c in tl.static_range(ROUNDS):
        cols = c*4*L+tl.arange(0, 4*L)
        mask = live[:, None] & (cols < N)[None, :]
        offset = rows[:, None].to(tl.int64)*N+cols[None, :]
        g = tl.load(G+offset, mask=mask, other=0.).to(tl.float32)
        x = tl.load(X+offset, mask=mask, other=0.).to(tl.float32)
        x0 = tl.load(X0+offset, mask=mask, other=0.).to(tl.float32)
        v = _bf(_bf(a*x)+_bf(b*x0))
        f = fh*g-libdevice.mul_rn(v*rstd[:, None], tl.broadcast_to(stat[:, None], (ROWS, 4*L)))
        t = _bf(_bf(f*term[:, None])+tl.load(R+offset, mask=mask, other=0.).to(tl.float32))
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


class GradSum:
    """The gradient of x0 across the blocks that share it, kept here instead of in autograd's buffer."""
    __slots__ = ("total", "pending")

    def __init__(self):
        self.total, self.pending = None, 0


def _mix_norm_backward(b, x0, a, x, rstd, shared, gs, gy):
    if shared is not None and shared.pending <= 0:
        raise RuntimeError("GradSum backward called more times than forward (retain_graph double-backward is unsupported)")
    x = x.contiguous(); x0 = x0.contiguous()
    n = x.shape[-1]; m = x.numel()//n
    lanes, rounds = _shape(n)
    accumulate = shared is not None and shared.total is not None
    dx, dx0 = torch.empty_like(x), shared.total if accumulate else torch.empty_like(x)
    partial = MixNorm.partial_sums
    grid = triton.cdiv(m, 2)
    px, px0 = (torch.empty(grid, device=x.device, dtype=torch.float32) if partial else torch.empty_like(x) for _ in range(2))
    _mix_rms_bwd[(grid,)](gy.contiguous(), gs.contiguous(), a, x, b, x0, rstd, dx, dx0, px, px0, m, N=n,
                          L=lanes, ROUNDS=rounds, ROWS=2, PARTIAL=partial, ACCUMULATE=accumulate, num_warps=4)
    if shared is not None:
        shared.total = dx0; shared.pending -= 1
        if shared.pending: dx0 = None
    if partial: return px0.sum().bfloat16().float(), dx0, px.sum().bfloat16().float(), dx
    return px0.sum().float(), dx0, px.sum().float(), dx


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
        lanes, rounds = _shape(n)
        ctx.shared = shared
        ctx._grad_sum_consumed = False
        if shared is not None: shared.pending += 1
        s = torch.empty_like(x); y = torch.empty_like(x); rstd = torch.empty(m, device=x.device, dtype=torch.float32)
        _mix_rms_fwd[(triton.cdiv(m, 2),)](a, x, b, x0, s, y, rstd, m, torch.finfo(torch.float32).eps, N=n, L=lanes,
                                           ROUNDS=rounds, ROWS=2, num_warps=4)
        ctx.save_for_backward(b, x0, a, x, rstd)
        return s, y

    @staticmethod
    def backward(ctx, gs, gy):
        if ctx.shared is not None:
            if ctx._grad_sum_consumed or ctx.shared.pending <= 0:
                raise RuntimeError("GradSum backward called more times than forward (retain_graph double-backward is unsupported)")
            ctx._grad_sum_consumed = True
        b, x0, a, x, rstd = ctx.saved_tensors
        db, dx0, da, dx = _mix_norm_backward(b, x0, a, x, rstd, ctx.shared, gs, gy)
        return db, dx0, da, dx, None


class AddMixNorm(torch.autograd.Function):
    """Fused x = u + d followed by MixNorm(b, x0, a, x), eliminating the inter-block residual add kernel."""
    @staticmethod
    def forward(ctx, b, x0, a, u, d, shared=None):
        n = u.shape[-1]; m = u.numel()//n
        lanes, rounds = _shape(n)
        ctx.shared = shared
        ctx._grad_sum_consumed = False
        if shared is not None: shared.pending += 1
        x = torch.empty_like(u); s = torch.empty_like(u); y = torch.empty_like(u)
        rstd = torch.empty(m, device=u.device, dtype=torch.float32)
        _add_mix_rms_fwd[(triton.cdiv(m, 2),)](a, u, d, b, x0, x, s, y, rstd, m, torch.finfo(torch.float32).eps,
                                               N=n, L=lanes, ROUNDS=rounds, ROWS=2, num_warps=4)
        ctx.save_for_backward(b, x0, a, x, rstd)
        return s, y

    @staticmethod
    def backward(ctx, gs, gy):
        if ctx.shared is not None:
            if ctx._grad_sum_consumed or ctx.shared.pending <= 0:
                raise RuntimeError("GradSum backward called more times than forward (retain_graph double-backward is unsupported)")
            ctx._grad_sum_consumed = True
        b, x0, a, x, rstd = ctx.saved_tensors
        db, dx0, da, dx = _mix_norm_backward(b, x0, a, x, rstd, ctx.shared, gs, gy)
        return db, dx0, da, dx, dx, None




@triton.jit
def _mix_fwd(A, X, B_, X0, Y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)*BLOCK+tl.arange(0, BLOCK)
    m = i < n
    a = _bf(tl.load(A)); b = _bf(tl.load(B_))
    x = tl.load(X+i, mask=m, other=0.).to(tl.float32)
    x0 = tl.load(X0+i, mask=m, other=0.).to(tl.float32)
    tl.store(Y+i, (_bf(a*x)+_bf(b*x0)).to(tl.bfloat16), mask=m)


@triton.jit
def _mix_bwd(G, A, X, B_, X0, DX, DX0, PX, PX0, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)*BLOCK+tl.arange(0, BLOCK)
    m = i < n
    a = _bf(tl.load(A)); b = _bf(tl.load(B_))
    g = tl.load(G+i, mask=m, other=0.).to(tl.float32)
    x = tl.load(X+i, mask=m, other=0.).to(tl.float32)
    x0 = tl.load(X0+i, mask=m, other=0.).to(tl.float32)
    tl.store(DX+i, (g*a).to(tl.bfloat16), mask=m)
    tl.store(DX0+i, (g*b).to(tl.bfloat16), mask=m)
    tl.store(PX+i, (g*x).to(tl.bfloat16), mask=m)
    tl.store(PX0+i, (g*x0).to(tl.bfloat16), mask=m)


class ResidualMix(torch.autograd.Function):
    """b*x0 + a*x for 0-dim FP32 parameters a, b and BF16 streams.

    Arguments put x0 first so autograd delivers the two gradients in eager's order when x is x0.
    Scalar gradients go through ATen's own sum, whose reduction order is not reproduced here.
    """
    @staticmethod
    def forward(ctx, b, x0, a, x):
        y = torch.empty_like(x); n = x.numel()
        _mix_fwd[(triton.cdiv(n, 8192),)](a, x, b, x0, y, n, BLOCK=8192, num_warps=8)
        ctx.save_for_backward(b, x0, a, x)
        return y

    @staticmethod
    def backward(ctx, g):
        b, x0, a, x = ctx.saved_tensors
        n = x.numel()
        dx, dx0, px, px0 = (torch.empty_like(x) for _ in range(4))
        _mix_bwd[(triton.cdiv(n, 8192),)](g.contiguous(), a, x, b, x0, dx, dx0, px, px0, n, BLOCK=8192, num_warps=8)
        return px0.sum().float(), dx0, px.sum().float(), dx




@triton.jit
def _value_fwd(V, E, GATE, Y, n, D: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)*B+tl.arange(0, B)
    m = i < n
    v = tl.load(V+i, mask=m, other=0.).to(tl.float32)
    e = tl.load(E+i, mask=m, other=0.).to(tl.float32)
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
    s = tl.sum(tl.reshape(s, (R, 16, 2)), axis=2)
    s = tl.sum(tl.reshape(s, (R, 8, 2)), axis=2)
    s = tl.sum(tl.reshape(s, (R, 4, 2)), axis=2)
    s = tl.sum(tl.reshape(s, (R, 2, 2)), axis=2)
    return tl.sum(s, axis=1)


@triton.jit
def _value_bwd_rows(G, E, GATE, DE, DG, M, ROWS: tl.constexpr):
    rows = tl.program_id(0)*ROWS+tl.arange(0, ROWS)
    live = rows < M
    offset = rows[:, None].to(tl.int64)*128+tl.arange(0, 128)[None, :]
    mask = live[:, None]
    d = tl.load(G+offset, mask=mask, other=0.).to(tl.float32)
    e = tl.load(E+offset, mask=mask, other=0.).to(tl.float32)
    g = tl.load(GATE+rows, mask=live, other=0.).to(tl.float32)
    tl.store(DE+offset, (d*g[:, None]).to(tl.bfloat16), mask=mask)
    tl.store(DG+rows, _sum128(_bf(d*e)).to(tl.bfloat16), mask=live)


class ValueResidual(torch.autograd.Function):
    """v+gate.unsqueeze(-1)*e for v, e of shape (B, T, H, D). Other than D = 128, ATen keeps the gate's sum over D."""
    @staticmethod
    def forward(ctx, v, gate, e):
        y = torch.empty_like(v); n = v.numel(); d = v.shape[-1]
        _value_fwd[(triton.cdiv(n, 8192),)](v, e, gate, y, n, D=d, B=8192, num_warps=8)
        ctx.save_for_backward(gate, e)
        return y

    @staticmethod
    def backward(ctx, g):
        gate, e = ctx.saved_tensors
        n = e.numel(); d = e.shape[-1]
        g = g.contiguous()
        if d == 128:
            m = n//d
            de, dgate = torch.empty_like(e), torch.empty_like(gate)
            _value_bwd_rows[(triton.cdiv(m, 16),)](g, e, gate, de, dgate, m, ROWS=16, num_warps=4)
            return g, dgate, de
        de, p = torch.empty_like(e), torch.empty_like(e)
        _value_bwd[(triton.cdiv(n, 8192),)](g, e, gate, de, p, n, D=d, B=8192, num_warps=8)
        return g, p.sum(-1), de



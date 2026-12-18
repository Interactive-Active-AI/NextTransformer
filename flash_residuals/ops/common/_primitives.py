"""Shared bit-exact ATen-order Triton primitives for Flash Residuals.

Extracted from `nexttransformer/runtime/speedups/kernels.py` (commits 99a69bf, 616a659, 0973007).
All reductions mirror ATen's vectorized BF16/FP32 reduction orders without `tl.dot`.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _bf(x):
    """Round FP32 to nearest-even BF16, the boundary every eager BF16 op has.

    Inline on purpose: the compiler folds a plain truncate/extend pair away.
    """
    return tl.inline_asm_elementwise(
        "{ .reg .b16 lo, hi; mov.b16 lo, 0; cvt.rn.bf16.f32 hi, $1; mov.b32 $0, {lo, hi}; }",
        "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _quad(v, L: tl.constexpr):
    """Split [R, 4L] whose element 4l+k belongs to lane l into its four [R, L] parts, k = 0..3."""
    R: tl.constexpr = v.shape[0]
    a, b = tl.split(tl.reshape(v, (R, L, 2, 2)))
    k0, k2 = tl.split(a)
    k1, k3 = tl.split(b)
    return k0, k1, k2, k3


@triton.jit
def _sq_lanes(v, s, L: tl.constexpr):
    """s[l] += v[4l]^2, ..., v[4l+3]^2 in order with fused multiply-adds, as ATen's per-thread loop."""
    k0, k1, k2, k3 = _quad(v, L)
    s = libdevice.fma(k0, k0, s)
    s = libdevice.fma(k1, k1, s)
    s = libdevice.fma(k2, k2, s)
    return libdevice.fma(k3, k3, s)


@triton.jit
def _dot_lanes(g, y, rstd, s, L: tl.constexpr):
    """s[l] += g*y*rstd over four elements in order: ATen's backward statistic."""
    g0, g1, g2, g3 = _quad(g, L)
    y0, y1, y2, y3 = _quad(y, L)
    s = libdevice.fma(g0*y0, rstd, s)
    s = libdevice.fma(g1*y1, rstd, s)
    s = libdevice.fma(g2*y2, rstd, s)
    return libdevice.fma(g3*y3, rstd, s)


@triton.jit
def _half(s, W: tl.constexpr):
    """One shuffle-down level: lane i + lane i+W/2 over the last axis of [R, G, W]."""
    R: tl.constexpr = s.shape[0]
    G: tl.constexpr = s.shape[1]
    return tl.sum(tl.reshape(s, (R, G, 2, W//2)), axis=2)


@triton.jit
def _warp_tree(s):
    """[R, G, 32] -> [R, G]: the offsets 16, 8, 4, 2, 1 of a warp shuffle-down reduction."""
    R: tl.constexpr = s.shape[0]
    G: tl.constexpr = s.shape[1]
    s = _half(s, 32); s = _half(s, 16); s = _half(s, 8); s = _half(s, 4); s = _half(s, 2)
    return tl.reshape(s, (R, G))


@triton.jit
def _block_tree(s, L: tl.constexpr):
    """[R, L] lanes -> [R]; L is 32 (one active warp) or 128 (four warps, (w0+w2)+(w1+w3))."""
    R: tl.constexpr = s.shape[0]
    if L == 32:
        return tl.reshape(_warp_tree(tl.reshape(s, (R, 1, 32))), (R,))
    else:
        w = _warp_tree(tl.reshape(s, (R, 4, 32)))
        w = tl.sum(tl.reshape(w, (R, 2, 2)), axis=1)
        return tl.sum(w, axis=1)


@triton.jit
def _rms_fwd(X, Y, RSTD, M, eps, N: tl.constexpr, L: tl.constexpr, ROUNDS: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0)*ROWS+tl.arange(0, ROWS)
    live = rows < M
    s = tl.zeros((ROWS, L), tl.float32)
    for c in tl.static_range(ROUNDS):
        cols = c*4*L+tl.arange(0, 4*L)
        mask = live[:, None] & (cols < N)[None, :]
        x = tl.load(X+rows[:, None].to(tl.int64)*N+cols[None, :], mask=mask, other=0.).to(tl.float32)
        s = _sq_lanes(x, s, L)
    var = tl.div_rn(_block_tree(s, L), N*1.)
    rstd = libdevice.rsqrt(var+eps)
    tl.store(RSTD+rows, rstd, mask=live)
    for c in tl.static_range(ROUNDS):
        cols = c*4*L+tl.arange(0, 4*L)
        mask = live[:, None] & (cols < N)[None, :]
        offset = rows[:, None].to(tl.int64)*N+cols[None, :]
        x = tl.load(X+offset, mask=mask, other=0.).to(tl.float32)
        tl.store(Y+offset, (rstd[:, None]*x).to(tl.bfloat16), mask=mask)


@triton.jit
def _rms_bwd(G, X, RSTD, DX, M, N: tl.constexpr, L: tl.constexpr, ROUNDS: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0)*ROWS+tl.arange(0, ROWS)
    live = rows < M
    rstd = tl.load(RSTD+rows, mask=live, other=0.)
    s = tl.zeros((ROWS, L), tl.float32)
    r = tl.broadcast_to(rstd[:, None], (ROWS, L))
    for c in tl.static_range(ROUNDS):
        cols = c*4*L+tl.arange(0, 4*L)
        mask = live[:, None] & (cols < N)[None, :]
        offset = rows[:, None].to(tl.int64)*N+cols[None, :]
        g = tl.load(G+offset, mask=mask, other=0.).to(tl.float32)
        x = tl.load(X+offset, mask=mask, other=0.).to(tl.float32)
        s = _dot_lanes(g, x, r, s, L)
    stat = _block_tree(s, L)
    fh: tl.constexpr = N*1.
    term = tl.div_rn(1., fh)*rstd
    for c in tl.static_range(ROUNDS):
        cols = c*4*L+tl.arange(0, 4*L)
        mask = live[:, None] & (cols < N)[None, :]
        offset = rows[:, None].to(tl.int64)*N+cols[None, :]
        g = tl.load(G+offset, mask=mask, other=0.).to(tl.float32)
        x = tl.load(X+offset, mask=mask, other=0.).to(tl.float32)
        f = fh*g-libdevice.mul_rn(x*rstd[:, None], tl.broadcast_to(stat[:, None], (ROWS, 4*L)))
        tl.store(DX+offset, (f*term[:, None]).to(tl.bfloat16), mask=mask)


def _shape(n):
    lanes = 32 if n <= 128 else 128
    return lanes, -(-n//(4*lanes))




def _ptr_tensor(tensors, device):
    # A distinct pinned allocation lets PyTorch retire each asynchronous copy on its own stream.
    host = torch.tensor([t.data_ptr() for t in tensors], dtype=torch.int64, device="cpu", pin_memory=True)
    return host.to(device, non_blocking=True)




@triton.jit
def _mul_rz(a, b):
    """FP32 round-toward-zero multiply matching TensorCore mma.sync subnormal truncation."""
    return tl.inline_asm_elementwise("mul.rz.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1)



"""Four-stream BF16 transition shared by mHC and Single-Pass mHC."""

import torch
import triton
import triton.language as tl

from flash_residuals.ops.common._thin_mm import thin_mm
from flash_residuals.ops.common._primitives import _bf, _logical_args
from .fused import _composite_sum4


@triton.jit
def _mix_write(S, Y, RES, POST, PRE, SN, READ, D: tl.constexpr, BD: tl.constexpr):
    tile = tl.program_id(0)
    row = (tile // (D // BD)).to(tl.int64)
    col = (tile % (D // BD)) * BD + tl.arange(0, BD)
    # Match the BF16 batched matrix product with one MMA tile. Keep other
    # features out of the padded rows so zero * inf cannot cross tiles.
    i = tl.arange(0, 16)
    s = tl.load(S + (row * 4 + i[:, None]) * D + col[None, :], i[:, None] < 4, 0.)
    r = tl.load(RES + row * 16 + i[:, None] * 4 + i[None, :],
                (i[:, None] < 4) & (i[None, :] < 4), 0.)
    if Y is None:
        r = tl.trans(r)
    product = tl.dot(r.to(tl.bfloat16), s, out_dtype=tl.float32)
    # Padded output rows can themselves contain NaNs. Discard them.
    first, _ = tl.split(tl.permute(tl.reshape(product, (2, 2, 4, BD)), (2, 3, 0, 1)))
    mixed, _ = tl.split(first)
    j = tl.arange(0, 4)
    if Y is None:
        # The state adjoint is the transposed mix without a write.
        sn = mixed
    else:
        y = tl.load(Y + row * D + col).to(tl.float32)
        post = tl.load(POST + row * 4 + j).to(tl.bfloat16).to(tl.float32)
        sn = _bf(_bf(mixed) + _bf(post[:, None] * y[None, :]))
    if SN is not None:
        tl.store(SN + (row * 4 + j[:, None]) * D + col[None, :], sn)
    if READ is not None:
        if PRE is not None:
            pre = tl.load(PRE + row * 4 + j).to(tl.bfloat16).to(tl.float32)
            sn = sn * pre[:, None]
        # GEMV and the final stream reduction visit the four columns in order.
        a, b = tl.split(tl.permute(tl.reshape(sn, (2, 2, BD)), (2, 0, 1)))
        v0, v2 = tl.split(a)
        v1, v3 = tl.split(b)
        tl.store(READ + row * D + col, ((v0 + v1) + v2) + v3)


def mix_write(s, y, post, res, *, pre=None, reduce=False):
    """Contiguous BF16 streams, D divisible by 64. Optionally read or only sum."""
    s, y, post, res, pre = _logical_args((s, y, post, res, pre))
    b, t, _, d = s.shape
    state = None if reduce else torch.empty_like(s)
    read = torch.empty_like(y) if reduce or pre is not None else None
    bd = 128 if d % 128 == 0 else 64
    _mix_write[(b * t * (d // bd),)](
        s, y, res, post, pre, state, read, d, bd, num_warps=2, enable_fp_fusion=False,
    )
    return state, read


@triton.jit
def _update_grad(G, H, PRE, Y, POST, DSN, DY, DP, D: tl.constexpr, REDUCE: tl.constexpr):
    """Combine the read adjoint and the state gradient, then differentiate the write."""
    row = tl.program_id(0).to(tl.int64)
    sums = ()
    for i in tl.static_range(4):
        sums += (tl.zeros((128,), tl.float32),)
    for start in tl.range(0, D, 128, loop_unroll_factor=4):
        col = start + tl.arange(0, 128)
        off = row * D + col
        y = tl.load(Y + off, col < D, 0.).to(tl.float32)
        if H is not None:
            h = tl.load(H + off, col < D, 0.).to(tl.float32)
        dy = tl.zeros((128,), tl.float32)
        acc = ()
        for i in tl.static_range(4):
            pos = (row * 4 + i) * D + col
            if H is not None:
                p = tl.load(PRE + row * 4 + i).to(tl.float32)
                ds = _bf(tl.load(G + pos, col < D, 0.).to(tl.float32) + _bf(h * p))
                tl.store(DSN + pos, ds, col < D)
            else:
                ds = tl.load(G + (off if REDUCE else pos), col < D, 0.).to(tl.float32)
            post = tl.load(POST + row * 4 + i).to(tl.float32)
            dy += _bf(ds * post)
            acc += (sums[i] + _bf(ds * y),)
        tl.store(DY + off, dy, col < D)
        sums = acc
    for i in tl.static_range(4):
        tl.store(DP + row * 4 + i, _bf(_composite_sum4(sums[i], 32)))


def update_grad(s, y, post, res, g, *, pre=None, h=None, reduce=False):
    """Differentiate a BF16 transition. For a read, h is the raw read gradient."""
    b, t, _, d = s.shape
    m = b * t
    ds = torch.empty_like(s) if pre is not None else g
    dy, dp = torch.empty_like(y), torch.empty_like(post)
    _update_grad[(m,)](g, h, pre, y, post, ds if pre is not None else None, dy, dp, d, reduce,
                       num_warps=1, enable_fp_fusion=False)
    grad = ds.view(m, 4, d) if not reduce else g.view(m, 1, d).expand(m, 4, d)
    x = s.view(m, 4, d)
    if reduce:
        dx = thin_mm(res.view(m, 4, 4).transpose(1, 2), grad)
    else:
        dx = mix_write(ds, None, None, res)[0]
    dr = thin_mm(grad, x.transpose(1, 2))
    return dx.view_as(s), dy, dp, dr.view_as(res)

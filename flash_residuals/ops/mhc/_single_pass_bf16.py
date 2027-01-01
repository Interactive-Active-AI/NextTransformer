"""Four-stream Single-Pass mHC with BF16 boundaries kept inside the kernels.

The fused update must round the matrix product, write branch and residual
separately. The read consumes that same state. It is also important to round
the normalized predictor input *before* the matrix multiply. A projection on
the unnormalized state followed by a scalar multiply changes the Adam update.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from flash_residuals.ops.common._primitives import _unpack_dense
from flash_residuals.ops.common._thin_mm import thin_mm
from flash_residuals.utils.precision import should_use_blas
from .fused import _mix4_dpre_tile
from ._mix4 import mix_write, update_grad
from ._predict import _norm, _norm_grad, predict, predict_grad, supported as supported


def dense(*args):
    """Raw Triton pointers ignore the lazy sign bit, even on contiguous views."""
    return tuple(x.resolve_neg().contiguous() for x in args)


def unpack(ctx, *grads):
    values = _unpack_dense(ctx, *grads)
    return values[:-len(grads)], values[-len(grads):]


@triton.jit
def _read_dot(G, X, DP, D: tl.constexpr):
    _mix4_dpre_tile(G, X, DP, tl.program_id(0).to(tl.int64) * 8, D)


def _read_weights_grad(g, s):
    b, t, _, d = s.shape
    m = b * t
    x = s.view(m, 4, d)
    if should_use_blas(require_determinism=True):
        return torch.bmm(g.view(m, 1, d), x.transpose(1, 2)).view(b, t, 4)
    # A matrix MMA uses a different reduction from a one-row GEMV.
    # The GEMV primitive consumes two tokens and 512 features per panel.
    g = g.view(m, 1, d)
    width = triton.cdiv(d, 512) * 512
    if m % 2 or width != d:
        padding = (0, width - d, 0, 0, 0, m % 2)
        g, x = F.pad(g, padding), F.pad(x, padding)
    dp = s.new_empty((m + m % 2, 4))
    _read_dot[(triton.cdiv(m, 2),)](g, x, dp, width, num_warps=1, num_stages=1, enable_fp_fusion=False)
    return dp[:m].view(b, t, 4)


def step(ctx, s, y, post, res, pre, pre_norm, predictor=None):
    post, res, pre = (w.to(torch.bfloat16) for w in (post, res, pre))
    sn, read = mix_write(s, y, post, res, pre=pre)
    u, rstd = _norm(read) if pre_norm else (read, None)
    gates, params = predict(ctx, sn, *predictor) if predictor else ((), ())
    ctx.save_for_backward(s, y, post, res, pre, sn, read if pre_norm else None, rstd, *params)
    return sn, u, *gates


def step_grad(ctx, gs, gu, *gates):
    saved, upstream = unpack(ctx, gs, gu, *gates)
    s, y, post, res, pre, sn, read, rstd, *params = saved
    gs, gu, *gates = upstream
    g = gs.contiguous()
    if params:
        g, dp, db, dg = predict_grad(ctx, sn, params, gates, g)
    h = _norm_grad(read, gu.contiguous(), rstd) if read is not None else gu.contiguous()
    dpre = _read_weights_grad(h, sn)
    grads = update_grad(s, y, post, res, g, pre=pre, h=h)
    if params:
        return *grads, dpre, dp, db, dg, None, None
    return *grads, dpre, None


def init(ctx, s, p0, b0, g0, p1, b1, g1, iterations, pre_norm):
    b, t, _, d = s.shape
    operands = _norm(s.flatten(2))
    w0, bank0 = predict(ctx, s, p0, b0, g0, iterations, operands)
    w1, bank1 = predict(ctx, s, p1, b1, g1, iterations, operands)
    pre = w0[0].to(torch.bfloat16)
    read = thin_mm(pre.view(b * t, 1, 4), s.view(b * t, 4, d)).view(b, t, d)
    u, rstd = _norm(read) if pre_norm else (read, None)
    ctx.save_for_backward(s, pre, read if pre_norm else None, rstd, *bank0, *bank1)
    return u, s, *w0, *w1


def init_grad(ctx, du, ds, dpre, dpost, dres, *grads):
    saved, upstream = unpack(ctx, du, ds, dpre, dpost, dres, *grads)
    s, pre, read, rstd, *banks = saved
    du, ds, dpre, dpost, dres, *grads = upstream
    b, t, _, d = s.shape
    h = _norm_grad(read, du.contiguous(), rstd) if read is not None else du.contiguous()
    gh = h.view(b * t, 1, d)
    dpre = dpre + _read_weights_grad(h, s)
    dx = ds + thin_mm(pre.view(b * t, 4, 1), gh).view_as(s)
    split = len(banks) // 2
    dx, dp1, db1, dg1 = predict_grad(ctx, s, banks[split:], grads, dx)
    dx, dp0, db0, dg0 = predict_grad(ctx, s, banks[:split], (dpre, dpost, dres), dx)
    return dx, dp0, db0, dg0, dp1, db1, dg1, None, None

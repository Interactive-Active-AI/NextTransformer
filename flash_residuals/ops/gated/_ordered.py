"""Four-stream training kernels preserving BF16 operation boundaries."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flash_residuals.utils.precision import should_use_blas
from ..common._primitives import _bf, _quad, _unpack_dense
from ..hc._hyper import _div_rn, _hc_write_bwd_kernel


def supports(x: torch.Tensor) -> bool:
    """Use a single warp per RMS row, retaining the specialized SM90 pipeline."""
    if torch.version.cuda is None or x.shape[-2] != 4 or not 128 < x.size(-1) <= 2048:
        return False
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != torch.bfloat16:
        return False
    # The rematerializing path can run the whole forward in Triton. Do not
    # add a cuBLAS dependency when PyTorch would reject its GEMMs.
    if not should_use_blas():
        return False
    capability = torch.cuda.get_device_capability(x.device)
    return capability >= (8, 0) and capability != (9, 0)


@triton.jit
def _norm(X, W, H, RSTD, DH, DR, DG, SKIP, DX, DW, M, EPS, D: tl.constexpr, ROWS: tl.constexpr):
    """Match the composite FP32 mean and row-wise adjoint, including the vec4 reduction order."""
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    values, grads = (), ()
    part = tl.zeros((ROWS, 128), tl.float32)
    for j in tl.static_range((D + 127) // 128):
        col = j * 128 + tl.arange(0, 128)
        idx = row[:, None] * D + col[None, :]
        mask = (row[:, None] < M) & (col[None, :] < D)
        val = tl.load(X + idx, mask, 0.)
        x = val.to(tl.float32)
        values += (val,)
        if DR is None:
            part += x * x
        else:
            # Backward combines the two flattened projections first, then
            # adds the direct read gradient. Both additions round to BF16.
            g = tl.load(DR + idx, mask, 0.).to(tl.float32)
            if DG is not None:
                g = _bf(g + tl.load(DG + idx, mask, 0.).to(tl.float32))
            if DH is not None:
                g = _bf(g + tl.load(DH + idx, mask, 0.).to(tl.float32))
            grads += (g,)
            if W is not None:
                g *= tl.load(W + (row[:, None] % 4) * D + col[None, :], mask, 0.).to(tl.float32)
            part += g * x
    a, b, c, d = _quad(part, 32)
    v = ((a + b) + c) + d
    for k in tl.static_range(5):
        v = tl.sum(tl.reshape(v, (ROWS, 16 >> k, 2)), axis=2)
    total = tl.reshape(v, (ROWS,))
    if DR is None:
        r = libdevice.rsqrt(total * (1. / D) + EPS)
        tl.store(RSTD + row, r, row < M)
    else:
        r = tl.load(RSTD + row, row < M, 0.)
        coeff = ((total * -0.5) * ((r * r) * r)) * (1. / D)
    for j in tl.static_range((D + 127) // 128):
        col = j * 128 + tl.arange(0, 128)
        idx = row[:, None] * D + col[None, :]
        mask = (row[:, None] < M) & (col[None, :] < D)
        x = values[j].to(tl.float32)
        if W is not None:
            w = tl.load(W + (row[:, None] % 4) * D + col[None, :], mask, 0.).to(tl.float32)
        if DR is None:
            h = x * r[:, None]
            if W is not None:
                h *= w
            tl.store(H + idx, h.to(tl.bfloat16), mask)
        else:
            dy = grads[j]
            if DW is not None:
                tl.store(DW + idx, dy * (x * r[:, None]), mask)
            if W is not None:
                dy *= w
            dx = dy * r[:, None] + coeff[:, None] * (2. * x)
            if SKIP is not None:
                dx = _bf(dx) + tl.load(SKIP + idx, mask, 0.).to(tl.float32)
            tl.store(DX + idx, dx.to(tl.bfloat16), mask)


@triton.jit
def _gate(H, LOGITS, BIAS, OUT, GRAD, DH, DL, DB, SCALE, D: tl.constexpr, BD: tl.constexpr):
    """Fuse the bias, sigmoid, gate product and mean, or their pointwise adjoints."""
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BD + tl.arange(0, BD)
    keep = col < D
    if GRAD is None:
        acc = tl.zeros((BD,), tl.float32)
    else:
        grad = _bf(tl.load(GRAD + row * D + col, keep, 0.).to(tl.float32) * 0.25)
    for s in tl.static_range(4):
        idx = (row * 4 + s) * D + col
        h = tl.load(H + idx, keep, 0.).to(tl.float32)
        x = tl.load(LOGITS + idx, keep, 0.).to(tl.float32)
        if BIAS is not None:
            x += tl.load(BIAS + s * D + col, keep, 0.).to(tl.float32)
        sig = _div_rn(tl.full((BD,), 1., tl.float32), 1. + libdevice.exp(-x))
        gate = _bf(SCALE * sig)
        if GRAD is None:
            acc += _bf(gate * h)
        else:
            tl.store(DH + idx, (grad * gate).to(tl.bfloat16), keep)
            dl = ((_bf(grad * h) * SCALE) * (1. - sig)) * sig
            tl.store(DB + idx, dl.to(tl.bfloat16), keep)
            if DL is not None:
                tl.store(DL + idx, dl, keep)
    if GRAD is None:
        tl.store(OUT + row * D + col, (acc * 0.25).to(tl.bfloat16), keep)


def _normalize(x, w, eps):
    m, d = x.numel() // x.size(-1), x.size(-1)
    h = torch.empty_like(x)
    rs = x.new_empty(m, dtype=torch.float32)
    _norm[(triton.cdiv(m, 2),)](
        x, w, h, rs, None, None, None, None, None, None, m, eps, d, 2, num_warps=2, enable_fp_fusion=False,
    )
    return h, rs


def read_forward(ctx, streams, down, up, bias, write, write_bias, norm, eps, read_scale, write_scale, save):
    """Four-stream BF16 read with FP32 coefficient gradients and optional recomputation."""
    x = streams.contiguous().resolve_neg()
    b, t, n, d = x.shape
    norm = norm.contiguous().resolve_neg() if norm is not None else None
    bias = bias.contiguous().resolve_neg() if bias is not None else None
    h, rs = _normalize(x, norm, eps)
    flat = h.view(b * t, n * d)
    wd, wu = down.bfloat16(), up.bfloat16()
    # Keep down and write GEMMs separate. Concatenating their output
    # columns changes the cuBLAS reduction order for both projections.
    z = flat @ wd
    logits = z @ wu
    out = x.new_empty((b, t, d))
    _gate[(b * t, triton.cdiv(d, 256))](
        h, logits, bias, out, None, None, None, None, read_scale, d, 256, enable_fp_fusion=False,
    )
    ww = sw = gw = None
    if write is not None:
        ww = write.bfloat16()
        lw = (flat @ ww).float().view(b, t, n)
        if write_bias is not None:
            lw = lw + write_bias.float()
        sw = torch.sigmoid(lw)
        gw = write_scale * sw
    # The BF16 pre-activation carries all information needed by the
    # FP32 sigmoid derivative, unlike the rounded post-sigmoid gate.
    ctx.save_for_backward(x, wd, wu, ww, norm, bias, h if save else None, rs, z, logits if save else None, sw)
    ctx.options = eps, read_scale, write_scale, write_bias is not None
    ctx.set_materialize_grads(False)
    return out, gw


def read_backward(ctx, grad, grad_write, skip):
    if grad is None and grad_write is None:
        return (skip,) + (None,) * 11
    if skip is not None:
        skip = skip.contiguous().resolve_neg()
    x, wd, wu, ww, norm, bias, h, rs, z, logits, sw = _unpack_dense(ctx)
    eps, read_scale, write_scale, has_bw = ctx.options
    b, t, n, d = x.shape
    m = b * t
    if h is None:
        h, _ = _normalize(x, norm, eps)
    flat = h.view(m, n * d)
    ddown = dup = dbias = dwrite = dwrite_bias = None
    dh = dr = dg = None
    if grad is not None:
        if logits is None:
            logits = z @ wu
        dh = torch.empty_like(x)
        db = torch.empty_like(flat)
        dl = torch.empty_like(h, dtype=torch.float32) if ctx.needs_input_grad[3] else None
        _gate[(m, triton.cdiv(d, 256))](
            h, logits, bias, None, grad.contiguous().resolve_neg(), dh, dl, db,
            read_scale, d, 256, enable_fp_fusion=False,
        )
        if dl is not None:
            # A strided upstream gradient dictates the elementwise result
            # layout and therefore ATen's FP32 bias reduction order.
            if not grad.is_contiguous():
                expanded = grad.unsqueeze(-2).expand_as(h)
                dl = torch.empty_like(expanded, dtype=torch.float32).copy_(dl)
            dbias = dl.sum_to_size(n, d)
            del dl
        del logits
        dz = db @ wu.T
        dup = z.T @ db
        del db
        ddown = flat.T @ dz
        dr = dz @ wd.T
    if grad_write is not None:
        dlw = torch.ops.aten.sigmoid_backward.default(grad_write * write_scale, sw)
        if has_bw:
            dwrite_bias = dlw.sum_to_size(n)
        dlw = dlw.bfloat16().reshape(m, n)
        dwrite = flat.T @ dlw
        dg = dlw @ ww.T
    if dr is None:
        # The write gate may be the only output used by a caller.
        dr, dg = dg, None
    dx = torch.empty_like(x)
    dn = torch.empty_like(x, dtype=torch.float32) if ctx.needs_input_grad[6] else None
    _norm[(triton.cdiv(m * n, 2),)](
        x, norm, None, rs, dh, dr, dg, skip, dx, dn, m * n, eps, d, 2, num_warps=2, enable_fp_fusion=False,
    )
    dnorm = dn.sum_to_size(n, d) if dn is not None else None
    return dx, ddown, dup, dbias, dwrite, dwrite_bias, dnorm, None, None, None, None, None


def write_backward(grad, update, gate):
    # Saved tensor hooks need not return the same strides or lazy negation.
    update = update.contiguous().resolve_neg()
    gate = gate.contiguous().resolve_neg()
    b, t, n, d = grad.shape
    du = torch.empty_like(update)
    dg = torch.empty_like(gate)
    _hc_write_bwd_kernel[(b * t,)](
        grad, update, gate, du, dg, b * t, N=n, D=d, ROWS=1,
        NEED_OUT=True, NEED_W=True, num_warps=1, enable_fp_fusion=False,
    )
    return du, dg

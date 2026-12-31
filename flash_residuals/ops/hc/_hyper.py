"""Bit-exact fused Triton kernels for Sinkhorn-Knopp, ManifoldHyperConnection and HyperConnection.

Kernels mirror ATen's FP32/BF16 rounding points and reduction orders. Tensor-core shortcuts
are checked against cuBLAS for each shape and device. Where cuBLAS batched-GEMM behavior varies by
shape or GPU (e.g. K=1 TensorCore zero canonicalization, SIMT FMA, or transposed-BMM equivalence),
a deterministic per-(shape, device) runtime probe verifies bit-identity during forward (before
backward activation peaks) and falls back cleanly on mismatch or OOM.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flash_residuals.ops.common._primitives import _bf, _mul_rz, _quad, _rms_bwd, _rms_fwd, _shape


@triton.jit
def _div_rn(a, b):
    """IEEE FP32 round-to-nearest division without FTZ, matching ATen CUDA division on subnormals."""
    return tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1,
    )


# ------------------------------------------------------------------------------
# Exact ATen FP32 reductions and log-domain Sinkhorn-Knopp (N in (2, 4, 8))
# ------------------------------------------------------------------------------

@triton.jit
def _seq_sum4(g, ROWS: tl.constexpr, N: tl.constexpr):
    """Sequential ((k0 + k1) + k2) + k3 over the last axis of [ROWS, N, 4] -> [ROWS, 1, N]."""
    even, odd = tl.split(tl.reshape(g, (ROWS, N, 2, 2)))
    k0, k2 = tl.split(even)
    k1, k3 = tl.split(odd)
    return tl.reshape(((k0 + k1) + k2) + k3, (ROWS, 1, N))


@triton.jit
def _sk_sum_col(x, ROWS: tl.constexpr, N: tl.constexpr):
    """ATen FP32 sum(dim=-2) on [ROWS, N, N] -> [ROWS, 1, N]: sequential (N=2,4), ILP-4 sequential (N=8)."""
    if N == 2:
        return tl.sum(x, axis=1, keep_dims=True)
    elif N == 4:
        return _seq_sum4(tl.trans(x, (0, 2, 1)), ROWS, 4)
    else:
        return _seq_sum4(tl.sum(tl.reshape(tl.trans(x, (0, 2, 1)), (ROWS, 8, 2, 4)), axis=2), ROWS, 8)


@triton.jit
def _sk_sum_row(x, ROWS: tl.constexpr, N: tl.constexpr):
    """ATen FP32 sum(dim=-1) on [ROWS, N, N] -> [ROWS, N, 1]: pairwise tree for N in (2, 4, 8)."""
    if N == 2:
        return tl.sum(x, axis=2, keep_dims=True)
    elif N == 4:
        return tl.reshape(tl.sum(tl.sum(tl.reshape(x, (ROWS, 4, 2, 2)), axis=3), axis=2), (ROWS, 4, 1))
    else:
        p = tl.sum(tl.reshape(x, (ROWS, 8, 4, 2)), axis=3)
        return tl.reshape(tl.sum(tl.sum(tl.reshape(p, (ROWS, 8, 2, 2)), axis=3), axis=2), (ROWS, 8, 1))


@triton.jit
def _sk_iter_fwd(a, ROWS: tl.constexpr, N: tl.constexpr):
    """One log-domain Sinkhorn iteration: column normalize (dim=-2) then row normalize (dim=-1)."""
    c = a - tl.max(a, axis=1, keep_dims=True)
    ec = libdevice.exp(c)
    sc = _sk_sum_col(ec, ROWS, N)
    a = c - libdevice.log(sc)
    r = a - tl.max(a, axis=2, keep_dims=True)
    er = libdevice.exp(r)
    sr = _sk_sum_row(er, ROWS, N)
    a = r - libdevice.log(sr)
    return a, ec, sc, er, sr


@triton.jit
def _sk_iter_bwd(a_in, da, ROWS: tl.constexpr, N: tl.constexpr):
    """Exact backward of one log-domain Sinkhorn iteration, recomputing forward intermediates in registers."""
    _, ec, sc, er, sr = _sk_iter_fwd(a_in, ROWS, N)
    da = da + _div_rn(_sk_sum_row(-da, ROWS, N), sr) * er
    da = da + _div_rn(_sk_sum_col(-da, ROWS, N), sc) * ec
    return da


@triton.jit
def _sk_bwd_pass(a, gr, res, SCRATCH, elem, mask, M, ITERS, ROWS: tl.constexpr, N: tl.constexpr):
    """Record forward iterates into temporary L2-resident scratch, then run the exact reverse pass."""
    stride_it = M.to(tl.int64) * (N * N)
    for it in range(ITERS):
        tl.store(SCRATCH + it * stride_it + elem, a, mask=mask)
        a, _ec, _sc, _er, _sr = _sk_iter_fwd(a, ROWS, N)
    da = gr * res
    for rev in range(ITERS):
        a_in = tl.load(SCRATCH + (ITERS - 1 - rev) * stride_it + elem, mask=mask, other=0.)
        da = _sk_iter_bwd(a_in, da, ROWS, N)
    return da


@triton.jit
def _sinkhorn_fwd_kernel(X, Y, M, ITERS, N: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    idx = tl.arange(0, N)
    off = rows[:, None, None] * (N * N) + idx[None, :, None] * N + idx[None, None, :]
    mask = live[:, None, None]
    a = tl.load(X + off, mask=mask, other=0.)
    for it in range(ITERS):
        a, _ec, _sc, _er, _sr = _sk_iter_fwd(a, ROWS, N)
    tl.store(Y + off, libdevice.exp(a), mask=mask)


@triton.jit
def _sinkhorn_bwd_kernel(X, G, OUT, DX, SCRATCH, M, ITERS, N: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    idx = tl.arange(0, N)
    elem = rows[:, None, None] * (N * N) + idx[None, :, None] * N + idx[None, None, :]
    mask = live[:, None, None]
    a = tl.load(X + elem, mask=mask, other=0.)
    g = tl.load(G + elem, mask=mask, other=0.)
    out = tl.load(OUT + elem, mask=mask, other=0.)
    da = _sk_bwd_pass(a, g, out, SCRATCH, elem, mask, M, ITERS, ROWS, N)
    tl.store(DX + elem, da, mask=mask)


def _sk_launch_cfg(n):
    return {2: (64, 2), 4: (32, 4), 8: (8, 4)}[n]


class SinkhornKnopp(torch.autograd.Function):
    """Fused log-domain Sinkhorn-Knopp for FP32 CUDA [..., N, N] with N in (2, 4, 8)."""

    @staticmethod
    def forward(ctx, logits, iterations):
        n = logits.shape[-1]
        m = logits.numel() // (n * n)
        rows, warps = _sk_launch_cfg(n)
        out = torch.empty_like(logits)
        _sinkhorn_fwd_kernel[(triton.cdiv(m, rows),)](
            logits, out, m, iterations, N=n, ROWS=rows, num_warps=warps, enable_fp_fusion=False,
        )
        ctx.iterations = iterations
        ctx.save_for_backward(logits, out)
        return out

    @staticmethod
    def backward(ctx, g):
        logits, out = (t.contiguous() for t in ctx.saved_tensors)
        g = g.contiguous()
        n = logits.shape[-1]
        m = logits.numel() // (n * n)
        rows, warps = _sk_launch_cfg(n)
        dx = torch.empty_like(logits)
        scratch = torch.empty((ctx.iterations, m, n, n), device=logits.device, dtype=torch.float32)
        _sinkhorn_bwd_kernel[(triton.cdiv(m, rows),)](
            logits, g, out, dx, scratch, m, ctx.iterations, N=n, ROWS=rows, num_warps=warps, enable_fp_fusion=False,
        )
        return dx, None


# ------------------------------------------------------------------------------
# Fused mHC gating + Sinkhorn-Knopp
# ------------------------------------------------------------------------------

@triton.jit
def _mhc_gating_sk_fwd(LOGITS, BIAS, GATES, PRE, POST, RES, M, ITERS, N: tl.constexpr, ROWS: tl.constexpr):
    """Fuse pre=sigmoid(g0*l0+b0), post=2*sigmoid(g1*l1+b1), res=sinkhorn(g2*l2+b2, ITERS)."""
    C: tl.constexpr = 2 * N + N * N
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    g0, g1, g2 = tl.load(GATES + 0), tl.load(GATES + 1), tl.load(GATES + 2)
    idx = tl.arange(0, N)
    mask_n = live[:, None]
    ones_n = tl.full((ROWS, N), 1., tl.float32)

    lp = tl.load(LOGITS + rows[:, None] * C + idx[None, :], mask=mask_n, other=0.)
    pre = _div_rn(ones_n, 1. + libdevice.exp(-(g0 * lp + tl.load(BIAS + idx)[None, :])))
    tl.store(PRE + rows[:, None] * N + idx[None, :], pre, mask=mask_n)

    lpo = tl.load(LOGITS + rows[:, None] * C + (N + idx)[None, :], mask=mask_n, other=0.)
    post = 2. * _div_rn(ones_n, 1. + libdevice.exp(-(g1 * lpo + tl.load(BIAS + N + idx)[None, :])))
    tl.store(POST + rows[:, None] * N + idx[None, :], post, mask=mask_n)

    flat_ij = idx[:, None] * N + idx[None, :]
    mask_nn = live[:, None, None]
    lr = tl.load(LOGITS + rows[:, None, None] * C + (2 * N + flat_ij)[None, :, :], mask=mask_nn, other=0.)
    a = g2 * lr + tl.load(BIAS + 2 * N + flat_ij)[None, :, :]
    for it in range(ITERS):
        a, _ec, _sc, _er, _sr = _sk_iter_fwd(a, ROWS, N)
    tl.store(RES + rows[:, None, None] * (N * N) + flat_ij[None, :, :], libdevice.exp(a), mask=mask_nn)


@triton.jit
def _mhc_gating_sk_bwd(
    LOGITS, BIAS, GATES, PRE, POST, RES, GPRE, GPOST, GRES,
    DLOGITS, DUPRE, DUPOST, DURES, PG0, PG1, PG2, SCRATCH,
    M, ITERS, N: tl.constexpr, ROWS: tl.constexpr,
    HAS_PRE: tl.constexpr, HAS_POST: tl.constexpr, HAS_RES: tl.constexpr,
):
    C: tl.constexpr = 2 * N + N * N
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    g0, g1, g2 = tl.load(GATES + 0), tl.load(GATES + 1), tl.load(GATES + 2)
    idx = tl.arange(0, N)
    mask_n = live[:, None]
    off_n = rows[:, None] * N + idx[None, :]

    lp = tl.load(LOGITS + rows[:, None] * C + idx[None, :], mask=mask_n, other=0.)
    if HAS_PRE:
        pre = tl.load(PRE + off_n, mask=mask_n, other=0.)
        dup = (tl.load(GPRE + off_n, mask=mask_n, other=0.) * (1. - pre)) * pre
    else:
        dup = tl.zeros((ROWS, N), tl.float32)
    tl.store(DUPRE + off_n, dup, mask=mask_n)
    tl.store(PG0 + off_n, dup * lp, mask=mask_n)
    tl.store(DLOGITS + rows[:, None] * C + idx[None, :], dup * g0, mask=mask_n)

    lpo = tl.load(LOGITS + rows[:, None] * C + (N + idx)[None, :], mask=mask_n, other=0.)
    if HAS_POST:
        ypo = tl.load(POST + off_n, mask=mask_n, other=0.) * 0.5
        dupo = ((tl.load(GPOST + off_n, mask=mask_n, other=0.) * 2.) * (1. - ypo)) * ypo
    else:
        dupo = tl.zeros((ROWS, N), tl.float32)
    tl.store(DUPOST + off_n, dupo, mask=mask_n)
    tl.store(PG1 + off_n, dupo * lpo, mask=mask_n)
    tl.store(DLOGITS + rows[:, None] * C + (N + idx)[None, :], dupo * g1, mask=mask_n)

    flat_ij = idx[:, None] * N + idx[None, :]
    mask_nn = live[:, None, None]
    elem_nn = rows[:, None, None] * (N * N) + flat_ij[None, :, :]
    lr = tl.load(LOGITS + rows[:, None, None] * C + (2 * N + flat_ij)[None, :, :], mask=mask_nn, other=0.)
    if HAS_RES:
        a = g2 * lr + tl.load(BIAS + 2 * N + flat_ij)[None, :, :]
        gr = tl.load(GRES + elem_nn, mask=mask_nn, other=0.)
        res = tl.load(RES + elem_nn, mask=mask_nn, other=0.)
        da = _sk_bwd_pass(a, gr, res, SCRATCH, elem_nn, mask_nn, M, ITERS, ROWS, N)
    else:
        da = tl.zeros((ROWS, N, N), tl.float32)
    tl.store(DURES + elem_nn, da, mask=mask_nn)
    tl.store(PG2 + elem_nn, da * lr, mask=mask_nn)
    tl.store(DLOGITS + rows[:, None, None] * C + (2 * N + flat_ij)[None, :, :], da * g2, mask=mask_nn)


class MhcGatingSinkhorn(torch.autograd.Function):
    """Fused pre/post/res gating + Sinkhorn-Knopp for ManifoldHyperConnection.maps."""

    @staticmethod
    def forward(ctx, logits, bias, gates, n, iterations):
        b, t, _ = logits.shape
        m = b * t
        rows, warps = _sk_launch_cfg(n)
        pre = torch.empty((b, t, n), device=logits.device, dtype=torch.float32)
        post = torch.empty((b, t, n), device=logits.device, dtype=torch.float32)
        res = torch.empty((b, t, n, n), device=logits.device, dtype=torch.float32)
        _mhc_gating_sk_fwd[(triton.cdiv(m, rows),)](
            logits, bias, gates, pre, post, res, m, iterations,
            N=n, ROWS=rows, num_warps=warps, enable_fp_fusion=False,
        )
        ctx.n, ctx.iterations = n, iterations
        ctx.save_for_backward(logits, bias, gates, pre, post, res)
        return pre, post, res

    @staticmethod
    def backward(ctx, g_pre, g_post, g_res):
        logits, bias, gates, pre, post, res = (t.contiguous() for t in ctx.saved_tensors)
        b, t, _ = logits.shape
        m, n = b * t, ctx.n
        rows, warps = _sk_launch_cfg(n)
        has_pre, has_post, has_res = g_pre is not None, g_post is not None, g_res is not None
        dev = logits.device
        d_logits = torch.empty_like(logits)
        du_pre = torch.empty((m, n), device=dev, dtype=torch.float32)
        du_post = torch.empty((m, n), device=dev, dtype=torch.float32)
        du_res = torch.empty((m, n * n), device=dev, dtype=torch.float32)
        pg0 = torch.empty((m, n), device=dev, dtype=torch.float32)
        pg1 = torch.empty((m, n), device=dev, dtype=torch.float32)
        pg2 = torch.empty((m, n * n), device=dev, dtype=torch.float32)
        scratch = torch.empty((ctx.iterations, m, n, n), device=dev, dtype=torch.float32) if has_res else res
        _mhc_gating_sk_bwd[(triton.cdiv(m, rows),)](
            logits, bias, gates, pre, post, res,
            g_pre.contiguous() if has_pre else pre,
            g_post.contiguous() if has_post else post,
            g_res.contiguous() if has_res else res,
            d_logits, du_pre, du_post, du_res, pg0, pg1, pg2, scratch,
            m, ctx.iterations, N=n, ROWS=rows,
            HAS_PRE=has_pre, HAS_POST=has_post, HAS_RES=has_res,
            num_warps=warps, enable_fp_fusion=False,
        )
        d_bias = torch.cat((du_pre.sum(0), du_post.sum(0), du_res.sum(0)), 0) if ctx.needs_input_grad[1] else None
        d_gates = torch.stack((pg0.sum(), pg1.sum(), pg2.sum())) if ctx.needs_input_grad[2] else None
        return d_logits if ctx.needs_input_grad[0] else None, d_bias, d_gates, None, None


# ------------------------------------------------------------------------------
# Memory-saving Norm + Projection (frees normalized streams; recomputes in bwd)
# ------------------------------------------------------------------------------

@triton.jit
def _rms_scale_bf16(X, RSTD, Y, M, N: tl.constexpr, BD: tl.constexpr, ROWS: tl.constexpr):
    """Recompute y = (rstd * x).to(bf16), matching _rms_fwd bit for bit."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < N)[None, :]
    rstd = tl.load(RSTD + rows, mask=live, other=0.)
    off = rows[:, None] * N + cols[None, :]
    x = tl.load(X + off, mask=mask, other=0.).to(tl.float32)
    tl.store(Y + off, (rstd[:, None] * x).to(tl.bfloat16), mask=mask)


def _rms_forward(x):
    n = x.shape[-1]
    m = x.numel() // n
    lanes, rounds = _shape(n)
    rows = 16 if n <= 128 else 2
    y = torch.empty_like(x)
    rstd = torch.empty(m, device=x.device, dtype=torch.float32)
    _rms_fwd[(triton.cdiv(m, rows),)](
        x, y, rstd, m, torch.finfo(torch.float32).eps, N=n, L=lanes, ROUNDS=rounds, ROWS=rows, num_warps=4,
    )
    return y, rstd


def _rms_recompute(x, rstd):
    n = x.shape[-1]
    m = x.numel() // n
    y = torch.empty_like(x)
    bd = 512 if n >= 512 else 256
    _rms_scale_bf16[(triton.cdiv(m, 4), triton.cdiv(n, bd))](x, rstd, y, m, N=n, BD=bd, ROWS=4, num_warps=4)
    return y


def _rms_backward(d_flat, x, rstd):
    n = x.shape[-1]
    m = x.numel() // n
    lanes, rounds = _shape(n)
    rows = 16 if n <= 128 else 2
    dx = torch.empty_like(x)
    _rms_bwd[(triton.cdiv(m, rows),)](d_flat, x, rstd, dx, m, N=n, L=lanes, ROUNDS=rounds, ROWS=rows, num_warps=4)
    return dx


class NormProj(torch.autograd.Function):
    """coefficient_precision(norm(x) @ proj.to(bf16)), recomputing norm(x) in backward to save memory."""

    @staticmethod
    def forward(ctx, x, proj):
        n = x.shape[-1]
        m = x.numel() // n
        flat, rstd = _rms_forward(x)
        proj_bf = proj.to(torch.bfloat16)
        out = (flat.view(m, n) @ proj_bf).float().view(*x.shape[:-1], proj.shape[1])
        del flat
        ctx.proj_dtype = proj.dtype
        ctx.save_for_backward(x, rstd, proj_bf)
        return out

    @staticmethod
    def backward(ctx, g):
        x, rstd, proj_bf = (t.contiguous() for t in ctx.saved_tensors)
        n = x.shape[-1]
        m = x.numel() // n
        g_bf = g.contiguous().to(torch.bfloat16).view(m, proj_bf.shape[1])
        d_proj = None
        if ctx.needs_input_grad[1]:
            flat = _rms_recompute(x, rstd)
            d_proj = (flat.view(m, n).T @ g_bf).to(ctx.proj_dtype)
            del flat
        dx = _rms_backward(g_bf @ proj_bf.T, x, rstd) if ctx.needs_input_grad[0] else None
        return dx, d_proj


@triton.jit
def _hc_rms_kernel(X, Y, RSTD, G, MIX, NORMED, M, D: tl.constexpr, ROWS: tl.constexpr,
                   BACKWARD: tl.constexpr):
    """ATen composite RMSNorm. Reduce 4 FP32 sums per lane before the warp reduction."""
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    # Hold the original BF16 fragments across the reduction. Reloading
    # them inside the store loop can duplicate nearly all of the reads.
    values = ()
    grads = ()
    part = tl.zeros((ROWS, 128), tl.float32)
    for c in tl.static_range((D + 127) // 128):
        cols = c * 128 + tl.arange(0, 128)
        off = rows[:, None] * D + cols[None, :]
        mask = live[:, None] & (cols < D)[None, :]
        v = tl.load(X + off, mask, 0.)
        x = v.to(tl.float32)
        values += (v,)
        if BACKWARD:
            grad = tl.load(G + off, mask, 0.)
            grads += (grad,)
            g = grad.to(tl.float32)
            part += g * x
        else:
            part += x * x

    a, b, c2, d = _quad(part, 32)
    s = ((a + b) + c2) + d
    s = tl.sum(tl.reshape(s, (ROWS, 16, 2)), axis=2)
    s = tl.sum(tl.reshape(s, (ROWS, 8, 2)), axis=2)
    s = tl.sum(tl.reshape(s, (ROWS, 4, 2)), axis=2)
    s = tl.sum(tl.reshape(s, (ROWS, 2, 2)), axis=2)
    total = tl.sum(s, axis=1)
    if BACKWARD:
        r = tl.load(RSTD + rows, live, 0.)
        coeff = ((total * -0.5) * ((r * r) * r)) * (1. / D)
    else:
        r = libdevice.rsqrt(total * (1. / D) + 1.1920928955078125e-7)
        tl.store(RSTD + rows, r, live)
    if Y is not None:
        for c in tl.static_range((D + 127) // 128):
            cols = c * 128 + tl.arange(0, 128)
            off = rows[:, None] * D + cols[None, :]
            mask = live[:, None] & (cols < D)[None, :]
            x = values[c].to(tl.float32)
            if BACKWARD:
                g = grads[c].to(tl.float32)
                if NORMED is not None:
                    tl.store(NORMED + off, (x * r[:, None]).to(tl.bfloat16), mask)
                y = g * r[:, None] + coeff[:, None] * (2. * x)
                if MIX is not None:
                    dm = tl.load(MIX + off, mask, 0.).to(tl.float32)
                    y = dm + _bf(y)
            else:
                y = r[:, None] * x
            tl.store(Y + off, y.to(tl.bfloat16), mask)


def _hc_composite_rms(x, g=None, rstd=None, dm=None, normed=None, stats_only=False):
    rows, warps = 2, 2
    m, d = x.numel() // x.size(-1), x.size(-1)
    if rstd is None:
        rstd = torch.empty(m, device=x.device, dtype=torch.float32)
    out = None if stats_only else torch.empty_like(x)
    _hc_rms_kernel[(triton.cdiv(m, rows),)](x, out, rstd, g, dm, normed, m, d, rows, g is not None,
                                            num_warps=warps, enable_fp_fusion=False)
    return out, rstd


@triton.jit
def _hc_dnorm_kernel(GA, GB, WA, WB, OUT, M, D: tl.constexpr, K: tl.constexpr,
                     BM: tl.constexpr, BD: tl.constexpr):
    """Fuse the two projections, rounding their results separately before the BF16 sum."""
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BD + tl.arange(0, BD)
    k = tl.arange(0, 16)
    ga = tl.load(GA + rows[:, None] * K + k[None, :], (rows[:, None] < M) & (k[None, :] < K), 0.)
    wa = tl.load(WA + cols[:, None] * K + k[None, :], (cols[:, None] < D) & (k[None, :] < K), 0.)
    gb = tl.load(GB + rows, rows < M, 0.).to(tl.float32)
    wb = tl.load(WB + cols, cols < D, 0.).to(tl.float32)
    da = tl.dot(ga, tl.trans(wa))
    db = libdevice.fma(tl.broadcast_to(gb[:, None], (BM, BD)),
                       tl.broadcast_to(wb[None, :], (BM, BD)), tl.full((BM, BD), 0., tl.float32))
    tl.store(OUT + rows[:, None] * D + cols[None, :], (_bf(db) + _bf(da)).to(tl.bfloat16),
             (rows[:, None] < M) & (cols[None, :] < D))


def _hc_dnorm(ga, gb, wa, wb):
    bm, bd, warps = 64, 128, 4
    m, k = ga.shape
    d = wa.shape[0]
    result = torch.empty((m, d), device=ga.device, dtype=ga.dtype)
    _hc_dnorm_kernel[(triton.cdiv(m, bm), triton.cdiv(d, bd))](
        ga, gb, wa, wb, result, m, d, k, bm, bd, num_warps=warps,
    )
    return result


_HC_DNORM = {}


def _probe_hc_dnorm(m, d, device):
    """Check that both small-K GEMMs use matching tensor-core accumulation."""
    def run():
        gen = torch.Generator(device=device).manual_seed(63)
        ga = _wide_bf16((m, 5), device, gen)
        gb = _wide_bf16((m, 1), device, gen)
        wa = _wide_bf16((d, 5), device, gen)
        wb = _wide_bf16((d, 1), device, gen)
        ga[:2].zero_()
        gb[:2].zero_()
        expected = (gb @ wb.T) + (ga @ wa.T)
        return _bits_equal(expected, _hc_dnorm(ga, gb, wa, wb))
    return _cached_probe(_HC_DNORM, (m, d, device), run)


@triton.jit
def _hc_pack_dual_kernel(WA, WB, W, VEC4: tl.constexpr):
    """Pack either one or four consecutive MMA operand pairs per lane."""
    off = tl.program_id(0) * 128 + tl.arange(0, 128)
    if VEC4:
        # [D/32, 32 lanes, 4 K-fragments, 2 BF16 elements].
        col = off // 256 * 32 + (off // 2 % 4) * 8 + (off // 8 % 4) * 2 + off % 2
        k = off // 32 % 8
    else:
        col = off // 64 * 8 + off % 8
        k = off // 8 % 8
    a = tl.load(WA + col * 5 + k, k < 5, 0.)
    b = tl.load(WB + col, k == 5, 0.)
    tl.store(W + off, tl.where(k == 5, b, a))


@triton.jit
def _hc_norm_pair(x, r):
    lo = (x & 0xffff).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    hi = (x >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    lo = (lo.to(tl.float32) * r).to(tl.bfloat16)
    hi = (hi.to(tl.float32) * r).to(tl.bfloat16)
    return lo.to(tl.uint16, bitcast=True).to(tl.uint32) | (hi.to(tl.uint16, bitcast=True).to(tl.uint32) << 16)


@triton.jit
def _hc_project_dual_kernel(X, W, A, B, RSTD, D: tl.constexpr):
    """One warp owns 16 rows, with alpha and beta in columns 0..4 and 5."""
    lane = tl.arange(0, 32)
    pos = lane % 4
    row = (tl.num_programs(0) - tl.program_id(0) - 1) * 16 + lane // 4
    r0 = tl.load(RSTD + row)
    r1 = tl.load(RSTD + row + 8)
    xp = X.to(tl.pointer_type(tl.uint32)) + row * (D // 2) + pos
    wp = W.to(tl.pointer_type(tl.uint32)) + lane
    z = tl.full((32,), 0., tl.float32)
    a0, a1, a2, a3 = z, z, z, z
    b0, b1, b2, b3 = z, z, z, z
    for i in range(0, D // 2, 8):
        x0 = _hc_norm_pair(tl.load(xp + i), r0)
        x1 = _hc_norm_pair(tl.load(xp + i + 4), r0)
        y0 = _hc_norm_pair(tl.load(xp + i + 4 * D), r1)
        y1 = _hc_norm_pair(tl.load(xp + i + 4 * D + 4), r1)
        w0 = tl.load(wp + i * 8)
        w1 = tl.load(wp + i * 8 + 32)
        # Accumulate alpha in groups of eight and beta in groups of sixteen,
        # reusing exactly the same rounded normalized BF16 values.
        a0, a1, a2, a3, b0, b1, b2, b3 = tl.inline_asm_elementwise(
            """{
                .reg .f32 c<4>;
                mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32
                    {c0,c1,c2,c3}, {$8,$9}, {$12}, {$14,$15,$16,$17};
                mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32
                    {$0,$1,$2,$3}, {$10,$11}, {$13}, {c0,c1,c2,c3};
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
                    {$4,$5,$6,$7}, {$8,$9,$10,$11}, {$12,$13}, {$18,$19,$20,$21};
            }""",
            constraints="=&f,=&f,=&f,=&f,=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f,f,f,f,f",
            args=[x0, y0, x1, y1, w0, w1, a0, a1, a2, a3, b0, b1, b2, b3],
            dtype=(tl.float32,) * 8, is_pure=True, pack=1,
        )
    off = row * 5 + pos * 2
    tl.store(A + off, _bf(a0), pos < 3)
    tl.store(A + off + 1, _bf(a1), pos < 2)
    tl.store(A + off + 40, _bf(a2), pos < 3)
    tl.store(A + off + 41, _bf(a3), pos < 2)
    tl.store(B + row, _bf(b1), pos == 2)
    tl.store(B + row + 8, _bf(b3), pos == 2)


_HC_PROJECTION_CUDA = r"""
#include <cuda_bf16.h>
using bf2 = __nv_bfloat162;

__device__ __forceinline__ void project(unsigned x0, unsigned y0, unsigned x1, unsigned y1,
                                        unsigned w0, unsigned w1, float4 &a, float4 &b) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(a.x), "+f"(a.y), "+f"(a.z), "+f"(a.w)
        : "r"(x0), "r"(y0), "r"(w0));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(a.x), "+f"(a.y), "+f"(a.z), "+f"(a.w)
        : "r"(x1), "r"(y1), "r"(w1));
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(b.x), "+f"(b.y), "+f"(b.z), "+f"(b.w)
        : "r"(x0), "r"(y0), "r"(x1), "r"(y1), "r"(w0), "r"(w1));
}

__device__ __forceinline__ float rnd(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ uint4 load_fragments(const unsigned *ptr) {
    uint4 frag;
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(frag.x), "=r"(frag.y), "=r"(frag.z), "=r"(frag.w)
        : "r"(addr));
    return frag;
}

__device__ __forceinline__ void normalize_row(
    const uint2 *x, float *rstd, unsigned *dest, int base, int row, int lane, uint2 *xx
) {
#ifdef NATIVE_RMS
    float sums[4] = {};
    #pragma unroll
    for (int i = 0; i < D / 128; ++i) {
        xx[i] = x[(base + row) * (D / 4) + i * 32 + lane];
        const bf2 *pair = reinterpret_cast<const bf2*>(&xx[i]);
        float2 first = __bfloat1622float2(pair[0]), second = __bfloat1622float2(pair[1]);
        float partial = __fmaf_rn(first.x, first.x, sums[i % 4]);
        partial = __fmaf_rn(first.y, first.y, partial);
        partial = __fmaf_rn(second.x, second.x, partial);
        sums[i % 4] = __fmaf_rn(second.y, second.y, partial);
    }
    #pragma unroll
    for (int delta = 16; delta; delta /= 2) {
        #pragma unroll
        for (int group = 0; group < 4; ++group)
            sums[group] += __shfl_xor_sync(0xffffffff, sums[group], delta);
    }
    float total = (sums[0] + sums[2]) + (sums[1] + sums[3]);
    float r = rsqrtf(__fdiv_rn(total, float(D)) + 1.1920928955078125e-7f);
#else
    float4 s = {};
    #pragma unroll
    for (int i = 0; i < D / 128; ++i) {
        xx[i] = x[(base + row) * (D / 4) + i * 32 + lane];
        const bf2 *u = reinterpret_cast<const bf2*>(&xx[i]);
        float2 p = __bfloat1622float2(u[0]), q = __bfloat1622float2(u[1]);
        s.x += p.x * p.x;
        s.y += p.y * p.y;
        s.z += q.x * q.x;
        s.w += q.y * q.y;
    }
    float ss = ((s.x + s.y) + s.z) + s.w;
    #pragma unroll
    for (int delta = 1; delta <= 16; delta *= 2)
        ss += __shfl_xor_sync(0xffffffff, ss, delta);
    float r = rsqrtf(ss * (1.f / D) + 1.1920928955078125e-7f);
#endif
    if (lane == 0) rstd[base + row] = r;
    #pragma unroll
    for (int i = 0; i < D / 128; ++i) {
        const bf2 *u = reinterpret_cast<const bf2*>(&xx[i]);
        float2 p = __bfloat1622float2(u[0]), q = __bfloat1622float2(u[1]);
        __align__(8) bf2 scaled[2] = {
            __floats2bfloat162_rn(p.x * r, p.y * r), __floats2bfloat162_rn(q.x * r, q.y * r)
        };
        // Swizzle each group of eight rows to give the projection
        // warp one conflict-free shared memory bank per lane.
        int pos = i * 64 + ((lane * 2) ^ ((row % 8) * 4));
        *reinterpret_cast<uint2*>(dest + pos) = *reinterpret_cast<uint2*>(scaled);
    }
}
"""


_HC_RMS_PROJECT_CUDA = _HC_PROJECTION_CUDA + r"""
extern "C" __global__ void __launch_bounds__(32 * WARPS) project16(
    const uint2 * __restrict__ x, const uint4 * __restrict__ w,
    float * __restrict__ alpha, float * __restrict__ beta, float * __restrict__ rstd
) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int base = blockIdx.x * 16;
    // Store one normalized 16 x D tile (48 KiB at D=1536). Each warp
    // performs ATen's four sequential partial sums and adjacent-pair tree.
    __shared__ __align__(16) unsigned tile[16][D / 2];
    #pragma unroll 1
    for (int row = warp; row < 16; row += WARPS) {
        uint2 xx[D / 128];
        normalize_row(x, rstd, tile[row], base, row, lane, xx);
    }
    __syncthreads();
    if (warp == 0) {
        const int t = lane / 4, j = lane % 4;
        float4 a = {}, b = {};
        // Each 128-bit load supplies four K=8 updates for alpha and
        // two K=16 updates for beta, in cuBLAS accumulation order.
        #pragma unroll 24
        for (int i = 0; i < D / 2; i += 16) {
            // Each group of eight lanes supplies one 8x8 address tile.
            // Alternate rows 0:8 and 8:16 for each K=8 MMA fragment.
            int k = (i + (lane / 16) * 4) ^ ((lane % 8) * 4);
            uint4 wt = w[i * 2 + lane];
            uint4 a0 = load_fragments(tile[lane % 16] + k);
            uint4 a1 = load_fragments(tile[lane % 16] + (k ^ 8));
            project(a0.x, a0.y, a0.z, a0.w, wt.x, wt.y, a, b);
            project(a1.x, a1.y, a1.z, a1.w, wt.z, wt.w, a, b);
        }
        const int row = base + t;
        if (j < 3) {
            alpha[row*5 + j*2] = rnd(a.x);
            alpha[(row+8)*5 + j*2] = rnd(a.z);
        }
        if (j < 2) {
            alpha[row*5 + j*2 + 1] = rnd(a.y);
            alpha[(row+8)*5 + j*2 + 1] = rnd(a.w);
        }
        if (j == 2) {
            beta[row] = rnd(b.y);
            beta[row+8] = rnd(b.w);
        }
    }
}
"""


_HC_READ_CUDA = _HC_PROJECTION_CUDA + r"""
__device__ __forceinline__ float gate_tanh(float v) {
    // Preserve subnormal BF16 logits on libdevice versions that flush them.
    return fabsf(v) < 1.17549435e-38f ? v : tanhf(v);
}

extern "C" __global__ void __launch_bounds__(32 * WARPS, MINCTA) readmix8(
    const uint2 * __restrict__ x, const uint4 * __restrict__ w,
    float * __restrict__ ta, float * __restrict__ tb, float * __restrict__ rstd,
    const float * __restrict__ sa, const float * __restrict__ sb,
    const float * __restrict__ as, const float * __restrict__ bs,
    __nv_bfloat16 * __restrict__ alpha, float * __restrict__ beta,
    uint2 * __restrict__ h, uint2 * __restrict__ res
) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int base = blockIdx.x * 8;
    // Keep two original rows per warp across the projection. Working
    // on two tokens at a time reduces register and shared memory usage.
    __shared__ __align__(16) unsigned tile[8][D / 2];
    __shared__ __align__(16) float gates[40];
    constexpr int R = 8 / WARPS;
    uint2 raw[R][D/128];
    #pragma unroll
    for (int ii = 0; ii < R; ++ii) {
        int row = warp*R + ii;
        normalize_row(x, rstd, tile[row], base, row, lane, raw[ii]);
    }
    __syncthreads();
    if (warp == 0) {
        const int t = lane / 4, j = lane % 4;
        float4 a = {}, b = {};
        // Each 128-bit load supplies four K=8 updates for alpha and
        // two K=16 updates for beta, in cuBLAS accumulation order.
        #pragma unroll 24
        for (int i = 0; i < D / 2; i += 16) {
            // Each ldmatrix covers four consecutive 8x8 fragments.
            // Replicate the eight rows into both halves of operand A.
            int k = (i + (lane / 8) * 4) ^ ((lane % 8) * 4);
            uint4 wt = w[i * 2 + lane];
            uint4 v = load_fragments(tile[lane % 8] + k);
            project(v.x, v.x, v.y, v.y, wt.x, wt.y, a, b);
            project(v.z, v.z, v.w, v.w, wt.z, wt.w, a, b);
        }
        const int row = base + t;
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            int k = 2*j + l;
            if (k < 5) {
                float u = gate_tanh(rnd(l ? a.y : a.x));
                ta[row*5+k] = u;
                float y = rnd(sa[(t%4)*5+k] + u * (*as));
                alpha[row*5+k] = __float2bfloat16_rn(y);
                gates[(t/4)*20+k*4+t%4] = y;
            }
        }
        if (j == 2) {
            float u = gate_tanh(rnd(b.y));
            tb[row] = u;
            beta[row] = sb[t%4] + u * (*bs);
        }
    }
    __syncthreads();
    // Reuse the normalized tile for the original BF16 values. Exchanging
    // rows here lets each lane mix all streams of its token in FMA order.
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int i = 0; i < D/128; ++i)
            reinterpret_cast<uint2*>(tile[warp*R+r])[i*32+lane] = raw[r][i];
    }
    __syncthreads();
    constexpr int split = WARPS/2;
    const int token = warp/split, pos = warp%split;
    float4 wt[5];
    #pragma unroll
    for (int k = 0; k < 5; ++k)
        wt[k] = reinterpret_cast<float4*>(gates)[token*5 + k];
    #pragma unroll 3
    for (int i = 0; i < D/128/split; ++i) {
        float val[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint2 v = reinterpret_cast<uint2*>(tile[token*4+j])[(i*split+pos)*32+lane];
            #pragma unroll
            for (int l = 0; l < 4; ++l)
                val[j][l] = __bfloat162float(reinterpret_cast<__nv_bfloat16*>(&v)[l]);
        }
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            uint2 out;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                float s = __fmaf_rn(wt[k].x, val[0][l], 0.f);
                s = __fmaf_rn(wt[k].y, val[1][l], s);
                s = __fmaf_rn(wt[k].z, val[2][l], s);
                s = __fmaf_rn(wt[k].w, val[3][l], s);
                reinterpret_cast<__nv_bfloat16*>(&out)[l] = __float2bfloat16_rn(s);
            }
            int addr = (i*split+pos)*32+lane;
            if (k == 0) h[(base/4 + token)* (D/4)+addr] = out;
            else res[(base+4*token+k-1)*(D/4)+addr] = out;
        }
    }
}
"""


_HC_READ = {}


def _probe_hc_read(m, d, device):
    """Verify the complete two-token forward against native reductions and cuBLAS."""
    native = hasattr(torch.ops.aten, '_fused_rms_norm')
    def run():
        # Preserve separate multiply/add rounding except for the explicit
        # ordered FMAs in the stream mix.
        blocks = 8 if d <= 768 else 5
        options = ["--fmad=false", f"-DD={d}", "-DWARPS=4", f"-DMINCTA={blocks}"]
        if native:
            compile_kernel = getattr(torch.cuda, '_compile_kernel', None)
            if compile_kernel is None:
                return None
            kernel = compile_kernel(_HC_READ_CUDA, 'readmix8', nvcc_options=options + ['-DNATIVE_RMS'])
        else:
            try:
                import cupy as cp
            except ImportError:
                return None
            kernel = cp.RawKernel(_HC_READ_CUDA, 'readmix8', options=('-std=c++17', *options))
            try:
                kernel.compile()
            except cp.cuda.compiler.CompileException:
                return None

        def read(x, wa, wb, sa, sb, scale_a, scale_b):
            w = x.new_empty((d, 8))
            _hc_pack_dual_kernel[(d // 16,)](wa, wb, w, True, num_warps=1)
            ta = x.new_empty((*x.shape[:-1], 5), dtype=torch.float32)
            tb = ta.new_empty((*x.shape[:-1], 1))
            alpha = x.new_empty(ta.shape)
            beta = ta.new_empty(x.shape[:-1])
            stats = ta.new_empty(m * 4)
            h = x.new_empty((*x.shape[:2], d))
            residual = torch.empty_like(x)
            args = x, w, ta, tb, stats, sa, sb, scale_a, scale_b, alpha, beta, h, residual
            if native:
                kernel(grid=(m // 2, 1, 1), block=(128, 1, 1), args=list(args))
            else:
                stream = cp.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream)
                kernel((m // 2,), (128,), tuple(t.data_ptr() for t in args), stream=stream)
            return h, residual, beta, ta, tb, alpha, stats

        gen = torch.Generator(device=device).manual_seed(37)
        wa = _wide_bf16((d, 5), device, gen)
        wb = _wide_bf16((d, 1), device, gen)
        x = _wide_bf16((1, m, 4, d), device, gen)
        # Stress cancellation across K=8 and K=16 boundaries as well as
        # the sign of zero for four products with the same sign.
        x[:, :2].zero_()
        x[0, 0, 0, 0], x[0, 0, 0, 1], x[0, 0, 0, 8] = 2.**30, -2.**30, 1.
        x[0, 0, 1, 0], x[0, 0, 1, 1], x[0, 0, 1, 16] = 2.**30, -2.**30, 1.
        wa[:32, 0] = 1.
        wb[:32] = 1.
        sa = torch.randn((4, 5), device=device, generator=gen)
        sa[:, 0] = -1.
        sb = torch.randn(4, device=device, generator=gen)
        scales = torch.randn(2, device=device, generator=gen)
        args = x, wa, wb, sa, sb, scales[:1], scales[1:]
        norm, r = _rms_forward(x) if native else _hc_composite_rms(x)
        ta, tb = (norm @ wa).float().tanh(), (norm @ wb).float().tanh()
        del norm
        alpha = (ta * scales[:1] + sa).bfloat16()
        beta = tb.squeeze(-1) * scales[1:] + sb
        mix = torch.bmm(alpha.view(m, 4, 5).transpose(1, 2), x.view(m, 4, d)).view(1, m, 5, d)
        expected = mix[:, :, 0], mix[:, :, 1:], beta, ta, tb, alpha, r
        if all(_bits_equal(a, b) for a, b in zip(read(*args), expected)):
            return read
        return None

    return _cached_probe(_HC_READ, (m, d, device), run, default=None)


def _hc_project(x, wa, wb, launch):
    """Project both gates, returning per-stream inverse RMS for the backward pass."""
    m, d = x.numel() // x.size(-1), x.size(-1)
    w = torch.empty((d // 8, 8, 8), device=x.device, dtype=x.dtype)
    _hc_pack_dual_kernel[(d // 16,)](wa, wb, w, launch is not None, num_warps=1)
    a = torch.empty((*x.shape[:-1], 5), device=x.device, dtype=torch.float32)
    b = torch.empty((*x.shape[:-1], 1), device=x.device, dtype=torch.float32)
    if launch is None:
        _, rstd = _hc_composite_rms(x, stats_only=True)
        _hc_project_dual_kernel[(m // 16,)](x, w, a, b, rstd, d, num_warps=1, num_stages=1)
    else:
        rstd = a.new_empty(m)
        launch(m, x, w, a, b, rstd)
    return a, b, rstd


def _hc_rms_project_launch(d, native=False):
    """Compile the single-pass SM90 variant if NVRTC is available."""
    warps = 8 if d > 1024 else 4
    if native:
        compile_kernel = getattr(torch.cuda, '_compile_kernel', None)
        if compile_kernel is None:
            return None
        kernel = compile_kernel(_HC_RMS_PROJECT_CUDA, 'project16', nvcc_options=[
            '--fmad=false', '-DNATIVE_RMS', f'-DD={d}', f'-DWARPS={warps}',
        ])

        def launch_native(m, *args):
            kernel(grid=(m // 16, 1, 1), block=(32 * warps, 1, 1), args=list(args))

        return launch_native
    try:
        import cupy as cp
    except ImportError:
        return None
    kernel = cp.RawKernel(
        _HC_RMS_PROJECT_CUDA, "project16",
        options=("-std=c++17", "--fmad=false", f"-DD={d}", f"-DWARPS={warps}"),
    )
    try:
        kernel.compile()
    except cp.cuda.compiler.CompileException:
        return None

    def launch(m, *args):
        stream = cp.cuda.ExternalStream(torch.cuda.current_stream(args[0].device).cuda_stream)
        kernel((m // 16,), (32 * warps,), tuple(t.data_ptr() for t in args), stream=stream)

    return launch


_HC_PROJECT = {}


def _probe_hc_project(m, d, device, use_sm90, native=False):
    """Verify both cuBLAS orders and the RMS statistic before enabling fusion."""
    def run():
        gen = torch.Generator(device=device).manual_seed(89)
        wa = _wide_bf16((d, 5), device, gen)
        wb = _wide_bf16((d, 1), device, gen)
        x = _wide_bf16((m, d), device, gen)
        # Force cancellation across the boundary of each eight-element group.
        x[:4].zero_()
        x[0, 0], x[0, 1], x[0, 8] = 2.0**30, -2.0**30, 1.
        x[1, 0], x[1, 1], x[1, 16] = 2.0**30, -2.0**30, 1.
        x[2, 0], x[2, 1], x[2, 32] = 2.0**30, -2.0**30, 1.
        wa[:48, 0] = 1.
        wb[:48] = 1.
        normed, r = _rms_forward(x) if native else _hc_composite_rms(x)
        ref_a, ref_b = (normed @ wa).float(), (normed @ wb).float()
        launch = _hc_rms_project_launch(d, native) if use_sm90 else None
        if native and launch is None:
            return None
        a, b, stats = _hc_project(x, wa, wb, launch)
        if not (_bits_equal(a, ref_a) and _bits_equal(b, ref_b) and _bits_equal(stats, r)):
            return None

        def project(x, wa, wb):
            return _hc_project(x, wa, wb, launch)

        return project
    return _cached_probe(_HC_PROJECT, (m, d, device, use_sm90, native), run, default=None)


@triton.jit
def _hc_dw_part_kernel(X, G, PARTS, D: tl.constexpr, M: tl.constexpr,
                       SPLIT: tl.constexpr, UNROLL: tl.constexpr, PACKED: tl.constexpr):
    """One warp per split and 16 channels. Keep the 16 x 5 partial sums in FP32."""
    col = tl.program_id(0) * 16
    part = tl.program_id(1)
    lane = tl.arange(0, 32)
    j = lane // 4
    kk = (lane % 4) * 2
    # Each lane loads a 2x2 fragment and transposes it into the A operand
    # of one warp-local m16n8k8 MMA. The low and high halves are BF16.
    X2 = X.to(tl.pointer_type(tl.uint32))
    acc0 = tl.full((32,), 0., tl.float32)
    acc1 = tl.full((32,), 0., tl.float32)
    acc2 = tl.full((32,), 0., tl.float32)
    acc3 = tl.full((32,), 0., tl.float32)
    start = part * SPLIT
    end = tl.minimum(start + SPLIT, M)
    for i in tl.range(start, end, 8, loop_unroll_factor=UNROLL):
        rows = i + kk
        off = rows * (D // 2) + col // 2 + j
        x0 = tl.load(X2 + off)
        x1 = tl.load(X2 + off + D // 2)
        if PACKED:
            # The projection gradient is already in the K8 B operand layout.
            gb = tl.load(G.to(tl.pointer_type(tl.uint32)) + i * 4 + lane)
        else:
            g0 = tl.load(G + rows * 5 + j % 5)
            g1 = tl.load(G + rows * 5 + j % 5 + 5)
            gb = g0.to(tl.uint16, bitcast=True).to(tl.uint32) | (g1.to(tl.uint16, bitcast=True).to(tl.uint32) << 16)
        acc0, acc1, acc2, acc3 = tl.inline_asm_elementwise(
            """{
                .reg .b32 a0, a1;
                prmt.b32 a0, $4, $5, 0x5410;
                prmt.b32 a1, $4, $5, 0x7632;
                mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32
                    {$0,$1,$2,$3}, {a0,a1}, {$6}, {$7,$8,$9,$10};
            }""",
            constraints="=f,=f,=f,=f,r,r,r,f,f,f,f",
            args=[x0, x1, gb, acc0, acc1, acc2, acc3],
            dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=True, pack=1,
        )
    off = (part * D + col + j * 2) * 5 + kk
    tl.store(PARTS + off, acc0, kk < 5)
    tl.store(PARTS + off + 1, acc1, kk + 1 < 5)
    tl.store(PARTS + off + 5, acc2, kk < 5)
    tl.store(PARTS + off + 6, acc3, kk + 1 < 5)


@triton.jit
def _hc_dw_reduce_kernel(PARTS, DW, D: tl.constexpr, NSPLITS: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = idx < D * 5
    value = tl.load(PARTS + idx, live, 0.)
    for j in tl.static_range(1, NSPLITS):
        value += tl.load(PARTS + j * D * 5 + idx, live, 0.)
    tl.store(DW + idx, value.to(tl.bfloat16), live)


def _hc_dw_alpha(x, ga, split, packed=False):
    m, d = x.shape
    nsplit = triton.cdiv(m, split)
    parts = torch.empty((nsplit, d, 5), device=x.device, dtype=torch.float32)
    # A packed tile needs only one load per K8 B fragment. Six groups
    # balance independent work and register use for this layout.
    _hc_dw_part_kernel[(d // 16, nsplit)](
        x, ga, parts, d, m, split, 6 if packed else 8, packed, num_warps=1, num_stages=1,
    )
    dw = torch.empty((d, 5), device=x.device, dtype=torch.bfloat16)
    _hc_dw_reduce_kernel[(triton.cdiv(d * 5, 128),)](
        parts, dw, d, nsplit, 128, num_warps=4, enable_fp_fusion=False,
    )
    return dw


_HC_DW_ALPHA = {}


def _probe_hc_dw_alpha(m, d, device):
    """Use cuBLAS's K=8 split boundaries only if they reproduce the native product."""
    def run():
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        # The 64-wide cuBLAS tile targets four blocks per SM. Round each
        # partition up to a whole number of 8-element MMA fragments.
        ns = (4 * sms) // (d // 64)
        if not 2 <= ns <= 32:
            return 0
        split = triton.cdiv(m, ns * 8) * 8
        gen = torch.Generator(device=device).manual_seed(127)
        x = _wide_bf16((m, d), device, gen)
        g = _wide_bf16((m, 5), device, gen)
        # A pair of cancelling large terms erases a small accumulator
        # only when it is in the same partial sum as the small value.
        cols = torch.arange(1, triton.cdiv(m, split), device=device)
        rows = cols * split
        x[:, :2 * ns].zero_()
        x[rows - 8, cols] = 1.
        x[rows, cols] = 2.0**30
        x[rows + 1, cols] = -2.0**30
        # Also check whether the partials themselves are added in order.
        x[0, ns + cols] = 2.0**30
        x[rows - split + 8, ns + cols] = -2.0**30
        x[rows, ns + cols] = 1.
        g[:, 0] = 1.
        ref = x.T @ g
        if not _bits_equal(ref, _hc_dw_alpha(x, g, split)):
            return 0
        packed = torch.nn.functional.pad(g, (0, 3)).view(-1, 8, 8).transpose(1, 2).contiguous()
        return split if _bits_equal(ref, _hc_dw_alpha(x, packed, split, True)) else 0
    return _cached_probe(_HC_DW_ALPHA, (m, d, device), run, default=0)


# Reuse normalized stream tiles for both exact projection gradients.
# K=8 and K=16 tensor core products must remain separate even when
# their partitions coincide: the native products round differently.
_HC_DW_PAIR_CUDA = r"""
// A warp handles 16 channels. Each lane transposes two adjacent
// channels of two consecutive rows to get one K=8 operand.
struct Frag { unsigned x, y; };

__device__ __forceinline__ Frag load_x(const unsigned *x, int i) {
    const int lane = threadIdx.x;
    int off = (i + (lane%4)*2)*(D/2) + blockIdx.x*8 + lane/4;
    unsigned u = x[off], v = x[off + D/2];
    return Frag{__byte_perm(u,v,0x5410), __byte_perm(u,v,0x7632)};
}

__device__ __forceinline__ void alpha(Frag x, unsigned a, float4 &d) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(x.x), "r"(x.y), "r"(a));
}

__device__ __forceinline__ void beta(Frag x, Frag y, unsigned b0, unsigned b1, float4 &d) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(x.x), "r"(x.y), "r"(y.x), "r"(y.y), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void store_a(float *a, int part, float4 v) {
    int c = 2*(threadIdx.x%4), off = (part*D + blockIdx.x*16 + threadIdx.x/4*2)*5 + c;
    if (c < 5) { a[off] = v.x; a[off+5] = v.z; }
    if (c < 4) { a[off+1] = v.y; a[off+6] = v.w; }
}

// The sixth column of the padded gradients holds beta. Replicate it
// across the unused columns of the K=16 operation with a warp shuffle.
__device__ __forceinline__ unsigned beta_col(unsigned a) {
    return __shfl_sync(0xffffffff, a, 20 + threadIdx.x%4);
}

__device__ __forceinline__ void both(const unsigned *x, const unsigned *a,
                                     int start, int end, float4 &u, float4 &w) {
    int i = start;
    // Expose a full group of independent loads before the MMA chains.
    for (; i <= end - 16*UNROLL; i += 16*UNROLL) {
        Frag xx[UNROLL*2];
        unsigned aa[UNROLL*2], bb[UNROLL*2];
        #pragma unroll
        for (int t = 0; t < UNROLL*2; ++t) {
            xx[t] = load_x(x, i+t*8);
            aa[t] = a[(i+t*8)*4];
            bb[t] = beta_col(aa[t]);
        }
        #pragma unroll
        for (int t = 0; t < UNROLL*2; t += 2) {
            alpha(xx[t], aa[t], u);
            alpha(xx[t+1], aa[t+1], u);
            beta(xx[t], xx[t+1], bb[t], bb[t+1], w);
        }
    }
    // Overlap the loads for adjacent residual fragments as well.
    #pragma unroll 2
    for (; i < end; i += 16) {
        Frag x0 = load_x(x,i), x1 = load_x(x,i+8);
        unsigned a0 = a[i*4], a1 = a[i*4+32];
        alpha(x0, a0, u);
        alpha(x1, a1, u);
        beta(x0, x1, beta_col(a0), beta_col(a1), w);
    }
}

extern "C" __global__ void __launch_bounds__(32, 8) dw_pair(
    const unsigned* __restrict__ x, const unsigned* __restrict__ a,
    const unsigned* __restrict__ b, float* __restrict__ da, float* __restrict__ db
) {
    int p = blockIdx.y;
    int a0 = p*(2*SA), mid = a0+SA, a2 = min(M,a0+2*SA);
    int b0 = p*SB, b1 = min(M,b0+SB);
    a += threadIdx.x;
    float4 u = {}, v = {}, w = {};

    // The two native split sizes round up to different tile boundaries.
    // Only the leading alpha rows and trailing beta rows are read twice.
    #pragma unroll 4
    for (int i = a0; i < b0; i += 8)
        alpha(load_x(x,i), a[i*4], u);

    constexpr int half = SA % 16;
    both(x, a, b0, mid-half, u, w);
    if (half) {
        // The middle beta fragment can straddle the two alpha splits.
        Frag x0 = load_x(x,mid-8), x1 = load_x(x,mid);
        unsigned g0 = a[(mid-8)*4], g1 = a[mid*4];
        alpha(x0, g0, u);
        alpha(x1, g1, v);
        beta(x0, x1, beta_col(g0), beta_col(g1), w);
    }
    store_a(da, 2*p, u);
    both(x, a, mid+half, a2, v, w);
    store_a(da, 2*p+1, v);

    #pragma unroll 4
    for (int i = a2; i < b1; i += 16) {
        int off = i/2 + threadIdx.x%4;
        beta(load_x(x,i), load_x(x,i+8), b[off], b[off+4], w);
    }
    if (threadIdx.x%4 == 0)
        ((float2*)db)[p*(D/2) + blockIdx.x*8 + threadIdx.x/4] = make_float2(w.x,w.z);
}
"""


@triton.jit
def _hc_dw_pair_reduce(PA, PB, DA, DB, D: tl.constexpr, SPLITS: tl.constexpr):
    # Each product retains its own left-to-right FP32 sum and BF16 rounding.
    col = tl.program_id(0) * 128 + tl.arange(0, 128)
    if tl.program_id(0) < 5 * (D // 128):
        a = tl.load(PA + col)
        for j in tl.static_range(1, 2 * SPLITS):
            a += tl.load(PA + j * 5 * D + col)
        tl.store(DA + col, a.to(tl.bfloat16))
    else:
        col_b = col - 5 * D
        b = tl.load(PB + col_b)
        for j in tl.static_range(1, SPLITS):
            b += tl.load(PB + j * D + col_b)
        tl.store(DB + col_b, b.to(tl.bfloat16))


_HC_DW_PAIR = {}


def _probe_hc_dw_pair(m, d, device, split):
    """Use one warp for two alpha partitions and one beta partition when both match ATen."""
    def run():
        import cupy as cp

        # The 128-channel beta tile uses one block per SM. Match only
        # the case where each beta partition starts inside its first
        # alpha partition and overlaps the entire second one.
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        parts = sms // (d // 128)
        if parts < 2 or triton.cdiv(m, split) != 2 * parts:
            return None
        split_b = triton.cdiv(m, parts * 64) * 64
        lead = split_b - 2 * split
        if not 0 <= lead * (parts - 1) < split:
            return None
        # Choose a long group that leaves few single-fragment iterations.
        tiles = split // 16
        unroll = min(range(12, 33), key=lambda k: (tiles % k, -k))
        kernel = cp.RawKernel(
            _HC_DW_PAIR_CUDA, 'dw_pair',
            options=('-std=c++17', f'-DD={d}', f'-DM={m}', f'-DSA={split}',
                     f'-DSB={split_b}', f'-DUNROLL={unroll}'),
        )
        try:
            kernel.compile()
        except cp.cuda.compiler.CompileException:
            return None

        def launch(x, ga, gb, a_dtype, b_dtype):
            pa = x.new_empty((2 * parts, d, 5), dtype=torch.float32)
            pb = x.new_empty((parts, d), dtype=torch.float32)
            da = x.new_empty((d, 5), dtype=a_dtype)
            db = x.new_empty((d, 1), dtype=b_dtype)
            stream = cp.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream)
            pointers = tuple(t.data_ptr() for t in (x, ga, gb, pa, pb))
            kernel((d // 16, parts), (32,), pointers, stream=stream)
            _hc_dw_pair_reduce[(6 * (d // 128),)](
                pa, pb, da, db, d, parts, num_warps=4, enable_fp_fusion=False,
            )
            return da, db

        gen = torch.Generator(device=device).manual_seed(107)
        x = _wide_bf16((m, d), device, gen)
        ga = _wide_bf16((m, 5), device, gen)
        gb = _wide_bf16((m, 1), device, gen)
        # The alpha boundaries have their own probe. Check the beta
        # partitions and summation order using cancelling powers of two.
        col = torch.arange(1, parts, device=device)
        rows = col * split_b
        x[:, :2 * parts].zero_()
        x[rows - 16, col] = 1.
        x[rows, col] = 2.0**30
        x[rows + 1, col] = -2.0**30
        x[0, parts + col] = 2.0**30
        x[rows - split_b + 16, parts + col] = -2.0**30
        x[rows, parts + col] = 1.
        gb[0] = gb[rows] = gb[rows + 1] = 1.
        gb[rows - 16] = gb[rows - split_b + 16] = 1.
        packed = torch.nn.functional.pad(ga, (0, 3))
        packed[:, 5:6] = gb
        packed = packed.view(-1, 8, 8).transpose(1, 2).contiguous()
        da, db = launch(x, packed, gb, torch.bfloat16, torch.bfloat16)
        return launch if _bits_equal(da, x.T @ ga) and _bits_equal(db, x.T @ gb) else None
    return _cached_probe(_HC_DW_PAIR, (m, d, device, split), run, default=None)


# Each CTA computes four stream gradients. Retain inputs and BF16
# projection gradients in registers across the FP32 reduction, with
# contraction disabled to preserve ATen's rounding points.
_HC_RMS_DX_CUDA = r"""
#include <cuda_bf16.h>
using bf = __nv_bfloat16;
using bf2 = __nv_bfloat162;

__device__ __forceinline__ void mma(unsigned a, unsigned b, unsigned g, float4 &d) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a), "r"(b), "r"(g));
}

extern "C" __global__ void __launch_bounds__(128, 4) rms_dx(
    const uint2* __restrict__ x, const float* __restrict__ rs,
    const uint2* __restrict__ dm, uint2* __restrict__ dx, uint2* __restrict__ norm,
    const unsigned* __restrict__ ga, const bf* __restrict__ gb,
    const uint2* __restrict__ wa, const bf2* __restrict__ wb
) {
    constexpr int L = D / 128;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int first = blockIdx.x * 4, row = lane % 4;
    const int j = warp * 8 + lane / 4;
    const int base = (first + row) * (D/4) + j;

    // Broadcast each of the four K8 rows into adjacent MMA columns.
    // The even columns give one row per lane, with four consecutive
    // channels from two MMAs. No shuffle is needed to form the vectors.
    const unsigned a = ga[(first + lane/8)*4 + row];
    const float b = __bfloat162float(gb[first + row]);
    const float s = rs[first + row];
    uint2 xx[L];
    bf2 gg[L][2];
#ifdef NATIVE_RMS
    float partial[4] = {};
#else
    float2 sums[2] = {};
#endif
    #pragma unroll
    for (int i=0; i<L; ++i) {
        int pos = base + i*32;
        xx[i] = x[pos];
        uint2 nv;
        #pragma unroll
        for (int k=0; k<2; ++k) {
            int pair = (j + i*32)*2 + k;
            uint2 wt = wa[pair*4 + row];
            float4 aa = {};
            mma(wt.x, wt.y, a, aa);
            float2 bw = __bfloat1622float2(wb[pair]);
            // Both projections are rounded separately before the BF16 sum.
            bf2 da = __floats2bfloat162_rn(aa.x, aa.z);
            bf2 db = __floats2bfloat162_rn(__fmaf_rn(b,bw.x,0.f), __fmaf_rn(b,bw.y,0.f));
            gg[i][k] = __hadd2(da, db);
            float2 u = __bfloat1622float2(reinterpret_cast<bf2*>(&xx[i])[k]);
            float2 z = __bfloat1622float2(gg[i][k]);
#ifdef NATIVE_RMS
            float accum = __fmaf_rn(u.x*z.x, s, partial[i%4]);
            partial[i%4] = __fmaf_rn(u.y*z.y, s, accum);
#else
            sums[k].x += u.x*z.x;
            sums[k].y += u.y*z.y;
#endif
            reinterpret_cast<bf2*>(&nv)[k] = __floats2bfloat162_rn(u.x*s, u.y*s);
        }
        // Weight gradients need only the forward statistic. Overlap this
        // store with the reduction, leaving just dX for the second loop.
        norm[pos] = nv;
    }

#ifdef NATIVE_RMS
    __shared__ float scratch[4][4][32];
    #pragma unroll
    for (int group=0; group<4; ++group) scratch[group][warp][lane] = partial[group];
    __syncthreads();
    #pragma unroll
    for (int group=0; group<4; ++group) {
        float sum = (scratch[group][0][lane] + scratch[group][2][lane])
                  + (scratch[group][1][lane] + scratch[group][3][lane]);
        #pragma unroll
        for (int step=16; step>=4; step/=2) sum += __shfl_xor_sync(~0u, sum, step);
        partial[group] = sum;
    }
    float total = (partial[0]+partial[2]) + (partial[1]+partial[3]);
    float coeff = (1.f/D)*s;
#else
    // ATen adds consecutive groups of four in order, then reduces
    // adjacent pairs in a binary tree. A warp covers eight groups.
    float sum = ((sums[0].x + sums[0].y) + sums[1].x) + sums[1].y;
    #pragma unroll
    for (int step=4; step<=16; step*=2) sum += __shfl_xor_sync(~0u, sum, step);
    __shared__ float tile[4][4];
    if (lane < 4) tile[warp][row] = sum;
    __syncthreads();
    float total = (tile[0][row]+tile[1][row]) + (tile[2][row]+tile[3][row]);
    float coeff = (total*-0.5f)*((s*s)*s)*(1.f/D);
#endif
    #pragma unroll
    for (int i=0; i<L; ++i) {
        int pos = base + i*32;
        uint2 d = dm[pos], y;
        #pragma unroll
        for (int k=0; k<2; ++k) {
            float2 u = __bfloat1622float2(reinterpret_cast<bf2*>(&xx[i])[k]);
            float2 z = __bfloat1622float2(gg[i][k]);
#ifdef NATIVE_RMS
            bf2 grad = __floats2bfloat162_rn((D*z.x-(u.x*s)*total)*coeff, (D*z.y-(u.y*s)*total)*coeff);
#else
            bf2 grad = __floats2bfloat162_rn(z.x*s+coeff*(2.f*u.x), z.y*s+coeff*(2.f*u.y));
#endif
            reinterpret_cast<bf2*>(&y)[k] = __hadd2(grad, reinterpret_cast<bf2*>(&d)[k]);
        }
        dx[pos] = y;
    }
}
"""


@triton.jit
def _hc_pack_grad_kernel(GA, GB, WA, A, B, A_PACK, W_PACK, M, ROWS: tl.constexpr, PACK_DW: tl.constexpr):
    """Cast both incoming gradients and form the two K8 operands in one grid."""
    pid = tl.program_id(0)
    i = tl.arange(0, ROWS * 8)
    if pid < M // ROWS:
        row = pid * ROWS + i // 8
        col = i % 8
        off = row * 5 + col
        ga = tl.load(GA + off, col < 5, 0.).to(tl.bfloat16)
        tl.store(A_PACK + row * 8 + col, ga)
        if PACK_DW:
            # Transpose each padded 8x8 tile once. All channel blocks of
            # dW then share the same contiguous warp-sized B fragment.
            # Put beta in the first unused column for the paired K16 update.
            gb = tl.load(GB + row, col == 5, 0.).to(tl.bfloat16)
            tl.store(A + (row // 8 * 8 + col) * 8 + row % 8, tl.where(col == 5, gb, ga))
        else:
            tl.store(A + off, ga, col < 5)
        j = pid * ROWS + tl.arange(0, ROWS)
        tl.store(B + j, tl.load(GB + j).to(tl.bfloat16))
    else:
        # Adjacent A operand registers contain a pair of output channels.
        idx = (pid - M // ROWS) * (ROWS * 8) + i
        row = idx // 16 * 2 + idx // 2 % 2
        col = idx // 4 % 4 * 2 + idx % 2
        tl.store(W_PACK + idx, tl.load(WA + row * 5 + col, col < 5, 0.))


_HC_RMS_DX = {}


def _hc_dx_launch(kernel, stream, x, rstd, dm, ga, gb, wa, wb, pack_dw=False):
    """Launch only on a full, aligned tile with all gradient inputs present."""
    m, d = ga.numel() // 5, wa.shape[0]
    dx = torch.empty_like(x)
    normed = torch.empty_like(x)
    ga_bf = x.new_empty((m // 8, 8, 8) if pack_dw else (m, 5))
    gb_bf = x.new_empty((m, 1))
    ga_packed, wa_packed = x.new_empty((m, 8)), x.new_empty((d, 8))
    rows = 64
    _hc_pack_grad_kernel[((m + d) // rows,)](
        ga, gb, wa, ga_bf, gb_bf, ga_packed, wa_packed, m, rows, pack_dw, num_warps=4,
    )
    operands = (x, rstd, dm, dx, normed, ga_packed, gb_bf, wa_packed, wb)
    if stream is None:
        kernel(grid=(m // 4, 1, 1), block=(128, 1, 1), args=list(operands))
    else:
        kernel((m // 4,), (128,), tuple(t.data_ptr() for t in operands), stream=stream)
    return dx, normed, ga_bf, gb_bf


def _probe_native_dx(m, d, device):
    def run():
        compile_kernel = getattr(torch.cuda, '_compile_kernel', None)
        if compile_kernel is None:
            return None
        kernel = compile_kernel(_HC_RMS_DX_CUDA, 'rms_dx', nvcc_options=[
            '--fmad=false', '-DNATIVE_RMS', f'-DD={d}',
        ])

        def launch(*args):
            return _hc_dx_launch(kernel, None, *args)

        gen = torch.Generator(device=device).manual_seed(79)
        wa, wb, ga, gb, inputs = [
            _wide_bf16(shape, device, gen) for shape in ((d, 5), (d, 1), (m, 5), (m, 1), (m, d))
        ]
        ga[:4].zero_()
        gb[:4].zero_()
        mix = torch.zeros_like(inputs)
        mix[:4] = -0.
        normed, rstd = _rms_forward(inputs)
        expected = mix + _rms_backward((gb @ wb.T) + (ga @ wa.T), inputs, rstd)
        actual = launch(inputs, rstd, mix, ga.float(), gb.float(), wa, wb, False)
        return launch if all(map(_bits_equal, actual, (expected, normed, ga, gb))) else None
    return _cached_probe(_HC_RMS_DX, ('native', m, d, device), run, default=None)


def _probe_hc_rms_dx(m, d, device):
    """Check the native GEMMs and the complete backward reduction before dispatch."""
    def run():
        try:
            import cupy as cp
        except ImportError:
            return None
        kernel = cp.RawKernel(
            _HC_RMS_DX_CUDA, 'rms_dx', options=('-std=c++17', '--fmad=false', f'-DD={d}'),
        )
        try:
            kernel.compile()
        except cp.cuda.compiler.CompileException:
            return None
        gen = torch.Generator(device=device).manual_seed(79)
        wa = _wide_bf16((d, 5), device, gen)
        wb = _wide_bf16((d, 1), device, gen)
        ga = _wide_bf16((m, 5), device, gen)
        gb = _wide_bf16((m, 1), device, gen)
        ga[:4].zero_()
        gb[:4].zero_()
        x = _wide_bf16((m, d), device, gen)
        dm = torch.zeros_like(x)
        dm[:4] = -0.
        _, r = _hc_composite_rms(x, stats_only=True)
        ref_norm = torch.empty_like(x)
        dx, _ = _hc_composite_rms(x, (gb @ wb.T) + (ga @ wa.T), r, dm, ref_norm)
        stream = cp.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream)
        result, norm, a, b = _hc_dx_launch(kernel, stream, x, r, dm, ga.float(), gb.float(), wa, wb, True)
        packed = torch.nn.functional.pad(ga, (0, 3))
        packed[:, 5:6] = gb
        packed = packed.view(-1, 8, 8).transpose(1, 2)
        if not (_bits_equal(packed, a) and _bits_equal(gb, b)):
            return None
        if not (_bits_equal(dx, result) and _bits_equal(ref_norm, norm)):
            return None

        def launch(*args):
            stream = cp.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream)
            return _hc_dx_launch(kernel, stream, *args)
        return launch
    return _cached_probe(_HC_RMS_DX, (m, d, device), run, default=None)


class NormDualProj(torch.autograd.Function):
    """HyperConnection's norm(streams) followed by @ dynamic_alpha and @ dynamic_beta without saving normed."""

    @staticmethod
    def forward(ctx, x, w_alpha, w_beta, return_streams=False):
        n = x.shape[-1]
        m = x.numel() // n
        ctx.composite = (
            not hasattr(torch.ops.aten, "_fused_rms_norm") and 128 < n <= 2048
            and m >= 16 and m * n < (1 << 31)
        )
        wa_bf, wb_bf = w_alpha.to(torch.bfloat16), w_beta.to(torch.bfloat16)
        dual = (
            wa_bf.shape == (n, 5) and wb_bf.shape == (n, 1)
            and wa_bf.is_contiguous() and wb_bf.is_contiguous()
            and wa_bf.data_ptr() % 16 == 0 and wb_bf.data_ptr() % 16 == 0
        )
        project = None
        use_sm90 = False
        if (
            dual and x.dtype == torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 4 == 0
            and m >= 4096 and m % 64 == 0 and n % 128 == 0
            and torch.cuda.get_device_capability(x.device)[0] >= 9
        ):
            use_sm90 = (
                n <= 1536 and x.data_ptr() % 8 == 0 and x.device.index == torch.cuda.current_device()
                and torch.cuda.get_device_capability(x.device)[0] == 9
            )
            if ctx.composite or (use_sm90 and m * n < (1 << 31)):
                project = _probe_hc_project(m, n, x.device, use_sm90, native=not ctx.composite)
        if project is not None:
            out_a, out_b, rstd = project(x, wa_bf, wb_bf)
        else:
            normed, rstd = _hc_composite_rms(x) if ctx.composite else _rms_forward(x)
            normed_2d = normed.view(m, n)
            out_a = (normed_2d @ wa_bf).float().view(*x.shape[:-1], wa_bf.shape[1])
            out_b = (normed_2d @ wb_bf).float().view(*x.shape[:-1], wb_bf.shape[1])
            del normed, normed_2d
        # Match eager autograd for an entirely unused projection, avoiding
        # a spurious zero gradient (and the associated optimizer update).
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, rstd, wa_bf, wb_bf)
        NormDualProj._prepare_backward(
            ctx, x, w_alpha, w_beta, dual, ctx.composite and project is not None, return_streams and use_sm90,
        )
        if return_streams:
            return out_a, out_b, x
        return out_a, out_b

    @staticmethod
    def _prepare_backward(ctx, x, w_alpha, w_beta, dual, projected, with_mix):
        """Share backward dispatch and exactness probes across both forward variants."""
        n = x.shape[-1]
        m = x.numel() // n
        ctx.wa_dtype, ctx.wb_dtype = w_alpha.dtype, w_beta.dtype
        ctx.dw_split = 0
        ctx.dw_pair = None
        ctx.fused_dx = None
        if projected:
            if ctx.needs_input_grad[1]:
                ctx.dw_split = _probe_hc_dw_alpha(m, n, x.device)
            if (
                with_mix and ctx.needs_input_grad[0] and any(ctx.needs_input_grad[1:3]) and x.data_ptr() % 16 == 0
            ):
                ctx.fused_dx = _probe_hc_rms_dx(m, n, x.device)
                if ctx.fused_dx is not None and ctx.dw_split and ctx.needs_input_grad[2]:
                    ctx.dw_pair = _probe_hc_dw_pair(m, n, x.device, ctx.dw_split)
        elif (not ctx.composite and with_mix and dual and ctx.needs_input_grad[0]
              and any(ctx.needs_input_grad[1:3]) and x.data_ptr() % 16 == 0 and m * n < (1 << 31)):
            ctx.fused_dx = _probe_native_dx(m, n, x.device)
        ctx.use_dnorm = (
            ctx.needs_input_grad[0] and ctx.fused_dx is None and dual
            and m >= 1024 and m * n < (1 << 31) and n % 16 == 0
            and _probe_hc_dnorm(m, n, x.device)
        )

    @staticmethod
    def backward(ctx, g_a, g_b, d_mix=None):
        x, rstd, wa_bf, wb_bf = (t.contiguous() for t in ctx.saved_tensors)
        dx, d_wa, d_wb = NormDualProj._backward(ctx, x, rstd, wa_bf, wb_bf, g_a, g_b, d_mix)
        if len(ctx.needs_input_grad) == 4:
            return dx, d_wa, d_wb, None
        return dx, d_wa, d_wb

    @staticmethod
    def _backward(ctx, x, rstd, wa_bf, wb_bf, g_a, g_b, d_mix):
        n = x.shape[-1]
        m = x.numel() // n
        if g_a is None and g_b is None:
            return d_mix, None, None
        normed = dx = None
        packed_dw = False
        if (
            ctx.fused_dx is not None and d_mix is not None and g_a is not None and g_b is not None
            and d_mix.dtype == torch.bfloat16 and d_mix.data_ptr() % 8 == 0
            and x.device.index == torch.cuda.current_device()
        ):
            packed_dw = bool(ctx.dw_split)
            dx, normed, ga_bf, gb_bf = ctx.fused_dx(
                x, rstd, d_mix.contiguous(), g_a.contiguous(), g_b.contiguous(), wa_bf, wb_bf, packed_dw,
            )
        else:
            ga_bf = g_a.contiguous().to(torch.bfloat16).view(m, wa_bf.shape[1]) if g_a is not None else None
            gb_bf = g_b.contiguous().to(torch.bfloat16).view(m, wb_bf.shape[1]) if g_b is not None else None
        need_wa = ctx.needs_input_grad[1] and ga_bf is not None
        need_wb = ctx.needs_input_grad[2] and gb_bf is not None
        if dx is None and ctx.needs_input_grad[0] and (ga_bf is not None or gb_bf is not None):
            if ga_bf is not None and gb_bf is not None:
                if ctx.use_dnorm:
                    d_normed = _hc_dnorm(ga_bf, gb_bf, wa_bf, wb_bf)
                else:
                    d_normed = (gb_bf @ wb_bf.T) + (ga_bf @ wa_bf.T)
            else:
                d_normed = (ga_bf @ wa_bf.T) if ga_bf is not None else (gb_bf @ wb_bf.T)
            if ctx.composite:
                # Reconstruct normalized streams for the weight gradients while X is resident.
                if need_wa or need_wb:
                    normed = torch.empty_like(x)
                dm = d_mix.contiguous() if d_mix is not None else None
                dx, _ = _hc_composite_rms(x, d_normed, rstd, dm, normed)
            elif d_mix is not None:
                dx = d_mix + _rms_backward(d_normed, x, rstd)
            else:
                dx = _rms_backward(d_normed, x, rstd)
            del d_normed

        d_wa = d_wb = None
        if packed_dw and ctx.dw_pair is not None:
            d_wa, d_wb = ctx.dw_pair(normed, ga_bf, gb_bf, ctx.wa_dtype, ctx.wb_dtype)
        elif need_wa or need_wb:
            if normed is None:
                normed = _rms_recompute(x, rstd)
            normed_2d = normed.view(m, n)
            if need_wa:
                if ctx.dw_split and ga_bf.data_ptr() % 16 == 0:
                    d_wa = _hc_dw_alpha(normed_2d, ga_bf, ctx.dw_split, packed_dw).to(ctx.wa_dtype)
                else:
                    d_wa = (normed_2d.T @ ga_bf).to(ctx.wa_dtype)
            if need_wb:
                d_wb = (normed_2d.T @ gb_bf).to(ctx.wb_dtype)

        return dx, d_wa, d_wb


# ------------------------------------------------------------------------------
# Runtime probes for cuBLAS BMM exactness (pre-warmed in forward, OOM-safe)
# ------------------------------------------------------------------------------

_PRE_FWD_SEQ = {}
_K1_CANON0 = {}
_RES_TRANS_OK = {}
_HC_FWD_SIMT = {}
_HC_BWD_SIMT = {}
_HC_BWD_TRANS_OK = {}


def _wide_bf16(shape, device, gen):
    """Low-memory wide-dynamic-range BF16 tensor using a local Generator (leaves global RNG untouched)."""
    x = torch.randn(shape, device=device, dtype=torch.bfloat16, generator=gen)
    exp = torch.randint(-8, 9, shape, device=device, dtype=torch.int32, generator=gen)
    scale = exp.float().exp2_().to(torch.bfloat16)
    del exp
    x.mul_(scale)
    del scale
    return x


def _cached_probe(cache, key, probe_fn, default=False):
    if key in cache:
        return cache[key]
    try:
        with torch.no_grad():
            result = probe_fn()
    except torch.cuda.OutOfMemoryError:
        result = default
    cache[key] = result
    return result


def _bits_equal(a, b):
    return torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


def _probe_bmm_matches(a_shape, b_shape, device, seed, ref_fn, cand_fn):
    """Verify bit-identity of cand_fn vs ref_fn on both wide-range random values and (-0.0)-producing zeros."""
    gen = torch.Generator(device=device).manual_seed(seed)
    a = _wide_bf16(a_shape, device, gen)
    b = _wide_bf16(b_shape, device, gen)
    ok = _bits_equal(ref_fn(a, b), cand_fn(a, b))
    del a, b
    if ok:
        az = torch.zeros(a_shape, device=device, dtype=torch.bfloat16)
        bz = torch.full(b_shape, -1., device=device, dtype=torch.bfloat16)
        ok = _bits_equal(ref_fn(az, bz), cand_fn(az, bz))
        del az, bz
    return ok


def _launch_mix_simt(a, b, out, m, r, k, d, a_sm, a_sr, a_sk, h_out=None, gh=None):
    bd = 512 if d >= 512 else 256
    rows = 2 if (k, r) in ((4, 5), (5, 4)) else 4
    _hc_mix_simt_kernel[(triton.cdiv(m, rows) * triton.cdiv(d, bd),)](
        a, b, out, m, R=r, K=k, D=d, A_SM=a_sm, A_SR=a_sr, A_SK=a_sk,
        ROWS=rows, BD=bd, GH=gh, H_OUT=h_out, num_warps=4, enable_fp_fusion=False,
    )
    return out


def _probe_pre_fwd_seq(m, n, d, device):
    """Whether cuBLAS bmm([m, 1, n], [m, n, d]) matches FP32 sequential FMA from +0.0 bit for bit."""
    def run():
        return _probe_bmm_matches(
            (m, 1, n), (m, n, d), device, 17,
            lambda p, s: torch.bmm(p, s).squeeze(1),
            lambda p, s: _launch_mix_simt(p, s, torch.empty((m, d), device=device, dtype=torch.bfloat16),
                                          m, 1, n, d, n, n, 1),
        )
    return _cached_probe(_PRE_FWD_SEQ, (m, n, d, device), run)


def _probe_k1_canon0(m, n, d, device):
    """Whether cuBLAS K=1 bmm([m, n, 1], [m, 1, d]) canonicalizes -0.0 to +0.0; None on OOM fallback."""
    def run():
        a = torch.zeros((m, n, 1), device=device, dtype=torch.bfloat16)
        b = torch.full((m, 1, d), -1., device=device, dtype=torch.bfloat16)
        return int(torch.bmm(a, b)[0, 0, 0].view(torch.int16).item()) == 0
    return _cached_probe(_K1_CANON0, (m, n, d, device), run, default=None)


def _probe_res_trans_ok(m, n, d, device):
    """Whether transposed BMM matches bmm([m,n,n], [m,n,d]) and bmm([m,n,n]^T, [m,n,d]) bit for bit."""
    if m < 1024 or d < 256:
        return _cached_probe(_RES_TRANS_OK, (m, n, d, device), lambda: False)
    def run():
        gen = torch.Generator(device=device).manual_seed(31)
        a = _wide_bf16((m, n, n), device, gen)
        b = _wide_bf16((m, n, d), device, gen)
        ok = _bits_equal(torch.bmm(a, b), torch.bmm(b.transpose(1, 2), a.transpose(1, 2)).transpose(1, 2))
        if ok:
            ok = _bits_equal(torch.bmm(a.transpose(1, 2), b), torch.bmm(b.transpose(1, 2), a).transpose(1, 2))
        del a, b
        return ok
    return _cached_probe(_RES_TRANS_OK, (m, n, d, device), run)


def _probe_hc_fwd_simt(m, n, d, device):
    """Whether cuBLAS bmm(alpha[m,n,n+1].T, streams[m,n,d]) matches FP32 FMA from +0.0 bit for bit."""
    def run():
        return _probe_bmm_matches(
            (m, n, n + 1), (m, n, d), device, 53,
            lambda a, s: torch.bmm(a.transpose(1, 2), s),
            lambda a, s: _launch_mix_simt(a, s, torch.empty((m, n + 1, d), device=device, dtype=torch.bfloat16),
                                          m, n + 1, n, d, n * (n + 1), 1, n + 1),
        )
    return _cached_probe(_HC_FWD_SIMT, (m, n, d, device), run)


def _probe_hc_bwd_simt(m, n, d, device):
    """Whether cuBLAS bmm(alpha[m,n,n+1], g_all[m,n+1,d]) matches FP32 FMA from +0.0 bit for bit."""
    def run():
        return _probe_bmm_matches(
            (m, n, n + 1), (m, n + 1, d), device, 59,
            lambda a, g: torch.bmm(a, g),
            lambda a, g: _launch_mix_simt(a, g, torch.empty((m, n, d), device=device, dtype=torch.bfloat16),
                                          m, n, n + 1, d, n * (n + 1), n + 1, 1),
        )
    return _cached_probe(_HC_BWD_SIMT, (m, n, d, device), run)


def _probe_hc_bwd_trans_ok(m, n, d, device):
    """Whether transposed BMM matches bmm([m, n, n+1], [m, n+1, d]) bit for bit."""
    if m < 1024 or d < 256:
        return _cached_probe(_HC_BWD_TRANS_OK, (m, n, d, device), lambda: False)
    def run():
        gen = torch.Generator(device=device).manual_seed(43)
        a = _wide_bf16((m, n, n + 1), device, gen)
        b = _wide_bf16((m, n + 1, d), device, gen)
        ok = _bits_equal(torch.bmm(a, b), torch.bmm(b.transpose(1, 2), a.transpose(1, 2)).transpose(1, 2))
        del a, b
        return ok
    return _cached_probe(_HC_BWD_TRANS_OK, (m, n, d, device), run)


# ------------------------------------------------------------------------------
# Fused stream mixing kernels for MhcReadMix and HcReadMix
# ------------------------------------------------------------------------------

@triton.jit
def _fma_load(A, rows, live, r, k, A_SM, A_SR, A_SK, bk, acc, ROWS: tl.constexpr, BD: tl.constexpr):
    ak = tl.load(A + rows * A_SM + r * A_SR + k * A_SK, mask=live, other=0.).to(tl.float32)
    return libdevice.fma(tl.broadcast_to(ak[:, None], (ROWS, BD)), bk, acc)


@triton.jit
def _hc_mix_simt_kernel(A, B, OUT, M, R: tl.constexpr, K: tl.constexpr, D: tl.constexpr,
                        A_SM, A_SR, A_SK, ROWS: tl.constexpr, BD: tl.constexpr, GH=None, H_OUT=None, PID=None):
    """Exact FP32 FMA batched matmul OUT[m, r, d] = sum_k A[m, r, k] * B[m, k, d] from +0.0.

    K in (4, 5) caches B across all R outputs in registers; other K loop directly.
    """
    # Adjacent programs traverse the width of the same tokens together.
    blocks: tl.constexpr = tl.cdiv(D, BD)
    pid = tl.program_id(0) if PID is None else PID
    pid_m = (pid // blocks).to(tl.int64)
    pid_d = pid % blocks
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]
    if R > 1 and (K == 4 or K == 5):
        # Backward may supply the first row separately. The other rows then
        # have a physical stride of K - 1 streams between consecutive tokens.
        if GH is not None:
            b0 = tl.load(GH + rows[:, None] * D + cols[None, :], mask, 0.).to(tl.float32)
            first = rows[:, None] * (K - 1)
        else:
            b0 = tl.load(B + rows[:, None] * K * D + cols[None, :], mask, 0.).to(tl.float32)
            first = rows[:, None] * K + 1
        off = first * D + cols[None, :]
        b1 = tl.load(B + off, mask, 0.).to(tl.float32)
        b2 = tl.load(B + off + D, mask, 0.).to(tl.float32)
        b3 = tl.load(B + off + 2 * D, mask, 0.).to(tl.float32)
        if K == 5:
            b4 = tl.load(B + off + 3 * D, mask, 0.).to(tl.float32)
        for r in tl.static_range(R):
            acc = tl.zeros((ROWS, BD), tl.float32)
            acc = _fma_load(A, rows, live, r, 0, A_SM, A_SR, A_SK, b0, acc, ROWS, BD)
            acc = _fma_load(A, rows, live, r, 1, A_SM, A_SR, A_SK, b1, acc, ROWS, BD)
            acc = _fma_load(A, rows, live, r, 2, A_SM, A_SR, A_SK, b2, acc, ROWS, BD)
            acc = _fma_load(A, rows, live, r, 3, A_SM, A_SR, A_SK, b3, acc, ROWS, BD)
            if K == 5:
                acc = _fma_load(A, rows, live, r, 4, A_SM, A_SR, A_SK, b4, acc, ROWS, BD)
            if H_OUT is not None:
                # Keep the layer input contiguous for the following RMSNorm
                # and allow its allocation to outlive the mixed residual.
                if r == 0:
                    dst = H_OUT + rows[:, None] * D
                else:
                    dst = OUT + (rows[:, None] * (R - 1) + r - 1) * D
            else:
                dst = OUT + (rows[:, None] * R + r) * D
            tl.store(dst + cols[None, :], acc.to(tl.bfloat16), mask=mask)
    else:
        for r in tl.static_range(R):
            acc = tl.zeros((ROWS, BD), tl.float32)
            for k in tl.static_range(K):
                bk = tl.load(B + (rows[:, None] * K + k) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
                acc = _fma_load(A, rows, live, r, k, A_SM, A_SR, A_SK, bk, acc, ROWS, BD)
            tl.store(OUT + (rows[:, None] * R + r) * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _mhc_dstreams_bwd_kernel(
    PRE, GH, DSRES, OUT, M, SR_N, SR_D,
    N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    CANON0: tl.constexpr, HAS_PRE: tl.constexpr, HAS_RES: tl.constexpr,
):
    """Fused d_streams = d_streams_res + pre_d_streams (K=1 outer product), handling arbitrary DSRES strides."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]
    if HAS_PRE:
        gh = tl.load(GH + rows[:, None] * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
    for j in tl.static_range(N):
        if HAS_PRE:
            pj = tl.load(PRE + rows * N + j, mask=live, other=0.).to(tl.float32)
            if CANON0:
                p = _mul_rz(tl.broadcast_to(pj[:, None], (ROWS, BD)), gh)
                p = tl.where(p == 0., 0., p)
            else:
                p = pj[:, None] * gh
            p = _bf(p)
        else:
            p = tl.zeros((ROWS, BD), tl.float32)
        if HAS_RES:
            r = tl.load(DSRES + rows[:, None] * (N * D) + j * SR_N + cols[None, :] * SR_D,
                        mask=mask, other=0.).to(tl.float32)
            val = (r + p) if HAS_PRE else r
        else:
            val = p
        tl.store(OUT + (rows[:, None] * N + j) * D + cols[None, :], val.to(tl.bfloat16), mask=mask)


class MhcReadMix(torch.autograd.Function):
    """Fused mHC read einsums: (einsum("btj,btjd->btd", pre.to(bf16), streams), einsum("btij,btjd->btid", res.to(bf16), streams))."""

    @staticmethod
    def forward(ctx, streams, pre, res):
        b, t, n, d = streams.shape
        m, device = b * t, streams.device
        pre_bf, res_bf = pre.to(torch.bfloat16), res.to(torch.bfloat16)

        if _probe_pre_fwd_seq(m, n, d, device):
            layer_input = _launch_mix_simt(
                pre_bf, streams, torch.empty((b, t, d), device=device, dtype=torch.bfloat16),
                m, 1, n, d, n, n, 1,
            )
        else:
            layer_input = torch.bmm(pre_bf.view(m, 1, n), streams.view(m, n, d)).view(b, t, d)

        trans_ok = _probe_res_trans_ok(m, n, d, device)
        # Pre-warm backward K=1 probe here while activation memory is low (avoids peak-memory spike in backward).
        canon0 = _probe_k1_canon0(m, n, d, device)

        if trans_ok:
            # View as [B, T, n, D] with stride (T*n*D, n*D, 1, n); HyperWrite reads this directly without copy.
            mixed = torch.bmm(streams.view(m, n, d).transpose(1, 2), res_bf.view(m, n, n).transpose(1, 2)).transpose(1, 2).view(b, t, n, d)
        else:
            mixed = torch.bmm(res_bf.view(m, n, n), streams.view(m, n, d)).view(b, t, n, d)

        ctx.pre_dtype, ctx.res_dtype = pre.dtype, res.dtype
        ctx.trans_ok, ctx.canon0 = trans_ok, canon0
        ctx.save_for_backward(streams, pre_bf, res_bf)
        return layer_input, mixed

    @staticmethod
    def backward(ctx, g_h, g_mixed):
        streams, pre_bf, res_bf = (t.contiguous() for t in ctx.saved_tensors)
        b, t, n, d = streams.shape
        m = b * t
        has_h, has_m = g_h is not None, g_mixed is not None
        gh_c = g_h.contiguous() if has_h else None
        gm_c = g_mixed.contiguous() if has_m else None
        s_2d = streams.view(m, n, d)

        d_pre = (torch.bmm(gh_c.view(m, 1, d), s_2d.transpose(1, 2)).view(b, t, n).to(ctx.pre_dtype)
                 if ctx.needs_input_grad[1] and has_h else None)
        d_res = (torch.bmm(gm_c.view(m, n, d), s_2d.transpose(1, 2)).view(b, t, n, n).to(ctx.res_dtype)
                 if ctx.needs_input_grad[2] and has_m else None)

        d_streams = None
        if ctx.needs_input_grad[0] and (has_h or has_m):
            if has_m:
                if ctx.trans_ok:
                    ds_res = torch.bmm(gm_c.view(m, n, d).transpose(1, 2), res_bf.view(m, n, n)).transpose(1, 2)
                else:
                    ds_res = torch.bmm(res_bf.view(m, n, n).transpose(1, 2), gm_c.view(m, n, d))
            else:
                ds_res = None

            if has_h and ctx.canon0 is None:
                # OOM fallback during K=1 probe: keep eager cuBLAS bmm exactness.
                ds_pre = torch.bmm(pre_bf.view(m, n, 1), gh_c.view(m, 1, d))
                d_streams = ((ds_res + ds_pre) if has_m else ds_pre).contiguous().view(b, t, n, d)
            else:
                d_streams = torch.empty_like(streams)
                sr_n, sr_d = (ds_res.stride(1), ds_res.stride(2)) if has_m else (d, 1)
                bd = 512 if d >= 512 else 256
                _mhc_dstreams_bwd_kernel[(triton.cdiv(m, 4), triton.cdiv(d, bd))](
                    pre_bf, gh_c if has_h else streams, ds_res if has_m else streams, d_streams,
                    m, sr_n, sr_d, N=n, D=d, ROWS=4, BD=bd,
                    CANON0=bool(ctx.canon0), HAS_PRE=has_h, HAS_RES=has_m,
                    num_warps=4, enable_fp_fusion=False,
                )
        return d_streams, d_pre, d_res


@triton.jit
def _hc_cat_grad_kernel(GH, GM, OUT, M, N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
                        HAS_H: tl.constexpr, HAS_M: tl.constexpr):
    """Concatenate g_h [M, D] and g_mixed [M, N, D] into g_all [M, N+1, D] with +0.0 canonicalization."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]
    K: tl.constexpr = N + 1
    gh = (tl.load(GH + rows[:, None] * D + cols[None, :], mask=mask, other=0.).to(tl.float32) + 0.
          if HAS_H else tl.zeros((ROWS, BD), tl.float32))
    tl.store(OUT + (rows[:, None] * K) * D + cols[None, :], gh.to(tl.bfloat16), mask=mask)
    for j in tl.static_range(N):
        gm = (tl.load(GM + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.).to(tl.float32) + 0.
              if HAS_M else tl.zeros((ROWS, BD), tl.float32))
        tl.store(OUT + (rows[:, None] * K + (j + 1)) * D + cols[None, :], gm.to(tl.bfloat16), mask=mask)


@triton.jit
def _hc_dalpha_kernel(GH, GM, X, OUT, M, D: tl.constexpr, BD: tl.constexpr, PID=None):
    """Pack three tokens into a 16 x 16 MMA tile and store only the three diagonal blocks."""
    start = (tl.program_id(0) if PID is None else PID) * 3
    i = tl.arange(0, 16)
    # Each input has four streams. Collect the three layer gradients in
    # rows 12..14, keeping the mixed gradients in contiguous groups of four.
    token = start + tl.where(i < 12, i // 4, i - 12)
    stream = tl.where(i < 12, 1 + i % 4, 0)
    row = start * 4 + i
    x_ptr = X + row * D
    g_ptr = tl.where(i < 12, GM + row * D, GH + token * D)
    g_ptr = tl.multiple_of(g_ptr, 16)
    acc = tl.zeros((16, 16), tl.float32)
    for c in range(0, D, BD):
        cols = c + tl.arange(0, BD)
        x = tl.load(x_ptr[:, None] + cols[None, :], ((i < 12) & (row < M * 4))[:, None], 0.)
        g = tl.load(g_ptr[:, None] + cols[None, :], ((i < 15) & (token < M))[:, None], 0.)
        acc = tl.dot(g, tl.trans(x), acc)

    dst = (token * 5 + stream)[:, None] * 4 + (i % 4)[None, :]
    diagonal = token[:, None] == start + (i // 4)[None, :]
    tl.store(OUT + dst, acc.to(tl.bfloat16), diagonal & ((i < 15) & (token < M))[:, None])


@triton.jit
def _hc_mix_grad_kernel(GH, GM, X, A, DA, DS, M, D: tl.constexpr, BD: tl.constexpr):
    """Keep the gradients of three tokens in L2 for both exact batched products."""
    # Each group starts with one MMA program. The other programs cover
    # the same three tokens in channel tiles using the ordered FP32 FMAs.
    width: tl.constexpr = 1 + 3 * ((D + BD - 1) // BD)
    pid = tl.program_id(0)
    batch = pid // width
    if pid % width == 0:
        _hc_dalpha_kernel(GH, GM, X, DA, M, D, 128, PID=batch)
    else:
        tile = pid - batch - 1
        _hc_mix_simt_kernel(A, GM, DS, M, 4, 5, D, 20, 5, 1, 1, BD, GH=GH, PID=tile)


def _hc_mix_grad(gh, gm, x, alpha):
    b, t, n, d = x.shape
    m = b * t
    da = x.new_empty((m, n + 1, n))
    ds = torch.empty_like(x)
    bd = 256
    width = 1 + 3 * triton.cdiv(d, bd)
    _hc_mix_grad_kernel[(triton.cdiv(m, 3) * width,)](
        gh, gm, x, alpha, da, ds, m, d, bd, num_warps=2, num_stages=3, enable_fp_fusion=False,
    )
    return da, ds


# One warp processes a pair of tokens. Share the five BF16 gradients
# between the ordered FP32 FMA chain and both K16 MMA accumulations.
_HC_MIX_GRAD_CUDA = r"""
#include <cuda_bf16.h>
using bf = __nv_bfloat16;

// Exchange the two low bits of a register index with two lane bits.
// Each butterfly moves only the pairs on opposite sides of the diagonal.
template<int Stride>
__device__ __forceinline__ void transpose4(unsigned *v, int lane) {
    #pragma unroll
    for (int bit = 1; bit < 4; bit <<= 1) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if ((j & bit) == 0) {
                unsigned x = __shfl_xor_sync(~0u, (lane & bit) ? v[j] : v[j+bit], bit * Stride);
                v[j] = (lane & bit) ? x : v[j];
                v[j+bit] = (lane & bit) ? v[j+bit] : x;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(32, 12) mix_grad4(
    const bf* __restrict__ gh, const bf* __restrict__ gm, const bf* __restrict__ x,
    const bf* __restrict__ alpha, bf* __restrict__ da, bf* __restrict__ ds
) {
    const int lane = threadIdx.x;
    const int token = blockIdx.x * 2 + lane / 16;
    int j = lane / 4 % 4, k = lane % 4;
    int row = token * 4 + j;
    float a[4][5];
    const bf* base = alpha + 20*token;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int i = 0; i < 5; ++i) a[r][i] = __bfloat162float(base[r*5+i]);
    }
    float4 s = {};
    #pragma unroll 4
    for (int col = 0; col < D; col += 32) {
        int off = row*D + col;
        // Each quad reads one stream in contiguous 128-bit vectors.
        // Redistribute the pairs into four consecutive K8 fragments.
        uint4 xv = *reinterpret_cast<const uint4*>(x + off + k*8);
        unsigned *u = reinterpret_cast<unsigned*>(&xv);
        transpose4<1>(u, k);

        // Both products need the same five upstream gradients. Each lane
        // owns two channels for the five-term FMA, with a second view of
        // the same registers transposed into MMA rows for dAlpha.
        int c = col + 2*(lane%16);
        unsigned g[4], h[4];
        unsigned hv = *reinterpret_cast<const unsigned*>(gh + token*D + c);
        float2 v[5];
        v[0] = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&hv));
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            g[i] = *reinterpret_cast<const unsigned*>(gm + (token*4+i)*D + c);
            v[i+1] = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&g[i]));
            h[i] = __shfl_sync(~0u, hv, k+4*i, 16);
        }
        transpose4<4>(g, j);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float2 y = {};
            #pragma unroll
            for (int i = 0; i < 5; ++i) {
                y.x = __fmaf_rn(a[r][i], v[i].x, y.x);
                y.y = __fmaf_rn(a[r][i], v[i].y, y.y);
            }
            *reinterpret_cast<__nv_bfloat162*>(ds+(token*4+r)*D+c) = __float22bfloat162_rn(y);
        }
        #pragma unroll
        for (int b = 0; b < 4; b+=2) {
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(s.x), "+f"(s.y), "+f"(s.z), "+f"(s.w)
                : "r"(g[b]), "r"(h[b]), "r"(g[b+1]), "r"(h[b+1]), "r"(u[b]), "r"(u[b+1]));
        }
    }
    // Keep the two diagonal blocks of the 16x8 product. The first
    // eight rows are dMixed @ X.T, with dH @ X.T in the second eight.
    if (k/2 == token%2) {
        auto out = reinterpret_cast<__nv_bfloat162*>(da + token*20 + k%2*2);
        out[2*(j+1)] = __floats2bfloat162_rn(s.x,s.y);
        if (j == 0) out[0] = __floats2bfloat162_rn(s.z,s.w);
    }
}
"""


def _hc_mix_grad_sm90(m, d, device):
    """Build an optional single-pass kernel for complete pairs of four-stream tokens."""
    if m % 2 or device.index != torch.cuda.current_device():
        return None
    try:
        import cupy as cp
    except ImportError:
        return None
    kernel = cp.RawKernel(
        _HC_MIX_GRAD_CUDA, "mix_grad4", options=("-std=c++17", "--fmad=false", f"-DD={d}"),
    )
    try:
        kernel.compile()
    except cp.cuda.compiler.CompileException:
        return None

    def launch(gh, gm, x, alpha):
        da = x.new_empty((m, 5, 4))
        ds = torch.empty_like(x)
        stream = cp.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream)
        args = tuple(v.data_ptr() for v in (gh, gm, x, alpha, da, ds))
        kernel((m // 2,), (32,), args, stream=stream)
        return da, ds

    return launch


_HC_MIX_GRAD = {}


def _probe_hc_mix_grad(m, d, device):
    """Verify both reductions against native BMM, including the signs of zero."""
    def run():
        gen = torch.Generator(device=device).manual_seed(73)
        g = _wide_bf16((m, 5, d), device, gen)
        x = _wide_bf16((m, 4, d), device, gen)
        a = _wide_bf16((m, 4, 5), device, gen)
        g[:4].zero_()
        x[:4] = -1.
        a[:4] = -1.
        args = (g[:, 0].contiguous(), g[:, 1:].contiguous(), x.view(1, m, 4, d), a)
        da_ref = torch.bmm(g, x.transpose(1, 2))
        ds_ref = torch.bmm(a, g)
        single = _hc_mix_grad_sm90(m, d, device)
        for launch in (single, _hc_mix_grad):
            if launch is not None:
                da, ds = launch(*args)
                if _bits_equal(da, da_ref) and _bits_equal(ds.view_as(x), ds_ref):
                    return launch
        return None
    return _cached_probe(_HC_MIX_GRAD, (m, d, device), run, default=None)


def _hc_dalpha(gh, gm, x):
    b, t, n, d = x.shape
    result = torch.empty((b * t, n + 1, n), device=x.device, dtype=x.dtype)
    _hc_dalpha_kernel[(triton.cdiv(b * t, 3),)](gh, gm, x, result, b * t, d, 128, num_warps=2)
    return result


_HC_DALPHA = {}


def _probe_hc_dalpha(m, n, d, device):
    def run():
        return _probe_bmm_matches(
            (m, n + 1, d), (m, n, d), device, 73,
            lambda g, s: torch.bmm(g, s.transpose(1, 2)),
            lambda g, s: _hc_dalpha(g[:, 0].contiguous(), g[:, 1:].contiguous(), s.view(1, m, n, d)),
        )
    return _cached_probe(_HC_DALPHA, (m, n, d, device), run)


class HcReadMix(torch.autograd.Function):
    """HyperConnection's einsum("btjk,btjd->btkd", alpha.to(bf16), streams) returning (mixed[:,:,0], mixed[:,:,1:])."""

    @staticmethod
    def forward(ctx, streams, alpha):
        b, t, n, d = streams.shape
        m, device = b * t, streams.device
        alpha_bf = alpha.to(torch.bfloat16)

        # For small batches cuBLAS can use a different accumulation order
        # that a random probe does not reliably distinguish. Keep its native
        # BMM in both directions and skip the startup probes for these shapes.
        # A storage offset can also change the native dAlpha reduction order.
        use_simt = (
            m >= 1024 and streams.dtype == torch.bfloat16 and streams.is_contiguous()
            and streams.data_ptr() % 16 == 0 and alpha_bf.is_contiguous()
        )
        simt = use_simt and _probe_hc_fwd_simt(m, n, d, device)
        if simt and n == 4:
            layer_input = streams.new_empty((b, t, d))
            residual = _launch_mix_simt(
                alpha_bf, streams, torch.empty_like(streams),
                m, n + 1, n, d, n * (n + 1), 1, n + 1, h_out=layer_input,
            )
        else:
            if simt:
                mixed = _launch_mix_simt(
                    alpha_bf, streams, streams.new_empty((b, t, n + 1, d)),
                    m, n + 1, n, d, n * (n + 1), 1, n + 1,
                )
            else:
                mixed = torch.bmm(alpha_bf.view(m, n, n + 1).transpose(1, 2), streams.view(m, n, d)).view(b, t, n + 1, d)
            layer_input, residual = mixed[:, :, 0], mixed[:, :, 1:]

        # Pre-warm backward probes during forward while activation memory is low.
        HcReadMix._prepare_backward(ctx, m, n, d, device, use_simt, alpha.dtype)
        ctx.save_for_backward(streams, alpha_bf)
        return layer_input, residual

    @staticmethod
    def backward(ctx, g_h, g_mixed):
        streams, alpha_bf = (t.contiguous() for t in ctx.saved_tensors)
        return HcReadMix._backward(ctx, streams, alpha_bf, g_h, g_mixed)

    @staticmethod
    def _prepare_backward(ctx, m, n, d, device, use_simt, alpha_dtype):
        bwd_simt = use_simt and _probe_hc_bwd_simt(m, n, d, device)
        ctx.joint_bwd = (
            bwd_simt and n == 4 and d % 128 == 0 and m * 5 * d < (1 << 31)
            and all(ctx.needs_input_grad[:2]) and torch.cuda.get_device_capability(device)[0] == 9
            and _probe_hc_mix_grad(m, d, device)
        )
        bwd_trans = False if bwd_simt else _probe_hc_bwd_trans_ok(m, n, d, device)

        ctx.alpha_dtype = alpha_dtype
        ctx.bwd_simt, ctx.bwd_trans = bwd_simt, bwd_trans
        ctx.split_bwd = bool(ctx.joint_bwd) or (
            bwd_simt and n == 4 and m >= 512 and d % 128 == 0 and m * (n + 1) * d < (1 << 31)
            and _probe_hc_dalpha(m, n, d, device)
        )

    @staticmethod
    def _backward(ctx, streams, alpha_bf, g_h, g_mixed):
        b, t, n, d = streams.shape
        m, device = b * t, streams.device
        has_h, has_m = g_h is not None, g_mixed is not None
        if not (has_h or has_m):
            return None, None

        if (ctx.split_bwd and has_h and has_m and g_h.data_ptr() % 16 == 0
                and g_mixed.data_ptr() % 16 == 0 and streams.data_ptr() % 16 == 0):
            gh, gm = g_h.contiguous(), g_mixed.contiguous()
            if ctx.joint_bwd and (
                ctx.joint_bwd is _hc_mix_grad or device.index == torch.cuda.current_device()
            ):
                da, ds = ctx.joint_bwd(gh, gm, streams, alpha_bf)
                return ds, da.view(b, t, n + 1, n).transpose(-1, -2).to(ctx.alpha_dtype)
            d_alpha = d_streams = None
            if ctx.needs_input_grad[1]:
                da = _hc_dalpha(gh, gm, streams)
                d_alpha = da.view(b, t, n + 1, n).transpose(-1, -2).to(ctx.alpha_dtype)
            if ctx.needs_input_grad[0]:
                d_streams = _launch_mix_simt(
                    alpha_bf, gm, torch.empty_like(streams), m, n, n + 1, d, n * (n + 1), n + 1, 1, gh=gh,
                )
            return d_streams, d_alpha

        g_all = torch.empty((m, n + 1, d), device=device, dtype=torch.bfloat16)
        bd = 512 if d >= 512 else 256
        _hc_cat_grad_kernel[(triton.cdiv(m, 4), triton.cdiv(d, bd))](
            g_h.contiguous() if has_h else streams,
            g_mixed.contiguous() if has_m else streams,
            g_all, m, N=n, D=d, ROWS=4, BD=bd, HAS_H=has_h, HAS_M=has_m, num_warps=4,
        )

        d_streams = None
        if ctx.needs_input_grad[0]:
            if ctx.bwd_simt:
                d_streams = _launch_mix_simt(
                    alpha_bf, g_all, torch.empty_like(streams), m, n, n + 1, d, n * (n + 1), n + 1, 1,
                )
            else:
                a_2d = alpha_bf.view(m, n, n + 1)
                if ctx.bwd_trans:
                    d_streams = torch.bmm(g_all.transpose(1, 2), a_2d.transpose(1, 2)).transpose(1, 2).contiguous().view(b, t, n, d)
                else:
                    d_streams = torch.bmm(a_2d, g_all).view(b, t, n, d)

        d_alpha = None
        if ctx.needs_input_grad[1]:
            # Preserve eager einsum's transposed stride so downstream reductions (e.g. alpha_scale.grad) match bit for bit.
            d_alpha = torch.bmm(g_all, streams.view(m, n, d).transpose(1, 2)).view(b, t, n + 1, n).transpose(-1, -2).to(ctx.alpha_dtype)
        return d_streams, d_alpha


# ------------------------------------------------------------------------------
# Fused HyperConnection.write (shared by both mHC and HC)
# ------------------------------------------------------------------------------

@triton.jit
def _hc_write_fwd_kernel(
    RES, OUT, W, Y, M, RES_SM, RES_SN, RES_SD,
    N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
):
    """y[m, j, d] = bf16(res[m, j, d] + bf16(bf16(w[m, j]) * out[m, d]))."""
    # Adjacent programs traverse the width of the same tokens together.
    blocks: tl.constexpr = tl.cdiv(D, BD)
    pid_m = (tl.program_id(0) // blocks).to(tl.int64)
    pid_d = tl.program_id(0) % blocks
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]
    o = tl.load(OUT + rows[:, None] * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
    for j in tl.static_range(N):
        w = _bf(tl.load(W + rows * N + j, mask=live, other=0.).to(tl.float32))
        r = tl.load(RES + rows[:, None] * RES_SM + j * RES_SN + cols[None, :] * RES_SD, mask=mask, other=0.).to(tl.float32)
        tl.store(Y + (rows[:, None] * N + j) * D + cols[None, :], (r + _bf(w[:, None] * o)).to(tl.bfloat16), mask=mask)


@triton.jit
def _finalize_vec4_sum(a0, a1, a2, a3, ROWS: tl.constexpr):
    """ATen single-warp BF16 sum(-1) reduction: ((a0+a1)+a2)+a3, then warp shuffle offsets 1,2,4,8,16."""
    t = ((a0 + a1) + a2) + a3
    t = tl.sum(tl.reshape(t, (ROWS, 16, 2)), axis=2)
    t = tl.sum(tl.reshape(t, (ROWS, 8, 2)), axis=2)
    t = tl.sum(tl.reshape(t, (ROWS, 4, 2)), axis=2)
    t = tl.sum(tl.reshape(t, (ROWS, 2, 2)), axis=2)
    return _bf(tl.sum(t, axis=1))


@triton.jit
def _hc_write_bwd_kernel(G, OUT, W, DOUT, DW, M, N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr,
                         NEED_OUT: tl.constexpr, NEED_W: tl.constexpr):
    """Fused backward of HyperConnection.write for N in (2, 4): exact d_output and exact ATen vec4 d_weights."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M
    ROUNDS: tl.constexpr = (D + 127) // 128

    if NEED_OUT:
        w0 = _bf(tl.load(W + rows * N + 0, mask=live, other=0.).to(tl.float32))
        w1 = _bf(tl.load(W + rows * N + 1, mask=live, other=0.).to(tl.float32))
        if N == 4:
            w2 = _bf(tl.load(W + rows * N + 2, mask=live, other=0.).to(tl.float32))
            w3 = _bf(tl.load(W + rows * N + 3, mask=live, other=0.).to(tl.float32))

    if NEED_W:
        a00 = tl.zeros((ROWS, 32), tl.float32); a01 = tl.zeros((ROWS, 32), tl.float32)
        a02 = tl.zeros((ROWS, 32), tl.float32); a03 = tl.zeros((ROWS, 32), tl.float32)
        a10 = tl.zeros((ROWS, 32), tl.float32); a11 = tl.zeros((ROWS, 32), tl.float32)
        a12 = tl.zeros((ROWS, 32), tl.float32); a13 = tl.zeros((ROWS, 32), tl.float32)
        if N == 4:
            a20 = tl.zeros((ROWS, 32), tl.float32); a21 = tl.zeros((ROWS, 32), tl.float32)
            a22 = tl.zeros((ROWS, 32), tl.float32); a23 = tl.zeros((ROWS, 32), tl.float32)
            a30 = tl.zeros((ROWS, 32), tl.float32); a31 = tl.zeros((ROWS, 32), tl.float32)
            a32 = tl.zeros((ROWS, 32), tl.float32); a33 = tl.zeros((ROWS, 32), tl.float32)

    for c in range(ROUNDS):
        cols = c * 128 + tl.arange(0, 128)
        mask = live[:, None] & (cols < D)[None, :]
        o_off = rows[:, None] * D + cols[None, :]
        if NEED_W:
            o = tl.load(OUT + o_off, mask=mask, other=0.).to(tl.float32)
        g0 = tl.load(G + (rows[:, None] * N + 0) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        g1 = tl.load(G + (rows[:, None] * N + 1) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        if NEED_OUT:
            do = _bf(g0 * w0[:, None]) + _bf(g1 * w1[:, None])
        if NEED_W:
            k0, k1, k2, k3 = _quad(_bf(g0 * o), 32); a00 += k0; a01 += k1; a02 += k2; a03 += k3
            k0, k1, k2, k3 = _quad(_bf(g1 * o), 32); a10 += k0; a11 += k1; a12 += k2; a13 += k3
        if N == 4:
            g2 = tl.load(G + (rows[:, None] * N + 2) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
            g3 = tl.load(G + (rows[:, None] * N + 3) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
            if NEED_OUT:
                do = (do + _bf(g2 * w2[:, None])) + _bf(g3 * w3[:, None])
            if NEED_W:
                k0, k1, k2, k3 = _quad(_bf(g2 * o), 32); a20 += k0; a21 += k1; a22 += k2; a23 += k3
                k0, k1, k2, k3 = _quad(_bf(g3 * o), 32); a30 += k0; a31 += k1; a32 += k2; a33 += k3
        if NEED_OUT:
            # ATen starts its stream reduction at +0. All-negative-zero
            # products must also yield +0 when we sum them directly.
            do = tl.where(do == 0., 0., do)
            tl.store(DOUT + o_off, do.to(tl.bfloat16), mask=mask)

    if NEED_W:
        tl.store(DW + rows * N + 0, _finalize_vec4_sum(a00, a01, a02, a03, ROWS), mask=live)
        tl.store(DW + rows * N + 1, _finalize_vec4_sum(a10, a11, a12, a13, ROWS), mask=live)
        if N == 4:
            tl.store(DW + rows * N + 2, _finalize_vec4_sum(a20, a21, a22, a23, ROWS), mask=live)
            tl.store(DW + rows * N + 3, _finalize_vec4_sum(a30, a31, a32, a33, ROWS), mask=live)


@triton.jit
def _hc_write_bwd_n8_dout(G, W, DOUT, M, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr):
    """Exact ATen ILP-4 sequential sum(dim=2) for N=8 d_output: (((p0+p1)+p2)+p3) where pj = t[j] + t[j+4]."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]
    do = tl.zeros((ROWS, BD), tl.float32)
    for j in tl.static_range(4):
        wa = _bf(tl.load(W + rows * 8 + j, mask=live, other=0.).to(tl.float32))
        wb = _bf(tl.load(W + rows * 8 + (j + 4), mask=live, other=0.).to(tl.float32))
        ga = tl.load(G + (rows[:, None] * 8 + j) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        gb = tl.load(G + (rows[:, None] * 8 + (j + 4)) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        pair = _bf(ga * wa[:, None]) + _bf(gb * wb[:, None])
        do = pair if j == 0 else (do + pair)
    do = tl.where(do == 0., 0., do)
    tl.store(DOUT + rows[:, None] * D + cols[None, :], do.to(tl.bfloat16), mask=mask)


@triton.jit
def _hc_write_bwd_dw_stream(G, OUT, DW, M, N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr):
    """Exact ATen vec4 BF16 sum(-1) per (row_block, stream) for N=8 d_weights."""
    pid = tl.program_id(0).to(tl.int64)
    pid_m, j = pid // N, pid % N
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M
    ROUNDS: tl.constexpr = (D + 127) // 128
    a0 = tl.zeros((ROWS, 32), tl.float32); a1 = tl.zeros((ROWS, 32), tl.float32)
    a2 = tl.zeros((ROWS, 32), tl.float32); a3 = tl.zeros((ROWS, 32), tl.float32)
    for c in range(ROUNDS):
        cols = c * 128 + tl.arange(0, 128)
        mask = live[:, None] & (cols < D)[None, :]
        o = tl.load(OUT + rows[:, None] * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        g = tl.load(G + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        k0, k1, k2, k3 = _quad(_bf(g * o), 32)
        a0 += k0; a1 += k1; a2 += k2; a3 += k3
    tl.store(DW + rows * N + j, _finalize_vec4_sum(a0, a1, a2, a3, ROWS), mask=live)


class HyperWrite(torch.autograd.Function):
    """Fused HyperConnection.write: residual + weights.to(bf16)[..., None] * output[:, :, None]."""

    @staticmethod
    def forward(ctx, residual, output, weights):
        b, t, n, d = residual.shape
        m = b * t
        y = torch.empty((b, t, n, d), device=residual.device, dtype=torch.bfloat16)
        bd = 512 if d >= 512 else 256
        _hc_write_fwd_kernel[(triton.cdiv(m, 2) * triton.cdiv(d, bd),)](
            residual, output, weights, y, m, residual.stride(1), residual.stride(2), residual.stride(3),
            N=n, D=d, ROWS=2, BD=bd, num_warps=4,
        )
        ctx.w_dtype = weights.dtype
        ctx.save_for_backward(output, weights)
        return y

    @staticmethod
    def backward(ctx, g):
        output, weights = (t.contiguous() for t in ctx.saved_tensors)
        g = g.contiguous()
        b, t, n, d = g.shape
        m = b * t
        need_res, need_out, need_w = ctx.needs_input_grad
        d_res = g if need_res else None
        d_out = torch.empty_like(output) if need_out else None
        d_w = torch.empty((b, t, n), device=g.device, dtype=torch.float32) if need_w else None

        if need_out or need_w:
            if n in (2, 4):
                # ATen accumulates four values per lane before the 32-lane
                # reduction. Keep the complete token on one warp to avoid
                # cross-warp exchanges on every 128-channel round.
                _hc_write_bwd_kernel[(m,)](
                    g, output, weights, d_out if need_out else output, d_w if need_w else weights,
                    m, N=n, D=d, ROWS=1, NEED_OUT=need_out, NEED_W=need_w, num_warps=1, enable_fp_fusion=False,
                )
            else:
                if need_out:
                    bd = 512 if d >= 512 else 256
                    _hc_write_bwd_n8_dout[(triton.cdiv(m, 4), triton.cdiv(d, bd))](
                        g, weights, d_out, m, D=d, ROWS=4, BD=bd, num_warps=4, enable_fp_fusion=False,
                    )
                if need_w:
                    _hc_write_bwd_dw_stream[(triton.cdiv(m, 4) * n,)](
                        g, output, d_w, m, N=n, D=d, ROWS=4, num_warps=2, enable_fp_fusion=False,
                    )
        if d_w is not None and ctx.w_dtype != torch.float32:
            d_w = d_w.to(ctx.w_dtype)
        return d_res, d_out, d_w

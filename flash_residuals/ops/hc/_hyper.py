"""Bit-exact fused Triton kernels for Sinkhorn-Knopp, ManifoldHyperConnection and HyperConnection.

All kernels mirror ATen's exact FP32/BF16 rounding points and reduction orders (torch 2.9.1)
without `tl.dot` or GPU-generation assumptions. Where cuBLAS batched-GEMM behavior varies by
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


class NormDualProj(torch.autograd.Function):
    """HyperConnection's norm(streams) followed by @ dynamic_alpha and @ dynamic_beta without saving normed."""

    @staticmethod
    def forward(ctx, x, w_alpha, w_beta):
        n = x.shape[-1]
        m = x.numel() // n
        normed, rstd = _rms_forward(x)
        wa_bf, wb_bf = w_alpha.to(torch.bfloat16), w_beta.to(torch.bfloat16)
        normed_2d = normed.view(m, n)
        out_a = (normed_2d @ wa_bf).float().view(*x.shape[:-1], wa_bf.shape[1])
        out_b = (normed_2d @ wb_bf).float().view(*x.shape[:-1], wb_bf.shape[1])
        del normed, normed_2d
        ctx.wa_dtype, ctx.wb_dtype = w_alpha.dtype, w_beta.dtype
        ctx.save_for_backward(x, rstd, wa_bf, wb_bf)
        return out_a, out_b

    @staticmethod
    def backward(ctx, g_a, g_b):
        x, rstd, wa_bf, wb_bf = (t.contiguous() for t in ctx.saved_tensors)
        n = x.shape[-1]
        m = x.numel() // n
        ga_bf = g_a.contiguous().to(torch.bfloat16).view(m, wa_bf.shape[1]) if g_a is not None else None
        gb_bf = g_b.contiguous().to(torch.bfloat16).view(m, wb_bf.shape[1]) if g_b is not None else None
        d_wa = d_wb = None
        if (ctx.needs_input_grad[1] and ga_bf is not None) or (ctx.needs_input_grad[2] and gb_bf is not None):
            normed = _rms_recompute(x, rstd)
            normed_2d = normed.view(m, n)
            if ctx.needs_input_grad[1] and ga_bf is not None:
                d_wa = (normed_2d.T @ ga_bf).to(ctx.wa_dtype)
            if ctx.needs_input_grad[2] and gb_bf is not None:
                d_wb = (normed_2d.T @ gb_bf).to(ctx.wb_dtype)
            del normed, normed_2d
        dx = None
        if ctx.needs_input_grad[0] and (ga_bf is not None or gb_bf is not None):
            if ga_bf is not None and gb_bf is not None:
                d_normed = (gb_bf @ wb_bf.T) + (ga_bf @ wa_bf.T)
            else:
                d_normed = (ga_bf @ wa_bf.T) if ga_bf is not None else (gb_bf @ wb_bf.T)
            dx = _rms_backward(d_normed, x, rstd)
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
    exp = torch.randint(-8, 9, shape, device=device, dtype=torch.int8, generator=gen)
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


def _launch_mix_simt(a, b, out, m, r, k, d, a_sm, a_sr, a_sk):
    bd = 512 if d >= 512 else 256
    _hc_mix_simt_kernel[(triton.cdiv(m, 4), triton.cdiv(d, bd))](
        a, b, out, m, R=r, K=k, D=d, A_SM=a_sm, A_SR=a_sr, A_SK=a_sk,
        ROWS=4, BD=bd, num_warps=4, enable_fp_fusion=False,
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
                        A_SM, A_SR, A_SK, ROWS: tl.constexpr, BD: tl.constexpr):
    """Exact FP32 FMA batched matmul OUT[m, r, d] = sum_k A[m, r, k] * B[m, k, d] from +0.0.

    K in (4, 5) caches B across all R outputs in registers; other K loop directly.
    """
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]
    if R > 1 and (K == 4 or K == 5):
        b0 = tl.load(B + (rows[:, None] * K + 0) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        b1 = tl.load(B + (rows[:, None] * K + 1) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        b2 = tl.load(B + (rows[:, None] * K + 2) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        b3 = tl.load(B + (rows[:, None] * K + 3) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        if K == 5:
            b4 = tl.load(B + (rows[:, None] * 5 + 4) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        for r in tl.static_range(R):
            acc = tl.zeros((ROWS, BD), tl.float32)
            acc = _fma_load(A, rows, live, r, 0, A_SM, A_SR, A_SK, b0, acc, ROWS, BD)
            acc = _fma_load(A, rows, live, r, 1, A_SM, A_SR, A_SK, b1, acc, ROWS, BD)
            acc = _fma_load(A, rows, live, r, 2, A_SM, A_SR, A_SK, b2, acc, ROWS, BD)
            acc = _fma_load(A, rows, live, r, 3, A_SM, A_SR, A_SK, b3, acc, ROWS, BD)
            if K == 5:
                acc = _fma_load(A, rows, live, r, 4, A_SM, A_SR, A_SK, b4, acc, ROWS, BD)
            tl.store(OUT + (rows[:, None] * R + r) * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)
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


class HcReadMix(torch.autograd.Function):
    """HyperConnection's einsum("btjk,btjd->btkd", alpha.to(bf16), streams) returning (mixed[:,:,0], mixed[:,:,1:])."""

    @staticmethod
    def forward(ctx, streams, alpha):
        b, t, n, d = streams.shape
        m, device = b * t, streams.device
        alpha_bf = alpha.to(torch.bfloat16)

        if _probe_hc_fwd_simt(m, n, d, device):
            mixed = _launch_mix_simt(
                alpha_bf, streams, torch.empty((b, t, n + 1, d), device=device, dtype=torch.bfloat16),
                m, n + 1, n, d, n * (n + 1), 1, n + 1,
            )
        else:
            mixed = torch.bmm(alpha_bf.view(m, n, n + 1).transpose(1, 2), streams.view(m, n, d)).view(b, t, n + 1, d)

        # Pre-warm backward probes during forward while activation memory is low.
        bwd_simt = _probe_hc_bwd_simt(m, n, d, device)
        bwd_trans = False if bwd_simt else _probe_hc_bwd_trans_ok(m, n, d, device)

        ctx.alpha_dtype = alpha.dtype
        ctx.bwd_simt, ctx.bwd_trans = bwd_simt, bwd_trans
        ctx.save_for_backward(streams, alpha_bf)
        return mixed[:, :, 0], mixed[:, :, 1:]

    @staticmethod
    def backward(ctx, g_h, g_mixed):
        streams, alpha_bf = (t.contiguous() for t in ctx.saved_tensors)
        b, t, n, d = streams.shape
        m, device = b * t, streams.device
        has_h, has_m = g_h is not None, g_mixed is not None
        if not (has_h or has_m):
            return None, None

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
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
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
        _hc_write_fwd_kernel[(triton.cdiv(m, 4), triton.cdiv(d, bd))](
            residual, output, weights, y, m, residual.stride(1), residual.stride(2), residual.stride(3),
            N=n, D=d, ROWS=4, BD=bd, num_warps=4,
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
                _hc_write_bwd_kernel[(triton.cdiv(m, 2),)](
                    g, output, weights, d_out if need_out else output, d_w if need_w else weights,
                    m, N=n, D=d, ROWS=2, NEED_OUT=need_out, NEED_W=need_w, num_warps=4, enable_fp_fusion=False,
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

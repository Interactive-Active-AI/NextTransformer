"""Bit-exact fused Triton kernels for Sinkhorn-Knopp, ManifoldHyperConnection and HyperConnection.

All kernels mirror ATen's exact FP32/BF16 rounding points and reduction orders (torch 2.9.1)
without `tl.dot` or GPU-generation assumptions. Where cuBLAS batched-GEMM behavior varies by
shape or GPU (e.g. K=1 TensorCore subnormal/zero canonicalization or transposed-BMM equivalence),
a deterministic per-(shape, device) runtime probe verifies exact bit-identity before enabling the
fast path and falls back cleanly otherwise.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from nexttransformer.runtime.speedups.kernels import _bf, _quad, _mul_rz, _rms_fwd, _rms_bwd, _shape


@triton.jit
def _div_rn(a, b):
    """IEEE FP32 round-to-nearest division without FTZ, matching ATen CUDA division on subnormals."""
    return tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


# ------------------------------------------------------------------------------
# Exact ATen FP32 small-axis reductions for N in (2, 4, 8)
# ------------------------------------------------------------------------------

@triton.jit
def _sk_sum_col(x, ROWS: tl.constexpr, N: tl.constexpr):
    """ATen FP32 sum(dim=-2) on [ROWS, N, N] -> [ROWS, 1, N].

    Non-contiguous stride-N reduction: sequential ((e0+e1)+e2)+e3 for N=4,
    ILP-4 sequential (((e0+e4)+(e1+e5))+(e2+e6))+(e3+e7) for N=8.
    """
    if N == 2:
        return tl.sum(x, axis=1, keep_dims=True)
    elif N == 4:
        t = tl.reshape(tl.trans(x, (0, 2, 1)), (ROWS, 4, 2, 2))
        even, odd = tl.split(t)
        k0, k2 = tl.split(even)
        k1, k3 = tl.split(odd)
        return tl.reshape(((k0 + k1) + k2) + k3, (ROWS, 1, 4))
    else:
        # N == 8: pairs (0+4, 1+5, 2+6, 3+7), then sequential across the four pairs.
        t = tl.reshape(tl.trans(x, (0, 2, 1)), (ROWS, 8, 2, 4))
        g = tl.sum(t, axis=2)  # [ROWS, 8, 4]
        even, odd = tl.split(tl.reshape(g, (ROWS, 8, 2, 2)))
        k0, k2 = tl.split(even)
        k1, k3 = tl.split(odd)
        return tl.reshape(((k0 + k1) + k2) + k3, (ROWS, 1, 8))


@triton.jit
def _sk_sum_row(x, ROWS: tl.constexpr, N: tl.constexpr):
    """ATen FP32 sum(dim=-1) on [ROWS, N, N] -> [ROWS, N, 1]: pairwise tree for N in (2, 4, 8)."""
    if N == 2:
        return tl.sum(x, axis=2, keep_dims=True)
    elif N == 4:
        p = tl.sum(tl.reshape(x, (ROWS, 4, 2, 2)), axis=3)
        return tl.reshape(tl.sum(p, axis=2), (ROWS, 4, 1))
    else:
        p1 = tl.sum(tl.reshape(x, (ROWS, 8, 4, 2)), axis=3)
        p2 = tl.sum(tl.reshape(p1, (ROWS, 8, 2, 2)), axis=3)
        return tl.reshape(tl.sum(p2, axis=2), (ROWS, 8, 1))


@triton.jit
def _sk_iter_fwd(a, ROWS: tl.constexpr, N: tl.constexpr):
    """One log-domain Sinkhorn iteration: column normalize (dim=-2) then row normalize (dim=-1)."""
    # Column normalize (dim=-2)
    c = a - tl.max(a, axis=1, keep_dims=True)
    ec = libdevice.exp(c)
    sc = _sk_sum_col(ec, ROWS, N)
    a = c - libdevice.log(sc)
    # Row normalize (dim=-1)
    r = a - tl.max(a, axis=2, keep_dims=True)
    er = libdevice.exp(r)
    sr = _sk_sum_row(er, ROWS, N)
    a = r - libdevice.log(sr)
    return a, ec, sc, er, sr


@triton.jit
def _sk_iter_bwd(a_in, da, ROWS: tl.constexpr, N: tl.constexpr):
    """Exact backward of one log-domain Sinkhorn iteration, recomputing forward intermediates in registers."""
    _, ec, sc, er, sr = _sk_iter_fwd(a_in, ROWS, N)
    # Row normalize backward (dim=-1)
    s_row = _sk_sum_row(-da, ROWS, N)
    da = da + _div_rn(s_row, sr) * er
    # Column normalize backward (dim=-2)
    s_col = _sk_sum_col(-da, ROWS, N)
    da = da + _div_rn(s_col, sc) * ec
    return da


@triton.jit
def _sinkhorn_fwd_kernel(X, Y, M, ITERS, N: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    idx_i = tl.arange(0, N)
    idx_j = tl.arange(0, N)
    off = rows[:, None, None] * (N * N) + idx_i[None, :, None] * N + idx_j[None, None, :]
    mask = live[:, None, None]
    a = tl.load(X + off, mask=mask, other=0.)
    for it in range(ITERS):
        a, _ec, _sc, _er, _sr = _sk_iter_fwd(a, ROWS, N)
    tl.store(Y + off, libdevice.exp(a), mask=mask)


@triton.jit
def _sinkhorn_bwd_kernel(X, G, OUT, DX, SCRATCH, M, ITERS, N: tl.constexpr, ROWS: tl.constexpr):
    """Recompute forward trajectory into temporary L2-resident scratch, then run exact reverse pass."""
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    idx_i = tl.arange(0, N)
    idx_j = tl.arange(0, N)
    elem = rows[:, None, None] * (N * N) + idx_i[None, :, None] * N + idx_j[None, None, :]
    mask = live[:, None, None]
    stride_it = M.to(tl.int64) * (N * N)

    a = tl.load(X + elem, mask=mask, other=0.)
    for it in range(ITERS):
        tl.store(SCRATCH + it * stride_it + elem, a, mask=mask)
        a, _ec, _sc, _er, _sr = _sk_iter_fwd(a, ROWS, N)

    g = tl.load(G + elem, mask=mask, other=0.)
    out = tl.load(OUT + elem, mask=mask, other=0.)
    da = g * out
    for rev in range(ITERS):
        it = ITERS - 1 - rev
        a_in = tl.load(SCRATCH + it * stride_it + elem, mask=mask, other=0.)
        da = _sk_iter_bwd(a_in, da, ROWS, N)
    tl.store(DX + elem, da, mask=mask)


def _sk_launch_cfg(n):
    if n == 2:
        return 64, 2
    if n == 4:
        return 32, 4
    return 8, 4


class SinkhornKnopp(torch.autograd.Function):
    """Fused log-domain Sinkhorn-Knopp for FP32 CUDA [..., N, N] with N in (2, 4, 8)."""

    @staticmethod
    def forward(ctx, logits, iterations):
        n = logits.shape[-1]
        m = logits.numel() // (n * n)
        rows, warps = _sk_launch_cfg(n)
        out = torch.empty_like(logits)
        _sinkhorn_fwd_kernel[(triton.cdiv(m, rows),)](
            logits, out, m, iterations, N=n, ROWS=rows, num_warps=warps, enable_fp_fusion=False
        )
        ctx.iterations = iterations
        ctx.save_for_backward(logits, out)
        return out

    @staticmethod
    def backward(ctx, g):
        logits, out = ctx.saved_tensors
        logits = logits.contiguous()
        out = out.contiguous()
        g = g.contiguous()
        n = logits.shape[-1]
        m = logits.numel() // (n * n)
        rows, warps = _sk_launch_cfg(n)
        dx = torch.empty_like(logits)
        scratch = torch.empty((ctx.iterations, m, n, n), device=logits.device, dtype=torch.float32)
        _sinkhorn_bwd_kernel[(triton.cdiv(m, rows),)](
            logits, g, out, dx, scratch, m, ctx.iterations, N=n, ROWS=rows, num_warps=warps, enable_fp_fusion=False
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

    g0 = tl.load(GATES + 0)
    g1 = tl.load(GATES + 1)
    g2 = tl.load(GATES + 2)

    idx_n = tl.arange(0, N)
    mask_n = live[:, None]

    ones_n = tl.full((ROWS, N), 1., tl.float32)
    # pre: logits[:, :N]
    lp = tl.load(LOGITS + rows[:, None] * C + idx_n[None, :], mask=mask_n, other=0.)
    bp = tl.load(BIAS + idx_n)
    up = g0 * lp + bp[None, :]
    pre = _div_rn(ones_n, 1. + libdevice.exp(-up))
    tl.store(PRE + rows[:, None] * N + idx_n[None, :], pre, mask=mask_n)

    # post: logits[:, N:2N]
    lpo = tl.load(LOGITS + rows[:, None] * C + (N + idx_n)[None, :], mask=mask_n, other=0.)
    bpo = tl.load(BIAS + N + idx_n)
    upo = g1 * lpo + bpo[None, :]
    post = 2. * _div_rn(ones_n, 1. + libdevice.exp(-upo))
    tl.store(POST + rows[:, None] * N + idx_n[None, :], post, mask=mask_n)

    # res: logits[:, 2N:2N+N*N]
    idx_i = tl.arange(0, N)
    idx_j = tl.arange(0, N)
    flat_ij = idx_i[:, None] * N + idx_j[None, :]
    mask_nn = live[:, None, None]
    lr = tl.load(LOGITS + rows[:, None, None] * C + (2 * N + flat_ij)[None, :, :], mask=mask_nn, other=0.)
    br = tl.load(BIAS + 2 * N + flat_ij)
    a = g2 * lr + br[None, :, :]
    for it in range(ITERS):
        a, _ec, _sc, _er, _sr = _sk_iter_fwd(a, ROWS, N)
    tl.store(RES + rows[:, None, None] * (N * N) + flat_ij[None, :, :], libdevice.exp(a), mask=mask_nn)


@triton.jit
def _mhc_gating_sk_bwd(
    LOGITS, BIAS, GATES, PRE, POST, RES,
    GPRE, GPOST, GRES,
    DLOGITS, DUPRE, DUPOST, DURES, PG0, PG1, PG2, SCRATCH,
    M, ITERS, N: tl.constexpr, ROWS: tl.constexpr,
    HAS_PRE: tl.constexpr, HAS_POST: tl.constexpr, HAS_RES: tl.constexpr,
):
    C: tl.constexpr = 2 * N + N * N
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M

    g0 = tl.load(GATES + 0)
    g1 = tl.load(GATES + 1)
    g2 = tl.load(GATES + 2)

    idx_n = tl.arange(0, N)
    mask_n = live[:, None]
    off_n = rows[:, None] * N + idx_n[None, :]

    # pre backward
    lp = tl.load(LOGITS + rows[:, None] * C + idx_n[None, :], mask=mask_n, other=0.)
    if HAS_PRE:
        pre = tl.load(PRE + off_n, mask=mask_n, other=0.)
        gp = tl.load(GPRE + off_n, mask=mask_n, other=0.)
        dup = (gp * (1. - pre)) * pre
    else:
        dup = tl.zeros((ROWS, N), tl.float32)
    tl.store(DUPRE + off_n, dup, mask=mask_n)
    tl.store(PG0 + off_n, dup * lp, mask=mask_n)
    tl.store(DLOGITS + rows[:, None] * C + idx_n[None, :], dup * g0, mask=mask_n)

    # post backward
    lpo = tl.load(LOGITS + rows[:, None] * C + (N + idx_n)[None, :], mask=mask_n, other=0.)
    if HAS_POST:
        post = tl.load(POST + off_n, mask=mask_n, other=0.)
        gpo = tl.load(GPOST + off_n, mask=mask_n, other=0.)
        ypo = post * 0.5
        dupo = ((gpo * 2.) * (1. - ypo)) * ypo
    else:
        dupo = tl.zeros((ROWS, N), tl.float32)
    tl.store(DUPOST + off_n, dupo, mask=mask_n)
    tl.store(PG1 + off_n, dupo * lpo, mask=mask_n)
    tl.store(DLOGITS + rows[:, None] * C + (N + idx_n)[None, :], dupo * g1, mask=mask_n)

    # res backward
    idx_i = tl.arange(0, N)
    idx_j = tl.arange(0, N)
    flat_ij = idx_i[:, None] * N + idx_j[None, :]
    mask_nn = live[:, None, None]
    elem_nn = rows[:, None, None] * (N * N) + flat_ij[None, :, :]
    lr = tl.load(LOGITS + rows[:, None, None] * C + (2 * N + flat_ij)[None, :, :], mask=mask_nn, other=0.)
    if HAS_RES:
        br = tl.load(BIAS + 2 * N + flat_ij)
        a = g2 * lr + br[None, :, :]
        stride_it = M.to(tl.int64) * (N * N)
        for it in range(ITERS):
            tl.store(SCRATCH + it * stride_it + elem_nn, a, mask=mask_nn)
            a, _ec, _sc, _er, _sr = _sk_iter_fwd(a, ROWS, N)
        gr = tl.load(GRES + elem_nn, mask=mask_nn, other=0.)
        res = tl.load(RES + elem_nn, mask=mask_nn, other=0.)
        da = gr * res
        for rev in range(ITERS):
            it = ITERS - 1 - rev
            a_in = tl.load(SCRATCH + it * stride_it + elem_nn, mask=mask_nn, other=0.)
            da = _sk_iter_bwd(a_in, da, ROWS, N)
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
        ctx.n = n
        ctx.iterations = iterations
        ctx.save_for_backward(logits, bias, gates, pre, post, res)
        return pre, post, res

    @staticmethod
    def backward(ctx, g_pre, g_post, g_res):
        logits, bias, gates, pre, post, res = ctx.saved_tensors
        logits = logits.contiguous()
        bias = bias.contiguous()
        gates = gates.contiguous()
        pre = pre.contiguous()
        post = post.contiguous()
        res = res.contiguous()
        b, t, _ = logits.shape
        m = b * t
        n = ctx.n
        rows, warps = _sk_launch_cfg(n)
        has_pre = g_pre is not None
        has_post = g_post is not None
        has_res = g_res is not None
        gp = g_pre.contiguous() if has_pre else pre
        gpo = g_post.contiguous() if has_post else post
        gr = g_res.contiguous() if has_res else res

        d_logits = torch.empty_like(logits)
        du_pre = torch.empty((m, n), device=logits.device, dtype=torch.float32)
        du_post = torch.empty((m, n), device=logits.device, dtype=torch.float32)
        du_res = torch.empty((m, n * n), device=logits.device, dtype=torch.float32)
        pg0 = torch.empty((m, n), device=logits.device, dtype=torch.float32)
        pg1 = torch.empty((m, n), device=logits.device, dtype=torch.float32)
        pg2 = torch.empty((m, n * n), device=logits.device, dtype=torch.float32)
        scratch = (torch.empty((ctx.iterations, m, n, n), device=logits.device, dtype=torch.float32)
                   if has_res else res)
        _mhc_gating_sk_bwd[(triton.cdiv(m, rows),)](
            logits, bias, gates, pre, post, res, gp, gpo, gr,
            d_logits, du_pre, du_post, du_res, pg0, pg1, pg2, scratch,
            m, ctx.iterations, N=n, ROWS=rows,
            HAS_PRE=has_pre, HAS_POST=has_post, HAS_RES=has_res,
            num_warps=warps, enable_fp_fusion=False,
        )
        d_bias = (torch.cat((du_pre.sum(0), du_post.sum(0), du_res.sum(0)), 0)
                  if ctx.needs_input_grad[1] else None)
        d_gates = (torch.stack((pg0.sum(), pg1.sum(), pg2.sum()))
                   if ctx.needs_input_grad[2] else None)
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


class NormProj(torch.autograd.Function):
    """coefficient_precision(norm(x) @ proj.to(bf16)), recomputing norm(x) in backward to save memory."""

    @staticmethod
    def forward(ctx, x, proj):
        n = x.shape[-1]
        m = x.numel() // n
        lanes, rounds = _shape(n)
        rows = 16 if n <= 128 else 2
        flat = torch.empty_like(x)
        rstd = torch.empty(m, device=x.device, dtype=torch.float32)
        _rms_fwd[(triton.cdiv(m, rows),)](
            x, flat, rstd, m, torch.finfo(torch.float32).eps,
            N=n, L=lanes, ROUNDS=rounds, ROWS=rows, num_warps=4,
        )
        proj_bf = proj.to(torch.bfloat16)
        out = (flat.view(m, n) @ proj_bf).float().view(*x.shape[:-1], proj.shape[1])
        del flat
        ctx.proj_dtype = proj.dtype
        ctx.save_for_backward(x, rstd, proj_bf)
        return out

    @staticmethod
    def backward(ctx, g):
        x, rstd, proj_bf = ctx.saved_tensors
        x = x.contiguous()
        rstd = rstd.contiguous()
        proj_bf = proj_bf.contiguous()
        n = x.shape[-1]
        m = x.numel() // n
        out_dim = proj_bf.shape[1]
        g_bf = g.contiguous().to(torch.bfloat16).view(m, out_dim)

        d_proj = None
        if ctx.needs_input_grad[1]:
            flat = torch.empty_like(x)
            bd = 512 if n >= 512 else 256
            _rms_scale_bf16[(triton.cdiv(m, 4), triton.cdiv(n, bd))](
                x, rstd, flat, m, N=n, BD=bd, ROWS=4, num_warps=4,
            )
            d_proj = (flat.view(m, n).T @ g_bf).to(ctx.proj_dtype)
            del flat

        dx = None
        if ctx.needs_input_grad[0]:
            d_flat = g_bf @ proj_bf.T
            lanes, rounds = _shape(n)
            rows = 16 if n <= 128 else 2
            dx = torch.empty_like(x)
            _rms_bwd[(triton.cdiv(m, rows),)](
                d_flat, x, rstd, dx, m, N=n, L=lanes, ROUNDS=rounds, ROWS=rows, num_warps=4,
            )
        return dx, d_proj


class NormDualProj(torch.autograd.Function):
    """HyperConnection's norm(streams) followed by @ dynamic_alpha and @ dynamic_beta without saving normed."""

    @staticmethod
    def forward(ctx, x, w_alpha, w_beta):
        n = x.shape[-1]
        m = x.numel() // n
        lanes, rounds = _shape(n)
        rows = 16 if n <= 128 else 2
        normed = torch.empty_like(x)
        rstd = torch.empty(m, device=x.device, dtype=torch.float32)
        _rms_fwd[(triton.cdiv(m, rows),)](
            x, normed, rstd, m, torch.finfo(torch.float32).eps,
            N=n, L=lanes, ROUNDS=rounds, ROWS=rows, num_warps=4,
        )
        wa_bf = w_alpha.to(torch.bfloat16)
        wb_bf = w_beta.to(torch.bfloat16)
        normed_2d = normed.view(m, n)
        out_a = (normed_2d @ wa_bf).float().view(*x.shape[:-1], wa_bf.shape[1])
        out_b = (normed_2d @ wb_bf).float().view(*x.shape[:-1], wb_bf.shape[1])
        del normed, normed_2d
        ctx.wa_dtype = w_alpha.dtype
        ctx.wb_dtype = w_beta.dtype
        ctx.save_for_backward(x, rstd, wa_bf, wb_bf)
        return out_a, out_b

    @staticmethod
    def backward(ctx, g_a, g_b):
        x, rstd, wa_bf, wb_bf = ctx.saved_tensors
        x = x.contiguous()
        rstd = rstd.contiguous()
        wa_bf = wa_bf.contiguous()
        wb_bf = wb_bf.contiguous()
        n = x.shape[-1]
        m = x.numel() // n
        ga_bf = g_a.contiguous().to(torch.bfloat16).view(m, wa_bf.shape[1]) if g_a is not None else None
        gb_bf = g_b.contiguous().to(torch.bfloat16).view(m, wb_bf.shape[1]) if g_b is not None else None

        d_wa = d_wb = None
        if (ctx.needs_input_grad[1] and ga_bf is not None) or (ctx.needs_input_grad[2] and gb_bf is not None):
            normed = torch.empty_like(x)
            bd = 512 if n >= 512 else 256
            _rms_scale_bf16[(triton.cdiv(m, 4), triton.cdiv(n, bd))](
                x, rstd, normed, m, N=n, BD=bd, ROWS=4, num_warps=4,
            )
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
            elif ga_bf is not None:
                d_normed = ga_bf @ wa_bf.T
            else:
                d_normed = gb_bf @ wb_bf.T
            lanes, rounds = _shape(n)
            rows = 16 if n <= 128 else 2
            dx = torch.empty_like(x)
            _rms_bwd[(triton.cdiv(m, rows),)](
                d_normed, x, rstd, dx, m, N=n, L=lanes, ROUNDS=rounds, ROWS=rows, num_warps=4,
            )
        return dx, d_wa, d_wb


# ------------------------------------------------------------------------------
# Runtime probes for cuBLAS BMM exactness (deterministic, zero global RNG touch)
# ------------------------------------------------------------------------------

_PRE_FWD_SEQ = {}
_K1_CANON0 = {}
_RES_TRANS_OK = {}
_HC_FWD_SIMT = {}
_HC_BWD_SIMT = {}
_HC_BWD_TRANS_OK = {}


def _probe_pre_fwd_seq(m, n, d, device):
    """Probe whether cuBLAS bmm([m, 1, n], [m, n, d]) matches FP32 sequential FMA from +0.0 bit for bit."""
    key = (m, n, d, device)
    res = _PRE_FWD_SEQ.get(key)
    if res is not None:
        return res
    gen = torch.Generator(device=device).manual_seed(17)
    p = (torch.randn((m, 1, n), device=device, generator=gen)
         * torch.exp2(torch.randint(-8, 9, (m, 1, n), device=device, generator=gen).float())).bfloat16()
    s = (torch.randn((m, n, d), device=device, generator=gen)
         * torch.exp2(torch.randint(-8, 9, (m, n, d), device=device, generator=gen).float())).bfloat16()
    ref = torch.bmm(p, s).squeeze(1)
    cand = torch.empty_like(ref)
    bd = 512 if d >= 512 else 256
    _mhc_pre_fwd_kernel[(triton.cdiv(m, 4), triton.cdiv(d, bd))](
        p, s, cand, m, N=n, D=d, ROWS=4, BD=bd, num_warps=4, enable_fp_fusion=False,
    )
    ok = torch.equal(ref.view(torch.int16), cand.view(torch.int16))
    del ref, cand, p, s
    if ok:
        pz = torch.zeros((m, 1, n), device=device, dtype=torch.bfloat16)
        sz = torch.full((m, n, d), -1., device=device, dtype=torch.bfloat16)
        z_ref = torch.bmm(pz, sz).squeeze(1)
        z_cand = torch.empty_like(z_ref)
        _mhc_pre_fwd_kernel[(triton.cdiv(m, 4), triton.cdiv(d, bd))](
            pz, sz, z_cand, m, N=n, D=d, ROWS=4, BD=bd, num_warps=4, enable_fp_fusion=False,
        )
        ok = torch.equal(z_ref.view(torch.int16), z_cand.view(torch.int16))
        del pz, sz, z_ref, z_cand
    _PRE_FWD_SEQ[key] = ok
    return ok


def _probe_k1_canon0(m, n, d, device):
    """Probe whether cuBLAS K=1 bmm([m, n, 1], [m, 1, d]) canonicalizes -0.0 to +0.0 (TensorCore vs SIMT)."""
    key = (m, n, d, device)
    res = _K1_CANON0.get(key)
    if res is None:
        a = torch.zeros((m, n, 1), device=device, dtype=torch.bfloat16)
        b = torch.full((m, 1, d), -1., device=device, dtype=torch.bfloat16)
        res = int(torch.bmm(a, b)[0, 0, 0].view(torch.int16).item()) == 0
        _K1_CANON0[key] = res
    return res


def _probe_res_trans_ok(m, n, d, device):
    """Probe whether transposed BMM matches bmm([m,n,n], [m,n,d]) and bmm([m,n,n]^T, [m,n,d]) bit for bit."""
    key = (m, n, d, device)
    res = _RES_TRANS_OK.get(key)
    if res is not None:
        return res
    if m < 1024 or d < 256:
        _RES_TRANS_OK[key] = False
        return False
    gen = torch.Generator(device=device).manual_seed(31)
    # Test on a slice of size min(m, 512) repeated to m? No, cuBLAS dispatches on exact m!
    # Allocate wide-range test at actual m (runs once per shape per process).
    a = (torch.randn((m, n, n), device=device, generator=gen)
         * torch.exp2(torch.randint(-8, 9, (m, n, n), device=device, generator=gen).float())).bfloat16()
    b = (torch.randn((m, n, d), device=device, generator=gen)
         * torch.exp2(torch.randint(-8, 9, (m, n, d), device=device, generator=gen).float())).bfloat16()
    r1 = torch.bmm(a, b)
    t1 = torch.bmm(b.transpose(1, 2), a.transpose(1, 2)).transpose(1, 2).contiguous()
    ok1 = torch.equal(r1.view(torch.int16), t1.view(torch.int16))
    del r1, t1
    if not ok1:
        _RES_TRANS_OK[key] = False
        return False
    r2 = torch.bmm(a.transpose(1, 2), b)
    t2 = torch.bmm(b.transpose(1, 2), a).transpose(1, 2).contiguous()
    ok2 = torch.equal(r2.view(torch.int16), t2.view(torch.int16))
    del r2, t2, a, b
    _RES_TRANS_OK[key] = ok2
    return ok2


def _probe_hc_fwd_simt(m, n, d, device):
    """Probe whether cuBLAS bmm(alpha[m,n,n+1].T, streams[m,n,d]) matches FP32 FMA from +0.0 bit for bit."""
    key = (m, n, d, device)
    res = _HC_FWD_SIMT.get(key)
    if res is not None:
        return res
    gen = torch.Generator(device=device).manual_seed(53)
    a = (torch.randn((m, n, n + 1), device=device, generator=gen)
         * torch.exp2(torch.randint(-8, 9, (m, n, n + 1), device=device, generator=gen).float())).bfloat16()
    s = (torch.randn((m, n, d), device=device, generator=gen)
         * torch.exp2(torch.randint(-8, 9, (m, n, d), device=device, generator=gen).float())).bfloat16()
    ref = torch.bmm(a.transpose(1, 2), s)
    cand = torch.empty_like(ref)
    bd = 512 if d >= 512 else 256
    _hc_mix_simt_kernel[(triton.cdiv(m, 4), triton.cdiv(d, bd))](
        a, s, cand, m, R=n + 1, K=n, D=d, A_SM=n * (n + 1), A_SR=1, A_SK=n + 1,
        ROWS=4, BD=bd, num_warps=4, enable_fp_fusion=False,
    )
    ok = torch.equal(ref.view(torch.int16), cand.view(torch.int16))
    del ref, cand, a, s
    if ok:
        az = torch.zeros((m, n, n + 1), device=device, dtype=torch.bfloat16)
        sz = torch.full((m, n, d), -1., device=device, dtype=torch.bfloat16)
        z_ref = torch.bmm(az.transpose(1, 2), sz)
        z_cand = torch.empty_like(z_ref)
        _hc_mix_simt_kernel[(triton.cdiv(m, 4), triton.cdiv(d, bd))](
            az, sz, z_cand, m, R=n + 1, K=n, D=d, A_SM=n * (n + 1), A_SR=1, A_SK=n + 1,
            ROWS=4, BD=bd, num_warps=4, enable_fp_fusion=False,
        )
        ok = torch.equal(z_ref.view(torch.int16), z_cand.view(torch.int16))
        del az, sz, z_ref, z_cand
    _HC_FWD_SIMT[key] = ok
    return ok


def _probe_hc_bwd_simt(m, n, d, device):
    """Probe whether cuBLAS bmm(alpha[m,n,n+1], g_all[m,n+1,d]) matches FP32 FMA from +0.0 bit for bit."""
    key = (m, n, d, device)
    res = _HC_BWD_SIMT.get(key)
    if res is not None:
        return res
    gen = torch.Generator(device=device).manual_seed(59)
    a = (torch.randn((m, n, n + 1), device=device, generator=gen)
         * torch.exp2(torch.randint(-8, 9, (m, n, n + 1), device=device, generator=gen).float())).bfloat16()
    g = (torch.randn((m, n + 1, d), device=device, generator=gen)
         * torch.exp2(torch.randint(-8, 9, (m, n + 1, d), device=device, generator=gen).float())).bfloat16()
    ref = torch.bmm(a, g)
    cand = torch.empty_like(ref)
    bd = 512 if d >= 512 else 256
    _hc_mix_simt_kernel[(triton.cdiv(m, 4), triton.cdiv(d, bd))](
        a, g, cand, m, R=n, K=n + 1, D=d, A_SM=n * (n + 1), A_SR=n + 1, A_SK=1,
        ROWS=4, BD=bd, num_warps=4, enable_fp_fusion=False,
    )
    ok = torch.equal(ref.view(torch.int16), cand.view(torch.int16))
    del ref, cand, a, g
    if ok:
        az = torch.zeros((m, n, n + 1), device=device, dtype=torch.bfloat16)
        gz = torch.full((m, n + 1, d), -1., device=device, dtype=torch.bfloat16)
        z_ref = torch.bmm(az, gz)
        z_cand = torch.empty_like(z_ref)
        _hc_mix_simt_kernel[(triton.cdiv(m, 4), triton.cdiv(d, bd))](
            az, gz, z_cand, m, R=n, K=n + 1, D=d, A_SM=n * (n + 1), A_SR=n + 1, A_SK=1,
            ROWS=4, BD=bd, num_warps=4, enable_fp_fusion=False,
        )
        ok = torch.equal(z_ref.view(torch.int16), z_cand.view(torch.int16))
        del az, gz, z_ref, z_cand
    _HC_BWD_SIMT[key] = ok
    return ok


def _probe_hc_bwd_trans_ok(m, n, d, device):
    """Probe whether transposed BMM matches bmm([m, n, n+1], [m, n+1, d]) bit for bit."""
    key = (m, n, d, device)
    res = _HC_BWD_TRANS_OK.get(key)
    if res is not None:
        return res
    if m < 1024 or d < 256:
        _HC_BWD_TRANS_OK[key] = False
        return False
    gen = torch.Generator(device=device).manual_seed(43)
    a = (torch.randn((m, n, n + 1), device=device, generator=gen)
         * torch.exp2(torch.randint(-8, 9, (m, n, n + 1), device=device, generator=gen).float())).bfloat16()
    b = (torch.randn((m, n + 1, d), device=device, generator=gen)
         * torch.exp2(torch.randint(-8, 9, (m, n + 1, d), device=device, generator=gen).float())).bfloat16()
    r = torch.bmm(a, b)
    t = torch.bmm(b.transpose(1, 2), a.transpose(1, 2)).transpose(1, 2).contiguous()
    ok = torch.equal(r.view(torch.int16), t.view(torch.int16))
    del r, t, a, b
    _HC_BWD_TRANS_OK[key] = ok
    return ok


# ------------------------------------------------------------------------------
# Fused mHC pre_read forward + fused pre_d_streams (K=1) & d_streams_res add
# ------------------------------------------------------------------------------

@triton.jit
def _mhc_pre_fwd_kernel(PRE, STREAMS, OUT, M, N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr):
    """layer_input[m, d] = bf16(sum_{j=0..N-1} pre[m, j] * streams[m, j, d]) in FP32 sequential FMA from +0.0."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]

    acc = tl.zeros((ROWS, BD), tl.float32)
    for j in tl.static_range(N):
        pj = tl.load(PRE + rows * N + j, mask=live, other=0.).to(tl.float32)
        sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        acc = libdevice.fma(tl.broadcast_to(pj[:, None], (ROWS, BD)), sj, acc)
    tl.store(OUT + rows[:, None] * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _hc_mix_simt_kernel(A, B, OUT, M, R: tl.constexpr, K: tl.constexpr, D: tl.constexpr,
                        A_SM, A_SR, A_SK, ROWS: tl.constexpr, BD: tl.constexpr):
    """Exact FP32 FMA batched matmul OUT[m, r, d] = sum_k A[m, r, k] * B[m, k, d] matching SIMT magma_sgemmEx."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]
    if K == 2:
        b0 = tl.load(B + (rows[:, None] * 2 + 0) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        b1 = tl.load(B + (rows[:, None] * 2 + 1) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        for r in tl.static_range(R):
            a0 = tl.load(A + rows * A_SM + r * A_SR + 0 * A_SK, mask=live, other=0.).to(tl.float32)
            a1 = tl.load(A + rows * A_SM + r * A_SR + 1 * A_SK, mask=live, other=0.).to(tl.float32)
            acc = libdevice.fma(tl.broadcast_to(a0[:, None], (ROWS, BD)), b0, tl.zeros((ROWS, BD), tl.float32))
            acc = libdevice.fma(tl.broadcast_to(a1[:, None], (ROWS, BD)), b1, acc)
            tl.store(OUT + (rows[:, None] * R + r) * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)
    elif K == 4:
        b0 = tl.load(B + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        b1 = tl.load(B + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        b2 = tl.load(B + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        b3 = tl.load(B + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        for r in tl.static_range(R):
            a0 = tl.load(A + rows * A_SM + r * A_SR + 0 * A_SK, mask=live, other=0.).to(tl.float32)
            a1 = tl.load(A + rows * A_SM + r * A_SR + 1 * A_SK, mask=live, other=0.).to(tl.float32)
            a2 = tl.load(A + rows * A_SM + r * A_SR + 2 * A_SK, mask=live, other=0.).to(tl.float32)
            a3 = tl.load(A + rows * A_SM + r * A_SR + 3 * A_SK, mask=live, other=0.).to(tl.float32)
            acc = libdevice.fma(tl.broadcast_to(a0[:, None], (ROWS, BD)), b0, tl.zeros((ROWS, BD), tl.float32))
            acc = libdevice.fma(tl.broadcast_to(a1[:, None], (ROWS, BD)), b1, acc)
            acc = libdevice.fma(tl.broadcast_to(a2[:, None], (ROWS, BD)), b2, acc)
            acc = libdevice.fma(tl.broadcast_to(a3[:, None], (ROWS, BD)), b3, acc)
            tl.store(OUT + (rows[:, None] * R + r) * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)
    elif K == 5:
        b0 = tl.load(B + (rows[:, None] * 5 + 0) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        b1 = tl.load(B + (rows[:, None] * 5 + 1) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        b2 = tl.load(B + (rows[:, None] * 5 + 2) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        b3 = tl.load(B + (rows[:, None] * 5 + 3) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        b4 = tl.load(B + (rows[:, None] * 5 + 4) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
        for r in tl.static_range(R):
            a0 = tl.load(A + rows * A_SM + r * A_SR + 0 * A_SK, mask=live, other=0.).to(tl.float32)
            a1 = tl.load(A + rows * A_SM + r * A_SR + 1 * A_SK, mask=live, other=0.).to(tl.float32)
            a2 = tl.load(A + rows * A_SM + r * A_SR + 2 * A_SK, mask=live, other=0.).to(tl.float32)
            a3 = tl.load(A + rows * A_SM + r * A_SR + 3 * A_SK, mask=live, other=0.).to(tl.float32)
            a4 = tl.load(A + rows * A_SM + r * A_SR + 4 * A_SK, mask=live, other=0.).to(tl.float32)
            acc = libdevice.fma(tl.broadcast_to(a0[:, None], (ROWS, BD)), b0, tl.zeros((ROWS, BD), tl.float32))
            acc = libdevice.fma(tl.broadcast_to(a1[:, None], (ROWS, BD)), b1, acc)
            acc = libdevice.fma(tl.broadcast_to(a2[:, None], (ROWS, BD)), b2, acc)
            acc = libdevice.fma(tl.broadcast_to(a3[:, None], (ROWS, BD)), b3, acc)
            acc = libdevice.fma(tl.broadcast_to(a4[:, None], (ROWS, BD)), b4, acc)
            tl.store(OUT + (rows[:, None] * R + r) * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)
    else:
        for r in tl.static_range(R):
            acc = tl.zeros((ROWS, BD), tl.float32)
            for k in tl.static_range(K):
                ak = tl.load(A + rows * A_SM + r * A_SR + k * A_SK, mask=live, other=0.).to(tl.float32)
                bk = tl.load(B + (rows[:, None] * K + k) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
                acc = libdevice.fma(tl.broadcast_to(ak[:, None], (ROWS, BD)), bk, acc)
            tl.store(OUT + (rows[:, None] * R + r) * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _mhc_dstreams_bwd_kernel(
    PRE, GH, DSRES, OUT,
    M,
    SR_N, SR_D,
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
        out_off = (rows[:, None] * N + j) * D + cols[None, :]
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
            r_off = rows[:, None] * (N * D) + j * SR_N + cols[None, :] * SR_D
            r = tl.load(DSRES + r_off, mask=mask, other=0.).to(tl.float32)
            val = (r + p) if HAS_PRE else r
        else:
            val = p
        tl.store(OUT + out_off, val.to(tl.bfloat16), mask=mask)


class MhcReadMix(torch.autograd.Function):
    """Fused mHC read einsums: (einsum("btj,btjd->btd", pre.to(bf16), streams), einsum("btij,btjd->btid", res.to(bf16), streams))."""

    @staticmethod
    def forward(ctx, streams, pre, res):
        b, t, n, d = streams.shape
        m = b * t
        device = streams.device
        pre_bf = pre.to(torch.bfloat16)
        res_bf = res.to(torch.bfloat16)

        if _probe_pre_fwd_seq(m, n, d, device):
            layer_input = torch.empty((b, t, d), device=device, dtype=torch.bfloat16)
            bd = 512 if d >= 512 else 256
            _mhc_pre_fwd_kernel[(triton.cdiv(m, 4), triton.cdiv(d, bd))](
                pre_bf, streams, layer_input, m, N=n, D=d, ROWS=4, BD=bd, num_warps=4, enable_fp_fusion=False,
            )
        else:
            layer_input = torch.bmm(pre_bf.view(m, 1, n), streams.view(m, n, d)).view(b, t, d)

        trans_ok = _probe_res_trans_ok(m, n, d, device)
        if trans_ok:
            # View as [B, T, n, D] with stride (T*n*D, n*D, 1, n); HyperWrite reads this directly without copy!
            mixed = torch.bmm(streams.view(m, n, d).transpose(1, 2), res_bf.view(m, n, n).transpose(1, 2)).transpose(1, 2).view(b, t, n, d)
        else:
            mixed = torch.bmm(res_bf.view(m, n, n), streams.view(m, n, d)).view(b, t, n, d)

        ctx.pre_dtype = pre.dtype
        ctx.res_dtype = res.dtype
        ctx.trans_ok = trans_ok
        ctx.save_for_backward(streams, pre_bf, res_bf)
        return layer_input, mixed

    @staticmethod
    def backward(ctx, g_h, g_mixed):
        streams, pre_bf, res_bf = ctx.saved_tensors
        streams = streams.contiguous()
        pre_bf = pre_bf.contiguous()
        res_bf = res_bf.contiguous()
        b, t, n, d = streams.shape
        m = b * t
        device = streams.device
        has_h = g_h is not None
        has_m = g_mixed is not None
        gh_c = g_h.contiguous() if has_h else None
        gm_c = g_mixed.contiguous() if has_m else None
        s_2d = streams.view(m, n, d)

        d_pre = None
        if ctx.needs_input_grad[1] and has_h:
            d_pre = torch.bmm(gh_c.view(m, 1, d), s_2d.transpose(1, 2)).view(b, t, n).to(ctx.pre_dtype)

        d_res = None
        if ctx.needs_input_grad[2] and has_m:
            d_res = torch.bmm(gm_c.view(m, n, d), s_2d.transpose(1, 2)).view(b, t, n, n).to(ctx.res_dtype)

        d_streams = None
        if ctx.needs_input_grad[0] and (has_h or has_m):
            if has_m:
                if ctx.trans_ok:
                    ds_res = torch.bmm(gm_c.view(m, n, d).transpose(1, 2), res_bf.view(m, n, n)).transpose(1, 2)
                else:
                    ds_res = torch.bmm(res_bf.view(m, n, n).transpose(1, 2), gm_c.view(m, n, d))
                sr_n, sr_d = ds_res.stride(1), ds_res.stride(2)
            else:
                ds_res = streams
                sr_n, sr_d = d, 1

            d_streams = torch.empty_like(streams)
            canon0 = _probe_k1_canon0(m, n, d, device) if has_h else False
            bd = 512 if d >= 512 else 256
            _mhc_dstreams_bwd_kernel[(triton.cdiv(m, 4), triton.cdiv(d, bd))](
                pre_bf, gh_c if has_h else streams, ds_res, d_streams,
                m, sr_n, sr_d, N=n, D=d, ROWS=4, BD=bd,
                CANON0=canon0, HAS_PRE=has_h, HAS_RES=has_m,
                num_warps=4, enable_fp_fusion=False,
            )
        return d_streams, d_pre, d_res


# ------------------------------------------------------------------------------
# Fused HyperConnection.read mix (saves transposed BMM in backward)
# ------------------------------------------------------------------------------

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
    if HAS_H:
        gh = tl.load(GH + rows[:, None] * D + cols[None, :], mask=mask, other=0.).to(tl.float32) + 0.
    else:
        gh = tl.zeros((ROWS, BD), tl.float32)
    tl.store(OUT + (rows[:, None] * K + 0) * D + cols[None, :], gh.to(tl.bfloat16), mask=mask)
    for j in tl.static_range(N):
        if HAS_M:
            gm = tl.load(GM + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.).to(tl.float32) + 0.
        else:
            gm = tl.zeros((ROWS, BD), tl.float32)
        tl.store(OUT + (rows[:, None] * K + (j + 1)) * D + cols[None, :], gm.to(tl.bfloat16), mask=mask)


class HcReadMix(torch.autograd.Function):
    """HyperConnection's einsum("btjk,btjd->btkd", alpha.to(bf16), streams) returning (mixed[:,:,0], mixed[:,:,1:])."""

    @staticmethod
    def forward(ctx, streams, alpha):
        b, t, n, d = streams.shape
        m = b * t
        device = streams.device
        alpha_bf = alpha.to(torch.bfloat16)
        if _probe_hc_fwd_simt(m, n, d, device):
            mixed = torch.empty((b, t, n + 1, d), device=device, dtype=torch.bfloat16)
            bd = 512 if d >= 512 else 256
            _hc_mix_simt_kernel[(triton.cdiv(m, 4), triton.cdiv(d, bd))](
                alpha_bf, streams, mixed, m, R=n + 1, K=n, D=d, A_SM=n * (n + 1), A_SR=1, A_SK=n + 1,
                ROWS=4, BD=bd, num_warps=4, enable_fp_fusion=False,
            )
        else:
            mixed = torch.bmm(alpha_bf.view(m, n, n + 1).transpose(1, 2), streams.view(m, n, d)).view(b, t, n + 1, d)
        ctx.alpha_dtype = alpha.dtype
        ctx.save_for_backward(streams, alpha_bf)
        return mixed[:, :, 0], mixed[:, :, 1:]

    @staticmethod
    def backward(ctx, g_h, g_mixed):
        streams, alpha_bf = ctx.saved_tensors
        streams = streams.contiguous()
        alpha_bf = alpha_bf.contiguous()
        b, t, n, d = streams.shape
        m = b * t
        device = streams.device
        has_h = g_h is not None
        has_m = g_mixed is not None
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
            if _probe_hc_bwd_simt(m, n, d, device):
                d_streams = torch.empty_like(streams)
                _hc_mix_simt_kernel[(triton.cdiv(m, 4), triton.cdiv(d, bd))](
                    alpha_bf, g_all, d_streams, m, R=n, K=n + 1, D=d, A_SM=n * (n + 1), A_SR=n + 1, A_SK=1,
                    ROWS=4, BD=bd, num_warps=4, enable_fp_fusion=False,
                )
            else:
                a_2d = alpha_bf.view(m, n, n + 1)
                if _probe_hc_bwd_trans_ok(m, n, d, device):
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
    RES, OUT, W, Y,
    M, RES_SM, RES_SN, RES_SD,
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
        r_off = rows[:, None] * RES_SM + j * RES_SN + cols[None, :] * RES_SD
        r = tl.load(RES + r_off, mask=mask, other=0.).to(tl.float32)
        y_off = (rows[:, None] * N + j) * D + cols[None, :]
        tl.store(Y + y_off, (r + _bf(w[:, None] * o)).to(tl.bfloat16), mask=mask)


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
            k0, k1, k2, k3 = _quad(_bf(g0 * o), 32)
            a00 += k0; a01 += k1; a02 += k2; a03 += k3
            k0, k1, k2, k3 = _quad(_bf(g1 * o), 32)
            a10 += k0; a11 += k1; a12 += k2; a13 += k3

        if N == 4:
            g2 = tl.load(G + (rows[:, None] * N + 2) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
            g3 = tl.load(G + (rows[:, None] * N + 3) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
            if NEED_OUT:
                do = (do + _bf(g2 * w2[:, None])) + _bf(g3 * w3[:, None])
            if NEED_W:
                k0, k1, k2, k3 = _quad(_bf(g2 * o), 32)
                a20 += k0; a21 += k1; a22 += k2; a23 += k3
                k0, k1, k2, k3 = _quad(_bf(g3 * o), 32)
                a30 += k0; a31 += k1; a32 += k2; a33 += k3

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
    """Exact ATen ILP-4 sequential sum(dim=2) for N=8 d_output."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]
    w0 = _bf(tl.load(W + rows * 8 + 0, mask=live, other=0.).to(tl.float32))
    w1 = _bf(tl.load(W + rows * 8 + 1, mask=live, other=0.).to(tl.float32))
    w2 = _bf(tl.load(W + rows * 8 + 2, mask=live, other=0.).to(tl.float32))
    w3 = _bf(tl.load(W + rows * 8 + 3, mask=live, other=0.).to(tl.float32))
    w4 = _bf(tl.load(W + rows * 8 + 4, mask=live, other=0.).to(tl.float32))
    w5 = _bf(tl.load(W + rows * 8 + 5, mask=live, other=0.).to(tl.float32))
    w6 = _bf(tl.load(W + rows * 8 + 6, mask=live, other=0.).to(tl.float32))
    w7 = _bf(tl.load(W + rows * 8 + 7, mask=live, other=0.).to(tl.float32))
    g0 = tl.load(G + (rows[:, None] * 8 + 0) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
    g1 = tl.load(G + (rows[:, None] * 8 + 1) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
    g2 = tl.load(G + (rows[:, None] * 8 + 2) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
    g3 = tl.load(G + (rows[:, None] * 8 + 3) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
    g4 = tl.load(G + (rows[:, None] * 8 + 4) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
    g5 = tl.load(G + (rows[:, None] * 8 + 5) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
    g6 = tl.load(G + (rows[:, None] * 8 + 6) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
    g7 = tl.load(G + (rows[:, None] * 8 + 7) * D + cols[None, :], mask=mask, other=0.).to(tl.float32)
    p0 = _bf(g0 * w0[:, None]) + _bf(g4 * w4[:, None])
    p1 = _bf(g1 * w1[:, None]) + _bf(g5 * w5[:, None])
    p2 = _bf(g2 * w2[:, None]) + _bf(g6 * w6[:, None])
    p3 = _bf(g3 * w3[:, None]) + _bf(g7 * w7[:, None])
    do = ((p0 + p1) + p2) + p3
    tl.store(DOUT + rows[:, None] * D + cols[None, :], do.to(tl.bfloat16), mask=mask)


@triton.jit
def _hc_write_bwd_dw_stream(G, OUT, DW, M, N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr):
    """Exact ATen vec4 BF16 sum(-1) per (row_block, stream) for N=8 d_weights."""
    pid = tl.program_id(0).to(tl.int64)
    pid_m = pid // N
    j = pid % N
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
        res_sm, res_sn, res_sd = residual.stride(1), residual.stride(2), residual.stride(3)
        _hc_write_fwd_kernel[(triton.cdiv(m, 4), triton.cdiv(d, bd))](
            residual, output, weights, y, m, res_sm, res_sn, res_sd,
            N=n, D=d, ROWS=4, BD=bd, num_warps=4,
        )
        ctx.w_dtype = weights.dtype
        ctx.save_for_backward(output, weights)
        return y

    @staticmethod
    def backward(ctx, g):
        output, weights = ctx.saved_tensors
        output = output.contiguous()
        weights = weights.contiguous()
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
                    g, output, weights,
                    d_out if need_out else output,
                    d_w if need_w else weights,
                    m, N=n, D=d, ROWS=2, NEED_OUT=need_out, NEED_W=need_w,
                    num_warps=4, enable_fp_fusion=False,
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

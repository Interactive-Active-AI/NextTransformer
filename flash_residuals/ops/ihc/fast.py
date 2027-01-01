"""Fast BF16-parity fused Triton kernels for Identity Hyper-Connections (iHC).

Provides end-to-end fused pre-RMSNorm read (`ihc_read_pre_norm`), cross-sublayer
write + next-read + pre-RMSNorm (`ihc_write_and_read_pre_norm`), and final
write + stream-sum (`ihc_write_sum`). All autograd functions are strictly stateless
and support `torch.are_deterministic_algorithms_enabled()`.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flash_residuals.ops.common._primitives import _bf, _block_tree, _dot_lanes, _quad, _read_prenorm, _sq_lanes
from flash_residuals.ops.common._thin_mm import thin_mm
from flash_residuals.utils.precision import MAX_ROW, is_cuda_bf16

_F32_EPS = torch.finfo(torch.float32).eps


def _is_valid_streams_shape(streams: torch.Tensor, streams_n: int | None = None) -> tuple[bool, int, int, int, int, bool]:
    """Validate 3D broadcast `[B, T, D]` or 4D `[B, T, N, D]` stream tensor."""
    if not is_cuda_bf16(streams):
        return False, 0, 0, 0, 0, False
    if streams.ndim == 3:
        if streams_n is None:
            return False, 0, 0, 0, 0, False
        b, t, d = streams.shape
        n = streams_n
        is_bcast = True
    elif streams.ndim == 4:
        b, t, n, d = streams.shape
        if streams_n is not None and n != streams_n:
            return False, 0, 0, 0, 0, False
        is_bcast = False
    else:
        return False, 0, 0, 0, 0, False
    if n not in (2, 4, 8) or d < 64 or d > MAX_ROW or d % 4 != 0 or b * t == 0:
        return False, 0, 0, 0, 0, False
    if streams.device.index != torch.cuda.current_device():
        return False, 0, 0, 0, 0, False
    return True, b, t, n, d, is_bcast


def can_use_ihc_fast_triton(
    streams: torch.Tensor,
    projection: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    *,
    read_only: bool = False,
    streams_n: int | None = None,
) -> bool:
    ok, _b, _t, n, d, _is_bcast = _is_valid_streams_shape(streams, streams_n)
    if not ok:
        return False
    maps = 1 if read_only else 2
    c = maps * n
    return (
        projection.device == scales.device == bias.device == streams.device
        and projection.shape == (n * d, c)
        and scales.numel() == maps
        and bias.numel() == c
        and projection.dtype in (torch.float32, torch.bfloat16)
        and scales.dtype in (torch.float32, torch.bfloat16)
        and bias.dtype in (torch.float32, torch.bfloat16)
    )


def can_use_ihc_write_and_read_fast_triton(
    streams: torch.Tensor,
    update: torch.Tensor,
    post_prev: torch.Tensor,
    projection: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    *,
    read_only: bool = False,
    streams_n: int | None = None,
) -> bool:
    ok, b, t, n, d, _is_bcast = _is_valid_streams_shape(streams, streams_n)
    if not ok:
        return False
    if not (is_cuda_bf16(update) and update.ndim == 3 and update.shape == (b, t, d)):
        return False
    if not (
        post_prev.device == update.device == streams.device
        and post_prev.shape == (b, t, n)
        and post_prev.dtype in (torch.float32, torch.bfloat16)
    ):
        return False
    maps = 1 if read_only else 2
    c = maps * n
    return (
        projection.device == scales.device == bias.device == streams.device
        and projection.shape == (n * d, c)
        and scales.numel() == maps
        and bias.numel() == c
        and projection.dtype in (torch.float32, torch.bfloat16)
        and scales.dtype in (torch.float32, torch.bfloat16)
        and bias.dtype in (torch.float32, torch.bfloat16)
    )


def can_use_ihc_write_sum_fast_triton(
    streams: torch.Tensor,
    update: torch.Tensor,
    post: torch.Tensor,
    *,
    streams_n: int | None = None,
) -> bool:
    ok, b, t, n, d, _is_bcast = _is_valid_streams_shape(streams, streams_n)
    if not ok:
        return False
    return (
        is_cuda_bf16(update)
        and update.ndim == 3
        and update.shape == (b, t, d)
        and update.device == post.device == streams.device
        and post.shape == (b, t, n)
        and post.dtype in (torch.float32, torch.bfloat16)
    )


# ---------------------------------------------------------------------------
# Forward Kernels
# ---------------------------------------------------------------------------

@triton.jit
def _ihc_update_rms_kernel(
    S, U, POST, NEXT, NORMALIZED, RSTD, EPS,
    N: tl.constexpr, D: tl.constexpr, IS_BCAST: tl.constexpr, L: tl.constexpr,
):
    """Fuse the optional write with RMSNorm, before rounding the GEMM operand to BF16."""
    row = tl.program_id(0).to(tl.int64)
    K: tl.constexpr = N * D
    W: tl.constexpr = 4 * L
    acc = tl.zeros((1, L), tl.float32)
    for i in tl.range(tl.cdiv(K, W)):
        k = i * W + tl.arange(0, W)[None, :]
        offset = row * K + k
        base = row * D + k % D if IS_BCAST else offset
        value = tl.load(S + base, k < K, 0.).to(tl.float32)
        if U is not None:
            u = tl.load(U + row * D + k % D, k < K, 0.).to(tl.float32)
            p = tl.load(POST + row * N + k // D, k < K, 0.).to(tl.bfloat16).to(tl.float32)
            value = _bf(value + u * p)
            tl.store(NEXT + offset, value, k < K)
        acc = _sq_lanes(value, acc, L)
    inv = libdevice.rsqrt(tl.div_rn(_block_tree(acc, L), K * 1.) + EPS)
    tl.store(RSTD + row + tl.arange(0, 1), inv)
    tl.debug_barrier()
    for i in tl.range(tl.cdiv(K, W)):
        k = i * W + tl.arange(0, W)[None, :]
        offset = row * K + k
        if U is not None:
            x = tl.load(NEXT + offset, k < K, 0.)
        elif IS_BCAST:
            x = tl.load(S + row * D + k % D, k < K, 0.)
        else:
            x = tl.load(S + offset, k < K, 0.)
        tl.store(NORMALIZED + offset, x.to(tl.float32) * inv[:, None], k < K)


@triton.jit
def _ihc_gates_kernel(RAW, SCALES, BIAS, SIG, PRE, POST, M, EPS,
                      N: tl.constexpr, MAPS: tl.constexpr, BM: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    cols = tl.arange(0, N)
    for j in tl.static_range(MAPS):
        offset = rows[:, None] * (MAPS * N) + j * N + cols[None, :]
        z = tl.load(RAW + offset, rows[:, None] < M, 0.).to(tl.float32)
        scale = tl.load(SCALES + j).to(tl.float32)
        bias = tl.load(BIAS + j * N + cols).to(tl.float32)
        sig = tl.div_rn(1., 1. + libdevice.exp(-(z * scale + bias[None, :])))
        tl.store(SIG + offset, sig, rows[:, None] < M)
        out = rows[:, None] * N + cols[None, :]
        if j == 0:
            tl.store(PRE + out, sig + EPS, rows[:, None] < M)
        else:
            tl.store(POST + out, (2. * sig) + EPS, rows[:, None] < M)


def _project(streams, projection, scales, bias, n, maps, norm_eps, gate_eps,
             update=None, post_prev=None, next_streams=None):
    b, t, d = streams.shape[0], streams.shape[1], streams.shape[-1]
    m, k = b * t, n * d
    rstd = streams.new_empty(m, dtype=torch.float32)
    normalized = streams.new_empty((m, k))
    _ihc_update_rms_kernel[(m,)](
        streams, update, post_prev, next_streams, normalized, rstd, norm_eps,
        n, d, streams.ndim == 3, 32 if k <= 128 else 128, num_warps=4,
    )
    # A single BF16 matmul preserves both rounding boundaries. Folding rstd
    # through the projection or combining weights on broadcast rows loses them.
    logits = thin_mm(normalized, projection)
    sig = logits.new_empty(logits.shape, dtype=torch.float32)
    pre = streams.new_empty((b, t, n), dtype=torch.float32)
    post = torch.empty_like(pre) if maps == 2 else pre
    _ihc_gates_kernel[(triton.cdiv(m, 128),)](
        logits, scales, bias, sig, pre, post, m, gate_eps, n, maps, 128,
        num_warps=4, enable_fp_fusion=False,
    )
    return logits, rstd, sig, pre, post


@triton.jit
def _ihc_write_sum_fwd_kernel(
    STREAMS, UPD, POST, Y_OUT,
    M, N: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
    IS_BCAST: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]

    u = tl.load(UPD + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    acc = tl.zeros((ROWS, BD), dtype=tl.float32)
    if IS_BCAST:
        x = tl.load(STREAMS + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        for s in tl.static_range(N):
            po = tl.load(POST + rows * N + s, mask=live, other=0.0).to(tl.bfloat16).to(tl.float32)[:, None]
            acc += (x + po * u).to(tl.bfloat16).to(tl.float32)
    else:
        for s in tl.static_range(N):
            po = tl.load(POST + rows * N + s, mask=live, other=0.0).to(tl.bfloat16).to(tl.float32)[:, None]
            sv = tl.load(STREAMS + (rows[:, None] * N + s) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            acc += (sv + po * u).to(tl.bfloat16).to(tl.float32)
    tl.store(Y_OUT + rows[:, None] * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)


# ---------------------------------------------------------------------------
# Backward Kernels
# ---------------------------------------------------------------------------

@triton.jit
def _ihc_gating_bwd_kernel(
    SIG, RAW, SCALES, G_PRE, G_POST, G_LOGITS, G_SCALE, G_BIAS,
    M, N: tl.constexpr, MAPS: tl.constexpr, BM: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    cols = tl.arange(0, N)
    valid = rows[:, None] < M
    for j in tl.static_range(MAPS):
        offset = rows[:, None] * (MAPS * N) + j * N + cols[None, :]
        xy = rows[:, None] * N + cols[None, :]
        sig = tl.load(SIG + offset, valid, 0.)
        val = tl.load(RAW + offset, valid, 0.).to(tl.float32)
        if j == 0:
            upstream = tl.load(G_PRE + xy, valid, 0.).to(tl.float32)
        else:
            upstream = 2. * tl.load(G_POST + xy, valid, 0.).to(tl.float32)
        grad = (upstream * (1. - sig)) * sig
        tl.store(G_LOGITS + offset, grad * tl.load(SCALES + j).to(tl.float32), valid)
        tl.store(G_BIAS + offset, grad, valid)
        tl.store(G_SCALE + offset, grad * val, valid)


@triton.jit
def _ihc_rms_mix_bwd_kernel(
    X, G, INV, PRE, GH, SKIP, DX, NORMED,
    K: tl.constexpr, D: tl.constexpr, L: tl.constexpr, SKIP_BCAST: tl.constexpr,
):
    """Fuse the RMS derivative, residual adjoint and stream mix.

    Rebuild the rounded activation used by dProjection here rather than
    storing another copy of every layer's stream tensor for backward.
    """
    row = tl.program_id(0).to(tl.int64)
    W: tl.constexpr = 4 * L
    r = tl.load(INV + row)
    stat = tl.zeros((1, L), tl.float32)
    rs = tl.full((1, L), 1., tl.float32) * r
    for i in tl.range(tl.cdiv(K, W)):
        k = i * W + tl.arange(0, W)[None, :]
        off = row * K + k
        x = tl.load(X + off, k < K, 0.).to(tl.float32)
        g = tl.load(G + off, k < K, 0.).to(tl.float32)
        stat = _dot_lanes(g, x, rs, stat, L)
        if NORMED is not None:
            tl.store(NORMED + off, x * r, k < K)
    dot = _block_tree(stat, L)
    factor = tl.div_rn(1., K * 1.) * r
    for i in tl.range(tl.cdiv(K, W)):
        k = i * W + tl.arange(0, W)[None, :]
        off = row * K + k
        x = tl.load(X + off, k < K, 0.).to(tl.float32)
        g = tl.load(G + off, k < K, 0.).to(tl.float32)
        prod = libdevice.mul_rn(x * r, tl.broadcast_to(dot[:, None], (1, W)))
        dx = _bf((K * g - prod) * factor)
        if PRE is not None:
            gh = tl.load(GH + row * D + k % D, k < K, 0.).to(tl.float32)
            pre = tl.load(PRE + row * (K // D) + k // D, k < K, 0.).to(tl.float32)
            mix = _bf(_bf(pre) * gh)
            if SKIP is not None:
                base = row * D + k % D if SKIP_BCAST else off
                skip = tl.load(SKIP + base, k < K, 0.).to(tl.float32)
                mix = _bf(mix + skip)
            dx += mix
        tl.store(DX + off, dx, k < K)


@triton.jit
def _ihc_write_bwd_kernel(
    GRAD, UPD, POST, D_UPD, D_POST, M,
    N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, SUM: tl.constexpr,
):
    """Fuse both write adjoints, rounding each product before either reduction."""
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    streams: tl.constexpr = 1 if SUM else N
    weights = ()
    dots = ()
    for s in tl.static_range(N):
        w = tl.load(POST + rows * N + s, live, 0.).to(tl.float32)
        weights += (_bf(w),)
    for s in tl.static_range(streams):
        dots += (tl.zeros((ROWS, 128), tl.float32),)
    for i in tl.range(tl.cdiv(D, 128)):
        cols = i * 128 + tl.arange(0, 128)
        mask = live[:, None] & (cols < D)[None, :]
        offset = rows[:, None] * D + cols[None, :]
        u = tl.load(UPD + offset, mask, 0.).to(tl.float32)
        du = tl.zeros((ROWS, 128), tl.float32)
        tmp = ()
        if SUM:
            g = tl.load(GRAD + offset, mask, 0.).to(tl.float32)
            tmp += (dots[0] + _bf(g * u),)
        for s in tl.static_range(N):
            if not SUM:
                goff = (rows[:, None] * N + s) * D + cols[None, :]
                g = tl.load(GRAD + goff, mask, 0.).to(tl.float32)
                tmp += (dots[s] + _bf(g * u),)
            du += _bf(g * weights[s][:, None])
        dots = tmp
        tl.store(D_UPD + offset, du, mask)
    # Match the vectorized last-dimension reduction, including cancellation.
    for s in tl.static_range(streams):
        a, b, c, d = _quad(dots[s], 32)
        total = ((a + b) + c) + d
        for level in tl.static_range(5):
            total = tl.sum(tl.reshape(total, (ROWS, 16 >> level, 2)), axis=2)
        dot = _bf(tl.reshape(total, (ROWS,)))
        if SUM:
            for j in tl.static_range(N):
                tl.store(D_POST + rows * N + j, dot, live)
        else:
            tl.store(D_POST + rows * N + s, dot, live)


def _prepare(x):
    # The Triton pointer ABI carries no information about a lazy sign bit.
    return x.contiguous().resolve_neg()


def _read(ctx, streams, proj, scales, bias, gate_eps, norm_eps, read_only, streams_n, update=None, post_prev=None):
    b, t, d = streams.shape[0], streams.shape[1], streams.shape[-1]
    m = b * t
    n = streams_n if streams.ndim == 3 else streams.shape[2]
    maps = 1 if read_only else 2
    x = _prepare(streams[:, :, 0] if streams.ndim == 4 and streams.stride(2) == 0 else streams)
    weights = _prepare(proj).to(torch.bfloat16)
    scale = _prepare(scales)
    u = _prepare(update) if update is not None else None
    po = _prepare(post_prev) if post_prev is not None else None
    next_streams = x.new_empty((b, t, n, d)) if u is not None else None
    logits, inv, sig, pre, post = _project(
        x, weights, scale, _prepare(bias), n, maps, norm_eps, gate_eps, u, po, next_streams,
    )
    values = next_streams if u is not None else x
    nh = x.new_empty((b, t, d))
    h = torch.empty_like(nh)
    inv_h = torch.empty_like(inv)
    _read_prenorm[(m,)](
        values, pre, h, nh, inv_h, _F32_EPS, n, d, 32 if d <= 128 else 128,
        values.ndim == 3, num_warps=4,
    )
    ctx.is_bcast = streams.ndim == 3
    ctx.maps, ctx.n = maps, n
    ctx.proj_dtype = proj.dtype
    ctx.scales_dtype, ctx.scales_shape = scales.dtype, scales.shape
    ctx.bias_dtype, ctx.bias_shape = bias.dtype, bias.shape
    ctx.save_for_backward(values, weights, scale, logits, inv, sig, pre, h, inv_h, u, po)
    if read_only:
        post = None
    if u is None:
        return nh, post
    return next_streams.view_as(next_streams), nh, post


def _read_backward(ctx, g_nh, g_post, skip=None):
    x, weights, scale, logits, inv, sig, pre, h, inv_h, u, po = (
        None if t is None else _prepare(t) for t in ctx.saved_tensors
    )
    b, t, d = h.shape
    n, maps = ctx.n, ctx.maps
    m, k = b * t, n * d
    if x.ndim == 3:
        x = x.unsqueeze(-2).expand(b, t, n, d)
    if g_nh is None:
        g_nh = torch.zeros_like(h)
    if maps == 2 and g_post is None:
        g_post = torch.zeros_like(pre)
    gh = torch.empty_like(h)
    _ihc_rms_mix_bwd_kernel[(m,)](
        h, _prepare(g_nh), inv_h, None, None, None, gh, None,
        d, d, 32 if d <= 128 else 128, False, num_warps=4,
    )
    dpre = thin_mm(gh.view(m, 1, d), x.view(m, n, d).transpose(1, 2))
    # The stride-zero GEMM in broadcast dPre uses a distinct reduction order.
    x = x.contiguous()
    scale_terms = torch.empty_like(sig)
    bias_terms = torch.empty_like(sig)
    dz = torch.empty_like(logits)
    _ihc_gating_bwd_kernel[(triton.cdiv(m, 128),)](
        sig, logits, scale, dpre, _prepare(g_post) if maps == 2 else None, dz,
        scale_terms, bias_terms, m, n, maps, 128, num_warps=4, enable_fp_fusion=False,
    )
    dscale = scale_terms.view(b, t, maps, n).sum((0, 1, 3))
    dbias = bias_terms.sum(0)
    g = thin_mm(dz, weights.T)
    out = torch.empty_like(x)
    normalized = x.new_empty((m, k))
    broadcast = skip is not None and skip.stride(2) == 0
    if skip is not None:
        skip = _prepare(skip[:, :, 0] if broadcast else skip)
    _ihc_rms_mix_bwd_kernel[(m,)](
        x, g, inv, pre, gh, skip, out, normalized, k, d, 32 if k <= 128 else 128,
        broadcast, num_warps=4,
    )
    dproj = thin_mm(normalized.T, dz)
    params = (dproj.to(ctx.proj_dtype), dscale.to(ctx.scales_dtype).view(ctx.scales_shape),
              dbias.to(ctx.bias_dtype).view(ctx.bias_shape))
    dx = out.sum(dim=2) if ctx.is_bcast else out
    if u is None:
        return dx, *params, None, None, None, None
    du = torch.empty_like(u)
    dp = torch.empty_like(po)
    _ihc_write_bwd_kernel[(triton.cdiv(m, 2),)](
        out, u, po, du, dp, m, N=n, D=d, ROWS=2, SUM=False, num_warps=2,
    )
    return dx, du, dp, *params, None, None, None, None


class FastIhcReadPreNorm(torch.autograd.Function):
    """Fused iHC read + parameterless RMSNorm, with optional broadcast input."""

    @staticmethod
    def forward(ctx, streams, proj, scales, bias, gate_eps, norm_eps, read_only, streams_n):
        return _read(ctx, streams, proj, scales, bias, gate_eps, norm_eps, read_only, streams_n)

    @staticmethod
    def backward(ctx, g_nh, g_post, g_residual=None):
        return _read_backward(ctx, g_nh, g_post, g_residual)


class _IhcReadPreNormWithResidual(FastIhcReadPreNorm):
    """Keep the skip adjoint per stream until both read adjoints have been added."""

    @staticmethod
    def forward(ctx, streams, proj, scales, bias, gate_eps, norm_eps, read_only, streams_n):
        nh, post = _read(ctx, streams, proj, scales, bias, gate_eps, norm_eps, read_only, streams_n)
        ctx.set_materialize_grads(False)
        if streams.ndim == 3:
            streams = streams.unsqueeze(-2).expand(-1, -1, streams_n, -1)
        return nh, post, streams


class FastIhcWriteAndReadPreNorm(torch.autograd.Function):
    """Fused previous write + next iHC read + parameterless RMSNorm."""

    @staticmethod
    def forward(ctx, streams, update, post, proj, scales, bias, gate_eps, norm_eps, read_only, streams_n):
        return _read(ctx, streams, proj, scales, bias, gate_eps, norm_eps, read_only, streams_n, update, post)

    @staticmethod
    def backward(ctx, g_next, g_nh, g_post):
        return _read_backward(ctx, g_nh, g_post, g_next)


class FastIhcWriteSum(torch.autograd.Function):
    """Final-sublayer fused iHC write + stream sum returning `[B, T, D]` in BF16."""

    @staticmethod
    def forward(ctx, streams, update, post, streams_n):
        is_bcast = streams.ndim == 3
        if is_bcast:
            b, t, d = streams.shape
            n = streams_n
        else:
            b, t, n, d = streams.shape
        m = b * t
        s_c = _prepare(streams)
        u_c = _prepare(update)
        po_c = _prepare(post)
        y = torch.empty((b, t, d), device=s_c.device, dtype=torch.bfloat16)
        _ihc_write_sum_fwd_kernel[(triton.cdiv(m, 2), triton.cdiv(d, 512))](
            s_c, u_c, po_c, y, m, N=n, D=d, ROWS=2, BD=512, IS_BCAST=is_bcast, num_warps=8,
        )
        ctx.is_bcast = is_bcast
        ctx.n = n
        ctx.post_dtype = post.dtype
        ctx.save_for_backward(u_c, po_c)
        return y

    @staticmethod
    def backward(ctx, g_sum):
        if g_sum is None:
            return None, None, None, None
        u_c, po_c = map(_prepare, ctx.saved_tensors)
        b, t, d = g_sum.shape
        m = b * t
        n = ctx.n
        g_c = _prepare(g_sum)
        d_u = torch.empty_like(u_c)
        d_post = torch.empty((b, t, n), device=g_c.device, dtype=torch.float32)
        _ihc_write_bwd_kernel[(triton.cdiv(m, 4),)](
            g_c, u_c, po_c, d_u, d_post, m, N=n, D=d, ROWS=4, SUM=True, num_warps=4,
        )
        if ctx.is_bcast:
            d_streams = (g_c.float() * float(n)).to(torch.bfloat16)
        else:
            d_streams = g_c[:, :, None, :].expand(b, t, n, d)
        return d_streams, d_u, d_post.to(ctx.post_dtype), None


# ---------------------------------------------------------------------------
# Functional Fast Entry Points
# ---------------------------------------------------------------------------

def ihc_read_pre_norm_fast(
    streams: torch.Tensor,
    projection: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    *,
    gate_eps: float = 1e-4,
    norm_eps: float = 1e-6,
    read_only: bool = False,
    streams_n: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    n = streams.shape[-2] if streams.ndim == 4 else (streams_n if streams_n is not None else projection.shape[0] // streams.shape[-1])
    args = streams, projection, scales, bias, gate_eps, norm_eps, read_only, n
    if read_only or not streams.requires_grad or not torch.is_grad_enabled():
        return FastIhcReadPreNorm.apply(*args)
    nh, post, residual = _IhcReadPreNormWithResidual.apply(*args)
    # As in ihc_read_fused, pair only this exact read and its matching write.
    post._ihc_prenorm_residual = (streams, residual)
    return nh, post


def _paired_streams(streams, post):
    edge = getattr(post, "_ihc_prenorm_residual", None)
    if edge is not None and edge[0] is streams and post.requires_grad:
        return edge[1]
    return streams


def ihc_write_and_read_pre_norm_fast(
    streams: torch.Tensor,
    update: torch.Tensor,
    post_prev: torch.Tensor,
    projection: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    *,
    gate_eps: float = 1e-4,
    norm_eps: float = 1e-6,
    read_only: bool = False,
    streams_n: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    n = streams.shape[-2] if streams.ndim == 4 else (streams_n if streams_n is not None else post_prev.shape[-1])
    return FastIhcWriteAndReadPreNorm.apply(
        _paired_streams(streams, post_prev), update, post_prev, projection, scales, bias, gate_eps, norm_eps, read_only, n
    )


def ihc_write_sum_fast(
    streams: torch.Tensor,
    update: torch.Tensor,
    post: torch.Tensor,
    *,
    streams_n: int | None = None,
) -> torch.Tensor:
    n = streams.shape[-2] if streams.ndim == 4 else (streams_n if streams_n is not None else post.shape[-1])
    return FastIhcWriteSum.apply(_paired_streams(streams, post), update, post, n)


__all__ = [
    "FastIhcReadPreNorm",
    "FastIhcWriteAndReadPreNorm",
    "FastIhcWriteSum",
    "can_use_ihc_fast_triton",
    "can_use_ihc_write_and_read_fast_triton",
    "can_use_ihc_write_sum_fast_triton",
    "ihc_read_pre_norm_fast",
    "ihc_write_and_read_pre_norm_fast",
    "ihc_write_sum_fast",
]

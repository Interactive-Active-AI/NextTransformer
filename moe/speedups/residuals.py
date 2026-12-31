"""Fused four-stream MoE residual kernels for mHC, SimpleHC, MoRE, and iHC."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flash_residuals.ops.common._primitives import _bf, _quad
from flash_residuals.ops.hc._hyper import _finalize_vec4_sum
from moe.speedups._state import _count
from moe.speedups.norm import _learned_rms_fwd, _learned_rms_grad
from moe.speedups._mhc_fast import _FourStreamRead, four_stream_maps, stream_projection
from moe.speedups._tma import _add_bf16x2


class _MhcReadRMS(torch.autograd.Function):
    """Four-stream MoE read followed by the learned block norm, paired with a deferred write."""

    @staticmethod
    def forward(ctx, streams, projection, bias, gates, iterations, gain, eps):
        weight = projection.to(streams.dtype)
        raw, rstd, pre, post, res = four_stream_maps(streams, weight, bias, gates, iterations)
        out, read, r = _mixed_read(streams, pre, gain, eps, mhc=True)
        ctx.save_for_backward(streams, weight, bias, gates, rstd, raw, pre, post, res, read, gain, r)
        ctx.iterations = iterations
        ctx.proj_dtype = projection.dtype
        ctx.set_materialize_grads(False)
        return out, streams.view_as(streams), res, post

    @staticmethod
    def backward(ctx, dy, dm, dr, dp):
        # The paired write routes its residual gradient through the alias.
        *state, read, gain, r = ctx.saved_tensors
        dh, dgain = _learned_rms_grad(read, gain, r, dy.resolve_neg())
        grads = _FourStreamRead.deferred_backward(ctx, dh, dm, dp, state)
        return *grads, dgain, None


@triton.jit
def _simple_read_dpre(X, DB0, DB1, DP, M, D: tl.constexpr, BM: tl.constexpr):
    # Preserve the raw prepare kernel's left-to-right sum of 256-channel dots.
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    live = rows < M
    for j in tl.static_range(4):
        p0 = tl.zeros((BM,), tl.float32)
        p1 = tl.zeros((BM,), tl.float32)
        for i in tl.static_range((D + 255) // 256):
            cols = i * 256 + tl.arange(0, 256)
            mask = live[:, None] & (cols < D)[None, :]
            off = rows[:, None] * D + cols[None, :]
            db0 = tl.load(DB0 + off, mask, 0.).to(tl.float32)
            db1 = tl.load(DB1 + off, mask, 0.).to(tl.float32)
            x = tl.load(X + (rows[:, None] * 4 + j) * D + cols[None, :],
                        mask, 0., eviction_policy="evict_first").to(tl.float32)
            p0 += tl.sum(x * db0, 1)
            p1 += tl.sum(x * db1, 1)
        tl.store(DP + rows * 8 + j, p0, live)
        tl.store(DP + rows * 8 + 4 + j, p1, live)


@triton.jit
def _simple_read_dx(X, W, Pre, DB0, DB1, Residual, G, Coeff, DX, DW, M,
                    D: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr, CHUNK: tl.constexpr):
    tile = tl.program_id(0)
    j = tile % 4
    d = (tile // 4) * BD + tl.arange(0, BD)
    c = tl.arange(0, 16)
    wi = (d[:, None] + j * D) * 16 + c[None, :]
    w = tl.load(W + wi).to(tl.bfloat16)
    dw = tl.zeros((BD, 16), tl.float32)
    for i in range(CHUNK):
        rows = (tl.program_id(1) * CHUNK + i) * BM + tl.arange(0, BM)
        # With complete row tiles the pipeline can issue unpredicated loads.
        live = tl.full((BM,), True, tl.int1) if M is None else rows < M
        off = (rows[:, None] * 4 + j) * D + d[None, :]
        x = tl.load(X + off, live[:, None], 0., eviction_policy="evict_first")
        g = tl.load(G + rows[:, None] * 16 + c[None, :], live[:, None], 0.)
        dw += tl.dot(tl.trans(x), g)
        dx = tl.dot(g, tl.trans(w))
        coeff = tl.load(Coeff + rows, live, 0.)[:, None]
        p0 = tl.load(Pre + rows * 8 + j, live, 0.)[:, None]
        p1 = tl.load(Pre + rows * 8 + 4 + j, live, 0.)[:, None]
        boff = rows[:, None] * D + d[None, :]
        db0 = tl.load(DB0 + boff, live[:, None], 0.).to(tl.float32)
        db1 = tl.load(DB1 + boff, live[:, None], 0.).to(tl.float32)
        res = tl.load(Residual + off, live[:, None], 0., eviction_policy="evict_first").to(tl.float32)
        # The original intermediate was BF16 between the read and projection VJPs.
        cur = _bf(res + p0 * db0 + p1 * db1)
        tl.store(DX + off, cur + dx - coeff * x.to(tl.float32), live[:, None])
    tl.atomic_add(DW + wi, dw, sem="relaxed")


@triton.jit
def _simple_basis(P, row, d, x0, x1, x2, x3):
    p0 = tl.broadcast_to(tl.load(P + row), d.shape)
    p1 = tl.broadcast_to(tl.load(P + row + 1), d.shape)
    p2 = tl.broadcast_to(tl.load(P + row + 2), d.shape)
    p3 = tl.broadcast_to(tl.load(P + row + 3), d.shape)
    # Match the contraction of the four-stream raw read. Its second
    # product is rounded in FP32 before the three multiply-adds.
    acc = tl.fma(p0, x0, p1 * x1)
    return _bf(tl.fma(p3, x3, tl.fma(p2, x2, acc)))


@triton.jit
def _simple_read_rms(X, PRE, Gain, B0, B1, R, Out, eps, D: tl.constexpr, BD: tl.constexpr):
    m = tl.program_id(0)
    d = tl.arange(0, BD)
    off = m * D + d
    x0 = tl.load(X + (m * 4) * D + d, d < D, 0.).to(tl.float32)
    x1 = tl.load(X + (m * 4 + 1) * D + d, d < D, 0.).to(tl.float32)
    x2 = tl.load(X + (m * 4 + 2) * D + d, d < D, 0.).to(tl.float32)
    x3 = tl.load(X + (m * 4 + 3) * D + d, d < D, 0.).to(tl.float32)
    b0 = _simple_basis(PRE, m * 8, d, x0, x1, x2, x3)
    b1 = _simple_basis(PRE, m * 8 + 4, d, x0, x1, x2, x3)
    tl.store(B0 + off, b0, d < D)
    tl.store(B1 + off, b1, d < D)
    gain = tl.load(Gain + d, d < D, 0.).to(tl.float32)
    r = libdevice.rsqrt(tl.sum(b0 * b0, 0) * (1.0 / D) + eps)
    tl.store(R + m, r)
    tl.store(Out + off, b0 * r * gain, d < D)


class _SimpleRead(torch.autograd.Function):
    """Two bases on four streams, optionally normalizing the attention input."""

    @staticmethod
    def forward(ctx, x, weight, alpha, bias, gain, eps):
        from flash_residuals.ops.simplehc import fast

        if gain is None:
            return fast.FastSimpleHCPrepareRaw.forward(ctx, x, weight, alpha, bias, 2)
        b, t, _, d = x.shape
        m = b * t
        raw, rstd = stream_projection(x, weight, fast._F32_EPS)
        pre = raw.new_empty((b, t, 2, 4))
        post = torch.empty_like(pre)
        dots = raw.new_empty((b, t, 2, 2))
        fast._simplehc_gating_fwd_kernel[(triton.cdiv(m, 16), 1)](
            raw, rstd, alpha, bias, pre, post, dots, m, 4, 2, 2, 16, num_warps=2,
        )
        b0 = x.new_empty((b, t, d))
        b1, h = torch.empty_like(b0), torch.empty_like(b0)
        r = torch.empty_like(rstd)
        bd = triton.next_power_of_2(d)
        _simple_read_rms[(m,)](
            x, pre, gain, b0, b1, r, h, eps, d, bd, num_warps=bd // 256, enable_fp_fusion=False,
        )
        ctx.alpha_shape, ctx.bias_shape, ctx.bias_dtype = alpha.shape, bias.shape, bias.dtype
        ctx.save_for_backward(x, weight, alpha, raw, rstd, pre, post, b0, gain, r)
        return x.view_as(x), post, dots, h, b1

    @staticmethod
    def backward(ctx, residual, dpost, ddots, db0, db1):
        from flash_residuals.ops.simplehc.fast import _simplehc_gating_bwd_kernel

        x, weight, alpha, raw, rstd, pre, post, *norm = ctx.saved_tensors
        dgain = None
        if norm:
            db0, dgain = _learned_rms_grad(*norm, db0)
        b, t, _, d = x.shape
        m = b * t
        db0, db1 = db0.contiguous(), db1.contiguous()
        dpre = torch.empty_like(pre)
        _simple_read_dpre[(m,)](x, db0, db1, dpre, m, d, 1, num_warps=1)
        params = rstd.new_zeros(weight.numel() + 20)
        dw = params[:-20].view_as(weight)
        da = params[-20:-16].view(ctx.alpha_shape)
        db = params[-16:].view(ctx.bias_shape)
        g = x.new_empty((m, 16))
        coeff = torch.empty_like(rstd)
        rows = 64 if m >= 4096 else 16
        _simplehc_gating_bwd_kernel[(triton.cdiv(m, rows), 1)](
            raw, rstd, alpha, pre, post, dpre, dpost.contiguous(), ddots.contiguous(),
            g, coeff, da, db, m, 1.0 / (4 * d), N=4, K_GRP=2, ROWS=rows, num_warps=2,
        )
        dx = torch.empty_like(x)
        bm, bd, chunk, warps, stages = 64, 64, 8, 4, 3
        _simple_read_dx[(4 * (d // bd), triton.cdiv(m, bm * chunk))](
            x, weight, pre, db0, db1, residual.contiguous(), g, coeff, dx, dw,
            None if m % (bm * chunk) == 0 else m, d, bm, bd, chunk, num_warps=warps, num_stages=stages,
        )
        return dx, dw.to(weight.dtype), da.to(alpha.dtype), db.to(ctx.bias_dtype), dgain, None


@triton.jit
def _simple_corr_bwd(A, DOTS, DB, SKIP, DA, DDOTS, M, D: tl.constexpr, BM: tl.constexpr):
    # One warp per token. Replicate ATen's BF16 sum over aligned vec4
    # inputs while adding the attention gradient from the group write.
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    valid = m < M
    scale = _bf(tl.load(DOTS + m * 4 + 2, valid, 0.))
    total = tl.zeros((BM, 128), dtype=tl.float32)
    for i in tl.static_range(D // 128):
        off = m[:, None] * D + i * 128 + tl.arange(0, 128)[None, :]
        a = tl.load(A + off, valid[:, None], 0.).to(tl.float32)
        db = tl.load(DB + off, valid[:, None], 0.).to(tl.float32)
        skip = tl.load(SKIP + off, valid[:, None], 0.).to(tl.float32)
        total += _bf(db * a)
        tl.store(DA + off, skip + _bf(scale[:, None] * db), valid[:, None])
    a0, a1, a2, a3 = _quad(total, 32)
    dot = _finalize_vec4_sum(a0, a1, a2, a3, BM)
    tl.store(DDOTS + m[:, None] * 4 + tl.arange(0, 4)[None, :],
             tl.where(tl.arange(0, 4)[None, :] == 2, dot[:, None], 0.), valid[:, None])


class _SimpleCorrection(torch.autograd.Function):
    """Return the normalized second base and the attention alias for the group write."""

    @staticmethod
    def forward(ctx, base, attention, dots, gain, eps):
        d = base.size(-1)
        m = base.numel() // d
        mixed = torch.empty_like(base)
        result = torch.empty_like(base)
        r = dots.new_empty(m)
        _learned_rms_fwd[(triton.cdiv(m, 4),)](
            base, gain, result, r, m, eps, d, triton.next_power_of_2(d), 4,
            attention, dots, mixed, enable_fp_fusion=False,
        )
        ctx.save_for_backward(mixed, gain, r, attention, dots)
        return result, attention.view_as(attention)

    @staticmethod
    def backward(ctx, dy, skip):
        mixed, gain, r, attention, dots = ctx.saved_tensors
        db, dw = _learned_rms_grad(mixed, gain, r, dy)
        da = torch.empty_like(attention)
        ddots = torch.empty_like(dots)
        _simple_corr_bwd[(triton.cdiv(r.numel(), 8),)](
            attention, dots, db, skip.contiguous(), da, ddots, r.numel(), gain.numel(), 8,
            num_warps=8, enable_fp_fusion=False,
        )
        return db, da, ddots, dw, None


@triton.jit
def _simple_write_fwd(X, P, A, B, Y, D: tl.constexpr, BD: tl.constexpr):
    # Neighbouring tiles cover the same token. Each sublayer output
    # is shared by all four stream updates.
    pid = tl.program_id(0)
    m = pid // (D // BD)
    d = pid % (D // BD) * BD + tl.arange(0, BD)
    a = tl.load(A + m * D + d).to(tl.float32)
    b = tl.load(B + m * D + d).to(tl.float32)
    for j in tl.static_range(4):
        off = (m * 4 + j) * D + d
        x = tl.load(X + off, eviction_policy="evict_first").to(tl.float32)
        p = tl.load(P + m * 8 + j)
        q = tl.load(P + m * 8 + 4 + j)
        tl.store(Y + off, x + p * a + q * b)


@triton.jit
def _simple_write_bwd(G, P, A, B, DA, DB, DP, D: tl.constexpr):
    # One warp per token, retaining the original 256-channel FP32 sums.
    m = tl.program_id(0)
    dots = ()
    for j in tl.static_range(8):
        dots += (tl.full((), 0., tl.float32),)
    for k in tl.static_range(0, D, 256):
        d = k + tl.arange(0, 256)
        off = m * D + d
        a = tl.load(A + off, eviction_policy="evict_first").to(tl.float32)
        b = tl.load(B + off, eviction_policy="evict_first").to(tl.float32)
        partials = ()
        for j in tl.static_range(4):
            g = tl.load(G + (m * 4 + j) * D + d, eviction_policy="evict_first").to(tl.float32)
            partials += (dots[2 * j] + tl.sum(g * a, 0), dots[2 * j + 1] + tl.sum(g * b, 0))
            p = tl.load(P + m * 8 + j)
            q = tl.load(P + m * 8 + j + 4)
            if j == 0:
                da = p * g
                db = q * g
            else:
                da += p * g
                db += q * g
        dots = partials
        tl.store(DA + off, da)
        tl.store(DB + off, db)
    for j in tl.static_range(4):
        tl.store(DP + m * 8 + j, dots[2 * j])
        tl.store(DP + m * 8 + j + 4, dots[2 * j + 1])


class _SimpleWrite(torch.autograd.Function):
    """Two full-width sublayer outputs applied to four contiguous streams."""

    @staticmethod
    def forward(ctx, streams, post, attention, ffn):
        from flash_residuals.ops.simplehc.fast import _check_outputs

        _check_outputs(streams, (attention, ffn), 2)
        a, b = attention.contiguous(), ffn.contiguous()
        d = a.size(-1)
        y = torch.empty_like(streams)
        _simple_write_fwd[(a.numel() // 256,)](streams, post, a, b, y, d, 256, num_warps=2)
        ctx.save_for_backward(post, a, b)
        return y

    @staticmethod
    def backward(ctx, grad):
        post, a, b = ctx.saved_tensors
        g = grad.contiguous()
        da, db, dp = torch.empty_like(a), torch.empty_like(b), torch.empty_like(post)
        d = a.size(-1)
        _simple_write_bwd[(a.numel() // d,)](g, post, a, b, da, db, dp, d, num_warps=1)
        return g, dp, da, db


@triton.jit
def _group_gate_fwd(
    PROJECTED, SCALE, BIAS, VR, VW, ALPHA, BG, SIG, GATE, EPS, M,
    MAPS: tl.constexpr, G: tl.constexpr, R: tl.constexpr, BM: tl.constexpr,
):
    # Each tile owns all channel groups for one stream. Center the small
    # matrices in registers, reusing the result across BM tokens.
    i = tl.program_id(1)
    p = i // 4
    s = i % 4
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    g = tl.arange(0, G)
    v = VR
    if MAPS == 2:
        v = tl.where(p == 0, VR, VW)
    acc = tl.full((BM, G), 0.0, tl.float32)
    for r in tl.static_range(R):
        z = tl.load(PROJECTED + m * (MAPS * (4 + R)) + MAPS * 4 + p * R + r, m < M, 0.)
        w = tl.load(v + (r * 4 + s) * G + g).to(tl.float32)
        w = w - tl.sum(w, 0) * (1. / G)
        acc = tl.fma(z[:, None], w[None, :], acc)
    bg = tl.load(BG + i * G + g).to(tl.float32)
    bg = bg - tl.sum(bg, 0) * (1. / G)
    base = tl.load(PROJECTED + m * (MAPS * (4 + R)) + i, m < M, 0.)
    base *= tl.load(SCALE + p).to(tl.float32)
    offset = acc * tl.load(ALPHA + p).to(tl.float32)
    logits = base[:, None] + offset + tl.load(BIAS + i).to(tl.float32) + bg[None, :]
    sig = tl.div_rn(tl.full((BM, G), 1., tl.float32), 1. + libdevice.exp(-logits))
    idx = ((p * M + m[:, None]) * 4 + s) * G + g[None, :]
    tl.store(SIG + idx, sig, m[:, None] < M)
    tl.store(GATE + idx, sig * (p + 1) + EPS, m[:, None] < M)


@triton.jit
def _group_gate_bwd(
    PROJECTED, SCALE, VR, VW, ALPHA, SIG, DPRE, DPOST,
    DC, DZ_PART, PARAM_PART, M,
    MAPS: tl.constexpr, G: tl.constexpr, R: tl.constexpr, BM: tl.constexpr,
):
    i = tl.program_id(1)
    p = i // 4
    s = i % 4
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    g = tl.arange(0, G)
    v = VR
    dgate = DPRE
    if MAPS == 2:
        v = tl.where(p == 0, VR, VW)
        dgate = tl.where(p == 0, DPRE, DPOST)
    idx = (m[:, None] * 4 + s) * G + g[None, :]
    sig = tl.load(SIG + p * M * 4 * G + idx, m[:, None] < M, 0.)
    grad = tl.load(dgate + idx, m[:, None] < M, 0.)
    dlogit = (grad * (p + 1)) * (1. - sig) * sig
    dc = tl.sum(dlogit, 1)
    off = m * (MAPS * 4) + i
    base = tl.load(PROJECTED + m * (MAPS * (4 + R)) + i, m < M, 0.)
    tl.store(DC + off, dc * tl.load(SCALE + p).to(tl.float32), m < M)
    # Reduce across this tile's tokens first. Slots [0:R] hold dV,
    # followed by dBG, dScale, dBias and dAlpha for this stream.
    part = PARAM_PART + (tl.program_id(0) * (4 * MAPS) + i) * ((R + 1) * G + 4)
    tl.store(part + R * G + g, tl.sum(dlogit, 0))
    tl.store(part + (R + 1) * G, tl.sum(dc * base, 0))
    tl.store(part + (R + 1) * G + 1, tl.sum(dc, 0))
    offset = tl.full((BM, G), 0., tl.float32)
    doffset = dlogit * tl.load(ALPHA + p).to(tl.float32)
    for r in tl.static_range(R):
        z = tl.load(PROJECTED + m * (MAPS * (4 + R)) + MAPS * 4 + p * R + r, m < M, 0.)
        w = tl.load(v + (r * 4 + s) * G + g).to(tl.float32)
        w = w - tl.sum(w, 0) * (1. / G)
        dz = tl.sum(doffset * w[None, :], 1)
        # Keep neighboring tokens contiguous for every stream and rank.
        tl.store(DZ_PART + (i * R + r) * M + m, dz, m < M)
        tl.store(part + r * G + g, tl.sum(doffset * z[:, None], 0))
        # Recompute the offset instead of saving another full FP32 gate tensor.
        offset = tl.fma(z[:, None], w[None, :], offset)
    da = tl.sum(tl.sum(dlogit * offset, 1), 0)
    tl.store(part + (R + 1) * G + 2, da)
    tl.store(part + (R + 1) * G + 3, 0.)


@triton.jit
def _group_param_reduce(
    PART, DS, DB, DVR, DVW, DA, DBG, TILES,
    MAPS: tl.constexpr, G: tl.constexpr, R: tl.constexpr, BLOCK: tl.constexpr,
):
    # One program per rank and stream, plus one per scalar parameter.
    # The last vector in each stream is dBG and needs the same centering as dV.
    STRIDE: tl.constexpr = (R + 1) * G + 4
    VECTORS: tl.constexpr = (R + 1) * 4
    p = tl.program_id(1)
    idx = tl.program_id(0)
    tile = tl.arange(0, BLOCK)
    base = PART + (tile * (MAPS * 4) + p * 4) * STRIDE
    if idx < VECTORS:
        r = idx // 4
        s = idx % 4
        col = tl.arange(0, G)
        ptr = base + s * STRIDE + r * G
        vals = tl.sum(tl.load(ptr[:, None] + col[None, :], tile[:, None] < TILES, 0.), 0)
        vals -= tl.sum(vals, 0) * (1. / G)
        if r < R:
            dv = DVR
            if MAPS == 2:
                dv = tl.where(p == 0, DVR, DVW)
            tl.store(dv + idx * G + col, vals)
        else:
            tl.store(DBG + (p * 4 + s) * G + col, vals)
    else:
        scalars = base + (R + 1) * G
        if idx < VECTORS + 4:
            s = idx - VECTORS
            tl.store(DB + p * 4 + s, tl.sum(tl.load(scalars + s * STRIDE + 1, tile < TILES, 0.), 0))
        else:
            offs = (idx - VECTORS - 4) * 2 + tl.arange(0, 4) * STRIDE
            totals = tl.sum(tl.load(scalars[:, None] + offs[None, :], tile[:, None] < TILES, 0.), 0)
            tl.store(tl.where(idx == VECTORS + 4, DS, DA) + p, tl.sum(totals, 0))


@triton.jit
def _group_gate_reduce(
    PART, DS, DB, DVR, DVW, DA, DBG,
    MAPS: tl.constexpr, G: tl.constexpr, R: tl.constexpr,
):
    p = tl.program_id(0)
    r = tl.program_id(1)
    s = tl.arange(0, 4)
    g = tl.arange(0, G)
    dv = DVR
    if MAPS == 2:
        dv = tl.where(p == 0, DVR, DVW)
    ptr = PART + (p * 4 + s) * ((R + 1) * G + 4)
    vals = tl.load(ptr[:, None] + r * G + g[None, :])
    # The derivative of subtracting a group mean is itself centering.
    vals -= tl.sum(vals, 1)[:, None] * (1. / G)
    if r < R:
        tl.store(dv + (r * 4 + s[:, None]) * G + g[None, :], vals)
    else:
        tl.store(DBG + (p * 4 + s[:, None]) * G + g[None, :], vals)
        scalars = ptr + (R + 1) * G
        tl.store(DS + p, tl.sum(tl.load(scalars), 0))
        tl.store(DB + p * 4 + s, tl.load(scalars + 1))
        tl.store(DA + p, tl.sum(tl.load(scalars + 2), 0))


@triton.jit
def _group_mix_fwd(X, UPDATE, GATES, OUT, G: tl.constexpr, DG: tl.constexpr, BD: tl.constexpr):
    m = tl.program_id(0)
    g = tl.arange(0, G)
    d = tl.arange(0, BD)
    off = g[:, None] * DG + d[None, :]
    mask = d[None, :] < DG
    if UPDATE is not None:
        u = tl.load(UPDATE + m * (G * DG) + off, mask, 0.).to(tl.float32)
    acc = tl.zeros((G, BD), tl.float32)
    for s in tl.static_range(4):
        row = m * 4 + s
        w = tl.load(GATES + row * G + g)
        idx = row * (G * DG) + off
        x = tl.load(X + idx, mask, 0.).to(tl.float32)
        if UPDATE is not None:
            tl.store(OUT + idx, x + w[:, None] * u, mask)
        else:
            acc += w[:, None] * x
    if UPDATE is None:
        tl.store(OUT + m * (G * DG) + off, acc, mask)


@triton.jit
def _group_mix_bwd(
    STREAMS, UPDATE, GATES, DX, DG, RESIDUAL, G: tl.constexpr, DGROUP: tl.constexpr,
    BD: tl.constexpr, WRITE: tl.constexpr,
):
    # A tile spans adjacent groups of one token, including narrow 12-channel groups.
    m = tl.program_id(0)
    g = tl.arange(0, G)
    d = tl.arange(0, BD)
    k = g[:, None] * DGROUP + d[None, :]
    live = d[None, :] < DGROUP
    u = tl.load(UPDATE + m * (G * DGROUP) + k, live, 0.).to(tl.float32)
    acc = tl.full((G, BD), 0., tl.float32)
    for s in tl.static_range(4):
        row = m * 4 + s
        idx = row * G + g
        xidx = row * (G * DGROUP) + k
        x = tl.load(STREAMS + xidx, live, 0.).to(tl.float32)
        tl.store(DG + idx, tl.sum(x * u, 1))
        if GATES is not None:
            w = tl.load(GATES + idx)
            if WRITE:
                acc += w[:, None] * x
            else:
                grad = w[:, None] * u
                if RESIDUAL is not None:
                    grad = _bf(grad) + tl.load(RESIDUAL + xidx, live, 0.).to(tl.float32)
                tl.store(DX + xidx, grad, live)
    if WRITE:
        tl.store(DX + m * (G * DGROUP) + k, acc, live)


@triton.jit
def _group_48_bwd(X, U, W, Y, DW):
    # One warp per token. Each lane processes three contiguous BF16 vectors
    # instead of masking the last quarter of a 64-channel tile.
    BG: tl.constexpr = 16
    token = tl.program_id(0)
    group = tl.arange(0, BG)
    g = token * BG + group
    d = tl.arange(0, 16)
    oi = g[:, None] * 48 + d[None, :]
    u0 = tl.load(U + oi).to(tl.float32)
    u1 = tl.load(U + oi + 16).to(tl.float32)
    u2 = tl.load(U + oi + 32).to(tl.float32)
    a0 = tl.zeros((BG, 16), tl.float32)
    a1 = tl.zeros((BG, 16), tl.float32)
    a2 = tl.zeros((BG, 16), tl.float32)
    for s in tl.static_range(4):
        i = (token * 4 + s) * BG + group
        p = X + i[:, None] * 48 + d[None, :]
        v0 = tl.load(p).to(tl.float32)
        v1 = tl.load(p + 16).to(tl.float32)
        v2 = tl.load(p + 32).to(tl.float32)
        # Match the 8-lane butterfly. Lanes 6 and 7 were zero, so the
        # first two shuffles combine chunks 0, 2, 1 in that order.
        d0 = tl.sum(tl.reshape(v0 * u0, (BG, 2, 8)), 2)
        d1 = tl.sum(tl.reshape(v1 * u1, (BG, 2, 8)), 2)
        d2 = tl.sum(tl.reshape(v2 * u2, (BG, 2, 8)), 2)
        tl.store(DW + i, tl.sum((d0 + d2) + d1, 1))
        if W is not None:
            w = tl.load(W + i)[:, None]
            a0 += w * v0
            a1 += w * v1
            a2 += w * v2
    if W is not None:
        tl.store(Y + oi, a0)
        tl.store(Y + oi + 16, a1)
        tl.store(Y + oi + 32, a2)


def _can_vectorize_groups(x, u, groups, width):
    # Match the vector layout of the padded reduction on aligned rows.
    return (groups == 16 and width == 48 and x.data_ptr() % 16 == 0 and u.data_ptr() % 16 == 0
            and torch.cuda.get_device_capability(x.device) == (9, 0))


class _GroupMix(torch.autograd.Function):
    """Route the residual through read so its identity gradient can be added in registers."""

    @staticmethod
    def forward(ctx, x, gates, update, carry):
        b, t, _, d = x.shape
        g = gates.size(-1)
        dg = d // g
        ctx.write = update is not None
        out = torch.empty_like(x) if ctx.write else x.new_empty((b, t, d))
        # Match the separate FP32 multiply and add in the grouped write.
        _group_mix_fwd[(b * t,)](
            x, update, gates, out, g, dg, triton.next_power_of_2(dg), enable_fp_fusion=not ctx.write,
        )
        ctx.save_for_backward(update if ctx.write else x, gates)
        return out, x if carry else None

    @staticmethod
    def backward(ctx, dy, residual):
        src, gates = ctx.saved_tensors
        b, t, _, g = gates.shape
        dg = src.size(-1) // g
        dx, dw = torch.empty_like(src), torch.empty_like(gates)
        dy = dy.contiguous().resolve_neg()
        x, u = (dy, src) if ctx.write else (src, dy)
        if ctx.write and _can_vectorize_groups(x, u, g, dg):
            _count("more.write_48")
            _group_48_bwd[(b * t,)](x, u, gates, dx, dw, num_warps=1)
            return dy, dw, dx, None
        _group_mix_bwd[(b * t,)](
            x, u, gates, dx, dw, residual.contiguous().resolve_neg() if residual is not None else None,
            g, dg, triton.next_power_of_2(dg), ctx.write,
        )
        return (dy, dw, dx, None) if ctx.write else (dx, dw, None, None)


def _use_group_tile(x, gates):
    g = gates.size(-1)
    return (x.size(-2) == 4 and g in (16, 32, 64) and x.size(-1) <= 1024
            and x.numel() < 2**31 and x.is_contiguous() and gates.is_contiguous()
            and gates.dtype == torch.float32)


@triton.jit
def _stream_proj_grad_kernel(
    X, GS, WEIGHT, COEFF, DY, PRE, DX, DP, RESIDUAL, M, K: tl.constexpr, C: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr, BC: tl.constexpr, CHUNK: tl.constexpr, GROUPS: tl.constexpr,
    PAD: tl.constexpr, EARLY: tl.constexpr,
):
    # Delay the read gradient until the stream and parameter gradients are
    # computed. This avoids a round trip through a full [B,T,4,D] tensor.
    D: tl.constexpr = K // 4
    k = tl.program_id(0) * BK + tl.arange(0, BK)
    c = tl.arange(0, BC)
    wi = k[:, None] * C + c[None, :]
    valid = c[None, :] < C
    if GROUPS == 1:
        valid = valid & (k[:, None] < K)
    w = tl.load(WEIGHT + wi, valid, 0.).to(tl.bfloat16)
    dw = tl.zeros((BK, BC), tl.float32)
    for i in range(CHUNK):
        m = (tl.program_id(1) * CHUNK + i) * BM + tl.arange(0, BM)
        mask = m[:, None] < M
        if GROUPS == 1:
            mask = mask & (k[None, :] < K)
        off = m[:, None] * K + k[None, :]
        if PAD:
            g = tl.load(GS + m[:, None] * BC + c[None, :], mask, 0.)
        else:
            g = tl.load(GS + m[:, None] * C + c[None, :], (m[:, None] < M) & (c[None, :] < C), 0.)
        x = tl.load(X + off, mask, 0., eviction_policy="evict_first")
        dw += tl.dot(tl.trans(x), g)
        # A single token tile completes the narrow weight gradient.
        # Let its independent atomics overlap the four-stream update.
        if EARLY:
            tl.static_assert(CHUNK == 1)
            tl.atomic_add(DP + wi, dw, valid, sem="relaxed")
        du = tl.dot(g, tl.trans(w))
        coeff = tl.load(COEFF + m, m < M, 0.)[:, None]
        if GROUPS > 1:
            # A 64-wide tile spans at most two aligned channel groups.
            # Broadcast each gate once, avoiding per-channel gathers.
            DG: tl.constexpr = D // GROUPS
            first = tl.program_id(0) * BK // DG
            ptr = PRE + m * (4 * GROUPS) + first
            gate = tl.load(ptr, m < M, 0.)[:, None]
            if DG < BK:
                other = tl.load(ptr + 1, m < M, 0.)[:, None]
                gate = tl.where(k[None, :] < (first + 1) * DG, gate, other)
            channel = tl.program_id(0) % (D // BK) * BK + tl.arange(0, BK)
            dy = tl.load(DY + m[:, None] * D + channel[None, :], mask, 0.).to(tl.float32)
            skip = tl.load(RESIDUAL + off, mask, 0., eviction_policy="evict_first")
            # The read, identity sum and projection were rounded separately.
            if PAD:
                mix = _add_bf16x2(skip, gate * dy)
                grad = _add_bf16x2(mix, du - coeff * x.to(tl.float32))
            else:
                grad = _bf(_bf(gate * dy) + skip.to(tl.float32)) + _bf(du - coeff * x.to(tl.float32))
        elif PRE is None:
            # Other MoRE layouts already accumulated the grouped read and identity gradients.
            mix = tl.load(DY + off, mask, 0., eviction_policy="evict_first").to(tl.float32)
            grad = mix + _bf(du - coeff * x.to(tl.float32))
        else:
            if D % BK == 0:
                stream = tl.program_id(0) // (D // BK)
                channel = tl.program_id(0) % (D // BK) * BK + tl.arange(0, BK)
                gate = tl.load(PRE + m * 4 + stream, m < M, 0.)[:, None]
            else:
                channel = k % D
                gate = tl.load(PRE + m[:, None] * 4 + k[None, :] // D, mask, 0.)
            dy = tl.load(DY + m[:, None] * D + channel[None, :], mask, 0.).to(tl.float32)
            # Match the BF16 stores of the separate iHC read and identity paths.
            grad = _bf(gate * dy) + du - coeff * x.to(tl.float32)
            if RESIDUAL is not None:
                grad = _bf(grad) + tl.load(RESIDUAL + off, mask, 0.).to(tl.float32)
        tl.store(DX + off, grad, mask)
    if not EARLY:
        tl.atomic_add(DP + wi, dw, valid, sem="relaxed")


def _stream_projection_bwd(x, weight, gs, coeff, dy, pre=None, residual=None, groups=1):
    k, c = weight.shape
    m = coeff.numel()
    dx = torch.empty_like(x)
    dp = coeff.new_zeros(weight.shape)
    chunk = 8 if m >= 4096 else 4
    bk = 64 if pre is not None else 128
    stages = 2 if groups > 1 else 3
    # For scalar four-stream gates the projection is narrow. A single
    # token tile per CTA frees registers for more concurrent readers.
    if (groups == 1 and pre is not None and residual is not None and c == 8
            and k % 256 == 0 and k <= 4096 and m >= 4096):
        chunk = stages = 1
    _stream_proj_grad_kernel[(triton.cdiv(k, bk), triton.cdiv(m, chunk * 64))](
        x, gs, weight, coeff, dy, pre, dx, dp, residual, m, k, c, 64, bk,
        max(16, triton.next_power_of_2(c)), chunk, groups, gs.size(-1) > c,
        chunk == 1 and torch.cuda.get_device_capability(x.device) == (9, 0), num_stages=stages,
    )
    return dx, dp


def _pad_group_grads(x, m, groups, cols):
    return (groups == 16 and cols == 24 and m >= 4096 and x.dtype == torch.bfloat16
            and torch.cuda.get_device_capability(x.device) == (9, 0))


@triton.jit
def _group_project_grads(
    PROJECTED, RSTD, DC, DZ_PART, GS, COEFF, M,
    K: tl.constexpr, MAPS: tl.constexpr, R: tl.constexpr, BM: tl.constexpr, PAD: tl.constexpr,
):
    # Keep the scalar and latent columns packed for the projection backward.
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    valid = rows < M
    C: tl.constexpr = MAPS * 4
    L: tl.constexpr = MAPS * R
    ci = rows[:, None] * C + tl.arange(0, C)[None, :]
    zi = rows[:, None] * L + tl.arange(0, L)[None, :]
    dc = tl.load(DC + ci, valid[:, None], 0.)
    # Read four contiguous slices. Preserve the left-to-right sum that
    # the original reduction used on each four-element vector.
    rid = tl.arange(0, L)
    offsets = (rid // R * (4 * R) + rid % R)[:, None] * M + rows[None, :]
    dz = tl.load(DZ_PART + offsets, valid[None, :], 0.)
    for stream in tl.static_range(1, 4):
        dz += tl.load(DZ_PART + stream * R * M + offsets, valid[None, :], 0.)
    dz = tl.trans(dz)
    pc = rows[:, None] * (C + L) + tl.arange(0, C)[None, :]
    pz = rows[:, None] * (C + L) + C + tl.arange(0, L)[None, :]
    rms = tl.load(RSTD + rows, valid, 0.)
    # Add eight zero columns here so every channel tile can load an
    # aligned 32-column row for both matrix products without repacking.
    if PAD:
        base = rows[:, None] * 32
        tl.store(GS + base + tl.arange(0, 8)[None, :], dc * rms[:, None], valid[:, None])
        tl.store(GS + base + 8 + tl.arange(0, 16)[None, :], dz * rms[:, None], valid[:, None])
        tl.store(GS + base + 24 + tl.arange(0, 8)[None, :], 0., valid[:, None])
    else:
        tl.store(GS + pc, dc * rms[:, None], valid[:, None])
        tl.store(GS + pz, dz * rms[:, None], valid[:, None])
    dot = tl.sum(dc * tl.load(PROJECTED + pc, valid[:, None], 0.), 1)
    dot += tl.sum(dz * tl.load(PROJECTED + pz, valid[:, None], 0.), 1)
    tl.store(COEFF + rows, -rms * rms * (1. / K) * dot, valid)


@triton.jit
def _read_rms(X, PRE, W, OUT, Y, R, eps, D: tl.constexpr, G: tl.constexpr, BD: tl.constexpr,
              MHC: tl.constexpr):
    # Match _learned_rms_fwd with one warp per 256 columns, up to four.
    # The stream read uses FP32 FMAs and rounds to BF16 before the norm.
    m = tl.program_id(0)
    d = tl.arange(0, BD)
    acc = tl.zeros((BD,), tl.float32)
    if MHC:
        # The vectorized mHC read contracts the first two products in
        # opposite orders for the low and high elements of each BF16 pair.
        p0 = tl.broadcast_to(tl.load(PRE + m * 4), (BD,))
        p1 = tl.broadcast_to(tl.load(PRE + m * 4 + 1), (BD,))
        x0 = tl.load(X + (m * 4) * D + d, d < D, 0.).to(tl.float32)
        x1 = tl.load(X + (m * 4 + 1) * D + d, d < D, 0.).to(tl.float32)
        acc = tl.where(d % 2 == 0, tl.fma(p1, x1, p0 * x0), tl.fma(p0, x0, p1 * x1))
    for s in tl.static_range(2 if MHC else 0, 4):
        row = m * 4 + s
        if G == 1:
            w = tl.load(PRE + row)
        else:
            # Broadcast over aligned 16-channel chunks within a group.
            chunk = tl.arange(0, BD // 16)
            gate = tl.load(PRE + row * G + chunk // (D // G // 16), chunk * 16 < D, 0.)
            w = tl.reshape(tl.broadcast_to(gate[:, None], (BD // 16, 16)), (BD,))
        x = tl.load(X + row * D + d, d < D, 0.).to(tl.float32)
        acc = tl.fma(tl.broadcast_to(w, (BD,)), x, acc)
    read = _bf(acc)
    tl.store(OUT + m * D + d, read, d < D)
    gain = tl.load(W + d, d < D, 0.).to(tl.float32)
    r = libdevice.rsqrt(tl.sum(read * read, 0) * (1.0 / D) + eps)
    tl.store(R + m, r)
    tl.store(Y + m * D + d, read * r * gain, d < D)


def _mixed_read(x, pre, gain, eps, *, mhc=False):
    from flash_residuals.ops.ihc.fused import _ihc_read_mix_fwd

    b, t, _, d = x.shape
    m = b * t
    groups = pre.size(-1) if pre.ndim == 4 else 1
    out = x.new_empty((b, t, d))
    if gain is not None:
        _count("stream.read_rms")
        read = torch.empty_like(out)
        r = x.new_empty(m, dtype=torch.float32)
        bd = triton.next_power_of_2(d)
        _read_rms[(m,)](x, pre, gain, read, out, r, eps, d, groups, bd, mhc,
                         num_warps=max(1, bd // 256), enable_fp_fusion=False)
        return out, read, r
    if groups == 1:
        _ihc_read_mix_fwd(x, pre, out, 256)
    else:
        dg = d // groups
        _group_mix_fwd[(m,)](x, None, pre, out, groups, dg, triton.next_power_of_2(dg))
    return out, None, None


class _GroupGates(torch.autograd.Function):
    """Four-stream MoRE gates with one packed projection and FP32 coefficients."""

    @staticmethod
    def forward(ctx, x, proj, u, scales, bias, vr, vw, alpha, bg, eps, norm_eps, deferred, gain, rms_eps):
        b, t, n, d = x.shape
        maps = scales.numel()
        rank = u.numel() // (n * d * maps)
        groups = bg.numel() // (maps * n)
        weight = torch.cat((proj.to(x.dtype), u.view(n * d, maps * rank).to(x.dtype)), dim=1)
        projected, rstd = stream_projection(x, weight, norm_eps, scale=True)
        gates = projected.new_empty((maps, b, t, n, groups))
        sig = torch.empty_like(gates)
        # Keep the 16-group tile in one warp on sm_90.
        single_warp = groups == 16 and torch.cuda.get_device_capability(x.device) == (9, 0)
        bm, warps = (16, 1) if single_warp else (32, 4)
        _group_gate_fwd[(triton.cdiv(b * t, bm), maps * n)](
            projected, scales, bias, vr, vw, alpha, bg, sig, gates, eps,
            b * t, maps, groups, rank, bm, num_warps=warps, enable_fp_fusion=False,
        )
        pre = gates[0]
        post = gates[1] if maps == 2 else None
        if deferred:
            _count("more.deferred")
            out, read, r = _mixed_read(x, pre, gain, rms_eps)
        else:
            out, read, r = pre, None, None
        ctx.save_for_backward(x, weight, projected, rstd, scales, bias, vr, vw, alpha, bg, sig,
                              pre if deferred else None, read, gain, r)
        ctx.proj_dtype, ctx.u_dtype, ctx.u_shape = proj.dtype, u.dtype, u.shape
        return out, post, x

    @staticmethod
    def backward(ctx, dpre, dpost, mix):
        x, weight, projected, rstd, scales, bias, vr, vw, alpha, bg, sig, pre, read, gain, r = ctx.saved_tensors
        dgain = None
        if gain is not None:
            dpre, dgain = _learned_rms_grad(read, gain, r, dpre.resolve_neg())
        maps, b, t, n, groups = sig.shape
        if pre is not None:
            # Only the per-group dot products are needed before the projection VJP.
            dy = dpre.contiguous().resolve_neg()
            dpre = torch.empty_like(pre)
            dg = x.size(-1) // groups
            if _can_vectorize_groups(x, dy, groups, dg):
                _count("more.read_48")
                _group_48_bwd[(b * t,)](x, dy, None, None, dpre, num_warps=1)
            else:
                _group_mix_bwd[(b * t,)](
                    x, dy, None, None, dpre, None, groups, dg, triton.next_power_of_2(dg), False, num_warps=1,
                )
        rank = projected.size(-1) // maps - n
        # For narrow groups a warp can own all the token reductions.
        # Wider groups need more lanes to bound register pressure.
        bm = 64 if groups == 16 else 32
        tiles = triton.cdiv(b * t, bm)
        dc = projected.new_empty((b * t, maps * n))
        dz_part = projected.new_empty((maps, n, rank, b * t))
        part = projected.new_empty((tiles, maps * n, (rank + 1) * groups + 4))
        _group_gate_bwd[(tiles, maps * n)](
            projected, scales, vr, vw, alpha, sig,
            dpre.contiguous().resolve_neg(), dpost.contiguous().resolve_neg() if maps == 2 else None,
            dc, dz_part, part, b * t, maps, groups, rank, bm, num_warps=1 if groups == 16 else 4,
        )
        ds, db, dvr, da, dbg = map(torch.empty_like, (scales, bias, vr, alpha, bg))
        dvw = torch.empty_like(vw) if maps == 2 else None
        if groups == 16 and tiles <= 256 and ds.dtype == da.dtype:
            _count("more.param_reduce")
            _group_param_reduce[(4 * (rank + 1) + 6, maps)](
                part, ds, db, dvr, dvw, da, dbg, tiles,
                maps, groups, rank, triton.next_power_of_2(tiles), num_warps=4,
            )
        else:
            _group_gate_reduce[(maps, rank + 1)](
                part.sum(0), ds, db, dvr, dvw, da, dbg, maps, groups, rank,
            )
        pad = pre is not None and _pad_group_grads(x, b * t, groups, weight.size(1))
        gs = x.new_empty((b * t, 32) if pad else projected.shape)
        coeff = torch.empty_like(rstd)
        _group_project_grads[(triton.cdiv(b * t, 32),)](
            projected, rstd, dc, dz_part, gs, coeff, b * t, weight.size(0), maps, rank, 32, pad,
        )
        if pre is not None:
            dx, dp = _stream_projection_bwd(x, weight, gs, coeff, dy, pre, mix.contiguous().resolve_neg(), groups)
        else:
            dx, dp = _stream_projection_bwd(x, weight, gs, coeff, mix.contiguous().resolve_neg())
        proj = dp[:, :maps * n].to(ctx.proj_dtype)
        du = dp[:, maps * n:].to(ctx.u_dtype).reshape(ctx.u_shape)
        return dx, proj, du, ds, db, dvr, dvw, da, dbg, None, None, None, dgain, None


@triton.jit
def _scalar_gates(
    RAW, RSTD, SCALE, BIAS, SIG, PRE, POST, M, EPS,
    MAPS: tl.constexpr, BM: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, 4)
    valid = rows < M
    rms = tl.load(RSTD + rows, valid, 0.)
    for p in tl.static_range(MAPS):
        idx = rows[:, None] * (MAPS * 4) + 4 * p + cols[None, :]
        raw = tl.load(RAW + idx, valid[:, None], 0.)
        scale = tl.load(SCALE + p).to(tl.float32)
        bias = tl.load(BIAS + p * 4 + cols).to(tl.float32)
        logit = raw * rms[:, None] * scale + bias[None, :]
        sig = tl.div_rn(tl.full((BM, 4), 1., tl.float32), 1. + libdevice.exp(-logit))
        tl.store(SIG + idx, sig, valid[:, None])
        if p == 0:
            tl.store(PRE + rows[:, None] * 4 + cols[None, :], sig + EPS, valid[:, None])
        else:
            tl.store(POST + rows[:, None] * 4 + cols[None, :], 2. * sig + EPS, valid[:, None])


@triton.jit
def _scalar_gates_bwd(
    RAW, RSTD, SCALE, SIG, DPRE, DPOST, GS, COEFF, PART, M,
    K: tl.constexpr, MAPS: tl.constexpr, BM: tl.constexpr,
):
    tile = tl.program_id(0)
    rows = tile * BM + tl.arange(0, BM)
    cols = tl.arange(0, 4)
    valid = rows < M
    rms = tl.load(RSTD + rows, valid, 0.)
    dot = tl.full((BM,), 0., tl.float32)
    for p in tl.static_range(MAPS):
        idx = rows[:, None] * (MAPS * 4) + 4 * p + cols[None, :]
        raw = tl.load(RAW + idx, valid[:, None], 0.)
        scale = tl.load(SCALE + p).to(tl.float32)
        sig = tl.load(SIG + idx, valid[:, None], 0.)
        if p == 0:
            grad = tl.load(DPRE + rows[:, None] * 4 + cols[None, :], valid[:, None], 0.)
        else:
            grad = 2. * tl.load(DPOST + rows[:, None] * 4 + cols[None, :], valid[:, None], 0.)
        dlin = grad * sig * (1. - sig)
        normed = raw * rms[:, None]
        dl = dlin * scale
        tl.store(GS + idx, dl * rms[:, None], valid[:, None])
        dot += tl.sum(dl * normed, 1)
        tl.store(PART + tile * (5 * MAPS) + p, tl.sum(tl.sum(dlin * normed, 1), 0))
        tl.store(PART + tile * (5 * MAPS) + MAPS + 4 * p + cols, tl.sum(dlin, 0))
    # Keep FastIhcRead's coefficient convention for the shared K3 kernel.
    tl.store(COEFF + rows, -rms * rms * (1. / K) * dot, valid)


@triton.jit
def _scalar_gate_reduce(PART, DS, DB, TILES, MAPS: tl.constexpr, BLOCK: tl.constexpr):
    # One column per program, accumulating the per-tile gate derivatives
    # in FP32. Only the final store rounds to the parameter dtype.
    col = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    partial = tl.load(PART + rows * (5 * MAPS) + col, rows < TILES, 0.)
    value = tl.sum(partial, 0)
    if col < MAPS:
        tl.store(DS + col, value)
    else:
        tl.store(DB + col - MAPS, value)


@triton.jit
def _scalar_read_dpre(X, DY, DPRE, M, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr):
    # Match the chunked FP32 reductions in the four-stream iHC read.
    m = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    for s in tl.static_range(4):
        dot = tl.zeros((ROWS,), tl.float32)
        for start in range(0, D, BD):
            d = start + tl.arange(0, BD)
            mask = (m[:, None] < M) & (d[None, :] < D)
            dy = tl.load(DY + m[:, None] * D + d[None, :], mask, 0.).to(tl.float32)
            x = tl.load(X + (m[:, None] * 4 + s) * D + d[None, :], mask, 0.).to(tl.float32)
            dot += tl.sum(x * dy, 1)
        tl.store(DPRE + m * 4 + s, dot, m < M)


class _ScalarWrite(torch.autograd.Function):
    """One CTA per token, with a single warp for all four gate gradients."""

    @staticmethod
    def forward(ctx, streams, update, post):
        from flash_residuals.ops.gated.fused import _gated_write_fwd_kernel

        b, t, _, d = streams.shape
        out = torch.empty_like(streams)
        _gated_write_fwd_kernel[(b * t, 1)](
            streams, update, post, out, None, b * t, 4, d, 1, triton.next_power_of_2(d), num_warps=4,
        )
        ctx.save_for_backward(update, post)
        return out

    @staticmethod
    def backward(ctx, dy):
        from flash_residuals.ops.gated.fused import _gated_write_bwd_kernel

        update, post = ctx.saved_tensors
        b, t, d = update.shape
        du, dp = torch.empty_like(update), torch.empty_like(post)
        # Keep the original 256-column reduction and one warp per row.
        _gated_write_bwd_kernel[(b * t,)](
            dy.contiguous().resolve_neg(), update, post, du, dp, b * t, 4, d, 1, 256, num_warps=1,
        )
        return dy, du, dp


class _ScalarRead(torch.autograd.Function):
    """Four-stream iHC with scalar gate formation and its VJP each in one launch."""

    @staticmethod
    def forward(ctx, x, proj, scales, bias, eps, norm_eps, carry, gain, rms_eps):
        b, t, n, d = x.shape
        m, maps = b * t, scales.numel()
        raw, rstd = stream_projection(x, proj, norm_eps)
        sig = torch.empty_like(raw)
        pre = raw.new_empty((b, t, n))
        post = torch.empty_like(pre) if maps == 2 else None
        _scalar_gates[(triton.cdiv(m, 64),)](
            raw, rstd, scales, bias, sig, pre, post, m, eps, maps, 64, enable_fp_fusion=False,
        )
        out, read, r = _mixed_read(x, pre, gain, rms_eps)
        ctx.save_for_backward(x, proj, scales, bias, sig, pre, raw, rstd, read, gain, r)
        return out, post, x if carry else None

    @staticmethod
    def backward(ctx, dy, dpost, residual):
        x, proj, scales, bias, sig, pre, raw, rstd, read, gain, r = ctx.saved_tensors
        dgain = None
        if gain is not None:
            dy, dgain = _learned_rms_grad(read, gain, r, dy.resolve_neg())
        b, t, n, d = x.shape
        m, maps, k = b * t, scales.numel(), n * d
        dy = dy.contiguous().resolve_neg()
        dpre = torch.empty_like(pre)
        _scalar_read_dpre[(m,)](x, dy, dpre, m, d, 1, 256, num_warps=1)
        gs = x.new_empty(raw.shape)
        coeff = torch.empty_like(rstd)
        tiles = triton.cdiv(m, 64)
        part = raw.new_empty((tiles, 5 * maps))
        _scalar_gates_bwd[(tiles,)](
            raw, rstd, scales, sig, dpre, dpost.contiguous().resolve_neg() if maps == 2 else None,
            gs, coeff, part, m, k, maps, 64,
        )
        dx, dp = _stream_projection_bwd(
            x, proj, gs, coeff, dy, pre, residual.contiguous().resolve_neg() if residual is not None else None,
        )
        if tiles <= 1024:
            ds, db = torch.empty_like(scales), torch.empty_like(bias)
            _scalar_gate_reduce[(5 * maps,)](
                part, ds, db, tiles, maps, triton.next_power_of_2(tiles), num_warps=1,
            )
        else:
            params = part.sum(0)
            ds, db = params[:maps].to(scales.dtype), params[maps:].to(bias.dtype)
        return dx, dp.to(proj.dtype), ds, db, None, None, None, dgain, None

"""Bit-exact fused Triton kernels for Manifold-Constrained Hyper-Connections (PR #113)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flash_residuals.ops.common._primitives import _bf, _block_tree, _dot_lanes, _mul_rz, _rms_fwd
from flash_residuals.ops.hc import _hyper

from flash_residuals.ops.hc._hyper import (
    HyperWrite,
    MhcReadMix,
    NormProj,
    SinkhornKnopp,
)
from flash_residuals.ops.hc.fused import can_use_hc_write_triton, hc_write_fused
from flash_residuals.utils.precision import MAX_ROW, is_cuda_bf16
from .fast import _launch_mhc, _pack24


@triton.jit
def _rms_bwd_add_kernel(
    G, X, RSTD, SKIP, DX, N: tl.constexpr, ROUNDS: tl.constexpr,
):
    """One token per block, with the same lane groups and rounding as _rms_bwd."""
    row = tl.program_id(0)
    base = row.to(tl.int64) * N + tl.arange(0, 512)[None, :]
    rstd = tl.load(RSTD + row)
    r = tl.full((1, 128), 1.0, tl.float32) * rstd
    acc = tl.zeros((1, 128), tl.float32)
    xs = ()
    gs = ()
    for i in tl.static_range(ROUNDS):
        x = tl.load(X + base + 512 * i)
        g = tl.load(G + base + 512 * i)
        xs += (x,)
        gs += (g,)
        acc = _dot_lanes(g.to(tl.float32), x.to(tl.float32), r, acc, 128)

    stat = _block_tree(acc, 128)
    width: tl.constexpr = N * 1.0
    scale = tl.div_rn(1., width) * rstd
    for i in tl.static_range(ROUNDS):
        offset = base + 512 * i
        x = xs[i].to(tl.float32)
        g = gs[i].to(tl.float32)
        f = width * g - libdevice.mul_rn(x * rstd, tl.broadcast_to(stat[:, None], (1, 512)))
        # Autograd adds two BF16 gradients, so round the norm branch first.
        skip = tl.load(SKIP + offset).to(tl.float32)
        tl.store(DX + offset, (_bf(f * scale) + skip).to(tl.bfloat16))


@triton.jit
def _composite_sum4(acc, L: tl.constexpr):
    # A lane accumulates four distinct columns, then folds them in order.
    ev, od = tl.split(tl.reshape(acc, (L, 2, 2)))
    v0, v2 = tl.split(ev)
    v1, v3 = tl.split(od)
    total = ((v0 + v1) + v2) + v3
    if L == 512:
        for level in tl.static_range(4):
            total = tl.sum(tl.reshape(total, (2, 256 >> level)), axis=0)
    for level in tl.static_range(5):
        total = tl.sum(tl.reshape(total, (16 >> level, 2)), axis=1)
    return tl.sum(total, axis=0)


@triton.jit
def _composite_rms_fwd(X, Y, RSTD, EPS, N: tl.constexpr):
    """Match the vectorized ATen mean reduction used by composite RMSNorm."""
    # With 256 or more values per lane, ATen combines 16 warps per row.
    L: tl.constexpr = 512 if N > 8160 else 32
    row = tl.program_id(0)
    base = row.to(tl.int64) * N + tl.arange(0, 4 * L)
    xs = ()
    acc = tl.zeros((4 * L,), tl.float32)
    for i in tl.static_range((N + 4 * L - 1) // (4 * L)):
        valid = i * (4 * L) + tl.arange(0, 4 * L) < N
        x = tl.load(X + base + i * (4 * L), valid, 0.)
        xs += (x,)
        acc += x.to(tl.float32) * x.to(tl.float32)
    r = libdevice.rsqrt(_composite_sum4(acc, L) * (1.0 / N) + EPS)
    tl.store(RSTD + row, r)
    if Y is not None:
        for i in tl.static_range((N + 4 * L - 1) // (4 * L)):
            y = (xs[i].to(tl.float32) * r).to(tl.bfloat16)
            valid = i * (4 * L) + tl.arange(0, 4 * L) < N
            tl.store(Y + base + i * (4 * L), y, valid)


@triton.jit
def _composite_rms_bwd(X, G, RSTD, SKIP, DX, N: tl.constexpr, TILE: tl.constexpr):
    L: tl.constexpr = 512 if N > 8160 else 32
    row = tl.program_id(0)
    base = row.to(tl.int64) * N + tl.arange(0, 4 * L)
    acc = tl.zeros((4 * L,), tl.float32)
    for i in tl.range(N // (4 * L), loop_unroll_factor=4):
        offset = base + i * (4 * L)
        x = tl.load(X + offset).to(tl.float32)
        g = tl.load(G + offset).to(tl.float32)
        acc += g * x
    if N % (4 * L) != 0:
        # ATen adds complete vec4s to their original lanes, then folds
        # the four accumulators. Only a subset of lanes have a final vec4.
        tail: tl.constexpr = N - N % (4 * L)
        valid = tail + tl.arange(0, 4 * L) < N
        x = tl.load(X + base + tail, valid, 0.).to(tl.float32)
        g = tl.load(G + base + tail, valid, 0.).to(tl.float32)
        acc += g * x
    r = tl.load(RSTD + row)
    dr = _composite_sum4(acc, L) * (-0.5 * (r * r * r))
    scale = dr * (1.0 / N)
    for i in tl.static_range((N + TILE - 1) // TILE):
        off = row.to(tl.int64) * N + tl.arange(0, TILE) + i * TILE
        live = tl.arange(0, TILE) + i * TILE < N
        x = tl.load(X + off, live, 0.).to(tl.float32)
        g = tl.load(G + off, live, 0.).to(tl.float32)
        z = _bf(g * r + scale * (2.0 * x))
        if SKIP is not None:
            z += tl.load(SKIP + off, live, 0., eviction_policy="evict_first").to(tl.float32)
        tl.store(DX + off, z.to(tl.bfloat16), live, eviction_policy="evict_first")


@triton.jit
def _project_grad_tile(g, WT, c, col, K: tl.constexpr):
    wt = tl.load(WT + c[:, None] * K + col[None, :])
    return _bf(tl.dot(g, wt, out_dtype=tl.float32))


@triton.jit
def _panel_bounds(ACTIVE, r, g, K: tl.constexpr):
    """Trim leading and trailing empty 128-feature panels, in original order."""
    if ACTIVE is None:
        return 0, K // 128
    else:
        # A positive finite inverse RMS certifies that all X elements
        # are finite. Keep zero products with NaNs and infinities intact.
        valid = tl.min(((r > 0.) & (r < float("inf"))).to(tl.int32)) != 0
        if g is not None:
            g_max = tl.max(tl.abs(g).to(tl.int16, bitcast=True))
            valid = valid & (g_max < 0x7f80)
        tl.static_assert(K % 128 == 0 and K <= 8192)
        idx = tl.arange(0, 64)
        magnitude = tl.load(ACTIVE + idx, idx < K // 128, 0)
        used = magnitude != 0
        if g is not None:
            # A tile with a zero upstream gradient can drop every finite
            # weight panel. Nonfinite weights must still contribute.
            used = used & ((g_max != 0) | (magnitude >= 0x7f80))
        first = tl.min(tl.where(used, idx, K // 128), 0)
        end = tl.max(tl.where(used, idx + 1, 0), 0)
        return tl.where(valid, tl.minimum(first, end), 0), tl.where(valid, end, K // 128)


@triton.jit
def _grad_panels(G, RSTD, ACTIVE, BOUNDS, K: tl.constexpr, BM: tl.constexpr, EXCEPTIONS):
    # One half-open interval per token tile. The RMS statistic
    # and all its feature tiles consume the same interval.
    pid = tl.program_id(0)
    row = pid * BM + tl.arange(0, BM)
    c = tl.arange(0, 32)
    g = tl.load(G + row[:, None] * 24 + c[None, :], c[None, :] < 24, 0.)
    first, end = _panel_bounds(ACTIVE, tl.load(RSTD + row), g, K)
    if EXCEPTIONS is not None:
        # The private 4-stream mix produces one flag per 512 features.
        tl.static_assert(K % 2048 == 0 and K <= 8192)
        count: tl.constexpr = BM * (K // 2048)
        idx = tl.arange(0, BM * 4)
        flags = tl.load(EXCEPTIONS + pid * count + idx, idx < count, 0)
        end = tl.where((end == 0) & (tl.max(flags, 0) != 0), K // 128, end)
    tl.store(BOUNDS + pid * 2, first)
    tl.store(BOUNDS + pid * 2 + 1, end)


@triton.jit
def _project_rms_scale(X, G, WT, RSTD, SCALE, K: tl.constexpr, BM: tl.constexpr, BOUNDS):
    """Recompute 24-channel dFlat in the same 128-column order as composite RMS."""
    pid = tl.program_id(0)
    row = pid * BM + tl.arange(0, BM)
    if BOUNDS is not None:
        first = tl.load(BOUNDS + pid * 2)
        end = tl.load(BOUNDS + pid * 2 + 1)
        if end == 0:
            # The empty sum is +0 before the negative rsqrt derivative.
            zero = tl.full((BM,), -2147483648, tl.int32).to(tl.float32, bitcast=True)
            tl.store(SCALE + row, zero)
            return
    else:
        first, end = 0, K // 128
    c = tl.arange(0, 32)
    g = tl.load(G + row[:, None] * 24 + c[None, :], mask=c[None, :] < 24, other=0.)
    acc = tl.zeros((BM, 128), tl.float32)
    for i in range(first, end):
        col = i * 128 + tl.arange(0, 128)
        x = tl.load(X + row[:, None] * K + col[None, :], eviction_policy="evict_first")
        acc += _project_grad_tile(g, WT, c, col, K) * x.to(tl.float32)

    # ATen first folds each lane's four independent accumulators in order.
    ev, od = tl.split(tl.reshape(acc, (BM, 32, 2, 2)))
    v0, v2 = tl.split(ev)
    v1, v3 = tl.split(od)
    total = ((v0 + v1) + v2) + v3
    for level in tl.static_range(5):
        total = tl.sum(tl.reshape(total, (BM, 16 >> level, 2)), axis=2)
    r = tl.load(RSTD + row)
    dr = tl.reshape(total, (BM,)) * (-0.5 * (r * r * r))
    tl.store(SCALE + row, dr * (1.0 / K))


@triton.jit
def _dflat_rows(G, W, OUT, K: tl.constexpr, BK: tl.constexpr, PACKED: tl.constexpr,
                X, RSTD, SCALE, SKIP, row, PANELS: tl.constexpr):
    c = tl.arange(0, 32)
    g = tl.load(G + row[:, None] * 24 + c[None, :], mask=c[None, :] < 24, other=0.)
    if X is not None:
        r = tl.load(RSTD + row)
        s = tl.load(SCALE + row)
    for i in range(PANELS):
        col = (tl.program_id(0) * PANELS + i) * BK + tl.arange(0, BK)
        if PACKED:
            out = _project_grad_tile(g, W, c, col, K)
        else:
            w = tl.load(W + col[:, None] * 24 + c[None, :], mask=c[None, :] < 24, other=0.)
            out = tl.dot(g, tl.trans(w), out_dtype=tl.float32)
        off = row[:, None] * K + col[None, :]
        if X is not None:
            x = tl.load(X + off, eviction_policy="evict_first").to(tl.float32)
            out = _bf(out * r[:, None] + s[:, None] * (2.0 * x))
            if SKIP is not None:
                out += tl.load(SKIP + off, eviction_policy="evict_first").to(tl.float32)
            tl.store(OUT + off, out.to(tl.bfloat16), eviction_policy="evict_first")
        else:
            tl.store(OUT + off, out.to(tl.bfloat16))


@triton.jit
def _projection_dflat(G, W, OUT, K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
                      PACKED: tl.constexpr, X, RSTD, SCALE, SKIP, BOUNDS, PRIVATE: tl.constexpr):
    """Form BF16 dFlat, optionally applying composite RMS backward in registers."""
    # Finish near row zero to reuse activations in subsequent kernels.
    pid = tl.num_programs(1) - 1 - tl.program_id(1)
    row = pid * BM + tl.arange(0, BM)
    # The private mix owns the destination. Pair two 32-token scale
    # groups and reuse dLogits for four consecutive 128-column products.
    panels: tl.constexpr = 4 if PRIVATE else 1
    if BOUNDS is not None:
        if PRIVATE:
            tl.static_assert(BM == 64 and K % (4 * BK) == 0)
            left = tl.load(BOUNDS + pid * 4 + 1)
            right = tl.load(BOUNDS + pid * 4 + 3)
            if (left | right) == 0:
                return
            if (left == 0) | (right == 0):
                # Only touch the active half. The other half already holds
                # a skip that passed the signed-zero and nonfinite checks.
                first = pid * BM + tl.where(left == 0, 32, 0)
                half = first + tl.arange(0, 32)
                _dflat_rows(G, W, OUT, K, BK, PACKED, X, RSTD, SCALE, SKIP, half, panels)
                return
        else:
            # A public gradient must still materialize the zero or skip.
            if tl.load(BOUNDS + pid * 2 + 1) == 0:
                col = tl.program_id(0) * BK + tl.arange(0, BK)
                off = row[:, None] * K + col[None, :]
                z = tl.zeros((BM, BK), tl.float32)
                if SKIP is not None:
                    z += tl.load(SKIP + off, eviction_policy="evict_first").to(tl.float32)
                tl.store(OUT + off, z.to(tl.bfloat16), eviction_policy="evict_first")
                return
    _dflat_rows(G, W, OUT, K, BK, PACKED, X, RSTD, SCALE, SKIP, row, panels)


def _dflat24(g, w, packed, x=None, rstd=None, skip=None, wt=None, active=None, out=None, exceptions=None,
             private=False):
    m, k = g.shape[0], w.shape[0]
    bm = 32 if packed else 64
    if private and x is not None:
        assert exceptions is not None and active is not None
        assert out is skip and skip is not None and out.is_contiguous()
    if out is None:
        out = g.new_empty((m, k))
    scale = bounds = None
    if active is not None:
        bounds = g.new_empty((m // bm, 2), dtype=torch.int32)
        _launch_mhc(
            _grad_panels, (m // bm,),
            g, rstd, active, bounds, k, bm, exceptions, num_warps=4,
        )
    if packed:
        w = wt if wt is not None else _pack24(w)
        if x is not None:
            scale = torch.empty_like(rstd)
            # Four 128-thread CTAs per Hopper SM hide the latency of the
            # ordered reduction, even with a runtime panel interval.
            options = {"maxnreg": 128} if bounds is not None else {}
            _launch_mhc(
                _project_rms_scale, (m // bm,),
                x, g, w, rstd, scale, k, bm, bounds,
                num_warps=4, num_stages=4, enable_fp_fusion=False, **options,
            )
    # Leave the ATen-ordered scale reduction at 32 rows. Only the
    # independent final products can use a 64-row Hopper warp group.
    rows, cols = (64, 512) if private else (bm, 128)
    _launch_mhc(
        _projection_dflat, (k // cols, m // rows),
        g, w, out, k, rows, 128, packed, x, rstd, scale, skip, bounds, private,
        num_warps=4, num_stages=2 if private else 3, enable_fp_fusion=False,
    )
    return out


_DFLAT_EXACT = {}


def _can_dflat24(g, w, packed, private=False):
    m, c = g.shape
    k = w.shape[0]
    # Full tiles only, with a legal grid.y and 32-bit element offsets.
    if not (
        c == 24 and m >= 4096 and m % 64 == 0 and k % 128 == 0
        and (not private or (packed and k % 512 == 0))
        and m // (32 if packed else 64) <= 65535 and m * k < 2**31
        and w.data_ptr() % 16 == 0 and g.data_ptr() % 16 == 0
    ):
        return False
    key = (m, k, g.device, packed, private)
    if key not in _DFLAT_EXACT and not torch.cuda.is_current_stream_capturing():
        # Private products also use a 32-row tile for a half-active pair.
        if private and not _can_dflat24(g, w, packed):
            return False
        # Verify the selected tile and layout against the device's BF16 GEMM.
        _hyper._cached_probe(_DFLAT_EXACT, key, lambda: _hyper._probe_bmm_matches(
            g.shape, w.shape, g.device, 227, lambda a, b: a @ b.T,
            lambda a, b: _dflat24(a, b, packed, private=private),
        ))
    return _DFLAT_EXACT.get(key, False)


@triton.jit
def _normalized_mm24(
    X, RSTD, WT, OUT, M: tl.constexpr, K: tl.constexpr,
    DWEIGHT: tl.constexpr, UNROLL: tl.constexpr, ACTIVE=None,
):
    """Project normalized activations, rounding each BF16 tile exactly once."""
    row = tl.program_id(0) * 64 + tl.arange(0, 64)
    c = tl.arange(0, 32)
    if DWEIGHT:
        # Every parameter needs its gradient, including empty panels.
        first, end = 0, K // 128
        acc = tl.zeros((32, 64), tl.float32)
    else:
        r = tl.load(RSTD + row)[:, None]
        first, end = _panel_bounds(ACTIVE, r, None, K)
        acc = tl.zeros((64, 32), tl.float32)

    for i in tl.range(first, end, loop_unroll_factor=UNROLL):
        col = i * 128 + tl.arange(0, 128)
        wt = tl.load(WT + c[:, None] * K + col[None, :])
        if DWEIGHT:
            # Form G.T @ normalized_X so both operands stay contiguous.
            x = tl.load(X + col[:, None] * M + row[None, :])
            r = tl.load(RSTD + col)[:, None]
            acc = tl.dot(wt, (x.to(tl.float32) * r).to(tl.bfloat16), acc=acc)
        else:
            x = tl.load(X + row[:, None] * K + col[None, :])
            acc = tl.dot((x.to(tl.float32) * r).to(tl.bfloat16), tl.trans(wt), acc=acc)

    if DWEIGHT:
        # Round at the BF16 matrix product boundary even with FP32 parameters.
        result = _bf(tl.trans(acc))
    else:
        result = acc.to(tl.bfloat16)
    tl.store(OUT + row[:, None] * 24 + c[None, :], result, mask=c[None, :] < 24)


def _normalized_projection(x, rstd, wt, dweight=False, dtype=torch.bfloat16, active=None):
    k = wt.shape[1]
    m = x.numel() // k
    out = x.new_empty((m, 24), dtype=dtype)
    # On Hopper, a single wave of dWeight tiles benefits from pipelining
    # pairs of 128-token panels. Both MMAs update the same FP32 accumulator
    # in order, keeping the BF16 GEMM boundary and reduction tree intact.
    paired = dweight and m <= 8192 and k % 256 == 0 and torch.cuda.get_device_capability(x.device)[0] == 9
    _launch_mhc(
        _normalized_mm24, (m // 64,),
        x, rstd, wt, out, m, k, dweight, 2 if paired else 1, active,
        num_warps=4, num_stages=5 if dweight and not paired else 4,
    )
    return out


_NORM_MM_EXACT = {}


def _probe_normalized_mm(m, k, device):
    # BLAS can split the reduction depending on shape and operand strides.
    # Test both products with contiguous BF16 operands and a unit row scale.
    gen = torch.Generator(device=device).manual_seed(563)
    x = torch.randn((m, k), device=device, dtype=torch.bfloat16, generator=gen)
    x[0].zero_()
    x[:, 0].zero_()
    rstd = torch.ones(m, device=device, dtype=torch.float32)
    w = _hyper._wide_bf16((k, 24), device, gen)
    g = _hyper._wide_bf16((m, 24), device, gen)
    gt = _pack24(g)
    dp = x.T @ g
    active = w.new_empty(k // 128, dtype=torch.int32)
    wt = _pack24(w, active)
    return (
        _hyper._bits_equal(x @ w, _normalized_projection(x, rstd, wt, active=active))
        and _hyper._bits_equal(dp, _normalized_projection(x, rstd, gt, dweight=True))
        and _hyper._bits_equal(dp.float(), _normalized_projection(x, rstd, gt, dweight=True, dtype=torch.float32))
    )


def _can_normalized_mm(m, w):
    k, c = w.shape
    if not (
        c == 24 and 5632 <= k <= 8192 and k % 128 == 0 and m >= 8192 and m % 128 == 0
        and m * k < 2**31 and w.is_contiguous() and w.data_ptr() % 16 == 0
        and torch.cuda.get_device_capability(w.device)[0] >= 9
    ):
        return False
    key = (m, k, w.device)
    if key not in _NORM_MM_EXACT and not torch.cuda.is_current_stream_capturing():
        _hyper._cached_probe(_NORM_MM_EXACT, key, lambda: _probe_normalized_mm(*key))
    return _NORM_MM_EXACT.get(key, False)


class _ReadMaps(torch.autograd.Function):
    """Fuse exact projection and gating backward, routing the mix gradient into RMS."""

    @staticmethod
    def forward(ctx, streams, projection, bias, gates, iterations, for_mix, canon0):
        b, t, n, d = streams.shape
        m, k = b * t, n * d
        rstd = torch.empty(m, dtype=torch.float32, device=streams.device)
        # Older ATen uses a composite FP32 mean, rsqrt and multiply. Its
        # reduction tree differs from the fused 128-lane RMSNorm operator.
        ctx.composite = not hasattr(torch.ops.aten, "_fused_rms_norm")
        # Retain just the row scale when both GEMMs can reconstruct their
        # normalized input in registers with the same BF16 rounding as ATen.
        ctx.remat = ctx.composite and _can_normalized_mm(m, projection)
        active = projection.new_empty(k // 128, dtype=torch.int32) if ctx.remat else None
        weight = _pack24(projection, active) if ctx.remat else projection.to(torch.bfloat16)
        flat = None if ctx.remat else streams.new_empty((m, k))
        if ctx.composite:
            _launch_mhc(
                _composite_rms_fwd, (m,),
                streams, flat, rstd, torch.finfo(torch.float32).eps,
                k, num_warps=8 if k > 8160 else 2, enable_fp_fusion=False,
            )
        else:
            _rms_fwd[(triton.cdiv(m, 4),)](
                streams, flat, rstd, m, torch.finfo(torch.float32).eps,
                N=k, L=128, ROUNDS=k // 512, ROWS=4, num_warps=16,
            )
        raw = _normalized_projection(streams, rstd, weight, active=active) if ctx.remat else flat @ weight
        # The GEMM output is already BF16. The gates and their derivatives
        # multiply it by FP32 tensors, promoting it at the point of use.
        logits = raw.view(b, t, -1)
        ctx.proj_dtype = projection.dtype
        maps, saved = _gating_forward(ctx, logits, bias, gates, n, iterations, for_mix)
        # Only a paired read owns its intermediate stream gradient. Standalone
        # maps and the public mix retain independent autograd edges.
        ctx.canon0 = canon0
        ctx.set_materialize_grads(False)
        # Public maps and uneven rows reconstruct the BF16 operand for
        # dWeight, so dInput need not keep a second full stream live.
        if not (for_mix and k % 512 == 0 and ctx.needs_input_grad[1]):
            flat = None
        if canon0 is not None:
            pre, post, res = maps
            h = streams.new_empty((b, t, d))
            mixed = _mix4(streams.view(m, n, d), res, pre, h)
            ctx.save_for_backward(streams, rstd, weight, active, flat, pre, res, *saved)
            return h, mixed.view_as(streams), post
        ctx.save_for_backward(streams, rstd, weight, active, flat, *saved)
        return (*maps, streams.view_as(streams)) if for_mix else maps

    @staticmethod
    def backward(ctx, grad0, grad1, grad2, skip=None):
        if grad0 is None and grad1 is None and grad2 is None:
            return skip, None, None, None, None, None, None
        streams, rstd, weight, active, flat, *saved = ctx.saved_tensors
        m, k = rstd.numel(), streams.shape[-2] * streams.shape[-1]
        private_dx = exceptions = None
        if ctx.canon0 is None:
            g_pre, g_post, g_res = grad0, grad1, grad2
        else:
            pre, res, *saved = saved
            gh, gm, g_post = grad0, grad1, grad2
            g_pre = g_res = None
            if gh is not None or gm is not None:
                if gh is None:
                    gh = streams.new_zeros((*streams.shape[:2], streams.shape[-1]))
                if gm is None:
                    gm = torch.zeros_like(streams)
                skip, g_pre, g_res, exceptions = _mix4_grads(
                    streams, pre, res, gh, gm, ctx.canon0, True, (True, True, True), pre.dtype, res.dtype,
                    private=ctx.remat and k < 8192,
                )
                # Each RMS tile reads only its own skip elements before
                # replacing them. Never overwrite an incoming autograd gradient.
                if skip.is_contiguous() and skip.dtype == streams.dtype and not skip.requires_grad:
                    private_dx = skip
                else:
                    exceptions = None
        # Share the gate derivatives between both projection gradients. The
        # dWeight kernel consumes a transposed, zero-padded copy of dLogits.
        gt = streams.new_empty((32, m)) if ctx.remat and ctx.check_fixed and ctx.needs_input_grad[1] else None
        grad, db, dg = _gating_backward(
            ctx, saved, g_pre, g_post, g_res, *ctx.needs_input_grad[2:4], gt,
        )
        g = grad.view(m, -1)
        dx = dp = None
        if ctx.needs_input_grad[0]:
            # The packed layout is directly usable by the RMS kernels.
            # Materialize [K, 24] only for a fallback GEMM.
            wt = weight if ctx.remat else None
            w = wt[:24].T if wt is not None else weight.contiguous()
            # Large composite rows use 32 lanes of four values. K=8192 has
            # a different ATen tree, and small inputs already fit in cache.
            packed = ctx.composite and 4096 <= k < 8192 and m * k >= 2**25
            use_mma = _can_dflat24(g, w, packed, private=exceptions is not None)
        if ctx.needs_input_grad[1]:
            if ctx.remat:
                if gt is None:
                    gt = _pack24(g)
                dp = _normalized_projection(streams, rstd, gt, dweight=True, dtype=ctx.proj_dtype)
            else:
                if flat is None:
                    flat = _hyper._rms_recompute(streams.view(m, k), rstd)
                dp = (flat.T @ g).to(ctx.proj_dtype)
                del flat
        if ctx.needs_input_grad[0]:
            if packed and use_mma:
                skip = skip.contiguous() if skip is not None else None
                dx = _dflat24(
                    g, w, True, streams, rstd, skip, wt=wt, active=active, out=private_dx,
                    exceptions=exceptions, private=exceptions is not None,
                )
                return dx.view_as(streams), dp, db, dg, None, None, None
            w = w.contiguous()
            dflat = _dflat24(g, w, False) if use_mma else g @ w.T
            if ctx.composite:
                dx = private_dx if private_dx is not None else torch.empty_like(streams)
                # Vectorize the epilogue independently of ATen's reduction.
                tile = 2048 if k % 2048 == 0 else (1024 if k % 1024 == 0 else 512)
                _composite_rms_bwd[(m,)](
                    streams, dflat, rstd, skip.contiguous() if skip is not None else None, dx,
                    N=k, TILE=tile, num_warps=4, enable_fp_fusion=False,
                )
            elif skip is None:
                dx = _hyper._rms_backward(dflat, streams.view(m, k), rstd).view_as(streams)
            else:
                dx = private_dx if private_dx is not None else torch.empty_like(streams)
                _rms_bwd_add_kernel[(m,)](
                    dflat, streams, rstd, skip.contiguous(), dx, N=k, ROUNDS=k // 512, num_warps=4,
                )
        return dx, dp, db, dg, None, None, None


def _can_project_maps(streams):
    b, t, n, d = streams.shape
    k = n * d
    if not (streams.is_contiguous() and 128 < k <= 8192 and b * t >= 16):
        return False
    # Composite RMS supports a masked final round of complete vec4s.
    # The native fused RMS path still expects full 128-lane rounds.
    return k % 512 == 0 or (k % 4 == 0 and not hasattr(torch.ops.aten, "_fused_rms_norm"))


def _mhc_read_maps(streams, projection, bias, gates, iterations):
    if streams.requires_grad and _can_project_maps(streams):
        return _ReadMaps.apply(streams, projection, bias, gates, iterations, True, None)
    return (*mhc_maps_fused(streams, projection, bias, gates, iterations), streams)


def can_use_sinkhorn_triton(logits: torch.Tensor, iterations: int) -> bool:
    return (
        torch.is_grad_enabled()
        and logits.is_cuda
        and logits.dtype == torch.float32
        and logits.ndim >= 2
        and logits.shape[-1] == logits.shape[-2]
        and logits.shape[-1] in (2, 4, 8)
        and iterations >= 1
        and logits.is_contiguous()
        and logits.numel() > 0
    )


def can_use_mhc_maps_triton(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    iterations: int,
) -> bool:
    if not (
        torch.is_grad_enabled()
        and is_cuda_bf16(streams)
        and streams.ndim == 4
        and iterations >= 1
        and projection.is_cuda
        and bias.is_cuda
        and gates.is_cuda
        and projection.dtype in (torch.float32, torch.bfloat16)
        and bias.dtype == torch.float32
        and gates.dtype == torch.float32
        and bias.is_contiguous()
        and gates.is_contiguous()
    ):
        return False
    b, t, n, d = streams.shape
    flat_dim = n * d
    if not (n in (2, 4, 8) and flat_dim % 4 == 0 and flat_dim <= MAX_ROW and b * t > 0):
        return False
    flat_in = streams.reshape(b, t, flat_dim)
    return flat_in.is_contiguous() and flat_in.data_ptr() % 16 == 0


def can_use_mhc_read_mix_triton(
    streams: torch.Tensor,
    pre: torch.Tensor,
    res: torch.Tensor,
) -> bool:
    if not (torch.is_grad_enabled() and is_cuda_bf16(streams) and streams.ndim == 4):
        return False
    b, t, n, d = streams.shape
    return (
        n in (2, 4, 8)
        and d % 4 == 0
        and d >= 64
        and b * t >= 16
        and streams.is_contiguous()
        and streams.data_ptr() % 16 == 0
        and pre.is_cuda
        and res.is_cuda
        and pre.dtype in (torch.float32, torch.bfloat16)
        and res.dtype in (torch.float32, torch.bfloat16)
        and pre.is_contiguous()
        and res.is_contiguous()
    )


@triton.jit
def _sinkhorn4(a, elem, live, M, ITERS, ROWS: tl.constexpr, SCRATCH, da):
    # Keep the first Jacobian in registers. Its input need not make a
    # round trip through scratch even on the full recurrence.
    prev, ec0, sc0, er0, sr0 = _hyper._sk_iter_fwd(a, ROWS, 4)
    a, ec, sc, er, sr = _hyper._sk_iter_fwd(prev, ROWS, 4)
    changed = a.to(tl.int32, bitcast=True) != prev.to(tl.int32, bitcast=True)
    if tl.max(changed.to(tl.int32)) == 0:
        # A bitwise fixed point (including zero signs) reuses its factors.
        # Apply the repeated Jacobian once per remaining iteration.
        if SCRATCH is not None:
            for j in range(1, ITERS):
                da = da + _hyper._div_rn(_hyper._sk_sum_row(-da, ROWS, 4), sr) * er
                da = da + _hyper._div_rn(_hyper._sk_sum_col(-da, ROWS, 4), sc) * ec
    else:
        if SCRATCH is None:
            for it in range(2, ITERS):
                a, _, _, _, _ = _hyper._sk_iter_fwd(a, ROWS, 4)
        else:
            # Only the inputs of the interior iterations need saving.
            # At the last iteration we can start the reverse pass directly.
            stride = M * 16
            tl.store(SCRATCH + elem, prev, mask=live)
            for it in range(2, ITERS - 1):
                tl.store(SCRATCH + (it - 1) * stride + elem, a, mask=live)
                a, _, _, _, _ = _hyper._sk_iter_fwd(a, ROWS, 4)
            da = _hyper._sk_iter_bwd(a, da, ROWS, 4)
            for j in range(ITERS - 2):
                prev = tl.load(SCRATCH + (ITERS - 3 - j) * stride + elem, mask=live, other=0.)
                da = _hyper._sk_iter_bwd(prev, da, ROWS, 4)
    if SCRATCH is None:
        return libdevice.exp(a)
    else:
        da = da + _hyper._div_rn(_hyper._sk_sum_row(-da, ROWS, 4), sr0) * er0
        da = da + _hyper._div_rn(_hyper._sk_sum_col(-da, ROWS, 4), sc0) * ec0
        return da


@triton.jit
def _param_views(base, m):
    # Two groups of 4 + 4 + 16 FP32 elements per row.
    return base, base + 4 * m, base + 8 * m, base + 24 * m, base + 28 * m, base + 32 * m


@triton.jit(do_not_specialize=["M", "ITERS"])
def _gating4(
    LOGITS, BIAS, GATES, PRE, POST, RES, M, ITERS, ROWS: tl.constexpr,
    GPRE=None, GPOST=None, GRES=None, DLOGITS=None, DUPRE=None, DUPOST=None,
    DURES=None, PG0=None, PG1=None, PG2=None, SCRATCH=None, MIX_PRE=None, MIX_RES=None, GT=None,
):
    """Fuse both sigmoids with exact 4x4 Sinkhorn, including its reverse pass."""
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    mask = rows < M
    idx = tl.arange(0, 4)
    off = rows[:, None] * 4 + idx[None, :]
    if SCRATCH is not None and DUPOST is None:
        DUPRE, DUPOST, DURES, PG0, PG1, PG2 = _param_views(DUPRE, M)
    for j in tl.static_range(2):
        g = tl.load(GATES + j)
        pos = rows[:, None] * 24 + j * 4 + idx[None, :]
        x = tl.load(LOGITS + pos, mask=mask[:, None], other=0.).to(tl.float32)
        if SCRATCH is None:
            b = tl.load(BIAS + j * 4 + idx)[None, :]
            y = _hyper._div_rn(tl.full((ROWS, 4), 1., tl.float32), 1. + libdevice.exp(-(g * x + b)))
            if j == 0:
                tl.store(PRE + off, y, mask=mask[:, None])
                if MIX_PRE is not None:
                    tl.store(MIX_PRE + off, y.to(tl.bfloat16), mask=mask[:, None])
            else:
                tl.store(POST + off, y * 2., mask=mask[:, None])
        else:
            if j == 0:
                y = tl.load(PRE + off, mask=mask[:, None], other=0.)
                dy = tl.load(GPRE + off, mask=mask[:, None], other=0.).to(tl.float32)
            else:
                y = tl.load(POST + off, mask=mask[:, None], other=0.) * 0.5
                dy = tl.load(GPOST + off, mask=mask[:, None], other=0.) * 2.
            du = (dy * (1. - y)) * y
            tl.store(DLOGITS + pos, du * g, mask=mask[:, None])
            if GT is not None:
                # The packed projection uses whole 32-token groups.
                gt_col = (j * 4 + idx[None, :]) * M + rows[:, None]
                tl.store(GT + gt_col, du * g)
                tl.store(GT + gt_col + 24 * M, 0.)
            tl.store((DUPRE if j == 0 else DUPOST) + off, du, mask=mask[:, None])
            tl.store((PG0 if j == 0 else PG1) + off, du * x, mask=mask[:, None])

    ij = idx[:, None] * 4 + idx[None, :]
    live = mask[:, None, None]
    elem = rows[:, None, None] * 16 + ij[None, :, :]
    col = rows[:, None, None] * 24 + 8 + ij[None, :, :]
    x = tl.load(LOGITS + col, mask=live, other=0.).to(tl.float32)
    g = tl.load(GATES + 2)
    a = g * x + tl.load(BIAS + 8 + ij)[None, :, :]
    if SCRATCH is None:
        r = _sinkhorn4(a, elem, live, M, ITERS, ROWS, None, None)
        tl.store(RES + elem, r, mask=live)
        if MIX_RES is not None:
            tl.store(MIX_RES + elem, r.to(tl.bfloat16), mask=live)
    else:
        gr = tl.load(GRES + elem, mask=live, other=0.).to(tl.float32)
        r = tl.load(RES + elem, mask=live, other=0.)
        da = _sinkhorn4(a, elem, live, M, ITERS, ROWS, SCRATCH, gr * r)
        tl.store(DURES + elem, da, mask=live)
        tl.store(PG2 + elem, da * x, mask=live)
        tl.store(DLOGITS + col, da * g, mask=live)
        if GT is not None:
            tl.store(GT + (8 + ij[None, :, :]) * M + rows[:, None, None], da * g)


@triton.jit(do_not_specialize=["M"])
def _exact_gating_bwd(
    LOGITS, BIAS, GATES, PRE, POST, RES, GPRE, GPOST, GRES,
    DLOGITS, DUPRE, DUPOST, DURES, PG0, PG1, PG2, SCRATCH,
    M, ITERS, N: tl.constexpr, ROWS: tl.constexpr,
):
    # The shared kernel casts M to int64 for scratch strides. Keep it a
    # runtime scalar even for a single token, which Triton would specialize.
    _hyper._mhc_gating_sk_bwd(
        LOGITS, BIAS, GATES, PRE, POST, RES, GPRE, GPOST, GRES,
        DLOGITS, DUPRE, DUPOST, DURES, PG0, PG1, PG2, SCRATCH,
        M, ITERS, N, ROWS, True, True, True,
    )


@triton.jit
def _sum_bias_lanes(x, W: tl.constexpr):
    # With four floats per vector, ATen uses 128 or 32 y lanes and
    # combines the high half into the low half until lane zero is left.
    for i in tl.static_range(7 if W == 4 else 5):
        x = tl.sum(tl.reshape(x, (2, 256 >> i)), axis=0)
    return tl.reshape(x, (W,))


@triton.jit
def _exact_param_partials(
    BP, BO, BR, GP, GO, GR, DB, DG, PART,
    M: tl.constexpr, SPLITS: tl.constexpr,
):
    """Use the lane layout of ATen's contiguous FP32 sum and sum(0)."""
    if BO is None:
        BP, BO, BR, GP, GO, GR = _param_views(BP, M)
    pid = tl.program_id(0)
    group = pid // 2
    split = group - 2
    if pid % 2 == 0:
        # For sum(0), a thread has four accumulators 512 elements apart
        # (interleaved over the active blocks for the residual matrix).
        if group < 2:
            base = tl.where(group == 0, BP, BO)
            acc = tl.zeros((2048,), tl.float32)
            for i in tl.static_range(M // 512):
                acc += tl.load(base + i * 2048 + tl.arange(0, 2048))
        else:
            off = (tl.arange(0, 4)[:, None] * SPLITS + split) * 512 + tl.arange(0, 512)[None, :]
            acc = tl.zeros((2048,), tl.float32)
            for i in tl.static_range(M // (128 * SPLITS)):
                acc += tl.reshape(tl.load(BR + i * 2048 * SPLITS + off), (2048,))
        t = tl.trans(tl.reshape(acc, (4, 512)))
        even, odd = tl.split(tl.reshape(t, (512, 2, 2)))
        a, c = tl.split(even)
        b, d = tl.split(odd)
        v = ((a + b) + c) + d
        if group < 2:
            tl.store(DB + group * 4 + tl.arange(0, 4), _sum_bias_lanes(v, 4))
        else:
            tl.store(PART + split * 16 + tl.arange(0, 16), _sum_bias_lanes(v, 16))
    else:
        # The scalar sum has four consecutive values per thread.
        acc = tl.zeros((2048,), tl.float32)
        if group < 2:
            base = tl.where(group == 0, GP, GO)
            for i in tl.static_range(M // 512):
                acc += tl.load(base + i * 2048 + tl.arange(0, 2048))
        else:
            for i in tl.static_range(M // (128 * SPLITS)):
                acc += tl.load(GR + (split + i * SPLITS) * 2048 + tl.arange(0, 2048))
        total = _composite_sum4(acc, 512)
        if group < 2:
            tl.store(DG + group, total)
        else:
            tl.store(PART + 16 * SPLITS + split, total)


@triton.jit
def _finish_res_params(PART, DB, DG, SPLITS: tl.constexpr):
    idx = tl.arange(0, 512)
    bias = tl.load(PART + idx, mask=idx < 16 * SPLITS, other=0.)
    tl.store(DB + 8 + tl.arange(0, 16), _sum_bias_lanes(bias, 16))
    rows = tl.arange(0, 32)
    gate = tl.load(PART + 16 * SPLITS + rows, mask=rows < SPLITS, other=0.)
    for level in tl.static_range(5):
        gate = tl.sum(tl.reshape(gate, (16 >> level, 2)), axis=1)
    tl.store(DG + 2, tl.sum(gate, axis=0))


def _reduce_exact_params(bp, bo, br, gp, go, gr):
    m = bp.shape[0]
    splits = m // 512 if m >= 8192 else 1
    db = bp.new_empty(24)
    dg = bp.new_empty(3)
    part = bp.new_empty(17 * splits)
    _launch_mhc(
        _exact_param_partials, (2 * (2 + splits),),
        bp, bo, br, gp, go, gr, db, dg, part, m, splits, num_warps=16, enable_fp_fusion=False,
    )
    _launch_mhc(_finish_res_params, (1,), part, db, dg, splits, num_warps=1)
    return db, dg


_PARAMS_EXACT = {}


def _can_reduce_exact_params(m, device):
    # The two 4-column sums must each fit one ATen reduction block. The
    # 16-column sums can use up to 32 blocks, reduced by a single warp.
    if m < 2048 or m > 16384 or m % 512 != 0:
        return False
    key = (m, device)
    if key in _PARAMS_EXACT:
        return _PARAMS_EXACT[key]
    if torch.cuda.is_current_stream_capturing():
        return False

    def probe():
        # PyTorch versions may differ in vector width or CTA partitioning.
        gen = torch.Generator(device=device).manual_seed(229)
        tensors = [
            torch.randn((m, w), device=device, dtype=torch.float32, generator=gen)
            for w in (4, 4, 16, 4, 4, 16)
        ]
        db, dg = _reduce_exact_params(*tensors)
        bias = torch.cat([x.sum(0) for x in tensors[:3]])
        gates = torch.stack([x.sum() for x in tensors[3:]])
        return _hyper._bits_equal(db, bias) and _hyper._bits_equal(dg, gates)

    return _hyper._cached_probe(_PARAMS_EXACT, key, probe)


def _gating_forward(ctx, logits, bias, gates, n, iterations, for_mix):
    b, t, _ = logits.shape
    m = b * t
    rows, warps = (32, 1) if n == 4 else _hyper._sk_launch_cfg(n)
    pre = logits.new_empty((b, t, n), dtype=torch.float32)
    post = torch.empty_like(pre)
    res = logits.new_empty((b, t, n, n), dtype=torch.float32)
    # Avoid checking short recurrences. Keep scratch plane offsets
    # representable in int32, using the wide generic path otherwise.
    ctx.check_fixed = n == 4 and iterations >= 8 and m * iterations * 16 < 2**31
    # Only the private read immediately casts these two matrices to
    # BF16 for the mix. Save the original FP32 values for differentiation.
    mix_pre = mix_res = None
    if ctx.check_fixed:
        if for_mix:
            mix_pre = torch.empty_like(pre, dtype=torch.bfloat16)
            mix_res = torch.empty_like(res, dtype=torch.bfloat16)
        _launch_mhc(
            _gating4, (triton.cdiv(m, rows),),
            logits, bias, gates, pre, post, res, m, iterations,
            rows, *((None,) * 11), mix_pre, mix_res, None, num_warps=warps, enable_fp_fusion=False,
        )
    else:
        _hyper._mhc_gating_sk_fwd[(triton.cdiv(m, rows),)](
            logits, bias, gates, pre, post, res, m, iterations,
            N=n, ROWS=rows, num_warps=warps, enable_fp_fusion=False,
        )
    ctx.rows, ctx.warps, ctx.iterations = rows, warps, iterations
    maps = (mix_pre, post, mix_res) if mix_pre is not None else (pre, post, res)
    return maps, (logits, bias, gates, pre, post, res)


def _gating_backward(ctx, saved, g_pre, g_post, g_res, need_bias, need_gates, gt=None):
    logits, bias, gates, pre, post, res = saved
    if g_pre is None:
        g_pre = torch.zeros_like(pre)
    if g_post is None:
        g_post = torch.zeros_like(post)
    if g_res is None:
        g_res = torch.zeros_like(res)
    b, t, n = pre.shape
    m = b * t
    d_logits = torch.empty_like(logits)
    # Keep each reduction contiguous, using one allocation and one
    # pointer argument when both kernels agree on the 4x4 layout.
    reduce_params = n == 4 and need_bias and need_gates and _can_reduce_exact_params(m, logits.device)
    if ctx.check_fixed and reduce_params:
        du_pre = pre.new_empty((m, 48))
        du_post = du_res = pg0 = pg1 = pg2 = None
    else:
        du_pre, du_post, du_res, pg0, pg1, pg2 = (
            pre.new_empty((m, width)) for width in (n, n, n * n, n, n, n * n)
        )
    planes = ctx.iterations - 2 if ctx.check_fixed else ctx.iterations
    scratch = pre.new_empty((planes, m, n, n))
    if ctx.check_fixed:
        _launch_mhc(
            _gating4, (triton.cdiv(m, ctx.rows),),
            logits, bias, gates, pre, post, res, m, ctx.iterations, ctx.rows,
            g_pre.contiguous(), g_post.contiguous(), g_res.contiguous(),
            d_logits, du_pre, du_post, du_res, pg0, pg1, pg2, scratch, None, None, gt,
            num_warps=ctx.warps, enable_fp_fusion=False,
        )
    else:
        _exact_gating_bwd[(triton.cdiv(m, ctx.rows),)](
            logits, bias, gates, pre, post, res,
            g_pre.contiguous(), g_post.contiguous(), g_res.contiguous(),
            d_logits, du_pre, du_post, du_res, pg0, pg1, pg2, scratch,
            m, ctx.iterations, N=n, ROWS=ctx.rows, num_warps=ctx.warps, enable_fp_fusion=False,
        )
    if reduce_params:
        d_bias, d_gates = _reduce_exact_params(du_pre, du_post, du_res, pg0, pg1, pg2)
    else:
        d_bias = torch.cat((du_pre.sum(0), du_post.sum(0), du_res.sum(0))) if need_bias else None
        d_gates = torch.stack((pg0.sum(), pg1.sum(), pg2.sum())) if need_gates else None
    return d_logits, d_bias, d_gates


class MhcGatingSinkhorn(torch.autograd.Function):
    """Keep each exact 4x4 problem in one lane with a single warp per CTA."""

    @staticmethod
    def forward(ctx, logits, bias, gates, n, iterations, for_mix=False):
        maps, saved = _gating_forward(ctx, logits, bias, gates, n, iterations, for_mix)
        ctx.save_for_backward(*saved)
        return maps

    @staticmethod
    def backward(ctx, g_pre, g_post, g_res):
        d_logits, d_bias, d_gates = _gating_backward(
            ctx, ctx.saved_tensors, g_pre, g_post, g_res, *ctx.needs_input_grad[1:3],
        )
        grads = (d_logits if ctx.needs_input_grad[0] else None, d_bias, d_gates, None, None, None)
        return grads[:len(ctx.needs_input_grad)]


def sinkhorn_knopp_fused(logits: torch.Tensor, iterations: int) -> torch.Tensor:
    return SinkhornKnopp.apply(logits, iterations)


def mhc_maps_fused(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, t, n, d = streams.shape
    flat_in = streams.reshape(b, t, n * d)
    if not hasattr(torch.ops.aten, "_fused_rms_norm"):
        # Composite RMSNorm has a different FP32 summation order from
        # NormProj. Reuse the exact read kernel with public FP32 gates
        # for vectorized reductions. ATen handles short or strided rows.
        if _can_project_maps(streams):
            return _ReadMaps.apply(streams, projection, bias, gates, iterations, False, None)
        norm = torch.nn.functional.rms_norm(flat_in, (n * d,))
        logits = (norm @ projection.to(norm.dtype)).float()
    else:
        logits = NormProj.apply(flat_in, projection)
    return MhcGatingSinkhorn.apply(logits, bias, gates, n, iterations)


@triton.jit
def _mix4_tile(x, r, Y, PRE, GH, row, col, off, mask, D: tl.constexpr, BD: tl.constexpr,
               BACKWARD: tl.constexpr, CANON0: tl.constexpr):
    y = tl.dot(r, x).to(tl.bfloat16)
    if BACKWARD:
        # Round both BMM gradients independently before adding in BF16.
        p = tl.load(PRE + row * 4 + tl.arange(0, 16) % 4).to(tl.float32)
        gh = tl.load(GH + row * D + col, mask, 0.).to(tl.float32)
        p = tl.broadcast_to(p[:, None], (16, BD))
        if CANON0:
            u = _mul_rz(p, gh)
            u = tl.where(u == 0., 0., u)
        else:
            u = p * gh
        y = y + u.to(tl.bfloat16)
    tl.store(Y + off, y, mask)
    return y


@triton.jit
def _mix4_special(y):
    """Test two BF16 values per word for negative zero or NaN."""
    lo, hi = tl.split(y.reshape(16, y.shape[1] // 2, 2))
    bits = lo.to(tl.uint16, bitcast=True).to(tl.uint32) | (hi.to(tl.uint16, bitcast=True).to(tl.uint32) << 16)
    mag = bits & 0x7fff7fff
    # In each half, adding 0x7f sets the high bit for magnitudes
    # above infinity. Adding 0x7fff sets it for every nonzero magnitude.
    # Neither addition can carry from the low half into the high half.
    nan = mag + 0x007f007f
    neg_zero = bits & ~(mag + 0x7fff7fff)
    return tl.max((nan | neg_zero) & 0x80008000) != 0


@triton.jit
def _mix4_block(
    X, RES, Y, PRE, H, row, start,
    D: tl.constexpr, BD: tl.constexpr, BACKWARD: tl.constexpr, CANON0: tl.constexpr, EXCEPTIONS=None,
):
    """Group four adjacent feature tiles into a single block-diagonal multiply."""
    i = tl.arange(0, 16)
    j = tl.arange(0, BD)
    col = start + (i[:, None] // 4) * BD + j[None, :]
    off = (row * 4 + i[:, None] % 4) * D + col
    x = tl.load(X + off, col < D, 0.)
    r = tl.load(RES + row * 16 + (i[:, None] % 4) * 4 + i[None, :] % 4,
                i[:, None] // 4 == i[None, :] // 4, 0.)
    if BACKWARD:
        r = tl.trans(r)
    # Off-diagonal zeros would spread NaNs and infinities to other feature
    # tiles. Inspect the magnitude bits and isolate each tile in that case.
    if tl.max(tl.abs(x).to(tl.int16, bitcast=True)) < 0x7f80:
        y = _mix4_tile(x, r, Y, PRE, H, row, col, off, col < D, D, BD, BACKWARD, CANON0)
        if EXCEPTIONS is not None:
            # An eventual +0 from the RMS derivative can change -0 or a
            # NaN. Record these tiles before releasing the private result.
            flag = _mix4_special(y).to(tl.int32)
            tl.store(EXCEPTIONS + row * (D // 512) + start // 512, flag)
    else:
        if EXCEPTIONS is not None:
            tl.store(EXCEPTIONS + row * (D // 512) + start // 512, 1)
        for q in range(4):
            c = start + q * BD + j
            index = (row * 4 + i[:, None]) * D + c[None, :]
            mask = (i[:, None] < 4) & (c[None, :] < D)
            xx = tl.load(X + index, mask, 0.)
            cc = tl.broadcast_to(c[None, :], (16, BD))
            _mix4_tile(xx, r, Y, PRE, H, row, cc, index, mask, D, BD, BACKWARD, CANON0)

    if not BACKWARD:
        # Reuse the same cache lines for the pre-read. Keep sequential
        # FP32 FMA order here, as in the cuBLAS matrix-vector product.
        c = start + tl.arange(0, 4 * BD)
        h = tl.zeros((4 * BD,), tl.float32)
        for k in tl.static_range(4):
            pk = tl.load(PRE + row * 4 + k).to(tl.float32)
            v = tl.load(X + (row * 4 + k) * D + c, c < D, 0.)
            h = tl.fma(tl.full((4 * BD,), pk, tl.float32), v.to(tl.float32), h)
        tl.store(H + row * D + c, h.to(tl.bfloat16), c < D)


@triton.jit
def _mix4_kernel(
    X, RES, Y, PRE, H,
    D: tl.constexpr, BD: tl.constexpr, BACKWARD: tl.constexpr, CANON0: tl.constexpr,
):
    # Adjacent CTAs process consecutive feature tiles of the same token.
    tiles: tl.constexpr = tl.cdiv(D, 4 * BD)
    pid = tl.program_id(0)
    row = (pid // tiles).to(tl.int64)
    start = (pid % tiles) * (4 * BD)
    _mix4_block(X, RES, Y, PRE, H, row, start, D, BD, BACKWARD, CANON0)


@triton.jit
def _mix4_dres_tile(GM, X, OUT, token, D: tl.constexpr, BD: tl.constexpr):
    """Compute a 16x16 tile of pairwise dot products. Its diagonal contains four dRES matrices."""
    i = tl.arange(0, 16)
    rows = token * 4 + i
    acc = tl.zeros((16, 16), dtype=tl.float32)
    for d0 in range(0, D, BD):
        col = d0 + tl.arange(0, BD)
        off = rows[:, None] * D + col[None, :]
        a = tl.load(GM + off, col[None, :] < D, 0.)
        b = tl.load(X + off, col[None, :] < D, 0.)
        acc = tl.dot(a, tl.trans(b), acc=acc)
    mask = (i[:, None] // 4) == (i[None, :] // 4)
    tl.store(OUT + rows[:, None] * 4 + (i[None, :] % 4), _bf(acc), mask)


@triton.jit
def _mix4_dres_kernel(GM, X, OUT, D: tl.constexpr, BD: tl.constexpr):
    _mix4_dres_tile(GM, X, OUT, tl.program_id(0).to(tl.int64) * 4, D, BD)


@triton.jit
def _mix4_dpre_tile(GH, X, DP, first_row, D: tl.constexpr):
    """Match GEMV's 16 serial lanes, with a fresh partial every 512 features."""
    rows = first_row + tl.arange(0, 8)
    dp = tl.zeros((8, 16), dtype=tl.float32)
    for start in tl.static_range(0, D, 512):
        partial = tl.zeros((8, 16), dtype=tl.float32)
        for base in range(start, start + 512, 256):
            for j in tl.static_range(0, 256, 16):
                col = base + j + tl.arange(0, 16)
                x = tl.load(X + rows[:, None] * D + col[None, :])
                g = tl.load(GH + (rows[:, None] // 4) * D + col[None, :])
                partial = tl.fma(x.to(tl.float32), g.to(tl.float32), partial)
        dp += partial

    # Extract lanes in order. A tree reduction would round differently.
    lanes = (dp,)
    for step in tl.static_range(4):
        parts = ()
        for j in tl.static_range(1 << step):
            pair = tl.permute(lanes[j].reshape(8, 2, 8 >> step), (0, 2, 1))
            parts += tl.split(pair)
        lanes = parts
    p = lanes[0]
    for i in tl.static_range(1, 16):
        p += lanes[i]
    tl.store(DP + rows, _bf(p.reshape(8)))


@triton.jit
def _mix4_backward_kernel(
    GM, GH, X, DR, DP, DS, RES, PRE, D: tl.constexpr, CANON0: tl.constexpr, GROUPED: tl.constexpr, EXCEPTIONS,
):
    """Interleave independent products over four tokens to reuse X, GM and GH in L2."""
    # One dRES tile, two dPRE tiles and four dStreams tiles per 512 features.
    tiles: tl.constexpr = 3 + D // 128
    if GROUPED:
        # Launch the longer dRES loops first for a cache-sized set of
        # independent products. Each group still owns four whole tokens.
        group = tl.num_programs(0)
        pid = tl.program_id(1)
        token = ((pid // tiles).to(tl.int64) * group + tl.program_id(0)) * 4
        part = pid % tiles
    else:
        pid = tl.program_id(0).to(tl.int64)
        token = pid // tiles * 4
        part = pid % tiles
    if part == 0:
        _mix4_dres_tile(GM, X, DR, token, D, 128)
    elif part <= 2:
        _mix4_dpre_tile(GH, X, DP, token * 4 + (part - 1) * 8, D)
    else:
        row = token + (part - 3) % 4
        start = ((part - 3) // 4).to(tl.int32) * 512
        _mix4_block(GM, RES, DS, PRE, GH, row, start, D, 128, True, CANON0, EXCEPTIONS)


def _mix4_backward(gm, gh, x, res, pre, canon0, pre_dtype, res_dtype, exceptions=None):
    m, _, d = x.shape
    ds = torch.empty_like(x)
    dp = torch.empty_like(pre, dtype=pre_dtype)
    dr = torch.empty_like(res, dtype=res_dtype)
    blocks = m // 4 * (3 + d // 128)
    # 1024 tokens occupy 24-32 MiB across X and GM on wide rows.
    # Keep the flat grid for partial groups and the CUDA grid.y limit.
    grouped = d >= 1536 and m % 1024 == 0 and blocks // 256 <= 65535
    grid = (256, blocks // 256) if grouped else (blocks,)
    _launch_mhc(
        _mix4_backward_kernel, grid,
        gm, gh, x, dr, dp, ds, res, pre, d, canon0, grouped, exceptions,
        num_warps=1, num_stages=1, enable_fp_fusion=False,
    )
    return ds, dp, dr


def _mix4_dres(gm, x, dtype):
    m, _, d = x.shape
    out = x.new_empty((m, 4, 4), dtype=dtype)
    _mix4_dres_kernel[(m // 4,)](gm, x, out, D=d, BD=128, num_warps=1, num_stages=5)
    return out


def _mix4(x, res, pre, h, *, backward=False, canon0=False):
    m, _, d = x.shape
    out = torch.empty_like(x)
    bd = 128
    _launch_mhc(
        _mix4_kernel, (m * triton.cdiv(d, 4 * bd),),
        x, res, out, pre, h, d, bd, backward, canon0,
        num_warps=2, enable_fp_fusion=False,
    )
    return out


_MIX4_EXACT = {}
_MIX4_BACKWARD = {}


def _probe_mix4_backward(x, gh, gm, r, p, canon0):
    # The input tensors are private probe data. Near cancellation within
    # each 512-element chunk makes changes of reduction order visible.
    for a, sign in ((x, -1.), (gh, 1.)):
        chunks = a.view(-1, 512)
        chunks[:, 256:] = chunks[:, :256] * sign
    ds, dp, dr = _mix4_backward(gm, gh, x, r, p, canon0, x.dtype, x.dtype)
    if not _hyper._bits_equal(dp, torch.bmm(gh, x.transpose(1, 2)).view_as(dp)):
        return False
    if not _hyper._bits_equal(dr, torch.bmm(gm, x.transpose(1, 2))):
        return False
    return _hyper._bits_equal(ds, torch.bmm(r.transpose(1, 2), gm) + torch.bmm(p, gh))


def _probe_mix4(m, d, device, canon0):
    """Use tensor cores only where both products match this device's BMM."""
    def run():
        gen = torch.Generator(device=device).manual_seed(83)
        for zeros in (False, True):
            def inputs(shape):
                if zeros:
                    return torch.full(shape, -1., device=device, dtype=torch.bfloat16)
                return _hyper._wide_bf16(shape, device, gen)

            x = inputs((m, 4, d))
            gh = inputs((m, 1, d))
            p = inputs((m, 4, 1))
            r = inputs((m, 4, 4))
            if zeros:
                r.zero_()
                p.zero_()
            h = torch.empty_like(gh)
            if not _hyper._bits_equal(_mix4(x, r, p, h), torch.bmm(r, x)):
                return False
            if not _hyper._bits_equal(h, torch.bmm(p.view(m, 1, 4), x)):
                return False
            ds = torch.bmm(r.transpose(1, 2), x) + torch.bmm(p, gh)
            if not _hyper._bits_equal(_mix4(x, r, p, gh, backward=True, canon0=canon0), ds):
                return False
            del ds
            if not zeros and m % 4 == 0:
                gm = _hyper._wide_bf16(x.shape, device, gen)
                if not _hyper._bits_equal(_mix4_dres(gm, x, x.dtype), torch.bmm(gm, x.transpose(1, 2))):
                    return False
                # Limit code size to two through four full unrolled GEMV chunks.
                if d % 512 == 0 and 1024 <= d <= 2048:
                    _MIX4_BACKWARD[m, d, device] = _probe_mix4_backward(x, gh, gm, r, p, canon0)
                del gm
            del x, gh
        return True

    return _hyper._cached_probe(_MIX4_EXACT, (m, d, device), run)


class _MhcReadMix4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, streams, pre, res, canon0):
        b, t, n, d = streams.shape
        m = b * t
        p, r = pre.to(torch.bfloat16), res.to(torch.bfloat16)
        h = streams.new_empty((b, t, d))
        mixed = _mix4(streams.view(m, n, d), r, p, h)
        ctx.save_for_backward(streams, p, r)
        ctx.pre_dtype, ctx.res_dtype = pre.dtype, res.dtype
        ctx.canon0 = canon0
        ctx.grouped = _MIX4_BACKWARD.get((m, d, streams.device), False)
        return h, mixed.view_as(streams)

    @staticmethod
    def backward(ctx, g_h, g_mixed):
        streams, pre, res = ctx.saved_tensors
        ds, dp, dr, _ = _mix4_grads(
            streams, pre, res, g_h, g_mixed, ctx.canon0, ctx.grouped,
            ctx.needs_input_grad[:3], ctx.pre_dtype, ctx.res_dtype,
        )
        return ds, dp, dr, None


def _mix4_grads(streams, pre, res, g_h, g_mixed, canon0, grouped, needs, pre_dtype, res_dtype, private=False):
    b, t, n, d = streams.shape
    m = b * t
    x = streams.view(m, n, d)
    # The MMA probes use aligned, contiguous tensors. cuBLAS can select
    # a different reduction for a view even with fully contiguous strides.
    gh = g_h.reshape(m, 1, d)
    gm = g_mixed.reshape(m, n, d)
    use_mma = gh.is_contiguous() and gm.is_contiguous() and (gh.data_ptr() | gm.data_ptr()) % 16 == 0
    if use_mma and grouped and all(needs):
        exceptions = x.new_empty((m, d // 512), dtype=torch.int32) if private else None
        ds, dp, dr = _mix4_backward(gm, gh, x, res, pre, canon0, pre_dtype, res_dtype, exceptions)
        return ds.view_as(streams), dp, dr, exceptions
    ds = dp = dr = None
    if needs[0]:
        if use_mma:
            ds = _mix4(gm, res, pre, gh, backward=True, canon0=canon0).view_as(streams)
        else:
            mix = torch.bmm(res.view(m, n, n).transpose(1, 2), gm)
            ds = (mix + torch.bmm(pre.view(m, n, 1), gh)).view_as(streams)
    if needs[1]:
        dp = torch.bmm(gh, x.transpose(1, 2)).view_as(pre).to(pre_dtype)
    if needs[2]:
        if use_mma and m % 4 == 0:
            dr = _mix4_dres(gm, x, res_dtype).view_as(res)
        else:
            dr = torch.bmm(gm, x.transpose(1, 2)).view_as(res).to(res_dtype)
    return ds, dp, dr, None


def mhc_read_mix_fused(streams, pre, res):
    b, t, n, d = streams.shape
    m, device = b * t, streams.device
    if n == 4 and d % 16 == 0 and torch.cuda.get_device_capability(device)[0] >= 8:
        canon0 = _hyper._probe_k1_canon0(m, n, d, device)
        aligned = (streams.data_ptr() | pre.data_ptr() | res.data_ptr()) % 16 == 0
        if aligned and canon0 is not None and _probe_mix4(m, d, device, canon0):
            return _MhcReadMix4.apply(streams, pre, res, canon0)
        # Preserve the original contractions when a device selects a different
        # cuBLAS reduction order, including for the pre-read matrix-vector product.
        return (
            torch.einsum("btj,btjd->btd", pre.to(streams.dtype), streams),
            torch.einsum("btij,btjd->btid", res.to(streams.dtype), streams),
        )
    return MhcReadMix.apply(streams, pre, res)


def mhc_read_fused(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, t, n, d = streams.shape
    m = b * t
    # Combine only the probed grouped mix and the 4x4 gate path that
    # already produces BF16 pre and residual matrices for that mix.
    if (
        n == 4 and d % 512 == 0 and 1024 <= d <= 2048 and m % 4 == 0
        and streams.requires_grad and _can_project_maps(streams) and streams.data_ptr() % 16 == 0
        and iterations >= 8 and m * iterations * 16 < 2**31
        and torch.cuda.get_device_capability(streams.device)[0] >= 8
    ):
        canon0 = _hyper._probe_k1_canon0(m, n, d, streams.device)
        if (canon0 is not None and _probe_mix4(m, d, streams.device, canon0)
                and _MIX4_BACKWARD.get((m, d, streams.device), False)):
            return _ReadMaps.apply(streams, projection, bias, gates, iterations, True, canon0)
    pre, post, res, streams = _mhc_read_maps(streams, projection, bias, gates, iterations)
    if can_use_mhc_read_mix_triton(streams, pre, res):
        layer_input, mixed = mhc_read_mix_fused(streams, pre, res)
        return layer_input, mixed, post
    layer_input = torch.einsum("btj,btjd->btd", pre.to(streams.dtype), streams)
    mixed = torch.einsum("btij,btjd->btid", res.to(streams.dtype), streams)
    return layer_input, mixed, post


can_use_mhc_write_triton = can_use_hc_write_triton


@triton.jit
def _write4_contiguous(RES, OUT, W, Y, D: tl.constexpr, BD: tl.constexpr):
    """Visit the most recently produced tokens first, one feature tile per CTA."""
    tiles: tl.constexpr = tl.cdiv(D, BD)
    pid = tl.num_programs(0) - 1 - tl.program_id(0)
    row = (pid // tiles).to(tl.int64)
    col = (pid % tiles) * BD + tl.arange(0, BD)
    o = tl.load(OUT + row * D + col, col < D, 0.).to(tl.float32)
    for i in tl.static_range(4):
        w = _bf(tl.load(W + row * 4 + i).to(tl.float32))
        off = (row * 4 + i) * D + col
        r = tl.load(RES + off, col < D, 0.).to(tl.float32)
        tl.store(Y + off, (r + _bf(w * o)).to(tl.bfloat16), col < D)


@triton.jit
def _write4_bwd(G, OUT, W, DOUT, DW, D: tl.constexpr, REDUCED: tl.constexpr = False):
    """One warp per token, with ATen's four FP32 accumulators per lane."""
    # Finish at the start of the output for a subsequent forward traversal.
    row = tl.num_programs(0) - 1 - tl.program_id(0).to(tl.int64)
    if DOUT is not None:
        weights = ()
        for i in tl.static_range(4):
            weights += (_bf(tl.load(W + row * 4 + i).to(tl.float32)),)

    sums = ()
    for i in tl.static_range(4):
        sums += (tl.zeros((128,), tl.float32),)
    for start in tl.range(0, D, 128, loop_unroll_factor=4):
        cols = start + tl.arange(0, 128)
        live = cols < D
        off = row * D + cols
        if DW is not None:
            out = tl.load(OUT + off, live, 0., eviction_policy="evict_first").to(tl.float32)
        next_sums = ()
        # Include ATen's positive-zero identity even if all four
        # rounded products are negative zero.
        grad = tl.zeros((128,), tl.float32)
        for i in tl.static_range(4):
            # The final stream sum broadcasts one gradient across all four rows.
            offset = off if REDUCED else (row * 4 + i) * D + cols
            g = tl.load(G + offset, live, 0.).to(tl.float32)
            if DW is not None:
                next_sums += (sums[i] + _bf(g * out),)
            if DOUT is not None:
                grad += _bf(g * weights[i])
        if DW is not None:
            sums = next_sums
        if DOUT is not None:
            tl.store(DOUT + off, grad.to(tl.bfloat16), live)

    if DW is not None:
        for i in tl.static_range(4):
            tl.store(DW + row * 4 + i, _bf(_composite_sum4(sums[i], 32)))


class _MhcWrite4(torch.autograd.Function):
    """Exact four-stream write, including stream-transposed mix results."""

    @staticmethod
    def forward(ctx, residual, output, weights):
        b, t, _, d = residual.shape
        m = b * t
        y = torch.empty((b, t, 4, d), device=residual.device, dtype=residual.dtype)
        if residual.is_contiguous() and d > 512:
            _launch_mhc(
                _write4_contiguous, (m * triton.cdiv(d, 512),),
                residual, output, weights, y, d, 512, num_warps=2,
            )
        else:
            _hyper._hc_write_fwd_kernel[(m * triton.cdiv(d, 512),)](
                residual, output, weights, y, m, *residual.stride()[1:],
                N=4, D=d, ROWS=1, BD=512, num_warps=2,
            )
        ctx.save_for_backward(output, weights)
        return y

    @staticmethod
    def backward(ctx, g):
        output, weights = ctx.saved_tensors
        b, t, d = output.shape
        need_res, need_out, need_w = ctx.needs_input_grad
        if not g.is_contiguous():
            # Materializing g first can change ATen's reduction order.
            # Preserve its strides through the two broadcast products.
            d_out = (g * weights.to(output.dtype)[..., None]).sum(2) if need_out else None
            d_w = (g * output[:, :, None, :]).sum(-1).to(weights.dtype) if need_w else None
            return g if need_res else None, d_out, d_w
        d_out = torch.empty_like(output) if need_out else None
        d_w = torch.empty_like(weights) if need_w else None
        if need_out or need_w:
            _launch_mhc(
                _write4_bwd, (b * t,),
                g, output, weights, d_out, d_w, d,
                num_warps=1, enable_fp_fusion=False,
            )
        return g if need_res else None, d_out, d_w


def mhc_write_fused(residual: torch.Tensor, output: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    if residual.shape[2] == 4:
        return _MhcWrite4.apply(residual, output, weights)
    return hc_write_fused(residual, output, weights)


__all__ = [
    "HyperWrite",
    "MhcGatingSinkhorn",
    "MhcReadMix",
    "NormProj",
    "SinkhornKnopp",
    "can_use_mhc_maps_triton",
    "can_use_mhc_read_mix_triton",
    "can_use_mhc_write_triton",
    "can_use_sinkhorn_triton",
    "mhc_maps_fused",
    "mhc_read_fused",
    "mhc_write_fused",
    "sinkhorn_knopp_fused",
]

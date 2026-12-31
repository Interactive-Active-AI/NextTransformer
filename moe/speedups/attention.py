"""Fused MoE attention projections, QK-Norm/RoPE/PKO key shift, and XSA output gate kernels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flash_residuals.ops.common._primitives import _bf
from moe.speedups._state import _capture_dw, _count
from moe.speedups.norm import (
    _gate_dw_sum,
    _gate_dw_tile,
    _gate_sigmoid,
    _head_gate_finish,
    _head_gate_partials,
    _head_gate_tile,
    _paired_weight_grads,
    _warp_sum32,
)
from moe.speedups._tma import (
    _add_bf16x2,
    _bf16x2,
    _can_map_tiles,
    _projection_tile,
    _tile_map,
)


@triton.jit
def _head_sum(lanes):
    # ATen's 128-wide reduction uses 32 lanes. Each lane first accumulates
    # columns i, i+32, i+64, i+96, then shuffle offsets are 1, 2, 4, 8, 16.
    R: tl.constexpr = lanes.shape[0]
    a = tl.sum(tl.reshape(lanes, (R, 16, 2)), 2)
    b = tl.sum(tl.reshape(a, (R, 8, 2)), 2)
    c = tl.sum(tl.reshape(b, (R, 4, 2)), 2)
    d = tl.sum(tl.reshape(c, (R, 2, 2)), 2)
    return tl.sum(d, 1)


@triton.jit
def _qk_kernel(X, Cos, Sin, Starts, G, Out, M, T: tl.constexpr, H: tl.constexpr,
               eps, scale: tl.constexpr, SHIFT: tl.constexpr, BACKWARD: tl.constexpr, R: tl.constexpr):
    # Specialize on the model's fixed head layout, training context and
    # multiplier so token and rotary offsets use constant divisors.
    row = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.arange(0, 32)
    token = row // H
    pos = token % T
    live = row < M
    base = row[:, None] * 128 + col[None, :]
    if SHIFT:
        # PKO uses the previous token's second half. The circular index
        # also routes a zero gradient into the last key of every sequence.
        prev = tl.where(pos == 0, row + (T - 1) * H, row - H)
        tail = prev[:, None] * 128 + col[None, :]
        start = tl.load(Starts + token, live, other=1)
        keep = live & (pos != 0) & (start == 0)
    else:
        tail = base
        keep = live
    a = tl.load(X + base, live[:, None], other=0.).to(tl.float32)
    b = tl.load(X + base + 32, live[:, None], other=0.).to(tl.float32)
    c = tl.load(X + tail + 64, keep[:, None], other=0.).to(tl.float32)
    d = tl.load(X + tail + 96, keep[:, None], other=0.).to(tl.float32)
    table = pos[:, None] * 32 + col[None, :]
    cos = tl.load(Cos + table).to(tl.float32)
    sin = tl.load(Sin + table).to(tl.float32)
    r = libdevice.rsqrt(_head_sum(a*a + b*b + c*c + d*d) * (1./128.) + eps)
    inv = r[:, None]
    if not BACKWARD:
        x = _bf(a * inv)
        y = _bf(b * inv)
        u = _bf(x * cos - y * sin) * scale
        v = _bf(y * cos + x * sin) * scale
        w = _bf(c * inv) * scale
        z = _bf(d * inv) * scale
        dest = base
    else:
        gu = _bf(tl.load(G + base, live[:, None], other=0.).to(tl.float32) * scale)
        gv = _bf(tl.load(G + base + 32, live[:, None], other=0.).to(tl.float32) * scale)
        gw = _bf(tl.load(G + base + 64, live[:, None], other=0.).to(tl.float32) * scale)
        gz = _bf(tl.load(G + base + 96, live[:, None], other=0.).to(tl.float32) * scale)
        ga = _bf(gu * cos + gv * sin)
        gb = _bf(gv * cos - gu * sin)
        dr = _head_sum(ga*a + gb*b + gw*c + gz*d)
        dx2 = (-0.5 * dr * (r * r * r) * (1./128.))[:, None]
        u = ga * inv + dx2 * (2. * a)
        v = gb * inv + dx2 * (2. * b)
        w = tl.where(keep[:, None], gw * inv + dx2 * (2. * c), 0.)
        z = tl.where(keep[:, None], gz * inv + dx2 * (2. * d), 0.)
        dest = tail
    tl.store(Out + base, u, live[:, None])
    tl.store(Out + base + 32, v, live[:, None])
    tl.store(Out + dest + 64, w, live[:, None])
    tl.store(Out + dest + 96, z, live[:, None])


@triton.jit
def _xsa_kernel(Y, V, Gate, Out, G, DY, DV, DGate, GROUP: tl.constexpr,
                BACKWARD: tl.constexpr, FUSE: tl.constexpr, WARPS: tl.constexpr,
                Stats=None):
    """Reuse the value and its norm for a pair of query heads in GQA.

    The four products in each lane are accumulated in ATen order before
    the butterfly sum. Each warp processes an independent group.
    """
    HEADS: tl.constexpr = 2 if GROUP == 2 else 1
    lanes = tl.arange(0, 32 * WARPS)
    first = (tl.program_id(0) * WARPS + lanes // 32) * HEADS
    own = first // GROUP
    col = lanes % 32
    # One FP32 denominator, two projection coefficients and two rounded
    # sigmoid values per pair. Lane zero is the only writer in each warp.
    if Stats is not None:
        tl.static_assert(GROUP == 2 and FUSE)
        stats = Stats + own * 5
    values = ()
    squares = tl.zeros((32 * WARPS,), tl.float32)
    for j in tl.static_range(4):
        v = tl.load(V + own * 128 + j * 32 + col).to(tl.float32)
        values += (v,)
        if not BACKWARD or Stats is None:
            squares += _bf(v * v)
    if BACKWARD and Stats is not None:
        den = tl.load(stats)
    else:
        den = _warp_sum32(squares, WARPS) + 1.e-6
        if Stats is not None:
            tl.store(stats + col, den, col == 0)
    dvalues = ()
    for h in tl.static_range(HEADS):
        row = first + h
        if BACKWARD and Stats is not None:
            sigmoid = tl.load(stats + 3 + h)
            gate = sigmoid * 2.
        else:
            gate = tl.load(Gate + row).to(tl.float32)
            if FUSE:
                # The sigmoid rounds to BF16 before the factor of two.
                sigmoid = _bf(_gate_sigmoid(gate))
                gate = sigmoid * 2.
                if Stats is not None:
                    tl.store(stats + 3 + h + col, sigmoid, col == 0)
        base = row * 128 + col
        ys = ()
        dot = tl.zeros((32 * WARPS,), tl.float32)
        for j in tl.static_range(4):
            y = tl.load(Y + base + j * 32).to(tl.float32)
            ys += (y,)
            if not BACKWARD or Stats is None:
                dot += _bf(y * values[j])
        if BACKWARD and Stats is not None:
            proj = tl.load(stats + 1 + h)
        else:
            proj = tl.div_rn(_warp_sum32(dot, WARPS), den)
            if Stats is not None:
                tl.store(stats + 1 + h + col, proj, col == 0)
        if not BACKWARD:
            for j in tl.static_range(4):
                diff = ys[j] - proj * values[j]
                tl.store(Out + base + j * 32, diff * gate)
        else:
            diffs = ()
            dg = tl.zeros((32 * WARPS,), tl.float32)
            dp = tl.zeros((32 * WARPS,), tl.float32)
            for j in tl.static_range(4):
                grad = tl.load(G + base + j * 32).to(tl.float32)
                dd = grad * gate
                diffs += (dd,)
                dg += grad * (ys[j] - proj * values[j])
                dp += -dd * values[j]
            ds = _warp_sum32(dg, WARPS)
            if FUSE:
                # Reverse the scale and the two BF16 sigmoid products
                # in ATen order, including the rounded complement.
                ds = _bf(_bf(ds) * 2.)
                ds = _bf(ds * _bf(1. - sigmoid)) * sigmoid
            tl.store(DGate + row + col, ds, col == 0)
            dproj = _warp_sum32(dp, WARPS)
            dnum = _bf(tl.div_rn(dproj, den))
            dden = _bf(-dproj * tl.div_rn(proj, den))
            if Stats is not None:
                # Pair independent channels within a lane for BF16x2.
                # Each product and each of the two v*v adds rounds to BF16.
                for j in tl.static_range(0, 4, 2):
                    dd = tl.join(diffs[j], diffs[j + 1])
                    vpair = tl.join(values[j], values[j + 1])
                    ypair = tl.join(ys[j], ys[j + 1])
                    dy = dd.to(tl.bfloat16) + (dnum[:, None] * vpair).to(tl.bfloat16)
                    dy0, dy1 = tl.split(dy)
                    tl.store(DY + base + j * 32, dy0)
                    tl.store(DY + base + j * 32 + 32, dy1)
                    dv = (-dd * proj[:, None]).to(tl.bfloat16)
                    term = (dden[:, None] * vpair).to(tl.bfloat16)
                    dv = (dv + term) + term
                    dv = dv + (dnum[:, None] * ypair).to(tl.bfloat16)
                    if h == 0:
                        dvalues += (dv,)
                    else:
                        dv0, dv1 = tl.split(dvalues[j // 2] + dv)
                        tl.store(DV + own * 128 + j * 32 + col, dv0)
                        tl.store(DV + own * 128 + j * 32 + 32 + col, dv1)
            else:
                for j in tl.static_range(4):
                    dy = _bf(diffs[j]) + _bf(dnum * values[j])
                    tl.store(DY + base + j * 32, dy)
                    dv = _bf(-diffs[j] * proj)
                    # v * v contributes twice, with a BF16 addition each time.
                    term = _bf(dden * values[j])
                    dv = _bf(_bf(_bf(dv + term) + term) + _bf(dnum * ys[j]))
                    if GROUP != 2:
                        tl.store(DV + base + j * 32, dv)
                    elif h == 0:
                        dvalues += (dv,)
                    else:
                        tl.store(DV + own * 128 + j * 32 + col, dvalues[j] + dv)


class _XSAGate(torch.autograd.Function):
    """Remove the own-value component and apply the attention output gate."""

    @staticmethod
    def forward(ctx, y, v, gate, out_dtype, fuse=False):
        ctx.fuse = fuse
        y, v, gate = y.contiguous(), v.contiguous(), gate.contiguous()
        out = torch.empty_like(y, dtype=out_dtype)
        group = y.size(2) // v.size(2)
        groups = gate.numel() // (2 if group == 2 else 1)
        # Four independent warps avoid the residency limit of single-warp
        # blocks on sm_90. Odd group counts retain the single-warp path.
        warps = 4 if groups % 4 == 0 and torch.cuda.get_device_capability(y.device) == (9, 0) else 1
        ctx.warps = warps
        stats = None
        if (fuse and group == 2 and warps == 4 and out_dtype == torch.bfloat16
                and y.dtype == v.dtype == gate.dtype == torch.bfloat16):
            _count("attention.xsa_stats")
            stats = y.new_empty((groups, 5), dtype=torch.float32)
        ctx.save_for_backward(y, v, gate, stats)
        _xsa_kernel[(groups // warps,)](
            y, v, gate, out, None, None, None, None, group, False, fuse,
            WARPS=warps, Stats=stats, num_warps=warps, enable_fp_fusion=False,
        )
        return out

    @staticmethod
    def backward(ctx, g):
        y, v, gate, stats = ctx.saved_tensors
        group = y.size(2) // v.size(2)
        groups = gate.numel() // (2 if group == 2 else 1)
        warps = ctx.warps
        dy = torch.empty_like(y)
        dv = torch.empty_like(v if group == 2 else y)
        dg = torch.empty_like(gate)
        _xsa_kernel[(groups // warps,)](
            y, v, gate, None, g.contiguous(), dy, dv, dg, group, True, ctx.fuse,
            WARPS=warps, Stats=stats, num_warps=warps, enable_fp_fusion=False,
        )
        if group > 2:
            dv = dv.unflatten(2, (v.size(2), group)).sum(3)
        return dy, dv, dg, None, None


class _QKNormRoPE(torch.autograd.Function):
    """Per-head RMSNorm, split-half rotary, optional key shift and query scaling."""

    @staticmethod
    def forward(ctx, x, cos, sin, starts, eps, scale):
        x = x.contiguous()
        ctx.save_for_backward(x, cos, sin, starts)
        ctx.eps = eps
        ctx.scale = scale
        return _QKNormRoPE._run(x, cos, sin, starts, eps, scale, None)

    @staticmethod
    def _run(x, cos, sin, starts, eps, scale, g):
        b, t, h, _ = x.shape
        m = b * t * h
        out = torch.empty_like(x)
        _qk_kernel[(triton.cdiv(m, 16),)](
            x, cos, sin, starts, g, out, m, t, h, eps, scale, starts is not None, g is not None,
            R=16, num_warps=4, enable_fp_fusion=False,
        )
        return out

    @staticmethod
    def backward(ctx, g):
        dx = _QKNormRoPE._run(*ctx.saved_tensors, ctx.eps, ctx.scale, g.contiguous())
        return dx, None, None, None, None, None


@triton.jit
def _head_input_grad(DQ, DK, DV, DG, W, DX, M, D: tl.constexpr, H: tl.constexpr,
                     BM: tl.constexpr, BD: tl.constexpr):
    # Sum the gate, value, key and query contributions in autograd order.
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BD + tl.arange(0, BD)
    live = (row < M)[:, None] & (col < D)[None, :]
    off = row[:, None] * D + col[None, :]
    # Pad the narrow contraction to one BF16 tensor-core tile to keep
    # the GEMM reduction order even when heads cancel one another.
    h = tl.arange(0, 16)
    dg = tl.load(DG + row[:, None] * H + h[None, :],
                 (row < M)[:, None] & (h < H)[None, :], 0.)
    w = tl.load(W + h[:, None] * D + col[None, :],
                (h < H)[:, None] & (col < D)[None, :], 0.)
    dot = tl.dot(dg, w)
    v = tl.load(DV + off, live, 0.).to(tl.float32)
    k = tl.load(DK + off, live, 0.).to(tl.float32)
    q = tl.load(DQ + off, live, 0.).to(tl.float32)
    total = _bf(_bf(_bf(dot) + v) + k) + q
    tl.store(DX + off, total, live)


@triton.jit
def _qkv_fwd(X, WQ, WK, WV, OQ, OK, OV, D: tl.constexpr, Q: tl.constexpr, V: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
             WG=None, OG=None, H: tl.constexpr = 0):
    # Neighbouring programs share an input tile. Select the two tensor
    # maps for each output head without packing the weights or activations.
    pid = tl.program_id(0)
    count: tl.constexpr = (Q + 2 * V) // BN
    row = pid // count * BM
    if WG is not None:
        # Only the first query tile computes the head gate. Both FP32
        # accumulators consume the same input tile in channel order.
        # TMA zero-fills weight rows beyond H, which are never stored.
        if pid % count == 0:
            gate = tl.zeros((BM, 16), tl.float32)
            acc0 = tl.zeros((BM, BN), tl.float32)
            for k in range(0, D, BK):
                x = tl._experimental_descriptor_load(X, [row, k], [BM, BK], tl.bfloat16)
                g = tl._experimental_descriptor_load(WG, [0, k], [16, BK], tl.bfloat16)
                b0 = tl._experimental_descriptor_load(WQ, [0, k], [BN, BK], tl.bfloat16)
                acc0 = tl.dot(x, tl.trans(b0), acc0)
                gate = tl.dot(x, tl.trans(g), gate)
            tl._experimental_descriptor_store(OQ, acc0.to(tl.bfloat16), [row, 0])
            h = tl.arange(0, 16)
            tl.store(OG + (row + tl.arange(0, BM))[:, None] * H + h[None, :], gate, h[None, :] < H)
            return
    head = pid % count * BN
    w = tl.where(head < Q, WQ, tl.where(head < Q + V, WK, WV))
    out = tl.where(head < Q, OQ, tl.where(head < Q + V, OK, OV))
    col = tl.where(head < Q, head, tl.where(head < Q + V, head - Q, head - Q - V))
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(0, D, BK):
        a = tl._experimental_descriptor_load(X, [row, k], [BM, BK], tl.bfloat16)
        b = tl._experimental_descriptor_load(w, [col, k], [BN, BK], tl.bfloat16)
        acc = tl.dot(a, tl.trans(b), acc)
    tl._experimental_descriptor_store(out, acc.to(tl.bfloat16), [row, col])


def _project_heads(x, wq, wk, wv, wg):
    m, d = x.numel() // x.size(-1), x.size(-1)
    q, v = wq.size(0), wv.size(0)
    if (torch.cuda.is_current_stream_capturing() and m >= 4096 and m % 128 == 0
            and q == d and d % 128 == 0 and v == wk.size(0) and 0 < v <= q and v % 128 == 0
            and all(w.device == x.device and w.ndim == 2 for w in (wq, wk, wv))
            and wq.size(1) == wk.size(1) == wv.size(1) == d
            and hasattr(tl, "_experimental_descriptor_store") and _can_map_tiles(x, wq, wk, wv)):
        _count("attention.qkv_forward")
        outputs = tuple(x.new_empty((*x.shape[:-1], n)) for n in (q, v, v))
        gate, gate_map = None, None
        h = wg.size(0)
        if (d == h * 128 and h in (2, 4, 6, 8) and wg.shape == (h, d)
                and wg.device == x.device and _can_map_tiles(wg)):
            _count("attention.qkv_gate")
            gate = x.new_empty((*x.shape[:-1], h))
            gate_map = _tile_map(wg, 16, 64)
        _qkv_fwd[(m // 128 * ((q + 2 * v) // 128),)](
            *(_tile_map(t, 128, 64) for t in (x, wq, wk, wv)),
            *(_tile_map(y, 128, 128) for y in outputs),
            d, q, v, 128, 128, 64, gate_map, gate, h, num_warps=4, num_stages=3 if gate is not None else 2,
        )
        return *outputs, gate
    return *(torch.nn.functional.linear(x, w) for w in (wq, wk, wv)), None


@triton.jit
def _projection_dx(DQ, DK, DV, DG, WQ, WK, WV, WG, DX,
                   H: tl.constexpr, Q: tl.constexpr, V: tl.constexpr, D: tl.constexpr,
                   BM: tl.constexpr, BD: tl.constexpr, BK: tl.constexpr, X=None, GP=None):
    # Each projection has its own FP32 accumulator, rounded to BF16
    # before the sum to match the separate linear backwards.
    pid = tl.program_id(0)
    if GP is not None:
        # Issue the shorter gate contractions in the last wave of dX.
        tile = pid - (8192 // BM) * (D // BD)
        if tile >= 0:
            _head_gate_tile(X, DG, GP, tile // (D // 256), tile % (D // 256), D, H, 512, 256, BK)
            return
    m = pid // (D // BD) * BM
    n = pid % (D // BD) * BD
    row = m + tl.arange(0, BM)
    col = n + tl.arange(0, BD)
    h = tl.arange(0, 16)
    dg = tl.load(DG + row[:, None] * H + h[None, :], h[None, :] < H, 0.)
    wg = tl.load(WG + h[:, None] * D + col[None, :], h[:, None] < H, 0.)
    gate = _bf16x2(tl.dot(dg, wg))
    v = _projection_tile(DV, WV, m, n, V, BM, BD, BK)
    total = _add_bf16x2(gate, v)
    k = _projection_tile(DK, WK, m, n, V, BM, BD, BK)
    total = _add_bf16x2(total, k)
    q = _projection_tile(DQ, WQ, m, n, Q, BM, BD, BK)
    tl.store(DX + row[:, None] * D + col[None, :], _add_bf16x2(total, q))


@triton.jit
def _gate_logits(X, W, Y, D: tl.constexpr, H: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    token = tl.program_id(0) * BM + tl.arange(0, BM)
    head = tl.arange(0, 16)
    acc = tl.zeros((BM, 16), tl.float32)
    for start in range(0, D, BK):
        k = start + tl.arange(0, BK)
        x = tl.load(X + token[:, None] * D + k[None, :])
        w = tl.load(W + head[None, :] * D + k[:, None], head[None, :] < H, 0.)
        acc = tl.dot(x, w, acc)
    tl.store(Y + token[:, None] * H + head[None, :], acc, head[None, :] < H)


def _head_gate_grad(dg, x):
    # On sm_90 the six-head, d768 contraction underfills the GPU. At
    # these token counts its cuBLAS reduction matches a left-to-right
    # sum of FP32 partials over 512 tokens. Other shapes can use a
    # different reduction order, particularly for cancelling gradients.
    m, d = x.shape
    h = dg.size(1)
    if not (h == 6 and d == h * 128 and m in (4096, 8192) and dg.is_contiguous()):
        return dg.t().mm(x)
    _count("attention.gate_dw")
    parts = m // 512
    buf = x.new_empty((parts, h, d), dtype=torch.float32)
    dw = x.new_empty((h, d))
    _head_gate_partials[(parts, d // 64)](x, dg, buf, d, h, 512, 64, 64, num_warps=2, num_stages=3)
    _head_gate_finish[(h * d // 128,)](buf, dw, h * d, parts, 128, num_warps=1)
    return dw


@triton.jit
def _qkv_dw_tma(Q, K, V, X, DQ, Dest, Slot, P, D: tl.constexpr, M: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Plane zero runs a full dot product for dWq. The two remaining
    # planes compute the half-length FP32 partials for dWk and dWv.
    tile = tl.program_id(0)
    plane = tl.program_id(1)
    row = tile // (D // BN) * BM
    col = tile % (D // BN) * BN
    cols = col + tl.arange(0, BN)
    if plane == 0:
        acc = _gate_dw_tile(Q, X, row, col, 0, M, BM, BN, BK)
        dest = tl.load(Dest + Slot)
        out = tl.multiple_of(tl.where(dest == 0, DQ, dest.to(tl.pointer_type(tl.bfloat16))), 8)
        rows = row + tl.arange(0, BM)
        tl.store(out + rows[:, None] * D + cols[None, :], acc)
    else:
        value = row >= D // 2
        grad = tl.where(value, V, K)
        start = (plane - 1) * (M // 2)
        val = _gate_dw_tile(grad, X, row % (D // 2), col, start, M // 2, BM, BN, BK)
        base = P + (plane - 1) * D * D
        rows = row + tl.arange(0, BM)
        tl.store(base + rows[:, None] * D + cols[None, :], val)


def _qkv_weight_grads(q, k, v, x, wq, wk, wv, capture, gate_parts, dwg):
    # Match the sm_90 BF16 GEMM reduction order only for full-width
    # queries and half-width keys and values with these token counts.
    if (capture is None or x.shape != (8192, 768) or q.shape != x.shape
            or k.shape != (8192, 384) or v.shape != k.shape or wq.shape != (768, 768)
            or wk.shape != (384, 768) or wv.shape != wk.shape
            or not _can_map_tiles(q, k, v, x, wq, wk, wv)):
        return None
    slots = [capture.slots.get(w.data_ptr()) for w in (wq, wk, wv)]
    if None in slots:
        return None
    _count("attention.qkv_dw")
    dq, dk, dv = grads = tuple(torch.empty_like(w) for w in (wq, wk, wv))
    capture.writes.extend(zip(slots, grads))
    m, d = x.shape
    partials = x.new_empty((2, d, d), dtype=torch.float32)
    _qkv_dw_tma[((d // 64) * (d // 128), 3)](
        *(_tile_map(t, 128, 64) for t in (q, k, v)), _tile_map(x, 128, 128),
        dq, capture.addresses, slots[0], partials, d, m, 64, 128, 128, num_warps=4, num_stages=4,
    )
    gate_tiles = dwg.numel() // 128 if gate_parts is not None else 0
    _gate_dw_sum[(d * d // 1024 + gate_tiles,)](
        partials, dk, dv, d * d // 2, 1024, capture.addresses, slots[1], slots[2],
        PARTS=2, GP=gate_parts, GW=dwg if gate_parts is not None else None,
    )
    return grads


class _HeadProjections(torch.autograd.Function):
    """Standard BF16 attention projections with a shared input gradient."""

    @staticmethod
    def forward(ctx, x, wq, wk, wv, wg):
        ctx.dw_capture = _capture_dw.get()
        ctx.save_for_backward(x, wq, wk, wv, wg)
        q, k, v, gate = _project_heads(x, wq, wk, wv, wg)
        if gate is not None:
            return q, k, v, gate
        m, d, h = x.numel() // x.size(-1), x.size(-1), wg.size(0)
        if (torch.cuda.is_current_stream_capturing() and m >= 4096 and m % 64 == 0
                and d == h * 128 and h in (2, 4, 6, 8)
                and torch.cuda.get_device_capability(x.device) == (9, 0)):
            # The narrow gate needs only a register tile padded to 16
            # columns. Leave the sigmoid unchanged.
            _count("attention.gate_projection")
            gate = x.new_empty((*x.shape[:-1], h))
            _gate_logits[(m // 64,)](x, wg, gate, d, h, 64, 128, num_warps=4, num_stages=3)
        else:
            gate = torch.nn.functional.linear(x, wg)
        return q, k, v, gate

    @staticmethod
    def backward(ctx, dq, dk, dv, dg):
        x, wq, wk, wv, wg = ctx.saved_tensors
        d = x.size(-1)
        flat = x.view(-1, d)
        m = flat.size(0)
        dq, dk, dv, dg = (g.reshape(m, -1) for g in (dq, dk, dv, dg))
        dx = torch.empty_like(x)
        h, q, v = wg.size(0), wq.size(0), wv.size(0)
        gate_parts = None
        # Capture by-value tensor maps for stable addresses in the local
        # training graph. Ordinary eager and non-sm_90 calls retain
        # cuBLAS for the three full projections.
        if (torch.cuda.is_current_stream_capturing() and m >= 4096 and m % 64 == 0 and d % 128 == 0
                and v == wk.size(0) and v % 64 == 0 and q % 64 == 0
                and dg.dtype == torch.bfloat16 and _can_map_tiles(dq, dk, dv, wq, wk, wv)):
            _count("attention.projection_dx")
            tiles = m // 64 * (d // 128)
            if (ctx.dw_capture is not None and (m, d, h, q, v) == (8192, 768, 6, 768, 384)
                    and _can_map_tiles(dg, flat)):
                _count("attention.gate_dw_overlap")
                gate_parts = x.new_empty((m // 512, h, d), dtype=torch.float32)
                tiles += (m // 512) * (d // 256)
            _projection_dx[(tiles,)](
                *(_tile_map(g, 64, 64) for g in (dq, dk, dv)), dg.contiguous(),
                *(_tile_map(w, 64, 128) for w in (wq, wk, wv)), wg, dx, h, q, v, d,
                64, 128, 64, flat if gate_parts is not None else None, gate_parts, num_warps=4, num_stages=3,
            )
            dwg = torch.empty_like(wg) if gate_parts is not None else _head_gate_grad(dg, flat)
        else:
            _head_input_grad[(triton.cdiv(m, 32), triton.cdiv(d, 128))](
                dq.mm(wq), dk.mm(wk), dv.mm(wv), dg.contiguous(), wg, dx, m, d,
                wg.size(0), 32, 128, num_warps=4,
            )
            dwg = dg.t().mm(flat)
        qkv = _qkv_weight_grads(dq, dk, dv, flat, wq, wk, wv, ctx.dw_capture, gate_parts, dwg)
        if qkv is not None:
            return dx, *qkv, dwg
        if gate_parts is not None:
            _head_gate_finish[(h * d // 128,)](gate_parts, dwg, h * d, m // 512, 128, num_warps=1)
        dwq = dq.t().mm(flat)
        kv = _paired_weight_grads(dk, dv, flat, wk, wv, ctx.dw_capture)
        if kv is None:
            kv = dk.t().mm(flat), dv.t().mm(flat)
        else:
            _count("attention.paired_dw")
        return dx, dwq, *kv, dwg

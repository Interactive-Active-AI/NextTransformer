"""Stream broadcast, learned RMSNorm, low-rank gate, and shared sm_90 TMA weight-grad kernels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flash_residuals.ops.common._primitives import _bf, _quad
from moe.speedups._state import _capture_dw, _capture_single_document, _count
from moe.speedups._tma import _can_map_tiles, _tile_map


@triton.jit
def _broadcast_four(S, X, D: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr, BACKWARD: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid // (D // BD) * BM + tl.arange(0, BM)
    cols = pid % (D // BD) * BD + tl.arange(0, BD)
    ptr = S + rows[:, None] * (4 * D) + cols[None, :]
    off = rows[:, None] * D + cols[None, :]
    if BACKWARD:
        # ATen starts with positive zero and accumulates streams in order.
        value = tl.full((BM, BD), 0., tl.float32)
        for j in tl.static_range(4):
            value += tl.load(ptr + j * D).to(tl.float32)
        tl.store(X + off, value)
    else:
        value = tl.load(X + off)
        for j in tl.static_range(4):
            tl.store(ptr + j * D, value)


class _BroadcastFour(torch.autograd.Function):
    """Materialize four streams from one embedding and reduce their gradients."""

    @staticmethod
    def forward(ctx, x):
        b, t, d = x.shape
        out = x.new_empty((b, t, 4, d))
        _broadcast_four[(b * t // 8 * (d // 256),)](out, x, d, 8, 256, False, num_warps=4)
        return out

    @staticmethod
    def backward(ctx, grad):
        b, t, _, d = grad.shape
        dx = grad.new_empty((b, t, d))
        _broadcast_four[(b * t // 4 * (d // 256),)](grad.contiguous(), dx, d, 4, 256, True, num_warps=8)
        return dx


def _initial_streams(x, streams):
    # Only the hook-free graph is known to materialize the expanded view
    # immediately in the first block. Preserve the view everywhere else.
    if (_capture_single_document.get() and streams == 4 and x.ndim == 3
            and x.dtype == torch.bfloat16 and x.is_contiguous() and x.size(-1) % 256 == 0
            and 4096 <= x.size(0) * x.size(1) and x.size(0) * x.size(1) % 8 == 0
            and 0 < x.numel() < 2**29 and torch.cuda.get_device_capability(x.device) == (9, 0)):
        _count("broadcast_four")
        return _BroadcastFour.apply(x)
    return x.unsqueeze(-2).expand(-1, -1, streams, -1)


@triton.jit
def _warp_sum32(x, WARPS: tl.constexpr = 1):
    """Butterfly sum of independent 32-column vectors, one value per lane."""
    tl.static_assert(x.shape[0] == 32 * WARPS)
    for shift in tl.static_range(5):
        other = tl.inline_asm_elementwise(
            "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
            constraints="=f,f,r", args=[x, tl.full(x.shape, 1 << shift, tl.int32)],
            dtype=tl.float32, is_pure=True, pack=1,
        )
        x = x + other
    return x


# The learned gain and epsilon here differ from the parameterless residual RMSNorm.
# Save just one FP32 reciprocal per token in addition to the BF16 inputs.
@triton.jit
def _learned_rms_fwd(X, W, Y, R, rows, eps, D: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr,
                     ATTN=None, DOTS=None, MIXED=None):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    d = tl.arange(0, BD)
    off = m[:, None] * D + d[None, :]
    valid = (m[:, None] < rows) & (d[None, :] < D)
    x = tl.load(X + off, valid, 0.).to(tl.float32)
    if ATTN is not None:
        # SimpleHC Eq. 4 has a BF16 multiply followed by a BF16 addition.
        a = tl.load(ATTN + off, valid, 0.).to(tl.float32)
        scale = _bf(tl.load(DOTS + m * 4 + 2, m < rows, 0.))
        x = _bf(x + _bf(a * scale[:, None]))
        tl.store(MIXED + off, x, valid)
    w = tl.load(W + d, d < D, 0.).to(tl.float32)
    r = libdevice.rsqrt(tl.sum(x * x, 1) * (1.0 / D) + eps)
    tl.store(R + m, r, m < rows)
    tl.store(Y + off, x * r[:, None] * w[None, :], valid)


@triton.jit
def _learned_rms_bwd(X, W, R, DY, DX, DW, rows, D: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr):
    pid = tl.program_id(0)
    m = pid * BM + tl.arange(0, BM)
    d = tl.arange(0, BD)
    off = m[:, None] * D + d[None, :]
    valid = (m[:, None] < rows) & (d[None, :] < D)
    x = tl.load(X + off, valid, 0.).to(tl.float32)
    dy = tl.load(DY + off, valid, 0.).to(tl.float32)
    w = tl.load(W + d, d < D, 0.).to(tl.float32)
    r = tl.load(R + m, m < rows, 0.)
    norm = x * r[:, None]
    g = dy * w[None, :]
    dot = tl.sum(g * x, 1)
    dx = g * r[:, None] - norm * (dot * (r * r) * (1.0 / D))[:, None]
    tl.store(DX + off, dx, valid)
    # Independent FP32 partials, so no global atomics on the shared gain.
    tl.store(DW + pid * D + d, tl.sum(dy * norm, 0), d < D)


@triton.jit
def _rms_768_bwd(X, W, R, DY, DX, DW):
    # One warp covers three 256-column vectors, reusing the gains for
    # eight rows. Keep the same partials and FP32 order as the 8x1024
    # reduction, where a fourth warp contributes only zeros.
    pid = tl.program_id(0)
    d = tl.arange(0, 256)
    w = ()
    dw = ()
    for i in tl.static_range(3):
        w += (tl.load(W + i * 256 + d).to(tl.float32),)
        dw += (tl.zeros((256,), tl.float32),)
    for j in tl.static_range(8):
        # The first FMA accumulates row zero into the row-one product.
        row = pid * 8 + (1 - j if j < 2 else j)
        off = row * 768 + d
        r = tl.load(R + row)
        dots = ()
        grads = ()
        norms = ()
        partials = ()
        for i in tl.static_range(3):
            x = tl.load(X + off + i * 256).to(tl.float32)
            y = tl.load(DY + off + i * 256).to(tl.float32)
            g = y * w[i]
            norm = x * r
            dots += (tl.sum(g * x, 0),)
            grads += (g,)
            norms += (norm,)
            partials += (y * norm if j == 0 else tl.fma(y, norm, dw[i]),)
        dw = partials
        dot = dots[0] + dots[2] + dots[1]
        scale = dot * (r * r) * (1.0 / 768)
        for i in tl.static_range(3):
            tl.store(DX + off + i * 256, grads[i] * r - norms[i] * scale)
    for i in tl.static_range(3):
        tl.store(DW + pid * 768 + i * 256 + d, dw[i])


class _LearnedRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        d = x.size(-1)
        rows = x.numel() // d
        r = x.new_empty(rows, dtype=torch.float32)
        y = torch.empty_like(x)
        _learned_rms_fwd[(triton.cdiv(rows, 4),)](
            x, w, y, r, rows, eps, d, triton.next_power_of_2(d), 4, enable_fp_fusion=False,
        )
        ctx.save_for_backward(x, w, r)
        return y

    @staticmethod
    def backward(ctx, dy):
        return *_learned_rms_grad(*ctx.saved_tensors, dy), None


@triton.jit
def _gain_sum(P, Y, G: tl.constexpr, D: tl.constexpr, B: tl.constexpr):
    # ATen reduces aligned FP32 columns with four warps and four
    # accumulators per lane. Reproduce its tree locally per column tile.
    BLOCKS: tl.constexpr = 1 if G < 1024 else G // 64
    STRIDE: tl.constexpr = 4 * BLOCKS
    cols = tl.program_id(0) * B + tl.arange(0, B)
    offsets = tl.arange(0, STRIDE)[:, None] * D + cols[None, :]
    local = tl.zeros((STRIDE, B), tl.float32)
    for i in tl.static_range(4):
        part = tl.zeros((STRIDE, B), tl.float32)
        for k in tl.static_range(G // (4 * STRIDE)):
            part += tl.load(P + offsets + (i + 4 * k) * STRIDE * D)
        local += part
    a, b, c, e = _quad(tl.trans(local), BLOCKS)
    sums = (a + c) + (b + e)
    if BLOCKS == 16:
        # Global reduction accumulates every fourth block in order.
        groups = tl.permute(tl.reshape(sums, (B, 4, 4)), (0, 2, 1))
        p, q, r, s = _quad(tl.reshape(groups, (B, 16)), 4)
        h, j, k0, l = _quad(p + q + r + s, 1)
        sums = (h + k0) + (j + l)
    tl.store(Y + cols, tl.reshape(sums, (B,)))


def _learned_rms_grad(x, w, r, dy):
    rows, d = r.numel(), w.numel()
    dx = torch.empty_like(x)
    groups = triton.cdiv(rows, 8)
    dw = r.new_empty((groups, d))
    grad = dy.contiguous()
    if (d == 768 and rows >= 4096 and rows % 8 == 0 and x.dtype == grad.dtype == w.dtype == torch.bfloat16
            and x.data_ptr() % 16 == grad.data_ptr() % 16 == w.data_ptr() % 16 == 0
            and torch.cuda.get_device_capability(w.device) == (9, 0)):
        _count("learned_rms.warp")
        _rms_768_bwd[(groups,)](x, w, r, grad, dx, dw, num_warps=1)
    else:
        _learned_rms_bwd[(groups,)](
            x, w, r, grad, dx, dw, rows, d, triton.next_power_of_2(d), 8,
        )
    if (w.dtype == torch.bfloat16 and d % 128 == 0 and 128 <= d <= 2048
            and 64 <= groups <= 1024 and groups & (groups - 1) == 0
            and torch.cuda.get_device_capability(w.device) == (9, 0)):
        grad = w.new_empty(d)
        _gain_sum[(d // 4,)](dw, grad, groups, d, 4, num_warps=2 if groups == 1024 else 1)
        return dx, grad
    return dx, dw.sum(0).to(w.dtype)


@triton.jit
def _silu(val):
    # ATen SiLU uses a division, including for subnormal values.
    return tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;", constraints="=f,f,f", args=[val, 1. + libdevice.exp(-val)],
        dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _gate_sigmoid(val):
    # The numerator is always one. Use the correctly rounded FP32
    # reciprocal without FTZ, including for subnormal sigmoid outputs.
    denom = 1. + libdevice.exp(-val)
    return tl.inline_asm_elementwise(
        "rcp.rn.f32 $0, $1;", constraints="=f,f",
        args=[denom], dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _silu_grad(val, grad):
    # Match silu_backward's FP32 products and fused 1 + val * (1 - s).
    s = _gate_sigmoid(val)
    return (grad * s) * tl.fma(val, 1. - s, tl.full(val.shape, 1., tl.float32))


@triton.jit
def _gate_down(X, Down, H, Act, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Round the FP32 projection once, saving both inputs needed by the VJP.
    row = tl.program_id(0) // (128 // BN) * BM
    col = tl.program_id(0) % (128 // BN) * BN
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(0, D, BK):
        x = tl._experimental_descriptor_load(X, [row, k], [BM, BK], tl.bfloat16)
        w = tl._experimental_descriptor_load(Down, [col, k], [BN, BK], tl.bfloat16)
        acc = tl.dot(x, tl.trans(w), acc)
    idx = (row + tl.arange(0, BM))[:, None] * 128 + col + tl.arange(0, BN)[None, :]
    val = _bf(acc)
    tl.store(H + idx, val)
    tl.store(Act + idx, _silu(val))


@triton.jit
def _gate_project(A, Weight, X, Gate, Y, D: tl.constexpr, R: tl.constexpr,
                  BACKWARD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """Expand a low-rank projection, rounding the matmul before the gate."""
    pid = tl.program_id(0)
    m = pid // (D // BN) * BM + tl.arange(0, BM)
    d = pid % (D // BN) * BN + tl.arange(0, BN)
    k = tl.arange(0, R)
    a = tl.load(A + m[:, None] * R + k[None, :])
    if BACKWARD:
        w = tl.load(Weight + k[:, None] * D + d[None, :])
    else:
        w = tl.load(Weight + d[None, :] * R + k[:, None])
    off = m[:, None] * D + d[None, :]
    x = tl.load(X + off)
    proj = tl.dot(a, w).to(tl.bfloat16)
    if BACKWARD:
        # Round both paths separately before adding.
        g = tl.load(Gate + off)
        # For a final FP32 gate, autocast normally widens the head gradient
        # before the gate product. Do that conversion here in registers.
        y = proj + (x.to(Y.dtype.element_ty) * g)
    else:
        g = _gate_sigmoid(proj.to(tl.float32)).to(tl.bfloat16)
        tl.store(Gate + off, g)
        y = g * x
    tl.store(Y + off, y)


@triton.jit
def _gate_derivative(X, G, DY, DZ, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + i)
    g = tl.load(G + i)
    dy = tl.load(DY + i)
    # ATen multiplies by the complement first. Both products and the
    # subtraction have a BF16 rounding boundary in sigmoid_backward.
    comp = (1. - g.to(tl.float32)).to(tl.bfloat16)
    tl.store(DZ + i, ((dy * x).to(tl.bfloat16) * comp) * g)


@triton.jit
def _gate_dh(X, G, DY, Up, DZ, DH, H, D: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    # Write dz for the weight gradient while consuming each tile for dHidden.
    row = tl.program_id(0) * BM
    m = row + tl.arange(0, BM)
    r = tl.arange(0, 128)
    acc = tl.zeros((BM, 128), tl.float32)
    for k in range(0, D, BK):
        d = k + tl.arange(0, BK)
        off = m[:, None] * D + d[None, :]
        x = tl._experimental_descriptor_load(X, [row, k], [BM, BK], tl.bfloat16)
        g = tl._experimental_descriptor_load(G, [row, k], [BM, BK], tl.bfloat16)
        dy = tl._experimental_descriptor_load(DY, [row, k], [BM, BK], tl.bfloat16)
        w = tl._experimental_descriptor_load(Up, [k, 0], [BK, 128], tl.bfloat16)
        comp = (1. - g.to(tl.float32)).to(tl.bfloat16)
        dz = ((dy * x).to(tl.bfloat16) * comp) * g
        tl.store(DZ + off, dz)
        acc = tl.dot(dz, w, acc)
    idx = m[:, None] * 128 + r[None, :]
    h = tl.load(H + idx).to(tl.float32)
    tl.store(DH + idx, _silu_grad(h, _bf(acc)))


@triton.jit
def _gate_dw(DH, Act, X, DZ, Partials, D: tl.constexpr, M: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Alternate tiles from the two skinny products. Both inputs have the
    # rank dimension on the left here, so transpose dUp at the store.
    pid = tl.program_id(0)
    up = pid % 2
    tile = pid // 2
    part = tl.program_id(1)
    row = tile // (D // BN) * BM + tl.arange(0, BM)
    col = tile % (D // BN) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK) + part * (M // 4)
    a = tl.where(up == 0, DH, Act) + row[:, None] + k[None, :] * 128
    b = tl.where(up == 0, X, DZ) + col[None, :] + k[:, None] * D
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(M // (4 * BK)):
        acc = tl.dot(tl.load(a), tl.load(b), acc)
        a += BK * 128
        b += BK * D
    base = Partials + (part * 2 + up) * 128 * D
    if up == 0:
        tl.store(base + row[:, None] * D + col[None, :], acc)
    else:
        tl.store(base + col[None, :] * 128 + row[:, None], acc)


@triton.jit
def _gate_dw_tile(A, B, row, col, start, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(0, K, BK):
        a = tl._experimental_descriptor_load(A, [start + i, row], [BK, BM], tl.bfloat16)
        b = tl._experimental_descriptor_load(B, [start + i, col], [BK, BN], tl.bfloat16)
        acc = tl.dot(tl.trans(a), b, acc)
    return acc


@triton.jit
def _gate_dw_tma(DH, Act, X, DZ, Partials, D: tl.constexpr, M: tl.constexpr,
                 BN: tl.constexpr, BK: tl.constexpr):
    # Keep each tile in its output orientation, including dUp. Both
    # products use the same four contiguous FP32 partials as _gate_dw.
    pid = tl.program_id(0)
    part = tl.program_id(1)
    up = pid % 2
    c = pid // 2 * BN
    rank = tl.arange(0, 128)
    col = c + tl.arange(0, BN)
    start = part * (M // 4)
    base = Partials + (part * 2 + up) * 128 * D
    if up == 0:
        down = _gate_dw_tile(DH, X, 0, c, start, M // 4, 128, BN, BK)
        tl.store(base + rank[:, None] * D + col[None, :], down)
    else:
        grad = _gate_dw_tile(DZ, Act, c, 0, start, M // 4, BN, 128, BK)
        tl.store(base + col[:, None] * 128 + rank[None, :], grad)


@triton.jit
def _head_gate_tile(X, DG, P, part, tile, D: tl.constexpr, H: tl.constexpr, T: tl.constexpr,
                    BN: tl.constexpr, BK: tl.constexpr):
    col = tile * BN + tl.arange(0, BN)
    g = tl.arange(0, 16)
    t = part * T + tl.arange(0, BK)
    acc = tl.zeros((16, BN), tl.float32)
    for b in range(T // BK):
        i = t + BK * b
        a = tl.load(DG + i[None, :] * H + g[:, None], g[:, None] < H, 0.)
        x = tl.load(X + i[:, None] * D + col[None, :])
        acc = tl.dot(a, x, acc)
    tl.store(P + (part * H + g[:, None]) * D + col[None, :], acc, g[:, None] < H)


@triton.jit
def _head_gate_partials(X, DG, P, D: tl.constexpr, H: tl.constexpr, T: tl.constexpr,
                        BN: tl.constexpr, BK: tl.constexpr):
    _head_gate_tile(X, DG, P, tl.program_id(0), tl.program_id(1), D, H, T, BN, BK)


@triton.jit
def _head_gate_finish(P, Out, SIZE: tl.constexpr, PARTS: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = tl.zeros((BLOCK,), tl.float32)
    for i in tl.static_range(PARTS):
        total += tl.load(P + i * SIZE + col)
    tl.store(Out + col, total)


@triton.jit
def _gate_dw_sum(P, W0, W1, N: tl.constexpr, B: tl.constexpr, Dest=None, Down=None, Up=None,
                 PARTS: tl.constexpr = 4, GP=None, GW=None):
    i = tl.program_id(0)
    if GP is not None:
        # The first blocks finish the six-head projection alongside the
        # two K/V reductions. Each sums its 16 FP32 partials in order.
        if i < 6 * 768 // 128:
            _head_gate_finish(GP, GW, 6 * 768, 16, 128)
            return
        i -= 6 * 768 // 128
    off = i // 2 * B + tl.arange(0, B)
    p = P + (i % 2) * N + off
    val = tl.load(p)
    for part in tl.static_range(1, PARTS):
        val += tl.load(p + part * 2 * N)
    out = tl.where(i % 2 == 0, W0, W1)
    if Dest is not None:
        ptr = tl.load(Dest + tl.where(i % 2 == 0, Down, Up))
        out = tl.multiple_of(tl.where(ptr == 0, out, ptr.to(tl.pointer_type(tl.bfloat16))), 8)
    tl.store(out + off, val)


@triton.jit
def _paired_dw_tma(A, B, X, P, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Adjacent tiles contract two different gradients against the same input.
    pid = tl.program_id(0)
    part = tl.program_id(1)
    grad = tl.where(pid % 2 == 0, A, B)
    row = pid // 2 // (N // BN) * BM
    col = pid // 2 % (N // BN) * BN
    acc = _gate_dw_tile(grad, X, row, col, part * K, K, BM, BN, BK)
    base = P + (2 * part + pid % 2) * M * N
    r = row + tl.arange(0, BM)
    c = col + tl.arange(0, BN)
    tl.store(base + r[:, None] * N + c[None, :], acc)


def _paired_weight_grads(a, b, x, wa, wb, capture):
    # For these shapes the sm_90 BF16 GEMMs reduce two 4096-token
    # partials in FP32. Other shapes can require different splits.
    if (capture is None or x.shape != (8192, 768) or a.shape not in ((8192, 512), (8192, 384))
            or b.shape != a.shape or wa.shape != (a.size(1), x.size(1)) or wb.shape != wa.shape
            or not _can_map_tiles(a, b, x, wa, wb)):
        return None
    sa, sb = capture.slots.get(wa.data_ptr()), capture.slots.get(wb.data_ptr())
    if sa is None or sb is None:
        return None
    m, n = a.size(1), x.size(1)
    dw0, dw1 = torch.empty_like(wa), torch.empty_like(wb)
    capture.writes.extend(((sa, dw0), (sb, dw1)))
    partials = x.new_empty((2, 2, m * n), dtype=torch.float32)
    _paired_dw_tma[(2 * (m // 128) * (n // 128), 2)](
        *(_tile_map(t, 64, 128) for t in (a, b, x)), partials, m, n, x.size(0) // 2,
        128, 128, 64, num_warps=4, num_stages=4 if m == 384 else 5,
    )
    _gate_dw_sum[(2 * m * n // 1024,)](
        partials, dw0, dw1, m * n, 1024, capture.addresses, sa, sb, PARTS=2,
    )
    return dw0, dw1


def _gate_weight_grads(dh, act, flat, dz, redirect=None):
    """Pair dDown = dh.T @ flat and dUp = dz.T @ act in one split-K grid."""
    m, d = flat.shape
    # Four equal, contiguous slices give the thin products enough tiles
    # for sm_90. Accumulate the slices in FP32, rounding only on output.
    if not (4096 <= m <= 8192 and m % 256 == 0 and 512 <= d <= 1024
            and act.is_contiguous() and dh.is_contiguous()):
        return dh.t().mm(flat), dz.t().mm(act)
    _count("gate_weight_grads")
    partials = flat.new_empty((4, 2, 128 * d), dtype=torch.float32)
    dd, du = flat.new_empty((128, d)), flat.new_empty((d, 128))
    grid = (2 * (d // 64), 4)
    if (torch.cuda.is_current_stream_capturing() and m % 512 == 0
            and _can_map_tiles(dh, act, flat, dz)):
        _count("gate_dw_tma")
        _gate_dw_tma[grid](
            _tile_map(dh, 128, 128), _tile_map(act, 128, 128),
            _tile_map(flat, 128, 64), _tile_map(dz, 128, 64),
            partials, d, m, 64, 128, num_warps=4, num_stages=4,
        )
    else:
        _gate_dw[grid](dh, act, flat, dz, partials, d, m, 128, 64, 64, num_warps=4, num_stages=4)
    dest = down = up = None
    if redirect is not None:
        capture, down, up = redirect
        dest = capture.addresses
        capture.writes.extend(((down, dd), (up, du)))
    _gate_dw_sum[(2 * 128 * d // 512,)](partials, dd, du, 128 * d, 512, dest, down, up)
    return dd, du


class _LowRankGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, down, up):
        d = x.size(-1)
        # Autocast projects BF16 activations even when the final norm
        # returns FP32. Retain x in its original dtype for both products.
        flat = x.view(-1, d).to(down.dtype)
        # Split the rank across two tiles to keep multiple blocks resident.
        # Only pay descriptor setup during capture of large sm_90 batches.
        if (torch.cuda.is_current_stream_capturing() and flat.size(0) >= 8192 and d == 768
                and _can_map_tiles(flat, down)):
            _count("gate_down")
            hidden = flat.new_empty((flat.size(0), 128))
            act = torch.empty_like(hidden)
            _gate_down[(flat.size(0) // 64 * 2,)](
                _tile_map(flat, 64, 128), _tile_map(down, 64, 128), hidden, act, d, 64, 64, 128,
                num_warps=4, num_stages=3, enable_fp_fusion=False,
            )
        else:
            hidden = flat.mm(down.t())
            act = torch.nn.functional.silu(hidden)
        gate = torch.empty_like(x, dtype=up.dtype)
        capture = _capture_dw.get()
        if capture is not None and x is capture.head_input:
            _count("gate.head_cast")
            y = torch.empty_like(gate)
        else:
            y = torch.empty_like(x)
        _gate_project[(x.numel() // (64 * 64),)](
            act, up, x, gate, y, d, down.size(0), False, 64, 64, num_warps=8, enable_fp_fusion=False,
        )
        ctx.save_for_backward(x, down, up, flat, hidden, act, gate)
        ctx.redirect = None
        if capture is not None:
            a = capture.slots.get(down.data_ptr())
            b = capture.slots.get(up.data_ptr())
            if a is not None and b is not None:
                ctx.redirect = capture, a, b
        return y

    @staticmethod
    def backward(ctx, dy):
        x, down, up, flat, hidden, act, gate = ctx.saved_tensors
        d = x.size(-1)
        grad = dy.contiguous()
        dz = torch.empty_like(flat)
        # Use sm_90 descriptors only on replay, where their setup cost
        # is amortized. Smaller batches underfill the single rank tile.
        if (torch.cuda.is_current_stream_capturing() and flat.size(0) >= 8192 and d == 768
                and _can_map_tiles(x, gate, grad, up)):
            _count("gate_dh")
            dh = torch.empty_like(hidden)
            _gate_dh[(flat.size(0) // 64,)](
                _tile_map(x, 64, 64), _tile_map(gate, 64, 64), _tile_map(grad, 64, 64),
                _tile_map(up, 64, 128), dz, dh, hidden, d, 64, 64,
                num_warps=8, num_stages=4, enable_fp_fusion=False,
            )
        else:
            _gate_derivative[(x.numel() // 8192,)](x, gate, grad, dz, 8192, num_warps=8, enable_fp_fusion=False)
            dh = torch.ops.aten.silu_backward(dz.mm(up), hidden)
        dx = torch.empty_like(x)
        _gate_project[(x.numel() // (64 * 128),)](
            dh, down, grad, gate, dx, d, down.size(0), True, 64, 128, num_warps=8, enable_fp_fusion=False,
        )
        return dx, *_gate_weight_grads(dh, act, flat, dz, ctx.redirect)

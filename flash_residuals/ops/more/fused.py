"""Fused Triton kernels and autograd operators for Multi-channel Residual Enrichment (MoRE).

Keeps channel-grouped gates compact at `[B, T, N, G]` granularity rather than materializing
full `[B, T, N, D]` tensors in HBM (covering MoE `D=768, G=64 / D_g=12`, `D=1024, G=16 / D_g=64`,
and `G=1` iHC). Delegates SM90 warp-level MMA CUDA C++ fast paths to `flash_residuals.ops.more._cuda`.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flash_residuals.ops.common._launch import device_properties, launch_triton
from flash_residuals.ops.ihc.fused import _flat_write_kernel, _head_norm
from flash_residuals.ops.mhc.fast import _rstd_only_kernel
from flash_residuals.utils.precision import MAX_ROW, is_cuda_bf16

from ._cuda import (
    _PACKED_RANK_MASK,
    _allow_gate_mma,
    _dual_mma,
    _gate_grad_warp,
    _launch_dual_mma,
    _launch_gate_grad_warp,
    _launch_warp_dx,
    _warp_dx_kernel,
)


def can_use_more_read_triton(
    streams: torch.Tensor,
    projection: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    u: torch.Tensor,
    v_read: torch.Tensor,
    alpha: torch.Tensor,
    bias_g: torch.Tensor,
    groups: int,
    rank: int,
    *,
    v_write: torch.Tensor | None = None,
    read_only: bool = False,
) -> bool:
    if not (is_cuda_bf16(streams) and streams.ndim == 4):
        return False
    b, t, n, d = streams.shape
    m = b * t
    maps = 1 if read_only else 2
    if n not in (2, 4, 8) or d < 64 or d % 4 != 0 or groups < 1 or d % groups != 0 or rank < 1 or n * d > MAX_ROW or m == 0:
        return False
    if streams.device.index != torch.cuda.current_device():
        return False
    tensors = [projection, scales, bias, u, v_read, alpha, bias_g]
    if not read_only:
        if v_write is None or v_write.numel() != rank * n * groups:
            return False
        tensors.append(v_write)
    if (projection.shape != (n * d, maps * n) or u.numel() != n * d * maps * rank
            or scales.shape != (maps,) or alpha.shape != (maps,) or bias.numel() != maps * n
            or bias_g.numel() != maps * n * groups or v_read.numel() != rank * n * groups
            or maps * (n + rank) > 128):
        return False
    return all(
        p.device == streams.device and p.dtype in (torch.float32, torch.bfloat16)
        for p in tensors
    )


def can_use_more_write_triton(
    streams: torch.Tensor,
    update: torch.Tensor,
    post: torch.Tensor,
) -> bool:
    if not (is_cuda_bf16(streams) and is_cuda_bf16(update) and streams.ndim == 4 and update.ndim == 3 and post.ndim == 4):
        return False
    b, t, n, d = streams.shape
    g = post.shape[-1]
    return (
        n in (2, 4, 8)
        and d > 0 and g >= 1
        and d % g == 0
        and d % 4 == 0
        and b * t > 0
        and streams.device.index == torch.cuda.current_device()
        and update.device == post.device == streams.device
        and update.shape == (b, t, d)
        and post.shape == (b, t, n, g)
        and post.dtype in (torch.float32, torch.bfloat16)
    )


@triton.jit
def _more_group_tile(
    X, VALUE, GATE, RES, OUT, D_GATE,
    N: tl.constexpr, D: tl.constexpr, G: tl.constexpr, DG: tl.constexpr,
    BG: tl.constexpr, BD: tl.constexpr, WIDE: tl.constexpr, OP: tl.constexpr,
):
    """Tile adjacent groups of one token, with one owner for each gate gradient.

    X is the original streams for mix and write, or the upstream gradient
    for write backward. VALUE has a single vector per token. The read mix
    and write adjoints share the same FP32 reduction across each group.
    """
    pid = tl.program_id(0)
    # Traverse the write adjoint in reverse order. This consumes recent
    # update tiles first and leaves the first d_update tiles hot for mix.
    if OP == "write_bwd":
        pid = tl.num_programs(0) - 1 - pid
    if WIDE:
        pid = pid.to(tl.int64)
    row = pid // (G // BG)
    groups = (pid % (G // BG)) * BG + tl.arange(0, BG)
    gate_off = row * (N * G) + groups
    weights = ()
    sums = ()
    for s in tl.static_range(N):
        # The reference casts each gate to the stream dtype before einsum
        # or addcmul. Keep logits and the reductions themselves in FP32.
        gate = tl.load(GATE + gate_off + s * G)
        weights += (gate.to(tl.bfloat16).to(tl.float32),)
        if D_GATE is not None:
            sums += (tl.zeros((BG,), tl.float32),)

    for start in range(0, DG, BD):
        cols = start + tl.arange(0, BD)
        mask = (cols < DG)[None, :]
        channels = groups[:, None] * DG + cols[None, :]
        v_off = row * D + channels
        if VALUE is not None:
            v = tl.load(VALUE + v_off, mask, 0.0).to(tl.float32)
        acc = tl.zeros((BG, BD), tl.float32)
        partial = ()
        for s in tl.static_range(N):
            off = (row * N + s) * D + channels
            x = tl.load(X + off, mask, 0.0).to(tl.float32)
            w = weights[s][:, None]
            if OP == "write":
                tl.store(OUT + off, x + w * v, mask)
            elif OP == "mix_bwd":
                # In wide groups the projection computes dx, leaving
                # only the gate reduction for this kernel.
                if OUT is not None:
                    dx = w * v
                    if RES is not None:
                        dx += tl.load(RES + off, mask, 0.0).to(tl.float32)
                    tl.store(OUT + off, dx, mask)
            elif OP == "write_bwd":
                # addcmul's adjoint multiplies BF16 operands before the
                # broadcast reductions over streams and group channels.
                acc += (w * x).to(tl.bfloat16).to(tl.float32)
            else:
                acc += w * x
            if D_GATE is not None:
                product = x * v
                if OP == "write_bwd":
                    product = product.to(tl.bfloat16).to(tl.float32)
                partial += (sums[s] + tl.sum(product, axis=1),)
        if D_GATE is not None:
            sums = partial
        if OP == "mix" or OP == "write_bwd":
            tl.store(OUT + v_off, acc, mask)
    if D_GATE is not None:
        for s in tl.static_range(N):
            tl.store(D_GATE + gate_off + s * G, sums[s].to(tl.bfloat16))


@triton.jit
def _more_pair_bwd(
    X, VALUE, GATE, D_VALUE, D_GATE, N: tl.constexpr, D: tl.constexpr,
    G: tl.constexpr, V: tl.constexpr, PAIRS: tl.constexpr,
):
    """Two groups of 3*V channels fit three aligned vectors of 2*V.

    Only the middle vector straddles a gate boundary. Each CTA owns all
    channels of its groups so the gate adjoints need no atomics. Read
    backward passes the streams and the read gradient as X and VALUE.
    Write backward passes the stream gradient and the update.
    """
    pid = tl.program_id(0)
    if D_VALUE is not None:
        # Match the reversed write adjoint in _more_group_tile.
        pid = tl.num_programs(0) - 1 - pid
    row = pid // (G // (2 * PAIRS))
    pair = pid % (G // (2 * PAIRS)) * PAIRS + tl.arange(0, PAIRS)
    gate_idx = row * (N * G) + pair * 2
    cols = tl.arange(0, 2 * V)
    idx = pair[:, None] * (6 * V) + cols[None, :]
    value = ()
    acc = ()
    for j in tl.static_range(3):
        value += (tl.load(VALUE + row * D + idx + j * (2 * V)).to(tl.float32),)
        acc += (tl.zeros((PAIRS, 2 * V), tl.float32),)

    for s in tl.static_range(N):
        if D_VALUE is not None:
            w0 = tl.load(GATE + gate_idx + s * G).to(tl.bfloat16).to(tl.float32)
            w1 = tl.load(GATE + gate_idx + s * G + 1).to(tl.bfloat16).to(tl.float32)
            weights = (w0[:, None], tl.where(cols[None, :] < V, w0[:, None], w1[:, None]), w1[:, None])
            part = ()
        products = ()
        for j in tl.static_range(3):
            off = (row * N + s) * D + idx + j * (2 * V)
            x = tl.load(X + off).to(tl.float32)
            prod = x * value[j]
            # Only addcmul rounds each product before its FP32 reduction.
            # Read mix instead takes a dot product with FP32 accumulation.
            if D_VALUE is not None:
                part += (acc[j] + (weights[j] * x).to(tl.bfloat16).to(tl.float32),)
                prod = prod.to(tl.bfloat16).to(tl.float32)
            products += (prod,)
        if D_VALUE is not None:
            acc = part
        mid0, mid1 = tl.split(tl.sum(tl.reshape(products[1], (PAIRS, 2, V)), axis=2))
        d0 = tl.sum(products[0], axis=1) + mid0
        d1 = tl.sum(products[2], axis=1) + mid1
        tl.store(D_GATE + gate_idx + s * G, d0.to(tl.bfloat16))
        tl.store(D_GATE + gate_idx + s * G + 1, d1.to(tl.bfloat16))
    if D_VALUE is not None:
        for j in tl.static_range(3):
            tl.store(D_VALUE + row * D + idx + j * (2 * V), acc[j])


@triton.jit
def _more_linear_mix(
    X, GATE, OUT, N: tl.constexpr, D: tl.constexpr, G: tl.constexpr,
    V: tl.constexpr, BD: tl.constexpr,
):
    """Use contiguous, vector-aligned slices independent of group boundaries."""
    pid = tl.program_id(0)
    row = pid // (D // BD)
    start = pid % (D // BD) * BD
    cols = start + tl.arange(0, BD)
    groups = (start + tl.arange(0, BD // V) * V) // (D // G)
    acc = tl.zeros((BD,), tl.float32)
    for s in tl.static_range(N):
        off = (row * N + s) * D + cols
        x = tl.load(X + off).to(tl.float32)
        gate = tl.load(GATE + (row * N + s) * G + groups).to(tl.bfloat16).to(tl.float32)
        w = tl.reshape(tl.broadcast_to(gate[:, None], (BD // V, V)), (BD,))
        acc += x * w
    tl.store(OUT + row * D + cols, acc)


def _group_launch(x, value, gate, residual, out, d_gate, op):
    b, t, n, d = x.shape
    g = gate.shape[-1]
    dg = d // g
    if (op == "write" and dg in (12, 48, 64) and d % 256 == 0
            and x.numel() < 2**31 and x.numel() % 2048 == 0):
        # Only 12-channel groups can bisect an eight-value BF16 load.
        launch_triton(
            _flat_write_kernel, (x.numel() // 2048,),
            (x, value, gate, out),
            (n, d, dg, 4 if dg == 12 else 8, 2048, False), num_warps=8,
        )
        return
    # A 12-channel group cuts through 128-bit vectors. Use contiguous
    # loads across groups in forward and whole pairs in the gate adjoint.
    if dg == 12 and x.numel() < 2**31:
        if op == "mix" and d % 256 == 0:
            launch_triton(
                _more_linear_mix, (b * t * (d // 256),),
                (x, gate, out), (n, d, g, 4, 256), num_warps=2,
            )
            return
        if (op == "write_bwd" or (op == "mix_bwd" and out is None)) and g % 32 == 0:
            pairs = 32 if g % 64 == 0 else 16
            launch_triton(
                _more_pair_bwd, (b * t * (g // (2 * pairs)),),
                (x, value, gate, out, d_gate), (n, d, g, 4, pairs), num_warps=1,
            )
            return
    bd = min(1024, triton.next_power_of_2(dg))
    # The largest power-of-two divisor keeps all tiles within the token.
    bg = min(g & -g, 64 if bd <= 16 else max(1, 512 // bd))
    warps = 2 if bg * bd > 512 or (d_gate is not None and bd != dg) else 1
    if bd >= 512:
        warps = 4
    launch_triton(
        _more_group_tile, (b * t * (g // bg),),
        (x, value, gate, residual, out, d_gate),
        (n, d, g, dg, bg, bd, x.numel() >= 2**31, op), num_warps=warps,
    )


def _more_mix_forward(streams, pre):
    b, t, _, d = streams.shape
    out = streams.new_empty((b, t, d))
    _group_launch(streams, None, pre, None, out, None, "mix")
    return out


def _more_mix_backward(streams, pre, dy, residual, defer_mix=False):
    dx = None if defer_mix else torch.empty_like(streams)
    # The gate adjoint is already rounded to the einsum operand dtype.
    dp = torch.empty_like(pre, dtype=streams.dtype)
    _group_launch(streams, dy, pre, None if defer_mix else residual, dx, dp, "mix_bwd")
    return dx, dp


class _FastMoreGroupMix(torch.autograd.Function):
    """Group mix for the general gate path."""

    @staticmethod
    def forward(ctx, streams, pre):
        pre = pre.contiguous()
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(streams, pre)
        return _more_mix_forward(streams, pre), streams

    @staticmethod
    def backward(ctx, g_out, g_res):
        if g_out is None:
            return g_res, None
        return _more_mix_backward(*ctx.saved_tensors, g_out.contiguous().resolve_neg(),
                                  None if g_res is None else g_res.contiguous().resolve_neg())


@triton.jit
def _more_center_row(
    V_READ, V_WRITE, BG, PACKED, i,
    N: tl.constexpr, G: tl.constexpr, R: tl.constexpr, SWIZZLE: tl.constexpr,
):
    """Pack the centered V matrices with centered group biases as the last row."""
    side = i // ((R + 1) * N)
    row = i % ((R + 1) * N)
    g = tl.arange(0, G)
    if row >= R * N:
        x = tl.load(BG + (side * N + row % N) * G + g).to(tl.float32)
    elif side == 0:
        x = tl.load(V_READ + row * G + g).to(tl.float32)
    else:
        x = tl.load(V_WRITE + row * G + g).to(tl.float32)
    centered = x - tl.sum(x, axis=0) * (1.0 / G)
    tl.store(PACKED + i * G + g, centered)
    if SWIZZLE:
        # A lane consumes four adjacent entries. Permute only the rank
        # axis of V, leaving the normal layout intact for forward.
        if row < R * N:
            stream = row % N
            lane = (stream * G + g) // 4
            rank = (row // N) ^ (lane & SWIZZLE)
            target = ((side + 2) * (R + 1) + rank) * N + stream
            tl.store(PACKED + target * G + g, centered)


@triton.jit
def _more_pack_kernel(
    PROJ, U, W, WT, V_READ, V_WRITE, BG, PACKED, K,
    C1: tl.constexpr, C2: tl.constexpr, BK: tl.constexpr, BC: tl.constexpr,
    N: tl.constexpr, G: tl.constexpr, R: tl.constexpr, SWIZZLE: tl.constexpr,
):
    """Prepare projection matrices and FP32 gate rows in a single launch."""
    pid = tl.program_id(0)
    if PACKED is not None:
        # Each additional warp owns one independent row of group coefficients.
        row = pid - tl.cdiv(K, BK)
        if row >= 0:
            _more_center_row(V_READ, V_WRITE, BG, PACKED, row, N, G, R, SWIZZLE)
            return
    k = pid * BK + tl.arange(0, BK)
    c = tl.arange(0, BC)
    p = tl.load(PROJ + k[:, None] * C1 + c[None, :],
                (k[:, None] < K) & (c[None, :] < C1), 0.0)
    u = tl.load(U + k[:, None] * C2 + (c - C1)[None, :],
                (k[:, None] < K) & ((c >= C1) & (c < C1 + C2))[None, :], 0.0)
    w = tl.where(c[None, :] < C1, p, u)
    tl.store(W + k[:, None] * BC + c[None, :], w, k[:, None] < K)
    if WT is not None:
        # Transpose inside each 32-row block so every warp can read its
        # eight output columns with coalesced 16-byte loads.
        base = tl.program_id(0) * BK * (C1 + C2)
        offset = base + c[None, :] * BK + tl.arange(0, BK)[:, None]
        tl.store(WT + offset, w, c[None, :] < C1 + C2)


@triton.jit
def _more_proj_fwd_kernel(
    X, W, COMMON, LATENT, RSTD, M, K: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr, BC: tl.constexpr,
):
    """Compute both normalized projections, writing contiguous outputs directly."""
    # Start where the RMS pass ended to reuse the most recent input rows.
    block = tl.num_programs(0) - 1 - tl.program_id(0)
    m = block.to(tl.int64) * BM + tl.arange(0, BM)
    c = tl.arange(0, BC)
    acc = tl.full((BM, BC), 0.0, tl.float32)
    r = tl.load(RSTD + m, m < M, 0.0)
    for start in range(0, K, BK):
        k = start + tl.arange(0, BK)
        x = tl.load(X + m[:, None] * K + k[None, :],
                    (m[:, None] < M) & (k[None, :] < K), 0.0, eviction_policy="evict_first")
        w = tl.load(W + k[:, None] * BC + c[None, :], k[:, None] < K, 0.0)
        normalized = (x.to(tl.float32) * r[:, None]).to(tl.bfloat16)
        acc = tl.dot(normalized, w, acc=acc)
    # Match the BF16 matmul result followed by coefficient_precision.
    scaled = acc.to(tl.bfloat16).to(tl.float32)
    tl.store(COMMON + m[:, None] * C1 + c[None, :], scaled,
             (m[:, None] < M) & (c[None, :] < C1))
    tl.store(LATENT + m[:, None] * C2 + (c - C1)[None, :], scaled,
             (m[:, None] < M) & ((c >= C1) & (c < C1 + C2))[None, :])


@triton.jit
def _more_center_gradients(
    PARTS, D_V, D_BG, D_BIAS, D_SCALARS, TILES, MAPS: tl.constexpr,
    N: tl.constexpr, G: tl.constexpr, R: tl.constexpr, BT: tl.constexpr, TILE: tl.constexpr,
):
    """Reduce gate gradients across token tiles and center each group in one pass."""
    i = tl.program_id(0)
    ROWS: tl.constexpr = MAPS * (R + 1) * N
    t = tl.arange(0, BT)
    if i < ROWS:
        g = tl.arange(0, G)
        # Accumulate slices in registers before the block-wide reduction.
        partial = tl.zeros((TILE, G), tl.float32)
        for start in tl.static_range(0, BT, TILE):
            tile = start + tl.arange(0, TILE)
            off = tile[:, None] * (ROWS * G) + i * G + g[None, :]
            partial += tl.load(PARTS + off, tile[:, None] < TILES, 0.)
        x = tl.sum(partial, 0)
        total = tl.sum(x, 0)
        centered = x - total * (1.0 / G)
        side = i // ((R + 1) * N)
        row = i % ((R + 1) * N)
        if row >= R * N:
            s = side * N + row % N
            tl.store(D_BG + s * G + g, centered)
            tl.store(D_BIAS + s, total)
        else:
            tl.store(D_V + (side * R * N + row) * G + g, centered)
    else:
        j = i - ROWS
        scalar = tl.load(PARTS + (ROWS * G + j) * TILES + t, t < TILES, 0.)
        tl.store(D_SCALARS + j, tl.sum(scalar, 0))


@triton.jit
def _more_proj_grad_kernel(
    G_COMMON, G_LATENT, COMMON, LATENT, RSTD, G_SCALED, COEFF, DW,
    PARTS, D_V, D_BG, D_BIAS, D_SCALARS, M,
    K: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr,
    BM: tl.constexpr, BC: tl.constexpr, TILES,
    MAPS: tl.constexpr, N: tl.constexpr, G: tl.constexpr, R: tl.constexpr,
    BT: tl.constexpr, TILE: tl.constexpr,
):
    """Reduce gate partials, pack scaled gradients and clear both weight accumulators."""
    pid = tl.program_id(0)
    if PARTS is not None:
        # Start the longer parameter reductions first. The two other
        # tasks are independent and can occupy the rest of the SMs.
        count: tl.constexpr = MAPS * ((R + 1) * N + 2)
        if pid < count:
            _more_center_gradients(PARTS, D_V, D_BG, D_BIAS, D_SCALARS, TILES,
                                   MAPS, N, G, R, BT, TILE)
            return
        pid -= count
    block = pid - tl.cdiv(M, BM)
    if block >= 0:
        pos = block * 1024 + tl.arange(0, 1024)
        tl.store(DW + pos, 0., pos < K * (C1 + C2))
        return
    rows = pid.to(tl.int64) * BM + tl.arange(0, BM)
    c = tl.arange(0, BC)
    r = tl.load(RSTD + rows, rows < M, 0.0)
    i = rows[:, None] * C1 + c[None, :]
    j = rows[:, None] * C2 + (c - C1)[None, :]
    p_mask = (rows[:, None] < M) & (c[None, :] < C1)
    u_mask = (rows[:, None] < M) & ((c >= C1) & (c < C1 + C2))[None, :]
    grad = tl.load(G_COMMON + i, p_mask, 0.0) + tl.load(G_LATENT + j, u_mask, 0.0)
    out = tl.load(COMMON + i, p_mask, 0.0) + tl.load(LATENT + j, u_mask, 0.0)
    dot = tl.sum(grad * out, axis=1)
    scaled = grad * r[:, None]
    # The projection backward subtracts coeff * x.
    coeff = r * r * (1.0 / K) * dot
    if COEFF is None:
        # Each lane needs one BF16 pair from each of three MMA fragments.
        # Reuse the padding of the fourth fragment for four copies of the
        # FP32 coefficient so one 128-bit load supplies all four values.
        bits = scaled.to(tl.bfloat16).to(tl.uint16, bitcast=True)
        lo, hi = tl.split(tl.reshape(bits, (BM, 16, 2)))
        pairs = lo.to(tl.int32) | (hi.to(tl.int32) << 16)
        col = tl.arange(0, 16)
        words = tl.where(col[None, :] < 12, pairs, coeff[:, None].to(tl.int32, bitcast=True))
        packed = tl.reshape(tl.permute(tl.reshape(words, (BM, 4, 4)), (0, 2, 1)), (BM, 16))
        tl.store(G_SCALED + rows[:, None] * 16 + col[None, :], packed)
    else:
        tl.store(G_SCALED + rows[:, None] * BC + c[None, :], scaled, rows[:, None] < M)
        tl.store(COEFF + rows, coeff, rows < M)


@triton.jit
def _more_proj_bwd_kernel(
    X, GRAD, WEIGHTS, COEFF, MIX_GRAD, DY, PRE, DX, DW,
    M, K: tl.constexpr, C: tl.constexpr, C1: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
    BC: tl.constexpr, CHUNK: tl.constexpr, D: tl.constexpr, DG: tl.constexpr, V: tl.constexpr,
    ALIGNED: tl.constexpr, STRIPE: tl.constexpr,
):
    """Use the same X tile for RMS correction and both weight gradients."""
    # Group the CTAs for the same dY tile so all streams reuse it.
    block = tl.program_id(0)
    if DY is not None:
        n: tl.constexpr = K // D
        k0 = (block % n) * D + (block // n) * BK
    else:
        k0 = block * BK
    k = k0 + tl.arange(0, BK)
    c = tl.arange(0, BC)
    valid = c[None, :] < C
    kw = None
    zero = None if ALIGNED else 0.
    if not ALIGNED:
        kw = k[:, None] < K
        valid = valid & kw
    w = tl.load(WEIGHTS + k[:, None] * BC + c[None, :], kw, zero)
    dw = tl.full((BK, BC), 0.0, tl.float32)
    if ALIGNED:
        pid = tl.program_id(1)
        start = (pid // STRIPE * CHUNK * STRIPE + pid % STRIPE) * BM
    else:
        start = tl.program_id(1).to(tl.int64) * BM * CHUNK
    for tile in range(CHUNK):
        rows = start + tile * (STRIPE * BM) + tl.arange(0, BM)
        live = None
        row_mask = None
        mask = None
        mk = rows[:, None] * K + k[None, :]
        if not ALIGNED:
            live = rows < M
            row_mask = live[:, None]
            mask = row_mask & (k[None, :] < K)
        g = tl.load(GRAD + rows[:, None] * BC + c[None, :], row_mask, zero)
        x = tl.load(X + mk, mask, zero, eviction_policy="evict_first")
        # Issue the residual load before the gate gathers and MMA pair.
        if MIX_GRAD is not None:
            skip = tl.load(MIX_GRAD + mk, mask, zero, eviction_policy="evict_first")
        if DY is not None:
            # A group spans a multiple of V channels. Fetch each gate once
            # per vector and broadcast in registers before adding the skip.
            cols = block // n * BK + tl.arange(0, BK)
            dy = tl.load(DY + rows[:, None] * D + cols[None, :], mask, zero)
            if DG == 12:
                # A 16-channel slice spans exactly two gates and the
                # boundary falls after 4, 8 or 12 channels. Select gates
                # once for each group of four in registers.
                k16 = k0 + tl.arange(0, BK // 16) * 16
                idx = rows[:, None] * (K // DG) + (k16 // DG)[None, :]
                left = tl.load(PRE + idx, row_mask, zero).to(tl.bfloat16)
                right = tl.load(PRE + idx + 1, row_mask, zero).to(tl.bfloat16)
                split = (DG - k16 % DG)[None, :, None]
                first = tl.arange(0, 4)[None, None, :] * 4 < split
                w_gate = tl.where(first, left[:, :, None], right[:, :, None])
                gate = tl.reshape(tl.broadcast_to(w_gate[:, :, :, None], (BM, BK // 16, 4, 4)), (BM, BK))
            elif V == BK:
                gate = tl.load(PRE + rows * (K // DG) + k0 // DG, live, zero)[:, None]
            else:
                groups = (k0 + tl.arange(0, BK // V) * V) // DG
                values = tl.load(PRE + rows[:, None] * (K // DG) + groups[None, :], row_mask, zero)
                gate = tl.reshape(tl.broadcast_to(values[:, :, None], (BM, BK // V, V)), (BM, BK))
        coeff = tl.load(COEFF + rows, live, zero)
        dw = tl.dot(tl.trans(x), g, acc=dw)
        dx = tl.dot(g, tl.trans(w))
        if DY is not None:
            dx += gate.to(tl.bfloat16).to(tl.float32) * dy.to(tl.float32)
        dx -= coeff[:, None] * x.to(tl.float32)
        if MIX_GRAD is not None:
            dx += skip.to(tl.float32)
        tl.store(DX + mk, dx, mask)
    # Split the gradient buffer by matrix instead of interleaving rows.
    # This lets autograd take both parameter gradients without strided copies.
    if (ALIGNED and C == 24) and (BC == 32 and C1 == 8):
        # Peel off the unused eight-column fragment before the atomics.
        # Each active fragment updates contiguous columns of its own matrix.
        lo, hi = tl.split(tl.permute(tl.reshape(dw, (BK, 2, 16)), (0, 2, 1)))
        dp, du0 = tl.split(tl.permute(tl.reshape(lo, (BK, 2, 8)), (0, 2, 1)))
        du1, _ = tl.split(tl.permute(tl.reshape(hi, (BK, 2, 8)), (0, 2, 1)))
        col = tl.arange(0, 8)[None, :]
        u = DW + K * 8 + k[:, None] * 16 + col
        tl.atomic_add(DW + k[:, None] * 8 + col, dp, sem="relaxed")
        tl.atomic_add(u, du0, sem="relaxed")
        tl.atomic_add(u + 8, du1, sem="relaxed")
    else:
        stride = tl.where(c < C1, C1, C - C1)
        column = tl.where(c < C1, c, K * C1 + c - C1)
        wc = k[:, None] * stride[None, :] + column[None, :]
        tl.atomic_add(DW + wc, dw, mask=valid, sem="relaxed")


def _more_project(ctx, streams, projection, u_mat, norm_eps, vr=None, vw=None, bg=None, packed=None, mix=None):
    s_c = streams.contiguous().resolve_neg()
    projection = projection.contiguous().resolve_neg()
    u_mat = u_mat.contiguous().resolve_neg()
    b, t, n, d = s_c.shape
    m = b * t
    k_tot = n * d
    c1 = projection.shape[1]
    c2 = u_mat.shape[1]
    c_tot = c1 + c2
    bc = max(16, triton.next_power_of_2(c_tot))
    # Pack and pad to a full tensor core tile once for both passes.
    w_cat = s_c.new_empty((k_tot, bc))
    # The warp kernel uses full tiles and 32-bit offsets. Other layouts
    # keep the general Triton implementation.
    kernel = None
    if (c1 != n and c1 == 8 and c2 == 16 and m % 16 == 0 and k_tot % 512 == 0 and 2048 <= k_tot <= 6144
            and s_c.dtype == torch.bfloat16 and s_c.is_cuda
            and s_c.numel() < 2**31 and s_c.data_ptr() % 16 == 0
            and device_properties(s_c.device).major == 9):
        if mix is not None:
            # Full fused tiles reuse register and shared-memory slices
            # across the projection and mix. The 16-row kernel has one
            # block per SM, with more registers available per thread.
            warps = 16
            groups = packed.shape[-1]
            stage = 6 if groups == 16 else 5
            gate_mma = groups in (32, 64) and _allow_gate_mma()
            # Reuse the projection weights on long sequences where the
            # initial fill is amortized over at least twenty tiles per SM.
            persistent = groups == 64 and m >= 20 * 8 * device_properties(s_c.device).multi_processor_count
            kernel = _dual_mma(s_c.device.index, k_tot, warps, stage, groups, gate_mma, persistent)
            if persistent and kernel is None:
                kernel = _dual_mma(s_c.device.index, k_tot, warps, stage, groups, gate_mma)
            if gate_mma and kernel is None:
                kernel = _dual_mma(s_c.device.index, k_tot, warps, stage, groups)
        if kernel is None:
            # Without the mix, a warp can take two partials on short rows.
            mix = None
            warps = 8 if k_tot <= 3072 else 16
            slices = k_tot // (32 * warps)
            kernel = _dual_mma(s_c.device.index, k_tot, warps, slices - 4)
    wt = w_cat.new_empty((k_tot // 32, c_tot, 32)) if kernel is not None else None
    bk = 32 if wt is not None else 16
    blocks = triton.cdiv(k_tot, bk)
    g, r, swizzle = 1, 0, 0
    if packed is not None:
        slots, rows, _, g = packed.shape
        maps = c1 // n
        if slots > maps:
            swizzle = _PACKED_RANK_MASK[g]
        r = rows - 1
        blocks += maps * rows * n
    launch_triton(
        _more_pack_kernel, (blocks,),
        (projection, u_mat, w_cat, wt, vr, vr if vw is None else vw, bg, packed),
        (k_tot, c1, c2, bk, bc, n, g, r, swizzle), num_warps=1,
    )
    rstd = s_c.new_empty((m,), dtype=torch.float32)
    if c1 == n:
        # Only the read-only head has a single scale. Its gradient is
        # sensitive to cancellation in the narrow GEMMs, so preserve
        # their individual BF16 reduction orders and reuse the RMS pass.
        normed = _head_norm(s_c, rstd, norm_eps)
        common = torch.mm(normed, projection.to(normed.dtype)).float().view(b, t, c1)
        latent = torch.mm(normed, u_mat.to(normed.dtype)).float().view(b, t, c2)
    else:
        common = rstd.new_empty((b, t, c1))
        latent = rstd.new_empty((b, t, c2))
        if kernel is not None:
            _launch_dual_mma(kernel, warps, s_c, wt, common, latent, rstd, norm_eps, mix)
        else:
            # Computing the norm first reproduces the reference rounding before
            # each GEMM without ever storing a stream-sized normalized tensor.
            _rstd_only_kernel[(triton.cdiv(m, 4),)](s_c, rstd, m, float(norm_eps), K=k_tot, ROWS=4, BK=1024)
            # With the RMS reduction separate, the dot loop can pipeline the
            # normalized tiles. Limit shared memory for wider projection matrices.
            _more_proj_fwd_kernel[(triton.cdiv(m, 64),)](
                s_c, w_cat, common, latent, rstd, m, K=k_tot, C1=c1, C2=c2,
                BM=64, BK=128 if bc <= 32 else 64, BC=bc, num_warps=4, num_stages=3 if bc <= 32 else 1,
            )
    ctx.p_dtype = projection.dtype
    ctx.u_dtype = u_mat.dtype
    return (s_c, w_cat, common, latent, rstd), kernel is not None and mix is not None


def _more_project_backward(ctx, s_c, w_cat, common, latent, rstd, g_common, g_latent, g_mix,
                           dy=None, pre=None, gate_grads=None):
    b, t, n, d = s_c.shape
    m = b * t
    k_tot = n * d
    c1, c2 = common.shape[-1], latent.shape[-1]
    c_tot = c1 + c2
    bc = w_cat.shape[-1]
    dg = d // pre.shape[-1] if pre is not None else 1
    kernel = None
    # The warp path needs complete 128-channel tiles, aligned 16-byte
    # vectors and the full paired read/write. Each 64-channel group
    # corresponds to two adjacent warps and has no split vectors.
    if (n == 4 and c1 == 8 and c2 == 16 and dg in (12, 48, 64)
            and d % 128 == 0 and m >= 512 and m % 128 == 0 and s_c.numel() < 2**31
            and g_mix is not None and dy is not None
            and s_c.dtype == dy.dtype == g_mix.dtype == torch.bfloat16
            and pre.dtype == torch.float32 and pre.data_ptr() % 8 == 0
            and (s_c.data_ptr() | dy.data_ptr() | g_mix.data_ptr()) % 16 == 0
            and device_properties(s_c.device).major == 9):
        kernel = _warp_dx_kernel(s_c.device.index, d, dg)
    if kernel is not None:
        g_scaled = s_c.new_empty((m, 16), dtype=torch.int32)
        coeff = None
    else:
        g_scaled = s_c.new_empty((m, bc))
        coeff = torch.empty_like(rstd)
    d_wcat = common.new_empty((k_tot * c_tot,))
    # Smaller blocks let more warps share the three-fragment pack.
    # Keep four warps per block for the FP32 gate reductions.
    pack_rows = 32 if kernel is not None else 64
    blocks = triton.cdiv(m, pack_rows) + triton.cdiv(d_wcat.numel(), 1024)
    if gate_grads is not None:
        parts, dv, dbg, db, scalars, tiles = gate_grads
        maps = c1 // n
        rank, groups = c2 // maps, pre.shape[-1]
        blocks += maps * ((rank + 1) * n + 2)
    else:
        parts = dv = dbg = db = scalars = None
        tiles = maps = rank = groups = 1
    bt = triton.next_power_of_2(tiles)
    launch_triton(
        _more_proj_grad_kernel, (blocks,),
        (g_common.contiguous().resolve_neg(), g_latent.contiguous().resolve_neg(), common, latent, rstd, g_scaled, coeff, d_wcat,
         parts, dv, dbg, db, scalars),
        (m, k_tot, c1, c2, pack_rows, bc, tiles, maps, n, groups, rank, bt, min(bt, 8192 // groups)),
        num_warps=4,
    )
    d_streams = torch.empty_like(s_c)
    bm, bk = (64 if bc <= 32 else 32), 64
    if kernel is not None:
        _launch_warp_dx(kernel, s_c, g_scaled, w_cat, g_mix, dy, pre, d_streams, d_wcat)
    else:
        chunk = 16 if m >= 4096 else 4
        # Limit register use for the tiled direct gradient. On SM90
        # 128 registers per thread allow four 128-thread blocks per SM.
        launch = {}
        if torch.version.cuda and dy is not None and bc == 32:
            launch["maxnreg"] = 128
            if dg % bk == 0 and k_tot % bk == 0:
                # Keep a wave of four blocks per SM busy while reducing
                # the number of FP32 dW updates on uniform gate tiles.
                sms = device_properties(s_c.device).multi_processor_count
                splits = max(1, (4 * sms) // (k_tot // bk))
                for length in (64, 32):
                    if m % (length * bm) == 0 and m // (length * bm) >= splits:
                        chunk = length
                        break
        # Work on adjacent 64-row tiles concurrently for the uniform
        # gate path. The masked kernel keeps contiguous chunks.
        aligned = k_tot % bk == 0 and m % (bm * chunk) == 0 and m * k_tot < 2**31
        stripe = 4 if aligned and chunk >= 32 and m % (4 * bm * chunk) == 0 else 1
        launch_triton(
            _more_proj_bwd_kernel, (triton.cdiv(k_tot, bk), triton.cdiv(m, bm * chunk)),
            (s_c, g_scaled, w_cat, coeff, g_mix, dy, pre, d_streams, d_wcat),
            (m, k_tot, c_tot, c1, bm, bk, bc, chunk, d, dg, min(bk, dg & -dg), aligned, stripe),
            num_warps=4, num_stages=3, **launch,
        )
    # Both matrices occupy contiguous regions of this fresh allocation.
    # Construct the final shapes directly from the two storage offsets.
    dp = d_wcat.as_strided((k_tot, c1), (c1, 1))
    du = d_wcat.as_strided((k_tot, c2), (c2, 1), k_tot * c1)
    return d_streams, dp.to(ctx.p_dtype), du.to(ctx.u_dtype)


class _FastMoreNormDualProj(torch.autograd.Function):
    """Dual projection for the general gate path."""

    @staticmethod
    def forward(ctx, streams, projection, u_mat, norm_eps):
        saved, _ = _more_project(ctx, streams, projection, u_mat, norm_eps)
        ctx.save_for_backward(*saved)
        streams, _, common, latent, _ = saved
        return common, latent, streams

    @staticmethod
    def backward(ctx, g_common, g_latent, g_mix):
        grads = _more_project_backward(ctx, *ctx.saved_tensors, g_common, g_latent, g_mix.contiguous().resolve_neg())
        return *grads, None


class FastMoreGroupWrite(torch.autograd.Function):
    """Fused MoRE write, forwarding the identity gradient without a copy."""

    @staticmethod
    def forward(ctx, streams, update, post):
        x = streams.contiguous().resolve_neg()
        value = update.contiguous().resolve_neg()
        p = post.contiguous().resolve_neg()
        out = torch.empty_like(x)
        _group_launch(x, value, p, None, out, None, "write")
        ctx.save_for_backward(value, p)
        return out

    @staticmethod
    def backward(ctx, g_out):
        value, post = ctx.saved_tensors
        dv, dp = torch.empty_like(value), torch.empty_like(post)
        _group_launch(g_out.contiguous().resolve_neg(), value, post, None, dv, dp, "write_bwd")
        return g_out, dv, dp


@triton.jit
def _more_split_rank8(z, BM: tl.constexpr):
    """Unpack rank components in registers, one low index bit at a time."""
    even, odd = tl.split(tl.reshape(z, (BM, 4, 2)))
    z04, z26 = tl.split(tl.reshape(even, (BM, 2, 2)))
    z15, z37 = tl.split(tl.reshape(odd, (BM, 2, 2)))
    z0, z4 = tl.split(z04)
    z1, z5 = tl.split(z15)
    z2, z6 = tl.split(z26)
    z3, z7 = tl.split(z37)
    return (z0, z1, z2, z3, z4, z5, z6, z7)


@triton.jit
def _more_gate_tile(
    COMMON, Z, OFFSETS, PACKED, SCALE, ALPHA, BIAS, OUT, M, NORM_EPS, GATE_EPS,
    MAPS: tl.constexpr, N: tl.constexpr, G: tl.constexpr, R: tl.constexpr,
    NORM: tl.constexpr, BM: tl.constexpr, side,
):
    tl.static_assert(R == 8)
    C: tl.constexpr = N * G
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    live = rows < M
    cols = tl.arange(0, C)
    base = PACKED + side * (R + 1) * C
    if OFFSETS is not None:
        offset = tl.load(OFFSETS + (side * M + rows[:, None]) * C + cols[None, :], live[:, None], 0.)
    else:
        z_idx = (rows[:, None] * MAPS + side) * R + tl.arange(0, R)[None, :]
        z = tl.load(Z + z_idx, live[:, None], 0.0)
        if NORM:
            inv = tl.rsqrt(tl.sum(z * z, 1) * (1.0 / R) + NORM_EPS)
            z *= inv[:, None]
        zs = _more_split_rank8(z, BM)
        offset = tl.zeros((BM, C), tl.float32)
        for k in tl.static_range(R):
            vk = tl.load(base + k * C + cols)
            offset += zs[k][:, None] * vk[None, :]
    streams = tl.arange(0, N)
    common = tl.load(COMMON + (rows[:, None] * MAPS + side) * N + streams[None, :],
                     live[:, None], 0.0)
    scale = tl.load(SCALE + side).to(tl.float32)
    alpha = tl.load(ALPHA + side).to(tl.float32)
    bias = tl.load(BIAS + side * N + streams).to(tl.float32)
    bg = tl.load(base + R * C + cols)
    logit = (common * scale)[:, :, None] + tl.reshape(alpha * offset, (BM, N, G)) + bias[None, :, None]
    gate = (1.0 + side) * tl.sigmoid(tl.reshape(logit, (BM, C)) + bg[None, :]) + GATE_EPS
    tl.store(OUT + (side * M + rows[:, None]) * C + cols[None, :], gate, live[:, None])
    return gate


@triton.jit
def _more_gates_fwd_kernel(
    COMMON, Z, OFFSETS, PACKED, SCALE, ALPHA, BIAS, OUT, M, NORM_EPS, GATE_EPS,
    MAPS: tl.constexpr, N: tl.constexpr, G: tl.constexpr, R: tl.constexpr,
    NORM: tl.constexpr, BM: tl.constexpr,
):
    _more_gate_tile(COMMON, Z, OFFSETS, PACKED, SCALE, ALPHA, BIAS, OUT, M, NORM_EPS,
                    GATE_EPS, MAPS, N, G, R, NORM, BM, tl.program_id(1))


@triton.jit
def _more_pair_gates(
    COMMON, Z, PACKED, SCALE, ALPHA, BIAS, OUT, M, NORM_EPS, GATE_EPS,
    G: tl.constexpr, NORM: tl.constexpr, BM: tl.constexpr, SIDE: tl.constexpr,
):
    """Keep each stream's adjacent gates together for the 12-channel mix."""
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, G)
    z = tl.load(Z + (rows[:, None] * 2 + SIDE) * 8 + tl.arange(0, 8)[None, :])
    if NORM:
        z *= tl.rsqrt(tl.sum(z * z, 1) * 0.125 + NORM_EPS)[:, None]
    zs = _more_split_rank8(z, BM)
    scale = tl.load(SCALE + SIDE).to(tl.float32)
    alpha = tl.load(ALPHA + SIDE).to(tl.float32)
    alpha_tile = tl.broadcast_to(alpha[None, None], (BM, G))
    weights = ()
    for stream in tl.static_range(4):
        base = PACKED + (SIDE * (9 * 4) + stream) * G
        offset = tl.zeros((BM, G), tl.float32)
        for k in tl.static_range(8):
            vk = tl.load(base + k * 4 * G + cols)
            offset += zs[k][:, None] * vk[None, :]
        common = tl.load(COMMON + (rows * 2 + SIDE) * 4 + stream)
        bias = tl.load(BIAS + SIDE * 4 + stream).to(tl.float32)
        bg = tl.load(base + 8 * 4 * G + cols)
        # Match the generic tile's contraction order at BF16 gate boundaries.
        scaled = tl.broadcast_to((common * scale)[:, None], (BM, G))
        logit = tl.fma(offset, alpha_tile, scaled) + bias + bg[None, :]
        gate = (1.0 + SIDE) * tl.sigmoid(logit) + GATE_EPS
        tl.store(OUT + ((SIDE * M + rows[:, None]) * 4 + stream) * G + cols[None, :], gate)
        weights += (gate.to(tl.bfloat16),)
    return weights


@triton.jit
def _more_gate_mix_kernel(
    COMMON, Z, OFFSETS, PACKED, SCALE, ALPHA, BIAS, OUT, X, Y, M, NORM_EPS, GATE_EPS,
    MAPS: tl.constexpr, G: tl.constexpr, NORM: tl.constexpr,
    D: tl.constexpr,
):
    """Fuse four-stream mixing into the read-side gate epilogue."""
    BM: tl.constexpr = 1
    rows = tl.program_id(0) + tl.arange(0, BM)
    DG: tl.constexpr = D // G
    # Wide groups have fewer gate coefficients, so the streams can stay
    # in registers through gate evaluation without spilling.
    values = ()
    if DG >= 48:
        VECS: tl.constexpr = 3 if DG == 48 else 1
        BV: tl.constexpr = 32 if DG == 48 else DG
        base = tl.arange(0, D // (VECS * BV))[:, None] * (VECS * BV) + tl.arange(0, BV)[None, :]
        for s in tl.static_range(4):
            for j in tl.static_range(VECS):
                values += (tl.load(X + (rows[:, None, None] * 4 + s) * D + base[None, :, :] + j * BV),)
    if (DG == 12 and MAPS == 2) and OFFSETS is None:
        # Compute the four streams separately to avoid transposing the gates.
        weights = _more_pair_gates(COMMON, Z, PACKED, SCALE, ALPHA, BIAS, OUT, M, NORM_EPS,
                                   GATE_EPS, G, NORM, BM, 0)
        _more_pair_gates(COMMON, Z, PACKED, SCALE, ALPHA, BIAS, OUT, M, NORM_EPS,
                         GATE_EPS, G, NORM, BM, 1)
    else:
        pre = _more_gate_tile(COMMON, Z, OFFSETS, PACKED, SCALE, ALPHA, BIAS, OUT, M,
                              NORM_EPS, GATE_EPS, MAPS, 4, G, 8, NORM, BM, 0)
        if MAPS == 2 and DG < 48:
            _more_gate_tile(COMMON, Z, OFFSETS, PACKED, SCALE, ALPHA, BIAS, OUT, M,
                            NORM_EPS, GATE_EPS, MAPS, 4, G, 8, NORM, BM, 1)

        # Broadcast each BF16 read gate across its group without a global reload.
        w = tl.permute(tl.reshape(pre.to(tl.bfloat16), (BM, 4, G)), (0, 2, 1))
        w02, w13 = tl.split(tl.reshape(w, (BM, G, 2, 2)))
        w0, w2 = tl.split(w02)
        w1, w3 = tl.split(w13)
        weights = (w0, w1, w2, w3)
    if DG % 3 == 0:
        # Two groups span three aligned vectors. Only the middle vector
        # uses both gates, with the boundary at the midpoint.
        V: tl.constexpr = DG // 3
        g = tl.arange(0, G // 2)
        c = tl.arange(0, 2 * V)
        acc = ()
        for j in tl.static_range(3):
            acc += (tl.zeros((BM, G // 2, 2 * V), tl.float32),)
        for s in tl.static_range(4):
            a, b = tl.split(tl.reshape(weights[s], (BM, G // 2, 2)))
            mid = tl.where(c[None, None, :] < V, a[:, :, None], b[:, :, None])
            ws = (a[:, :, None], mid, b[:, :, None])
            next_acc = ()
            for j in tl.static_range(3):
                if DG == 48:
                    x = values[3 * s + j]
                else:
                    col = g[:, None] * (2 * DG) + j * (2 * V) + c[None, :]
                    x = tl.load(X + (rows[:, None, None] * 4 + s) * D + col[None, :, :])
                next_acc += (acc[j] + x.to(tl.float32) * ws[j].to(tl.float32),)
            acc = next_acc
        for j in tl.static_range(3):
            col = g[:, None] * (2 * DG) + j * (2 * V) + c[None, :]
            tl.store(Y + rows[:, None, None] * D + col[None, :, :], acc[j])
    else:
        cols = tl.arange(0, G)[:, None] * DG + tl.arange(0, DG)[None, :]
        val = tl.zeros((BM, G, DG), tl.float32)
        for s in tl.static_range(4):
            x = values[s]
            val += x.to(tl.float32) * weights[s][:, :, None].to(tl.float32)
        tl.store(Y + rows[:, None, None] * D + cols[None, :, :], val)
    if MAPS == 2 and DG >= 48:
        _more_gate_tile(COMMON, Z, OFFSETS, PACKED, SCALE, ALPHA, BIAS, OUT, M,
                        NORM_EPS, GATE_EPS, MAPS, 4, G, 8, NORM, BM, 1)


@triton.jit
def _more_gates_bwd_kernel(
    COMMON, Z, PACKED, SCALE, ALPHA, GATES, D_PRE, D_POST,
    D_COMMON, D_Z, PARTS, OFFSETS, M, NORM_EPS, GATE_EPS,
    MAPS: tl.constexpr, N: tl.constexpr, G: tl.constexpr, R: tl.constexpr,
    NORM: tl.constexpr, BM: tl.constexpr, REPEAT: tl.constexpr, ALIGNED: tl.constexpr,
):
    """Differentiate a full tile of gate rows. Only parameter gradients need a second reduction."""
    tl.static_assert(R == 8)
    C: tl.constexpr = N * G
    side = tl.program_id(1)
    cols = tl.arange(0, C)
    # Keep rank and bias rows aligned. Each scalar has a contiguous tail vector.
    W: tl.constexpr = (R + 1) * C
    part = PARTS + (tl.program_id(0) * MAPS + side) * W
    dv_acc = ()
    for k in tl.static_range(R):
        dv_acc += (tl.zeros((C,), tl.float32),)
    db_acc = tl.zeros((C,), tl.float32)
    ds_acc = 0.0
    da_acc = 0.0
    for tile in tl.range(0, REPEAT, num_stages=1):
        rows = (tl.program_id(0) * REPEAT + tile) * BM + tl.arange(0, BM)
        live = tl.full((BM,), 1, tl.int1) if ALIGNED else rows < M
        off = rows[:, None] * C + cols[None, :]
        if side == 0:
            dg = tl.load(D_PRE + off, live[:, None], 0.0).to(tl.float32)
        else:
            dg = tl.load(D_POST + off, live[:, None], 0.0).to(tl.float32)
        gate = tl.load(GATES + side * M * C + off, live[:, None], 0.0) - GATE_EPS
        # The read gate has unit amplitude and the write gate has amplitude two.
        dl = dg * gate * (1.0 - gate * tl.where(side == 0, 1.0, 0.5))
        dc = tl.sum(tl.reshape(dl, (BM, N, G)), axis=2)
        common_idx = (rows[:, None] * MAPS + side) * N + tl.arange(0, N)[None, :]
        common = tl.load(COMMON + common_idx, live[:, None], 0.0)
        scale = tl.load(SCALE + side).to(tl.float32)
        tl.store(D_COMMON + common_idx, dc * scale, live[:, None])
        ds_acc += tl.sum(dc * common)
        db_acc += tl.sum(dl, axis=0)

        z_idx = (rows[:, None] * MAPS + side) * R + tl.arange(0, R)[None, :]
        z = tl.load(Z + z_idx, live[:, None], 0.0)
        if NORM:
            inv = tl.rsqrt(tl.sum(z * z, 1) * (1.0 / R) + NORM_EPS)
            z *= inv[:, None]
        zs = _more_split_rank8(z, BM)
        alpha = tl.load(ALPHA + side).to(tl.float32)
        base = PACKED + side * (R + 1) * C
        # Unroll the narrow rank dimension so both products use the same FP32 tile.
        dot = tl.zeros((BM,), tl.float32)
        dv_next = ()
        dzs = ()
        for k in tl.static_range(R):
            zk = zs[k]
            vk = tl.load(base + k * C + cols)
            dv = tl.sum(dl * zk[:, None], axis=0)
            dv_next += (dv_acc[k] + dv,)
            dz = tl.sum(dl * vk[None, :], axis=1)
            dot += dz * zk
            dzs += (dz,)

        dv_acc = dv_next
        if OFFSETS is not None:
            offset = tl.load(OFFSETS + side * M * C + off, live[:, None], 0.)
            da_acc += tl.sum(dl * offset)
        else:
            # In paired layers, reuse the RMSNorm projection for d_alpha.
            da_acc += tl.sum(dot, 0)
        # Reverse the splits to write the full latent vector in one store.
        dz04 = tl.join(dzs[0], dzs[4])
        dz26 = tl.join(dzs[2], dzs[6])
        dz15 = tl.join(dzs[1], dzs[5])
        dz37 = tl.join(dzs[3], dzs[7])
        dz = tl.reshape(tl.join(tl.join(dz04, dz26), tl.join(dz15, dz37)), (BM, R))
        if NORM:
            dz = (dz - z * (dot * (1.0 / R))[:, None]) * inv[:, None]
        tl.store(D_Z + z_idx, dz * alpha, live[:, None])

    tiles = tl.num_programs(0)
    scalar = PARTS + (MAPS * W + side) * tiles + tl.program_id(0)
    tl.store(scalar, ds_acc)
    tl.store(scalar + MAPS * tiles, da_acc)
    tl.store(part + R * C + cols, db_acc)
    a = tl.load(ALPHA + side).to(tl.float32)
    for k in tl.static_range(R):
        tl.store(part + k * C + cols, dv_acc[k] * a)


class _FastMoreRead(torch.autograd.Function):
    """Project, compute FP32 gates and mix. Defer wide-group dx to the projection pass."""

    @staticmethod
    def forward(ctx, streams, projection, u_mat, scales, bias, vr, vw, alpha, bg,
                n, g, r, norm, norm_eps, gate_eps):
        # A contiguous negative view still points at unnegated storage.
        scales = scales.contiguous().resolve_neg()
        bias = bias.contiguous().resolve_neg()
        vr = vr.contiguous().resolve_neg()
        vw = None if vw is None else vw.contiguous().resolve_neg()
        alpha = alpha.contiguous().resolve_neg()
        bg = bg.contiguous().resolve_neg()
        b, t = streams.shape[:2]
        maps = scales.numel()
        m = b * t
        d = streams.shape[-1]
        dg = d // g
        # Wide projections can shift a BF16 gate at a rounding boundary.
        # Keep the individual FP32 coefficient products for up to two
        # waves of wide 16-row tiles to reduce cancellation in d_alpha.
        min_rows = 32 if n * d > 4096 else 16
        small = maps == 1 or m < min_rows * device_properties(streams.device).multi_processor_count
        # One extra pair of V matrices lets every single-warp adjoint
        # load ranks in shuffle order without per-tile register exchanges.
        extra = 2 if not small and n == 4 and g in _PACKED_RANK_MASK else 0
        packed = streams.new_empty((maps + extra, r + 1, n, g), dtype=torch.float32)
        gates = packed.new_empty((maps, b, t, n, g))
        mix = normalized = None
        # Fuse the mix only for tile layouts covered by the SM90 kernels.
        # Other widths, dtypes and partial tiles retain the general mix.
        if (not small and norm and n == 4 and (g, dg) in ((16, 64), (32, 48), (64, 12)) and m % 16 == 0
                and scales.dtype == bias.dtype == alpha.dtype == torch.float32):
            out = streams.new_empty((b, t, d))
            # The two-warp G64 adjoint reconstructs both sides in shared memory.
            if g == 32 or (g == 64 and not _allow_gate_mma()):
                normalized = packed.new_empty((maps, m, r))
            mix = packed, scales, bias, alpha, gates, out, gate_eps, normalized
        saved, mixed = _more_project(
            ctx, streams, projection, u_mat, norm_eps, vr, vw, bg, packed, mix,
        )
        s, weights, common, z, rstd = saved
        # Reuse the library FP32 coefficient products in d_alpha. A
        # different rounding can flip a BF16 gate for a whole group.
        # For large paired inputs compute the offsets in the mix tile
        # to avoid storing an extra pair of [B,T,N,G] tensors.
        offsets = None
        if small:
            latent = z.view(m, maps, r).transpose(0, 1).contiguous()
            if norm:
                latent = torch.nn.functional.rms_norm(latent, (r,), eps=norm_eps)
            with torch.autocast(device_type=z.device.type, enabled=False):
                v = packed[:, :r].flatten(2)
                if maps == 1:
                    offsets = torch.mm(latent.view(m, r), v[0])
                else:
                    # Keep both reduction orders consistent with separate
                    # read and write projections. A strided batch can select
                    # a different matmul kernel for these narrow products.
                    offsets = common.new_empty((maps, m, n * g))
                    for side in range(maps):
                        torch.mm(latent[side], v[side], out=offsets[side])
        if not mixed and n == 4 and dg in (12, 48, 64) and 512 <= d <= 1536 and s.numel() < 2**31:
            out = s.new_empty((b, t, d))
            launch_triton(
                _more_gate_mix_kernel, (m,),
                (common, z, offsets, packed, scales, alpha, bias, gates, s, out),
                (m, norm_eps, gate_eps, maps, g, norm, d), num_warps=2 if d <= 1024 else 4,
            )
        elif not mixed:
            rows = 8 if n * g >= 128 else 32
            warps = 2 if n * g >= 256 else (1 if n * g >= 128 else 4)
            launch_triton(
                _more_gates_fwd_kernel, (triton.cdiv(m, rows), maps),
                (common, z, offsets, packed, scales, alpha, bias, gates),
                (m, norm_eps, gate_eps, maps, n, g, r, norm, rows), num_warps=warps,
            )
            out = _more_mix_forward(s, gates[0])
        ctx.save_for_backward(s, weights, common, z, rstd, packed, scales, alpha, gates, offsets,
                              normalized if mixed else None)
        ctx.set_materialize_grads(False)
        ctx.config = norm, norm_eps, gate_eps, mixed
        ctx.shapes = bias.shape, vr.shape, vw.shape if maps == 2 else None, bg.shape
        return out, gates[1] if maps == 2 else None, s

    @staticmethod
    def backward(ctx, dy, dpost, dres):
        need_read, need_write = dy is not None, dpost is not None
        if not need_read and not need_write:
            return (dres,) + (None,) * 14
        s, weights, common, z, rstd, packed, scales, alpha, gates, offsets, normalized = ctx.saved_tensors
        maps, b, t, n, g = gates.shape
        d = s.shape[-1]
        # Fuse the direct gradient when 16-channel vectors have a single
        # gate or the two-gate pattern handled by the projection kernel.
        dg = d // g
        defer_mix = d % 64 == 0 and (dg % 16 == 0 or (dg == 12 and g % 32 == 0))
        dres = None if dres is None else dres.contiguous().resolve_neg()
        pre = gates[0]
        if dy is None:
            dpre = torch.zeros_like(pre)
            mix = dres
        else:
            dy = dy.contiguous().resolve_neg()
            mix, dpre = _more_mix_backward(s, pre, dy, dres, defer_mix)
            if defer_mix:
                mix = dres
            else:
                dy = None
        if maps == 2 and dpost is None:
            dpost = torch.zeros_like(gates[1])
        m, r = b * t, packed.shape[1] - 1
        norm, norm_eps, gate_eps, mixed = ctx.config
        dpre = dpre.contiguous()
        dpost = dpost.contiguous().resolve_neg() if maps == 2 else dpre
        # One block owns all group columns and both matrix products for a
        # single side. Keep the generic path for tails, small group counts,
        # non-normalized latents, and explicit coefficient products.
        warp_kernel = None
        warp_rows = {16: 32, 32: 16, 64: 64}.get(g, 0)
        if (n == 4 and warp_rows and maps == 2 and norm and offsets is None
                and m % warp_rows == 0 and m // warp_rows <= 1024
                and scales.dtype == alpha.dtype == dpost.dtype == torch.float32
                and dpre.dtype == torch.bfloat16
                and dpre.data_ptr() % 16 == 0 and dpost.data_ptr() % 16 == 0
                and device_properties(s.device).major == 9):
            # Only the fused read has the matching forward reduction order.
            # Keep the library path when the current matmul mode requires it.
            fuse_offsets = mixed and g >= 32 and _allow_gate_mma()
            warp_kernel = _gate_grad_warp(s.device.index, g, warp_rows, fuse_offsets)
            if fuse_offsets and warp_kernel is None:
                warp_kernel = _gate_grad_warp(s.device.index, g, warp_rows, False)
        # Bound the number of partials so the final reduction fits in one block per row.
        chunk = warp_rows if warp_kernel is not None else max(32, triton.next_power_of_2(triton.cdiv(m, 512)))
        tiles = triton.cdiv(m, chunk)
        dc, dz = torch.empty_like(common), torch.empty_like(z)
        parts = common.new_empty(tiles * maps * ((r + 1) * n * g + 2))
        if warp_kernel is not None:
            _launch_gate_grad_warp(warp_kernel, tiles, g, common, z, packed, scales, alpha, gates,
                                   dpre, dpost, dc, dz, parts, m, norm_eps, gate_eps, normalized)
        else:
            rows = min(16, 1024 // (n * g))
            launch_triton(
                _more_gates_bwd_kernel, (tiles, maps),
                (common, z, packed, scales, alpha, gates, dpre, dpost, dc, dz, parts, offsets),
                (m, norm_eps, gate_eps, maps, n, g, r, norm, rows, chunk // rows, m % chunk == 0), num_warps=1,
            )
        bias_shape, vr_shape, vw_shape, bg_shape = ctx.shapes
        db = common.new_empty(bias_shape)
        # The kernel writes a contiguous vector for each side. Give
        # those vectors the parameter shape before unbinding them.
        dv = common.new_empty((maps, *vr_shape))
        dbg = common.new_empty(bg_shape)
        scalars = common.new_empty((2, maps))
        dx, dp, du = _more_project_backward(
            ctx, s, weights, common, z, rstd, dc, dz, mix, dy, pre,
            gate_grads=(parts, dv, dbg, db, scalars, tiles),
        )
        ds, da = scalars.unbind(0)
        if need_read and need_write and vr_shape == vw_shape:
            dvr, dvw = dv.unbind(0)
        else:
            dvr = dv[0] if need_read else None
            dvw = dv[1].view(vw_shape) if need_write else None
        return dx, dp, du, ds, db, dvr, dvw, da, dbg, None, None, None, None, None, None


def _more_gates_torch(
    common_flat, latent, scales, bias, v_read, v_write, alpha, bias_g,
    n, groups, maps, norm_z, norm_eps, gate_eps, read_only,
):
    """General path for other ranks, group sizes and epsilons."""
    from .naive import more_group_offsets_ref

    common = common_flat.unflatten(-1, (maps, n))
    bias_v = bias.float().reshape(maps, n, 1)
    bg = bias_g.float().reshape(maps, n, groups)
    bg = bg - bg.mean(dim=-1, keepdim=True)
    alpha_f = alpha.float()
    scales_f = scales.float()

    if read_only:
        read_logits = (
            common[..., 0, :, None] * scales_f[0]
            + alpha_f[0] * more_group_offsets_ref(latent, v_read, n, groups, norm_z=norm_z, norm_eps=norm_eps)
            + bias_v[0]
            + bg[0]
        )
        pre = torch.sigmoid(read_logits) + gate_eps
        post = None
    else:
        z_read, z_write = latent.chunk(2, dim=-1)
        read_logits = (
            common[..., 0, :, None] * scales_f[0]
            + alpha_f[0] * more_group_offsets_ref(z_read, v_read, n, groups, norm_z=norm_z, norm_eps=norm_eps)
            + bias_v[0]
            + bg[0]
        )
        write_logits = (
            common[..., 1, :, None] * scales_f[1]
            + alpha_f[1] * more_group_offsets_ref(z_write, v_write, n, groups, norm_z=norm_z, norm_eps=norm_eps)
            + bias_v[1]
            + bg[1]
        )
        pre = torch.sigmoid(read_logits) + gate_eps
        post = 2.0 * torch.sigmoid(write_logits) + gate_eps
    return pre, post


def more_group_read_fused(
    streams: torch.Tensor,
    projection: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    u: torch.Tensor,
    v_read: torch.Tensor,
    alpha: torch.Tensor,
    bias_g: torch.Tensor,
    groups: int,
    rank: int,
    *,
    v_write: torch.Tensor | None = None,
    gate_eps: float = 1e-4,
    norm_eps: float = 1e-6,
    norm_z: bool = True,
    read_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    b, t, n, d = streams.shape
    maps = 1 if read_only else 2
    # Module parameters already have the matrix layout. Avoid adding
    # a redundant view and its backward node for every residual block.
    matrix_shape = (n * d, maps * rank)
    u_mat = u if u.shape == matrix_shape else u.reshape(matrix_shape)

    # Recover sigmoid values from the gates in backward only for small additive epsilons.
    if (rank == 8 and 16 <= n * groups <= 256 and triton.next_power_of_2(groups) == groups
            and maps * b * t * n * groups < 2**31 and norm_eps > 0 and abs(gate_eps) <= 0.01):
        x, post, residual = _FastMoreRead.apply(
            streams, projection, u_mat, scales, bias, v_read, None if read_only else v_write,
            alpha, bias_g, n, groups, rank, norm_z, norm_eps, gate_eps,
        )
    else:
        # The reference coefficient routine views V as [rank, n, groups].
        v_read = v_read.contiguous()
        v_write = None if read_only else v_write.contiguous()
        common_flat, latent, mix_streams = _FastMoreNormDualProj.apply(streams, projection, u_mat, norm_eps)
        pre, post = _more_gates_torch(
            common_flat, latent, scales, bias, v_read, v_write, alpha, bias_g,
            n, groups, maps, norm_z, norm_eps, gate_eps, read_only,
        )
        x, residual = _FastMoreGroupMix.apply(mix_streams, pre)
    # Only the original pair takes the private edge. A different stream
    # tensor or a transformed post retains the ordinary write gradient.
    if post is not None and streams.requires_grad and post.requires_grad and torch.is_grad_enabled():
        post._more_residual = (streams, residual)
    return x, post


def more_group_write_fused(
    streams: torch.Tensor,
    update: torch.Tensor,
    post: torch.Tensor,
) -> torch.Tensor:
    edge = getattr(post, "_more_residual", None)
    if edge is not None and edge[0] is streams and post.requires_grad and streams.requires_grad:
        streams = edge[1]
    return FastMoreGroupWrite.apply(streams, update, post)

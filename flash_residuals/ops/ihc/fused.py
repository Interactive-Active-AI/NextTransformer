"""Fused Triton kernels and autograd operators for Identity Hyper-Connections (iHC / Hy4).

Implements fused RMS-normalized gate projection, scalar sigmoid gating, and N-stream
read/write mixing (`N in {2, 4, 8}`), delegating 4-stream SM90 warp-MMA fast paths to
`flash_residuals.ops.ihc._cuda` and exposing an autograd residual-identity edge between
paired `ihc_read_fused` and `ihc_write_fused` calls.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flash_residuals.ops.common._launch import launch_triton as _launch
from flash_residuals.ops.gated.fused import FastGatedWrite
from flash_residuals.ops.mhc.fast import _rstd_only_kernel
from flash_residuals.utils.precision import MAX_ROW, is_cuda_bf16

from ._cuda import _try_joint_backward, _try_mma_read


def can_use_ihc_triton(
    streams: torch.Tensor,
    projection: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    *,
    read_only: bool = False,
) -> bool:
    if not (is_cuda_bf16(streams) and streams.ndim == 4):
        return False
    b, t, n, d = streams.shape
    m = b * t
    maps = 1 if read_only else 2
    c = maps * n
    if n not in (2, 4, 8) or d < 64 or d % 4 != 0 or n * d > MAX_ROW or m == 0:
        return False
    if streams.device.index != torch.cuda.current_device():
        return False
    return (
        projection.device == scales.device == bias.device == streams.device
        and projection.shape == (n * d, c)
        and scales.numel() == maps
        and bias.numel() == c
        and projection.dtype in (torch.float32, torch.bfloat16)
        and scales.dtype in (torch.float32, torch.bfloat16)
        and bias.dtype in (torch.float32, torch.bfloat16)
    )


def can_use_ihc_write_triton(
    streams: torch.Tensor,
    update: torch.Tensor,
    post: torch.Tensor,
) -> bool:
    if not (is_cuda_bf16(streams) and is_cuda_bf16(update) and streams.ndim == 4 and update.ndim == 3):
        return False
    b, t, n, d = streams.shape
    return (
        n in (2, 4, 8)
        and d > 0
        and d % 4 == 0
        and b * t > 0
        and streams.device.index == torch.cuda.current_device()
        and update.device == post.device == streams.device
        and update.shape == (b, t, d)
        and post.shape == (b, t, n)
        and post.dtype in (torch.float32, torch.bfloat16)
    )


@triton.jit
def _ihc_read_mix_fwd_kernel(
    STREAMS, PRE, OUT,
    M, N: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    # Start at the projection tail while some of its streams are still
    # in L2. Flatten the grid to avoid CUDA's 65,535-block grid.y limit
    # while visiting all channel tiles of a row block together.
    tiles: tl.constexpr = tl.cdiv(D, BD)
    pid = tl.program_id(0)
    pid_m = ((tl.num_programs(0) - 1 - pid) // tiles).to(tl.int64)
    pid_d = (pid % tiles).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]
    acc = tl.zeros((ROWS, BD), dtype=tl.float32)
    for s in tl.static_range(N):
        w = tl.load(PRE + rows * N + s, mask=live, other=0.0).to(tl.float32)[:, None]
        v = tl.load(STREAMS + (rows[:, None] * N + s) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        acc += w * v
    tl.store(OUT + rows[:, None] * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)


def _ihc_read_mix_fwd(streams, pre, out, bd):
    b, t, n, d = streams.shape
    m, rows = b * t, 4
    grid = (triton.cdiv(m, rows) * triton.cdiv(d, bd),)
    _ihc_read_mix_fwd_kernel[grid](streams, pre, out, m, n, d, rows, bd, num_warps=4)


@triton.jit
def _ihc_head_norm(X, NORMED, RSTD, EPS, K: tl.constexpr, BK: tl.constexpr):
    """Produce the BF16 input to the narrow read-only GEMM and save its RMS factor."""
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BK)
    off = row * K + col
    x = tl.load(X + off, col < K, 0.).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) * (1. / K) + EPS)
    tl.store(RSTD + row, inv)
    tl.store(NORMED + off, x * inv, col < K)


def _head_norm(streams, rstd, norm_eps):
    """Share the normalized inputs across the output head's narrow projections."""
    m = rstd.numel()
    k = streams.shape[-1] * streams.shape[-2]
    normed = streams.new_empty((m, k))
    _ihc_head_norm[(m,)](
        streams, normed, rstd, float(norm_eps), k, triton.next_power_of_2(k), num_warps=4,
    )
    return normed


@triton.jit
def _ihc_project(
    X, W, RAW, RSTD, M,
    K: tl.constexpr, C: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
):
    """Project the BF16 RMS-normalized streams, accumulating in FP32."""
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    live = rows < M
    cols = tl.arange(0, 16)
    inv = tl.load(RSTD + rows, live, 0.)
    acc = tl.zeros((BM, 16), dtype=tl.float32)
    for start in range(0, K, BK):
        k = start + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * K + k[None, :], live[:, None] & (k[None, :] < K), 0.)
        w = tl.load(W + k[:, None] * C + cols[None, :], (k[:, None] < K) & (cols[None, :] < C), 0.)
        normalized = (x.to(tl.float32) * inv[:, None]).to(tl.bfloat16)
        acc = tl.dot(normalized, w.to(tl.bfloat16), acc=acc)
    tl.store(RAW + rows[:, None] * C + cols[None, :], acc.to(tl.bfloat16).to(tl.float32),
             live[:, None] & (cols[None, :] < C))


@triton.jit
def _ihc_gates_fwd_kernel(
    RAW, SCALES, BIAS, SIG, PRE, POST, M, EPS,
    N: tl.constexpr, MAPS: tl.constexpr, BM: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    cols = tl.arange(0, N)
    live = rows < M
    for i in tl.static_range(MAPS):
        offset = rows[:, None] * (MAPS * N) + i * N + cols[None, :]
        raw = tl.load(RAW + offset, mask=live[:, None], other=0.)
        sc = tl.load(SCALES + i).to(tl.float32)
        bias = tl.load(BIAS + i * N + cols).to(tl.float32)
        sig = tl.sigmoid(raw * sc + bias[None, :])
        tl.store(SIG + offset, sig, mask=live[:, None])
        if i == 0:
            tl.store(PRE + rows[:, None] * N + cols[None, :], sig + EPS, mask=live[:, None])
        else:
            tl.store(POST + rows[:, None] * N + cols[None, :], 2. * sig + EPS, mask=live[:, None])


@triton.jit
def _ihc_gates_bwd_kernel(
    RAW, RSTD, SCALES, SIG, D_PRE, D_POST, G_SCALED, COEFF, PARTIALS, D_PROJ, M,
    N: tl.constexpr, D: tl.constexpr, MAPS: tl.constexpr, BM: tl.constexpr, BZ: tl.constexpr,
):
    """Differentiate the gates and collect per-block bias and scale sums."""
    block = tl.program_id(0).to(tl.int64)
    # Prepare the FP32 atomic accumulator for the next kernel.
    if block * BM >= M:
        pos = (block - tl.cdiv(M, BM)) * BZ + tl.arange(0, BZ)
        tl.store(D_PROJ + pos, 0., pos < N * D * MAPS * N)
        return
    rows = block * BM + tl.arange(0, BM)
    cols = tl.arange(0, N)
    live = rows < M
    rstd = tl.load(RSTD + rows, mask=live, other=0.)
    inner = tl.zeros((BM,), dtype=tl.float32)
    partial = PARTIALS + block * MAPS * (N + 1)
    for i in tl.static_range(MAPS):
        offset = rows[:, None] * (MAPS * N) + i * N + cols[None, :]
        sig = tl.load(SIG + offset, mask=live[:, None], other=0.)
        raw = tl.load(RAW + offset, mask=live[:, None], other=0.)
        sc = tl.load(SCALES + i).to(tl.float32)
        if i == 0:
            grad = tl.load(D_PRE + rows[:, None] * N + cols[None, :], mask=live[:, None], other=0.).to(tl.float32)
        elif D_POST is not None:
            grad = 2. * tl.load(D_POST + rows[:, None] * N + cols[None, :], mask=live[:, None], other=0.)
        else:
            grad = tl.zeros((BM, N), dtype=tl.float32)
        dl = grad * sig * (1. - sig)
        g = dl * sc
        inner += tl.sum(g * raw, axis=1)
        # Store whole tensor-core rows. The zero padding avoids a masked
        # load in every projection-gradient tile.
        tile = rows[:, None] * 16 + i * N + cols[None, :]
        tl.store(G_SCALED + tile, (g * rstd[:, None]).to(tl.bfloat16), mask=live[:, None])
        for pad in tl.static_range(1, 16 // (MAPS * N)):
            tl.store(G_SCALED + tile + pad * MAPS * N, 0., mask=live[:, None])
        tl.store(partial + i * N + cols, tl.sum(dl, axis=0))
        tl.store(partial + MAPS * N + i, tl.sum(dl * raw))
    # dx subtracts x times this factor from the projection and direct mix gradients.
    tl.store(COEFF + rows, rstd * rstd * (1. / (N * D)) * inner, mask=live)


@triton.jit
def _ihc_gate_grad_three_tiles(
    X, VALUE, POST, D_UPDATE, D_GATE,
    N: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
):
    """Use three aligned tiles for rows that would leave a quarter of lanes idle."""
    row = tl.program_id(0)
    if POST is None:
        # Consume the recent d_update tiles first, as in _ihc_dpre_kernel.
        row = tl.num_programs(0) - 1 - row
    row = row.to(tl.int64)
    cols = tl.arange(0, BD)
    values = ()
    du = ()
    for j in tl.static_range(3):
        values += (tl.load(VALUE + row * D + j * BD + cols),)
        du += (tl.zeros((BD,), tl.float32),)

    for i in tl.static_range(N):
        if POST is not None:
            gate = tl.load(POST + row * N + i).to(tl.bfloat16)
        part = ()
        dp = tl.zeros((BD,), tl.float32)
        for j in tl.static_range(3):
            x = tl.load(X + (row * N + i) * D + j * BD + cols)
            if POST is None:
                # The read gate's einsum accumulates the dot product in FP32.
                dp += x.to(tl.float32) * values[j].to(tl.float32)
            else:
                # Both addcmul derivatives round each product to BF16 before
                # reducing across streams or across the three channel tiles.
                part += (du[j] + (x * gate).to(tl.bfloat16).to(tl.float32),)
                dp += (x * values[j]).to(tl.bfloat16).to(tl.float32)
        if POST is not None:
            du = part
        tl.store(D_GATE + row * N + i, tl.sum(dp, 0).to(tl.bfloat16))
    if POST is not None:
        for j in tl.static_range(3):
            tl.store(D_UPDATE + row * D + j * BD + cols, du[j])


@triton.jit
def _ihc_dpre_kernel(
    X, G_OUT, D_PRE,
    N: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
):
    """Compute only the gate gradient. Defer the direct mix gradient to dx."""
    # The following dx kernel revisits X and G_OUT starting at row zero.
    row = (tl.num_programs(0) - 1 - tl.program_id(0)).to(tl.int64)
    cols = tl.arange(0, BD)
    g = tl.load(G_OUT + row * D + cols, mask=cols < D, other=0.).to(tl.float32)
    for i in tl.static_range(N):
        x = tl.load(X + (row * N + i) * D + cols, mask=cols < D, other=0.)
        tl.store(D_PRE + row * N + i, tl.sum(g * x.to(tl.float32), axis=0))


@triton.jit
def _ihc_gate_joint(
    X, DY, RAW, RSTD, SCALES, SIG, D_POST, G_SCALED, COEFF, PARTIALS, D_PROJ, M,
    D: tl.constexpr, BD: tl.constexpr, BZ: tl.constexpr,
):
    """Form the four BF16 einsum gradients and backpropagate through both gates."""
    row = M - 1 - tl.program_id(0)
    if row < 0:
        pos = (-row - 1) * BZ + tl.arange(0, BZ)
        tl.store(D_PROJ + pos, 0., pos < 4 * D * 8)
        return

    col = tl.arange(0, 8)
    raw = tl.load(RAW + row * 8 + col)
    sig = tl.load(SIG + row * 8 + col)
    inv = tl.load(RSTD + row)
    scale = tl.load(SCALES + col // 4).to(tl.float32)
    dpost = tl.load(D_POST + row * 4 + col % 4)
    idx = tl.arange(0, BD)
    dy = ()
    for i in tl.static_range(D // BD):
        dy += (tl.load(DY + row * D + i * BD + idx),)
    dg = dpost * 2.
    for s in tl.static_range(4):
        dot = tl.zeros((BD,), tl.float32)
        for i in tl.static_range(D // BD):
            x = tl.load(X + (row * 4 + s) * D + i * BD + idx)
            dot += x.to(tl.float32) * dy[i].to(tl.float32)
        dp = tl.sum(dot, 0).to(tl.bfloat16).to(tl.float32)
        dg = tl.where(col == s, dp, dg)
    dl = dg * sig * (1. - sig)
    g = dl * scale
    tl.store(G_SCALED + row * 16 + col, g * inv)
    tl.store(G_SCALED + row * 16 + col + 8, 0.)
    tl.store(COEFF + row, inv * inv * (1. / (4 * D)) * tl.sum(g * raw, 0))
    tl.store(PARTIALS + row * 10 + col, dl)
    ds = tl.sum(tl.reshape(dl * raw, (2, 4)), 1)
    tl.store(PARTIALS + row * 10 + 8 + tl.arange(0, 2), ds)


@triton.jit
def _ihc_dx_dproj_kernel(
    X, G_SCALED, PROJ, COEFF, PRE, G_OUT, G_RESIDUAL, DX, D_PROJ,
    PARTIALS, TOTALS, M, NUM_PARTS, N: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr, CHUNK_M: tl.constexpr, FULL: tl.constexpr,
    STRIPE: tl.constexpr,
):
    """Accumulate projection, mix, normalization and optional residual gradients."""
    K: tl.constexpr = N * D
    # An independent row of CTAs finishes the short bias and scale
    # reductions while the remaining grid accumulates dx and dProjection.
    pid = tl.program_id(1) - 1
    if pid < 0:
        count: tl.constexpr = C + C // N
        # A paired read emits two complete sets of bias and scale
        # partials. Reduce adjacent values together so that only five
        # CTAs have to read the long Hy4 partials table.
        vec: tl.constexpr = 2 if count % 2 == 0 else 1
        grid: tl.constexpr = N * ((D + BK - 1) // BK)
        for i in tl.static_range((count // vec + grid - 1) // grid):
            j = tl.program_id(0) + i * grid
            if j < count // vec:
                cols = j * vec + tl.arange(0, vec)
                acc = tl.zeros((256, vec), tl.float32)
                for offset in range(0, NUM_PARTS, 256):
                    rows = offset + tl.arange(0, 256)
                    ptr = PARTIALS + rows[:, None] * count + cols[None, :]
                    acc += tl.load(ptr, (rows < NUM_PARTS)[:, None], 0.)
                tl.store(TOTALS + cols, tl.sum(acc, 0))
        return
    # Adjacent CTAs visit the same dY tile across streams.
    group = tl.program_id(0) % N
    cols = tl.program_id(0) // N * BK + tl.arange(0, BK)
    k = group * D + cols
    c = tl.arange(0, 16)
    wc = k[:, None] * C + c[None, :]
    valid = (c < C)[None, :]
    if not FULL:
        valid = valid & (cols < D)[:, None]
    w = tl.load(PROJ + wc, mask=valid, other=0.).to(tl.bfloat16)
    dw = tl.zeros((BK, 16), dtype=tl.float32)

    if not FULL:
        pid = pid.to(tl.int64)
    # Interleave the row tiles within a stripe. Neighboring CTAs start
    # on adjacent rows while X and dY from the gate reduction are hot.
    # Each CTA still owns CHUNK_M tiles and emits one update per weight.
    start = (pid // STRIPE * (CHUNK_M * STRIPE) + pid % STRIPE) * BM
    for i in range(CHUNK_M):
        rows = start + i * (BM * STRIPE) + tl.arange(0, BM)
        live = None
        mask = None
        row_mask = None
        if not FULL:
            live = rows < M
            row_mask = live[:, None]
            mask = row_mask & (cols < D)[None, :]
        zero = None if FULL else 0.
        offset = rows[:, None] * K + k[None, :]
        x = tl.load(X + offset, mask=mask, other=zero, eviction_policy="evict_first")
        g = tl.load(G_SCALED + rows[:, None] * 16 + c[None, :], mask=row_mask, other=zero)
        mix = tl.load(G_OUT + rows[:, None] * D + cols[None, :], mask=mask, other=zero)
        # Issue the independent residual load before the two tensor core dots.
        if G_RESIDUAL is not None:
            skip = tl.load(G_RESIDUAL + offset, mask=mask, other=zero, eviction_policy="evict_first")
        pre = tl.load(PRE + rows * N + group, mask=live, other=zero).to(tl.float32)
        coeff = tl.load(COEFF + rows, mask=live, other=zero)

        dw = tl.dot(tl.trans(x), g, acc=dw)
        dx = tl.dot(g, tl.trans(w), out_dtype=tl.float32)
        dx += mix.to(tl.float32) * pre[:, None]
        dx -= x.to(tl.float32) * coeff[:, None]
        if G_RESIDUAL is not None:
            dx += skip.to(tl.float32)
        tl.store(DX + offset, dx.to(tl.bfloat16), mask=mask)
    # With short chunks, more CTAs contend for the same parameters.
    if FULL and (C == 8 and CHUNK_M <= 4):
        # Only the first half of the MMA accumulator contains parameter
        # gradients. Form a dense tile for the unmasked FP32 atomics.
        active, _ = tl.split(tl.permute(tl.reshape(dw, (BK, 2, 8)), (0, 2, 1)))
        tl.atomic_add(D_PROJ + k[:, None] * C + tl.arange(0, 8)[None, :], active, sem="relaxed")
    else:
        tl.atomic_add(D_PROJ + wc, dw, mask=valid, sem="relaxed")


class FastIhcRead(torch.autograd.Function):
    """Fused iHC (Hy4) read: RMS-normalized projection, scalar gating and stream reduction."""

    @staticmethod
    def forward(ctx, streams, projection, scales, bias, gate_eps: float, norm_eps: float, read_only: bool):
        # Neither Triton nor the optional CUDA kernel sees PyTorch's lazy sign bit.
        s_c = streams.contiguous().resolve_neg()
        p_c = projection.contiguous().resolve_neg()
        b, t, n, d = s_c.shape
        m = b * t
        k_tot = n * d
        maps = 1 if read_only else 2
        c = maps * n
        x2d = s_c.view(m, k_tot)

        rstd = s_c.new_empty((m,), dtype=torch.float32)
        raw = rstd.new_empty((m, c))
        sc_f = scales.contiguous().resolve_neg()
        sig = torch.empty_like(raw)
        # Match the BF16 einsum operands of ihc_read_ref. Gate math and dot
        # accumulation stay FP32, including the sigmoid saved for backward.
        pre = s_c.new_empty((m, n))
        post = raw.new_empty((b, t, n)) if maps == 2 else None
        out = s_c.new_empty((b, t, d))
        bc = bias.contiguous().resolve_neg()
        if not _try_mma_read(s_c, p_c, sc_f, bc, raw, rstd, sig, pre, post, out, norm_eps, gate_eps):
            if read_only:
                # The single head scale gradient is sensitive to cancellation.
                # Match the library GEMM reduction for this narrow projection.
                normed = _head_norm(s_c, rstd, norm_eps)
                raw = torch.mm(normed, p_c.to(normed.dtype)).float()
            else:
                _rstd_only_kernel[(m,)](x2d, rstd, m, float(norm_eps), K=k_tot, ROWS=1,
                                        BK=triton.next_power_of_2(k_tot), num_warps=4)
                # Normalize before the dot to respect the BF16 matmul input rounding.
                # Smaller batches benefit from more independent programs.
                bm = 128 if m >= 16384 else 64
                _ihc_project[(triton.cdiv(m, bm),)](
                    x2d, p_c, raw, rstd, m, k_tot, c, bm, 128,
                    num_warps=bm // 16, num_stages=3,
                )

            _ihc_gates_fwd_kernel[(triton.cdiv(m, 128),)](
                raw, sc_f, bc, sig, pre, post, m, float(gate_eps),
                N=n, MAPS=maps, BM=128, num_warps=4,
            )

            _ihc_read_mix_fwd(s_c, pre, out, 256 if d >= 256 else 128)

        ctx.read_only = read_only
        ctx.proj_dtype = projection.dtype
        ctx.scales_dtype = scales.dtype
        ctx.scales_shape = scales.shape
        ctx.bias_dtype = bias.dtype
        ctx.bias_shape = bias.shape
        ctx.save_for_backward(s_c, p_c, sc_f, raw, rstd, sig, pre)
        return out, post

    @staticmethod
    def backward(ctx, g_out, g_post, g_residual=None):
        s_c, p_c, sc_f, raw, rstd, sig, pre = ctx.saved_tensors
        b, t, n, d = s_c.shape
        m = b * t
        k_tot = n * d
        maps = 1 if ctx.read_only else 2
        c = maps * n

        g_out_c = g_out.contiguous().resolve_neg() if g_out is not None else s_c.new_zeros((b, t, d))
        # Neither the CUDA nor Triton pointer ABI carries PyTorch's lazy sign.
        if g_post is not None:
            g_post = g_post.resolve_neg()
        if g_residual is not None:
            g_residual = g_residual.resolve_neg()
        # On full channel tiles a warp (two on wider rows) can also form
        # the gate adjoints, saving a launch and the separate BF16 d_pre.
        # Each row emits eight bias and two scale partials for the CTAs
        # that already reduce the parameter gradients alongside dX.
        joint = (
            maps == 2 and n == 4 and 512 <= d <= 1536 and d % 256 == 0
            and s_c.numel() < 2**31 and g_post is not None
        )
        if joint:
            result = _try_joint_backward(
                s_c, g_out_c, g_residual, p_c, raw, rstd, sig, sc_f, pre, g_post,
            )
            if result is not None:
                d_streams, d_proj, totals = result
                return (
                    d_streams, d_proj,
                    totals[8:].view(ctx.scales_shape),
                    totals[:8].view(ctx.bias_shape).to(ctx.bias_dtype),
                    None, None, None,
                )

        g_scaled = s_c.new_empty((m, 16))
        coeff = torch.empty_like(rstd)
        blocks = m if joint else triton.cdiv(m, 128)
        partials = raw.new_empty((blocks, c + maps))
        d_proj_f32 = raw.new_empty((k_tot, c))
        zero_tile = 512
        if joint:
            _launch(
                _ihc_gate_joint, (m + triton.cdiv(k_tot * c, zero_tile),),
                (s_c, g_out_c, raw, rstd, sc_f, sig, g_post.contiguous(), g_scaled, coeff, partials,
                 d_proj_f32),
                (m, d, 512 if d % 512 == 0 else 256, zero_tile), num_warps=1 if d <= 1024 else 2,
            )
        else:
            # The einsum sends a BF16 adjoint through the pre-gate cast.
            d_pre = torch.empty_like(pre)
            bd = triton.next_power_of_2(d)
            if not ctx.read_only and n == 4 and d * 4 == bd * 3 and 512 <= bd <= 2048:
                _launch(
                    _ihc_gate_grad_three_tiles, (m,),
                    (s_c, g_out_c, None, None, d_pre), (n, d, d // 3), num_warps=1 if d <= 1024 else 2,
                )
            else:
                _launch(
                    _ihc_dpre_kernel, (m,), (s_c, g_out_c, d_pre), (n, d, bd),
                    num_warps=2 if d <= 1024 else 4,
                )

            _launch(
                _ihc_gates_bwd_kernel, (blocks + triton.cdiv(k_tot * c, zero_tile),),
                (raw, rstd, sc_f, sig, d_pre, g_post.contiguous() if g_post is not None else None,
                 g_scaled, coeff, partials, d_proj_f32),
                (m, n, d, maps, 128, zero_tile), num_warps=4,
            )
        totals = raw.new_empty((c + maps,))

        d_streams = torch.empty_like(s_c)
        bm, bk = 64, 64
        chunk_m = 16 if m >= 4096 else 2
        if n == 4 and g_residual is not None and m >= 4096 and s_c.numel() < 2**31:
            chunk_m = 4
        full = d % bk == 0 and m % (bm * chunk_m) == 0 and s_c.numel() < 2**31
        # Leave incomplete stripes in contiguous order for the masked path.
        stripe = 4 if full and chunk_m == 4 and m % (4 * bm * chunk_m) == 0 else 1
        _launch(
            _ihc_dx_dproj_kernel, (n * triton.cdiv(d, bk), triton.cdiv(m, bm * chunk_m) + 1),
            (s_c, g_scaled, p_c, coeff, pre, g_out_c,
             g_residual.contiguous() if g_residual is not None else None, d_streams, d_proj_f32, partials,
             totals),
            (m, blocks, n, d, c, bm, bk, chunk_m, full, stripe),
            num_warps=4, num_stages=3, maxnreg=128 if full else None,
        )
        d_bias = totals[:c].view(ctx.bias_shape)
        d_scales = totals[c:].view(ctx.scales_shape)
        return (
            d_streams,
            d_proj_f32.to(ctx.proj_dtype),
            d_scales.to(ctx.scales_dtype),
            d_bias.to(ctx.bias_dtype),
            None, None, None,
        )


class _IhcReadWithResidual(FastIhcRead):
    """Expose an identity edge so paired writes can accumulate directly into dx."""

    @staticmethod
    def forward(ctx, streams, projection, scales, bias, gate_eps, norm_eps, read_only):
        out, post = FastIhcRead.forward(ctx, streams, projection, scales, bias, gate_eps, norm_eps, read_only)
        ctx.set_materialize_grads(False)
        return out, post, streams


def ihc_read_fused(
    streams: torch.Tensor,
    projection: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    *,
    gate_eps: float = 1e-4,
    norm_eps: float = 1e-6,
    read_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    args = streams, projection, scales, bias, gate_eps, norm_eps, read_only
    if read_only or not streams.requires_grad or not torch.is_grad_enabled():
        return FastIhcRead.apply(*args)
    out, post, residual = _IhcReadWithResidual.apply(*args)
    # The extra output aliases streams. Carry it only on this specific post tensor
    # so unrelated writes and transformed gates retain independent autograd edges.
    post._ihc_residual = (streams, residual)
    return out, post


@triton.jit
def _flat_write_kernel(
    X, UPDATE, POST, OUT, N: tl.constexpr, D: tl.constexpr, DG: tl.constexpr,
    V: tl.constexpr, BD: tl.constexpr, REVERSE: tl.constexpr,
):
    """Write contiguous output tiles across stream and token boundaries."""
    pid = tl.program_id(0)
    if REVERSE:
        pid = tl.num_programs(0) - 1 - pid
    off = pid * BD + tl.arange(0, BD)
    x = tl.load(X + off).to(tl.float32)
    # Updates repeat across streams. The gate can be shared by V adjacent
    # channels because V divides both the group width and the tile size.
    u = tl.load(UPDATE + off // (N * D) * D + off % D).to(tl.float32)
    group = (pid * BD + tl.arange(0, BD // V) * V) // DG
    gate = tl.load(POST + group).to(tl.bfloat16).to(tl.float32)
    w = tl.reshape(tl.broadcast_to(gate[:, None], (BD // V, V)), (BD,))
    tl.store(OUT + off, x + w * u)


@triton.jit
def _ihc_write_kernel(
    X, UPDATE, POST, OUT, D_POST,
    N: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
):
    """For backward, X is the upstream gradient and OUT is d_update."""
    # Keep adjacent tiles of wide rows together. Read the most recent
    # updates first and leave the first rows hot for the write adjoint.
    tiles: tl.constexpr = tl.cdiv(D, BD)
    pid = tl.program_id(0)
    row = pid // tiles
    if D_POST is None:
        row = tl.num_programs(0) // tiles - 1 - row
    row = row.to(tl.int64)
    cols = (pid % tiles) * BD + tl.arange(0, BD)
    u = tl.load(UPDATE + row * D + cols, cols < D, 0.).to(tl.float32)
    du = tl.zeros((BD,), dtype=tl.float32)
    for i in tl.static_range(N):
        off = (row * N + i) * D + cols
        x = tl.load(X + off, cols < D, 0.).to(tl.float32)
        gate = tl.load(POST + row * N + i).to(tl.bfloat16).to(tl.float32)
        if D_POST is None:
            tl.store(OUT + off, x + gate * u, cols < D)
        else:
            # The adjoint of addcmul forms BF16 products before reducing
            # the broadcast dimensions. Accumulate the sums in FP32.
            du += (x * gate).to(tl.bfloat16).to(tl.float32)
            dp = tl.sum((x * u).to(tl.bfloat16).to(tl.float32), axis=0)
            tl.store(D_POST + row * N + i, dp.to(tl.bfloat16))
    if D_POST is not None:
        tl.store(OUT + row * D + cols, du, cols < D)


class _IhcWrite(torch.autograd.Function):
    """Fused iHC write with a single owner per post gradient."""

    @staticmethod
    def forward(ctx, streams, update, post):
        b, t, n, d = streams.shape
        upd, gate = update.contiguous(), post.contiguous()
        out = streams.new_empty(streams.shape)
        size = streams.numel()
        if d % 256 == 0 and size < 2**31 and size % 2048 == 0:
            # Read the newest updates first and broadcast one gate per warp.
            _launch(
                _flat_write_kernel, (size // 2048,),
                (streams.contiguous(), upd, gate, out),
                (n, d, d, 256, 2048, True), num_warps=8,
            )
        else:
            bd = min(1024, triton.next_power_of_2(d))
            _launch(
                _ihc_write_kernel, (b * t * triton.cdiv(d, bd),),
                (streams.contiguous(), upd, gate, out, None), (n, d, bd), num_warps=4 if bd >= 1024 else 2,
            )
        ctx.save_for_backward(upd, gate)
        return out

    @staticmethod
    def backward(ctx, g_out):
        update, post = ctx.saved_tensors
        g_out = g_out.contiguous().resolve_neg()
        b, t, n, d = g_out.shape
        d_update = torch.empty_like(update)
        d_post = torch.empty_like(post)
        bd = triton.next_power_of_2(d)
        if n == 4 and d * 4 == bd * 3 and 512 <= bd <= 2048:
            _launch(
                _ihc_gate_grad_three_tiles, (b * t,),
                (g_out, update, post, d_update, d_post),
                (n, d, d // 3), num_warps=1,
            )
        else:
            _launch(
                _ihc_write_kernel, (b * t,),
                (g_out, update, post, d_update, d_post),
                (n, d, bd),
                num_warps=2 if d <= 1024 else 4,
            )
        return g_out, d_update, d_post


def ihc_write_fused(
    streams: torch.Tensor,
    update: torch.Tensor,
    post: torch.Tensor,
) -> torch.Tensor:
    edge = getattr(post, "_ihc_residual", None)
    if edge is not None and edge[0] is streams and post.requires_grad:
        streams = edge[1]
    streams, update, post = streams.resolve_neg(), update.resolve_neg(), post.resolve_neg()
    if streams.size(-1) <= 2048:
        return _IhcWrite.apply(streams, update, post)
    return FastGatedWrite.apply(streams, update, post)

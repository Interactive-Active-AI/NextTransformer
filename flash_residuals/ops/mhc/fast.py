"""High-performance fused Triton kernels for Manifold-Constrained Hyper-Connections (mHC).

Provides CUDA-parity (BF16) fused implementations that eliminate small-matrix BMMs,
intermediate HBM materializations, and redundant passes over the N-stream residual tensor.
"""

from __future__ import annotations

import os
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flash_residuals.ops.common._primitives import _bf, _read_prenorm, _unpack_dense
from flash_residuals.utils.precision import MAX_ROW, is_cuda_bf16

_F32_EPS = torch.finfo(torch.float32).eps
_SK_FWD_CONFIG = {2: (8, 2), 4: (16, 1), 8: (4, 4)}
_SK_BWD_CONFIG = {2: (8, 1), 4: (8, 1), 8: (4, 4)}


# The launch ABI below is specific to Triton 3.3 on CUDA. Cache only
# compiled launchers and scalar metadata, never tensors or device addresses.
_DIRECT_LAUNCH = triton.__version__ == "3.3.0" and torch.version.cuda is not None
_MHC_LAUNCHERS = {}


@lru_cache(maxsize=16)
def _hopper(device_index: int) -> bool:
    """Compute capability is constant for a process-local CUDA device."""
    return torch.cuda.get_device_capability(device_index)[0] == 9


def _launch_mhc(kernel, grid, *args, **options):
    """Reuse compiled kernels for repeated mHC layers with the same layout."""
    if (
        not _DIRECT_LAUNCH or getattr(kernel, "pre_run_hooks", True)
        or triton.compiler.CompiledKernel.launch_enter_hook is not None
        or triton.compiler.CompiledKernel.launch_exit_hook is not None
        or os.environ.get("TRITON_DEBUG") == "1"
    ):
        kernel[grid](*args, **options)
        return
    # Resolve each address once for both the alignment key and the CUDA
    # launch. Keep original arguments alive until the call returns.
    device = torch.cuda.current_device()
    signature = []
    values = []
    for arg in args:
        if isinstance(arg, torch.Tensor):
            ptr = arg.data_ptr()
            signature.append((arg.dtype, ptr % 16))
            # Triton accepts CUdeviceptr for local CUDA tensors. Preserve
            # its normal pointer checks for other devices and subclasses.
            if type(arg) is torch.Tensor and arg.is_cuda and arg.get_device() == device:
                values.append(ptr)
            else:
                values.append(arg)
        else:
            signature.append((type(arg), arg))
            values.append(arg)
    key = (device, kernel, grid, tuple(signature), tuple(options.items()))
    entry = _MHC_LAUNCHERS.get(key)
    if entry is not None:
        launch, dims, function, metadata, constants = entry
        stream = triton.runtime.driver.active.get_current_stream(device)
        # Hooks and their lazy launch metadata use the ordinary JIT above.
        launch(*dims, stream, function, metadata, None, None, None, *values, *constants)
        return
    compiled = kernel[grid](*args, **options)
    if compiled is not None:
        if len(_MHC_LAUNCHERS) >= 256:
            _MHC_LAUNCHERS.clear()
        # The constexpr suffix follows the ABI order, independently of
        # the order of keywords at the call site.
        constants = tuple(options[name] for name in kernel.arg_names[len(args):])
        dims = grid + (1,) * (3 - len(grid))
        _MHC_LAUNCHERS[key] = compiled.run, dims, compiled.function, compiled.packed_metadata, constants


@triton.jit
def _rstd_only_kernel(
    X, RSTD, M, EPS,
    K: tl.constexpr, ROWS: tl.constexpr, BK: tl.constexpr,
):
    """Compute reciprocal RMS per token row without materializing normalized outputs."""
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * ROWS + tl.arange(0, ROWS)
    live = rows < M
    acc = tl.zeros((ROWS,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        cols = k0 + tl.arange(0, BK)
        mask = live[:, None] & (cols < K)[None, :]
        x = tl.load(X + rows[:, None] * K + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(x * x, axis=1)
    rstd = tl.rsqrt(acc * (1.0 / K) + EPS)
    tl.store(RSTD + rows, rstd, mask=live)


@triton.jit
def _pack_projection4(W, WT, K: tl.constexpr, ACTIVE=None):
    """Convert [K, 24] to zero-padded BF16 [32, K] for aligned MMA tiles."""
    # Exact RMS needs the magnitude of each 128-row feature panel.
    # Use smaller tiles for a plain transpose to keep more CTAs active.
    block: tl.constexpr = 32 if ACTIVE is None else 128
    rows = tl.program_id(0) * block + tl.arange(0, block)
    cols = tl.arange(0, 32)
    w = tl.load(W + rows[:, None] * 24 + cols[None, :], mask=cols[None, :] < 24, other=0.).to(tl.bfloat16)
    tl.store(WT + cols[None, :] * K + rows[:, None], w)
    if ACTIVE is not None:
        # Classify the actual BF16 operand, including subnormal and NaN bits.
        bits = tl.abs(w).to(tl.int16, bitcast=True)
        tl.store(ACTIVE + tl.program_id(0), tl.max(bits))


def _pack24(w, active=None):
    """Pack [K, 24] in blocks of 32 rows or 128 when also tracking activity."""
    k = w.shape[0]
    wt = w.new_empty((32, k), dtype=torch.bfloat16)
    _launch_mhc(_pack_projection4, (k // (32 if active is None else 128),), w, wt, k, active, num_warps=4)
    return wt


@triton.jit
def _row_step(FLAGS, rows, M, D: tl.constexpr):
    # A row can share loads only if every 512-feature tile agrees.
    step = tl.load(FLAGS + rows)
    for i in tl.static_range(1, D // 512):
        step = step | tl.load(FLAGS + i * M + rows)
    return step & 1


@triton.jit
def _project_repeated_rows(X, W, rm, rc, K: tl.constexpr, STRIDE_X: tl.constexpr, UNROLL: tl.constexpr):
    """Run all four MMA sequences, reducing each identical RMS tile just once."""
    D: tl.constexpr = K // 4
    tl.static_assert(D % 128 == 0 and D <= 32 * 128)
    acc = tl.full((64, 32), 0., tl.float32)
    ssq = tl.full((64,), 0., tl.float32)
    groups: tl.constexpr = 1 if D <= 2048 else 2
    parts = ()
    for group in tl.static_range(groups):
        parts += (tl.full((64,), 0., tl.float32),)
    for k0 in tl.range(0, K, 128, loop_unroll_factor=UNROLL):
        rk = k0 + tl.arange(0, 128)
        x = tl.load(X + rm[:, None] * STRIDE_X + (rk % D)[None, :])
        wt = tl.load(W + rc[:, None] * K + rk[None, :])
        acc = tl.dot(x, tl.trans(wt), acc=acc, out_dtype=tl.float32)
        acc = tl.inline_asm_elementwise(
            "mov.f32 $0, $1;", "=f,f", [acc], dtype=tl.float32, is_pure=True, pack=1,
        )
        if k0 < D:
            xf = x.to(tl.float32)
            partial = tl.sum(xf * xf, axis=1)
            ssq += partial
            # Triton 3.3 maps each 128-wide aligned BF16 reduction to
            # 16 lanes (8 elements per thread). Each half-warp therefore
            # holds the same sum. Save tile j in lane j of each group.
            next_parts = ()
            for group in tl.static_range(groups):
                tile = tl.full((64,), -16 * group, tl.int32) + k0 // 128
                saved = tl.inline_asm_elementwise(
                    "{ .reg .u32 lane; .reg .pred own; mov.u32 lane, %laneid; "
                    "and.b32 lane, lane, 15; setp.eq.u32 own, lane, $3; selp.f32 $0, $1, $2, own; }",
                    "=f,f,f,r", [partial, parts[group], tile], dtype=tl.float32, is_pure=True, pack=1,
                )
                next_parts += (saved,)
            parts = next_parts
    # Replay each FP32 addition in the original K order, including
    # rounding between tiles and across stream boundaries.
    for i in tl.static_range(3):
        for j in tl.static_range(D // 128):
            ssq += tl.inline_asm_elementwise(
                "shfl.sync.idx.b32 $0, $1, $2, 0x100f, 0xffffffff;",
                "=f,f,r", [parts[j // 16], tl.full((64,), j % 16, tl.int32)],
                dtype=tl.float32, is_pure=True, pack=1,
            )
    return acc, ssq


@triton.jit
def _norm_proj_fwd_1pass_kernel(
    X, W, RAW_OUT, RSTD_OUT,
    M, EPS, K: tl.constexpr, C: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr, BC: tl.constexpr, PACKED: tl.constexpr = False,
    FULL: tl.constexpr = False, SHARED_X: tl.constexpr = False, UNROLL: tl.constexpr = 1,
    KEEP: tl.constexpr = 0, ROW_FLAGS=None, REPLAY_RMS: tl.constexpr = False,
):
    """Accumulate rstd and x @ W with a single traversal of the logical input."""
    pid_m = tl.program_id(0)
    if not FULL:
        pid_m = pid_m.to(tl.int64)
    rm = pid_m * BM + tl.arange(0, BM)
    rc = tl.arange(0, BC)
    mask_m = tl.full((BM,), True, tl.int1) if FULL else rm < M
    mask_c = rc < C

    acc = tl.zeros((BM, BC), dtype=tl.float32)
    ssq = tl.zeros((BM,), dtype=tl.float32)

    if ROW_FLAGS is not None:
        stride = _row_step(ROW_FLAGS, rm, M, K // 4) * (K // 4)
    if REPLAY_RMS:
        tl.static_assert((FULL and BM == 64) and (BK == 128 and BC == 32))
        if SHARED_X:
            repeated = True
        else:
            repeated = tl.max(stride, 0) == 0
        if repeated:
            pitch: tl.constexpr = K // 4 if SHARED_X else K
            acc, ssq = _project_repeated_rows(X, W, rm, rc, K, pitch, UNROLL)
            tl.store(RSTD_OUT + rm, tl.rsqrt(ssq * (1.0 / K) + EPS))
            tl.store(RAW_OUT + rm[:, None] * C + rc[None, :], acc, mask=mask_c[None, :])
            return
    for k0 in tl.range(0, K, BK, loop_unroll_factor=UNROLL):
        rk = k0 + tl.arange(0, BK)
        if FULL:
            # Load the packed matrix contiguously. Issue MMA before
            # reusing x for the FP32 reduction in the same pipeline.
            if SHARED_X:
                # The input is a single vector repeated across four streams.
                # Keep the original K iteration order and all four weight blocks.
                x = tl.load(X + rm[:, None] * (K // 4) + (rk % (K // 4))[None, :])
            elif ROW_FLAGS is not None:
                # Retain the full projection and RMS reduction order.
                row = rm * K + (k0 // (K // 4)) * stride
                x = tl.load(X + row[:, None] + (rk % (K // 4))[None, :], eviction_policy="evict_first")
            else:
                x = tl.load(X + rm[:, None] * K + rk[None, :], eviction_policy="evict_first")
            wt = tl.load(W + rc[:, None] * K + rk[None, :])
            acc = tl.dot(x, tl.trans(wt), acc=acc, out_dtype=tl.float32)
            if (SHARED_X or ROW_FLAGS is not None) or (UNROLL > 1 or KEEP > 0):
                # Consume the accumulator before the next iteration can
                # recycle the shared-memory tile still in use by WGMMA.
                acc = tl.inline_asm_elementwise(
                    "mov.f32 $0, $1;", "=f,f", [acc], dtype=tl.float32, is_pure=True, pack=1,
                )
        else:
            mask_k = rk < K
            x = tl.load(X + rm[:, None] * K + rk[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0, eviction_policy="evict_first")
            if PACKED:
                w = tl.load(W + rk[:, None] + rc[None, :] * K)
            else:
                w = tl.load(W + rk[:, None] * C + rc[None, :], mask=mask_k[:, None] & mask_c[None, :], other=0.0).to(tl.bfloat16)
        xf = x.to(tl.float32)
        ssq += tl.sum(xf * xf, axis=1)
        if KEEP > 0:
            tl.static_assert((FULL and not SHARED_X) and (BM == 64 and BK == 128))
            # SM90 async copies omit L2 eviction policy. Promote the most
            # recent 128-byte lines for the following normalized pre-read.
            if k0 >= K - KEEP:
                # Two cache lines per row in a 64 x 128 BF16 tile.
                line = tl.arange(0, 128)
                offset = (pid_m * BM + line // 2) * K + k0 + line % 2 * 64
                tl.inline_asm_elementwise(
                    "prefetch.global.L2::evict_last [$1]; mov.u32 $0, 0;",
                    "=r,l", [(X + offset).to(tl.uint64)], dtype=tl.int32, is_pure=False, pack=1,
                )
        if not FULL:
            acc = tl.dot(x, w, acc=acc, out_dtype=tl.float32)

    rstd = tl.rsqrt(ssq * (1.0 / K) + EPS)
    tl.store(RSTD_OUT + rm, rstd, mask=mask_m)
    tl.store(RAW_OUT + rm[:, None] * C + rc[None, :], acc, mask=mask_m[:, None] & mask_c[None, :])


def _project_streams(
    x: torch.Tensor, projection: torch.Tensor, n: int, *, shared_x: bool = False, prefetch: bool = False, flags=None,
):
    """Compute raw projections and reciprocal RMS for contiguous token rows."""
    m, k = x.shape
    if shared_x:
        k *= n
    c = projection.shape[1]
    rstd = x.new_empty(m, dtype=torch.float32)
    if n > 4 or m < 64:
        bk = 2048 if k >= 2048 else (1024 if k >= 1024 else 256)
        rows = 2 if k >= 4096 else 4
        _rstd_only_kernel[(triton.cdiv(m, rows),)](
            x, rstd, m, _F32_EPS, K=k, ROWS=rows, BK=bk, num_warps=8,
        )
        return x @ projection.to(torch.bfloat16), rstd

    raw = x.new_empty((m, c), dtype=torch.float32)
    bc = max(16, triton.next_power_of_2(c))
    # Amortize one pack over many row tiles. The packed load needs full K tiles.
    packed = n == 4 and m >= 4096 and k % 128 == 0
    # A full grid permits unpredicated loads with 32-bit element offsets.
    # Four warps cover the 64-row tile with a single warp group.
    full = packed and m % 64 == 0 and m * k < 2**31
    if packed:
        w = _pack24(projection)
        stages = 4
    else:
        w = projection
        # A pipelined masked BF16 load can corrupt the final partial tile on SM90.
        stages = 3 if k % 128 == 0 else 1
    # A pair of 128-column steps fits one four-stage CTA per SM on Hopper.
    # Use the extra work per CTA only when a 64-token grid fits in one
    # wave. Preserve the order of both the FP32 dot and the RMS reduction.
    hopper = full and not shared_x and _hopper(x.get_device())
    paired = hopper and m <= 8192 and k % 256 == 0
    # For the forward traversal, keep up to one stream (48 MiB across
    # all tokens) for the next read. Wide rows already use reverse order.
    keep = 0
    if hopper and prefetch and k <= 8192 and flags is None:
        keep = min(k // 4, (24 * 1024**2) // m) // 128 * 128
    # Two groups of partials pay off only with a single wave of CTAs.
    # Larger grids of wide rows already saturate memory bandwidth.
    if k > 8192 and not (paired and k <= 12288):
        flags = None
    replay = (
        (flags is not None or shared_x) and _DIRECT_LAUNCH and full and bc == 32
        and k <= 12288 and k % 512 == 0 and x.dtype == torch.bfloat16
        and _hopper(x.get_device()) and x.data_ptr() % 16 == 0
    )
    _launch_mhc(
        _norm_proj_fwd_1pass_kernel, (triton.cdiv(m, 64),),
        x, w, raw, rstd, m, _F32_EPS, k, c, 64, 128, bc,
        packed, full, shared_x, 2 if paired else 1, keep, flags, replay,
        num_warps=4 if full else 8, num_stages=stages,
    )
    return raw, rstd


@triton.jit
def _norm_proj_bwd_dx_kernel(
    X, G_SCALED, W, COEFF, DX,
    M, K, C,
    BM: tl.constexpr, BK: tl.constexpr, BC: tl.constexpr,
):
    """Fused NormProj backward dx = g_scaled @ W.T - coeff[:, None] * x."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    rm = pid_m * BM + tl.arange(0, BM)
    rk = pid_k * BK + tl.arange(0, BK)
    rc = tl.arange(0, BC)
    mask_m = rm < M
    mask_k = rk < K
    mask_c = rc < C

    g = tl.load(G_SCALED + rm[:, None] * C + rc[None, :], mask=mask_m[:, None] & mask_c[None, :], other=0.0)
    w = tl.load(W + rk[:, None] * C + rc[None, :], mask=mask_k[:, None] & mask_c[None, :], other=0.0)
    du = tl.dot(g, tl.trans(w), out_dtype=tl.float32)

    coeff = tl.load(COEFF + rm, mask=mask_m, other=0.0)[:, None]
    mask_mk = mask_m[:, None] & mask_k[None, :]
    x = tl.load(X + rm[:, None] * K + rk[None, :], mask=mask_mk, other=0.0).to(tl.float32)
    dx = du - coeff * x
    tl.store(DX + rm[:, None] * K + rk[None, :], dx.to(tl.bfloat16), mask=mask_mk)


@triton.jit
def _norm_proj_bwd_dx_add_kernel(
    X, G_SCALED, W, COEFF, DSTREAMS,
    M, K, C,
    BM: tl.constexpr, BK: tl.constexpr, BC: tl.constexpr,
):
    """Fused in-place DSTREAMS += g_scaled @ W.T - coeff[:, None] * x."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    rm = pid_m * BM + tl.arange(0, BM)
    rk = pid_k * BK + tl.arange(0, BK)
    rc = tl.arange(0, BC)
    mask_m = rm < M
    mask_k = rk < K
    mask_c = rc < C

    g = tl.load(G_SCALED + rm[:, None] * C + rc[None, :], mask=mask_m[:, None] & mask_c[None, :], other=0.0)
    w = tl.load(W + rk[:, None] * C + rc[None, :], mask=mask_k[:, None] & mask_c[None, :], other=0.0)
    du = tl.dot(g, tl.trans(w), out_dtype=tl.float32)

    coeff = tl.load(COEFF + rm, mask=mask_m, other=0.0)[:, None]
    mask_mk = mask_m[:, None] & mask_k[None, :]
    x = tl.load(X + rm[:, None] * K + rk[None, :], mask=mask_mk, other=0.0).to(tl.float32)
    cur = tl.load(DSTREAMS + rm[:, None] * K + rk[None, :], mask=mask_mk, other=0.0).to(tl.float32)
    out = cur + (du - coeff * x)
    tl.store(DSTREAMS + rm[:, None] * K + rk[None, :], out.to(tl.bfloat16), mask=mask_mk)


@triton.jit
def _fast_sk_iter_fwd(a):
    """Base-2 log-domain Sinkhorn-Knopp step: column normalize (axis=1) then row normalize (axis=2)."""
    mc = tl.max(a, axis=1, keep_dims=True)
    cc = a - mc
    ec = tl.math.exp2(cc)
    sc = tl.sum(ec, axis=1, keep_dims=True)
    ac = cc - tl.math.log2(sc)

    mr = tl.max(ac, axis=2, keep_dims=True)
    cr = ac - mr
    er = tl.math.exp2(cr)
    sr = tl.sum(er, axis=2, keep_dims=True)
    ar = cr - tl.math.log2(sr)
    return ar, ec / sc, er / sr


@triton.jit
def _fast_sk_iter_bwd(da, pc, pr):
    """Reverse of row normalize (axis=2) then column normalize (axis=1)."""
    da = da - pr * tl.sum(da, axis=2, keep_dims=True)
    da = da - pc * tl.sum(da, axis=1, keep_dims=True)
    return da


@triton.jit
def _sk4_step(x):
    """Normalize probabilities after the initial log-domain iteration."""
    pc = x / tl.sum(x, axis=1, keep_dims=True)
    pr = pc / tl.sum(pc, axis=2, keep_dims=True)
    return pc, pr


@triton.jit
def _sk4_bwd_segment(pr, da, COUNT: tl.constexpr):
    """Keep the FP32 factors for just one segment of the reverse pass."""
    steps = ()
    for i in tl.static_range(COUNT):
        pc, pr = _sk4_step(pr)
        steps += ((pc, pr),)
    for i in tl.static_range(COUNT):
        pc, pr = steps[COUNT - 1 - i]
        da = _fast_sk_iter_bwd(da, pc, pr)
    return da


@triton.jit
def _sk4_bwd(a, da, ITERS: tl.constexpr, REPLAY: tl.constexpr):
    # Keep both factors from the initial log-space step. Its row
    # probabilities also serve as the checkpoint for the optional replay.
    _, first_pc, first_pr = _fast_sk_iter_fwd(a)
    pr = first_pr
    for i in tl.static_range(REPLAY):
        _, pr = _sk4_step(pr)

    da = _sk4_bwd_segment(pr, da, ITERS - 1 - REPLAY)
    if REPLAY:
        # The identity shuffle keeps PTXAS from retaining the prefix
        # through common subexpression elimination. Recompute it in FP32
        # after releasing the suffix, with the same normalization order.
        pr = tl.inline_asm_elementwise(
            "shfl.sync.bfly.b32 $0, $1, 0, 31, 0xffffffff;",
            "=f,f", [first_pr], dtype=tl.float32, is_pure=False, pack=1,
        )
        da = _sk4_bwd_segment(pr, da, REPLAY)
    return _fast_sk_iter_bwd(da, first_pc, first_pr)


@triton.jit
def _fast_mhc_gating_sk_fwd(
    RAW, RSTD, BIAS, GATES, PRE, POST, RES,
    M, ITERS: tl.constexpr, N: tl.constexpr, ROWS: tl.constexpr,
):
    """Fused (raw * rstd) + gating + Sinkhorn-Knopp forward."""
    C: tl.constexpr = 2 * N + N * N
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    r = tl.load(RSTD + rows, mask=live, other=0.0)
    g0 = tl.load(GATES + 0)
    g1 = tl.load(GATES + 1)
    g2 = tl.load(GATES + 2)
    idx = tl.arange(0, N)
    mask_n = live[:, None]

    lp = tl.load(RAW + rows[:, None] * C + idx[None, :], mask=mask_n, other=0.0).to(tl.float32) * r[:, None]
    bp = tl.load(BIAS + idx)[None, :]
    pre = tl.sigmoid(g0 * lp + bp)
    tl.store(PRE + rows[:, None] * N + idx[None, :], pre, mask=mask_n)

    lpo = tl.load(RAW + rows[:, None] * C + (N + idx)[None, :], mask=mask_n, other=0.0).to(tl.float32) * r[:, None]
    bpo = tl.load(BIAS + N + idx)[None, :]
    post = 2.0 * tl.sigmoid(g1 * lpo + bpo)
    tl.store(POST + rows[:, None] * N + idx[None, :], post, mask=mask_n)

    flat_ij = idx[:, None] * N + idx[None, :]
    mask_nn = live[:, None, None]
    lr = tl.load(RAW + rows[:, None, None] * C + (2 * N + flat_ij)[None, :, :], mask=mask_nn, other=0.0).to(tl.float32) * r[:, None, None]
    br = tl.load(BIAS + 2 * N + flat_ij)[None, :, :]
    a = (g2 * lr + br) * 1.4426950408889634
    if N == 4 and ITERS <= 20:
        # Start in log space so even a very negative row survives column
        # normalization. After both axes have been normalized, each sum
        # on the next axis is bounded between 1/N and N.
        _, _pc, res = _fast_sk_iter_fwd(a)
        for _ in range(1, ITERS):
            _pc, res = _sk4_step(res)
    else:
        for _ in range(ITERS):
            a, _pc, _pr = _fast_sk_iter_fwd(a)
        res = tl.math.exp2(a)
    tl.store(RES + rows[:, None, None] * (N * N) + flat_ij[None, :, :], res, mask=mask_nn)


def _get_sk_scratch(res: torch.Tensor | torch.device, iterations: int) -> torch.Tensor | None:
    if isinstance(res, torch.device):
        # Single-pass mHC supplies (device, number of FP32 elements).
        return torch.empty(iterations, device=res, dtype=torch.float32)
    if res.size(-1) == 4 and iterations <= 20:
        return None
    # The caching allocator handles stream ordering and graph-pool lifetime.
    # Sharing a mutable tensor by device races concurrent backwards and may
    # leave a captured graph pointing to freed storage after a resize.
    # Sinkhorn normalization must cancel a constant upstream gradient.
    # BF16 probabilities leave a spurious residual after each iteration.
    return res.new_empty(res.numel() * iterations * 2)


@triton.jit
def _sk_accumulate(base, idx, value, WIDTH: tl.constexpr, PARTIALS: tl.constexpr):
    if PARTIALS:
        tl.store(base + tl.program_id(0).to(tl.int64) * WIDTH + idx, value)
    else:
        tl.atomic_add(base + idx, value)


@triton.jit
def _fast_mhc_gating_sk_bwd_l1(
    RAW, RSTD, BIAS, GATES, PRE, POST, RES, GPRE, GPOST, GRES,
    G_SCALED, COEFF, DBIAS, DGATES, SCRATCH,
    M, ITERS: tl.constexpr, INV_K, N: tl.constexpr, ROWS: tl.constexpr,
    HAS_PRE: tl.constexpr, HAS_POST: tl.constexpr, HAS_RES: tl.constexpr,
    NEED_BIAS: tl.constexpr, NEED_GATES: tl.constexpr, NEED_COEFF: tl.constexpr,
    PARTIALS: tl.constexpr = False, PAD_SCALED: tl.constexpr = False, REPLAY: tl.constexpr = 0,
):
    """Use registers for short 4x4 problems, else (M, ITERS, 2, N, N) scratch."""
    C: tl.constexpr = 2 * N + N * N
    # K3 can reuse one unmasked 32-column MMA tile in both contractions.
    GC: tl.constexpr = 32 if PAD_SCALED else C
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    r = tl.load(RSTD + rows, mask=live, other=0.0)
    g0 = tl.load(GATES + 0)
    g1 = tl.load(GATES + 1)
    g2 = tl.load(GATES + 2)
    idx = tl.arange(0, N)
    mask_n = live[:, None]
    off_n = rows[:, None] * N + idx[None, :]

    lp = tl.load(RAW + rows[:, None] * C + idx[None, :], mask=mask_n, other=0.0).to(tl.float32) * r[:, None]
    # Use the ATen sigmoid backward order for both FP32 gate derivatives.
    if HAS_PRE:
        pre = tl.load(PRE + off_n, mask=mask_n, other=0.0)
        gp = tl.load(GPRE + off_n, mask=mask_n, other=0.0)
        dup = tl.where(mask_n, (gp * (1.0 - pre)) * pre, 0.0)
    else:
        dup = tl.zeros((ROWS, N), dtype=tl.float32)
    dl_p = dup * g0
    tl.store(G_SCALED + rows[:, None] * GC + idx[None, :], (dl_p * r[:, None]).to(tl.bfloat16), mask=mask_n)
    if NEED_COEFF:
        dot_gy = tl.sum(dl_p * lp, axis=1)
    if NEED_BIAS:
        _sk_accumulate(DBIAS, idx, tl.sum(dup, axis=0), C, PARTIALS)
    if NEED_GATES:
        _sk_accumulate(DGATES, 0, tl.sum(dup * lp), 3, PARTIALS)

    lpo = tl.load(RAW + rows[:, None] * C + (N + idx)[None, :], mask=mask_n, other=0.0).to(tl.float32) * r[:, None]
    if HAS_POST:
        ypo = tl.load(POST + off_n, mask=mask_n, other=0.0) * 0.5
        gpo = tl.load(GPOST + off_n, mask=mask_n, other=0.0)
        dupo = tl.where(mask_n, ((gpo * 2.0) * (1.0 - ypo)) * ypo, 0.0)
    else:
        dupo = tl.zeros((ROWS, N), dtype=tl.float32)
    dl_po = dupo * g1
    tl.store(G_SCALED + rows[:, None] * GC + (N + idx)[None, :], (dl_po * r[:, None]).to(tl.bfloat16), mask=mask_n)
    if NEED_COEFF:
        dot_gy += tl.sum(dl_po * lpo, axis=1)
    if NEED_BIAS:
        _sk_accumulate(DBIAS, N + idx, tl.sum(dupo, axis=0), C, PARTIALS)
    if NEED_GATES:
        _sk_accumulate(DGATES, 1, tl.sum(dupo * lpo), 3, PARTIALS)

    flat_ij = idx[:, None] * N + idx[None, :]
    mask_nn = live[:, None, None]
    elem_nn = rows[:, None, None] * (N * N) + flat_ij[None, :, :]
    lr = tl.load(RAW + rows[:, None, None] * C + (2 * N + flat_ij)[None, :, :], mask=mask_nn, other=0.0).to(tl.float32) * r[:, None, None]
    if HAS_RES:
        a = (g2 * lr + tl.load(BIAS + 2 * N + flat_ij)[None, :, :]) * 1.4426950408889634
        gr = tl.load(GRES + elem_nn, mask=mask_nn, other=0.0)
        res = tl.load(RES + elem_nn, mask=mask_nn, other=0.0)
        da = gr * res
        if N == 4 and ITERS <= 20:
            da = _sk4_bwd(a, da, ITERS, REPLAY)
        else:
            nn = N * N
            base_m = rows[:, None, None] * (ITERS * 2 * nn) + flat_ij[None, :, :]
            for it in range(ITERS):
                a, pc, pr = _fast_sk_iter_fwd(a)
                off = base_m + it * (2 * nn)
                tl.store(SCRATCH + off, pc, mask=mask_nn)
                tl.store(SCRATCH + off + nn, pr, mask=mask_nn)
            for rev in range(ITERS):
                it = ITERS - 1 - rev
                off = base_m + it * (2 * nn)
                pr = tl.load(SCRATCH + off + nn, mask=mask_nn, other=0.0).to(tl.float32)
                pc = tl.load(SCRATCH + off, mask=mask_nn, other=0.0).to(tl.float32)
                da = _fast_sk_iter_bwd(da, pc, pr)
        da = tl.where(mask_nn, da, 0.0)
    else:
        da = tl.zeros((ROWS, N, N), dtype=tl.float32)

    if PAD_SCALED:
        tl.static_assert(N == 4)
        tail = C + tl.arange(0, 8)
        tl.store(G_SCALED + rows[:, None] * GC + tail[None, :], 0., mask=mask_n)
    dl_r = da * g2
    tl.store(G_SCALED + rows[:, None, None] * GC + (2 * N + flat_ij)[None, :, :], (dl_r * r[:, None, None]).to(tl.bfloat16), mask=mask_nn)
    if NEED_COEFF:
        dot_gy += tl.sum(tl.sum(dl_r * lr, axis=2), axis=1)
        tl.store(COEFF + rows, (r * r * INV_K) * dot_gy, mask=live)
    if NEED_BIAS:
        _sk_accumulate(DBIAS, 2 * N + flat_ij, tl.sum(da, axis=0), C, PARTIALS)
    if NEED_GATES:
        _sk_accumulate(DGATES, 2, tl.sum(da * lr), 3, PARTIALS)


@triton.jit
def _mhc_read_mix_fwd_kernel(
    STREAMS, PRE, RES, LAYER_IN, MIXED,
    M,
    N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Single-pass fused mHC read mix: loads streams once, writes layer_input and contiguous mixed."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]

    if N == 4:
        s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

        p0 = tl.load(PRE + rows * 4 + 0, mask=live, other=0.0).to(tl.float32)[:, None]
        p1 = tl.load(PRE + rows * 4 + 1, mask=live, other=0.0).to(tl.float32)[:, None]
        p2 = tl.load(PRE + rows * 4 + 2, mask=live, other=0.0).to(tl.float32)[:, None]
        p3 = tl.load(PRE + rows * 4 + 3, mask=live, other=0.0).to(tl.float32)[:, None]
        li = p0 * s0 + p1 * s1 + p2 * s2 + p3 * s3
        tl.store(LAYER_IN + rows[:, None] * D + cols[None, :], li.to(tl.bfloat16), mask=mask)

        for i in tl.static_range(4):
            r0 = tl.load(RES + (rows * 4 + i) * 4 + 0, mask=live, other=0.0).to(tl.float32)[:, None]
            r1 = tl.load(RES + (rows * 4 + i) * 4 + 1, mask=live, other=0.0).to(tl.float32)[:, None]
            r2 = tl.load(RES + (rows * 4 + i) * 4 + 2, mask=live, other=0.0).to(tl.float32)[:, None]
            r3 = tl.load(RES + (rows * 4 + i) * 4 + 3, mask=live, other=0.0).to(tl.float32)[:, None]
            mi = r0 * s0 + r1 * s1 + r2 * s2 + r3 * s3
            tl.store(MIXED + (rows[:, None] * 4 + i) * D + cols[None, :], mi.to(tl.bfloat16), mask=mask)
    else:
        li = tl.zeros((ROWS, BD), dtype=tl.float32)
        for j in tl.static_range(N):
            sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            pj = tl.load(PRE + rows * N + j, mask=live, other=0.0).to(tl.float32)[:, None]
            li += pj * sj
        tl.store(LAYER_IN + rows[:, None] * D + cols[None, :], li.to(tl.bfloat16), mask=mask)
        for i in tl.static_range(N):
            mi = tl.zeros((ROWS, BD), dtype=tl.float32)
            for j in tl.static_range(N):
                sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                rij = tl.load(RES + (rows * N + i) * N + j, mask=live, other=0.0).to(tl.float32)[:, None]
                mi += rij * sj
            tl.store(MIXED + (rows[:, None] * N + i) * D + cols[None, :], mi.to(tl.bfloat16), mask=mask)


@triton.jit
def _mhc_read_mix_bwd_dstreams_kernel(
    GH, GM, PRE, RES, DSTREAMS,
    M,
    N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    HAS_H: tl.constexpr, HAS_M: tl.constexpr,
):
    """Single-pass d_streams[m, j, d] = pre[m, j]*g_h[m, d] + sum_i res[m, i, j]*g_mixed[m, i, d]."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]

    if HAS_H:
        gh = tl.load(GH + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    else:
        gh = tl.zeros((ROWS, BD), dtype=tl.float32)

    if N == 4:
        if HAS_M:
            gm0 = tl.load(GM + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            gm1 = tl.load(GM + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            gm2 = tl.load(GM + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            gm3 = tl.load(GM + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        for j in tl.static_range(4):
            acc = tl.zeros((ROWS, BD), dtype=tl.float32)
            if HAS_H:
                pj = tl.load(PRE + rows * 4 + j, mask=live, other=0.0).to(tl.float32)[:, None]
                acc += pj * gh
            if HAS_M:
                r0j = tl.load(RES + (rows * 4 + 0) * 4 + j, mask=live, other=0.0).to(tl.float32)[:, None]
                r1j = tl.load(RES + (rows * 4 + 1) * 4 + j, mask=live, other=0.0).to(tl.float32)[:, None]
                r2j = tl.load(RES + (rows * 4 + 2) * 4 + j, mask=live, other=0.0).to(tl.float32)[:, None]
                r3j = tl.load(RES + (rows * 4 + 3) * 4 + j, mask=live, other=0.0).to(tl.float32)[:, None]
                acc += r0j * gm0 + r1j * gm1 + r2j * gm2 + r3j * gm3
            tl.store(DSTREAMS + (rows[:, None] * 4 + j) * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)
    else:
        for j in tl.static_range(N):
            acc = tl.zeros((ROWS, BD), dtype=tl.float32)
            if HAS_H:
                pj = tl.load(PRE + rows * N + j, mask=live, other=0.0).to(tl.float32)[:, None]
                acc += pj * gh
            if HAS_M:
                for i in tl.static_range(N):
                    gmi = tl.load(GM + (rows[:, None] * N + i) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                    rij = tl.load(RES + (rows * N + i) * N + j, mask=live, other=0.0).to(tl.float32)[:, None]
                    acc += rij * gmi
            tl.store(DSTREAMS + (rows[:, None] * N + j) * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _mhc_read_mix_bwd_dpre_dres_kernel(
    STREAMS, GH, GM, DPRE, DRES,
    M,
    N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    HAS_H: tl.constexpr, HAS_M: tl.constexpr,
):
    """Fused reduction over D for d_pre[m, j] and d_res[m, i, j] (specialized for N=2 and N=4)."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M
    ROUNDS: tl.constexpr = (D + BD - 1) // BD

    if N == 4:
        dp0 = tl.zeros((ROWS,), dtype=tl.float32)
        dp1 = tl.zeros((ROWS,), dtype=tl.float32)
        dp2 = tl.zeros((ROWS,), dtype=tl.float32)
        dp3 = tl.zeros((ROWS,), dtype=tl.float32)
        dr00 = tl.zeros((ROWS,), dtype=tl.float32); dr01 = tl.zeros((ROWS,), dtype=tl.float32)
        dr02 = tl.zeros((ROWS,), dtype=tl.float32); dr03 = tl.zeros((ROWS,), dtype=tl.float32)
        dr10 = tl.zeros((ROWS,), dtype=tl.float32); dr11 = tl.zeros((ROWS,), dtype=tl.float32)
        dr12 = tl.zeros((ROWS,), dtype=tl.float32); dr13 = tl.zeros((ROWS,), dtype=tl.float32)
        dr20 = tl.zeros((ROWS,), dtype=tl.float32); dr21 = tl.zeros((ROWS,), dtype=tl.float32)
        dr22 = tl.zeros((ROWS,), dtype=tl.float32); dr23 = tl.zeros((ROWS,), dtype=tl.float32)
        dr30 = tl.zeros((ROWS,), dtype=tl.float32); dr31 = tl.zeros((ROWS,), dtype=tl.float32)
        dr32 = tl.zeros((ROWS,), dtype=tl.float32); dr33 = tl.zeros((ROWS,), dtype=tl.float32)

        for r in range(ROUNDS):
            cols = r * BD + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if HAS_H:
                gh = tl.load(GH + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                dp0 += tl.sum(gh * s0, axis=1)
                dp1 += tl.sum(gh * s1, axis=1)
                dp2 += tl.sum(gh * s2, axis=1)
                dp3 += tl.sum(gh * s3, axis=1)
            if HAS_M:
                gm0 = tl.load(GM + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                dr00 += tl.sum(gm0 * s0, axis=1); dr01 += tl.sum(gm0 * s1, axis=1)
                dr02 += tl.sum(gm0 * s2, axis=1); dr03 += tl.sum(gm0 * s3, axis=1)
                gm1 = tl.load(GM + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                dr10 += tl.sum(gm1 * s0, axis=1); dr11 += tl.sum(gm1 * s1, axis=1)
                dr12 += tl.sum(gm1 * s2, axis=1); dr13 += tl.sum(gm1 * s3, axis=1)
                gm2 = tl.load(GM + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                dr20 += tl.sum(gm2 * s0, axis=1); dr21 += tl.sum(gm2 * s1, axis=1)
                dr22 += tl.sum(gm2 * s2, axis=1); dr23 += tl.sum(gm2 * s3, axis=1)
                gm3 = tl.load(GM + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                dr30 += tl.sum(gm3 * s0, axis=1); dr31 += tl.sum(gm3 * s1, axis=1)
                dr32 += tl.sum(gm3 * s2, axis=1); dr33 += tl.sum(gm3 * s3, axis=1)

        if HAS_H:
            tl.store(DPRE + rows * 4 + 0, dp0, mask=live)
            tl.store(DPRE + rows * 4 + 1, dp1, mask=live)
            tl.store(DPRE + rows * 4 + 2, dp2, mask=live)
            tl.store(DPRE + rows * 4 + 3, dp3, mask=live)
        if HAS_M:
            tl.store(DRES + (rows * 4 + 0) * 4 + 0, dr00, mask=live)
            tl.store(DRES + (rows * 4 + 0) * 4 + 1, dr01, mask=live)
            tl.store(DRES + (rows * 4 + 0) * 4 + 2, dr02, mask=live)
            tl.store(DRES + (rows * 4 + 0) * 4 + 3, dr03, mask=live)
            tl.store(DRES + (rows * 4 + 1) * 4 + 0, dr10, mask=live)
            tl.store(DRES + (rows * 4 + 1) * 4 + 1, dr11, mask=live)
            tl.store(DRES + (rows * 4 + 1) * 4 + 2, dr12, mask=live)
            tl.store(DRES + (rows * 4 + 1) * 4 + 3, dr13, mask=live)
            tl.store(DRES + (rows * 4 + 2) * 4 + 0, dr20, mask=live)
            tl.store(DRES + (rows * 4 + 2) * 4 + 1, dr21, mask=live)
            tl.store(DRES + (rows * 4 + 2) * 4 + 2, dr22, mask=live)
            tl.store(DRES + (rows * 4 + 2) * 4 + 3, dr23, mask=live)
            tl.store(DRES + (rows * 4 + 3) * 4 + 0, dr30, mask=live)
            tl.store(DRES + (rows * 4 + 3) * 4 + 1, dr31, mask=live)
            tl.store(DRES + (rows * 4 + 3) * 4 + 2, dr32, mask=live)
            tl.store(DRES + (rows * 4 + 3) * 4 + 3, dr33, mask=live)
    elif N == 2:
        dp0 = tl.zeros((ROWS,), dtype=tl.float32)
        dp1 = tl.zeros((ROWS,), dtype=tl.float32)
        dr00 = tl.zeros((ROWS,), dtype=tl.float32); dr01 = tl.zeros((ROWS,), dtype=tl.float32)
        dr10 = tl.zeros((ROWS,), dtype=tl.float32); dr11 = tl.zeros((ROWS,), dtype=tl.float32)

        for r in range(ROUNDS):
            cols = r * BD + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            s0 = tl.load(STREAMS + (rows[:, None] * 2 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(STREAMS + (rows[:, None] * 2 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            if HAS_H:
                gh = tl.load(GH + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                dp0 += tl.sum(gh * s0, axis=1)
                dp1 += tl.sum(gh * s1, axis=1)
            if HAS_M:
                gm0 = tl.load(GM + (rows[:, None] * 2 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                dr00 += tl.sum(gm0 * s0, axis=1); dr01 += tl.sum(gm0 * s1, axis=1)
                gm1 = tl.load(GM + (rows[:, None] * 2 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                dr10 += tl.sum(gm1 * s0, axis=1); dr11 += tl.sum(gm1 * s1, axis=1)

        if HAS_H:
            tl.store(DPRE + rows * 2 + 0, dp0, mask=live)
            tl.store(DPRE + rows * 2 + 1, dp1, mask=live)
        if HAS_M:
            tl.store(DRES + (rows * 2 + 0) * 2 + 0, dr00, mask=live)
            tl.store(DRES + (rows * 2 + 0) * 2 + 1, dr01, mask=live)
            tl.store(DRES + (rows * 2 + 1) * 2 + 0, dr10, mask=live)
            tl.store(DRES + (rows * 2 + 1) * 2 + 1, dr11, mask=live)


@triton.jit
def _fast_hc_write_fwd_kernel(
    RES, OUT, W, Y,
    M, N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fused mHC write: Y[m, j, d] = RES[m, j, d] + W[m, j] * OUT[m, d] (safe when Y aliases RES)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]
    o = tl.load(OUT + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    for j in tl.static_range(N):
        w = tl.load(W + rows * N + j, mask=live, other=0.0).to(tl.float32)[:, None]
        r = tl.load(RES + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        tl.store(Y + (rows[:, None] * N + j) * D + cols[None, :], (r + w * o).to(tl.bfloat16), mask=mask)


def _mhc_projection_tiles(m: int, k: int) -> tuple[int, int, int, int]:
    """Shared row partition for projection backward and the two mix kernels."""
    # A 64-wide tile leaves room for three CTAs per SM on SM90.
    # Aim for one full wave while limiting the number of partials.
    bm, bk = 64, 64
    splits = max(1, 384 // triton.cdiv(k, bk))
    chunk_m = min(64, max(4, triton.cdiv(m, splits * bm)))
    chunks = triton.cdiv(m, bm * chunk_m)
    return bm, bk, chunk_m, chunks


@triton.jit
def _reverse_mix_row():
    # Visit the row chunks in parallel, from their last row to their first.
    # The last chunk can be partial, so callers mask rows beyond M.
    end = (tl.program_id(0).to(tl.int64) + 1) * tl.num_programs(1)
    return end - 1 - tl.program_id(1)


@triton.jit
def _fast_hc_write_bwd_kernel(
    G, OUT, W, DOUT, DW,
    M, N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    NEED_OUT: tl.constexpr, NEED_W: tl.constexpr, REVERSE: tl.constexpr = False,
):
    """Reduce the full D for each row, matching the BF16 write product in backward."""
    if REVERSE:
        # Consume the rows written last by projection backward first.
        pid_m = _reverse_mix_row()
    else:
        pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    if NEED_W and N == 4:
        dw0 = tl.zeros((ROWS,), dtype=tl.float32)
        dw1 = tl.zeros((ROWS,), dtype=tl.float32)
        dw2 = tl.zeros((ROWS,), dtype=tl.float32)
        dw3 = tl.zeros((ROWS,), dtype=tl.float32)
    if NEED_OUT and N == 4:
        w0 = _bf(tl.load(W + rows * 4 + 0, mask=live, other=0.0).to(tl.float32))[:, None]
        w1 = _bf(tl.load(W + rows * 4 + 1, mask=live, other=0.0).to(tl.float32))[:, None]
        w2 = _bf(tl.load(W + rows * 4 + 2, mask=live, other=0.0).to(tl.float32))[:, None]
        w3 = _bf(tl.load(W + rows * 4 + 3, mask=live, other=0.0).to(tl.float32))[:, None]

    # Once these reverse-order loads consume the rows retained by K3,
    # favor dOutput for the following sublayer gradient matmuls.
    policy: tl.constexpr = "evict_first" if REVERSE else ""
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        if NEED_W:
            o = tl.load(OUT + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        if N == 4:
            g0 = tl.load(G + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy=policy).to(tl.float32)
            g1 = tl.load(G + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy=policy).to(tl.float32)
            g2 = tl.load(G + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy=policy).to(tl.float32)
            g3 = tl.load(G + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy=policy).to(tl.float32)
            if NEED_OUT:
                do = _bf(g0 * w0) + _bf(g1 * w1) + _bf(g2 * w2) + _bf(g3 * w3)
                tl.store(DOUT + rows[:, None] * D + cols[None, :], do.to(tl.bfloat16), mask=mask)
            if NEED_W:
                dw0 += tl.sum((g0 * o).to(tl.bfloat16).to(tl.float32), axis=1)
                dw1 += tl.sum((g1 * o).to(tl.bfloat16).to(tl.float32), axis=1)
                dw2 += tl.sum((g2 * o).to(tl.bfloat16).to(tl.float32), axis=1)
                dw3 += tl.sum((g3 * o).to(tl.bfloat16).to(tl.float32), axis=1)
        else:
            if NEED_OUT:
                do = tl.zeros((ROWS, BD), dtype=tl.float32)
            for j in tl.static_range(N):
                gj = tl.load(G + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                if NEED_OUT:
                    wj = _bf(tl.load(W + rows * N + j, mask=live, other=0.0).to(tl.float32))[:, None]
                    do += _bf(gj * wj)
                if NEED_W:
                    dwj = tl.sum((gj * o).to(tl.bfloat16).to(tl.float32), axis=1)
                    tl.atomic_add(DW + rows * N + j, dwj, mask=live)
            if NEED_OUT:
                tl.store(DOUT + rows[:, None] * D + cols[None, :], do.to(tl.bfloat16), mask=mask)

    if NEED_W and N == 4:
        tl.store(DW + rows * 4 + 0, dw0.to(tl.bfloat16), mask=live)
        tl.store(DW + rows * 4 + 1, dw1.to(tl.bfloat16), mask=live)
        tl.store(DW + rows * 4 + 2, dw2.to(tl.bfloat16), mask=live)
        tl.store(DW + rows * 4 + 3, dw3.to(tl.bfloat16), mask=live)


def _launch_write_fwd(residual: torch.Tensor, output: torch.Tensor, weights: torch.Tensor, out_buf: torch.Tensor) -> None:
    b, t, n, d = residual.shape
    m = b * t
    if d >= 512:
        rows_w, bd_w, warps_w = 2, 512, 8
    else:
        rows_w, bd_w, warps_w = 4, (256 if d >= 256 else 128), 4
    _fast_hc_write_fwd_kernel[(triton.cdiv(m, rows_w), triton.cdiv(d, bd_w))](
        residual, output, weights, out_buf,
        m, N=n, D=d, ROWS=rows_w, BD=bd_w, num_warps=warps_w,
    )


def _launch_write_bwd(ctx, g: torch.Tensor):
    output, weights = ctx.saved_tensors
    if not g.is_contiguous():
        g = g.contiguous()
    b, t, n, d = g.shape
    m = b * t
    need_res, need_out, need_w = ctx.needs_input_grad
    d_res = g if need_res else None
    d_out = torch.empty_like(output) if need_out else output
    if need_w:
        d_w = (
            torch.empty((b, t, n), device=g.device, dtype=torch.float32)
            if n == 4
            else torch.zeros((b, t, n), device=g.device, dtype=torch.float32)
        )
    else:
        d_w = weights
    if need_out or need_w:
        bd = 256 if d >= 256 else 128
        _fast_hc_write_bwd_kernel[(triton.cdiv(m, 4),)](
            g, output, weights, d_out, d_w,
            m, N=n, D=d, ROWS=4, BD=bd,
            NEED_OUT=need_out, NEED_W=need_w, num_warps=4,
        )
    if need_w and ctx.w_dtype != torch.float32:
        d_w = d_w.to(ctx.w_dtype)
    return d_res, d_out if need_out else None, d_w if need_w else None


class FastHyperWrite(torch.autograd.Function):
    """Out-of-place fused mHC write."""

    @staticmethod
    def forward(ctx, residual, output, weights):
        residual = residual.contiguous()
        output = output.contiguous()
        weights = weights.contiguous()
        y = torch.empty_like(residual)
        _launch_write_fwd(residual, output, weights, y)
        ctx.w_dtype = weights.dtype
        ctx.save_for_backward(output, weights)
        return y

    @staticmethod
    def backward(ctx, g):
        return _launch_write_bwd(ctx, g)


class FastHyperWriteInplace(torch.autograd.Function):
    """In-place fused mHC write mutating `residual` to save one full N-stream activation buffer."""

    @staticmethod
    def forward(ctx, residual, output, weights):
        if not residual.is_contiguous():
            residual = residual.contiguous()
        output = output.contiguous()
        weights = weights.contiguous()
        _launch_write_fwd(residual, output, weights, residual)
        ctx.mark_dirty(residual)
        ctx.w_dtype = weights.dtype
        ctx.save_for_backward(output, weights)
        return residual

    @staticmethod
    def backward(ctx, g):
        return _launch_write_bwd(ctx, g)


class FastMhcRead(torch.autograd.Function):
    """Unified fused mHC read: NormProj + GatingSinkhorn + ReadMix in one autograd.Function."""

    @staticmethod
    def forward(ctx, streams, projection, bias, gates, iterations):
        if not streams.is_contiguous():
            streams = streams.contiguous()
        b, t, n, d = streams.shape
        m = b * t
        k = n * d
        proj_bf = projection.to(torch.bfloat16)
        raw, rstd = _project_streams(streams.view(m, k), proj_bf, n)

        # 2. Gating + Sinkhorn-Knopp (fused raw * rstd)
        rows_sk, warps_sk = _SK_FWD_CONFIG[n]
        pre = torch.empty((b, t, n), device=streams.device, dtype=torch.float32)
        post = torch.empty((b, t, n), device=streams.device, dtype=torch.float32)
        res = torch.empty((b, t, n, n), device=streams.device, dtype=torch.float32)
        _fast_mhc_gating_sk_fwd[(triton.cdiv(m, rows_sk),)](
            raw, rstd, bias, gates, pre, post, res,
            m, iterations, N=n, ROWS=rows_sk, num_warps=warps_sk,
        )

        # 3. Single-pass ReadMix -> layer_input + contiguous mixed
        layer_input = torch.empty((b, t, d), device=streams.device, dtype=torch.bfloat16)
        mixed = torch.empty((b, t, n, d), device=streams.device, dtype=torch.bfloat16)
        if d >= 512:
            rows_rm, bd_rm, warps_rm = 2, 512, 8
        else:
            rows_rm, bd_rm, warps_rm = 4, (256 if d >= 256 else 128), 4
        _mhc_read_mix_fwd_kernel[(triton.cdiv(m, rows_rm), triton.cdiv(d, bd_rm))](
            streams, pre, res, layer_input, mixed,
            m, N=n, D=d, ROWS=rows_rm, BD=bd_rm, num_warps=warps_rm,
        )

        ctx.n = n
        ctx.iterations = iterations
        ctx.proj_dtype = projection.dtype
        ctx.save_for_backward(streams, proj_bf, bias, gates, rstd, raw, pre, post, res)
        return layer_input, mixed, post

    @staticmethod
    def backward(ctx, g_h, g_mixed, g_post):
        streams, proj_bf, bias, gates, rstd, raw, pre, post, res = ctx.saved_tensors
        b, t, n, d = streams.shape
        m = b * t
        k = n * d
        c = proj_bf.shape[1]
        x2d = streams.view(m, k)
        has_h = g_h is not None
        has_m = g_mixed is not None
        has_post = g_post is not None
        gh_c = g_h.contiguous() if has_h else streams
        gm_c = g_mixed.contiguous() if has_m else streams

        need_s, need_proj, need_bias, need_gates, _ = ctx.needs_input_grad
        need_sk_bwd = need_s or need_proj or need_bias or need_gates
        d_streams = None
        d_proj = d_bias = d_gates = None

        # 1. ReadMix backward -> d_streams_mix, d_pre, d_res
        if need_s and (has_h or has_m):
            d_streams = torch.empty_like(streams)
            if d >= 512:
                rows_rm, bd_rm, warps_rm = 2, 512, 8
            else:
                rows_rm, bd_rm, warps_rm = 4, (256 if d >= 256 else 128), 4
            _mhc_read_mix_bwd_dstreams_kernel[(triton.cdiv(m, rows_rm), triton.cdiv(d, bd_rm))](
                gh_c, gm_c, pre, res, d_streams,
                m, N=n, D=d, ROWS=rows_rm, BD=bd_rm, HAS_H=has_h, HAS_M=has_m, num_warps=warps_rm,
            )
        if need_sk_bwd and (has_h or has_m):
            if n in (2, 4):
                d_pre = torch.empty((b, t, n), device=streams.device, dtype=torch.float32) if has_h else pre
                d_res = torch.empty((b, t, n, n), device=streams.device, dtype=torch.float32) if has_m else res
                bd = 256 if d >= 256 else 128
                _mhc_read_mix_bwd_dpre_dres_kernel[(triton.cdiv(m, 4),)](
                    streams, gh_c, gm_c, d_pre, d_res,
                    m, N=n, D=d, ROWS=4, BD=bd, HAS_H=has_h, HAS_M=has_m, num_warps=4,
                )
            else:
                s_2d = streams.view(m, n, d)
                d_pre = torch.bmm(gh_c.view(m, 1, d), s_2d.transpose(1, 2)).view(b, t, n).float() if has_h else pre
                d_res = torch.bmm(gm_c.view(m, n, d), s_2d.transpose(1, 2)).view(b, t, n, n).float() if has_m else res
        else:
            d_pre, d_res = pre, res

        if need_sk_bwd and (has_h or has_m or has_post):
            # 2. GatingSinkhorn backward -> g_scaled (bf16), coeff (fp32), d_bias, d_gates
            g_scaled = torch.empty((m, c), device=streams.device, dtype=torch.bfloat16)
            coeff = torch.empty(m, device=streams.device, dtype=torch.float32) if need_s else rstd
            d_bias_buf = torch.zeros_like(bias) if need_bias else bias
            d_gates_buf = torch.zeros_like(gates) if need_gates else gates
            sk_scratch = _get_sk_scratch(res, ctx.iterations) if has_m else None
            rows_l1, warps_l1 = _SK_BWD_CONFIG[n]
            _fast_mhc_gating_sk_bwd_l1[(triton.cdiv(m, rows_l1),)](
                raw, rstd, bias, gates, pre, post, res,
                d_pre, g_post.contiguous() if has_post else post, d_res,
                g_scaled, coeff, d_bias_buf, d_gates_buf, sk_scratch,
                m, ctx.iterations, 1.0 / k, N=n, ROWS=rows_l1,
                HAS_PRE=has_h, HAS_POST=has_post, HAS_RES=has_m,
                NEED_BIAS=need_bias, NEED_GATES=need_gates, NEED_COEFF=need_s,
                num_warps=warps_l1,
            )
            if need_bias:
                d_bias = d_bias_buf
            if need_gates:
                d_gates = d_gates_buf

            # 3. NormProj backward -> d_proj and in-place d_streams += dx
            if need_proj:
                d_proj = (x2d.T @ g_scaled).to(ctx.proj_dtype)
            if need_s:
                bc = max(16, triton.next_power_of_2(c))
                bm, bk = 64, 128
                if d_streams is None:
                    d_streams = torch.empty_like(streams)
                    _norm_proj_bwd_dx_kernel[(triton.cdiv(m, bm), triton.cdiv(k, bk))](
                        x2d, g_scaled, proj_bf, coeff, d_streams.view(m, k),
                        m, k, c, BM=bm, BK=bk, BC=bc, num_warps=4,
                    )
                else:
                    _norm_proj_bwd_dx_add_kernel[(triton.cdiv(m, bm), triton.cdiv(k, bk))](
                        x2d, g_scaled, proj_bf, coeff, d_streams.view(m, k),
                        m, k, c, BM=bm, BK=bk, BC=bc, num_warps=4,
                    )

        return d_streams, d_proj, d_bias, d_gates, None


def can_use_mhc_fast_triton(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    iterations: int,
) -> bool:
    if not is_cuda_bf16(streams) or streams.ndim != 4:
        return False
    b, t, n, d = streams.shape
    c = 2 * n + n * n
    return (
        n in (2, 4, 8) and 0 < d <= MAX_ROW and d % 4 == 0 and b * t > 0
        and isinstance(iterations, int) and iterations >= 1
        and streams.device.index == torch.cuda.current_device()
        and projection.device == bias.device == gates.device == streams.device
        and projection.shape == (n * d, c) and bias.shape == (c,) and gates.shape == (3,)
        and projection.dtype in (torch.float32, torch.bfloat16)
        and bias.dtype == gates.dtype == torch.float32
        and projection.is_contiguous() and bias.is_contiguous() and gates.is_contiguous()
    )


def can_use_mhc_write_fast_triton(
    residual: torch.Tensor,
    output: torch.Tensor,
    weights: torch.Tensor,
    res: torch.Tensor | None = None,
) -> bool:
    if not is_cuda_bf16(residual) or residual.ndim != 4 or not is_cuda_bf16(output):
        return False
    b, t, n, d = residual.shape
    return (
        n in (2, 4, 8) and d > 0 and d % 4 == 0 and b * t > 0
        and residual.device.index == torch.cuda.current_device()
        and output.device == weights.device == residual.device
        and output.shape == (b, t, d) and weights.shape == (b, t, n)
        and weights.dtype in (torch.float32, torch.bfloat16)
        and (res is None or (
            res.device == residual.device and res.shape == (b, t, n, n)
            and res.dtype in (torch.float32, torch.bfloat16)
        ))
    )


def mhc_read_fast(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return FastMhcRead.apply(streams, projection, bias, gates, iterations)


def mhc_write_fast(
    residual: torch.Tensor,
    output: torch.Tensor,
    weights: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    if inplace:
        return FastHyperWriteInplace.apply(residual, output, weights)
    return FastHyperWrite.apply(residual, output, weights)


@triton.jit
def _mhc_read_pre_fwd_kernel(
    STREAMS, PRE, LAYER_IN,
    M, N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Pre-only mHC read: layer_input = sum_j pre[m, j] * streams[m, j, d] (zero mixed write)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]

    if N == 4:
        s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        p0 = tl.load(PRE + rows * 4 + 0, mask=live, other=0.0).to(tl.float32)[:, None]
        p1 = tl.load(PRE + rows * 4 + 1, mask=live, other=0.0).to(tl.float32)[:, None]
        p2 = tl.load(PRE + rows * 4 + 2, mask=live, other=0.0).to(tl.float32)[:, None]
        p3 = tl.load(PRE + rows * 4 + 3, mask=live, other=0.0).to(tl.float32)[:, None]
        li = p0 * s0 + p1 * s1 + p2 * s2 + p3 * s3
    else:
        li = tl.zeros((ROWS, BD), dtype=tl.float32)
        for j in tl.static_range(N):
            sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            pj = tl.load(PRE + rows * N + j, mask=live, other=0.0).to(tl.float32)[:, None]
            li += pj * sj
    tl.store(LAYER_IN + rows[:, None] * D + cols[None, :], li.to(tl.bfloat16), mask=mask)


def _shared_input4(streams: torch.Tensor) -> bool:
    """A contiguous token matrix expanded across the four input streams."""
    if streams.stride(2) != 0:
        return False
    b, t, n, d = streams.shape
    m = b * t
    # Keep the dense path's aligned reduction layout for the 64x128
    # projection tiles, including tiles near a stream boundary.
    return (
        n == 4 and d % 128 == 0 and m >= 4096 and m % 64 == 0
        and m * n * d < 2**31 and streams.select(2, 0).is_contiguous()
        and streams.data_ptr() % 16 == 0
    )


@triton.jit
def _load_streams4(X, rows, cols, mask, D: tl.constexpr, SHARED_X: tl.constexpr, CACHE: tl.constexpr,
                   POLICY: tl.constexpr, STEP=None, RAW: tl.constexpr = False):
    if SHARED_X:
        x = tl.load(X + rows[:, None] * D + cols[None, :], mask, 0., cache_modifier=CACHE)
        if not RAW:
            x = x.to(tl.float32)
        return x, x, x, x
    else:
        values = ()
        for j in tl.static_range(4):
            stream = j if STEP is None else j * (STEP & 1)
            off = (rows[:, None] * 4 + stream) * D + cols[None, :]
            values += (tl.load(X + off, mask, 0., cache_modifier=CACHE, eviction_policy=POLICY),)
        if RAW:
            return values
        else:
            return values[0].to(tl.float32), values[1].to(tl.float32), values[2].to(tl.float32), values[3].to(tl.float32)


@triton.jit
def _mhc_mix_write_fwd_kernel(
    STREAMS, RES, OUT, POST, Y, ROW_STEP, OUT_FLAGS,
    M, N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    REDUCE: tl.constexpr = False, FEATURE_FIRST: tl.constexpr = False, SHARED_X: tl.constexpr = False,
):
    """Fused F_post_res: Y[m, i, d] = sum_j res[m, i, j] * streams[m, j, d] + post[m, i] * out[m, d]."""
    if FEATURE_FIRST:
        pid_d = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
    else:
        pid_m = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]

    o = tl.load(OUT + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    # _bf prevents a compiler from folding BF16 rounding into an FP32 FMA.
    # The final layer sums rounded per-stream outputs, not the coefficients.
    if REDUCE:
        acc = tl.zeros((ROWS, BD), dtype=tl.float32)
    if N == 4:
        if ROW_STEP is not None and OUT_FLAGS is not None:
            # The paired pre-read tested all four streams for bitwise
            # equality. Load stream zero while the row flag is in flight.
            tl.static_assert(ROWS == 1 and not SHARED_X)
            off = rows[:, None] * (4 * D) + cols[None, :]
            s0 = tl.load(STREAMS + off, mask, 0.).to(tl.float32)
            if tl.load(ROW_STEP + pid_m) == 0:
                s1, s2, s3 = s0, s0, s0
            else:
                s1 = tl.load(STREAMS + off + D, mask, 0.).to(tl.float32)
                s2 = tl.load(STREAMS + off + 2 * D, mask, 0.).to(tl.float32)
                s3 = tl.load(STREAMS + off + 3 * D, mask, 0.).to(tl.float32)
        else:
            step = None
            if ROW_STEP is not None:
                tl.static_assert(ROWS == 1 and not SHARED_X)
                step = tl.load(ROW_STEP + pid_m)
            s0, s1, s2, s3 = _load_streams4(STREAMS, rows, cols, mask, D, SHARED_X, "", "", step)
        for i in tl.static_range(4):
            r0 = _bf(tl.load(RES + (rows * 4 + i) * 4 + 0, mask=live, other=0.0).to(tl.float32))[:, None]
            r1 = _bf(tl.load(RES + (rows * 4 + i) * 4 + 1, mask=live, other=0.0).to(tl.float32))[:, None]
            r2 = _bf(tl.load(RES + (rows * 4 + i) * 4 + 2, mask=live, other=0.0).to(tl.float32))[:, None]
            r3 = _bf(tl.load(RES + (rows * 4 + i) * 4 + 3, mask=live, other=0.0).to(tl.float32))[:, None]
            pi = _bf(tl.load(POST + rows * 4 + i, mask=live, other=0.0).to(tl.float32))[:, None]
            mixed = _bf(r0 * s0 + r1 * s1 + r2 * s2 + r3 * s3)
            yi = _bf(mixed + _bf(pi * o))
            if REDUCE:
                acc += yi
            else:
                y = yi.to(tl.bfloat16)
                tl.store(Y + (rows[:, None] * 4 + i) * D + cols[None, :], y, mask=mask)
                if OUT_FLAGS is not None:
                    # Compare the stored bits, including signed zero. Each
                    # feature tile owns its flag and needs no atomic update.
                    bits = y.to(tl.uint16, bitcast=True)
                    if i == 0:
                        first = bits
                        diff = tl.full((ROWS, BD), 0, tl.uint16)
                    else:
                        diff = diff | (bits ^ first)
        if OUT_FLAGS is not None:
            tl.store(OUT_FLAGS + pid_d * M + rows, tl.max(diff.to(tl.int32), 1) != 0, mask=live)
    else:
        for i in tl.static_range(N):
            pi = _bf(tl.load(POST + rows * N + i, mask=live, other=0.0).to(tl.float32))[:, None]
            mixed = tl.zeros((ROWS, BD), dtype=tl.float32)
            for j in tl.static_range(N):
                sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                rij = _bf(tl.load(RES + (rows * N + i) * N + j, mask=live, other=0.0).to(tl.float32))[:, None]
                mixed += rij * sj
            yi = _bf(_bf(mixed) + _bf(pi * o))
            if REDUCE:
                acc += yi
            else:
                tl.store(Y + (rows[:, None] * N + i) * D + cols[None, :], yi.to(tl.bfloat16), mask=mask)
    if REDUCE:
        tl.store(Y + rows[:, None] * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _mhc_bwd_dstreams_fused_dx_kernel(
    STREAMS, GH, GM, PRE, RES, G_SCALED, PROJ, COEFF, D_STREAMS,
    M, D: tl.constexpr, N: tl.constexpr, C: tl.constexpr,
    BM: tl.constexpr, BD: tl.constexpr, BC: tl.constexpr,
    HAS_H: tl.constexpr, HAS_M: tl.constexpr,
):
    """Fused d_streams = H_res^T @ gm + H_pre * gh + g_scaled @ proj^T - coeff * streams."""
    pid_d = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)

    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_d * BD + tl.arange(0, BD)
    c_idx = tl.arange(0, BC)
    live = rows < M
    d_live = cols < D
    mask = live[:, None] & d_live[None, :]
    g_mask = live[:, None] & (c_idx < C)[None, :]
    p_mask = d_live[:, None] & (c_idx < C)[None, :]

    g_sc = tl.load(G_SCALED + rows[:, None] * C + c_idx[None, :], mask=g_mask, other=0.0)
    coeff = tl.load(COEFF + rows, mask=live, other=0.0)[:, None]
    if HAS_H:
        gh = tl.load(GH + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    for s in tl.static_range(N):
        xs = tl.load(
            STREAMS + (rows[:, None] * N + s) * D + cols[None, :],
            mask=mask, other=0.0, eviction_policy="evict_first",
        ).to(tl.float32)
        mix = -coeff * xs
        if HAS_H:
            ps = tl.load(PRE + rows * N + s, mask=live, other=0.0).to(tl.float32)[:, None]
            mix += ps * gh
        if HAS_M:
            for i in tl.static_range(N):
                gmi = tl.load(GM + (rows[:, None] * N + i) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                ris = tl.load(RES + (rows * N + i) * N + s, mask=live, other=0.0).to(tl.float32)[:, None]
                mix += ris * gmi
        p_s = tl.load(PROJ + (s * D + cols[:, None]) * C + c_idx[None, :], mask=p_mask, other=0.0)
        dx = tl.dot(g_sc, tl.trans(p_s), out_dtype=tl.float32)
        tl.store(D_STREAMS + (rows[:, None] * N + s) * D + cols[None, :], (dx + mix).to(tl.bfloat16), mask=mask)



@triton.jit
def _mhc_bwd_dstreams_dproj_fused_kernel(
    STREAMS, GH, GM, PRE, RES, G_SCALED, PROJ, COEFF, D_STREAMS, D_PROJ,
    M, D: tl.constexpr, C: tl.constexpr,
    BM: tl.constexpr, BD: tl.constexpr, BC: tl.constexpr,
    CHUNK_M: tl.constexpr,
    HAS_H: tl.constexpr, HAS_M: tl.constexpr, NEED_PROJ: tl.constexpr,
):
    """Fused d_streams + d_proj for N=4: eliminates separate streams.T @ g_scaled read (201 MB)."""
    pid_d = tl.program_id(0).to(tl.int64)
    pid_cm = tl.program_id(1).to(tl.int64)
    cols = pid_d * BD + tl.arange(0, BD)
    c_idx = tl.arange(0, BC)
    d_live = cols < D
    p_mask = d_live[:, None] & (c_idx < C)[None, :]

    dp0 = tl.zeros((BD, BC), dtype=tl.float32)
    dp1 = tl.zeros((BD, BC), dtype=tl.float32)
    dp2 = tl.zeros((BD, BC), dtype=tl.float32)
    dp3 = tl.zeros((BD, BC), dtype=tl.float32)

    m_start = pid_cm * (CHUNK_M * BM)
    for cm in range(CHUNK_M):
        rows = m_start + cm * BM + tl.arange(0, BM)
        live = rows < M
        mask = live[:, None] & d_live[None, :]
        g_mask = live[:, None] & (c_idx < C)[None, :]

        g_sc = tl.load(G_SCALED + rows[:, None] * C + c_idx[None, :], mask=g_mask, other=0.0)
        coeff = tl.load(COEFF + rows, mask=live, other=0.0)[:, None]
        if HAS_H:
            gh = tl.load(GH + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)

        for s in tl.static_range(4):
            xs_bf = tl.load(
                STREAMS + (rows[:, None] * 4 + s) * D + cols[None, :],
                mask=mask, other=0.0, eviction_policy="evict_first",
            )
            if NEED_PROJ:
                dp_inc = tl.dot(tl.trans(xs_bf), g_sc, out_dtype=tl.float32)
                if s == 0:
                    dp0 += dp_inc
                elif s == 1:
                    dp1 += dp_inc
                elif s == 2:
                    dp2 += dp_inc
                else:
                    dp3 += dp_inc

            mix = -coeff * xs_bf.to(tl.float32)
            if HAS_H:
                ps = tl.load(PRE + rows * 4 + s, mask=live, other=0.0).to(tl.float32)[:, None]
                mix += ps * gh
            if HAS_M:
                for i in tl.static_range(4):
                    gmi = tl.load(GM + (rows[:, None] * 4 + i) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                    ris = tl.load(RES + (rows * 4 + i) * 4 + s, mask=live, other=0.0).to(tl.float32)[:, None]
                    mix += ris * gmi
            p_s = tl.load(PROJ + (s * D + cols[:, None]) * C + c_idx[None, :], mask=p_mask, other=0.0)
            dx = tl.dot(g_sc, tl.trans(p_s), out_dtype=tl.float32)
            tl.store(D_STREAMS + (rows[:, None] * 4 + s) * D + cols[None, :], (dx + mix).to(tl.bfloat16), mask=mask)

    if NEED_PROJ:
        tl.atomic_add(D_PROJ + (0 * D + cols[:, None]) * C + c_idx[None, :], dp0, mask=p_mask)
        tl.atomic_add(D_PROJ + (1 * D + cols[:, None]) * C + c_idx[None, :], dp1, mask=p_mask)
        tl.atomic_add(D_PROJ + (2 * D + cols[:, None]) * C + c_idx[None, :], dp2, mask=p_mask)
        tl.atomic_add(D_PROJ + (3 * D + cols[:, None]) * C + c_idx[None, :], dp3, mask=p_mask)


class FastMhcReadPre(torch.autograd.Function):
    """Fused mHC read returning (layer_input, streams_passthrough, res, post) without materializing mixed."""

    @staticmethod
    def forward(ctx, streams, projection, bias, gates, iterations):
        if not streams.is_contiguous():
            streams = streams.contiguous()
        b, t, n, d = streams.shape
        m = b * t
        k = n * d
        proj_bf = projection.to(torch.bfloat16)
        raw, rstd = _project_streams(streams.view(m, k), proj_bf, n)

        rows_sk, warps_sk = _SK_FWD_CONFIG[n]
        pre = torch.empty((b, t, n), device=streams.device, dtype=torch.float32)
        post = torch.empty((b, t, n), device=streams.device, dtype=torch.float32)
        res = torch.empty((b, t, n, n), device=streams.device, dtype=torch.float32)
        _fast_mhc_gating_sk_fwd[(triton.cdiv(m, rows_sk),)](
            raw, rstd, bias, gates, pre, post, res,
            m, iterations, N=n, ROWS=rows_sk, num_warps=warps_sk,
        )

        layer_input = torch.empty((b, t, d), device=streams.device, dtype=torch.bfloat16)
        if d >= 512:
            rows_rm, bd_rm, warps_rm = 2, 512, 8
        else:
            rows_rm, bd_rm, warps_rm = 4, (256 if d >= 256 else 128), 4
        _mhc_read_pre_fwd_kernel[(triton.cdiv(m, rows_rm), triton.cdiv(d, bd_rm))](
            streams, pre, layer_input,
            m, N=n, D=d, ROWS=rows_rm, BD=bd_rm, num_warps=warps_rm,
        )

        ctx.n = n
        ctx.iterations = iterations
        ctx.proj_dtype = projection.dtype
        ctx.save_for_backward(streams, proj_bf, bias, gates, rstd, raw, pre, post, res)
        ctx.set_materialize_grads(False)
        return layer_input, streams.view_as(streams), res, post

    @staticmethod
    def backward(ctx, g_h, g_mix_out, g_res, g_post):
        # g_mix_out is `g = dL/d(next_streams)` passed directly from FastMhcMixWrite.backward!
        streams, proj_bf, bias, gates, rstd, raw, pre, post, res = ctx.saved_tensors
        b, t, n, d = streams.shape
        m = b * t
        k = n * d
        c = proj_bf.shape[1]
        x2d = streams.view(m, k)
        has_h = g_h is not None
        has_m = g_mix_out is not None
        has_post = g_post is not None
        gh_c = g_h.contiguous() if has_h else streams
        gm_c = (g_mix_out if g_mix_out.is_contiguous() else g_mix_out.contiguous()) if has_m else streams

        need_s, need_proj, need_bias, need_gates, _ = ctx.needs_input_grad
        need_sk_bwd = need_s or need_proj or need_bias or need_gates
        d_streams = None
        d_proj = d_bias = d_gates = None

        if need_sk_bwd and (has_h or has_m):
            if n in (2, 4):
                d_pre = torch.empty((b, t, n), device=streams.device, dtype=torch.float32) if has_h else pre
                d_res = torch.empty((b, t, n, n), device=streams.device, dtype=torch.float32) if has_m else res
                bd = 256 if d >= 256 else 128
                _mhc_read_mix_bwd_dpre_dres_kernel[(triton.cdiv(m, 4),)](
                    streams, gh_c, gm_c, d_pre, d_res,
                    m, N=n, D=d, ROWS=4, BD=bd, HAS_H=has_h, HAS_M=has_m, num_warps=4,
                )
            else:
                s_2d = streams.view(m, n, d)
                d_pre = torch.bmm(gh_c.view(m, 1, d), s_2d.transpose(1, 2)).view(b, t, n).float() if has_h else pre
                d_res = torch.bmm(gm_c.view(m, n, d), s_2d.transpose(1, 2)).view(b, t, n, n).float() if has_m else res
        else:
            d_pre, d_res = pre, res

        # A reference write or direct use of H_res already differentiated
        # the matmul. Only the private paired-write edge carries unmixed g.
        has_res = has_m or g_res is not None
        if g_res is not None:
            d_res = d_res + g_res if has_m else g_res.contiguous()
        if need_sk_bwd and (has_h or has_res or has_post):
            g_scaled = torch.empty((m, c), device=streams.device, dtype=torch.bfloat16)
            coeff = torch.empty(m, device=streams.device, dtype=torch.float32) if need_s else rstd
            if need_bias and need_gates and bias.dtype == gates.dtype:
                d_bg = torch.zeros(c + 3, device=streams.device, dtype=bias.dtype)
                d_bias_buf, d_gates_buf = d_bg[:c], d_bg[c:]
            else:
                d_bias_buf = torch.zeros_like(bias) if need_bias else bias
                d_gates_buf = torch.zeros_like(gates) if need_gates else gates
            sk_scratch = _get_sk_scratch(res, ctx.iterations) if has_res else None
            rows_l1, warps_l1 = _SK_BWD_CONFIG[n]
            _fast_mhc_gating_sk_bwd_l1[(triton.cdiv(m, rows_l1),)](
                raw, rstd, bias, gates, pre, post, res,
                d_pre, g_post.contiguous() if has_post else post, d_res,
                g_scaled, coeff, d_bias_buf, d_gates_buf, sk_scratch,
                m, ctx.iterations, 1.0 / k, N=n, ROWS=rows_l1,
                HAS_PRE=has_h, HAS_POST=has_post, HAS_RES=has_res,
                NEED_BIAS=need_bias, NEED_GATES=need_gates, NEED_COEFF=need_s,
                num_warps=warps_l1,
            )
            if need_bias:
                d_bias = d_bias_buf
            if need_gates:
                d_gates = d_gates_buf

            if need_s and need_proj and (has_h or has_m) and n == 4 and m >= 256:
                bc = max(16, triton.next_power_of_2(c))
                bm, bd, chunk_m = 64, 64, (24 if m >= 4096 else 4)
                d_streams = torch.empty_like(streams)
                d_proj_f32 = torch.zeros((k, c), device=streams.device, dtype=torch.float32)
                _mhc_bwd_dstreams_dproj_fused_kernel[(triton.cdiv(d, bd), triton.cdiv(m, bm * chunk_m))](
                    streams, gh_c, gm_c, pre, res, g_scaled, proj_bf, coeff, d_streams, d_proj_f32,
                    m, D=d, C=c, BM=bm, BD=bd, BC=bc, CHUNK_M=chunk_m,
                    HAS_H=has_h, HAS_M=has_m, NEED_PROJ=True, num_warps=4, num_stages=2,
                )
                d_proj = d_proj_f32 if ctx.proj_dtype == torch.float32 else d_proj_f32.to(ctx.proj_dtype)
            else:
                if need_proj:
                    d_proj = (x2d.T @ g_scaled).to(ctx.proj_dtype)
                if need_s:
                    bc = max(16, triton.next_power_of_2(c))
                    d_streams = torch.empty_like(streams)
                    if (has_h or has_m) and n <= 4 and m >= 64:
                        bm, bd = 64, 64
                        _mhc_bwd_dstreams_fused_dx_kernel[(triton.cdiv(d, bd), triton.cdiv(m, bm))](
                            streams, gh_c, gm_c, pre, res, g_scaled, proj_bf, coeff, d_streams,
                            m, D=d, N=n, C=c, BM=bm, BD=bd, BC=bc,
                            HAS_H=has_h, HAS_M=has_m, num_warps=8, num_stages=1,
                        )
                    else:
                        if has_h or has_m:
                            if d >= 512:
                                rows_rm, bd_rm, warps_rm = 2, 512, 8
                            else:
                                rows_rm, bd_rm, warps_rm = 4, (256 if d >= 256 else 128), 4
                            _mhc_read_mix_bwd_dstreams_kernel[(triton.cdiv(m, rows_rm), triton.cdiv(d, bd_rm))](
                                gh_c, gm_c, pre, res, d_streams,
                                m, N=n, D=d, ROWS=rows_rm, BD=bd_rm, HAS_H=has_h, HAS_M=has_m, num_warps=warps_rm,
                            )
                            _norm_proj_bwd_dx_add_kernel[(triton.cdiv(m, 64), triton.cdiv(k, 128))](
                                x2d, g_scaled, proj_bf, coeff, d_streams.view(m, k),
                                m, k, c, BM=64, BK=128, BC=bc, num_warps=4,
                            )
                        else:
                            _norm_proj_bwd_dx_kernel[(triton.cdiv(m, 64), triton.cdiv(k, 128))](
                                x2d, g_scaled, proj_bf, coeff, d_streams.view(m, k),
                                m, k, c, BM=64, BK=128, BC=bc, num_warps=4,
                            )

        return d_streams, d_proj, d_bias, d_gates, None


class FastMhcMixWrite(torch.autograd.Function):
    """Fused F_post_res write: next_streams = H_res @ streams + H_post * out."""

    @staticmethod
    def forward(ctx, streams_pass, res, output, post, row_step=None):
        shared_x = _shared_input4(streams_pass)
        streams_c = streams_pass if shared_x else streams_pass.contiguous()
        res_c = res if res.is_contiguous() else res.contiguous()
        output_c = output if output.is_contiguous() else output.contiguous()
        post_c = post if post.is_contiguous() else post.contiguous()
        b, t, n, d = streams_c.shape
        m = b * t
        from . import _mix4, _predict

        ctx.bf16_path = _predict.supported(streams_c)
        if ctx.bf16_path:
            ctx.w_dtype = post_c.dtype
            ctx.save_for_backward(output_c, post_c)
            return _mix4.mix_write(streams_c.contiguous(), output_c, post_c, res_c)[0]

        y = torch.empty_like(streams_c, memory_format=torch.contiguous_format)
        if n == 4 and d >= 512:
            rows_w, bd_w, warps_w = 1, 512, 2
        elif d >= 512:
            rows_w, bd_w, warps_w = 2, 512, 8
        else:
            rows_w, bd_w, warps_w = 4, (256 if d >= 256 else 128), 4
        # Finish adjacent feature tiles of the same row together. Keep
        # large token grids on axis 0 to respect the CUDA grid.y limit.
        grid = (triton.cdiv(m, rows_w), triton.cdiv(d, bd_w))
        feature_first = n == 4 and grid[0] <= 65535
        flags = None
        if (
            n == 4 and 1024 <= d <= 4096 and d % 512 == 0 and m >= 4096
            and m % 64 == 0 and m * n * d < 2**31 and y.dtype == torch.bfloat16
            and not y.is_inference() and any(ctx.needs_input_grad)
            and _hopper(y.get_device())
            and not torch.cuda.is_current_stream_capturing()
        ):
            # Keep the output equality reduction inside the warp that
            # owns the 512-feature tile when input flags are available.
            if row_step is not None:
                warps_w = 1
            flags = y.new_empty((grid[1], m), dtype=torch.int32)
            stream = triton.runtime.driver.active.get_current_stream(y.get_device())
            ctx.output_tiles = (flags, y._version, y.data_ptr(), stream)
        _launch_mhc(
            _mhc_mix_write_fwd_kernel, grid[::-1] if feature_first else grid,
            streams_c, res_c, output_c, post_c, y, row_step, flags, m,
            N=n, D=d, ROWS=rows_w, BD=bd_w, REDUCE=False, FEATURE_FIRST=feature_first,
            SHARED_X=shared_x, num_warps=warps_w,
        )
        ctx.w_dtype = post_c.dtype
        ctx.save_for_backward(output_c, post_c)
        return y

    @staticmethod
    def backward(ctx, g):
        output, weights, g = _unpack_dense(ctx, g)
        if not g.is_contiguous():
            g = g.contiguous()
        b, t, n, d = g.shape
        m = b * t
        need_s, _need_res, need_out, need_w = ctx.needs_input_grad[:4]
        d_out = torch.empty_like(output) if need_out else output
        if need_w:
            d_w = (
                torch.empty((b, t, n), device=g.device, dtype=torch.float32)
                if n == 4
                else torch.zeros((b, t, n), device=g.device, dtype=torch.float32)
            )
        else:
            d_w = weights
        if ctx.bf16_path and (need_out or need_w):
            from .fused import _write4_bwd

            _write4_bwd[(m,)](
                g, output, weights, d_out if need_out else None, d_w if need_w else None, D=d, num_warps=1,
            )
        elif need_out or need_w:
            if n == 4 and d >= 512:
                # Reduce all four post weights within the warp that owns this token.
                rows_wb, bd_wb, warps_wb = 1, 256, 1
            elif d >= 512:
                rows_wb, bd_wb, warps_wb = 2, 512, 4
            else:
                rows_wb, bd_wb, warps_wb = 4, (256 if d >= 256 else 128), 4
            reverse = n == 4 and d >= 512 and m >= 256
            if reverse:
                bm, _, chunk_m, chunks = _mhc_projection_tiles(m, n * d)
                grid = (chunks, bm * chunk_m)
            else:
                grid = (triton.cdiv(m, rows_wb), 1)
            _launch_mhc(
                _fast_hc_write_bwd_kernel, grid,
                g, output, weights, d_out, d_w, m,
                N=n, D=d, ROWS=rows_wb, BD=bd_wb, NEED_OUT=need_out, NEED_W=need_w,
                REVERSE=reverse, num_warps=warps_wb,
            )
        if need_w and ctx.w_dtype != torch.float32:
            d_w = d_w.to(ctx.w_dtype)
        # Pass `g` directly back to FastMhcReadPre.backward via `streams_pass` slot!
        grads = (g if need_s else None, None, d_out if need_out else None, d_w if need_w else None, None)
        return grads[:len(ctx.needs_input_grad)]


class _DeferredState(tuple):
    """Public (streams, H_res) plus a private edge for fused read/write backward.

    Passing the public tuple to an ordinary PyTorch op must give normal
    derivatives for both terms. Only paired fast writes can defer the matmul
    derivative to the read kernel via the private streams alias.
    """

    def __new__(cls, streams, res, alias, row_step=None):
        state = super().__new__(cls, (streams, res))
        state._alias = alias
        # The two public state tensors keep their ordinary dense layouts.
        state._row_step = row_step
        state._version = alias._version if row_step is not None else None
        state._captured_read = row_step is not None and torch.cuda.is_current_stream_capturing()
        return state


def mhc_read_pre_fast(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    iterations: int,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    layer_input, streams_pass, res, post = FastMhcReadPre.apply(streams, projection, bias, gates, iterations)
    return layer_input, _DeferredState(streams, res, streams_pass), post


def mhc_mix_write_fast(
    state: tuple[torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    post: torch.Tensor,
) -> torch.Tensor:
    streams, res = state
    if isinstance(state, _DeferredState):
        # Reuse the read's equality test only while the input is unchanged.
        step = state._row_step
        # A capture of just the write may replay with a new input and a
        # stale flag from an eager read. Use ordinary loads in that case.
        if step is not None and (
            state._version != state._alias._version
            or (not state._captured_read and torch.cuda.is_current_stream_capturing())
        ):
            step = None
        return FastMhcMixWrite.apply(state._alias, res, output, post, step)
    # A plain tuple has no paired read. Differentiate the mixing normally.
    mixed = torch.einsum("btij,btjd->btid", res.to(streams.dtype), streams)
    return mhc_write_fast(mixed, output, post)


@triton.jit
def _mhc_read_pre_norm_fwd_kernel(
    STREAMS, PRE, NORM_OUT, RSTD_OUT, ROW_STEP, IN_FLAGS,
    M, EPS, N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr, SHARED_X: tl.constexpr = False,
):
    """Fused pre-read + RMSNorm: norm_out = rms_norm(sum_j pre_j * streams_j) in 1 pass over streams."""
    pid_m = tl.program_id(0).to(tl.int64)
    if N == 4 and BD >= 4096:
        # Visit the wide rows most recently accessed by the projection first.
        pid_m = tl.num_programs(0) - 1 - pid_m
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]

    if N == 4:
        # Demote prefetched stream lines after their last use so the
        # sublayer's first linear projection can reuse the normalized row.
        policy: tl.constexpr = "evict_first" if 1024 <= BD and BD <= 2048 else ""
        p0 = _bf(tl.load(PRE + rows * 4 + 0, mask=live, other=0.0).to(tl.float32))[:, None]
        p1 = _bf(tl.load(PRE + rows * 4 + 1, mask=live, other=0.0).to(tl.float32))[:, None]
        p2 = _bf(tl.load(PRE + rows * 4 + 2, mask=live, other=0.0).to(tl.float32))[:, None]
        p3 = _bf(tl.load(PRE + rows * 4 + 3, mask=live, other=0.0).to(tl.float32))[:, None]
        if IN_FLAGS is not None:
            # A paired write has compared the four stored BF16 rows.
            # Hoist stream zero so its fetch can overlap the flag loads.
            step = _row_step(IN_FLAGS, pid_m, M, D)
            if ROW_STEP is not None:
                tl.store(ROW_STEP + pid_m, step)
            base = STREAMS + rows[:, None] * (4 * D) + cols[None, :]
            s0 = tl.load(base, mask, 0., eviction_policy=policy).to(tl.float32)
            if step == 0:
                # Keep four separate terms in the original reduction order.
                h = p0 * s0 + p1 * s0 + p2 * s0 + p3 * s0
            else:
                s1 = tl.load(base + D, mask, 0., eviction_policy=policy).to(tl.float32)
                s2 = tl.load(base + 2 * D, mask, 0., eviction_policy=policy).to(tl.float32)
                s3 = tl.load(base + 3 * D, mask, 0., eviction_policy=policy).to(tl.float32)
                h = p0 * s0 + p1 * s1 + p2 * s2 + p3 * s3
        else:
            s0, s1, s2, s3 = _load_streams4(STREAMS, rows, cols, mask, D, SHARED_X, "", policy, RAW=True)
            if ROW_STEP is not None:
                # All four streams are already in registers. If their bits
                # match across the whole row, later loads can share stream 0.
                tl.static_assert(ROWS == 1 and not SHARED_X)
                a = s0.to(tl.uint16, bitcast=True)
                diff = (a ^ s1.to(tl.uint16, bitcast=True)) | (a ^ s2.to(tl.uint16, bitcast=True))
                diff = diff | (a ^ s3.to(tl.uint16, bitcast=True))
                step = tl.max(diff, 1) != 0
                tl.store(ROW_STEP + rows, step.to(tl.int32), mask=live)
            s0, s1 = s0.to(tl.float32), s1.to(tl.float32)
            s2, s3 = s2.to(tl.float32), s3.to(tl.float32)
            h = p0 * s0 + p1 * s1 + p2 * s2 + p3 * s3
    else:
        h = tl.zeros((ROWS, BD), dtype=tl.float32)
        for j in tl.static_range(N):
            sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            pj = _bf(tl.load(PRE + rows * N + j, mask=live, other=0.0).to(tl.float32))[:, None]
            h += pj * sj

    # The reference contracts BF16 pre and streams, then normalizes its
    # BF16 result in FP32. Keep both rounding points inside the kernel.
    h = _bf(h)
    rstd = tl.rsqrt(tl.sum(h * h, axis=1) * (1.0 / D) + EPS)
    tl.store(RSTD_OUT + rows, rstd, mask=live)
    tl.store(NORM_OUT + rows[:, None] * D + cols[None, :], (h * rstd[:, None]).to(tl.bfloat16), mask=mask)


@triton.jit
def _mhc_rmsnorm_bwd_from_norm_kernel(
    GNORM, NORM_H, RSTD_H, GH_OUT,
    M, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fast RMSNorm backward using saved norm_h and rstd_h: gh = rstd_h * (gn - nh * mean(gn * nh))."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]
    gn = tl.load(GNORM + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    nh = tl.load(NORM_H + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(RSTD_H + rows, mask=live, other=0.0)[:, None]
    dot = tl.sum(gn * nh, axis=1, keep_dims=True) * (1.0 / D)
    gh = rstd * (gn - nh * dot)
    tl.store(GH_OUT + rows[:, None] * D + cols[None, :], gh.to(tl.bfloat16), mask=mask)


def _read_bf16(ctx, streams, projection, bias, gates, iterations):
    """Keep the BF16 operand boundaries while fusing the pre-read and RMS."""
    from . import _predict

    b, t, n, d = streams.shape
    m = b * t
    ctx.expanded = streams.stride(2) == 0
    # Some callers make a contiguous copy of the initial broadcast. A paired
    # write, even if all its values coincide at initialization, is always dense.
    producer = streams.grad_fn
    ctx.check_broadcast = not ctx.expanded and producer is not None and not isinstance(
        producer, FastMhcMixWrite._backward_cls,
    )
    s = streams.contiguous().resolve_neg()
    (pre, post, res), saved = _predict.predict(ctx, s, projection, bias, gates, iterations)
    h = s.new_empty((b, t, d))
    norm = torch.empty_like(h)
    scale = s.new_empty(m, dtype=torch.float32)
    _read_prenorm[(m,)](s, pre, h, norm, scale, _F32_EPS, n, d, 32 if d <= 128 else 128, False, num_warps=4)
    ctx.save_for_backward(s, h, scale, *saved)
    ctx.set_materialize_grads(False)
    return norm, s.view_as(s), res, post


def _read_bf16_backward(ctx, g_norm, gm, g_res, g_post):
    from flash_residuals.ops.common._thin_mm import thin_mm
    from . import _predict
    from .fused import _mix4_backward

    s, h, scale, *saved, g_norm, gm, g_res, g_post = _unpack_dense(ctx, g_norm, gm, g_res, g_post)
    pre, _, res = saved[-3:]
    b, t, n, d = s.shape
    m = b * t
    x = s.view(m, n, d)
    gh = _predict._norm_grad(h, g_norm.contiguous(), scale).view(m, 1, d) if g_norm is not None else None
    if gm is not None:
        gm = gm.reshape(m, n, d)
    if gh is not None and gm is not None and m % 4 == 0 and d % 512 == 0:
        skip, dpre, dr = _mix4_backward(
            gm.contiguous(), gh, x, res.bfloat16(), pre.bfloat16(), False, pre.dtype, res.dtype,
        )
    else:
        # Public callers may differentiate just one output or pass a short tail.
        dpre = dr = skip = None
        if gm is not None:
            skip = thin_mm(res.bfloat16().view(m, n, n).transpose(1, 2), gm)
            dr = thin_mm(gm, x.transpose(1, 2)).view_as(res).float()
        if gh is not None:
            dh = thin_mm(pre.bfloat16().view(m, n, 1), gh)
            skip = dh if skip is None else skip + dh
            if not ctx.expanded:
                dpre = thin_mm(gh, x.transpose(1, 2)).view_as(pre).float()
    if gh is not None and (ctx.expanded or ctx.check_broadcast):
        # Preserve the zero-stride GEMV order without a host synchronization.
        shared = x[:, :1, :].expand_as(x)
        broadcast_grad = thin_mm(gh, shared.transpose(1, 2)).view_as(pre).float()
        dpre = broadcast_grad if ctx.expanded else torch.where((x == shared).all(), broadcast_grad, dpre)
    if g_res is not None:
        dr = g_res if dr is None else dr + g_res
    if skip is not None:
        skip = skip.view_as(s)
    return _predict.predict_grad(ctx, s, saved, (dpre, g_post, dr), skip, stable_projection=False)


class FastMhcReadPreNorm(torch.autograd.Function):
    """Fused mHC pre-read + RMSNorm(layer_input): eliminates sublayer input _rms_fwd!"""

    @staticmethod
    def forward(ctx, streams, projection, bias, gates, iterations, share_rows=False):
        from . import _predict

        ctx.bf16_path = _predict.supported(streams) and hasattr(torch.ops.aten, "_fused_rms_norm")
        if ctx.bf16_path:
            outputs = _read_bf16(ctx, streams, projection, bias, gates, iterations)
            return (*outputs, None) if share_rows else outputs
        shared_x = _shared_input4(streams)
        if not shared_x:
            streams = streams.contiguous()
        b, t, n, d = streams.shape
        m = b * t
        k = n * d
        x2d = streams.select(2, 0).view(m, d) if shared_x else streams.view(m, k)
        # Accept metadata only from the unchanged output of the paired
        # producer on the same eager stream. Views, copies, mutation and
        # graph captures retain the self-contained dense read.
        flags = None
        producer = streams.grad_fn
        if isinstance(producer, FastMhcMixWrite._backward_cls):
            tiles = getattr(producer, "output_tiles", None)
            if tiles is not None:
                bits, version, address, stream = tiles
                if (
                    streams._version == version and streams.data_ptr() == address
                    and stream == triton.runtime.driver.active.get_current_stream(streams.get_device())
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    flags = bits
        raw, rstd = _project_streams(
            x2d, projection, n, shared_x=shared_x, prefetch=True, flags=flags,
        )

        rows_sk, warps_sk = _SK_FWD_CONFIG[n]
        pre = streams.new_empty((b, t, n), dtype=torch.float32)
        post = streams.new_empty((b, t, n), dtype=torch.float32)
        res = streams.new_empty((b, t, n, n), dtype=torch.float32)
        _launch_mhc(
            _fast_mhc_gating_sk_fwd, (triton.cdiv(m, rows_sk), 1),
            raw, rstd, bias, gates, pre, post, res, m, iterations,
            N=n, ROWS=rows_sk, num_warps=warps_sk,
        )

        norm_h = streams.new_empty((b, t, d), dtype=torch.bfloat16)
        rstd_h = streams.new_empty(m, dtype=torch.float32)
        # A single warp in K1 and a single-token write CTA can use
        # the same per-row stride for aligned, wide four-stream inputs.
        row_step = None
        if (
            share_rows and n == 4 and not shared_x and streams.dtype == torch.bfloat16
            and 1024 <= d <= 4096 and d % 128 == 0 and m >= 4096 and m % 64 == 0
            and m * k < 2**31 and not streams.is_inference() and not torch.is_inference_mode_enabled()
        ):
            row_step = streams.new_empty(m, dtype=torch.int32)
        bd_norm = triton.next_power_of_2(d)
        rows_rn = 1 if bd_norm >= 1024 else 4
        warps_rn = 8 if bd_norm >= 1024 else 4
        _launch_mhc(
            _mhc_read_pre_norm_fwd_kernel, (triton.cdiv(m, rows_rn), 1),
            streams, pre, norm_h, rstd_h, row_step, flags, m, _F32_EPS,
            N=n, D=d, ROWS=rows_rn, BD=bd_norm, SHARED_X=shared_x, num_warps=warps_rn,
        )

        ctx.n = n
        ctx.iterations = iterations
        ctx.proj_dtype = projection.dtype
        ctx.save_for_backward(streams, projection, bias, gates, rstd, raw, pre, post, res, norm_h, rstd_h, row_step)
        ctx.set_materialize_grads(False)
        outputs = (norm_h, streams.view_as(streams), res, post)
        return (*outputs, row_step) if share_rows else outputs

    @staticmethod
    def backward(ctx, g_norm, g_mix_out, g_res, g_post, _g_step=None):
        if ctx.bf16_path:
            grads = _read_bf16_backward(ctx, g_norm, g_mix_out, g_res, g_post)
            return (*grads, None, None)[:len(ctx.needs_input_grad)]
        streams, projection, bias, gates, rstd, raw, pre, post, res, norm_h, rstd_h, row_step = ctx.saved_tensors
        b, t, n, d = streams.shape
        m = b * t
        k = n * d
        c = projection.shape[1]
        has_h = g_norm is not None
        has_m = g_mix_out is not None
        has_post = g_post is not None

        need_s, need_proj, need_bias, need_gates, _ = ctx.needs_input_grad[:5]
        need_sk_bwd = need_s or need_proj or need_bias or need_gates
        d_streams = None
        d_proj = d_bias = d_gates = None

        used_k1 = need_s and need_proj and (has_h or has_m) and n == 4 and m >= 256
        # Preserve the compact input for K1/K3. Other backward kernels
        # operate on dense rows when only a subset of gradients is needed.
        shared_x = used_k1 and _shared_input4(streams)
        if not shared_x:
            streams = streams.contiguous()
        x2d = streams.select(2, 0).view(m, d) if shared_x else streams.view(m, k)
        # The final sum has just one upstream vector per token. Keep that
        # compact representation unless autograd merged other consumers.
        shared_gm = used_k1 and has_m and g_mix_out.stride(2) == 0
        if shared_gm:
            gm_c = g_mix_out[:, :, 0, :].contiguous()
        else:
            gm_c = g_mix_out.contiguous() if has_m else streams
        chunks = None
        if used_k1:
            bm, bk, chunk_m, chunks = _mhc_projection_tiles(m, k)
            gn_c = (g_norm if g_norm.is_contiguous() else g_norm.contiguous()) if has_h else norm_h
            d_streams = torch.empty_like(streams, memory_format=torch.contiguous_format)
            d_pre = streams.new_empty((b, t, n), dtype=torch.float32) if has_h else pre
            d_res = streams.new_empty((b, t, n, n), dtype=torch.float32) if has_m else res
            bd = 256 if d >= 256 else 128
            full_tiles = m % bm == 0 and k % bk == 0
            prefetch = (
                full_tiles and not shared_x and chunk_m >= 16 and m >= 4096
                and _hopper(streams.get_device())
            )
            # Pack one bit per token into 64 words per chunk for K3.
            tile_flags = None
            if prefetch and row_step is not None:
                tile_flags = row_step.new_empty((chunks, 65), dtype=torch.int64)
            grid = (chunks, bm * chunk_m + int(tile_flags is not None))
            _launch_mhc(
                _mhc_bwd_k1_rmsnorm_dpre_dres_dstreams_mix, grid,
                streams, gn_c, norm_h, rstd_h, gm_c, pre, res, d_streams, d_pre, d_res, row_step, tile_flags, m,
                D=d, ROWS=1, BD=bd, HAS_H=has_h, HAS_M=has_m, SHARED_GM=shared_gm,
                SHARED_X=shared_x, num_warps=1,
                **({"maxnreg": 128} if row_step is not None else {}),
            )
            gh_c = streams
        elif need_sk_bwd and (has_h or has_m) and n == 4 and has_h:
            gn_c = g_norm.contiguous()
            gh_c = torch.empty_like(norm_h)
            d_pre = streams.new_empty((b, t, n), dtype=torch.float32)
            d_res = streams.new_empty((b, t, n, n), dtype=torch.float32) if has_m else res
            bd = 256 if d >= 256 else 128
            _mhc_rmsnorm_bwd_dpre_dres_kernel[(triton.cdiv(m, 4),)](
                streams, gn_c, norm_h, rstd_h, gm_c, gh_c, d_pre, d_res,
                m, D=d, ROWS=4, BD=bd, HAS_H=True, HAS_M=has_m, num_warps=4,
            )
        else:
            if has_h:
                gn_c = g_norm.contiguous()
                gh_c = torch.empty_like(norm_h)
                bd_norm = triton.next_power_of_2(d)
                rows_rn = 1 if bd_norm >= 1024 else 4
                warps_rn = 8 if bd_norm >= 1024 else 4
                _mhc_rmsnorm_bwd_from_norm_kernel[(triton.cdiv(m, rows_rn),)](
                    gn_c, norm_h, rstd_h, gh_c, m, D=d, ROWS=rows_rn, BD=bd_norm, num_warps=warps_rn,
                )
            else:
                gh_c = streams
            if need_sk_bwd and (has_h or has_m):
                if n in (2, 4):
                    d_pre = streams.new_empty((b, t, n), dtype=torch.float32) if has_h else pre
                    d_res = streams.new_empty((b, t, n, n), dtype=torch.float32) if has_m else res
                    bd = 256 if d >= 256 else 128
                    _mhc_read_mix_bwd_dpre_dres_kernel[(triton.cdiv(m, 4),)](
                        streams, gh_c, gm_c, d_pre, d_res,
                        m, N=n, D=d, ROWS=4, BD=bd, HAS_H=has_h, HAS_M=has_m, num_warps=4,
                    )
                else:
                    s_2d = streams.view(m, n, d)
                    d_pre = torch.bmm(gh_c.view(m, 1, d), s_2d.transpose(1, 2)).view(b, t, n).float() if has_h else pre
                    d_res = torch.bmm(gm_c.view(m, n, d), s_2d.transpose(1, 2)).view(b, t, n, n).float() if has_m else res
            else:
                d_pre, d_res = pre, res

        # A reference write or direct use of H_res already differentiated
        # the matmul. Only the private paired-write edge carries unmixed g.
        has_res = has_m or g_res is not None
        if g_res is not None:
            d_res = d_res + g_res if has_m else g_res.contiguous()
        if need_sk_bwd and (has_h or has_res or has_post):
            # Only the paired 4-stream K1/K3 path consumes padded rows.
            g_scaled = streams.new_empty((m, 32 if used_k1 else c), dtype=torch.bfloat16)
            coeff = streams.new_empty(m, dtype=torch.float32) if need_s else rstd
            # Reduce fixed FP32 partials for every launch. Neither the scheduling
            # order nor the global deterministic setting should affect gradients.
            rows_l1, warps_l1 = _SK_BWD_CONFIG[n]
            blocks = triton.cdiv(m, rows_l1)
            d_bias_buf = bias.new_empty((blocks, c)) if need_bias else bias
            d_gates_buf = gates.new_empty((blocks, 3)) if need_gates else gates
            sk_scratch = _get_sk_scratch(res, ctx.iterations) if has_res else None
            gp_c = (g_post if g_post.is_contiguous() else g_post.contiguous()) if has_post else post
            # A long 4x4 recurrence uses about 192 registers per lane, so
            # only eight one-warp CTAs fit per SM on Hopper. On larger
            # grids replay six steps to fit sixteen CTAs without spilling.
            replay = 0
            if used_k1 and has_res and 19 <= ctx.iterations <= 20:
                device = torch.cuda.get_device_properties(streams.device)
                if device.major == 9 and blocks > 8 * device.multi_processor_count:
                    replay = 6
            _launch_mhc(
                _fast_mhc_gating_sk_bwd_l1, (blocks, 1),
                raw, rstd, bias, gates, pre, post, res, d_pre, gp_c, d_res, g_scaled, coeff, d_bias_buf,
                d_gates_buf, sk_scratch, m, ctx.iterations, 1.0 / k,
                N=n, ROWS=rows_l1, HAS_PRE=has_h, HAS_POST=has_post, HAS_RES=has_res, NEED_BIAS=need_bias,
                NEED_GATES=need_gates, NEED_COEFF=need_s, PARTIALS=True, PAD_SCALED=used_k1, num_warps=warps_l1,
                REPLAY=replay, **({"maxnreg": 128} if replay else {}),
            )
            if used_k1:
                bc = max(16, triton.next_power_of_2(c))
                d_proj_f32 = streams.new_empty((chunks, k, c), dtype=torch.float32)
                _launch_mhc(
                    _mhc_bwd_k3_dx_add_dproj_kernel, (triton.cdiv(k, bk), chunks),
                    x2d, g_scaled, projection, coeff, d_streams.view(m, k), d_proj_f32,
                    m, k, c, bm, bk, bc, chunk_m, tile_flags,
                    PARTIALS=True, PAD_SCALED=True, FULL=full_tiles, SHARED_X=shared_x,
                    TRIM=full_tiles and m < chunks * bm * chunk_m, PREFETCH=prefetch,
                    num_warps=4, num_stages=3,
                )
            else:
                proj_bf = projection.to(torch.bfloat16)
                if need_proj:
                    d_proj = (x2d.T @ g_scaled).to(ctx.proj_dtype)
                if need_s:
                    bc = max(16, triton.next_power_of_2(c))
                    d_streams = torch.empty_like(streams)
                    if (has_h or has_m) and n <= 4 and m >= 64:
                        bm, bd = 64, 64
                        _mhc_bwd_dstreams_fused_dx_kernel[(triton.cdiv(d, bd), triton.cdiv(m, bm))](
                            streams, gh_c, gm_c, pre, res, g_scaled, proj_bf, coeff, d_streams,
                            m, D=d, N=n, C=c, BM=bm, BD=bd, BC=bc,
                            HAS_H=has_h, HAS_M=has_m, num_warps=8, num_stages=1,
                        )
                    else:
                        if has_h or has_m:
                            if d >= 512:
                                rows_rm, bd_rm, warps_rm = 2, 512, 8
                            else:
                                rows_rm, bd_rm, warps_rm = 4, (256 if d >= 256 else 128), 4
                            _mhc_read_mix_bwd_dstreams_kernel[(triton.cdiv(m, rows_rm), triton.cdiv(d, bd_rm))](
                                gh_c, gm_c, pre, res, d_streams,
                                m, N=n, D=d, ROWS=rows_rm, BD=bd_rm, HAS_H=has_h, HAS_M=has_m, num_warps=warps_rm,
                            )
                            _norm_proj_bwd_dx_add_kernel[(triton.cdiv(m, 64), triton.cdiv(k, 128))](
                                x2d, g_scaled, proj_bf, coeff, d_streams.view(m, k),
                                m, k, c, BM=64, BK=128, BC=bc, num_warps=4,
                            )
                        else:
                            _norm_proj_bwd_dx_kernel[(triton.cdiv(m, 64), triton.cdiv(k, 128))](
                                x2d, g_scaled, proj_bf, coeff, d_streams.view(m, k),
                                m, k, c, BM=64, BK=128, BC=bc, num_warps=4,
                            )

            if chunks is not None and chunks <= 16 and blocks <= 4096 and need_bias and need_gates:
                d_proj = torch.empty_like(projection)
                d_bias = torch.empty_like(bias)
                d_gates = torch.empty_like(gates)
                tile = 512
                _launch_mhc(
                    _reduce_mhc_grads, (triton.cdiv(k * c, tile) + c + 3,),
                    d_proj_f32, d_bias_buf, d_gates_buf, d_proj, d_bias, d_gates,
                    k * c, c, chunks, blocks, triton.next_power_of_2(chunks),
                    triton.next_power_of_2(blocks), tile, num_warps=4,
                )
            else:
                if chunks is not None:
                    d_proj = d_proj_f32.sum(0).to(ctx.proj_dtype)
                if need_bias:
                    d_bias = d_bias_buf.sum(0)
                if need_gates:
                    d_gates = d_gates_buf.sum(0)

        return (d_streams, d_proj, d_bias, d_gates, None, None)[:len(ctx.needs_input_grad)]


def mhc_read_pre_norm_fast(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    iterations: int,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    norm_h, streams_pass, res, post, step = FastMhcReadPreNorm.apply(
        streams, projection, bias, gates, iterations, True,
    )
    return norm_h, _DeferredState(streams, res, streams_pass, step), post


@triton.jit
def _mhc_rmsnorm_bwd_dpre_dres_kernel(
    STREAMS, GNORM, NORM_H, RSTD_H, GM, GH_OUT, DPRE, DRES,
    M, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    HAS_H: tl.constexpr, HAS_M: tl.constexpr,
):
    """Fused RMSNorm backward + d_pre + d_res for N=4: eliminates separate _mhc_rmsnorm_bwd_from_norm_kernel."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    if HAS_H:
        dot_acc = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            gn = tl.load(GNORM + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            nh = tl.load(NORM_H + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            dot_acc += tl.sum(gn * nh, axis=1)
        dot = (dot_acc * (1.0 / D))[:, None]
        rstd = tl.load(RSTD_H + rows, mask=live, other=0.0)[:, None]

    dp0 = tl.zeros((ROWS,), dtype=tl.float32)
    dp1 = tl.zeros((ROWS,), dtype=tl.float32)
    dp2 = tl.zeros((ROWS,), dtype=tl.float32)
    dp3 = tl.zeros((ROWS,), dtype=tl.float32)
    r00 = tl.zeros((ROWS,), dtype=tl.float32); r01 = tl.zeros((ROWS,), dtype=tl.float32)
    r02 = tl.zeros((ROWS,), dtype=tl.float32); r03 = tl.zeros((ROWS,), dtype=tl.float32)
    r10 = tl.zeros((ROWS,), dtype=tl.float32); r11 = tl.zeros((ROWS,), dtype=tl.float32)
    r12 = tl.zeros((ROWS,), dtype=tl.float32); r13 = tl.zeros((ROWS,), dtype=tl.float32)
    r20 = tl.zeros((ROWS,), dtype=tl.float32); r21 = tl.zeros((ROWS,), dtype=tl.float32)
    r22 = tl.zeros((ROWS,), dtype=tl.float32); r23 = tl.zeros((ROWS,), dtype=tl.float32)
    r30 = tl.zeros((ROWS,), dtype=tl.float32); r31 = tl.zeros((ROWS,), dtype=tl.float32)
    r32 = tl.zeros((ROWS,), dtype=tl.float32); r33 = tl.zeros((ROWS,), dtype=tl.float32)

    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if HAS_H:
            gn = tl.load(GNORM + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            nh = tl.load(NORM_H + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            gh = rstd * (gn - nh * dot)
            tl.store(GH_OUT + rows[:, None] * D + cols[None, :], gh.to(tl.bfloat16), mask=mask)
            dp0 += tl.sum(gh * s0, axis=1)
            dp1 += tl.sum(gh * s1, axis=1)
            dp2 += tl.sum(gh * s2, axis=1)
            dp3 += tl.sum(gh * s3, axis=1)
        if HAS_M:
            g0 = tl.load(GM + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            r00 += tl.sum(g0 * s0, axis=1); r01 += tl.sum(g0 * s1, axis=1)
            r02 += tl.sum(g0 * s2, axis=1); r03 += tl.sum(g0 * s3, axis=1)
            g1 = tl.load(GM + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            r10 += tl.sum(g1 * s0, axis=1); r11 += tl.sum(g1 * s1, axis=1)
            r12 += tl.sum(g1 * s2, axis=1); r13 += tl.sum(g1 * s3, axis=1)
            g2 = tl.load(GM + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            r20 += tl.sum(g2 * s0, axis=1); r21 += tl.sum(g2 * s1, axis=1)
            r22 += tl.sum(g2 * s2, axis=1); r23 += tl.sum(g2 * s3, axis=1)
            g3 = tl.load(GM + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            r30 += tl.sum(g3 * s0, axis=1); r31 += tl.sum(g3 * s1, axis=1)
            r32 += tl.sum(g3 * s2, axis=1); r33 += tl.sum(g3 * s3, axis=1)

    if HAS_H:
        tl.store(DPRE + rows * 4 + 0, dp0, mask=live); tl.store(DPRE + rows * 4 + 1, dp1, mask=live)
        tl.store(DPRE + rows * 4 + 2, dp2, mask=live); tl.store(DPRE + rows * 4 + 3, dp3, mask=live)
    if HAS_M:
        tl.store(DRES + (rows * 4 + 0) * 4 + 0, r00, mask=live); tl.store(DRES + (rows * 4 + 0) * 4 + 1, r01, mask=live)
        tl.store(DRES + (rows * 4 + 0) * 4 + 2, r02, mask=live); tl.store(DRES + (rows * 4 + 0) * 4 + 3, r03, mask=live)
        tl.store(DRES + (rows * 4 + 1) * 4 + 0, r10, mask=live); tl.store(DRES + (rows * 4 + 1) * 4 + 1, r11, mask=live)
        tl.store(DRES + (rows * 4 + 1) * 4 + 2, r12, mask=live); tl.store(DRES + (rows * 4 + 1) * 4 + 3, r13, mask=live)
        tl.store(DRES + (rows * 4 + 2) * 4 + 0, r20, mask=live); tl.store(DRES + (rows * 4 + 2) * 4 + 1, r21, mask=live)
        tl.store(DRES + (rows * 4 + 2) * 4 + 2, r22, mask=live); tl.store(DRES + (rows * 4 + 2) * 4 + 3, r23, mask=live)
        tl.store(DRES + (rows * 4 + 3) * 4 + 0, r30, mask=live); tl.store(DRES + (rows * 4 + 3) * 4 + 1, r31, mask=live)
        tl.store(DRES + (rows * 4 + 3) * 4 + 2, r32, mask=live); tl.store(DRES + (rows * 4 + 3) * 4 + 3, r33, mask=live)


@triton.jit
def _mhc_mix_write_sum_bwd_kernel(
    GSUM, OUT, POST, DOUT, DW,
    M, N: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    NEED_OUT: tl.constexpr, NEED_W: tl.constexpr,
):
    """Fused backward for final-layer mix_write_sum: computes d_out and d_w in one pass."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    if NEED_W:
        dot_acc = tl.zeros((ROWS,), dtype=tl.float32)

    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        gs = tl.load(GSUM + rows[:, None] * D + cols[None, :], mask=mask, other=0.0)
        gs_f = gs.to(tl.float32)
        if NEED_OUT:
            do = tl.zeros((ROWS, BD), dtype=tl.float32)
            for i in tl.static_range(N):
                pi = _bf(tl.load(POST + rows * N + i, mask=live, other=0.0).to(tl.float32))
                do += _bf(gs_f * pi[:, None])
            tl.store(DOUT + rows[:, None] * D + cols[None, :], do.to(tl.bfloat16), mask=mask)
        if NEED_W:
            o = tl.load(OUT + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            # hc_write_ref multiplies and then reduces in the activation dtype.
            dot_acc += tl.sum((gs_f * o).to(tl.bfloat16).to(tl.float32), axis=1)

    if NEED_W:
        for i in tl.static_range(N):
            tl.store(DW + rows * N + i, dot_acc.to(tl.bfloat16), mask=live)


class FastMhcMixWriteSum(torch.autograd.Function):
    """Final-layer fused mix_write + stream reduction returning BF16 [B, T, D]."""

    @staticmethod
    def forward(ctx, streams_pass, res, output, post):
        streams_c = streams_pass if streams_pass.is_contiguous() else streams_pass.contiguous()
        res_c = res if res.is_contiguous() else res.contiguous()
        output_c = output if output.is_contiguous() else output.contiguous()
        post_c = post if post.is_contiguous() else post.contiguous()
        b, t, n, d = streams_c.shape
        m = b * t
        from . import _mix4, _predict

        ctx.bf16_path = _predict.supported(streams_c)
        if ctx.bf16_path:
            ctx.n = n
            ctx.w_dtype = post_c.dtype
            ctx.save_for_backward(output_c, post_c)
            return _mix4.mix_write(streams_c, output_c, post_c, res_c, reduce=True)[1]

        y_sum = torch.empty((b, t, d), device=streams_c.device, dtype=streams_c.dtype)
        rows_w, bd_w, warps_w = (2, 512, 8) if d >= 512 else (4, (256 if d >= 256 else 128), 4)
        _launch_mhc(
            _mhc_mix_write_fwd_kernel, (triton.cdiv(m, rows_w), triton.cdiv(d, bd_w)),
            streams_c, res_c, output_c, post_c, y_sum, None, None, m,
            N=n, D=d, ROWS=rows_w, BD=bd_w, REDUCE=True, FEATURE_FIRST=False,
            SHARED_X=False, num_warps=warps_w,
        )
        ctx.n = n
        ctx.w_dtype = post_c.dtype
        ctx.save_for_backward(output_c, post_c)
        return y_sum

    @staticmethod
    def backward(ctx, g_sum):
        output, post, g_sum = _unpack_dense(ctx, g_sum)
        g_sum = g_sum if g_sum.is_contiguous() else g_sum.contiguous()
        b, t, d = g_sum.shape
        m = b * t
        n = ctx.n
        need_s, _need_res, need_out, need_w = ctx.needs_input_grad
        g_exp = g_sum.unsqueeze(2).expand(b, t, n, d) if need_s else None
        d_out = torch.empty_like(output) if need_out else output
        d_w = torch.empty((b, t, n), device=g_sum.device, dtype=torch.float32) if need_w else post
        if ctx.bf16_path and (need_out or need_w):
            from .fused import _write4_bwd

            _write4_bwd[(m,)](
                g_sum, output, post, d_out if need_out else None, d_w if need_w else None,
                D=d, REDUCED=True, num_warps=1,
            )
        elif need_out or need_w:
            rows_wb, bd_wb = (2, 512) if d >= 512 else (4, (256 if d >= 256 else 128))
            _launch_mhc(
                _mhc_mix_write_sum_bwd_kernel, (triton.cdiv(m, rows_wb), 1),
                g_sum, output, post, d_out, d_w, m,
                N=n, D=d, ROWS=rows_wb, BD=bd_wb, NEED_OUT=need_out, NEED_W=need_w, num_warps=4,
            )
        if need_w and ctx.w_dtype != torch.float32:
            d_w = d_w.to(ctx.w_dtype)
        return g_exp, None, d_out if need_out else None, d_w if need_w else None


def mhc_mix_write_sum_fast(
    state: tuple[torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    post: torch.Tensor,
) -> torch.Tensor:
    if isinstance(state, _DeferredState):
        return FastMhcMixWriteSum.apply(state._alias, state[1], output, post)
    return mhc_mix_write_fast(state, output, post).sum(dim=2)


@triton.jit
def _lane_dot(x, y, LANES: tl.constexpr):
    rows: tl.constexpr = x.shape[0]
    width: tl.constexpr = x.shape[1] // LANES
    return tl.sum(tl.reshape(x * y, (rows, LANES, width)), axis=2)


@triton.jit
def _k1_mix_grads(
    STREAMS, GNORM, NORM_H, GM, RES, D_STREAMS, DPRE, DRES, rows, live, dot, rstd, p0, p1, p2, p3,
    D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr, HAS_H: tl.constexpr, HAS_M: tl.constexpr,
    SHARED_GM: tl.constexpr, SAME: tl.constexpr, SHARED_X: tl.constexpr,
):
    gm_stride: tl.constexpr = 0 if SHARED_GM else 1
    gm_width: tl.constexpr = 1 if SHARED_GM else 4

    # Keep one FP32 sum per lane across the row. With one warp per
    # token this costs one shuffle reduction per coefficient at the end.
    LANES: tl.constexpr = 32
    dp0 = tl.zeros((ROWS, LANES), dtype=tl.float32); dp1 = tl.zeros((ROWS, LANES), dtype=tl.float32)
    dp2 = tl.zeros((ROWS, LANES), dtype=tl.float32); dp3 = tl.zeros((ROWS, LANES), dtype=tl.float32)
    r00 = tl.zeros((ROWS, LANES), dtype=tl.float32); r01 = tl.zeros((ROWS, LANES), dtype=tl.float32)
    r02 = tl.zeros((ROWS, LANES), dtype=tl.float32); r03 = tl.zeros((ROWS, LANES), dtype=tl.float32)
    r10 = tl.zeros((ROWS, LANES), dtype=tl.float32); r11 = tl.zeros((ROWS, LANES), dtype=tl.float32)
    r12 = tl.zeros((ROWS, LANES), dtype=tl.float32); r13 = tl.zeros((ROWS, LANES), dtype=tl.float32)
    r20 = tl.zeros((ROWS, LANES), dtype=tl.float32); r21 = tl.zeros((ROWS, LANES), dtype=tl.float32)
    r22 = tl.zeros((ROWS, LANES), dtype=tl.float32); r23 = tl.zeros((ROWS, LANES), dtype=tl.float32)
    r30 = tl.zeros((ROWS, LANES), dtype=tl.float32); r31 = tl.zeros((ROWS, LANES), dtype=tl.float32)
    r32 = tl.zeros((ROWS, LANES), dtype=tl.float32); r33 = tl.zeros((ROWS, LANES), dtype=tl.float32)

    # The two passes reuse GNORM and NORM_H. Bypass L1 for the
    # single-use stream and mix gradient rows so more RMS data stays hot.
    stream_cache: tl.constexpr = ".cg" if HAS_H else ""
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        if SAME:
            # Expanded input has a single physical stream. A dense row
            # certified by ROW_STEP still has a four-stream stride.
            stride: tl.constexpr = D if SHARED_X else 4 * D
            s0 = tl.load(STREAMS + rows[:, None] * stride + cols[None, :], mask, 0., cache_modifier=stream_cache).to(tl.float32)
        else:
            s0, s1, s2, s3 = _load_streams4(STREAMS, rows, cols, mask, D, False, stream_cache, "")

        if HAS_H:
            gn = tl.load(GNORM + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            nh = tl.load(NORM_H + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            # Backprop through the two BF16 einsums independently. Rounding
            # only after summing causes a coherent drift across deep stacks.
            gh = _bf(rstd * (gn - nh * dot))
            dp0 += _lane_dot(gh, s0, LANES)
            if not SAME:
                dp1 += _lane_dot(gh, s1, LANES)
                dp2 += _lane_dot(gh, s2, LANES)
                dp3 += _lane_dot(gh, s3, LANES)
        if HAS_M:
            ds0 = tl.zeros((ROWS, BD), dtype=tl.float32); ds1 = tl.zeros((ROWS, BD), dtype=tl.float32)
            ds2 = tl.zeros((ROWS, BD), dtype=tl.float32); ds3 = tl.zeros((ROWS, BD), dtype=tl.float32)

            g0 = tl.load(GM + (rows[:, None] * gm_width + 0 * gm_stride) * D + cols[None, :], mask=mask, other=0.0, cache_modifier=stream_cache).to(tl.float32)
            r00 += _lane_dot(g0, s0, LANES)
            if not SAME:
                r01 += _lane_dot(g0, s1, LANES)
                r02 += _lane_dot(g0, s2, LANES)
                r03 += _lane_dot(g0, s3, LANES)
            ds0 += _bf(tl.load(RES + (rows * 4 + 0) * 4 + 0, mask=live, other=0.0))[:, None] * g0
            ds1 += _bf(tl.load(RES + (rows * 4 + 0) * 4 + 1, mask=live, other=0.0))[:, None] * g0
            ds2 += _bf(tl.load(RES + (rows * 4 + 0) * 4 + 2, mask=live, other=0.0))[:, None] * g0
            ds3 += _bf(tl.load(RES + (rows * 4 + 0) * 4 + 3, mask=live, other=0.0))[:, None] * g0

            g1 = tl.load(GM + (rows[:, None] * gm_width + 1 * gm_stride) * D + cols[None, :], mask=mask, other=0.0, cache_modifier=stream_cache).to(tl.float32)
            r10 += _lane_dot(g1, s0, LANES)
            if not SAME:
                r11 += _lane_dot(g1, s1, LANES)
                r12 += _lane_dot(g1, s2, LANES)
                r13 += _lane_dot(g1, s3, LANES)
            ds0 += _bf(tl.load(RES + (rows * 4 + 1) * 4 + 0, mask=live, other=0.0))[:, None] * g1
            ds1 += _bf(tl.load(RES + (rows * 4 + 1) * 4 + 1, mask=live, other=0.0))[:, None] * g1
            ds2 += _bf(tl.load(RES + (rows * 4 + 1) * 4 + 2, mask=live, other=0.0))[:, None] * g1
            ds3 += _bf(tl.load(RES + (rows * 4 + 1) * 4 + 3, mask=live, other=0.0))[:, None] * g1

            g2 = tl.load(GM + (rows[:, None] * gm_width + 2 * gm_stride) * D + cols[None, :], mask=mask, other=0.0, cache_modifier=stream_cache).to(tl.float32)
            r20 += _lane_dot(g2, s0, LANES)
            if not SAME:
                r21 += _lane_dot(g2, s1, LANES)
                r22 += _lane_dot(g2, s2, LANES)
                r23 += _lane_dot(g2, s3, LANES)
            ds0 += _bf(tl.load(RES + (rows * 4 + 2) * 4 + 0, mask=live, other=0.0))[:, None] * g2
            ds1 += _bf(tl.load(RES + (rows * 4 + 2) * 4 + 1, mask=live, other=0.0))[:, None] * g2
            ds2 += _bf(tl.load(RES + (rows * 4 + 2) * 4 + 2, mask=live, other=0.0))[:, None] * g2
            ds3 += _bf(tl.load(RES + (rows * 4 + 2) * 4 + 3, mask=live, other=0.0))[:, None] * g2

            g3 = tl.load(GM + (rows[:, None] * gm_width + 3 * gm_stride) * D + cols[None, :], mask=mask, other=0.0, cache_modifier=stream_cache).to(tl.float32)
            r30 += _lane_dot(g3, s0, LANES)
            if not SAME:
                r31 += _lane_dot(g3, s1, LANES)
                r32 += _lane_dot(g3, s2, LANES)
                r33 += _lane_dot(g3, s3, LANES)
            ds0 += _bf(tl.load(RES + (rows * 4 + 3) * 4 + 0, mask=live, other=0.0))[:, None] * g3
            ds1 += _bf(tl.load(RES + (rows * 4 + 3) * 4 + 1, mask=live, other=0.0))[:, None] * g3
            ds2 += _bf(tl.load(RES + (rows * 4 + 3) * 4 + 2, mask=live, other=0.0))[:, None] * g3
            ds3 += _bf(tl.load(RES + (rows * 4 + 3) * 4 + 3, mask=live, other=0.0))[:, None] * g3

            ds0 = _bf(ds0); ds1 = _bf(ds1); ds2 = _bf(ds2); ds3 = _bf(ds3)
        else:
            ds0 = tl.zeros((ROWS, BD), dtype=tl.float32)
            ds1 = tl.zeros((ROWS, BD), dtype=tl.float32)
            ds2 = tl.zeros((ROWS, BD), dtype=tl.float32)
            ds3 = tl.zeros((ROWS, BD), dtype=tl.float32)
        if HAS_H:
            ds0 += _bf(p0 * gh); ds1 += _bf(p1 * gh)
            ds2 += _bf(p2 * gh); ds3 += _bf(p3 * gh)
        tl.store(D_STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], ds0.to(tl.bfloat16), mask=mask, eviction_policy="evict_first")
        tl.store(D_STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], ds1.to(tl.bfloat16), mask=mask, eviction_policy="evict_first")
        tl.store(D_STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], ds2.to(tl.bfloat16), mask=mask, eviction_policy="evict_first")
        tl.store(D_STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], ds3.to(tl.bfloat16), mask=mask, eviction_policy="evict_first")

    if SAME:
        # The same X vector contributes to each column. Keep the original
        # lane reduction and broadcast its rounded result to all columns.
        j = tl.arange(0, 4)
        if HAS_H:
            tl.store(DPRE + rows[:, None] * 4 + j[None, :], _bf(tl.sum(dp0, axis=1))[:, None], live[:, None])
        if HAS_M:
            tl.store(DRES + (rows[:, None] * 4 + 0) * 4 + j[None, :], _bf(tl.sum(r00, axis=1))[:, None], live[:, None])
            tl.store(DRES + (rows[:, None] * 4 + 1) * 4 + j[None, :], _bf(tl.sum(r10, axis=1))[:, None], live[:, None])
            tl.store(DRES + (rows[:, None] * 4 + 2) * 4 + j[None, :], _bf(tl.sum(r20, axis=1))[:, None], live[:, None])
            tl.store(DRES + (rows[:, None] * 4 + 3) * 4 + j[None, :], _bf(tl.sum(r30, axis=1))[:, None], live[:, None])
        return

    if HAS_H:
        tl.store(DPRE + rows * 4 + 0, _bf(tl.sum(dp0, axis=1)), mask=live)
        tl.store(DPRE + rows * 4 + 1, _bf(tl.sum(dp1, axis=1)), mask=live)
        tl.store(DPRE + rows * 4 + 2, _bf(tl.sum(dp2, axis=1)), mask=live)
        tl.store(DPRE + rows * 4 + 3, _bf(tl.sum(dp3, axis=1)), mask=live)
    if HAS_M:
        tl.store(DRES + (rows * 4 + 0) * 4 + 0, _bf(tl.sum(r00, axis=1)), mask=live)
        tl.store(DRES + (rows * 4 + 0) * 4 + 1, _bf(tl.sum(r01, axis=1)), mask=live)
        tl.store(DRES + (rows * 4 + 0) * 4 + 2, _bf(tl.sum(r02, axis=1)), mask=live)
        tl.store(DRES + (rows * 4 + 0) * 4 + 3, _bf(tl.sum(r03, axis=1)), mask=live)
        tl.store(DRES + (rows * 4 + 1) * 4 + 0, _bf(tl.sum(r10, axis=1)), mask=live)
        tl.store(DRES + (rows * 4 + 1) * 4 + 1, _bf(tl.sum(r11, axis=1)), mask=live)
        tl.store(DRES + (rows * 4 + 1) * 4 + 2, _bf(tl.sum(r12, axis=1)), mask=live)
        tl.store(DRES + (rows * 4 + 1) * 4 + 3, _bf(tl.sum(r13, axis=1)), mask=live)
        tl.store(DRES + (rows * 4 + 2) * 4 + 0, _bf(tl.sum(r20, axis=1)), mask=live)
        tl.store(DRES + (rows * 4 + 2) * 4 + 1, _bf(tl.sum(r21, axis=1)), mask=live)
        tl.store(DRES + (rows * 4 + 2) * 4 + 2, _bf(tl.sum(r22, axis=1)), mask=live)
        tl.store(DRES + (rows * 4 + 2) * 4 + 3, _bf(tl.sum(r23, axis=1)), mask=live)
        tl.store(DRES + (rows * 4 + 3) * 4 + 0, _bf(tl.sum(r30, axis=1)), mask=live)
        tl.store(DRES + (rows * 4 + 3) * 4 + 1, _bf(tl.sum(r31, axis=1)), mask=live)
        tl.store(DRES + (rows * 4 + 3) * 4 + 2, _bf(tl.sum(r32, axis=1)), mask=live)
        tl.store(DRES + (rows * 4 + 3) * 4 + 3, _bf(tl.sum(r33, axis=1)), mask=live)


@triton.jit
def _mhc_bwd_k1_rmsnorm_dpre_dres_dstreams_mix(
    STREAMS, GNORM, NORM_H, RSTD_H, GM, PRE, RES, D_STREAMS, DPRE, DRES, ROW_STEP, TILE_FLAGS,
    M, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    HAS_H: tl.constexpr, HAS_M: tl.constexpr, SHARED_GM: tl.constexpr, SHARED_X: tl.constexpr = False,
):
    """Fused K1 (ZERO tl.dot, ZERO gh HBM materialization): computes d_pre, d_res, and d_streams_mix in 1 pass."""
    # Interleave row chunks in reverse so the first rows consumed by
    # projection backward are the last ones written here.
    if TILE_FLAGS is not None:
        # One independent warp per chunk transposes eight iterations
        # at a time. Word i describes row i in each 64-row K3 tile.
        chunk = tl.program_id(0)
        count = (tl.num_programs(1) - 1) // 64
        if tl.program_id(1) == 0:
            bits = tl.full((64,), 0, tl.uint64)
            distinct = tl.full((64,), 0, tl.int32)
            lane = tl.arange(0, 64)
            for p in range(0, count, 8):
                tile = p + tl.arange(0, 8)
                row = (chunk * count + tile[:, None]) * 64 + lane[None, :]
                live_row = (tile[:, None] < count) & (row < M)
                flag = tl.load(ROW_STEP + row, live_row, 0)
                bits = bits | tl.sum(flag.to(tl.uint64) << tile[:, None].to(tl.uint64), 0)
                distinct += tl.sum(flag, 0)
            tl.store(TILE_FLAGS + chunk * 65 + lane, bits.to(tl.int64))
            # Longer lookahead helps only when most X rows are shared.
            tl.store(TILE_FLAGS + chunk * 65 + 64, tl.where(tl.sum(distinct, 0) < count * 16, 3, 2))
            return
        pid_m = (chunk + 1) * (count * 64) - tl.program_id(1)
    else:
        pid_m = _reverse_mix_row()
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    if HAS_H:
        dot_acc = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in tl.range(0, D, BD, loop_unroll_factor=3):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            gn = tl.load(GNORM + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            nh = tl.load(NORM_H + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            dot_acc += tl.sum(gn * nh, axis=1)
        dot = (dot_acc * (1.0 / D))[:, None]
        rstd = tl.load(RSTD_H + rows, mask=live, other=0.0)[:, None]
        p0 = _bf(tl.load(PRE + rows * 4 + 0, mask=live, other=0.0))[:, None]
        p1 = _bf(tl.load(PRE + rows * 4 + 1, mask=live, other=0.0))[:, None]
        p2 = _bf(tl.load(PRE + rows * 4 + 2, mask=live, other=0.0))[:, None]
        p3 = _bf(tl.load(PRE + rows * 4 + 3, mask=live, other=0.0))[:, None]
    else:
        # Unused when only the mixed output has a gradient.
        zero = tl.zeros((ROWS, 1), tl.float32)
        dot, rstd, p0, p1, p2, p3 = zero, zero, zero, zero, zero, zero

    if ROW_STEP is not None:
        # The pre-read compared every BF16 bit across the four streams.
        # One warp owns the whole token, so this branch is uniform.
        tl.static_assert(ROWS == 1 and not SHARED_X)
        if tl.load(ROW_STEP + pid_m, pid_m < M, 1) == 0:
            _k1_mix_grads(
                STREAMS, GNORM, NORM_H, GM, RES, D_STREAMS, DPRE, DRES, rows, live,
                dot, rstd, p0, p1, p2, p3, D, ROWS, BD, HAS_H, HAS_M, SHARED_GM, True, False,
            )
            return

    _k1_mix_grads(
        STREAMS, GNORM, NORM_H, GM, RES, D_STREAMS, DPRE, DRES, rows, live,
        dot, rstd, p0, p1, p2, p3, D, ROWS, BD, HAS_H, HAS_M, SHARED_GM, SHARED_X, SHARED_X,
    )


@triton.jit
def _mhc_bwd_k3_dx_add_dproj_kernel(
    X, G_SCALED, PROJ, COEFF, D_STREAMS, D_PROJ,
    M, K: tl.constexpr, C: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr, BC: tl.constexpr, CHUNK_M: tl.constexpr,
    FLAGS=None, PARTIALS: tl.constexpr = False, PAD_SCALED: tl.constexpr = False,
    FULL: tl.constexpr = False, TRIM: tl.constexpr = False, SHARED_X: tl.constexpr = False,
    PREFETCH: tl.constexpr = False,
):
    """Fused K3: D_STREAMS += g_scaled @ proj^T - coeff * X AND D_PROJ += X^T @ g_scaled (2.72 TB/s)."""
    pid_k = tl.program_id(0).to(tl.int64)
    pid_cm = tl.program_id(1).to(tl.int64)
    if FLAGS is not None:
        # Issue adjacent CTAs for the same feature tile of all streams,
        # so they can consume a single L2 prefetch of shared activations.
        span: tl.constexpr = K // (4 * BK)
        group: tl.constexpr = 4 if span % 4 == 0 else 1
        block = pid_k // group
        pid_k = (block % 4) * span + (block // 4) * group + pid_k % group
    cols = pid_k * BK + tl.arange(0, BK)
    c_idx = tl.arange(0, BC)
    # Only omit bounds checks for whole tiles. The channel dimension
    # can still have a tail (24 channels in 32 lanes).
    k_live = tl.full((BK,), True, tl.int1) if FULL else cols < K
    p_mask = k_live[:, None] & (c_idx < C)[None, :]

    pt = tl.trans(tl.load(PROJ + cols[:, None] * C + c_idx[None, :], mask=p_mask, other=0.0).to(tl.bfloat16))
    dp = tl.zeros((BK, BC), dtype=tl.float32)

    m_start = pid_cm * (CHUNK_M * BM)
    # Keep the same partial sums even if the last chunk is short. When
    # all its tiles are whole, skip only the trailing all-zero iterations.
    count = tl.minimum((M - m_start) // BM, CHUNK_M) if TRIM else CHUNK_M
    if FLAGS is not None:
        # Load the per-row flags once, ahead of the MMA pipeline.
        # Keep the same address selection for the asynchronous prefetch.
        tl.static_assert(PREFETCH and (K % (4 * BK) == 0 and CHUNK_M <= 64))
        base = FLAGS + pid_cm * 65
        bits = tl.load(base + tl.arange(0, BM)).to(tl.uint64)
        pf_bits = tl.load(base + tl.arange(0, 128) % BM).to(tl.uint64)
        offset = (pid_k * BK // (K // 4)) * (K // 4)
        ahead = tl.load(base + 64).to(tl.int32)
    else:
        ahead = 2
    for cm in range(count):
        rows = m_start + cm * BM + tl.arange(0, BM)
        live = tl.full((BM,), True, tl.int1) if FULL else rows < M
        mask = live[:, None] & k_live[None, :]
        if PREFETCH:
            # The MMA pipeline stages X, but the in-place skip load waits
            # for the epilogue. Prefetch one 128-byte line per lane.
            # Fully shared chunks fit an extra iteration in L2.
            tl.static_assert((FULL and not SHARED_X) and (BM == 64 and BK == 64))
            if cm < count - ahead:
                line = tl.arange(0, 128)
                src = tl.where(line < BM, D_STREAMS, X)
                row = m_start + (cm + ahead) * BM + line % BM
                addr = (src + row * K + pid_k * BK).to(tl.uint64)
                if FLAGS is not None:
                    # Each skip vector is unique. Stream zero prefetches X
                    # for every shared row, the others only for distinct rows.
                    different = ((pf_bits >> (cm + ahead)) & 1) != 0
                    issue = (line < BM) | (offset == 0) | different
                    tl.inline_asm_elementwise(
                        "{ .reg .pred p; setp.ne.u32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.u32 $0, 0; }",
                        "=r,l,r", [addr, issue.to(tl.int32)],
                        dtype=tl.int32, is_pure=False, pack=1,
                    )
                else:
                    tl.inline_asm_elementwise(
                        "prefetch.global.L2 [$1]; mov.u32 $0, 0;",
                        "=r,l", [addr], dtype=tl.int32, is_pure=False, pack=1,
                    )
        if PAD_SCALED:
            g_sc = tl.load(G_SCALED + rows[:, None] * BC + c_idx[None, :], mask=live[:, None], other=0.0)
        else:
            g_mask = live[:, None] & (c_idx < C)[None, :]
            g_sc = tl.load(G_SCALED + rows[:, None] * C + c_idx[None, :], mask=g_mask, other=0.0)
        if SHARED_X:
            x_bf = tl.load(X + rows[:, None] * (K // 4) + (cols % (K // 4))[None, :])
        elif FLAGS is not None:
            # Only X aliases stream zero. Read and update every gradient
            # at its own dense address, with the original MMA order.
            shift = tl.where(((bits >> cm) & 1) == 0, offset, 0)
            origin = tl.multiple_of(rows * K - shift, 16)
            x_bf = tl.load(X + origin[:, None] + cols[None, :], eviction_policy="evict_first")
        else:
            x_bf = tl.load(X + rows[:, None] * K + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first")
        dp += tl.dot(tl.trans(x_bf), g_sc, out_dtype=tl.float32)

        dx = tl.dot(g_sc, pt, out_dtype=tl.float32)
        coeff = tl.load(COEFF + rows, mask=live, other=0.0)[:, None]
        cur = tl.load(D_STREAMS + rows[:, None] * K + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        out = cur + dx - coeff * x_bf.to(tl.float32)
        dst = D_STREAMS + rows[:, None] * K + cols[None, :]
        # The previous layer's write backward reads the chunks in reverse.
        # On full grids a wave of 384 tiles writes 3 MiB per iteration.
        # Keep just its last 14 iterations at high priority in Hopper L2.
        if (FULL and not TRIM) and (not SHARED_X and CHUNK_M > 14):
            if cm >= CHUNK_M - 14:
                tl.store(dst, out.to(tl.bfloat16), eviction_policy="evict_last")
            else:
                tl.store(dst, out.to(tl.bfloat16), eviction_policy="evict_first")
        else:
            tl.store(dst, out.to(tl.bfloat16), mask=mask)

    dst = D_PROJ + cols[:, None] * C + c_idx[None, :]
    if PARTIALS:
        tl.store(dst + pid_cm * K * C, dp, mask=p_mask)
    else:
        tl.atomic_add(dst, dp, mask=p_mask)


@triton.jit
def _reduce_mhc_grads(
    PROJ_PART, BIAS_PART, GATES_PART, DPROJ, DBIAS, DGATES,
    KC: tl.constexpr, C: tl.constexpr, CHUNKS: tl.constexpr, BLOCKS,
    BC: tl.constexpr, BB: tl.constexpr, TILE: tl.constexpr,
):
    """Finish the three FP32 reductions together, one writer per element."""
    pid = tl.program_id(0)
    if pid < C + 3:
        rows = tl.arange(0, BB)
        if pid < C:
            b = tl.load(BIAS_PART + rows * C + pid, mask=rows < BLOCKS, other=0.)
            tl.store(DBIAS + pid, tl.sum(b, 0))
        else:
            g = tl.load(GATES_PART + rows * 3 + (pid - C), mask=rows < BLOCKS, other=0.)
            tl.store(DGATES + (pid - C), tl.sum(g, 0))
    else:
        cols = (pid - C - 3) * TILE + tl.arange(0, TILE)
        chunks = tl.arange(0, BC)
        mask = (chunks[:, None] < CHUNKS) & (cols[None, :] < KC)
        v = tl.load(PROJ_PART + chunks[:, None] * KC + cols[None, :], mask=mask, other=0.)
        tl.store(DPROJ + cols, tl.sum(v, axis=0), mask=cols < KC)


__all__ = [
    "FastHyperWrite",
    "FastHyperWriteInplace",
    "FastMhcMixWrite",
    "FastMhcMixWriteSum",
    "FastMhcRead",
    "FastMhcReadPre",
    "FastMhcReadPreNorm",
    "can_use_mhc_fast_triton",
    "can_use_mhc_write_fast_triton",
    "mhc_mix_write_fast",
    "mhc_mix_write_sum_fast",
    "mhc_read_fast",
    "mhc_read_pre_fast",
    "mhc_read_pre_norm_fast",
    "mhc_write_fast",
]

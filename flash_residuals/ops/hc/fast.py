"""BF16 Hyper-Connections with fused stream reads and deferred mix/write."""

from __future__ import annotations

from array import array
from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from flash_residuals.ops.common._primitives import _bf
from flash_residuals.ops.mhc.fast import can_use_mhc_write_fast_triton
from flash_residuals.utils.precision import MAX_ROW, is_cuda_bf16

_F32_EPS = float(torch.finfo(torch.float32).eps)


# Reuse Triton's launch handles between calls. Keep only specialization
# metadata and code in the cache, never a tensor, data pointer or CUDA stream.
_HC_LAUNCHERS = {}
_CACHE_LAUNCHES = triton.__version__.startswith("3.3.") and torch.version.cuda is not None


def _launch(kernel, grid, tensors, scalars, **options):
    """Use the normal JIT on a miss, then launch directly on the current stream."""
    # Triton 3.3's CUDA runner takes the full argument list including constexprs.
    # Retain the JIT's own dispatch for other runner ABIs and for custom hooks.
    if not _CACHE_LAUNCHES or getattr(kernel, "pre_run_hooks", None):
        kernel[grid](*tensors, *scalars, **options)
        return

    device = tensors[0].device
    if device.type != "cuda":
        kernel[grid](*tensors, *scalars, **options)
        return
    device_index = device.index
    signature = []
    pointers = []
    for x in tensors:
        if x is None:
            signature.append(None)
            pointers.append(None)
        else:
            if x.get_device() != device_index:
                kernel[grid](*tensors, *scalars, **options)
                return
            ptr = x.data_ptr()
            signature.append((x.dtype, ptr % 16))
            pointers.append(ptr)
    key = (kernel, device, grid, tuple(signature), scalars, tuple(options.items()))
    run = _HC_LAUNCHERS.get(key)
    if run is not None:
        run(*pointers, *scalars)
        return

    compiled = kernel[grid](*tensors, *scalars, **options)
    if compiled is not None:
        if len(_HC_LAUNCHERS) >= 128:
            _HC_LAUNCHERS.clear()
        _HC_LAUNCHERS[key] = compiled[grid + (1,) * (3 - len(grid))]


def can_use_hc_fast_triton(
    streams: torch.Tensor,
    dynamic_alpha: torch.Tensor,
    dynamic_beta: torch.Tensor,
) -> bool:
    if not (is_cuda_bf16(streams) and streams.ndim == 4):
        return False
    b, t, n, d = streams.shape
    m = b * t
    if n not in (2, 4, 8) or d < 64 or d % 4 != 0 or d > MAX_ROW or m == 0:
        return False
    if streams.device.index != torch.cuda.current_device():
        return False
    return (
        dynamic_alpha.device == dynamic_beta.device == streams.device
        and dynamic_alpha.shape == (d, n + 1)
        and dynamic_beta.shape == (d, 1)
        and dynamic_alpha.dtype in (torch.float32, torch.bfloat16)
        and dynamic_beta.dtype in (torch.float32, torch.bfloat16)
    )


@triton.jit
def _hc_pack_weights_kernel(
    ALPHA, BETA, W, PAIRS, STRIDE_D, STRIDE_A, STRIDE_B,
    D: tl.constexpr, C: tl.constexpr, BC: tl.constexpr, BLOCK: tl.constexpr,
    MMA_LAYOUT: tl.constexpr = False,
):
    """Pack each projection weight and its BF16 rounding residual as a pair."""
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    d = offsets // BC
    c = offsets % BC
    live = d < D
    a = tl.load(ALPHA + d * STRIDE_D + c * STRIDE_A, live & (c < C - 1), 0.0)
    b = tl.load(BETA + d * STRIDE_B, live & (c == C - 1), 0.0)
    w = tl.where(c == C - 1, b, a).to(tl.float32)
    hi = _bf(w)
    lo = w - hi
    # Backward consumes the original compact projection matrix.
    tl.store(W + d * C + c, hi, live & (c < C))
    pair = tl.reshape(tl.join(hi, lo), (2 * BLOCK,))
    idx = tl.program_id(0) * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)
    if MMA_LAYOUT:
        # Transpose 32-channel groups for direct vector loads into MMA fragments.
        idx = idx // 512 * 512 + (idx % 16) * 32 + idx // 16 % 32
    tl.store(PAIRS + idx, pair, idx < D * BC * 2)


@triton.jit
def _hc_gate4(ptr, MIX: tl.constexpr = False):
    """Load four pre, mix or write gates together."""
    group = tl.load(ptr + tl.arange(0, 4))
    if MIX:
        group = group.to(tl.bfloat16)
    group = group.to(tl.float32)
    pair02, pair13 = tl.split(tl.reshape(group, (2, 2)))
    x0, x2 = tl.split(tl.reshape(pair02, (1, 2)))
    x1, x3 = tl.split(tl.reshape(pair13, (1, 2)))
    return tl.sum(x0, 0), tl.sum(x1, 0), tl.sum(x2, 0), tl.sum(x3, 0)


# One CTA handles four tokens. Warps split the channel reduction and keep
# their BF16 stream fragments in registers through the FP32 gate calculation.
_HC_READ4_CUDA = r"""
#include <cuda_bf16.h>
using bf = __nv_bfloat16;

__device__ __forceinline__ void mma(uint2 a, uint2 b, uint2 w, float4 &d) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(w.x), "r"(w.y));
}

extern "C" __global__ void __launch_bounds__(WARPS*32, MIN_BLOCKS) read4(
    const bf* __restrict__ x, const bf* __restrict__ w,
    float* __restrict__ logits, float* __restrict__ rstd,
    const float* __restrict__ sa, const float* __restrict__ sb,
    const float* __restrict__ as, const float* __restrict__ bs,
    float* __restrict__ pre, float* __restrict__ res, float* __restrict__ beta,
    bf* __restrict__ out, float* __restrict__ rh
) {
    constexpr int STEPS = D / (32 * WARPS);
    constexpr float EPS = 1.1920928955078125e-7f;
    const int tid = threadIdx.x, lane = tid%32, warp = tid/32, block = blockIdx.x;
    const int token = lane/8, src = (lane/4)%2;
    const int offset = block*16 + token*4 + src;
    const int k = warp*32 + lane%4*8;
    // First MMA row group holds streams 0 and 1, second holds 2 and 3.
    // Each group of four lanes covers 32 consecutive channels. Apply the
    // same K permutation to both operands to issue aligned uint4 loads.
    uint2 a[2*STEPS], b[2*STEPS];
    float4 u = {}, v = {};
    float4 sq0 = {}, sq1 = {};
    #pragma unroll
    for (int i = 0; i < STEPS; ++i) {
        const int pos = k + 32*WARPS*i;
        const int wp = (warp + WARPS*i)*512 + lane/4*32 + lane%4*8;
        uint4 xa = *reinterpret_cast<const uint4*>(x + offset*D + pos);
        uint4 xb = *reinterpret_cast<const uint4*>(x + (offset+2)*D + pos);
        uint4 wa = *reinterpret_cast<const uint4*>(w + wp);
        // Only six projection columns (twelve columns with residuals) are live.
        uint4 wb = {};
        if (lane < 16) wb = *reinterpret_cast<const uint4*>(w + wp + 256);
        a[2*i]   = {xa.x, xa.y}; a[2*i+1] = {xa.z, xa.w};
        b[2*i]   = {xb.x, xb.y}; b[2*i+1] = {xb.z, xb.w};
        mma(a[2*i], b[2*i], {wa.x, wa.y}, u);
        mma(a[2*i+1], b[2*i+1], {wa.z, wa.w}, u);
        mma(a[2*i], b[2*i], {wb.x, wb.y}, v);
        mma(a[2*i+1], b[2*i+1], {wb.z, wb.w}, v);
        // Reuse the projection fragments for the two stream Gram matrices.
        // Their diagonals are the FP32 sums of squares for RMSNorm.
        mma(a[2*i], b[2*i], a[2*i], sq0);
        mma(a[2*i+1], b[2*i+1], a[2*i+1], sq0);
        mma(a[2*i], b[2*i], b[2*i], sq1);
        mma(a[2*i+1], b[2*i+1], b[2*i+1], sq1);
    }

    // Keep the high and low parts separate until the channel reduction
    // is complete. This preserves the correction when partial dots cancel.
    __shared__ float4 buf[WARPS][64];
    __shared__ float squares[WARPS][16];
    __shared__ __align__(16) float p[16];
    buf[warp][lane] = {u.x, u.y, v.x, v.y};
    buf[warp][lane+32] = {u.z, u.w, v.z, v.w};
    // The lane owns columns 2*(lane%4) and 2*(lane%4)+1 of row
    // lane/4 in each 8x8 tile. Only the diagonal contributes to RMS.
    if (lane % 4 == lane / 8) {
        squares[warp][lane/4] = src ? sq0.y : sq0.x;
        squares[warp][lane/4+8] = src ? sq1.w : sq1.z;
    }
    __syncthreads();
    if (tid < 64) {
        float4 dot = {};
        float s = 0;
        #pragma unroll
        for (int i = 0; i < WARPS; ++i) {
            float4 r = buf[i][tid];
            dot.x += r.x;
            dot.y += r.y;
            dot.z += r.z;
            dot.w += r.w;
            s += squares[i][tid/4];
        }
        float f = dot.x + dot.y, g = dot.z + dot.w;
        float r = rsqrtf(s*(1.0f/D) + EPS);
        const int j = src + 2*warp, c = tid%4, row = offset + 2*warp;
        f *= r; g *= r;
        logits[row*8+c] = f;
        logits[row*8+c+4] = g;
        float val = __fmul_rn(tanhf(f), *as) + sa[j*5+c];
        if (c == 0) {
            rstd[row] = r;
            p[4*token+j] = val;
            pre[row] = val;
            res[(row/4)*16+12+j] = __fmul_rn(tanhf(g), *as) + sa[j*5+4];
        } else {
            res[(row/4)*16+(c-1)*4+j] = val;
            if (c == 1) beta[row] = __fmul_rn(tanhf(g), *bs) + sb[j];
        }
    }
    __syncthreads();

    // Exchange half the channels with the other two streams of this token
    // so every lane can form four outputs with no second global read.
    float4 weights = *reinterpret_cast<float4*>(p + 4*token);
    float h[STEPS*4];
    // Independent accumulators reduce rounding depth and break the loop-carried
    // dependency in the layer RMS statistic.
    float sums[4] = {};
    #pragma unroll
    for (int i = 0; i < STEPS; ++i) {
        uint2 ax = src ? a[2*i] : a[2*i+1], bx = src ? b[2*i] : b[2*i+1];
        ax.x = __shfl_xor_sync(0xffffffff, ax.x, 4);
        ax.y = __shfl_xor_sync(0xffffffff, ax.y, 4);
        bx.x = __shfl_xor_sync(0xffffffff, bx.x, 4);
        bx.y = __shfl_xor_sync(0xffffffff, bx.y, 4);
        uint2 ac = src ? ax : a[2*i], bc = src ? bx : b[2*i];
        ax = src ? a[2*i+1] : ax;
        bx = src ? b[2*i+1] : bx;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            float a0 = __bfloat162float(reinterpret_cast<bf*>(&ac)[l]);
            float a1 = __bfloat162float(reinterpret_cast<bf*>(&ax)[l]);
            float b0 = __bfloat162float(reinterpret_cast<bf*>(&bc)[l]);
            float b1 = __bfloat162float(reinterpret_cast<bf*>(&bx)[l]);
            float z = a0*weights.x;
            z = fmaf(a1, weights.y, z);
            z = fmaf(b0, weights.z, z);
            z = fmaf(b1, weights.w, z);
            h[i*4+l] = z;
            sums[l] = fmaf(z, z, sums[l]);
        }
    }

    // Normalize the FP32 pre-read across the warps before BF16 conversion.
    float scale = 1;
    if (NORM) {
        float sum = (sums[0] + sums[2]) + (sums[1] + sums[3]);
        __shared__ float tmp[WARPS][4];
        #pragma unroll
        for (int i = 4; i; i >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, i);
        if (lane % 8 == 0) tmp[warp][token] = sum;
        __syncthreads();
        float ss = 0;
        #pragma unroll
        for (int i = 0; i < WARPS; ++i) ss += tmp[i][token];
        scale = rsqrtf(ss*(1.0f/D) + EPS);
        if (tid < 32 && lane % 8 == 0) rh[block*4+token] = scale;
    }
    #pragma unroll
    for (int i = 0; i < STEPS; ++i) {
        uint2 y;
        #pragma unroll
        for (int l = 0; l < 4; ++l) reinterpret_cast<bf*>(&y)[l] = __float2bfloat16_rn(h[i*4+l]*scale);
        *reinterpret_cast<uint2*>(out + (block*4+token)*D + k + 32*WARPS*i + src*4) = y;
    }
}
"""


def _pointer_kernel(cp, raw, threads, shared=0):
    """Launch pointer-only kernels without boxing each device address as a scalar."""
    # Keep the compiled function alive. The argument arrays are local to
    # each launch so simultaneous callers can use different CUDA streams.
    function = getattr(raw, "kernel", None)
    driver = getattr(cp.cuda.driver, "launchKernel", None)
    if driver is None or not hasattr(function, "ptr") or array("Q").itemsize != 8:
        def launch(nx, ny, stream, pointers):
            raw((nx, ny), (threads,), pointers, shared_mem=shared, stream=cp.cuda.ExternalStream(stream))
        return launch

    def launch(nx, ny, stream, pointers):
        values = array("Q", pointers)
        start, count = values.buffer_info()
        # cuLaunchKernel expects a list of addresses of the argument values.
        params = array("Q", range(start, start + 8 * count, 8))
        driver(function.ptr, nx, ny, 1, threads, 1, 1, shared, stream, params.buffer_info()[0], 0)

    return launch


@lru_cache(maxsize=64)
def _hc_read4_kernel(device, d, pre_norm):
    """Compile the optional BF16 MMA kernel on SM89 and SM90."""
    capability = torch.cuda.get_device_capability(device)
    if capability != (8, 9) and capability[0] != 9:
        return None
    # Partition the channel axis into 32-wide fragments. Keep enough
    # resident CTAs to overlap loads without spilling those fragments.
    if d <= 1536:
        warps = 4
        min_blocks = 5 if d <= 768 else (4 if d <= 1024 else 3)
    else:
        warps, min_blocks = 8, 2
    options = (
        "-std=c++17", f"-DD={d}", f"-DWARPS={warps}", f"-DNORM={int(pre_norm)}",
        f"-DMIN_BLOCKS={min_blocks}",
    )
    try:
        import cupy as cp
    except ImportError:
        compile_kernel = getattr(torch.cuda, "_compile_kernel", None)
        if compile_kernel is None:
            return None
        try:
            kernel = compile_kernel(_HC_READ4_CUDA, "read4", nvcc_options=list(options[1:]))
        except RuntimeError:
            return None

        def launch_torch(m, *args):
            kernel(grid=(m // 4, 1, 1), block=(warps * 32, 1, 1),
                   args=[tensor if tensor is not None else 0 for tensor in args],
                   stream=torch.cuda.current_stream(device))

        return launch_torch
    read4 = cp.RawKernel(_HC_READ4_CUDA, "read4", options=options)
    try:
        read4.compile()
    except cp.cuda.compiler.CompileException:
        return None

    run_read = _pointer_kernel(cp, read4, warps * 32)

    def launch(m, *args):
        stream = torch.cuda.current_stream(device).cuda_stream
        pointers = tuple(x.data_ptr() if x is not None else 0 for x in args)
        run_read(m // 4, 1, stream, pointers)

    return launch


@triton.jit
def _hc_streams(X, row, cols, N: tl.constexpr, D: tl.constexpr, EXPANDED: tl.constexpr):
    if EXPANDED:
        x = tl.load(X + row * D + cols, cols < D, 0.0)
        return (x, x, x, x)
    streams = ()
    for j in tl.static_range(N):
        x = tl.load(X + (row * N + j) * D + cols, cols < D, 0.0)
        streams += (x,)
    return streams


@triton.jit
def _hc_pre_read(streams, PRE, row, N: tl.constexpr, BD: tl.constexpr):
    """Reconstruct the FP32 read from the same streams used for the pre gradients."""
    if N == 4:
        gates = _hc_gate4(PRE + row * 4)
    else:
        gates = ()
        for j in tl.static_range(N):
            gates += (tl.load(PRE + row * N + j),)
    h = tl.zeros((BD,), tl.float32)
    for j in tl.static_range(N):
        p = tl.broadcast_to(gates[j], (BD,))
        h = tl.fma(streams[j].to(tl.float32), p, h)
    return h


@triton.jit
def _hc_read_fwd_kernel(
    STREAMS, PRE, RSTD_H, OUT, EPS,
    N: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, PRE_NORM: tl.constexpr, EXPANDED: tl.constexpr,
):
    """Start at the rows most recently accessed by the stream projection."""
    row = (tl.num_programs(0) - 1 - tl.program_id(0)).to(tl.int64)
    cols = tl.arange(0, BD)
    streams = _hc_streams(STREAMS, row, cols, N, D, EXPANDED)
    h = _hc_pre_read(streams, PRE, row, N, BD)
    if PRE_NORM:
        r = tl.rsqrt(tl.sum(h * h, axis=0) * (1.0 / D) + EPS)
        tl.store(RSTD_H + row, r)
        h *= r
    tl.store(OUT + row * D + cols, h, cols < D)


@triton.jit
def _hc_per_stream_norm_proj_fwd_kernel(
    X, PAIRS, LOGITS, RSTD, STATIC_A, STATIC_B, SCALE_A, SCALE_B, PRE, RES_T, BETA,
    M_N, EPS,
    D: tl.constexpr, C: tl.constexpr,
    BM: tl.constexpr, BD: tl.constexpr, BC: tl.constexpr, EXPANDED: tl.constexpr,
):
    """Compute stream scales, projections and all deferred gates in one pass."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * BM + tl.arange(0, BM)
    live = rows < M_N
    c_offs = tl.arange(0, BC)

    # A zero-stride stream dimension needs just one projection per token.
    REPEATS: tl.constexpr = (C - 2) if EXPANDED else 1
    PM: tl.constexpr = BM // REPEATS
    x_rows = pid_m * PM + tl.arange(0, PM)
    x_live = x_rows * REPEATS < M_N
    # The two projections fit in one 16-column MMA tile for N=2 and N=4.
    pair_cols = tl.arange(0, 2 * BC)
    dots = tl.zeros((PM, 2 * BC), dtype=tl.float32)
    ss = tl.zeros((PM,), dtype=tl.float32)
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        x_mask = x_live[:, None] & (cols < D)[None, :]
        x = tl.load(X + x_rows[:, None] * D + cols[None, :], mask=x_mask, other=0.0).to(tl.bfloat16)
        xf = x.to(tl.float32)
        ss += tl.sum(xf * xf, axis=1)
        w = tl.load(PAIRS + cols[:, None] * (2 * BC) + pair_cols[None, :], (cols < D)[:, None], 0.0)
        dots = tl.dot(x, w, dots, out_dtype=tl.float32)

    main, correction = tl.split(tl.reshape(dots, (PM, BC, 2)))
    acc = main + correction
    rstd = tl.rsqrt(ss * (1.0 / D) + EPS)
    if EXPANDED:
        acc = tl.reshape(tl.broadcast_to(acc[:, None, :], (PM, REPEATS, BC)), (BM, BC))
        rstd = tl.reshape(tl.broadcast_to(rstd[:, None], (PM, REPEATS)), (BM,))
    tl.store(RSTD + rows, rstd, mask=live)
    # Save only the aligned normalized logits. Backward regenerates tanh from
    # these values and needs neither the raw projection nor separate gate saves.
    logits = acc * rstd[:, None]
    tl.store(LOGITS + rows[:, None] * BC + c_offs[None, :], logits, live[:, None])

    # Columns [pre, mix_0 ... mix_{N-1}, beta] share the same normalization.
    N: tl.constexpr = C - 2
    j = rows % N
    cols = c_offs[None, :]
    alpha_mask = cols < N + 1
    beta_mask = cols == N + 1
    g = libdevice.tanh(logits)
    a = tl.load(STATIC_A + j[:, None] * (N + 1) + cols, alpha_mask, 0.0)
    b = tl.load(STATIC_B + j)[:, None]
    scales = tl.where(beta_mask, tl.load(SCALE_B), tl.load(SCALE_A))
    value = libdevice.mul_rn(g, tl.broadcast_to(scales, (BM, BC))) + tl.where(beta_mask, b, a)
    row_offsets = tl.broadcast_to(rows[:, None], (BM, BC))
    tl.store(BETA + row_offsets, value, live[:, None] & beta_mask)
    tl.store(PRE + row_offsets, value, live[:, None] & (cols == 0))
    # Transpose the mixing matrix for the deferred write.
    dst = (rows // N) * (N * N) + j
    tl.store(RES_T + dst[:, None] + (cols - 1) * N, value,
             live[:, None] & (cols > 0) & alpha_mask)


@triton.jit
def _hc_bwd_pre_kernel(
    X, G_H, PRE, RSTD_H, MEAN_GH, D_PRE,
    N: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, PRE_NORM: tl.constexpr, EXPANDED: tl.constexpr,
):
    """Reuse each token's RMSNorm gradient for all N pre-read dot products."""
    # End with the rows consumed first by the projection gradient kernel.
    row = (tl.num_programs(0) - 1 - tl.program_id(0)).to(tl.int64)
    cols = tl.arange(0, BD)
    offs = row * D + cols
    streams = _hc_streams(X, row, cols, N, D, EXPANDED)
    g = tl.load(G_H + offs, cols < D, 0.0).to(tl.float32)
    if PRE_NORM:
        r = tl.load(RSTD_H + row)
        nh = _hc_pre_read(streams, PRE, row, N, BD) * r
        mean = tl.sum(g * nh, axis=0) * (1.0 / D)
        g = r * (g - nh * mean)
        tl.store(MEAN_GH + row, mean)

    for j in tl.static_range(N):
        tl.store(D_PRE + row * N + j, tl.sum(g * streams[j].to(tl.float32), axis=0))


@triton.jit
def _hc_bwd_gate_kernel(
    D_PRE, G_RES_T, G_BETA, A_SCALE, B_SCALE, LOGITS, RSTD,
    G_SCALED, COEFF, PARAMS, M_N,
    N: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
    BM: tl.constexpr, BC: tl.constexpr, FULL: tl.constexpr,
):
    """Backpropagate through tanh and RMS scaling, reducing gate parameters per tile."""
    pid = tl.program_id(0)
    if not FULL:
        pid = pid.to(tl.int64)
    rows = pid * (BM * N) + tl.arange(0, BM * N)
    cols = tl.arange(0, BC)
    live = tl.full((BM * N,), True, tl.int1) if FULL else rows < M_N
    dp = tl.load(D_PRE + rows, live, 0.0)
    db = tl.load(G_BETA + rows, live, 0.0)
    # res_t[token, i, j] is alpha[token, j, i + 1].
    if FULL and N == 4:
        off = rows // 4 * 16 + rows % 4
        g0 = tl.load(G_RES_T + off)
        g1 = tl.load(G_RES_T + off + 4)
        g2 = tl.load(G_RES_T + off + 8)
        g3 = tl.load(G_RES_T + off + 12)
        # Interleave the columns into [dp, g0, g1, g2, g3, 0, 0, 0].
        z = tl.full((BM * N,), 0., tl.float32)
        even = tl.join(tl.join(dp, g3), tl.join(g1, z))
        odd = tl.join(tl.join(g0, z), tl.join(g2, z))
        da = tl.reshape(tl.join(even, odd), (BM * N, BC))
    else:
        res_off = ((rows // N * N)[:, None] + cols[None, :] - 1) * N + (rows % N)[:, None]
        dr = tl.load(G_RES_T + res_off, live[:, None] & (cols[None, :] > 0) & (cols[None, :] <= N), 0.0)
        da = tl.where(cols[None, :] == 0, dp[:, None], dr)
    offs = rows[:, None] * BC + cols[None, :]
    logits = tl.load(LOGITS + offs, live[:, None], 0.0)
    gates = libdevice.tanh(logits)
    beta_col = cols[None, :] == N + 1
    upstream = tl.where(beta_col, db[:, None] * tl.load(B_SCALE), da * tl.load(A_SCALE))
    dlog = upstream * (1.0 - gates * gates)
    r = tl.load(RSTD + rows, live, 0.0)
    dot = tl.sum(dlog * logits, axis=1)
    # Zero padded columns allow aligned, vectorized loads in both dot products.
    tl.store(G_SCALED + rows[:, None] * BC + cols[None, :],
             (dlog * r[:, None]).to(tl.bfloat16), live[:, None])
    tl.store(COEFF + rows, -r * r * (1.0 / D) * dot, live)

    # Reduce the static parameter gradients directly into their FP32 spans.
    streams = tl.arange(0, N)
    sa = tl.sum(tl.reshape(da, (BM, N, BC)), axis=0)
    sb = tl.sum(tl.reshape(db, (BM, N)), axis=0)
    tl.atomic_add(PARAMS + streams[:, None] * (N + 1) + cols[None, :], sa, cols[None, :] <= N, sem="relaxed")
    tl.atomic_add(PARAMS + N * (N + 1) + streams, sb, sem="relaxed")
    tl.atomic_add(PARAMS + N * C, tl.sum(da * gates), sem="relaxed")
    db_scale = tl.sum(db * tl.sum(tl.where(beta_col, gates, 0.0), axis=1))
    tl.atomic_add(PARAMS + N * C + 1, db_scale, sem="relaxed")


@triton.jit
def _hc_bwd_dx_add_dproj_kernel(
    X, G_SCALED, W_CAT, COEFF, PRE, G_H, RSTD_H, MEAN_GH, G_PASS, MIX, D_STREAMS, D_WCAT,
    M_N, N: tl.constexpr, D: tl.constexpr, C: tl.constexpr, GC: tl.constexpr,
    BM: tl.constexpr, BD: tl.constexpr, BC: tl.constexpr, CHUNK_M: tl.constexpr,
    PRE_NORM: tl.constexpr, EXPANDED: tl.constexpr, FULL: tl.constexpr, G_SUM: tl.constexpr, GROUP_M: tl.constexpr,
):
    """Combine all three input-gradient paths and accumulate the weight gradient."""
    # Aligned tiles in the signed 32-bit index range need no edge masks.
    pid_d = tl.program_id(0)
    pid_c = tl.program_id(1)
    if not FULL:
        pid_d = pid_d.to(tl.int64)
        pid_c = pid_c.to(tl.int64)
    cols = pid_d * BD + tl.arange(0, BD)
    c_offs = tl.arange(0, BC)
    d_mask = tl.full((BD,), True, tl.int1) if FULL else cols < D
    c_mask = c_offs < C
    w_mask = d_mask[:, None] & c_mask[None, :]
    w = tl.load(W_CAT + cols[:, None] * C + c_offs[None, :], mask=w_mask, other=0.0).to(tl.bfloat16)
    wt = tl.trans(w)
    dw_acc = tl.zeros((BD, BC), dtype=tl.float32)

    # Interleave successive stream tiles across programs to consume nearby
    # rows of X and G_H together before advancing to the next group.
    if GROUP_M > 1:
        # Keep normalized tiles in bounded groups, giving the RMS gradient
        # and stream loads a short reuse distance within the SM wave.
        m_start = (pid_c % GROUP_M) * BM + (pid_c // GROUP_M) * (GROUP_M * CHUNK_M * BM)
        m_step = GROUP_M * BM
    elif FULL and not PRE_NORM:
        m_start = pid_c * BM
        m_step = tl.num_programs(1) * BM
    else:
        m_start = pid_c * (BM * CHUNK_M)
        m_step = BM
    # Group rows by stream inside a tile, so lanes can reuse the same token
    # gradient across all N streams without N copies of the global load.
    BT: tl.constexpr = BM // N
    slot = tl.arange(0, BM)
    for cm in range(CHUNK_M):
        start = m_start + cm * m_step
        rows = start + (slot % BT) * N + slot // BT
        x_rows = rows // N if EXPANDED else rows
        live = tl.full((BM,), True, tl.int1) if FULL else rows < M_N
        x_mask = live[:, None] & d_mask[None, :]
        g_mask = live[:, None] & (c_offs[None, :] < GC)
        x = tl.load(X + x_rows[:, None] * D + cols[None, :], mask=x_mask, other=0.0).to(tl.bfloat16)
        gs = tl.load(G_SCALED + rows[:, None] * GC + c_offs[None, :], mask=g_mask, other=0.0).to(tl.bfloat16)
        coeff = tl.load(COEFF + rows, mask=live, other=0.0)[:, None]
        dw_acc = tl.dot(tl.trans(x), gs, dw_acc, out_dtype=tl.float32)
        dx = tl.fma(x.to(tl.float32), tl.broadcast_to(coeff, (BM, BD)), tl.dot(gs, wt, out_dtype=tl.float32))
        pre = tl.load(PRE + rows, mask=live, other=0.0)
        tokens = start // N + tl.arange(0, BT)
        h_offs = tokens[:, None] * D + cols[None, :]
        h_live = tl.full((BT,), True, tl.int1) if FULL else tokens * N < M_N
        h_mask = h_live[:, None] & d_mask[None, :]
        gh = tl.load(G_H + h_offs, h_mask, 0.0).to(tl.float32)
        if PRE_NORM:
            # Recover the token gradient from the saved scalar statistic.
            r = tl.load(RSTD_H + tokens, h_live, 0.0)[:, None]
            mean = tl.load(MEAN_GH + tokens, h_live, 0.0)[:, None]
            # The stream-major tile also contains every term in the FP32 read.
            mixed = pre[:, None] * x.to(tl.float32)
            nh = tl.sum(tl.reshape(mixed, (N, BT, BD)), axis=0) * r
            gh = r * (gh - nh * mean)
        gh = tl.reshape(tl.broadcast_to(gh[None, :, :], (N, BT, BD)), (BM, BD))
        if G_PASS is None:
            gp = tl.zeros((BM, BD), tl.bfloat16)
        elif MIX is None:
            gp = tl.load(G_PASS + rows[:, None] * D + cols[None, :], x_mask, 0.0)
        else:
            # Apply the transpose of the 4x4 mix while each lane owns all
            # four stream fragments. Each output gradient is loaded once.
            gate = MIX + (rows // 4) * 16 + slot // BT
            if G_SUM:
                shared = tl.load(G_PASS + h_offs, h_mask, 0.).to(tl.float32)
            elif not PRE_NORM:
                g = tl.load(G_PASS + rows[:, None] * D + cols[None, :], x_mask, 0.).to(tl.float32)
            for i in tl.static_range(4):
                if G_SUM:
                    gi = shared
                elif PRE_NORM:
                    # Reuse the token layout of the normalized read.
                    offs = (tokens[:, None] * 4 + i) * D + cols[None, :]
                    gi = tl.load(G_PASS + offs, h_mask, 0.).to(tl.float32)
                else:
                    # Select a single stream in the vectorized load layout.
                    # A direct split redistributes whole tiles via shared memory.
                    selected = tl.where(slot[:, None] // BT == i, g, 0.)
                    gi = tl.sum(tl.reshape(selected, (4, BT, BD)), axis=0)
                gi = tl.reshape(tl.broadcast_to(gi[None, :, :], (4, BT, BD)), (BM, BD))
                a = tl.load(gate + 4 * i, live, 0.).to(tl.bfloat16).to(tl.float32)
                if i == 0:
                    acc = a[:, None] * gi
                else:
                    acc = tl.fma(tl.broadcast_to(a[:, None], (BM, BD)), gi, acc)
            gp = acc.to(tl.bfloat16)
        # Retain the BF16 boundaries of the pre-read gradient and residual add.
        d_read = (pre[:, None] * gh).to(tl.bfloat16)
        prev = (d_read + gp).to(tl.float32)
        tl.store(D_STREAMS + rows[:, None] * D + cols[None, :], (prev + dx).to(tl.bfloat16), mask=x_mask)

    # Accumulate directly into contiguous alpha and beta spans so autograd
    # can keep the two gradients without copying strided views.
    dw_off = tl.where(c_offs[None, :] == C - 1,
                      D * (C - 1) + cols[:, None],
                      cols[:, None] * (C - 1) + c_offs[None, :])
    tl.atomic_add(D_WCAT + dw_off, dw_acc, mask=w_mask, sem="relaxed")


# Plain reads can produce dPre and the gate derivatives with one warp
# per token. Either pass the results directly to a second set of warps
# or stage them in global memory for a separate projection kernel.
_HC_PRE4_CUDA = r"""
#if PIPE
// Eight tokens of X and dH in 128-bit vectors, plus the scaled
// projection gradients and the normalization coefficients.
struct Tile {
    uint4 x[4*D], h[D];
    bf gs[256];
    float cf[32];
};

// Every warp arrives exactly once per tile. Producers publish the new
// tile while consumers release the opposite buffer for the next step.
__device__ __forceinline__ void exchange_tile() {
    asm volatile("barrier.sync 1;" ::: "memory");
}
#endif

__device__ __forceinline__ float sum_warp(float v) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) v += __shfl_xor_sync(0xffffffff, v, i);
    return v;
}

#if PIPE
__device__ __forceinline__ void produce(
    Tile &buf, int token, int s, float &su, float &sc,
#else
extern "C" __global__ void pre4(
#endif
    const uint4 * __restrict__ x, const uint4 * __restrict__ dh,
    const float * __restrict__ dr, const float * __restrict__ db,
    const float * __restrict__ as, const float * __restrict__ bs,
    const float * __restrict__ logits, const float * __restrict__ rstd
#if !PIPE
    , bf * __restrict__ scaled, float * __restrict__ coeff, float * __restrict__ dw
#endif
) {
#if PIPE
    const int lane = threadIdx.x % 32;
    bf *scaled = buf.gs + s*32;
    float *coeff = buf.cf + s*4;
#else
    const int lane = threadIdx.x, token = gridDim.x - 1 - blockIdx.x;
    scaled += token * 32;
    coeff += token * 4;
#endif
    const int stream = lane / 8, row = token * 4 + stream, k = lane % 8;
    const float l = logits[token*32 + lane], r = rstd[row];
    const float grad = k == 5 ? db[row] : dr[token*16 + ((k+3)%4)*4 + stream];
    const float scale = k == 5 ? *bs : *as;
    float dp[4][2] = {};
    #pragma unroll
    for (int i=0; i<D/256; ++i) {
        uint4 h = dh[token*(D/8) + i*32 + lane];
#if PIPE
        // A consumer warp reads four vectors per token. Alternate bank
        // groups for adjacent tokens to avoid shared memory conflicts.
        int off = i*32 + (lane ^ ((s%2)*4));
        buf.h[s*(D/8) + off] = h;
#endif
        #pragma unroll
        for (int p=0; p<4; ++p) {
            uint4 v = x[(4*token+p)*(D/8) + i*32 + lane];
#if PIPE
            buf.x[(4*s+p)*(D/8) + off] = v;
#endif
            #pragma unroll
            for (int j=0; j<8; ++j)
                dp[p][j%2] += __bfloat162float(reinterpret_cast<bf*>(&h)[j])
                           * __bfloat162float(reinterpret_cast<bf*>(&v)[j]);
        }
    }
    // Use the high two lane bits for the four streams after reduction.
    float pair[2];
    #pragma unroll
    for (int p=0; p<2; ++p) {
        float a = dp[p][0] + dp[p][1], b = dp[p+2][0] + dp[p+2][1];
        float other = __shfl_xor_sync(0xffffffff, lane < 16 ? b : a, 16);
        pair[p] = (lane < 16 ? a : b) + other;
    }
    float other = __shfl_xor_sync(0xffffffff, lane & 8 ? pair[0] : pair[1], 8);
    float dot = (lane & 8 ? pair[1] : pair[0]) + other;
    #pragma unroll
    for (int i=4; i; i>>=1) dot += __shfl_xor_sync(0xffffffff, dot, i);

    // One lane per logit. Columns 6 and 7 are padding for the MMAs.
    const float gate = tanhf(l);
    const float upstream = !k ? dot : (k < 6 ? grad : 0.f);
    const float dl = (upstream*scale)*(1.f - __fmul_rn(gate,gate));
    float z = dl*l;
    #pragma unroll
    for (int i=4; i; i>>=1) z += __shfl_xor_sync(0xffffffff, z, i);
    scaled[lane] = __float2bfloat16_rn(dl*r);
    if (!k) coeff[stream] = ((-r*r)*(1.f/D))*z;
#if PIPE
    su += upstream;
    sc += upstream*gate;
#else
    const float da_scale = sum_warp(k<5 ? upstream*gate : 0.f);
    const float db_scale = sum_warp(k==5 ? upstream*gate : 0.f);
    float *dst = dw + 6*D + 32 + (token%128)*32;
    if (k<6) atomicAdd(dst+(k==5 ? 20+stream : stream*5+k),upstream);
    if (lane==0) atomicAdd(dst+24,da_scale);
    if (lane==1) atomicAdd(dst+25,db_scale);
#endif
}
"""


# For the four-stream case, map one warp to eight tokens. Each lane
# owns all four streams for a vector of adjacent channels. The same
# BF16 fragments supply the K8 gradient and, after a register transpose,
# the K16 contributions to the weight gradient.
_HC_GRAD4_CUDA = r"""
__device__ __forceinline__ unsigned transpose8(unsigned v) {
    unsigned y;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(v));
    return y;
}

__device__ __forceinline__ float4 product(unsigned a0, unsigned a1, unsigned b) {
    float4 d = {};
    asm("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a0), "r"(a1), "r"(b));
    return d;
}

__device__ __forceinline__ void accumulate(unsigned a, unsigned b, unsigned c, unsigned d,
                                            unsigned g0, unsigned g1, float4 &s) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(s.x), "+f"(s.y), "+f"(s.z), "+f"(s.w)
        : "r"(a), "r"(b), "r"(c), "r"(d), "r"(g0), "r"(g1));
}

#if PIPE
extern "C" __global__ void __launch_bounds__(32*WARPS, 1) grad4(
    const uint4* __restrict__ x, const uint4* __restrict__ dh,
    const float* __restrict__ dr, const float* __restrict__ db,
    const float* __restrict__ as, const float* __restrict__ bs,
    const float* __restrict__ logits, const float* __restrict__ rstd,
    const bf* __restrict__ weight, const float* __restrict__ pre,
    const bf* __restrict__ gp, const float* __restrict__ mix,
    bf* __restrict__ dx, float* __restrict__ dw
) {
    extern __shared__ Tile buffers[];
    constexpr int PRODUCERS = 4;
    const int warp = threadIdx.x / 32;
    if (warp < PRODUCERS) {
        // Two tokens per warp. Each lane retains its static and scale
        // gradients across tiles, reducing just once at the end.
        float su = 0.f, sc = 0.f;
        const int lane = threadIdx.x % 32, k = lane % 8, st = lane / 8;
        #pragma unroll 1
        for (int it = 0; it < STEPS; ++it) {
            #pragma unroll 1
            for (int s = warp; s < 8; s += PRODUCERS) {
                int token = (blockIdx.y + it*gridDim.y)*8 + s;
                produce(buffers[it%2], token, s, su, sc, x, dh, dr, db, as, bs, logits, rstd);
            }
            exchange_tile();
        }
        float a = sum_warp(k < 5 ? sc : 0.f);
        float b = sum_warp(k == 5 ? sc : 0.f);
        if (k < 6) atomicAdd(dw + 6*D + (k == 5 ? 20+st : st*5+k), su);
        if (lane == 0) atomicAdd(dw + 6*D + 24, a);
        if (lane == 1) atomicAdd(dw + 6*D + 25, b);
        return;
    }
    const int warp_d = warp - PRODUCERS;
#else
extern "C" __global__ void __launch_bounds__(32*WARPS, MIN_BLOCKS) grad4(
    const bf* __restrict__ x, const bf* __restrict__ gs, const bf* __restrict__ weight,
    const float* __restrict__ coeff, const float* __restrict__ pre, const bf* __restrict__ gh,
    const float* __restrict__ rh, const float* __restrict__ mean,
    const bf* __restrict__ gp, const float* __restrict__ mix,
    bf* __restrict__ dx, float* __restrict__ dw
) {
    const int warp_d = blockIdx.x * WARPS + threadIdx.x / 32;
#endif
    using Vec = uint4;
    constexpr int V = 16;
    constexpr int WIDTH = 4 * V, PAIRS = V/2;
    const int lane = threadIdx.x % 32, row = lane / 4, pair = lane % 4;
    const int chan = warp_d * WIDTH;
    const int col = chan + pair * 8;
    unsigned w[PAIRS];
    float4 sums[V/4] = {};
    #pragma unroll
    for (int k = 0; k < PAIRS; ++k) {
        // K8 column pairs follow the order of the two vector loads below.
        int d = chan + (row / 2) * 8 + 2*(k%4) + row%2 + 32*(k/4);
        w[k] = pair < 3 ? *reinterpret_cast<const unsigned*>(weight + d*6 + pair*2) : 0u;
    }
    #pragma unroll 1
    for (int it = 0; it < STEPS; ++it) {
        int token = (blockIdx.y + it*gridDim.y) * 8 + row;
        int pos = token * 4*D + col;

        unsigned g[4], gt[4];
        float4 gates[4];
        float4 p = *reinterpret_cast<const float4*>(pre + token*4);
#if PIPE
        exchange_tile();
        Tile &buf = buffers[it%2];
        const bf *scaled = buf.gs + row*32;
        float4 r = *reinterpret_cast<const float4*>(buf.cf + row*4);
#else
        const bf *scaled = gs + token*32;
        float4 r = *reinterpret_cast<const float4*>(coeff + token*4);
#endif

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            g[i] = *reinterpret_cast<const unsigned*>(scaled + i*8 + pair*2);
            gates[i] = *reinterpret_cast<const float4*>(mix + token*16 + i*4);
            gt[i] = transpose8(g[i]);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float &a = reinterpret_cast<float*>(&gates[i])[j];
                a = __bfloat162float(__float2bfloat16_rn(a));
            }
        }
        // Each warp reuses the same gates for both 32-channel vectors.
        #pragma unroll
        for (int half = 0; half < V/8; ++half) {
            Vec xv[4], gv[4], y[4];
#if PIPE
            int off = (col/8 + half*4) ^ ((row%2)*4);
            Vec hv = buf.h[row*(D/8) + off];
#else
            Vec hv = *reinterpret_cast<const Vec*>(gh + token*D + col + half*32);
#endif
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
#if PIPE
                xv[i] = buf.x[(4*row+i)*(D/8) + off];
#else
                xv[i] = *reinterpret_cast<const Vec*>(x + pos + i*D + half*32);
#endif
                gv[i] = *reinterpret_cast<const Vec*>(gp + pos + i*D + half*32);
            }
            #pragma unroll
            for (int k = 0; k < 4; k += 2) {
                #pragma unroll
                for (int i = 0; i < 4; i += 2) {
                    // Each transposed fragment groups two tokens per lane.
                    // Two streams supply the K16 slice of the weight gradient.
                    accumulate(transpose8(reinterpret_cast<unsigned*>(&xv[i])[k]),
                               transpose8(reinterpret_cast<unsigned*>(&xv[i])[k+1]),
                               transpose8(reinterpret_cast<unsigned*>(&xv[i+1])[k]),
                               transpose8(reinterpret_cast<unsigned*>(&xv[i+1])[k+1]),
                               gt[i], gt[i+1], sums[k/2 + 2*half]);
                }
            }

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float4 a = product(g[0], g[1], w[k+half*4]), b = product(g[2], g[3], w[k+half*4]);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int v = 2*k+j;
                    float xs[4], grad[4], proj[4] = {j ? a.y : a.x, j ? a.w : a.z, j ? b.y : b.x, j ? b.w : b.z};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        xs[i] = __bfloat162float(reinterpret_cast<bf*>(&xv[i])[v]);
                        grad[i] = __bfloat162float(reinterpret_cast<bf*>(&gv[i])[v]);
                    }
                    float h = __bfloat162float(reinterpret_cast<bf*>(&hv)[v]);
#if NORM
                    {
                        // Recreate the four-term FP32 reduction without contracting the products.
                        float u = __fadd_rn(__fmul_rn(p.x, xs[0]), __fmul_rn(p.y, xs[1]));
                        u = __fadd_rn(u, __fmul_rn(p.z, xs[2]));
                        float nh = __fadd_rn(u, __fmul_rn(p.w, xs[3])) * rh[token];
                        h = rh[token] * (h - __fmul_rn(nh, mean[token]));
                    }
#endif
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float pm = 0.f;
                        #pragma unroll
                        for (int l = 0; l < 4; ++l)
                            pm = fmaf(reinterpret_cast<float*>(&gates[l])[i], grad[l], pm);
                        // Match the two BF16 gradients and BF16 addition of the read path.
                        bf prev = __hadd(__float2bfloat16_rn(pm),
                                         __float2bfloat16_rn(reinterpret_cast<float*>(&p)[i]*h));
                        float delta = fmaf(xs[i], reinterpret_cast<float*>(&r)[i], proj[i]);
                        reinterpret_cast<bf*>(&y[i])[v] = __float2bfloat16_rn(__bfloat162float(prev) + delta);
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) *reinterpret_cast<Vec*>(dx + pos + i*D + half*32) = y[i];
        }
    }
    // The first five columns are alpha and the last is beta.
    if (pair < 3) {
        #pragma unroll
        for (int k = 0; k < V/4; ++k) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int d = chan + (row / 2)*8 + 4*(k%2) + 2*(j/2) + row%2 + 32*(k/2);
                int c = pair*2 + j%2;
                atomicAdd(dw + (c == 5 ? 5*D + d : 5*d + c), reinterpret_cast<float*>(&sums[k])[j]);
            }
        }
    }
    // The grid always has at least 256 warps. Use one
    // warp per pre4 partial, handling the 26 static and scale gradients.
    if (FUSE_PRE) {
        int part = (blockIdx.y*gridDim.x + blockIdx.x)*WARPS + threadIdx.x/32;
        if (part < 128 && lane < 26)
            atomicAdd(dw + 6*D + lane, dw[6*D + 32 + part*32 + lane]);
    }
}
"""


@lru_cache(maxsize=64)
def _hc_grad4_kernel(device, d, pre_norm, steps, pipeline=False):
    """Build the optional SM90 gradient for aligned four-stream pairs."""
    if torch.cuda.get_device_capability(device)[0] != 9:
        return None
    try:
        import cupy as cp
    except ImportError:
        cp = None
    warps, min_blocks = 2, 6
    fuse_pre = not pre_norm and d % 256 == 0 and d <= 1024
    # Double buffer 8 tokens, each with 5 BF16 vectors, 32 BF16 gate
    # derivatives and 4 FP32 coefficients. Each consumer covers 64 channels.
    tile_bytes = 8 * (5 * d * 2 + 32 * 2 + 4 * 4)
    if pipeline:
        if torch.cuda.get_device_properties(device).shared_memory_per_block_optin < 2 * tile_bytes:
            return None
        warps = 4 + d // 64
    options = (
        "-std=c++17", f"-DD={d}", f"-DWARPS={warps}", f"-DNORM={int(pre_norm)}",
        f"-DMIN_BLOCKS={min_blocks}", f"-DSTEPS={steps}", f"-DPIPE={int(pipeline)}",
        f"-DFUSE_PRE={int(fuse_pre and not pipeline)}",
    )
    source = "#include <cuda_bf16.h>\nusing bf = __nv_bfloat16;\n"
    if fuse_pre:
        source += _HC_PRE4_CUDA
    source += _HC_GRAD4_CUDA
    if cp is None:
        compile_kernel = getattr(torch.cuda, "_compile_kernel", None)
        if compile_kernel is None or not pre_norm or pipeline:
            return None
        try:
            kernel = compile_kernel(source, "grad4", nvcc_options=list(options[1:]))
        except RuntimeError:
            return None

        def launch_torch(m, tensors, gates):
            kernel(grid=(d // (64 * warps), m // (8 * steps), 1), block=(warps * 32, 1, 1),
                   args=[tensor if tensor is not None else 0 for tensor in tensors],
                   stream=torch.cuda.current_stream(device))

        return launch_torch, False
    module = cp.RawModule(code=source, options=options)
    try:
        grad4 = module.get_function("grad4")
        pre4 = module.get_function("pre4") if fuse_pre and not pipeline else None
    except cp.cuda.compiler.CompileException:
        return None

    if pipeline:
        grad4.max_dynamic_shared_size_bytes = 2 * tile_bytes
        run_pipe = _pointer_kernel(cp, grad4, warps * 32, 2 * tile_bytes)

        def launch_pipe(m, tensors, gates):
            stream = torch.cuda.current_stream(device).cuda_stream
            pointers = tuple(x.data_ptr() for x in (*tensors[:2], *gates, *tensors[2:]))
            run_pipe(1, m // (8 * steps), stream, pointers)

        return launch_pipe, True

    run_grad = _pointer_kernel(cp, grad4, warps * 32)
    run_pre = _pointer_kernel(cp, pre4, 32) if fuse_pre else None

    def launch(m, tensors, gates):
        stream = torch.cuda.current_stream(device).cuda_stream
        pointers = tuple(x.data_ptr() if x is not None else 0 for x in tensors)
        if fuse_pre:
            x, gs, coeff, gh, dw = pointers[0], pointers[1], pointers[3], pointers[5], pointers[-1]
            gate_ptrs = tuple(x.data_ptr() for x in gates)
            run_pre(m, 1, stream, (x, gh, *gate_ptrs, gs, coeff, dw))
        run_grad(d // (64 * warps), m // (8 * steps), stream, pointers)

    return launch, fuse_pre


def _expanded_streams(streams):
    """A single contiguous [B,T,D] tensor viewed as four logical streams."""
    return streams.shape[2] == 4 and streams.stride(2) == 0 and streams[:, :, 0].is_contiguous()


class _HcState(tuple):
    """The public tensors retain their ordinary derivatives.

    Paired writes alone use the private alias to pass the unmixed gradient
    to the read. Unpacking or rebuilding the tuple keeps plain tensor semantics.
    """

    def __new__(cls, streams, res, alias):
        state = super().__new__(cls, (streams, res))
        state._alias = alias
        return state


def _can_defer(streams):
    return streams.shape[2] == 4 and streams.shape[3] % 64 == 0 and streams.is_contiguous()


def _hc_state(streams, alias, res):
    if _can_defer(streams):
        return _HcState(streams, res, alias)
    return alias, res


class _FastHcReadPreBase(torch.autograd.Function):
    """Fused HC deferred-mix read (+ optional pre-RMSNorm), returning `(h_or_nh, streams, res_t, beta)`."""

    @staticmethod
    def forward(ctx, streams, dynamic_alpha, dynamic_beta, static_alpha, static_beta, alpha_scale, beta_scale, pre_norm: bool):
        if not can_use_hc_fast_triton(streams, dynamic_alpha, dynamic_beta):
            raise ValueError("fused HC read requires compatible CUDA BF16 streams and projections")
        if alpha_scale.numel() != 1 or beta_scale.numel() != 1:
            raise ValueError("HC scales must be scalars")
        # Broadcast only the reads. Each stream still has its own gates and gradient.
        expanded = _expanded_streams(streams)
        s_c = streams if expanded else streams.contiguous()
        b, t, n, d = s_c.shape
        m = b * t
        mn = m * n
        c = n + 2

        read4 = None
        if (
            n == 4 and not expanded and m % 4 == 0 and d % 256 == 0 and d <= 2048
            and mn * d < 2**31 and s_c.data_ptr() % 16 == 0
            and static_alpha.device == static_beta.device == alpha_scale.device == beta_scale.device == s_c.device
        ):
            read4 = _hc_read4_kernel(s_c.device, d, pre_norm)
        bc = max(8, triton.next_power_of_2(c))
        w_cat = s_c.new_empty((d, c))
        pairs = s_c.new_empty((d, 2 * bc))
        _launch(
            _hc_pack_weights_kernel, (triton.cdiv(d * bc, 128),),
            (dynamic_alpha, dynamic_beta, w_cat, pairs),
            (dynamic_alpha.stride(0), dynamic_alpha.stride(1), dynamic_beta.stride(0),
             d, c, bc, 128, read4 is not None),
            num_warps=1,
        )
        logits = s_c.new_empty((mn, bc), dtype=torch.float32)
        rstd = logits.new_empty(mn)
        as_f = alpha_scale.float()
        bs_f = beta_scale.float()
        pre = logits.new_empty((b, t, n))
        beta = pre.new_empty((b, t, n))
        res_t = logits.new_empty((b, t, n, n))
        out_h = s_c.new_empty((b, t, d))
        rstd_h = logits.new_empty(m) if pre_norm else None
        # Both projection paths consume contiguous arrays with flat offsets.
        if static_alpha.numel() != n * (n + 1) or static_beta.numel() != n:
            raise ValueError("HC static gate count does not match the number of streams")
        sa = static_alpha.float().contiguous()
        sb = static_beta.float().contiguous()
        if read4 is not None:
            read4(m, s_c, pairs, logits, rstd, sa, sb, as_f, bs_f, pre, res_t, beta, out_h, rstd_h)
        else:
            _hc_per_stream_norm_proj_fwd_kernel[(triton.cdiv(mn, 64),)](
                s_c, pairs, logits, rstd, sa, sb, as_f, bs_f, pre, res_t, beta,
                mn, _F32_EPS, D=d, C=c, BM=64, BD=128 if bc == 8 else 64, BC=bc,
                EXPANDED=expanded, num_warps=4, num_stages=3,
            )
            _hc_read_fwd_kernel[(m,)](
                s_c, pre, rstd_h, out_h, _F32_EPS, N=n, D=d,
                BD=triton.next_power_of_2(d), PRE_NORM=pre_norm, EXPANDED=expanded,
                num_warps=8 if d > 2048 else (4 if d > 1024 else 2),
            )

        ctx.expanded = expanded
        ctx.pre_norm = pre_norm
        ctx.param_shapes = static_alpha.shape, static_beta.shape, alpha_scale.shape, beta_scale.shape
        ctx.param_types = (dynamic_alpha.dtype, dynamic_beta.dtype, static_alpha.dtype,
                           static_beta.dtype, alpha_scale.dtype, beta_scale.dtype)
        mix = res_t if _can_defer(streams) else None
        if mix is not None:
            ctx.set_materialize_grads(False)
        ctx.save_for_backward(s_c, w_cat, logits, rstd, as_f, bs_f, pre, rstd_h, mix)
        return out_h, s_c, res_t, beta

    @staticmethod
    def backward(ctx, g_h, g_streams_pass, g_res_t, g_beta):
        s_c, w_cat, logits, rstd, as_f, bs_f, pre, rstd_h, mix = ctx.saved_tensors
        b, t, n, d = s_c.shape
        m = b * t
        mn = m * n
        c = n + 2

        # A consumer may use the public state without using the private
        # alias. Avoid materializing a full zero gradient for the latter.
        if g_res_t is None:
            g_res_t = torch.zeros_like(mix)
        if g_beta is None:
            g_beta = torch.zeros_like(pre)
        gh = g_h.contiguous() if g_h is not None else s_c.new_zeros((b, t, d))
        summed = mix is not None and g_streams_pass is not None and _expanded_streams(g_streams_pass)
        if g_streams_pass is not None and not summed:
            g_streams_pass = g_streams_pass.contiguous()
        mean_gh = torch.empty_like(rstd_h) if ctx.pre_norm else None
        d_streams = s_c.new_empty((b, t, n, d))
        # Each two-warp block covers 8 tokens by 128 channels per iteration.
        # Amortize weight atomics on large grids, keeping shorter reductions
        # for smaller grids so enough blocks run concurrently.
        tiles = m * d // (8 * 128)
        steps = 32 if tiles >= 512 * 32 else (8 if tiles >= 512 * 8 else 4)
        grad4 = None
        pipeline = False
        if (
            mix is not None and g_streams_pass is not None and not summed
            and tiles >= 512 and d % 128 == 0 and m % (8 * steps) == 0
            and mn * d < (1 << 31) and m // (8 * steps) <= 65535
            and s_c.data_ptr() % 16 == gh.data_ptr() % 16 == g_streams_pass.data_ptr() % 16 == 0
            and s_c.device.index == torch.cuda.current_device()
        ):
            # Enough independent eight-token groups to fill the device,
            # with eight to twelve consumer warps per block.
            pipeline = (
                not ctx.pre_norm and d % 256 == 0 and 8 <= d // 64 <= 12
                and m // (8 * steps) >= 128
            )
            grad4 = _hc_grad4_kernel(s_c.device, d, ctx.pre_norm, steps, pipeline)
        if grad4 is None:
            pipeline = False
        gate_cols = logits.shape[1]
        g_scaled = None if pipeline else s_c.new_empty((mn, gate_cols))
        coeff = None if pipeline else torch.empty_like(rstd)
        gates = None
        launch, fuse_pre = grad4 if grad4 is not None else (None, False)
        if fuse_pre:
            # One zero fill for the parameter gradients and FP32 partials.
            grads = rstd.new_zeros(d * c + (26 if pipeline else 32 + 128 * 32))
            gates = (g_res_t.contiguous(), g_beta.contiguous(), as_f, bs_f, logits, rstd)
        else:
            d_pre = pre.new_empty((b, t, n))
            _launch(
                _hc_bwd_pre_kernel, (m,),
                (s_c, gh, pre, rstd_h, mean_gh, d_pre),
                (n, d, triton.next_power_of_2(d), ctx.pre_norm, ctx.expanded),
                num_warps=8 if d > 2048 else (4 if n == 8 else 2), enable_fp_fusion=False,
            )

            block_m = 256 // n
            blocks = triton.cdiv(m, block_m)
            # Share one zero fill for the small gate gradients and the projection.
            grads = rstd.new_zeros(d * c + n * c + 2)
            params = grads[d * c:]
            full_gates = n == 4 and m % block_m == 0 and mn * gate_cols < 2**31
            _launch(
                _hc_bwd_gate_kernel, (blocks,),
                (d_pre, g_res_t.contiguous(), g_beta.contiguous(), as_f, bs_f, logits, rstd, g_scaled, coeff, params),
                (mn, n, d, c, block_m, gate_cols, full_gates),
                num_warps=8 if full_gates else 4, enable_fp_fusion=False,
            )
        if pipeline:
            launch(m, (s_c, gh, w_cat, pre, g_streams_pass, mix, d_streams, grads), gates)
        elif launch is not None:
            launch(m, (s_c, g_scaled, w_cat, coeff, pre, gh, rstd_h, mean_gh,
                       g_streams_pass, mix, d_streams, grads), gates)
            if fuse_pre:
                grads = grads[:d * c + 26]
        else:
            bm, bd = 64, 64
            # Longer per-program reductions amortize projection gradient atomics
            # once the grid has enough independent chunks to fill the SMs.
            large_grid = (mn // (bm * 16)) * triton.cdiv(d, bd) >= 1024
            chunk_m = 16 if not ctx.pre_norm and large_grid and mn % (bm * 16) == 0 else 8
            full = d % bd == 0 and mn % (bm * chunk_m) == 0 and mn * d < 2**31
            chunks = triton.cdiv(mn, bm * chunk_m)
            group_m = 32 if full and ctx.pre_norm and chunks % 32 == 0 else 1
            _launch(
                _hc_bwd_dx_add_dproj_kernel, (triton.cdiv(d, bd), chunks),
                (s_c, g_scaled, w_cat, coeff, pre, gh, rstd_h, mean_gh, g_streams_pass, mix, d_streams, grads),
                (mn, n, d, c, gate_cols, bm, bd, max(16, gate_cols), chunk_m, ctx.pre_norm, ctx.expanded, full, summed, group_m),
                num_warps=4, num_stages=1, enable_fp_fusion=False,
            )

        # Split the single FP32 gradient buffer only after submitting dX.
        da, db, sa, sb, d_alpha_scale, d_beta_scale = grads.split(
            (d * (n + 1), d, n * (n + 1), n, 1, 1)
        )
        sa_shape, sb_shape, as_shape, bs_shape = ctx.param_shapes
        result = (da.view(d, n + 1), db.view(d, 1), sa.view(sa_shape), sb.view(sb_shape),
                  d_alpha_scale.view(as_shape), d_beta_scale.view(bs_shape))
        # FP32 parameters can use the accumulated views directly.
        if ctx.param_types != (torch.float32,) * 6:
            result = tuple(g.to(dtype) for g, dtype in zip(result, ctx.param_types))
        return d_streams, *result, None


def hc_read_pre_fast(
    streams: torch.Tensor,
    dynamic_alpha: torch.Tensor,
    dynamic_beta: torch.Tensor,
    static_alpha: torch.Tensor,
    static_beta: torch.Tensor,
    alpha_scale: torch.Tensor,
    beta_scale: torch.Tensor,
):
    """Deferred-mix HC fast read returning `(layer_input, (streams, res_t), beta)`."""
    h, s_pass, res_t, beta = _FastHcReadPreBase.apply(
        streams, dynamic_alpha, dynamic_beta, static_alpha, static_beta, alpha_scale, beta_scale, False
    )
    return h, _hc_state(streams, s_pass, res_t), beta


def hc_read_pre_norm_fast(
    streams: torch.Tensor,
    dynamic_alpha: torch.Tensor,
    dynamic_beta: torch.Tensor,
    static_alpha: torch.Tensor,
    static_beta: torch.Tensor,
    alpha_scale: torch.Tensor,
    beta_scale: torch.Tensor,
):
    """Deferred-mix HC fast read + fused parameterless pre-RMSNorm returning `(nh, (streams, res_t), beta)`."""
    nh, s_pass, res_t, beta = _FastHcReadPreBase.apply(
        streams, dynamic_alpha, dynamic_beta, static_alpha, static_beta, alpha_scale, beta_scale, True
    )
    return nh, _hc_state(streams, s_pass, res_t), beta


@triton.jit
def _hc_mix4_write_kernel(
    S, R, O, W, Y, D: tl.constexpr, BD: tl.constexpr, REDUCE: tl.constexpr, EXPANDED: tl.constexpr,
):
    """Mix four source streams and write a tile of the next state or its final sum."""
    blocks: tl.constexpr = tl.cdiv(D, BD)
    row = (tl.program_id(0) // blocks).to(tl.int64)
    cols = (tl.program_id(0) % blocks) * BD + tl.arange(0, BD)
    live = cols < D
    base = row * (4 * D) + cols
    if EXPANDED:
        s0 = tl.load(S + row * D + cols, live, 0.).to(tl.float32)
        s1, s2, s3 = s0, s0, s0
    else:
        s0 = tl.load(S + base, live, 0.).to(tl.float32)
        s1 = tl.load(S + base + D, live, 0.).to(tl.float32)
        s2 = tl.load(S + base + 2 * D, live, 0.).to(tl.float32)
        s3 = tl.load(S + base + 3 * D, live, 0.).to(tl.float32)
    out = tl.load(O + row * D + cols, live, 0.).to(tl.float32)
    if REDUCE:
        total = tl.zeros((BD,), tl.float32)
    weights = _hc_gate4(W + row * 4)
    for i in tl.static_range(4):
        r0, r1, r2, r3 = _hc_gate4(R + row * 16 + i * 4, True)
        w = weights[i]
        # The plain tuple path rounds the einsum, then applies the FP32 write.
        mixed = _bf(r0 * s0 + r1 * s1 + r2 * s2 + r3 * s3)
        y = (mixed + w * out).to(tl.bfloat16)
        if REDUCE:
            total += y.to(tl.float32)
        else:
            tl.store(Y + base + i * D, y, live)
    if REDUCE:
        tl.store(Y + row * D + cols, total, live)


@triton.jit
def _hc_reduce_pair(a, b, lane, BIT: tl.constexpr):
    # At this step the lower lanes keep the sum for a, the upper for b.
    hi = (lane & BIT) != 0
    keep = tl.where(hi, b, a)
    send = tl.where(hi, a, b)
    return keep + tl.gather(send, lane ^ BIT, axis=0)


@triton.jit
def _hc_reduce_four(a, b, c, d, lane, BIT: tl.constexpr):
    ac = _hc_reduce_pair(a, c, lane, BIT)
    bd = _hc_reduce_pair(b, d, lane, BIT)
    return _hc_reduce_pair(ac, bd, lane, BIT // 2)


@triton.jit
def _hc_mix4_write_bwd_kernel(
    S, R, O, W, G, DS, DR, DO, DW,
    D: tl.constexpr, BD: tl.constexpr, REDUCE: tl.constexpr,
    NEED_S: tl.constexpr, NEED_R: tl.constexpr, NEED_O: tl.constexpr, NEED_W: tl.constexpr,
    EXPANDED: tl.constexpr, PACKED: tl.constexpr,
):
    """Each warp accumulates the distinct gate gradients for one token in channel tiles."""
    row = tl.program_id(0).to(tl.int64)
    # The five columns correspond to the four input streams and the sublayer output.
    # Keep one FP32 partial per dot product per lane until all D channels are processed.
    # The final sum distributes a single gradient to all four outputs.
    NG: tl.constexpr = 1 if REDUCE else 4
    dots = ()
    for k in tl.static_range(5 * NG):
        dots += (tl.zeros((32,), tl.float32),)

    if NEED_S:
        matrix = ()
        for i in tl.static_range(4):
            matrix += (_hc_gate4(R + row * 16 + i * 4, True),)
    if NEED_O:
        weights = _hc_gate4(W + row * 4)

    # Overlap loads from consecutive tiles when the width has even pairs.
    unroll: tl.constexpr = 2 if (PACKED and D % (2 * BD) == 0) else 1
    for block in tl.range(0, D, BD, loop_unroll_factor=unroll):
        cols = block + tl.arange(0, BD)
        live = cols < D
        base = row * (4 * D) + cols
        if REDUCE:
            g0 = tl.load(G + row * D + cols, live, 0.).to(tl.float32)
            g1, g2, g3 = g0, g0, g0
        else:
            g0 = tl.load(G + base, live, 0.).to(tl.float32)
            g1 = tl.load(G + base + D, live, 0.).to(tl.float32)
            g2 = tl.load(G + base + 2 * D, live, 0.).to(tl.float32)
            g3 = tl.load(G + base + 3 * D, live, 0.).to(tl.float32)
        partials = ()
        for j in tl.static_range(5):
            if j < 4 and NEED_S:
                ds = matrix[0][j] * g0 + matrix[1][j] * g1 + matrix[2][j] * g2 + matrix[3][j] * g3
                tl.store(DS + base + j * D, ds, live)
            if j == 4 and NEED_O:
                do = g0 * weights[0] + g1 * weights[1] + g2 * weights[2] + g3 * weights[3]
                tl.store(DO + row * D + cols, do, live)

            # All copies of a broadcast input have identical gate dot products.
            if ((j < 4 and NEED_R) and (not EXPANDED or j == 0)) or (j == 4 and NEED_W):
                if j < 4:
                    src = row * D + cols if EXPANDED else base + j * D
                    x = tl.load(S + src, live, 0.).to(tl.float32)
                else:
                    x = tl.load(O + row * D + cols, live, 0.).to(tl.float32)
                for i in tl.static_range(NG):
                    p = (g0, g1, g2, g3)[i] * x
                    partials += (dots[NG * j + i] + tl.sum(tl.reshape(p, (32, BD // 32)), 1),)
            else:
                for i in tl.static_range(NG):
                    partials += (dots[NG * j + i],)
        dots = partials

    if PACKED:
        # Each lane begins with 20 FP32 partials. Reduce the lanes in the
        # same XOR order as tl.sum, packing the i and j indices into their
        # vacated lane bits for one coalesced write per gradient tensor.
        lane = tl.arange(0, 32)
        packed = ()
        for j in tl.static_range(5):
            packed += (_hc_reduce_four(dots[4 * j], dots[4 * j + 1], dots[4 * j + 2], dots[4 * j + 3], lane, 16),)
        dr = _hc_reduce_four(packed[0], packed[1], packed[2], packed[3], lane, 4)
        dr += tl.gather(dr, lane ^ 1, axis=0)
        dw = packed[4]
        for k in tl.static_range(3):
            dw += tl.gather(dw, lane ^ (4 >> k), axis=0)
        tl.store(DR + row * 16 + lane // 2, dr, lane % 2 == 0)
        tl.store(DW + row * 4 + lane // 8, dw, lane % 8 == 0)
    else:
        for j in tl.static_range(5):
            for i in tl.static_range(4):
                if j < 4 and NEED_R:
                    dot = dots[i % NG] if EXPANDED else dots[NG * j + i % NG]
                    tl.store(DR + row * 16 + i * 4 + j, tl.sum(dot, 0))
                if j == 4 and NEED_W:
                    tl.store(DW + row * 4 + i, tl.sum(dots[NG * j + i % NG], 0))


class _HcMixWrite(torch.autograd.Function):
    """Keep ordinary tuple gradients, including the derivative of the residual map."""

    @staticmethod
    def forward(ctx, streams, res, output, weights, reduce, defer):
        b, t, _, d = streams.shape
        y = output.new_empty((b, t, d) if reduce else (b, t, 4, d))
        # Consecutive programs cover neighboring tiles of one token. For
        # aligned widths use 8 BF16 channels per thread (128-bit transfers).
        bd = 512 if d % 512 == 0 else min(256, triton.next_power_of_2(d))
        _launch(
            _hc_mix4_write_kernel, (b * t * triton.cdiv(d, bd),),
            (streams, res, output, weights, y),
            (d, bd, reduce, streams.stride(2) == 0),
            num_warps=2 if bd >= 512 else 1,
        )
        ctx.reduce = reduce
        ctx.defer = defer
        ctx.save_for_backward(streams, res, output, weights)
        return y

    @staticmethod
    def backward(ctx, g):
        streams, res, output, weights = ctx.saved_tensors
        b, t, _, d = streams.shape
        need_s, need_r, need_o, need_w, _, _ = ctx.needs_input_grad
        g = g.contiguous()
        need_s = need_s and not ctx.defer
        ds = torch.empty_like(streams, memory_format=torch.contiguous_format) if need_s else None
        dr = res.new_empty((b, t, 4, 4)) if need_r else None
        do = output.new_empty((b, t, d)) if need_o else None
        dw = weights.new_empty((b, t, 4)) if need_w else None
        # The packed specialization benefits from full vector loads. Keep
        # scalar and partial-tile layouts on the ordinary reduction path.
        packed = (
            ctx.defer and not ctx.reduce and need_r and need_w and d % 256 == 0
            and hasattr(tl, "gather") and (streams.data_ptr() | output.data_ptr() | g.data_ptr()) % 16 == 0
        )
        _launch(
            _hc_mix4_write_bwd_kernel, (b * t,),
            (streams, res, output, weights, g, ds, dr, do, dw),
            (d, 256 if d % 256 == 0 else 128, ctx.reduce, need_s, need_r, need_o, need_w, streams.stride(2) == 0,
             packed),
            num_warps=1, num_stages=1,
        )
        if ctx.defer:
            ds = g.unsqueeze(2).expand_as(streams) if ctx.reduce else g
        return ds, dr, do, dw, None, None


def _can_mix4(state, output, weights):
    streams, res = state
    return (
        can_use_mhc_write_fast_triton(streams, output, weights, res)
        and streams.shape[2] == 4 and streams.shape[3] <= MAX_ROW
        and (streams.is_contiguous() or _expanded_streams(streams)) and res.is_contiguous()
        and output.is_contiguous() and weights.is_contiguous()
    )


def hc_mix_write_fast(
    state: tuple[torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Mix HC streams and dispatch the pointwise write."""
    if _can_mix4(state, output, weights):
        if isinstance(state, _HcState):
            return _HcMixWrite.apply(state._alias, state[1], output, weights, False, True)
        return _HcMixWrite.apply(*state, output, weights, False, False)
    from flash_residuals.ops.mhc import mhc_mix_write

    return mhc_mix_write(state, output, weights)


def hc_mix_write_sum_fast(
    state: tuple[torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Mix, write and sum the final HC streams."""
    if _can_mix4(state, output, weights):
        if isinstance(state, _HcState):
            return _HcMixWrite.apply(state._alias, state[1], output, weights, True, True)
        return _HcMixWrite.apply(*state, output, weights, True, False)
    from flash_residuals.ops.mhc import mhc_mix_write_sum

    return mhc_mix_write_sum(state, output, weights)


__all__ = [
    "can_use_hc_fast_triton",
    "hc_mix_write_fast",
    "hc_mix_write_sum_fast",
    "hc_read_pre_fast",
    "hc_read_pre_norm_fast",
]

"""Fused Triton kernels for Gated Residual (Qwen3.8-Flash-Next / Qwen4 GR).

Supports independent fusion switches (`fuse_read`, `fuse_write`) and backward memory
strategy (`save_read_gate=True` vs `save_read_gate=False` recompute) so activation
footprint and latency trade-offs can be measured cleanly.
"""

from __future__ import annotations

import os
import struct
import weakref
from array import array
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flash_residuals.utils.precision import is_cuda_bf16
from . import _ordered


# Reuse compiled launchers for repeated shapes on Triton 3.3. Cache only
# specialization and kernel metadata. Resolve pointers and stream per call.
_LAUNCHERS = {}


def _launch(kernel, grid, *args, **options):
    if (
        triton.__version__ != "3.3.0" or torch.version.cuda is None
        or torch.compiler.is_compiling()
        or not hasattr(kernel, "device_caches") or kernel.pre_run_hooks
        or kernel.debug or os.getenv("TRITON_DEBUG") == "1"
    ):
        return kernel[grid](*args, **options)

    device = torch.cuda.current_device()
    binder = kernel.device_caches[device][3]
    # The frequent post-processing kernels are called positionally with
    # tensors, None, shape integers and scalars. Retain the exact shapes,
    # types and pointer alignment without rebuilding the bound argument dict.
    positional = len(args) == len(kernel.arg_names)
    if positional:
        spec = []
        for a in args:
            t = type(a)
            if t is torch.Tensor or t is torch.nn.Parameter:
                spec.append((a.dtype, a.data_ptr() % 16))
            elif a is None or t is int or t is bool:
                spec.append((t, a))
            elif t is float and kernel is _reduce_stream_proj_kernel:
                spec.append(float)  # Runtime write scale.
            else:
                positional = False
                break
    if not positional:
        params, spec, opts = binder(*args, **options)
        call_args = tuple(params.values())
    else:
        opts = options
        call_args = args
    key = (binder, device, grid, positional, tuple(spec), tuple(opts.items()))
    launch = _LAUNCHERS.get(key)
    if launch is None:
        compiled = kernel[grid](*args, **options)
        if compiled is not None:
            if len(_LAUNCHERS) >= 256:
                _LAUNCHERS.clear()
            dims = grid + (1,) * (3 - len(grid))
            _LAUNCHERS[key] = (
                compiled[dims], type(compiled), compiled.run, dims, compiled.function, compiled.packed_metadata,
            )
    else:
        # Triton 3.3's runner resolves handles and launch metadata on every
        # call. Keep its regular path whenever a profiling hook is active.
        runner, cls, run, dims, fn, meta = launch
        if cls.launch_enter_hook is not None or cls.launch_exit_hook is not None:
            runner(*call_args)
        else:
            stream = triton.runtime.driver.active.get_current_stream(device)
            run(dims[0], dims[1], dims[2], stream, fn, meta, None, None, None, *call_args)


def can_use_gated_read_triton(
    streams: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    bias_read: torch.Tensor | None = None,
    w_write: torch.Tensor | None = None,
    bias_write: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    *,
    read_only: bool = False,
) -> bool:
    if not (is_cuda_bf16(streams) and streams.ndim == 4):
        return False
    b, t, n, d = streams.shape
    m = b * t
    if n not in (2, 4, 8) or d < 64 or d % 64 != 0 or d > 4096 or m == 0:
        return False
    if w_down.ndim != 2 or w_up.ndim != 2:
        return False
    r = w_down.shape[1]
    if w_down.shape != (n * d, r) or w_up.shape != (r, n * d) or r < 1 or r > 256:
        return False
    if streams.device.index != torch.cuda.current_device():
        return False
    tensors = [w_down, w_up]
    if bias_read is not None:
        if bias_read.shape != (n, d):
            return False
        tensors.append(bias_read)
    if norm_weight is not None:
        if norm_weight.shape != (n, d):
            return False
        tensors.append(norm_weight)
    if not read_only:
        if w_write is None or w_write.shape != (n * d, n):
            return False
        tensors.append(w_write)
        if bias_write is not None:
            if bias_write.shape != (n,):
                return False
            tensors.append(bias_write)
    return all(
        p.device == streams.device and p.dtype in (torch.float32, torch.bfloat16)
        for p in tensors
    )


def can_use_gated_write_triton(
    streams: torch.Tensor,
    update: torch.Tensor,
    g_write: torch.Tensor,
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
        and update.device == g_write.device == streams.device
        and update.shape == (b, t, d)
        and g_write.shape == (b, t, n)
        and g_write.dtype in (torch.float32, torch.bfloat16)
    )


@triton.jit
def _per_stream_rmsnorm_fwd_kernel(
    X, NW, Y, RSTD,
    M, EPS,
    N: tl.constexpr, D: tl.constexpr,
    HAS_NW: tl.constexpr,
    BD: tl.constexpr,
):
    """One program per (token, stream) row: computes rstd and normalized stream."""
    pid = tl.program_id(0).to(tl.int64)
    total_rows = M * N
    if pid >= total_rows:
        return
    s = pid % N
    row_base = pid * D
    ss = 0.0
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = cols < D
        x = tl.load(X + row_base + cols, mask=mask, other=0.0).to(tl.float32)
        ss += tl.sum(x * x, axis=0)
    rstd = tl.rsqrt(ss * (1.0 / D) + EPS)
    tl.store(RSTD + pid, rstd)
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = cols < D
        x = tl.load(X + row_base + cols, mask=mask, other=0.0).to(tl.float32)
        y = x * rstd
        if HAS_NW:
            nw = tl.load(NW + s * D + cols, mask=mask, other=1.0).to(tl.float32)
            y = y * nw
        tl.store(Y + row_base + cols, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _per_stream_rmsnorm_bwd_kernel(
    X, RSTD, NW, DY, DX, DNW, SKIP,
    M,
    N: tl.constexpr, D: tl.constexpr,
    HAS_NW: tl.constexpr, BD: tl.constexpr,
):
    """Accumulate a stripe of tokens from one stream in registers."""
    pid = tl.program_id(0)
    stream = pid % N
    cols = tl.arange(0, BD)
    mask = cols < D
    if HAS_NW:
        nw = tl.load(NW + stream * D + cols, mask, other=0.0).to(tl.float32)
        dnw = tl.zeros((BD,), dtype=tl.float32)
    for token in range(pid // N, M, tl.num_programs(0) // N):
        row = token.to(tl.int64) * N + stream
        off = row * D + cols
        rstd = tl.load(RSTD + row)
        x = tl.load(X + off, mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + off, mask, other=0.0).to(tl.float32)
        if HAS_NW:
            dnw += dy * (x * rstd)
            dy = dy * nw
        dot = tl.sum(dy * x, axis=0)
        coeff = dot * (rstd * rstd * (1.0 / D))
        dx = rstd * (dy - x * coeff)
        dx_bf = dx.to(tl.bfloat16)
        # Match the BF16 rounding before autograd's identity add.
        if SKIP is not None:
            dx_bf += tl.load(SKIP + off, mask, other=0.0)
        tl.store(DX + off, dx_bf, mask)
    if HAS_NW:
        tl.store(DNW + pid * D + cols, dnw, mask)


_CUDA_BACKEND = tl.constexpr(torch.version.cuda is not None)


@triton.jit
def _gate_sigmoid(logits):
    # Scale by 1/4 to keep the reciprocal in range even for the
    # largest finite FP32 exponential, as in div.full.f32.
    if _CUDA_BACKEND:
        e = tl.exp2(-1.4426950408889634 * logits)
        inv = tl.inline_asm_elementwise(
            "rcp.approx.ftz.f32 $0, $1;",
            constraints="=f,f", args=[0.25 + 0.25 * e], dtype=tl.float32, is_pure=True, pack=1,
        )
        return 0.25 * inv
    else:
        return tl.sigmoid(logits)


@triton.jit
def _split_read_write_kernel(
    PROJ, B_WRITE, Z, G_WRITE, M, WRITE_SCALE,
    R: tl.constexpr, N: tl.constexpr, WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr, BM: tl.constexpr, BR: tl.constexpr,
):
    """Unpack the joint projection and keep Z contiguous for the two read kernels."""
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    rank = tl.arange(0, BR)
    live = rows < M
    mask = live[:, None] & (rank[None, :] < R)
    z = tl.load(PROJ + rows[:, None] * WIDTH + rank[None, :], mask=mask, other=0)
    tl.store(Z + rows[:, None] * R + rank[None, :], z, mask=mask)

    streams = tl.arange(0, N)
    logits = tl.load(PROJ + rows[:, None] * WIDTH + R + streams[None, :],
                     mask=live[:, None], other=0).to(tl.float32)
    if HAS_BIAS:
        logits += tl.load(B_WRITE + streams).to(tl.float32)[None, :]
    gate = WRITE_SCALE * _gate_sigmoid(logits)
    tl.store(G_WRITE + rows[:, None] * N + streams[None, :], gate, mask=live[:, None])


def _supports_mma_layout(x):
    return torch.version.cuda is not None and torch.cuda.get_device_capability(x.device)[0] >= 9


@triton.jit
def _to_mma_tile(x, GROUPS: tl.constexpr = 2):
    # Each of four warps reads eight adjacent BF16s per lane. Reorder the
    # 32-channel groups to put those values in MMA accumulator order.
    # The leading axes select the channel group, row half, warp and lane group.
    t = tl.reshape(x, (GROUPS, 2, 4, 8, 4, 4, 2))
    return tl.reshape(tl.permute(t, (2, 1, 3, 0, 5, 4, 6)), (64, GROUPS * 32))


@triton.jit
def _from_mma_tile(x):
    # Inverse of _to_mma_tile for contiguous vector stores.
    t = tl.reshape(x, (4, 2, 8, 2, 4, 4, 2))
    return tl.reshape(tl.permute(t, (3, 1, 0, 2, 5, 4, 6)), (128, 32))


@triton.jit
def _swap_channel_groups(w, GROUPS: tl.constexpr = 2):
    # Swap groups of four channel pairs. This is its own inverse so the
    # same transform maps the up-projection weights and their gradients.
    t = tl.reshape(w, (64, GROUPS, 4, 4, 2))
    return tl.reshape(tl.permute(t, (0, 1, 3, 2, 4)), (64, GROUPS * 32))


@triton.jit
def _round_bf16_fp32(x):
    # Pack RN(x) into the upper BF16 lane and zero the lower lane to
    # obtain exactly the FP32 representation of the BF16-rounded value.
    return tl.inline_asm_elementwise(
        "cvt.rn.bf16x2.f32 $0, $1, 0f00000000;",
        constraints="=r,f", args=[x], dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _expand_pair(x):
    # Convert adjacent BF16s by moving each bit pattern to the high half of
    # an FP32 word. This also preserves signed zeros and subnormal values.
    return tl.inline_asm_elementwise(
        "{ .reg .b32 hi; and.b32 hi, $2, 0xffff0000; shl.b32 $0, $2, 16; mov.b32 $1, hi; }",
        constraints="=r,=r,r", args=[x], dtype=tl.float32, is_pure=True, pack=2,
    )


_GATE_SMEM = 43 * 1024
_GATE_SM90 = r"""
using u32 = unsigned;
using u64 = unsigned long long;
using bf = unsigned short;
extern __shared__ __align__(1024) unsigned char tiles[];
__device__ __forceinline__ void dot(float* c, u64 a, u64 b) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 0, 1; "
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
        "%64,%65, p, 1, 1, 0, 1; }"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
          "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]),
          "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]),
          "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]),
          "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]),
          "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]), "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47]),
          "+f"(c[48]), "+f"(c[49]), "+f"(c[50]), "+f"(c[51]), "+f"(c[52]), "+f"(c[53]), "+f"(c[54]), "+f"(c[55]),
          "+f"(c[56]), "+f"(c[57]), "+f"(c[58]), "+f"(c[59]), "+f"(c[60]), "+f"(c[61]), "+f"(c[62]), "+f"(c[63])
        : "l"(a),"l"(b));
}
__device__ __forceinline__ float round_fp(float x) {
    u32 r;
    asm("cvt.rn.bf16x2.f32 %0,%1, 0f00000000;" : "=r"(r) : "f"(x));
    return __uint_as_float(r);
}
__device__ __forceinline__ float gate(float x, float scale) {
    float e, r;
    // As in backward, flush only the exponential. A subnormal result
    // cannot change the FP32 sum with 1. Keep both scale steps below
    // to preserve small sigmoid values even at extreme logits.
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
    asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(r) : "f"(0.25f + 0.25f * e));
    return round_fp(__fmul_rn(0.25f * r, scale));
}
extern "C" __global__ __launch_bounds__(128, 4) void shared_gate(
    const bf* __restrict__ x, const bf* __restrict__ z, const bf* __restrict__ w,
    const float* __restrict__ b, bf* __restrict__ out,
    const float* __restrict__ rs, const float* __restrict__ nw, float scale
) {
    // Two 64-row tiles share W. The 43 KiB layout is W (16), X (16),
    // Z (8), bias and norm weights (1), then both tiles' RMS scales (2).
    u32 tid = threadIdx.x;
#ifdef DEFAULT_READ_SCALE
    // Keep the two FP32 multiplies in gate() even for the default scale.
    // Combining the factors can change rounding for subnormal sigmoids.
    scale = 2.f;
#else
    // Materialize all four scale bytes in a register. Otherwise ptxas
    // repeatedly loads the same uniform parameter in the second tile.
    scale = __uint_as_float(__byte_perm(__float_as_uint(scale), 0, 0x3210u));
#endif
    u32 r0 = blockIdx.y*128 + (tid/32)*16 + tid%32/4;
    u32 col = blockIdx.x*32 + (tid % 4)*8;
    u32 sm = __cvta_generic_to_shared(tiles)&0x3ffff;
    // Advancing 128 vectors leaves the low swizzle bits unchanged.
    // Keep one base per lane so the unrolled copies use constant offsets.
    const u32 sw = tid ^ ((tid >> 3) & 7);
    w += blockIdx.x*8192 + 8*tid;
    z += blockIdx.y*8192 + 8*tid;
    const bf* input = x;
    x += r0*4*D + col;
    out += r0*D + col;
    #pragma unroll
    for (int i = 0; i<8; i++) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                     "r"(sm+16*(sw+i*128)),"l"(w+i*1024):"memory");
    }
    float4* bias = (float4*)(tiles+40960);
    float4* normw = bias+32;
    if (tid<32) {
        u32 idx = (blockIdx.x*32+(tid/8)*D)/4+(tid%8);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
            "r"((u32)__cvta_generic_to_shared(bias+tid)), "l"(((const float4*)b)+idx) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
            "r"((u32)__cvta_generic_to_shared(normw+tid)), "l"(((const float4*)nw)+idx) : "memory");
    }

    // The row-major Z saved for backward can feed WGMMA directly once
    // copied into the same 128-byte shared-memory swizzle used for W.
    float4* shrs = (float4*)(tiles+41984);
    auto fetch_z = [&](int it) {
        if (tid<64) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                "r"((u32)__cvta_generic_to_shared(shrs+tid+it*64)), "l"(rs+blockIdx.y*512+tid*4+it*256) : "memory");
        }
        #pragma unroll
        for (int i = 0; i<4; i++) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                "r"(sm+32768+16*(sw+i*128)), "l"(z+it*4096+i*1024) : "memory");
        }
    };
    fetch_z(0);
    asm volatile("cp.async.commit_group;" ::: "memory");

    // Only the lane that issues an X copy reads that vector. X can
    // remain in flight while the warpgroup starts the corresponding dot.
    // Neighboring channel blocks read adjacent 64-byte stripes of the
    // same row. Prefetch the full 128-byte line into L2 for the pair.
    auto fetch_x = [&](int it) {
        #pragma unroll
        for (int i = 0; i<8; i++) {
            u32 off = ((it*64 + (i%2)*8)*4 + i/2)*D;
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" ::
                         "r"(sm+16384+16*(tid+i*128)),"l"(x+off):"memory");
        }
    };
    fetch_x(0);
    asm volatile("cp.async.commit_group; cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 2; it++) {
        u32 row = r0+it*64;
        // Initialize the FP32 accumulator with the bias, as in the Triton dot.
        float c[64];
        #pragma unroll
        for (int i = 0; i<4; i++) {
            float4 bi[2];
            #pragma unroll
            for (int j = 0; j<2; j++) bi[j] = bias[(tid%4)*2+i*8+j];
            #pragma unroll
            for (int k = 0; k<16; k++) c[i*16+k] = ((float*)bi)[(k/4)*2+k%2];
        }
        u64 desc = 0x4000004002000000ULL+(sm>>4);

        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        #pragma unroll
        for (int k = 0; k<4; k++) dot(c, desc+2048+2*k, desc+k*128);
        // Adjacent CTAs consume two halves of the same cache lines.
        // While the first dot runs, prefetch the second tile's X once
        // per line, splitting the 256 rows between the two CTAs.
        if (it == 0) {
            u32 line = tid*2 + (blockIdx.x & 1);
            const bf* next = input + (blockIdx.y*512 + 256 + line)*D + (blockIdx.x/2)*64;
            // A contiguous slice may start on a 16-byte boundary. The
            // requested line is in the second tile, so aligning down
            // never reaches before the start of the input.
            asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<u64>(next) & ~127ull));
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        float4 r[2] = {shrs[row%128], shrs[row%128+8]};
        asm volatile("cp.async.wait_group 0; wgmma.wait_group.sync.aligned 0;" ::: "memory");
        // Wait for every warp to finish the dot before reusing Z.
        if (it == 0) {
            __syncthreads();
            fetch_z(1);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        // Each lane copied its own two rows of X. There is no cross-warp
        // exchange for the stream reduction. Preserve the FP32 FMA order.
        float partial[16];
        #pragma unroll
        for (int i = 0; i<4; i++) {
            float4 n[2];
            #pragma unroll
            for (int j = 0; j<2; j++) n[j] = normw[(tid%4)*2+i*8+j];
            #pragma unroll
            for (int j = 0; j<2; j++) {
                uint4 h = *(const uint4*)(tiles+16384+16*(tid+(i*2+j)*128));
                #pragma unroll
                for (int k = 0; k<8; k++) {
                    float v = __uint_as_float(k%2 ? (((u32*)&h)[k/2]&0xffff0000): (((u32*)&h)[k/2]<<16));
                    float hhat = round_fp(v*((float*)r)[j*4+i]*((float*)n)[k]);
                    int idx = (k/2)*4+2*j+k%2;
                    float g = gate(c[i*16+idx], scale);
                    partial[j*8+k] = i==0 ? hhat*g : __fmaf_rn(hhat, g, partial[j*8+k]);
                }
            }
        }
        if (it == 0) {
            // Refill X and publish the second Z and its RMS scales.
            fetch_x(1);
            asm volatile("cp.async.commit_group; cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
        }
        #pragma unroll
        for (int j = 0; j<2; j++) {
            uint4 y;
            #pragma unroll
            for (int k = 0; k<4; k++) {
                asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(((u32*)&y)[k]) :
                    "f"(partial[j*8+k*2+1]*0.25f), "f"(partial[j*8+k*2]*0.25f));
            }
            *(uint4*)(out+(it*64+8*j)*D) = y;
        }
    }
}
"""

_DEFAULT_GATE_SM90 = "#define DEFAULT_READ_SCALE\n#define shared_gate shared_gate_default\n" + _GATE_SM90
_SM90_KERNELS = {}


def _cuda_result(result):
    status, *values = result
    if status != 0:
        raise RuntimeError(str(status))
    return values[0] if values else None


def _native_kernel(source, name, width, smem):
    from types import SimpleNamespace
    from cuda.bindings import driver, nvrtc

    options = [b'--std=c++17', b'--gpu-architecture=sm_90a']
    if width:
        options.append(f'-DD={width}'.encode())
    program = _cuda_result(nvrtc.nvrtcCreateProgram(source.encode(), b'gated.cu', 0, [], []))
    try:
        _cuda_result(nvrtc.nvrtcCompileProgram(program, len(options), options))
        binary = bytes(_cuda_result(nvrtc.nvrtcGetCUBINSize(program)))
        _cuda_result(nvrtc.nvrtcGetCUBIN(program, binary))
    finally:
        _cuda_result(nvrtc.nvrtcDestroyProgram(program))
    module = _cuda_result(driver.cuModuleLoadData(binary))
    function = _cuda_result(driver.cuModuleGetFunction(module, name.encode()))
    if smem > 49152:
        attr = driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        _cuda_result(driver.cuFuncSetAttribute(function, attr, smem))

    def launch(*args):
        _cuda_result(driver.cuLaunchKernel(*args))

    def current():
        return int(_cuda_result(driver.cuCtxGetCurrent()))

    return SimpleNamespace(ptr=function, module=module), launch, current, torch.cuda.set_device


def _optional_native(*args):
    if torch.cuda.get_device_capability() != (9, 0):
        return None
    try:
        return _native_kernel(*args)
    except (ImportError, RuntimeError, AttributeError, OSError):
        return None


@lru_cache(None)
def _tensor_map_encoder():
    if triton.__version__ == '3.3.0':
        return getattr(triton.runtime.driver.active.utils, 'fill_2d_tma_descriptor', None)
    try:
        from cuda.bindings import driver
        from ctypes import memmove
    except ImportError:
        return None

    def fill(address, rows, cols, height, width, size, dest):
        uint32, uint64 = driver.cuuint32_t, driver.cuuint64_t
        descriptor = _cuda_result(driver.cuTensorMapEncodeTiled(
            driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT16, 2, address,
            [uint64(cols), uint64(rows)], [uint64(cols * size)],
            [uint32(width), uint32(height)], [uint32(1), uint32(1)],
            driver.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
            driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
            driver.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_NONE,
            driver.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        ))
        memmove(dest, descriptor.getPtr(), 128)

    return fill


def _driver_kernel(config, device):
    if config is None:
        return None
    # A kernel compiled on another thread can be the first CUDA operation
    # on an autograd worker if all allocations came from the PyTorch cache.
    # cuLaunchKernel needs a current context even for a cached function.
    kernel, launch, current_context, set_device = config
    if not current_context():
        set_device(device)
    return kernel, launch


def _sm90_kernel(device, name, source, d=0, smem=0):
    """Resolve optional SM90a kernels once per device and width. Keep Triton fallbacks."""
    key = (device, name, d)
    if key not in _SM90_KERNELS:
        if torch.cuda.get_device_capability(device) != (9, 0):
            _SM90_KERNELS[key] = None
            return None
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            import cupy as cp
        except ImportError:
            _SM90_KERNELS[key] = _optional_native(source, name, d, smem)
            return _driver_kernel(_SM90_KERNELS[key], device)
        try:
            options = ("--std=c++17", f"-DD={d}") if d else ("--std=c++17",)
            binary, _ = cp.cuda.compiler.compile_using_nvrtc(
                source, options=options, arch="90a", cache_in_memory=True,
            )
            module = cp.cuda.function.Module()
            module.load(binary)
            fn = module.get_function(name)
            drv = cp.cuda.driver
            if smem > 49152:
                drv.funcSetAttribute(fn.ptr, drv.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
            _SM90_KERNELS[key] = (fn, drv.launchKernel, drv.ctxGetCurrent, cp.cuda.runtime.setDevice)
        except (AttributeError, OSError, RuntimeError, cp.cuda.compiler.CompileException,
                cp.cuda.driver.CUDADriverError, cp.cuda.runtime.CUDARuntimeError):
            _SM90_KERNELS[key] = None
    return _driver_kernel(_SM90_KERNELS[key], device)


def _launch_gate(config, x, z, w, b, out, rs, nw, scale, m, d):
    fn, launch = config
    values = array("Q", (x.data_ptr(), z.data_ptr(), w.data_ptr(), b.data_ptr(), out.data_ptr(),
                         rs.data_ptr(), nw.data_ptr(), 0))
    struct.pack_into("f", values, 56, scale)
    addr, count = values.buffer_info()
    args = array("Q", range(addr, addr + 8 * count, 8))
    launch(fn.ptr, d // 32, m // 128, 1, 128, 1, 1, _GATE_SMEM,
           triton.runtime.driver.active.get_current_stream(x.device.index), args.buffer_info()[0], 0)


@triton.jit
def _normalized_gate(H, Z, W, BR, OUT, RSTD, NW, SCALE,
                     D: tl.constexpr, HAS_BIAS: tl.constexpr):
    """Normalize and average four streams in the same register layout as their read logits."""
    tile = tl.program_id(0)
    row = tile // (D // 32) * 64
    col = tile % (D // 32) * 32
    k = tl.arange(0, 64)
    j = tl.arange(0, 32)
    idx = tl.arange(0, 128)
    cols = col + idx // 32 * D + idx % 32
    z = tl.load(Z + (row + k[:, None]) * 64 + k[None, :])
    w = tl.load(W + k[:, None] * (4 * D) + cols[None, :])
    perm = _swap_channel_groups(w, 4)
    logits = tl.dot(z, perm)
    reord = idx // 32 * D + col + idx // 8 % 4 * 2 + idx // 2 % 4 * 8 + idx % 2
    if HAS_BIAS:
        logits += tl.load(BR + reord).to(tl.float32)[None, :]
    gate = _round_bf16_fp32(_gate_sigmoid(logits) * SCALE)
    # Each stream supplies 32 contiguous features to a 128-column tile.
    a = tl.arange(0, 256)
    src = row + a % 8 + a // 8 % 4 * 16 + a // 32 % 2 * 8
    channels = a // 64 * D + col
    h = tl.load(H + (src * 4 * D + channels)[:, None] + j[None, :])
    rs = tl.load(RSTD + src * 4 + a // 64)
    nw = tl.load(NW + reord).to(tl.float32)
    hs = _to_mma_tile(_expand_pair(h) * rs[:, None], 4)
    x = _round_bf16_fp32(hs * nw[None, :])
    values = tl.reshape(x * gate, (64, 4, 32))
    acc = tl.sum(values, axis=1)
    t = tl.reshape(acc, (4, 2, 8, 4, 4, 2))
    y = tl.reshape(tl.permute(t, (1, 0, 2, 4, 3, 5)), (64, 32))
    rows = row + k % 8 + k // 8 % 4 * 16 + k // 32 * 8
    tl.store(OUT + rows[:, None] * D + col + j[None, :], (y * 0.25).to(tl.bfloat16))


@triton.jit
def _gated_read_fused_fwd_kernel(
    H_HAT, Z, W_UP, B_READ, OUT, G_SAVE, RSTD, NW,
    M, R: tl.constexpr, READ_SCALE,
    N: tl.constexpr, D: tl.constexpr,
    HAS_BIAS: tl.constexpr, SAVE_GATE: tl.constexpr,
    FULL_ROWS: tl.constexpr, LARGE: tl.constexpr,
    BM: tl.constexpr, BD: tl.constexpr, BR: tl.constexpr,
):
    """Project one channel tile from each stream in one dot, then reduce streams."""
    pid = tl.program_id(0)
    tiles: tl.constexpr = D // BD
    rows = (pid // tiles) * BM + tl.arange(0, BM)
    if LARGE:
        rows = rows.to(tl.int64)
    rank = tl.arange(0, BR)
    # D is a multiple of 64. Each stream contributes BD adjacent features,
    # so the N * BD columns form one wide tile with no channel tails.
    col0 = (pid % tiles) * BD
    idx = tl.arange(0, N * BD)
    cols = (idx // BD) * D + col0 + idx % BD
    live = tl.full((BM,), True, tl.int1) if FULL_ROWS else rows < M
    z = tl.load(Z + rows[:, None] * R + rank[None, :],
                mask=live[:, None] & (rank[None, :] < R), other=0.0)
    off = rows[:, None] * (N * D) + cols[None, :]
    h = tl.load(H_HAT + off, mask=live[:, None], other=0.0)
    if RSTD is not None:
        stream = tl.arange(0, N)
        rs = tl.load(RSTD + rows[:, None] * N + stream[None, :])
        nw = tl.load(NW + cols).to(tl.float32)
        tmp = tl.reshape(h.to(tl.float32), (BM, N, BD)) * rs[:, :, None]
        h = (tl.reshape(tmp, (BM, N * BD)) * nw[None, :]).to(tl.bfloat16)
    w = tl.load(W_UP + rank[:, None] * (N * D) + cols[None, :],
                mask=rank[:, None] < R, other=0.0)
    logits = tl.dot(z, w, out_dtype=tl.float32)
    if HAS_BIAS:
        logits += tl.load(B_READ + cols).to(tl.float32)[None, :]
    gate = (READ_SCALE * _gate_sigmoid(logits)).to(tl.bfloat16)
    if SAVE_GATE:
        tl.store(G_SAVE + off, gate, mask=live[:, None])
    weighted = h.to(tl.float32) * gate.to(tl.float32)
    acc = tl.sum(tl.reshape(weighted, (BM, N, BD)), axis=1)
    out_cols = col0 + tl.arange(0, BD)
    tl.store(OUT + rows[:, None] * D + out_cols[None, :],
             (acc * (1.0 / N)).to(tl.bfloat16), mask=live[:, None])


@triton.jit
def _mul_rn(a, b):
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;",
        constraints="=f,f,f", args=[a, b], dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _write_grad_tile(GATE, GRAD, DLOG, DB, pid, M, INV_SCALE):
    """Each of the four warps computes a 128-token write-bias partial."""
    i = tl.arange(0, 512)
    rows = pid * 512 + i // 128 * 32 + (i % 128 // 32) * 128 + i % 32
    cols = tl.arange(0, 4)
    offsets = rows[:, None] * 4 + cols[None, :]
    g = tl.load(GATE + offsets)
    dg = tl.load(GRAD + offsets)
    # Keep the standalone kernel's explicit FP32 rounding before reduction.
    sig = _mul_rn(g, INV_SCALE)
    dl = _mul_rn(dg, g * (1.0 - sig))
    tl.store(DLOG + offsets, dl.to(tl.bfloat16))
    if DB is not None:
        t = tl.permute(tl.reshape(dl, (4, 4, 32, 4)), (1, 0, 2, 3))
        sums = tl.sum(tl.reshape(t, (4, 128, 4)), 1)
        groups = pid * 4 + tl.arange(0, 4)
        tl.store(DB + groups[:, None] + cols[None, :] * (M // 128), sums)


_GATE_MATH = r"""
INLINE float roundbf(float x) {
    unsigned y;
    asm("cvt.rn.bf16x2.f32 %0,%1,0f00000000;" : "=r"(y) : "f"(x));
    return __uint_as_float(y);
}
union Pack {
    Vec v;
    unsigned u[4];
    INLINE float get(int i) const { return __uint_as_float(i&1 ? u[i/2]&0xffff0000u : u[i/2]<<16); }
    INLINE void put(int i,float x,float y) {
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(u[i]) : "f"(y),"f"(x));
    }
};
INLINE float sigmoid(float x) {
    float e,a;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e):"f"(x*-1.4426950408889634f));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(a):"f"(.25f+e*.25f));
    return .25f*a;
}
"""

_READ_BACKWARD_CUDA = r"""
// Two warpgroups share a 64x64 gate tile. The first one recomputes
// logits and gates, the second prefetches and accumulates Z.T @ dlogits.
// Each handles one MMA accumulator and its own FP32 reduction.
using Vec = uint4;
using U64 = unsigned long long;
#define INLINE __device__ __forceinline__
INLINE unsigned smem(void* p) { return __cvta_generic_to_shared(p); }
// All three BF16 input tiles use the same 128-byte TMA swizzle as WGMMA.
INLINE U64 desc(void* p) { return (smem(p) >> 4) | 0x4000004002000000ull; }
INLINE int sw(int r, int c) {return (r*8)+(c^(r&7));}
// dH is read and overwritten in place by the joint projection, then
// consumed again by RMSNorm. Favor those lines over the streaming dLogits
// writes without reserving L2 or changing the caller's stream settings.
INLINE void store_dh(Vec *dst, Vec v) {
    U64 policy;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, %1;" : "=l"(policy) : "f"(1.f));
    asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy) : "memory");
}
// One warpgroup arrives without waiting. Its peer waits on the same
// barrier before reading a tile. Alternate ids so the next arrival
// never reuses an id with a consumer still outstanding.
INLINE void signal(int id) {asm volatile("bar.arrive %0, 256;"::"r"(id):"memory");}
INLINE void receive(int id) {asm volatile("bar.sync %0, 256;"::"r"(id):"memory");}
INLINE void proxy() {asm volatile("fence.proxy.async.shared::cta;":::"memory");}
// With TA=0 step across Z's columns. With TA=1 step down its rows.
// The right matrix always has contiguous output channels.
template<int TA>
INLINE void wgmma(float *v, U64 a, U64 b) {
    asm volatile("wgmma.fence.sync.aligned;":::"memory");
    #pragma unroll
    for(int i=0;i<4;i++) {
        asm volatile(
            "{.reg .pred p; setp.eq.b32 p, 0, 0; "
            "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
            " %32, %33, p, 1, 1, %34, 1; }"
            : "+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3]),"+f"(v[4]),"+f"(v[5]),"+f"(v[6]),"+f"(v[7]),
              "+f"(v[8]),"+f"(v[9]),"+f"(v[10]),"+f"(v[11]),"+f"(v[12]),"+f"(v[13]),"+f"(v[14]),"+f"(v[15]),
              "+f"(v[16]),"+f"(v[17]),"+f"(v[18]),"+f"(v[19]),"+f"(v[20]),"+f"(v[21]),"+f"(v[22]),"+f"(v[23]),
              "+f"(v[24]),"+f"(v[25]),"+f"(v[26]),"+f"(v[27]),"+f"(v[28]),"+f"(v[29]),"+f"(v[30]),"+f"(v[31])
            : "l"(a+i*(TA?128:2)), "l"(b+i*128), "n"(TA));
    }
    asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
}
INLINE void wait() {asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");}
""" + _GATE_MATH + r"""
// A single loader lane issues all four transfers for a token tile. It
// finishes dW[i-1] before reusing that tile's slot for X/G/Z/R[i+2].
struct __align__(64) Map { U64 words[16]; };
struct Sh {
    Vec w[512],z[3][512],dl[2][512],x[3][512],g[3][512];
    float rs[3][256];
    float db[4][64];
    U64 mb[3];
};
static_assert(sizeof(Sh) <= 104*1024, "Unexpected padding");
constexpr int F=D*4;
INLINE void copy_tile(Vec* dst,const Map* map,int col,int row,U64* mb) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2,%3}], [%4];" ::
                 "r"(smem(dst)), "l"(map), "r"(col), "r"(row), "r"(smem(mb)) : "memory");
}
INLINE void wait_tile(Sh& s,int i) {
    asm volatile("{ .reg .pred p; WAIT_TILE: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; "
                 "@!p bra WAIT_TILE; }" ::
                 "r"(smem(&s.mb[i%3])), "r"((i/3)&1) : "memory");
}
INLINE void fetch(Sh& s,const Map* x,const Map* g,const Map* z,const float* rs,int i) {
    const int slot=i%3, row=blockIdx.y*64+i*512, tile=blockIdx.x;
    U64* mb=&s.mb[slot];
    // Three 64x64 BF16 tiles plus the 64x4 FP32 RMS scales.
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 25600;" ::
                 "r"(smem(mb)) : "memory");
    copy_tile(s.x[slot],x,tile*64,row,mb);
    copy_tile(s.g[slot],g,(tile%(D/64))*64,row,mb);
    copy_tile(s.z[slot],z,0,row,mb);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1], 1024, [%2];" ::
                 "r"(smem(s.rs[slot])), "l"(rs+row*4), "r"(smem(mb)) : "memory");
}
extern "C" __global__ __launch_bounds__(256,2)
void gated_read_backward(const __grid_constant__ Map X, const float *__restrict__ R,const float *__restrict__ NW,
    const __grid_constant__ Map Z, const Vec *__restrict__ W, const float *__restrict__ B, const __grid_constant__ Map G,
    Vec *__restrict__ DH, Vec *__restrict__ DL, float *__restrict__ DW, float *__restrict__ DB,
    const float4 *GW,const float4 *DG,uint2 *DWLOG,float *DBW,
    int len,float inv_scale,float scale) {
    extern __shared__ __align__(1024) char shared[];
    Sh &s = *(Sh*)shared;
    const int t=threadIdx.x%128, warp=t>>5, lane=t&31, tile=blockIdx.x, row=warp*16+lane/4;
    if (threadIdx.x>=128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 88;");
        float dw[32]={};
        if(!t) {
            #pragma unroll
            for(int j=0;j<3;j++)
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem(&s.mb[j])) : "memory");
            proxy();
            fetch(s,&X,&G,&Z,R,0);
            if(len>1) fetch(s,&X,&G,&Z,R,1);
        }
        // The first len CTAs compute four 128-token write-bias partials apiece.
        int pid=blockIdx.y*gridDim.x+tile;
        if(GW && pid<len) {
            float total[4]={};
            #pragma unroll
            for(int j=0;j<4;j++) {
                int m=pid*512+warp*128+j*32+lane;
                float4 g=GW[m],dg=DG[m];
                float v[4];
                #pragma unroll
                for (int q=0;q<4;q++) {
                    float a=((float*)&g)[q];
                    float b=((float*)&dg)[q];
                    v[q]=__fmul_rn(b,a*(1.f-__fmul_rn(a,inv_scale)));
                    total[q]+=v[q];
                }
                Pack p;
                p.put(0,v[0],v[1]);
                p.put(1,v[2],v[3]);
                DWLOG[m]=make_uint2(p.u[0],p.u[1]);
            }
            if(DBW) {
                #pragma unroll
                for(int q=0;q<4;q++) {
                    float sum=total[q];
                    #pragma unroll
                    for(int i=16;i;i>>=1) sum+=__shfl_xor_sync(0xffffffff,sum,i);
                    if(!lane) DBW[q*len*4+pid*4+warp]=sum;
                }
            }
        }
        // The loader publishes completion to the gate via the same
        // named barrier that releases the older dL slot.
        if(!t) wait_tile(s,0);
        signal(6);
        #pragma unroll 1
        for(int i=0;i<len;i++) {
            if(!t && i+2<len) fetch(s,&X,&G,&Z,R,i+2);
            if(i+1<len) {
                if(!t) wait_tile(s,i+1);
                signal(6+((i+1)&1));
            }
            receive(4+(i&1));
            wgmma<1>(dw,desc(s.z[i%3]),desc(s.dl[i%2]));
            wait();
        }
        #pragma unroll
        for(int j=0;j<16;j++) {
            int n=tile*64+(j/2)*8+(lane&3)*2;
            int r=blockIdx.y*64+row+(j&1)*8;
            *(float2*)(DW+r*F+n) = make_float2(dw[j*2],dw[j*2+1]);
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 168;");
        float db[32]={},nw[16],bias[16];
        const int col=(lane&3)*8;
        #pragma unroll
        for(int j=0;j<16;j++) {
            int n=tile*64+col+j%8+(j/8)*32;
            nw[j]=NW[n];
            bias[j]=B[n];
        }
        #pragma unroll
        for(int j=0;j<4;j++) {
            int r=t/8+j*16,c=t%8;
            // Transpose the four pairs of each eight-channel vector into
            // the accumulator order used by the vector activation loads.
            Pack w;
            w.v=W[r*(F/8)+tile*8+c];
            #pragma unroll
            for(int q=0;q<4;q++)
                ((unsigned*)s.w)[sw(r,(c&4)+q)*4+c%4]=w.u[q];
        }
        proxy();  // Publish ordinary shared stores to the WGMMA proxy.
        asm volatile("bar.sync 1, 128;":::"memory");
        #pragma unroll 1
        for(int i=0;i<len;i++) {
            receive(6+(i&1));
            float a[32];
            #pragma unroll
            for(int j=0;j<32;j++) a[j]=bias[j%2+(j/4)*2];
            wgmma<0>(a,desc(s.z[i%3]),desc(s.w));
            const float *r0=s.rs[i%3]+row*4+tile/(D/64);
            float rs[2]={r0[0],r0[32]};
            Pack x[4],g[4];
            #pragma unroll
            for(int j=0;j<4;j++) {
                int k=sw(row+(j%2)*8,col/8+(j/2)*4);
                x[j].v=s.x[i%3][k];
                g[j].v=s.g[i%3][k];
            }
            wait();
            #pragma unroll
            for(int j=0;j<4;j++) {
                Pack dh,dl;
                #pragma unroll
                for(int q=0;q<4;q++) {
                    float u[2],v[2];
                    #pragma unroll
                    for(int e=0;e<2;e++) {
                        int f=q*2+e,idx=(j/2)*16+q*4+(j&1)*2+e;
                        float sig=sigmoid(a[idx]);
                        float gate=scale*sig;
                        float h=x[j].get(f)*rs[j&1]*nw[(j/2)*8+f];
                        float gx=g[j].get(f)*.25f;
                        float dg=gx*roundbf(h);
                        float ds=gate*(1.f-sig);
                        u[e]=gx*roundbf(gate);
                        v[e]=dg*ds;
                        db[idx]=__fmaf_rn(dg,ds,db[idx]);
                    }
                    dh.put(q,u[0],u[1]);
                    dl.put(q,v[0],v[1]);
                }
                int r=row+j%2*8, c=col/8+(j/2)*4;
                int dst=(blockIdx.y*64+i*512+r)*(F/8)+tile*8+c;
                s.dl[i%2][sw(r,c)]=dl.v;
                if(j==3) {
                    // The weight gradient only needs the shared dL tile.
                    // Release X/G before issuing the last global stores.
                    proxy();
                    signal(4+(i&1));
                }
#ifndef REMAT_DH
                store_dh(DH+dst,dh.v);
#endif
                DL[dst]=dl.v;
            }
        }
        #pragma unroll
        for(int j=0;j<16;j++) {
            int k=j%2+(j/2)*4;
            // Preserve the two rows per lane, then warp and block trees.
            float sum=db[k]+db[k+2];
            #pragma unroll
            for(int i=16;i>=4;i>>=1) sum+=__shfl_xor_sync(0xffffffff,sum,i);
            if(lane<4) s.db[warp][col+j%8+(j/8)*32]=sum;
        }
        asm volatile("bar.sync 2, 128;":::"memory");
        if(t<64) DB[blockIdx.y*F+tile*64+t]=(s.db[0][t]+s.db[2][t])+(s.db[1][t]+s.db[3][t]);
    }
}
"""


_LOGITS_CUDA = (
    "#define REMAT_DH\n#define gated_read_backward read_logits_backward\n" + _READ_BACKWARD_CUDA
)


def _read_backward_sm90(
    x, rs, nw, z, w, bias, grad, dh, dl, dw, db, gate, dg, dlog, dbw, inv_scale, m, d, scale,
):
    """Specialize full 64x64 tiles with eight interleaved token splits."""
    if (
        nw is None or bias is None or nw.dtype != torch.float32 or bias.dtype != torch.float32
        or d < 512 or m % 512 or torch.compiler.is_compiling()
        or x.device.index != torch.cuda.current_device()
        or (dg is not None and dg.dtype != torch.float32)
        or x.data_ptr() % 16 or w.data_ptr() % 16 or grad.data_ptr() % 16 or z.data_ptr() % 16
    ):
        return False
    if rs.data_ptr() % 16 or not rs.is_contiguous():
        return False
    fill = _tensor_map_encoder()
    if fill is None:
        return False
    smem = 104 * 1024
    if dh is None:
        config = _sm90_kernel(x.device.index, "read_logits_backward", _LOGITS_CUDA, d, smem)
    else:
        config = _sm90_kernel(x.device.index, "gated_read_backward", _READ_BACKWARD_CUDA, d, smem)
    if config is None:
        return False
    kernel, launch = config
    # Use a per-call buffer and launch on the active PyTorch stream.
    values = array("Q", (
        x.data_ptr(), rs.data_ptr(), nw.data_ptr(), z.data_ptr(), w.data_ptr(), bias.data_ptr(),
        grad.data_ptr(), dh.data_ptr() if dh is not None else 0, dl.data_ptr(), dw.data_ptr(), db.data_ptr(),
        gate.data_ptr() if gate is not None else 0, dg.data_ptr() if dg is not None else 0,
        dlog.data_ptr() if dlog is not None else 0, dbw.data_ptr() if dbw is not None else 0,
        m // 512, 0, 0,
    ))
    struct.pack_into("f4xf", values, 16 * 8, inv_scale, scale)
    start, count = values.buffer_info()
    params = array("Q", range(start, start + 8 * count, 8))
    # Pass three 128-byte maps by value, aligned to 64 bytes. The launch
    # copies the map contents, so no host or device cache of pointers is needed.
    maps = array("Q", [0]) * 56
    ptr = (maps.buffer_info()[0] + 63) & ~63
    try:
        for index, width in ((0, 4 * d), (6, d), (3, 64)):
            fill(values[index], m, width, 64, 64, 2, ptr)
            params[index] = ptr
            ptr += 128
    except (TypeError, RuntimeError):
        return False
    stream = triton.runtime.driver.active.get_current_stream(x.device.index)
    launch(kernel.ptr, d // 16, 8, 1, 256, 1, 1, smem, stream, params.buffer_info()[0], 0)
    return True


@triton.jit
def _gated_read_recompute_bwd_kernel(
    STREAMS, RSTD, NW, Z, W_UP, B_READ, G_OUT,
    DH_HAT, D_LOGITS, DW_UP, DB_READ,
    GATE, GRAD, DLOG, DB, INV_SCALE,
    M, READ_SCALE,
    N: tl.constexpr, D: tl.constexpr, R: tl.constexpr,
    HAS_NW: tl.constexpr, HAS_BIAS: tl.constexpr,
    BM: tl.constexpr, BD: tl.constexpr, BR: tl.constexpr,
    EVEN_M: tl.constexpr, SPLITS: tl.constexpr, LARGE: tl.constexpr, MMA_TILE: tl.constexpr,
):
    """Recompute the gate while accumulating dW_up and db_read across token tiles."""
    tile = tl.program_id(0)
    group = tl.program_id(1)
    if GATE is not None:
        pid = group * tl.num_programs(0) + tile
        if pid < M // 512:
            _write_grad_tile(GATE, GRAD, DLOG, DB, pid, M, INV_SCALE)
    stream = tile // (D // BD)
    cols = tile * BD + tl.arange(0, BD)
    channels = (tile % (D // BD)) * BD + tl.arange(0, BD)
    ranks = tl.arange(0, BR)
    w_off = ranks[:, None] * (N * D) + cols[None, :]
    w = tl.load(W_UP + w_off, ranks[:, None] < R, other=0.0)
    if MMA_TILE:
        w = _swap_channel_groups(w)
        k = tl.arange(0, 64)
        # Bias and norm weight use the same channel permutation as w.
        cols = tile * 64 + k // 32 * 32 + k % 8 // 2 * 8 + k % 32 // 8 * 2 + k % 2
        a = tl.arange(0, 128)
        row_delta = a % 8 + a % 32 // 8 * 16 + a // 32 % 2 * 8
        half_col = (a // 64) * 32
        j = tl.arange(0, 32)
    if HAS_BIAS:
        bias = tl.load(B_READ + cols).to(tl.float32)
        # Delay the cross-warp reduction until all token tiles have contributed.
        db = tl.zeros((BM, BD), tl.float32)
    if HAS_NW:
        nw = tl.load(NW + cols).to(tl.float32)
    dw = tl.zeros((BR, BD), tl.float32)
    for start in range(group * BM, M, SPLITS * BM):
        rows = start + tl.arange(0, BM)
        if LARGE:
            rows = rows.to(tl.int64)
        live = tl.full((BM,), True, tl.int1) if EVEN_M else rows < M
        z = tl.load(Z + rows[:, None] * R + ranks[None, :],
                    live[:, None] & (ranks[None, :] < R), other=0.0)
        logits = tl.dot(z, w)
        if HAS_BIAS:
            logits += bias[None, :]
        if MMA_TILE:
            src = start + row_delta
            off = (src * (N * D) + tile * 64 + half_col)[:, None] + j[None, :]
            goff = (src * D + (tile % (D // 64)) * 64 + half_col)[:, None] + j[None, :]
            x = _to_mma_tile(tl.load(STREAMS + off)).to(tl.float32)
            rstd = tl.load(RSTD + rows * N + stream)
            gx = _to_mma_tile(tl.load(G_OUT + goff)).to(tl.float32) * (1.0 / N)
        else:
            off = rows[:, None] * (N * D) + cols[None, :]
            x = tl.load(STREAMS + off, live[:, None], other=0.0).to(tl.float32)
            rstd = tl.load(RSTD + rows * N + stream, live, other=0.0)
            gx = tl.load(G_OUT + rows[:, None] * D + channels[None, :],
                         live[:, None], other=0.0).to(tl.float32) * (1.0 / N)
        h = x * rstd[:, None]
        if HAS_NW:
            h *= nw[None, :]
        if MMA_TILE:
            dgate = gx * _round_bf16_fp32(h)
        else:
            dgate = gx * h.to(tl.bfloat16).to(tl.float32)
        sig = _gate_sigmoid(logits)
        gate = READ_SCALE * sig
        if MMA_TILE:
            dh = gx * _round_bf16_fp32(gate)
            tl.store(DH_HAT + off, _from_mma_tile(dh.to(tl.bfloat16)))
        else:
            dh = gx * gate.to(tl.bfloat16).to(tl.float32)
            tl.store(DH_HAT + off, dh.to(tl.bfloat16), live[:, None])
        dl = dgate * (gate * (1.0 - sig))
        if HAS_BIAS:
            db += dl
        dl_bf = dl.to(tl.bfloat16)
        if MMA_TILE:
            tl.store(D_LOGITS + off, _from_mma_tile(dl_bf))
        else:
            tl.store(D_LOGITS + off, dl_bf, live[:, None])
        dw = tl.dot(tl.trans(z), dl_bf, dw)
    if MMA_TILE:
        dw = _swap_channel_groups(dw)
    tl.store(DW_UP + group * (R * N * D) + w_off, dw, ranks[:, None] < R)
    if HAS_BIAS:
        tl.store(DB_READ + group * (N * D) + cols, tl.sum(db, axis=0))


@triton.jit
def _gated_read_saved_bwd_kernel(
    H_HAT, G_SAVE, G_OUT, DH_HAT, D_LOGITS,
    M, READ_SCALE,
    N: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Backward when g_read and H_hat are saved: produces d_H_hat_read and d_logits without recomputing z @ w_up."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask_md = live[:, None] & (cols < D)[None, :]
    gx = tl.load(G_OUT + rows[:, None] * D + cols[None, :], mask=mask_md, other=0.0).to(tl.float32) * (1.0 / N)
    inv_scale = 1.0 / tl.where(READ_SCALE == 0.0, 1.0, READ_SCALE)
    for s in tl.static_range(N):
        off = (rows[:, None] * N + s) * D + cols[None, :]
        g = tl.load(G_SAVE + off, mask=mask_md, other=0.0).to(tl.float32)
        h = tl.load(H_HAT + off, mask=mask_md, other=0.0).to(tl.float32)
        sig = g * inv_scale
        dh = gx * g
        dl = (gx * h) * (g * (1.0 - sig))
        tl.store(DH_HAT + off, dh.to(tl.bfloat16), mask=mask_md)
        tl.store(D_LOGITS + off, dl.to(tl.bfloat16), mask=mask_md)


@triton.jit
def _recompute_weight_grads_kernel(
    X, RSTD, NW, DZ, DW_LOG, PART_DOWN, PART_WRITE, WD, WW, DH,
    M, N: tl.constexpr, D: tl.constexpr, R: tl.constexpr,
    HAS_NW: tl.constexpr, HAS_WRITE: tl.constexpr,
    SPLITS: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr, BR: tl.constexpr,
    EVEN_M: tl.constexpr, PACK_ROUND: tl.constexpr,
):
    """Reuse each projection tile for dH and both FP32 parameter gradients."""
    col_block = tl.program_id(0)
    split = tl.program_id(1)
    stream = col_block // (D // BD)
    cols = col_block * BD + tl.arange(0, BD)
    ranks = tl.arange(0, BR)
    gates = tl.arange(0, 16)
    if HAS_NW:
        nw = tl.load(NW + cols).to(tl.float32)
    # Keep the projection weights resident across token tiles.
    wd = tl.load(WD + cols[:, None] * R + ranks[None, :], ranks[None, :] < R, 0.)
    if HAS_WRITE:
        ww = tl.load(WW + cols[:, None] * N + gates[None, :], gates[None, :] < N, 0.)
    acc = tl.zeros((BD, BR), tl.float32)
    if HAS_WRITE:
        acc_w = tl.zeros((BD, 16), tl.float32)
    for start in range(split * BM, M, SPLITS * BM):
        rows = start + tl.arange(0, BM)
        # Load directly in the layout needed for H.T @ dz.
        x_ptr = X + rows[None, :] * (N * D) + cols[:, None]
        rs_ptr = RSTD + rows * N + stream
        dz_ptr = DZ + rows[:, None] * R + ranks[None, :]
        if EVEN_M:
            x = tl.load(x_ptr)
            rs = tl.load(rs_ptr)
            dz = tl.load(dz_ptr, ranks[None, :] < R, 0.)
        else:
            x = tl.load(x_ptr, rows[None, :] < M, 0.)
            rs = tl.load(rs_ptr, rows < M, 0.)
            dz = tl.load(dz_ptr, (rows[:, None] < M) & (ranks[None, :] < R), 0.)
        dh_ptr = DH + rows[:, None] * (N * D) + cols[None, :]
        dh_bf = tl.load(dh_ptr, rows[:, None] < M, 0.)
        if PACK_ROUND:
            dh = _expand_pair(dh_bf)
        else:
            dh = dh_bf.to(tl.float32)
        # Round the down contribution before adding the write contribution.
        down = dh + tl.dot(dz, tl.trans(wd))
        if PACK_ROUND and HAS_WRITE:
            dh = _round_bf16_fp32(down)
        else:
            dh = down.to(tl.bfloat16)
        if HAS_WRITE:
            dw = tl.load(DW_LOG + rows[:, None] * N + gates[None, :],
                         (rows[:, None] < M) & (gates[None, :] < N), 0.)
            dh = (dh.to(tl.float32) + tl.dot(dw, tl.trans(ww))).to(tl.bfloat16)
        tl.store(dh_ptr, dh, rows[:, None] < M)
        h = x.to(tl.float32) * rs[None, :]
        if HAS_NW:
            h *= nw[:, None]
        ht = h.to(tl.bfloat16)
        acc = tl.dot(ht, dz, acc)
        if HAS_WRITE:
            acc_w = tl.dot(ht, dw, acc_w)
    base = split * (N * D) + cols
    tl.store(PART_DOWN + base[:, None] * R + ranks[None, :], acc, ranks[None, :] < R)
    if HAS_WRITE:
        tl.store(PART_WRITE + base[:, None] * N + gates[None, :], acc_w, gates[None, :] < N)


_JOINT_SMEM = 66 * 1024
_JOINT_MMA = r"""
INLINE unsigned pack(float a, float b) {
    unsigned q;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(q) : "f"(b), "f"(a));
    return q;
}
#define DREGS "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15," \
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define FOUR(d,n) "+f"(d[n]),"+f"(d[n+1]),"+f"(d[n+2]),"+f"(d[n+3])
#define OUT(d) FOUR(d,0),FOUR(d,4),FOUR(d,8),FOUR(d,12),FOUR(d,16),FOUR(d,20),FOUR(d,24),FOUR(d,28)
// K-major operands for dH, register H^T and MN-major right operand for dW.
INLINE void proj(float* d, U64 a, U64 b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
                 DREGS ", %32, %33, 1, 1, 1, 0, 0;" : OUT(d) : "l"(a),"l"(b));
}
#ifdef READ_ONLY
INLINE void grad(float* d, unsigned* a, U64 b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
                 DREGS ", {%32,%33,%34,%35}, %36, 1, 1, 1, 1;" :
                 OUT(d) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b));
}
#else
INLINE void grad(float* d, unsigned* a, U64 b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
                 "{%36,%37,%38,%39}, %40, 1, 1, 1, 1;" :
                 OUT(d),FOUR(d,32) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b));
}
#endif
INLINE void fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
INLINE void wait() {
    asm volatile("wgmma.commit_group.sync.aligned;\n\twgmma.wait_group.sync.aligned 0;" ::: "memory");
}
"""

_JOINT_CUDA = r"""
#ifdef READ_ONLY
constexpr bool WRITE = false;
#define JOINT_KERNEL joint_read_backward
#else
constexpr bool WRITE = true;
#define JOINT_KERNEL joint_backward
#endif
// One warpgroup owns a 64-channel stripe and one of four token splits.
// All matrices use the same 128-byte swizzle, including the narrow
// operands. This lets a single WGMMA form 64 down and 4 write columns.
using U64 = unsigned long long;
using Vec = uint4;
#define INLINE __device__ __forceinline__
INLINE unsigned sm(const void* p) { return __cvta_generic_to_shared(p); }
INLINE int sw(int i) { return i ^ ((i >> 3) & 7); }
INLINE void fetch(Vec* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                 "r"(sm(dst)), "l"(src) : "memory");
}
INLINE void write_tile(Vec* extra, int col, const uint2* src, int t) {
    // Fill two vectors per row for the K=16 write contribution to dH.
    // Only the first vector is needed by the 72-column weight gradient.
    int row = t & 63;
    uint2 v = src[row];
    extra[sw(row*8 + col + (t>>6))] = t < 64 ? make_uint4(v.x,v.y,0,0) : make_uint4(0,0,0,0);
}
// Each stage holds a 64-row token tile. The same dZ and write logit
// gradients serve as A for dH and transposed B for the weight gradients.
struct alignas(1024) Stage {
    Vec x[512], dh[512], dz[512];
    float4 rs[64];
};
struct alignas(1024) Tiles {
    Vec wd[512];
    Stage buf[2];
    // Two dL slots followed by the resident write weights, side by side.
    Vec extra[512];
};
INLINE U64 desc(const Vec* p, U64 lead=1) {
    return (sm(p) >> 4) | (lead << 16) | (64ull << 32) | (1ull << 62);
}
INLINE void prefetch(Tiles& tiles, int slot, int row, int stride, int col, int m,
                     const Vec* x, const Vec* dh, const Vec* dz,
                     const uint2* dl, const float4* rs) {
    Stage& s = tiles.buf[slot];
    const int t = threadIdx.x;
    if (row < m) {
        #pragma unroll
        for (int i=0; i<512; i+=128) {
            int index = (row + (t+i)/8)*stride + col + (t&7);
            fetch(s.x + sw(t+i), x + index);
            fetch(s.dh + sw(t+i), dh + index);
            fetch(s.dz + sw(t+i), dz + row*8 + t+i);
        }
        if (WRITE) write_tile(tiles.extra,2*slot,dl+row,t);
        if (WRITE) {
            if (t < 64) fetch(reinterpret_cast<Vec*>(s.rs + t),rs + row + t);
        } else {
            // Use all lanes for the norm factors when there is no write tile.
            reinterpret_cast<float2*>(s.rs)[t] = reinterpret_cast<const float2*>(rs+row)[t];
        }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
}
""" + _JOINT_MMA + r"""
extern "C" __global__ __launch_bounds__(128,3)
void JOINT_KERNEL(const Vec* __restrict__ x, const float4* __restrict__ rs,
                    const float* __restrict__ nw, const Vec* __restrict__ dz,
                    const uint2* __restrict__ dl, float2* __restrict__ pd, float2* __restrict__ pw,
                    const Vec* __restrict__ wd, const uint2* __restrict__ ww,
                    Vec* __restrict__ dh, long long m, long long width) {
    static_assert(sizeof(Tiles)==66*1024, "Unexpected tile padding");
    extern __shared__ __align__(1024) unsigned char mem[];
    Tiles& tiles = *reinterpret_cast<Tiles*>(mem);
    const int t=threadIdx.x, lane=t&31, warp=t>>5;
    const int stripe=blockIdx.x, g=blockIdx.y, stream=stripe/(gridDim.x/4);
    const int stride=width/2, col=stripe*8, start=g*64;
    const int r=warp*16+lane/4, c=lane%4;
    const float w0=nw[stripe*64+r], w1=nw[stripe*64+r+8];
    #pragma unroll
    for (int i=0; i<512; i+=128)
        fetch(tiles.wd+sw(t+i),wd+stripe*512+t+i);
    if (WRITE) write_tile(tiles.extra,4,ww+stripe*64,t);
    prefetch(tiles,0,start,stride,col,m,x,dh,dz,dl,rs);
    float ad[WRITE ? 36 : 32]={};
#ifdef READ_ONLY
    #pragma unroll 1
#else
    #pragma unroll 2
#endif
    for (int row=start, it=0; row<m; row+=256,++it) {
        Stage& s=tiles.buf[it&1];
        prefetch(tiles,(it+1)&1,row+256,stride,col,m,x,dh,dz,dl,rs);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        // Load dH in accumulator order, then start the down projection.
        float h[32];
        const int base=(warp*16+(lane&15))*8+lane/16;
        #pragma unroll
        for (int k=0;k<4;++k) {
            unsigned a[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" :
                "=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]) : "r"(sm(s.dh+sw(base+2*k))) : "memory");
            #pragma unroll
            for (int j=0;j<4;++j) {
                h[k*8+j*2]=__uint_as_float(a[j]<<16);
                h[k*8+j*2+1]=__uint_as_float(a[j]&0xffff0000u);
            }
        }
        fence();
        #pragma unroll
        for (int k=0;k<4;++k) proj(h,desc(s.dz)+2*k,desc(tiles.wd)+2*k);
        // Normalize X in transposed register fragments while dH is in flight.
        unsigned a[16];
        #pragma unroll
        for (int k=0;k<4;++k) {
            unsigned b[4];
            int idx=(k*16+(lane&7)+lane/16*8)*8+warp*2+(lane/8&1);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" :
                "=r"(b[0]),"=r"(b[1]),"=r"(b[2]),"=r"(b[3]) : "r"(sm(s.x+sw(idx))) : "memory");
            #pragma unroll
            for (int j=0;j<4;++j) {
                const float* rr=reinterpret_cast<float*>(s.rs)+(k*16+c*2+(j/2)*8)*4+stream;
                float v=(j&1)?w1:w0;
                a[4*k+j]=pack(__uint_as_float(b[j]<<16)*rr[0]*v,
                              __uint_as_float(b[j]&0xffff0000u)*rr[4]*v);
            }
        }
        wait();
        if (WRITE) {
            // The write projection must start from the BF16-rounded down result.
            // Issue both weight gradients in the same group as that projection.
            #pragma unroll
            for (int j=0;j<32;++j) h[j]=__uint_as_float(pack(0.f,h[j]));
        }
        fence();
        // The B descriptor steps from the 64 adjacent dZ columns to
        // this slot's dL columns. Both dot products retain K order.
        U64 b = desc(s.dz);
        if (WRITE) {
            int col = (it & 1)*2;
            proj(h,desc(tiles.extra)+col,desc(tiles.extra)+4);
            constexpr int stage = sizeof(Stage)/sizeof(Vec);
            constexpr int dz_offset = (sizeof(s.x)+sizeof(s.dh))/sizeof(Vec);
            int lead = (2-(it&1))*stage - dz_offset + col;
            b = desc(s.dz,lead);
        }
        #pragma unroll
        for (int k=0;k<4;++k) grad(ad,a+4*k,b+128*k);
        wait();
        #pragma unroll
        for (int k=0;k<4;++k) {
            float* v=h+k*8;
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::
                "r"(sm(s.dh+sw(base+2*k))),"r"(pack(v[0],v[1])),"r"(pack(v[2],v[3])),
                "r"(pack(v[4],v[5])),"r"(pack(v[6],v[7])) : "memory");
        }
        // Only the thread reading a given vector can prefetch over it.
        __syncthreads();
        #pragma unroll
        for(int i=0;i<512;i+=128)
            dh[(row+(t+i)/8)*stride+col+(t&7)]=s.dh[sw(t+i)];
    }
    int out=g*gridDim.x*64+stripe*64+r;
    #pragma unroll
    for (int i=0;i<16;i++)
        pd[(out+(i&1)*8)*32+i/2*4+c]=make_float2(ad[2*i],ad[2*i+1]);
    if (WRITE && c<2) {
        pw[out*2+c]=make_float2(ad[32],ad[33]);
        pw[(out+8)*2+c]=make_float2(ad[34],ad[35]);
    }
}
"""
_JOINT_READ_CUDA = "#define READ_ONLY\n" + _JOINT_CUDA


_HEAD_SMEM = 67 * 1024
_PAIR_SMEM = 75 * 1024
_REMAT_CUDA = r"""
using U64 = unsigned long long;
using Vec = uint4;
#define INLINE __device__ __forceinline__
INLINE unsigned sm(const void* p) { return __cvta_generic_to_shared(p); }
INLINE int sw(int i) { return i ^ ((i >> 3) & 7); }
// One lane transfers X, Z, dZ and the RMS factors for one slot while
// the full warpgroup uses the other. Each slot has its own TMA barrier.
struct alignas(1024) Stage {
    Vec x[512], z[512], dz[512];
    float4 rs[64];
};
struct alignas(1024) Tiles {
    Vec wd[512],wu[512];
    Stage buf[2];
#ifndef READ_ONLY
    // Double-buffer the four write-logit derivatives and keep the
    // permuted write weights resident in the same 128-byte rows.
    Vec extra[512];
#endif
    U64 mb[2];
};
INLINE U64 desc(const Vec* p, U64 lead=1) {
    return (sm(p) >> 4) | (lead << 16) | (64ull << 32) | (1ull << 62);
}

struct __align__(64) Map { U64 words[16]; };
INLINE void copy_tile(Vec *dest, const Map* src, int col, int row, unsigned b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2,%3}], [%4];" ::
                 "r"(sm(dest)), "l"(src), "r"(col), "r"(row), "r"(b) : "memory");
}
INLINE void fill(Tiles& tt,int slot,int row,const Map *X,const Map *DZ,const Map *Z,
                 const float4 *rs, int col) {
    Stage& p=tt.buf[slot];
    unsigned b=sm(&tt.mb[slot]);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 25600;" :: "r"(b) : "memory");
    copy_tile(p.x,X,col,row,b);
    copy_tile(p.z,Z,0,row,b);
    copy_tile(p.dz,DZ,0,row,b);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1], 1024, [%2];" ::
                 "r"(sm(p.rs)), "l"(rs+row), "r"(b) : "memory");
}
INLINE void ready(U64 *mb, int phase) {
    asm volatile("{ .reg .pred p; CHECK: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; "
                 "@!p bra CHECK; }" :: "r"(sm(mb)), "r"(phase) : "memory");
}
""" + _JOINT_MMA + _GATE_MATH + r"""
// Exchange the two-bit channel-pair and lane indices. The permutation
// is its own inverse and preserves the two elements within each pair.
INLINE int perm(int i) { return (i&33) | ((i&24)>>2) | ((i&6)<<2); }
INLINE void gate_op(float* d, U64 a, U64 b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
                 DREGS ", %32, %33, 1, 1, 1, 0, 1;" : OUT(d) : "l"(a),"l"(b));
}
#ifdef READ_ONLY
constexpr int columns=32;
#else
constexpr int columns=36;
#endif
extern "C" __global__ __launch_bounds__(128,3)
void joint_head_backward(const __grid_constant__ Map x, const float4* rs, const float* nw,
                         const __grid_constant__ Map dz, float2* pd, const Vec* wd,
                         Vec* dh, long long m, const __grid_constant__ Map z,
                         const Vec* wu, const Vec* upstream, const float* bias, float scale,
                         const uint2* dl, const uint2* ww, float2* pw) {
    static_assert(sizeof(Tiles)<=(columns==32 ? 67 : 75)*1024, "Unexpected tile padding");
    extern __shared__ __align__(1024) unsigned char mem[];
    Tiles& tiles = *reinterpret_cast<Tiles*>(mem);
    const int t=threadIdx.x, lane=t&31, warp=t>>5;
    const int stripe=blockIdx.x, g=blockIdx.y, stream=stripe/(gridDim.x/4);
    constexpr int stride=D/2;
    const int col=stripe*8, start=g*64;
    const int r=warp*16+lane/4, c=lane%4;
    const float w0=nw[stripe*64+r], w1=nw[stripe*64+r+8];

    if(!t) {
        #pragma unroll
        for(int i=0;i<2;i++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sm(&tiles.mb[i])) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        fill(tiles,0,start,&x,&dz,&z,rs,stripe*64);
    }

    // Arrange both projection weights in the read gradient's channel
    // order. Each lane then loads upstream and stores dH as four uint4s.
    float bval[16];
    #pragma unroll
    for(int j=0;j<16;j++)
        bval[j]=bias[stripe*64+c*8+j%8+j/8*32];
    #pragma unroll
    for (int i=0;i<512;i+=128) {
        int row=(t+i)/8;
        tiles.wd[sw(perm(row)*8+t%8)]=wd[stripe*512+t+i];
        Pack w;
        w.v=wu[row*stride+col+t%8];
        #pragma unroll
        for(int q=0;q<4;q++)
            ((unsigned*)tiles.wu)[sw(row*8+(t&4)+q)*4+t%4]=w.u[q];
    }

#ifndef READ_ONLY
    // dH is permuted for vector stores. dW retains natural channel order.
    uint2 w=ww[stripe*64+(t&63)];
    int p=perm(t&63)*8+4+(t>>6);
    tiles.extra[sw(p)] = t<64 ? make_uint4(w.x,w.y,0,0) : make_uint4(0,0,0,0);
    // Zero both K=16 slots once. Subsequent copies replace exactly
    // four BF16 columns per row, leaving the other twelve at zero.
    const int offset=(t&63)*8+(t>>6);
    tiles.extra[sw(offset)]=make_uint4(0,0,0,0);
    tiles.extra[sw(offset+2)]=make_uint4(0,0,0,0);
    __syncthreads();
    auto load_write = [&](int row,int col) {
        if(t<64)
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::
                "r"(sm(tiles.extra+sw(t*8+col))),"l"(dl+row+t) : "memory");
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    load_write(start,0);
#endif
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    float ad[columns]={};

    Pack input[4];
    #pragma unroll
    for (int j=0;j<4;j++)
        input[j].v=upstream[(start+r+(j&1)*8)*(D/8)+(stripe%(D/64))*8+c+(j/2)*4];

#ifdef READ_ONLY
    #pragma unroll 1
#else
    #pragma unroll 2
#endif
    for (int row=start, it=0; row<m; row+=256,++it) {
        Stage& s=tiles.buf[it&1];
#ifndef READ_ONLY
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        if(!t) ready(tiles.mb+(it&1),(it/2)&1);
        // Publish the current slot and release every warp's X, dZ
        // and write-logit reads before refilling the opposite slot.
        __syncthreads();
        if(!t && row+256<m) fill(tiles,(it+1)&1,row+256,&x,&dz,&z,rs,stripe*64);
#ifndef READ_ONLY
        if(row+256<m) load_write(row+256,2*((it+1)&1));
#endif

        // Use the same biased matrix multiply and the same BF16 rounding
        // of the gate and the direct gradient as gated_read_backward.
        float h[32];
        #pragma unroll
        for(int i=0;i<32;i++) h[i]=bval[i%2+(i/4)*2];
        fence();
        #pragma unroll
        for(int k=0;k<4;k++) gate_op(h,desc(s.z)+2*k,desc(tiles.wu)+128*k);
        wait();

        #pragma unroll
        for(int j=0;j<4;j++) {
            #pragma unroll
            for(int f=0;f<8;f++) {
                int k=(j/2)*16+(f/2)*4+(j&1)*2+(f&1);
                h[k]=roundbf((input[j].get(f)*.25f)*roundbf(scale*sigmoid(h[k])));
            }
        }

        fence();
        #pragma unroll
        for (int k=0;k<4;++k) proj(h,desc(s.dz)+2*k,desc(tiles.wd)+2*k);
        // Build normalized X^T fragments while dZ @ W_down^T is in flight.
        unsigned a[16];
        #pragma unroll
        for (int k=0;k<4;++k) {
            unsigned b[4];
            int idx=(k*16+(lane&7)+lane/16*8)*8+warp*2+(lane/8&1);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" :
                "=r"(b[0]),"=r"(b[1]),"=r"(b[2]),"=r"(b[3]) : "r"(sm(s.x+sw(idx))) : "memory");
            #pragma unroll
            for (int j=0;j<4;++j) {
                const float* rr=reinterpret_cast<float*>(s.rs)+(k*16+c*2+(j/2)*8)*4+stream;
                float v=(j&1)?w1:w0;
                a[4*k+j]=pack(__uint_as_float(b[j]<<16)*rr[0]*v,
                              __uint_as_float(b[j]&0xffff0000u)*rr[4]*v);
            }
        }
        // Fetch the next upstream gradient during the current projections.
        if(row+256<m) {
            #pragma unroll
            for (int j=0;j<4;j++)
                input[j].v=upstream[(row+256+r+(j&1)*8)*(D/8)+(stripe%(D/64))*8+c+(j/2)*4];
        }
        wait();

#ifndef READ_ONLY
        #pragma unroll
        for (int j=0;j<32;++j) h[j]=roundbf(h[j]);
#endif
        fence();
#ifdef READ_ONLY
        U64 b = desc(s.dz);
#else
        int slot=it&1;
        proj(h,desc(tiles.extra)+2*slot,desc(tiles.extra)+4);
        constexpr int step=sizeof(Stage)/sizeof(Vec);
        // B starts at dZ, then advances to the four write columns.
        // Both shared offsets and the descriptor stride count 16-byte vectors.
        constexpr int dz_offset=(sizeof(s.x)+sizeof(s.z))/sizeof(Vec);
        int lead=(2-slot)*step-dz_offset+2*slot;
        U64 b=desc(s.dz,lead);
#endif
        #pragma unroll
        for(int k=0;k<4;++k) grad(ad,a+4*k,b+128*k);
        wait();

        #pragma unroll
        for(int j=0;j<4;j++) {
            Pack out;
            #pragma unroll
            for(int q=0;q<4;q++) {
                int k=(j/2)*16+q*4+(j&1)*2;
                out.put(q,h[k],h[k+1]);
            }
            int dst=(row+r+(j&1)*8)*stride+col+c+(j/2)*4;
            dh[dst]=out.v;
        }
    }
    int out=g*gridDim.x*64+stripe*64+r;
    #pragma unroll
    for (int i=0;i<16;i++)
        pd[(out+(i&1)*8)*32+i/2*4+c]=make_float2(ad[2*i],ad[2*i+1]);
#ifndef READ_ONLY
    if(c<2) {
        pw[out*2+c]=make_float2(ad[32],ad[33]);
        pw[(out+8)*2+c]=make_float2(ad[34],ad[35]);
    }
#endif
}
"""
_PAIR_CUDA = "#define joint_head_backward joint_pair_backward\n" + _REMAT_CUDA
_HEAD_CUDA = "#define READ_ONLY\n" + _REMAT_CUDA


def _prepare_remat(x, z, wd, m, d, ww=None):
    """Prepare both projections before omitting the direct dH store."""
    device = x.device.index
    if (
        device != torch.cuda.current_device()
        or not x.is_contiguous() or not z.is_contiguous() or not wd.is_contiguous()
        or x.data_ptr() % 16 or wd.data_ptr() % 16 or z.data_ptr() % 16
    ):
        return None
    if ww is None:
        config = _sm90_kernel(device, "joint_head_backward", _HEAD_CUDA, d, _HEAD_SMEM)
    else:
        if not ww.is_contiguous() or ww.data_ptr() % 8:
            return None
        config = _sm90_kernel(device, "joint_pair_backward", _PAIR_CUDA, d, _PAIR_SMEM)
    fill = _tensor_map_encoder()
    if config is None or fill is None:
        return None
    dz = torch.empty_like(z)
    maps = array("Q", [0]) * 56
    ptr = (maps.buffer_info()[0] + 63) & ~63
    try:
        for tensor, width in ((x, 4 * d), (dz, 64), (z, 64)):
            fill(tensor.data_ptr(), m, width, 64, 64, 2, ptr)
            ptr += 128
    except (TypeError, RuntimeError):
        return None
    return config, dz, maps


def _joint_remat(plan, rs, nw, wd, wu, bias, grad, dh, scale, m, d, dl=None, ww=None):
    """Recreate the gate and compute dH and the projection weight gradients."""
    (kernel, launch), _, maps = plan
    parts = dh.new_empty((4, 4 * d, 64), dtype=torch.float32)
    write = dh.new_empty((4, 4 * d, 4), dtype=torch.float32) if dl is not None else None
    values = array("Q", (
        0, rs.data_ptr(), nw.data_ptr(), 0, parts.data_ptr(), wd.data_ptr(),
        dh.data_ptr(), m, 0, wu.data_ptr(), grad.data_ptr(), bias.data_ptr(), 0,
        dl.data_ptr() if dl is not None else 0, ww.data_ptr() if ww is not None else 0,
        write.data_ptr() if write is not None else 0,
    ))
    struct.pack_into("f", values, 12 * 8, scale)
    start, count = values.buffer_info()
    params = array("Q", range(start, start + 8 * count, 8))
    ptr = (maps.buffer_info()[0] + 63) & ~63
    params[0], params[3], params[8] = ptr, ptr + 128, ptr + 256
    stream = triton.runtime.driver.active.get_current_stream(dh.device.index)
    smem = _HEAD_SMEM if dl is None else _PAIR_SMEM
    launch(kernel.ptr, d // 16, 4, 1, 128, 1, 1, smem, stream, params.buffer_info()[0], 0)
    return parts, write


def _joint_backward(x, rs, nw, dz, dl, pd, pw, wd, ww, dh, m, d):
    """Run on aligned four-stream tiles, with no padding in global memory."""
    if (
        nw is None or nw.dtype != torch.float32 or not nw.is_contiguous()
        or not x.is_contiguous() or not rs.is_contiguous()
        or rs.data_ptr() % 16 or dz.dtype != torch.bfloat16
        or x.data_ptr() % 16 or wd.data_ptr() % 16
        or (ww is not None and (ww.data_ptr() % 8 or not ww.is_contiguous()))
        or torch.cuda.current_device() != x.device.index or torch.compiler.is_compiling()
    ):
        return False
    if dl is None:
        config = _sm90_kernel(x.device.index, "joint_read_backward", _JOINT_READ_CUDA, smem=_JOINT_SMEM)
    else:
        config = _sm90_kernel(x.device.index, "joint_backward", _JOINT_CUDA, smem=_JOINT_SMEM)
    if config is None:
        return False
    kernel, launch = config
    stream = triton.runtime.driver.active.get_current_stream(x.device.index)
    values = array("Q", (
        x.data_ptr(), rs.data_ptr(), nw.data_ptr(), dz.data_ptr(), dl.data_ptr() if dl is not None else 0,
        pd.data_ptr(), pw.data_ptr() if pw is not None else 0, wd.data_ptr(), ww.data_ptr() if ww is not None else 0,
        dh.data_ptr(), m, d,
    ))
    start, count = values.buffer_info()
    params = array("Q", range(start, start + 8 * count, 8))
    launch(kernel.ptr, d // 16, 4, 1, 128, 1, 1, _JOINT_SMEM, stream, params.buffer_info()[0], 0)
    return True


def _recompute_weight_partials(streams, rstd, nw, dz, dw_log, wd, ww, dh, mma_layout):
    """Accumulate both projections into dh in place and return their FP32 weight partials."""
    m, r = dz.shape
    n, d = streams.shape[-2:]
    bm, bd = 64, 64
    # Split long reductions across CTAs. Keep partial sums in FP32 until
    # the final cast to the same output dtype as the two BF16 matmuls.
    splits = min(4, triton.cdiv(m, 128))
    partial = streams.new_empty((splits, n * d, r), dtype=torch.float32)
    write = None
    if dw_log is not None:
        write = streams.new_empty((splits, n * d, n), dtype=torch.float32)
    if (
        mma_layout and n == 4 and r == 64 and m % 256 == 0 and splits == 4
        and _joint_backward(streams, rstd, nw, dz, dw_log, partial, write, wd, ww, dh, m, d)
    ):
        return partial, write
    _launch(
        _recompute_weight_grads_kernel, (n * d // bd, splits),
        streams, rstd, nw, dz, dw_log, partial, write, wd, ww, dh,
        m, n, d, r, nw is not None, dw_log is not None,
        splits, bm, bd, max(16, triton.next_power_of_2(r)), m % bm == 0,
        PACK_ROUND=mma_layout,
        num_warps=4, num_stages=3,
    )
    return partial, write


@triton.jit
def _sum_parts(P, OUT, pid, SIZE: tl.constexpr, COUNT: tl.constexpr,
               ROWS: tl.constexpr, BLOCK: tl.constexpr, ROUND_BF16: tl.constexpr):
    rows = tl.arange(0, ROWS)
    cols = pid * BLOCK + tl.arange(0, BLOCK)
    offsets = rows[:, None] * SIZE + cols[None, :]
    mask = (rows[:, None] < COUNT) & (cols[None, :] < SIZE)
    grad = tl.sum(tl.load(P + offsets, mask, 0.), 0)
    # Preserve BF16 matmul output rounding for the down and write projections.
    if ROUND_BF16:
        grad = grad.to(tl.bfloat16)
    tl.store(OUT + cols, grad, mask=cols < SIZE)


@triton.jit
def _reduce_grad_kernel(
    PD, PW, PU, PB, PN, DOWN, WRITE, UP, BIAS, NORM, PBW, BWRITE, SBW,
    C: tl.constexpr, R: tl.constexpr, N: tl.constexpr, SD: tl.constexpr,
    SU: tl.constexpr, SN: tl.constexpr, ROWS: tl.constexpr, BN: tl.constexpr, BLOCK: tl.constexpr,
):
    """One grid for all parameter gradients with FP32 partial sums."""
    pid = tl.program_id(0)
    # Schedule the longer write bias and RMSNorm reductions first.
    if PBW is not None:
        if pid < N:
            cols = tl.arange(0, 128)
            total = tl.zeros((128,), tl.float32)
            for start in range(0, SBW, 128):
                total += tl.load(PBW + pid * SBW + start + cols, start + cols < SBW, 0.)
            tl.store(BWRITE + pid, tl.sum(total, 0))
            return
        pid -= N
    if SN:
        if pid < tl.cdiv(C, 32):
            _sum_parts(PN, NORM, pid, C, SN, BN, 32, False)
            return
        pid -= tl.cdiv(C, 32)
    if pid < tl.cdiv(C * R, BLOCK):
        _sum_parts(PD, DOWN, pid, C * R, SD, ROWS, BLOCK, True)
        return
    pid -= tl.cdiv(C * R, BLOCK)
    if N:
        if pid < tl.cdiv(C * N, BLOCK):
            _sum_parts(PW, WRITE, pid, C * N, SD, ROWS, BLOCK, True)
            return
        pid -= tl.cdiv(C * N, BLOCK)
    if pid < tl.cdiv(C * R, BLOCK):
        _sum_parts(PU, UP, pid, C * R, SU, ROWS, BLOCK, False)
        return
    if PB is not None:
        _sum_parts(PB, BIAS, pid - tl.cdiv(C * R, BLOCK), C, SU, ROWS, BLOCK, False)


def _reduce_weight_grads(parts, dtypes, bw_parts, bw_dtype):
    pd, pw, pu, pb, pn = parts
    sd, c, r = pd.shape
    n = pw.shape[2] if pw is not None else 0
    sn = pn.shape[0] if pn is not None else 0
    outputs = tuple(
        p.new_empty(p.shape[1:], dtype=dt) if p is not None else None
        for p, dt in zip(parts, dtypes)
    )
    # Match both projection split counts, including short sequences.
    rows = triton.next_power_of_2(max(sd, pu.shape[0]))
    block = min(512, 4096 // rows)
    grid = 2 * triton.cdiv(c * r, block) + triton.cdiv(c * n, block)
    if pb is not None:
        grid += triton.cdiv(c, block)
    if sn:
        grid += triton.cdiv(c, 32)
    bw = None
    if bw_parts is not None:
        bw = bw_parts.new_empty((n,), dtype=bw_dtype)
        grid += n
    _launch(
        _reduce_grad_kernel, (grid,),
        *parts, *outputs, bw_parts, bw, bw_parts.shape[1] if bw_parts is not None else 0,
        c, r, n, sd, pu.shape[0], sn, rows, triton.next_power_of_2(max(1, sn)), block,
    )
    return (*outputs, bw)


@triton.jit
def _gated_projection_bwd_kernel(
    DZ, WD, D_WRITE, WW, DH,
    M, F: tl.constexpr, R: tl.constexpr, N: tl.constexpr,
    BM: tl.constexpr, BF: tl.constexpr, BR: tl.constexpr,
):
    """Add both projection gradients to dH in one pass, preserving the BF16 rounding between adds."""
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BF + tl.arange(0, BF)
    k = tl.arange(0, BR)
    s = tl.arange(0, 16)
    live = rows < M
    dz = tl.load(DZ + rows[:, None] * R + k[None, :],
                 live[:, None] & (k[None, :] < R), other=0.0)
    wd = tl.load(WD + cols[:, None] * R + k[None, :], k[None, :] < R, other=0.0)
    if D_WRITE is not None:
        dw = tl.load(D_WRITE + rows[:, None] * N + s[None, :],
                     live[:, None] & (s[None, :] < N), other=0.0)
        ww = tl.load(WW + cols[:, None] * N + s[None, :], s[None, :] < N, other=0.0)
    off = rows[:, None] * F + cols[None, :]
    dh = tl.load(DH + off, live[:, None], other=0.0).to(tl.float32)
    dh = (dh + tl.dot(dz, tl.trans(wd))).to(tl.bfloat16)
    if D_WRITE is not None:
        dh = dh.to(tl.float32) + tl.dot(dw, tl.trans(ww))
    tl.store(DH + off, dh.to(tl.bfloat16), live[:, None])


@triton.jit
def _write_logits_bwd_kernel(
    GATE, GRAD, DLOG, DB_PARTS, M, INV_SCALE, N: tl.constexpr, BM: tl.constexpr,
):
    # One partial bias gradient per tile. Reduce the FP32 values before
    # rounding the matrix input to BF16.
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    cols = tl.arange(0, N)
    offs = rows[:, None] * N + cols[None, :]
    valid = rows[:, None] < M
    g = tl.load(GATE + offs, valid, other=0.0).to(tl.float32)
    dg = tl.load(GRAD + offs, valid, other=0.0).to(tl.float32)
    dl = dg * (g * (1.0 - g * INV_SCALE))
    tl.store(DLOG + offs, dl.to(tl.bfloat16), valid)
    if DB_PARTS is not None:
        tl.store(DB_PARTS + cols * tl.num_programs(0) + pid, tl.sum(dl, axis=0))


def _write_logits_bwd(gate, grad, scale, bias_dtype):
    b, t, n = gate.shape
    m = b * t
    bm = 128
    groups = triton.cdiv(m, bm)
    dlog = torch.empty((m, n), dtype=torch.bfloat16, device=gate.device)
    parts = torch.empty((n, groups), dtype=torch.float32, device=gate.device) if bias_dtype is not None else None
    _launch(
        _write_logits_bwd_kernel, (groups,),
        gate.contiguous(), grad.contiguous(), dlog, parts, m, 1.0 / scale, N=n, BM=bm,
        num_warps=1, enable_fp_fusion=False,
    )
    return dlog, parts


@triton.jit
def _row_ss_kernel(X, SS, D: tl.constexpr, BD: tl.constexpr):
    """Standalone inputs need only the row statistic, never a full normalized buffer."""
    row = tl.program_id(0)
    cols = tl.arange(0, BD)
    x = tl.load(X + row * D + cols, cols < D, other=0.).to(tl.float32)
    tl.store(SS + row, tl.sum(x * x, axis=0))


@triton.jit
def _cast_projection_weights_kernel(
    WD, WU, WW, DOWN, UP, WRITE, PACKED, D: tl.constexpr, WRITE_SIZE: tl.constexpr, BLOCK: tl.constexpr,
    X, SS, BD: tl.constexpr,
):
    """Round projection weights and optionally compute independent RMS statistics."""
    pid = tl.program_id(0)
    if SS is not None:
        # Standalone rows and 4*D by 64 projection weights share one grid.
        # Keep the standalone four-warp reduction order for each row.
        rows = tl.num_programs(0) - (D * 256 // BLOCK)
        if pid < rows:
            _row_ss_kernel(X, SS, D, BD)
            return
        pid -= rows
    start = pid * BLOCK
    offsets = start + tl.arange(0, BLOCK)
    down = tl.load(WD + offsets)
    up = tl.load(WU + offsets)
    tl.store(DOWN + offsets, down.to(tl.bfloat16))
    tl.store(UP + offsets, up.to(tl.bfloat16))
    if PACKED is not None:
        # Two contiguous 64x64 WGMMA tiles per channel block. Transpose
        # the 4x4 channel pairs so a lane consumes eight adjacent BF16s.
        pos = offsets % D // 32 * 8192 + offsets // (2 * D) % 2 * 4096
        pos += offsets // (4 * D) * 64 + offsets // D % 2 * 32
        pos += offsets // 2 % 4 * 8 + offsets // 8 % 4 * 2 + offsets % 2
        tl.store(PACKED + pos, up.to(tl.bfloat16))
    if WW is not None:
        if start < WRITE_SIZE:
            tl.store(WRITE + offsets, tl.load(WW + offsets).to(tl.bfloat16))


def _projection_weights(down, up, write, cast_together, packed, x=None, ss=None):
    # On this path N=4 and D is a multiple of 64, so each flattened
    # matrix consists of full 256-element blocks, including the write gate.
    if cast_together:
        wd = torch.empty_like(down, dtype=torch.bfloat16)
        wu = torch.empty_like(up, dtype=torch.bfloat16)
        ww = torch.empty_like(write, dtype=torch.bfloat16) if write is not None else None
        d = up.shape[1] // 4
        rows = ss.numel() if ss is not None else 0
        _launch(
            _cast_projection_weights_kernel, (down.numel() // 256 + rows,),
            down, up, write, wd, wu, ww, packed, d, write.numel() if write is not None else 0,
            256, x, ss, triton.next_power_of_2(d), num_warps=4 if rows else 1,
        )
        return wd, wu, ww
    return (
        down.to(torch.bfloat16), up.to(torch.bfloat16).contiguous(),
        write.to(torch.bfloat16).contiguous() if write is not None else None,
    )


# Each warpgroup owns one stream of 64 rows. One WGMMA computes both
# projections from normalized registers, with four zero padding columns.
# After the final dot, reuse the copy slots for the FP32 stream reduction.
_PROJECTION_SM90 = r"""
using u32 = unsigned;
using u64 = unsigned long long;
using bf = unsigned short;
constexpr int TILE = 8192;  // bytes per 64x64 activation or weight tile
constexpr int STREAM_BYTES = (READ_ONLY ? 6 : 7) * TILE;
extern __shared__ __align__(1024) unsigned char tiles[];

template<bool Streaming>
__device__ __forceinline__ void copy8(u32 base, u32 sw, const bf* p, u64 policy = 0) {
    if constexpr (Streaming) {
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                     :: "r"(base + 16 * sw), "l"(p), "l"(policy) : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(base + 16 * sw), "l"(p) : "memory");
    }
}

__device__ __forceinline__ void fetch(u32 b, u32 a, const bf* x, const bf* wd,
                                       const bf* ww, int step, u64 policy) {
    u32 tid = threadIdx.x % 128;
    // Adding 128 vectors leaves the low bits of the 128-byte swizzle unchanged.
    u32 sw = tid ^ ((tid >> 3) & 7);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        copy8<false>(b, sw + 128 * i, wd + step * 4096 + i * 1024);
        copy8<true>(a, sw + 128 * i, x + step * 64 + i * D * 64, policy);
    }
    // The narrow write projection needs only one column of 16-byte
    // vectors per slot. Two warps copy the weights, the other two
    // zero the padding through the ignore-src operand of the same instruction.
    if (!READ_ONLY) {
        u32 row = tid & 63;
        u32 slot = step % 3;
        u32 dst = b + (3 - slot) * TILE + 128 * row + ((row & 7) ^ slot) * 16;
        asm volatile("{ .reg .pred pad; setp.ge.u32 pad, %2, 64; "
                     "cp.async.ca.shared.global [%0], [%1], 8, pad; }"
                     :: "r"(dst + (tid >> 6) * 8), "l"(ww + step * 256), "r"(tid) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void project(float* c, u32* a, u64 b) {
#if READ_ONLY
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 0, 1; "
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,"
        "%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "{%32,%33,%34,%35}, %36, p, 1, 1, 1; }"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
          "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]),
          "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]),
          "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]),
          "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]),
          "+f"(c[30]), "+f"(c[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
#else
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 0, 1; "
        "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,"
        "%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
        "{%36,%37,%38,%39}, %40, p, 1, 1, 1; }"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
          "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]),
          "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]),
          "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]),
          "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]),
          "+f"(c[30]), "+f"(c[31]), "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
#endif
}

extern "C" __global__ __launch_bounds__(512, 1) void normalized_projection(
    const bf* x, const float* ss, const float* nw, const bf* wd, const bf* ww,
    bf* z, float* gw, float* rs, float eps, const float* bias, float scale
) {
    // The descriptor addresses shared memory local to this CTA.
    u32 b0 = (__cvta_generic_to_shared(tiles) & 0x3ffff) + (threadIdx.x / 128) * STREAM_BYTES;
    u32 a0 = b0 + (READ_ONLY ? 3 : 4) * TILE;
    u32 lane = threadIdx.x % 32, warp = threadIdx.x % 128 / 32;
    // Start with the most recently written rows of the residual.
    u32 s = threadIdx.x / 128, m = (gridDim.x - 1 - blockIdx.x) * 64;
    u32 base = (m + warp * 16 + lane / 4) * 4 + s;
    // The next kernel reads X again, starting at row zero. Favor one in
    // eight 64-row tiles in the first 96 MiB, about 12 MiB of X. Leave
    // room in L2 for the weights, Z, and other streams. Choose once per CTA.
    u64 cold, hot;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, %1;" : "=l"(cold) : "f"(1.f));
    asm("createpolicy.fractional.L2::evict_last.b64 %0, %1;" : "=l"(hot) : "f"(1.f));
    u64 policy = ((m / 64) % 8 == 0 && m < 96u * 1024 * 1024 / (8 * D)) ? hot : cold;
    // Start each lane at its first activation and weight vector. Only
    // the step and the 16-row sub-tile offsets vary inside fetch.
    u32 tid = threadIdx.x % 128;
    x += ((m + tid / 8) * 4 + s) * D + (tid % 8) * 8;
    wd += s * D * 64 + tid * 8;
    if (!READ_ONLY) ww += s * D * 4 + (tid % 64) * 4;
    nw += s * D + lane % 4 * 2;
    #pragma unroll
    for (int i = 0; i < 2; i++)
        fetch(b0 + i * TILE, a0 + i * TILE, x, wd, ww, i, policy);

    float r[2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        u32 idx = base + i * 8 * 4;
        r[i] = rsqrtf(__fmaf_rn(ss[idx], 1.f / D, eps));
        if (lane % 4 == 0) rs[idx] = r[i];
    }

    alignas(16) float acc[READ_ONLY ? 32 : 36] = {};
    #pragma unroll 3
    for (int step = 0; step < D / 64; step++) {
        u32 a = a0 + (step % 3) * TILE;
        float2 norm[8];
        #pragma unroll
        for (int i = 0; i < 8; i++)
            norm[i] = *(const float2*)(nw + step * 64 + i * 8);

        // Wait for this input and the previous dot before reusing its slot.
        asm volatile("cp.async.wait_group 1; wgmma.wait_group.sync.aligned 0;" ::: "memory");
        // Independent barriers let the four streams advance at their own rate.
        asm volatile("bar.sync %0, 128;" :: "r"(s+1) : "memory");
        if (step + 2 < D / 64) {
            u32 slot = (step + 2) % 3;
            fetch(b0 + slot * TILE, a0 + slot * TILE, x, wd, ww, step + 2, policy);
        } else {
            asm volatile("cp.async.commit_group;" ::: "memory");
        }

        // Each register holds a channel pair. Normalize in FP32, then
        // round once to BF16 in the register order expected by WGMMA.
        u32 frag[4][4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            u32 j = warp * 128 + (lane % 16) * 8 + lane / 16 + i * 2;
            u32 ptr = a + (j ^ (lane % 8)) * 16;
            u32 h[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3]) : "r"(ptr) : "memory");
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float2 w = norm[2 * i + k / 2];
                float lo = __uint_as_float(h[k] << 16) * r[k % 2] * w.x;
                float hi = __uint_as_float(h[k] & 0xffff0000) * r[k % 2] * w.y;
                asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(frag[i][k]) : "f"(hi), "f"(lo));
            }
        }
        // Leading offset selects this stage's write columns. Descriptor
        // addresses use 16-byte units with a 128-byte swizzle.
        u64 slot = step % 3;
        u64 lead = (3 - slot) * 512 + slot;
        u64 b = 0x4000004000000000ULL + (b0 >> 4) + slot * 512 + (lead << 16);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        #pragma unroll
        for (int i = 0; i < 4; i++) project(acc, frag[i], b + 128 * i);
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");

    // The projections are complete, so each warpgroup can reuse its own
    // copy slots. The exchange uses a rank-major float4 per lane.
    constexpr int STRIDE = STREAM_BYTES / 16;
    float4* parts = (float4*)tiles;
    asm volatile("bar.sync %0, 128;" :: "r"(s + 1) : "memory");
    #pragma unroll
    for (int i = 0; i < (READ_ONLY ? 8 : 9); i++)
        parts[s*STRIDE + i*128 + tid] = ((float4*)acc)[i];
    __syncthreads();

    // Now each warpgroup owns 16 ranks, each lane owns 2 rows and 4 ranks.
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        float sum[4] = {};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float4 val = parts[j*STRIDE + (2*s + i)*128 + tid];
            #pragma unroll
            for (int k = 0; k < 4; k++) sum[k] += ((float*)&val)[k];
        }
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            u32 v;
            asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(sum[k*2 + 1]), "f"(sum[k*2]));
            u32 row = m + warp*16 + lane/4 + k*8;
            *(u32*)(z + row*64 + s*16 + i*8 + (lane%4)*2) = v;
        }
    }

    // The last eight columns hold four write logits and four padding values.
    if (!READ_ONLY && s == 0 && tid % 4 < 2) {
        float sum[4] = {};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float4 val = parts[j*STRIDE + 1024 + tid];
            #pragma unroll
            for (int k = 0; k < 4; k++) sum[k] += ((float*)&val)[k];
        }
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            u32 col = (lane%4)*2 + k%2;
            u32 row = m + warp*16 + lane/4 + (k/2)*8;
            u32 v;
            asm("cvt.rn.bf16x2.f32 %0, %1, 0f00000000;" : "=r"(v) : "f"(sum[k]));
            float a = __uint_as_float(v) + bias[col];
            float e, h;
            asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(a * -1.4426950408889634f));
            asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(h) : "f"(0.25f + 0.25f * e));
            gw[row*4 + col] = scale * (0.25f * h);
        }
    }
}
"""

_READ_PROJECTION = "#define READ_ONLY 1\n#define normalized_projection normalized_read_projection\n" + _PROJECTION_SM90
_PROJECTION_SM90 = "#define READ_ONLY 0\n" + _PROJECTION_SM90


def _try_project_sm90(x, ss, nw, wd, ww, z, gate, rs, eps, bias, scale, m, d):
    """Reduce four stream projections directly into the BF16 projection and write gates."""
    if ww is not None and (bias is None or bias.dtype != torch.float32):
        return False
    # Each warpgroup needs three X and W slots plus one optional write tile.
    if ww is None:
        smem = 4 * 6 * 8192
        entry = _sm90_kernel(x.device.index, "normalized_read_projection", _READ_PROJECTION, d, smem)
    else:
        smem = 4 * 7 * 8192
        entry = _sm90_kernel(x.device.index, "normalized_projection", _PROJECTION_SM90, d, smem)
    if entry is None:
        return False
    fn, launch = entry
    # Per-call pointer arguments and two FP32 scalars. No tensor or stream
    # survives in the compiled kernel cache.
    values = array("Q", (
        x.data_ptr(), ss.data_ptr(), nw.data_ptr(), wd.data_ptr(), ww.data_ptr() if ww is not None else 0,
        z.data_ptr(), gate.data_ptr() if gate is not None else 0, rs.data_ptr(), 0,
        bias.data_ptr() if bias is not None else 0, 0,
    ))
    struct.pack_into("f", values, 64, eps)
    struct.pack_into("f", values, 80, scale)
    addr, count = values.buffer_info()
    args = array("Q", range(addr, addr + 8 * count, 8))
    launch(fn.ptr, m // 64, 1, 1, 512, 1, 1, smem,
           triton.runtime.driver.active.get_current_stream(x.device.index), args.buffer_info()[0], 0)
    return True


@triton.jit
def _normalized_proj_kernel(
    X, SS, NW, WD, WW, ZP, WP, RSTD,
    EPS, N: tl.constexpr, D: tl.constexpr, R: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr,
):
    """Normalize and project one stream at a time without writing H_hat."""
    s = tl.program_id(1)
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    ranks = tl.arange(0, R)
    gates = tl.arange(0, 16)
    ss = tl.load(SS + rows * N + s)
    rs = tl.rsqrt(ss * (1.0 / D) + EPS)
    tl.store(RSTD + rows * N + s, rs)
    acc = tl.zeros((BM, R), tl.float32)
    if WW is not None:
        wc = tl.zeros((BM, 16), tl.float32)
    for i in range(0, D, BK):
        k = s * D + i + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * (N * D) + k[None, :])
        wd = tl.load(WD + k[:, None] * R + ranks[None, :])
        if WW is not None:
            ww = tl.load(WW + k[:, None] * N + gates[None, :], gates[None, :] < N, other=0.)
        nw = tl.load(NW + k).to(tl.float32)
        y = (_expand_pair(x) * rs[:, None] * nw[None, :]).to(tl.bfloat16)
        acc = tl.dot(y, wd, acc)
        if WW is not None:
            wc = tl.dot(y, ww, wc)
    ids = s * (tl.num_programs(0) * BM) + rows
    tl.store(ZP + ids[:, None] * R + ranks[None, :], acc)
    if WW is not None:
        tl.store(WP + ids[:, None] * N + gates[None, :], wc, gates[None, :] < N)


@triton.jit
def _reduce_stream_proj_kernel(
    ZP, WP, B_WRITE, Z, G_WRITE, M, WRITE_SCALE,
    R: tl.constexpr, N: tl.constexpr, BM: tl.constexpr,
):
    """Reduce FP32 stream partials, then round once like a BF16 matmul."""
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rank = tl.arange(0, R)
    s = tl.arange(0, N)
    off = rows[:, None] * R + rank[None, :]
    z = tl.zeros((BM, R), tl.float32)
    if WP is not None:
        gate_off = rows[:, None] * N + s[None, :]
        logits = tl.zeros((BM, N), tl.float32)
    for stream in tl.static_range(N):
        z += tl.load(ZP + stream * M * R + off)
        if WP is not None:
            logits += tl.load(WP + stream * M * N + gate_off)
    tl.store(Z + off, z.to(tl.bfloat16))
    if WP is not None:
        logits = logits.to(tl.bfloat16).to(tl.float32)
        if B_WRITE is not None:
            logits += tl.load(B_WRITE + s).to(tl.float32)[None, :]
        tl.store(G_WRITE + gate_off, WRITE_SCALE * _gate_sigmoid(logits))


# On SM90 one warp pair per stream can exchange a complete token in 12 KiB
# of shared memory. A 128-register limit allows two such blocks on each SM.
_CHAIN_CUDA = r"""
// Per warp-pair one stream of the 4x1536 row, with eight adjacent elements per lane.
union Packed {
    uint4 v;
    unsigned u[4];
    __device__ float unpack(int i) const {
        return __uint_as_float((i&1) ? u[i/2]&0xffff0000u : u[i/2]<<16);
    }
    __device__ void pack(int i, float lo, float hi) {
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(u[i]) : "f"(hi), "f"(lo));
    }
    __device__ void add(int i, unsigned b) {
        asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(u[i]) : "r"(u[i]), "r"(b));
    }
};
// The caller only requests a future token. Rounding its address down
// to a full L2 line stays inside the allocation even for a sliced input.
__device__ __forceinline__ void prefetch_line(const Packed* p) {
    auto addr = reinterpret_cast<unsigned long long>(p) & ~127ull;
    asm volatile("prefetch.global.L2 [%0];" :: "l"(addr));
}
__device__ __forceinline__ float sum_warp(float a) {
    #pragma unroll
    for (int d=16; d; d>>=1) a += __shfl_xor_sync(0xffffffff, a, d);
    return a;
}
// A standalone read with an identity gradient has no preceding write.
// Keep its two streams per block independent and reuse the same RMS path.
constexpr int streams = RMS_ONLY ? 2 : 4;
constexpr int blocks = 4 / streams;
extern "C" __global__ __launch_bounds__(64 * streams, 8 / streams)
void chain_backward(const Packed *__restrict__ X, const float *__restrict__ R,
    const float4 *__restrict__ NW, const Packed *DY, Packed *DX,
    float4 *__restrict__ DNW, const Packed *__restrict__ SKIP, const Packed *__restrict__ U,
    const float4 *__restrict__ GW, Packed *__restrict__ DU, float *__restrict__ DG, long long M) {
    const int tid=threadIdx.x, warp=tid>>5, lane=tid&31, s=tid>>6;
    const int halfrow=warp&1;
    const int stream=(blockIdx.x%blocks)*streams+s;
    const int col=stream*192+(tid&63), local=s*192+(tid&63);
    const int start=blockIdx.x/blocks;
    // Alternate slabs so warps done with the gate can start the next
    // token while other warps still consume the current token's DX.
    __shared__ Packed buf[RMS_ONLY ? 1 : 2][streams*192], update_tile[192];
    __shared__ float sums[2][8], gates[2][32];
    // Keep the RMS weight and its FP32 partial gradient resident across rows.
    float4 weight[6], grad[6]={};
    #pragma unroll
    for(int j=0;j<6;++j) weight[j]=NW[col*2+(j/2)*128+(j&1)];
    for(int m=start;m<M;m+=256) {
        const int row=m*768+col;
        Packed *dx=buf[RMS_ONLY ? 0 : (m/256)&1];
        // Independent warp groups can reach the next token early.
        // Alternate reduction slots, just as for the DX exchange.
        float *dots=sums[(m/256)&1];
        float *gate=gates[(m/256)&1];
        float rs=R[m*4+stream];
        Packed x[3], dy[3], skip[3];
        float4 gw;
        if constexpr (!RMS_ONLY) gw=GW[m];
        #pragma unroll
        for(int k=0;k<3;k++) {
            x[k]=X[row+k*64];
            dy[k]=DY[row+k*64];
        }
        // Each lane stages and consumes its own identity path and update.
        // In the chain the previous four-warp barrier released the older
        // DX slab. Standalone lanes never share their copy buffer.
        if (RMS_ONLY || SKIP) {
            #pragma unroll
            for(int k=0;k<3;k++) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                    :: "r"((unsigned)__cvta_generic_to_shared(dx+local+k*64)),
                       "l"(SKIP+row+k*64) : "memory");
            }
        }
        if(!RMS_ONLY && tid<192) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                :: "r"((unsigned)__cvta_generic_to_shared(update_tile+tid)),
                   "l"(U+m*192+tid) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        float *dnw=(float*)grad, *nw=(float*)weight;
        float vals[24], dot = 0.f;
        #pragma unroll
        for(int j=0;j<24;j++) {
            float a=x[j/8].unpack(j%8);
            float b=dy[j/8].unpack(j%8);
            dnw[j]=__fmaf_rn(a*rs,b,dnw[j]);
            vals[j]=b*nw[j];
            // The unfused Triton reductions start with term 1, then FMA term 0.
            if(j==1) dot=__fmaf_rn(vals[0],x[0].unpack(0),__fmul_rn(vals[1],a));
            if(j>1) dot=__fmaf_rn(vals[j],a,dot);
        }
        // Without a skip gradient the next token's loads are on the
        // critical path. Request one cache line per lane while reducing
        // this token. The paired path already saturates memory bandwidth.
        int next=m+gridDim.x;
        if(!RMS_ONLY && !SKIP && next<M) {
            if(tid<96) {
                prefetch_line(X+next*768+tid*8);
                prefetch_line(DY+next*768+tid*8);
            }
            if(tid<24) prefetch_line(U+next*192+tid*8);
        }
        // Same butterfly and two-warp sum as in the standalone RMS kernel.
        dot=sum_warp(dot);
        if(!lane) dots[warp]=dot;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        // Just the two warps of this stream need each other's dot.
        asm volatile("barrier.sync %0, 64;" :: "r"(1+s) : "memory");
        #pragma unroll
        for(int k=0;k<3;k++) if(RMS_ONLY || SKIP) skip[k]=dx[local+k*64];
        float c=(dot+dots[warp^1])*(rs*rs*(-1.f/1536));
        #pragma unroll
        for(int k=0;k<3;k++) {
            Packed out;
            #pragma unroll
            for(int p=0;p<4;p++) {
                int j=k*8+p*2;
                float a=__fmaf_rn(c,x[k].unpack(p*2),vals[j])*rs;
                float b=__fmaf_rn(c,x[k].unpack(p*2+1),vals[j+1])*rs;
                out.pack(p,a,b);
                if (RMS_ONLY || SKIP) out.add(p,skip[k].u[p]);
            }
            if constexpr (!RMS_ONLY) dx[local+k*64]=out;
            DX[row+k*64]=out;
        }
        if constexpr (RMS_ONLY) continue;
        // Each half needs just one warp from each stream. Warps
        // 0/2/4 handle the lower 256 channels of each stripe, 1/3/5 the upper.
        asm volatile("barrier.sync %0, 128;" :: "r"(6+halfrow) : "memory");
        if(tid<192) {
            Packed update=update_tile[tid];
            Packed g[4], du;
            #pragma unroll
            for(int j=0;j<4;++j) g[j]=dx[j*192+tid];
            #pragma unroll
            for(int p=0;p<4;++p) {
                float v[2];
                #pragma unroll
                for(int i=0;i<2;++i) {
                    int j=2*p+i;
                    float y=__fmaf_rn(gw.x,g[0].unpack(j),__fmul_rn(gw.y,g[1].unpack(j)));
                    y=__fmaf_rn(gw.z,g[2].unpack(j),y);
                    v[i]=__fmaf_rn(gw.w,g[3].unpack(j),y);
                }
                du.pack(p,v[0],v[1]);
            }
            DU[m*192+tid]=du;
            #pragma unroll
            for(int k=0;k<4;++k) {
                float t=__fmul_rn(g[k].unpack(1),update.unpack(1));
                t=__fmaf_rn(g[k].unpack(0),update.unpack(0),t);
                #pragma unroll
                for(int j=2;j<8;++j) t=__fmaf_rn(g[k].unpack(j),update.unpack(j),t);
                t=sum_warp(t);
                if(!lane) gate[k*8+warp]=t;
            }
            // Reunite both halves in the original scalar-gate reduction order.
            asm volatile("barrier.sync 5, 192;" ::: "memory");
        } else if(SKIP && next<M) {
            prefetch_line(X+next*768+(tid-192)*8);
            if(tid<200) prefetch_line(X+next*768+(tid-128)*8);
        }
        if(warp==0) {
            // Match the padded eight-warp scalar-gate reduction.
            float t=(lane&7)<6 ? gate[lane] : 0.f;
            #pragma unroll
            for(int d=4;d;d>>=1) t+=__shfl_xor_sync(0xffffffff,t,d);
            if((lane&7)==0) DG[m*4+(lane>>3)]=t;
        }
    }
    #pragma unroll
    for(int j=0;j<6;++j) DNW[start*1536+col*2+(j/2)*128+(j&1)]=grad[j];
}
"""


@lru_cache(maxsize=16)
def _chain_kernel(device, rms_only):
    """The optional CUDA path uses PyTorch-owned buffers and the caller's stream."""
    if torch.cuda.get_device_capability(device) != (9, 0):
        return None
    try:
        import cupy
    except ImportError:
        source = f'#define RMS_ONLY {int(rms_only)}\n' + _CHAIN_CUDA
        return _optional_native(source, 'chain_backward', 0, 0)
    options = ("-std=c++17", f"-DRMS_ONLY={int(rms_only)}")
    kernel = cupy.RawKernel(_CHAIN_CUDA, "chain_backward", options=options)
    try:
        kernel.compile()
    except (cupy.cuda.compiler.CompileException, cupy.cuda.runtime.CUDARuntimeError):
        return None
    drv = cupy.cuda.driver
    return kernel.kernel, drv.launchKernel, drv.ctxGetCurrent, cupy.cuda.runtime.setDevice


def _chain_backward(x, rs, nw, dy, dx, dnw, skip, m):
    """Compute RMS gradients and, when available, the preceding write's gradients."""
    source = getattr(x.grad_fn, "_gated_source", None)
    if nw is None or nw.dtype != torch.float32 or torch.is_grad_enabled():
        return False
    rms_only = source is None
    if rms_only and skip is None:
        return False
    stream = triton.runtime.driver.active.get_current_stream(x.device.index)
    if torch.cuda.current_device() != x.device.index:
        return False
    if not rms_only:
        u, gw = source[0](), source[1]()
        if u is None or gw is None or u._version != source[3] or gw._version != source[4] or stream != source[2]:
            return False
    if skip is not None and (not skip.is_contiguous() or skip.data_ptr() % 16):
        return False
    if not nw.is_contiguous() or nw.data_ptr() % 16 or not x.is_contiguous() or x.data_ptr() % 16:
        return False
    config = _driver_kernel(_chain_kernel(x.device, rms_only), x.device.index)
    if config is None:
        return False

    kernel, launch = config
    if rms_only:
        write_args = (0, 0, 0, 0)
    else:
        du = torch.empty_like(u)
        dg = torch.empty_like(gw)
        write_args = (u.data_ptr(), gw.data_ptr(), du.data_ptr(), dg.data_ptr())
    # cuLaunchKernel expects an array of addresses of argument values.
    # All eleven device pointers and the row count are 64-bit. Build this
    # short buffer locally so concurrent streams never share argument state.
    values = array("Q", (
        x.data_ptr(), rs.data_ptr(), nw.data_ptr(), dy.data_ptr(), dx.data_ptr(), dnw.data_ptr(),
        skip.data_ptr() if skip is not None else 0, *write_args, m,
    ))
    start, count = values.buffer_info()
    params = array("Q", range(start, start + 8 * count, 8))
    grid, threads = (512, 128) if rms_only else (256, 256)
    launch(kernel.ptr, grid, 1, 1, threads, 1, 1, 0, stream, params.buffer_info()[0], 0)
    if rms_only:
        return True
    # Only the exact gradient returned by this read can carry the two
    # results. An extra autograd edge can replace or accumulate into dX.
    dx._gated_write_grads = (source, du, dg)
    return True


class FastGatedRead(torch.autograd.Function):
    """Fused Qwen4 Gated Residual read with toggleable `save_read_gate` vs recompute backward."""

    @staticmethod
    def forward(
        ctx,
        streams: torch.Tensor,
        w_down: torch.Tensor,
        w_up: torch.Tensor,
        bias_read: torch.Tensor | None,
        w_write: torch.Tensor | None,
        bias_write: torch.Tensor | None,
        norm_weight: torch.Tensor | None,
        eps: float,
        read_scale: float,
        write_scale: float,
        read_only: bool,
        save_read_gate: bool,
    ):
        ctx.ordered = _ordered.supports(streams)
        if ctx.ordered:
            return _ordered.read_forward(
                ctx, streams, w_down, w_up, bias_read, None if read_only else w_write,
                None if read_only else bias_write, norm_weight, eps, read_scale, write_scale, save_read_gate,
            )
        s_c = streams if streams.is_contiguous() else streams.contiguous()
        b, t, n, d = s_c.shape
        m = b * t
        r = w_down.shape[1]
        has_nw = norm_weight is not None
        has_br = bias_read is not None
        has_bw = (not read_only) and (bias_write is not None)

        nw_c = (norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()) if has_nw else s_c
        br_c = (bias_read if bias_read.is_contiguous() else bias_read.contiguous()) if has_br else s_c

        rstd = s_c.new_empty((m, n), dtype=torch.float32)
        # A preceding full-row write can supply squared norms. Reuse them
        # only on the unchanged tensor, never on views or in-place edits.
        stats = getattr(s_c, "_gated_row_ss", None)
        tile_norm = (
            torch.version.cuda is not None and not save_read_gate and has_nw and n == 4 and r == 64
            and d >= 512 and d % 64 == 0 and m % 128 == 0 and s_c.numel() < 2**31
        )
        cast_together = (
            tile_norm and w_down.dtype == w_up.dtype == torch.float32
            and w_down.is_contiguous() and w_up.is_contiguous()
            and (read_only or (w_write.dtype == torch.float32 and w_write.is_contiguous()))
        )
        gate_kernel = packed_w = None
        if (
            cast_together and has_br and s_c.data_ptr() % 16 == 0
            and br_c.dtype == nw_c.dtype == torch.float32 and not (br_c.data_ptr() % 16 or nw_c.data_ptr() % 16)
            and not torch.compiler.is_compiling() and torch.cuda.current_device() == s_c.device.index
        ):
            if read_scale == 2.0:
                gate_kernel = _sm90_kernel(s_c.device.index, "shared_gate_default", _DEFAULT_GATE_SM90, d, _GATE_SMEM)
            else:
                gate_kernel = _sm90_kernel(s_c.device.index, "shared_gate", _GATE_SM90, d, _GATE_SMEM)
            if gate_kernel is not None:
                packed_w = s_c.new_empty(w_up.numel())
        need_ss = tile_norm and (
            stats is None or stats.shape != (m, n) or stats.device != s_c.device or s_c._version != 0
        )
        if need_ss:
            stats = torch.empty_like(rstd)
        wd_bf, wu_bf, ww_bf = _projection_weights(
            w_down, w_up, None if read_only else w_write, cast_together, packed_w,
            s_c if need_ss else None, stats if need_ss else None,
        )
        if tile_norm:
            if need_ss and not cast_together:
                _launch(_row_ss_kernel, (m * n,), s_c, stats, d, triton.next_power_of_2(d), num_warps=4)
            h_hat = s_c  # Both consumers normalize their own tiles.
            z = s_c.new_empty((m, r))
            g_write = None if read_only else s_c.new_empty((b, t, n), dtype=torch.float32)
            bw_c = bias_write.contiguous() if has_bw else None
            if gate_kernel is None or not _try_project_sm90(
                s_c, stats, nw_c, wd_bf, ww_bf, z, g_write, rstd, float(eps),
                bw_c, float(write_scale), m, d,
            ):
                zp = s_c.new_empty((n, m, r), dtype=torch.float32)
                wp = None if read_only else s_c.new_empty((n, m, n), dtype=torch.float32)
                _launch(
                    _normalized_proj_kernel, (m // 128, n),
                    s_c, stats, nw_c, wd_bf.contiguous(), ww_bf, zp, wp, rstd,
                    float(eps), n, d, r, BM=128, BK=64, num_warps=4, num_stages=4,
                )
                _launch(
                    _reduce_stream_proj_kernel, (m // 8,),
                    zp, wp, bw_c, z, g_write,
                    m, float(write_scale), r, n, 8, num_warps=1,
                )
                del zp, wp
            del stats
        else:
            # 1. Per-stream RMSNorm -> H_hat [M, N, D] and rstd [M, N]
            h_hat = torch.empty_like(s_c)
            bd_norm = triton.next_power_of_2(d)
            _launch(
                _per_stream_rmsnorm_fwd_kernel, (m * n,),
                s_c, nw_c, h_hat, rstd, m, float(eps),
                N=n, D=d, HAS_NW=has_nw, BD=bd_norm, num_warps=4,
            )

            # 2. Low-rank projection z = flat(H_hat) @ w_down (+ write gate logits if not read_only)
            flat = h_hat.view(m, n * d)
            if read_only:
                z = torch.mm(flat, wd_bf)
                g_write = None
            else:
                # Reuse the same H_hat tile for both projections. Align the combined
                # width to 16 bytes so even a narrow write gate uses a vectorized GEMM.
                pad = -(r + n) % 8
                ww_proj = torch.nn.functional.pad(ww_bf, (0, pad)) if pad else ww_bf
                proj = torch.mm(flat, torch.cat((wd_bf, ww_proj), dim=1))
                z = proj.new_empty((m, r))
                g_write = s_c.new_empty((b, t, n), dtype=torch.float32)
                bw_c = bias_write.contiguous() if has_bw else g_write
                _launch(
                    _split_read_write_kernel, (triton.cdiv(m, 64),),
                    proj, bw_c, z, g_write, m, float(write_scale),
                    R=r, N=n, WIDTH=r + n + pad, HAS_BIAS=has_bw,
                    BM=64, BR=triton.next_power_of_2(r), num_warps=4,
                )

        # 3. Fused read gate + weighted average across N streams
        out = s_c.new_empty((b, t, d))
        g_save = torch.empty_like(s_c) if save_read_gate else out
        br_pad = max(16, triton.next_power_of_2(r))
        bm, bd = 64, 128 // n
        ctx.mma_layout = _supports_mma_layout(s_c)
        if gate_kernel is not None:
            _launch_gate(gate_kernel, s_c, z, packed_w, br_c, out, rstd, nw_c, float(read_scale), m, d)
        elif tile_norm and ctx.mma_layout:
            _launch(
                _normalized_gate, (m // 64 * (d // 32),),
                s_c, z, wu_bf, br_c, out, rstd, nw_c, float(read_scale), d, has_br,
                num_warps=4, num_stages=2, maxnreg=128,
            )
        else:
            _launch(
                _gated_read_fused_fwd_kernel, (triton.cdiv(m, bm) * (d // bd),),
                h_hat, z, wu_bf, br_c, out, g_save,
                rstd if tile_norm else None, nw_c if tile_norm else None,
                m, r, float(read_scale),
                N=n, D=d, HAS_BIAS=has_br, SAVE_GATE=save_read_gate, FULL_ROWS=m % bm == 0,
                LARGE=m * max(n * d, r) >= 2**31, BM=bm, BD=bd, BR=br_pad, num_warps=4, num_stages=2,
                **({"maxnreg": 128} if tile_norm else {}),
            )

        ctx.eps = float(eps)
        ctx.read_scale = float(read_scale)
        ctx.write_scale = float(write_scale)
        ctx.read_only = read_only
        ctx.save_read_gate = save_read_gate
        ctx.has_nw = has_nw
        ctx.has_br = has_br
        ctx.has_bw = has_bw
        ctx.wd_dtype = w_down.dtype
        ctx.wu_dtype = w_up.dtype
        ctx.br_dtype = bias_read.dtype if has_br else None
        ctx.ww_dtype = w_write.dtype if not read_only else None
        ctx.bw_dtype = bias_write.dtype if has_bw else None
        ctx.nw_dtype = norm_weight.dtype if has_nw else None

        # Save contiguous read parameters once. Recompute mode keeps
        # neither of the two full-size gate and normalization buffers.
        ctx.save_for_backward(
            s_c, rstd, h_hat if save_read_gate else None, z, g_save if save_read_gate else None,
            wd_bf, wu_bf, br_c if has_br else None, ww_bf,
            g_write, nw_c if has_nw else None,
        )
        return out, g_write

    @staticmethod
    def backward(ctx, g_out, g_write_grad, skip_grad=None):
        if ctx.ordered:
            return _ordered.read_backward(ctx, g_out, g_write_grad, skip_grad)
        s_c, rstd, h_hat, z, g_save, wd_bf, wu_bf, br_t, ww_t, g_write, nw_t = ctx.saved_tensors
        b, t, n, d = s_c.shape
        m = b * t
        r = wd_bf.shape[1]
        if g_out is None:
            # A caller may use only the scalar gates from a paired read.
            g_out = s_c.new_zeros((b, t, d))
        g_out_c = g_out.contiguous()
        # The private dLogits buffer can become dH after the dZ matmul.
        # Resolve both kernels and all tensor maps before omitting a store.
        remat = None
        write_grad = not ctx.read_only and g_write_grad is not None and ctx.write_scale != 0.0
        if (
            not ctx.save_read_gate and n == 4 and r == 64 and d >= 512 and d % 64 == 0
            and m % 512 == 0 and s_c.numel() < 2**31 and ctx.mma_layout
            and nw_t is not None and br_t is not None and nw_t.is_contiguous() and br_t.is_contiguous()
            and wu_bf.is_contiguous() and g_out_c.dtype == torch.bfloat16
            and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
        ):
            remat = _prepare_remat(s_c, z, wd_bf, m, d, ww_t if write_grad else None)
        dh_hat = None if remat is not None else torch.empty_like(s_c)

        dw_log_bf = bw_parts = None
        if ctx.save_read_gate:
            d_logits = torch.empty_like(s_c)
            rows_s, bd_s = 8, 128
            _launch(
                _gated_read_saved_bwd_kernel, (triton.cdiv(m, rows_s), triton.cdiv(d, bd_s)),
                h_hat, g_save, g_out_c, dh_hat, d_logits, m, ctx.read_scale,
                N=n, D=d, ROWS=rows_s, BD=bd_s, num_warps=4,
            )
            dl2d = d_logits.view(m, n * d)
            dz = torch.mm(dl2d, wu_bf.T)
            dw_up = torch.mm(z.T, dl2d)
            d_br = dl2d.sum(dim=0, dtype=torch.float32).view(n, d) if ctx.has_br else None
        else:
            br_pad = max(16, triton.next_power_of_2(r))
            bm = 64 if r == 64 else 32
            bd = 64 if r <= 64 else 32
            splits = min(triton.cdiv(m, bm), 8)
            dw_parts = s_c.new_empty((splits, r, n * d), dtype=torch.float32)
            db_parts = s_c.new_empty((splits, n, d), dtype=torch.float32) if ctx.has_br else None
            d_logits = torch.empty_like(s_c)
            large = max(s_c.numel(), z.numel()) >= 2**31
            mma_tile = r == 64 and m % bm == 0 and not large and ctx.mma_layout
            # Use a subset of the read CTAs for complete 512-token groups.
            # Each warp keeps the standalone bias reduction's order.
            fused_write = (
                write_grad and mma_tile and n == 4 and m % 512 == 0
                and m // 512 <= n * d // bd * splits
                and g_write_grad.is_contiguous() and g_write_grad.data_ptr() % 16 == 0
            )
            if fused_write:
                dw_log_bf = s_c.new_empty((m, n))
                if ctx.has_bw:
                    bw_parts = g_write.new_empty((n, m // 128))
            if not (mma_tile and n == 4 and _read_backward_sm90(
                s_c, rstd, nw_t, z, wu_bf, br_t, g_out_c,
                dh_hat, d_logits, dw_parts, db_parts,
                g_write if fused_write else None, g_write_grad if fused_write else None,
                dw_log_bf, bw_parts, 1.0 / ctx.write_scale if fused_write else 0.0,
                m, d, ctx.read_scale,
            )):
                if remat is not None:
                    remat = None
                    dh_hat = torch.empty_like(s_c)
                _launch(
                    _gated_read_recompute_bwd_kernel, (n * d // bd, splits),
                    s_c, rstd, nw_t, z, wu_bf, br_t, g_out_c,
                    dh_hat, d_logits, dw_parts, db_parts,
                    g_write if fused_write else None, g_write_grad if fused_write else None,
                    dw_log_bf, bw_parts, 1.0 / ctx.write_scale if fused_write else 0.0,
                    m, ctx.read_scale,
                    N=n, D=d, R=r, HAS_NW=ctx.has_nw, HAS_BIAS=ctx.has_br,
                    BM=bm, BD=bd, BR=br_pad, SPLITS=splits, EVEN_M=m % bm == 0,
                    LARGE=large, MMA_TILE=mma_tile, num_warps=4, num_stages=3,
                )
            if remat is None:
                dz = torch.mm(d_logits.view(m, n * d), wu_bf.T)
            else:
                dz = remat[1]
                torch.mm(d_logits.view(m, n * d), wu_bf.T, out=dz)
                dh_hat = d_logits
            del d_logits

            # Wide ranks do not fit the tile-local accumulators. Keep the
            # materialized path for these and for 64-bit tensor indexing.
            if r > 64 or s_c.numel() >= 2**31:
                dw_up = dw_parts.sum(dim=0)
                d_br = db_parts.sum(dim=0) if ctx.has_br else None
                h_hat = torch.empty_like(s_c)
                rstd_tmp = torch.empty_like(rstd)
                _launch(
                    _per_stream_rmsnorm_fwd_kernel, (m * n,),
                    s_c, nw_t, h_hat, rstd_tmp, m, ctx.eps,
                    N=n, D=d, HAS_NW=ctx.has_nw, BD=triton.next_power_of_2(d), num_warps=4,
                )

        ww_bf = d_ww = d_bw = None
        if write_grad:
            if dw_log_bf is None:
                dw_log_bf, bw_parts = _write_logits_bwd(g_write, g_write_grad, ctx.write_scale, ctx.bw_dtype)
            ww_bf = ww_t
        elif not ctx.read_only:
            d_ww = torch.zeros_like(ww_t, dtype=ctx.ww_dtype)
            if ctx.has_bw:
                d_bw = torch.zeros(n, device=s_c.device, dtype=ctx.bw_dtype)

        if remat is not None:
            down_parts, write_parts = _joint_remat(
                remat, rstd, nw_t, wd_bf, wu_bf, br_t, g_out_c, dh_hat, ctx.read_scale, m, d, dw_log_bf, ww_bf,
            )
        elif h_hat is None:
            down_parts, write_parts = _recompute_weight_partials(
                s_c, rstd, nw_t, dz, dw_log_bf, wd_bf.contiguous(), ww_bf, dh_hat, ctx.mma_layout,
            )
        else:
            # Each stream has a multiple of 64 channels and N >= 2, so F is divisible by 128.
            bm, bf = (64, 128) if r <= 64 else (32, 64)
            _launch(
                _gated_projection_bwd_kernel, (triton.cdiv(m, bm), n * d // bf),
                dz, wd_bf.contiguous(), dw_log_bf, ww_bf, dh_hat, m,
                F=n * d, R=r, N=n, BM=bm, BF=bf,
                BR=max(16, triton.next_power_of_2(r)), num_warps=4,
            )

            flat_h = h_hat.view(m, n * d)
            dw_down = torch.mm(flat_h.T, dz)
            dw_write = torch.mm(flat_h.T, dw_log_bf) if dw_log_bf is not None else None
            if dw_write is not None:
                d_ww = dw_write.to(ctx.ww_dtype)

        # Per-stream RMSNorm backward -> d_streams and d_norm_weight
        # After the two projections, the private dLogits buffer holds dH.
        # In chain_backward each lane reads all three of its vectors before
        # replacing them with dX. Other lanes only consume shared copies.
        reuse_dh = remat is not None and d == 1536
        d_streams = dh_hat if reuse_dh else torch.empty_like(s_c)
        # Reduce one FP32 partial per block, avoiding cross-stream atomics.
        groups = min(m, 1024 // n)
        d_nw_parts = s_c.new_empty((groups, n, d), dtype=torch.float32) if ctx.has_nw else None
        if not (
            n == 4 and d == 1536 and m >= 256 and m * n * d < 2**31
            and _chain_backward(s_c, rstd, nw_t, dh_hat, d_streams, d_nw_parts, skip_grad, m)
        ):
            if reuse_dh:
                d_streams = torch.empty_like(s_c)
            _launch(
                _per_stream_rmsnorm_bwd_kernel, (groups * n,),
                s_c, rstd, nw_t, dh_hat, d_streams, d_nw_parts,
                skip_grad.contiguous() if skip_grad is not None else None, m,
                n, d, ctx.has_nw, triton.next_power_of_2(d),
                num_warps=4 if d > 2048 else 2,
            )
        if h_hat is None:
            dw_down, dw_write, dw_up, d_br, d_nw, dw_bias = _reduce_weight_grads(
                (down_parts, write_parts, dw_parts, db_parts, d_nw_parts),
                (ctx.wd_dtype, ctx.ww_dtype, ctx.wu_dtype, ctx.br_dtype, ctx.nw_dtype),
                bw_parts, ctx.bw_dtype,
            )
            if dw_bias is not None:
                d_bw = dw_bias
            if dw_write is not None:
                d_ww = dw_write
        else:
            if bw_parts is not None:
                d_bw = bw_parts.sum(dim=1).to(ctx.bw_dtype)
            d_nw = d_nw_parts.sum(dim=0).to(ctx.nw_dtype) if ctx.has_nw else None
            dw_down = dw_down.to(ctx.wd_dtype)
            dw_up = dw_up.to(ctx.wu_dtype)
            d_br = d_br.to(ctx.br_dtype) if ctx.has_br else None

        return (
            d_streams,
            dw_down,
            dw_up,
            d_br,
            d_ww,
            d_bw,
            d_nw,
            None, None, None, None, None,
        )


class _PairedGatedRead(FastGatedRead):
    """Carry the write's identity gradient into the read's final store."""

    @staticmethod
    def forward(ctx, streams, *args):
        out, gate = FastGatedRead.forward(ctx, streams, *args)
        # Do not allocate a stream-sized zero if write is skipped or unfused.
        ctx.set_materialize_grads(False)
        return out, gate, streams


@triton.jit
def _gated_write_fwd_kernel(
    STREAMS, UPD, GW, OUT, SS,
    M, N: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]
    u = tl.load(UPD + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    for s in tl.static_range(N):
        w = tl.load(GW + rows * N + s, mask=live, other=0.0).to(tl.float32)[:, None]
        off = (rows[:, None] * N + s) * D + cols[None, :]
        st = tl.load(STREAMS + off, mask=mask, other=0.0).to(tl.float32)
        out = (st + w * u).to(tl.bfloat16)
        tl.store(OUT + off, out, mask=mask)
        if SS is not None:
            x = out.to(tl.float32)
            tl.store(SS + rows * N + s, tl.sum(x * x, 1), mask=live)


@triton.jit
def _gated_write_bwd_kernel(
    G_OUT, UPD, GW, D_UPD, D_GW,
    M, N: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fused write backward: d_update = sum_s gw_s * g_out_s, d_gw_s = sum_d g_out_s * u (d_streams = g_out zero-copy)."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M
    if N == 4:
        w0 = tl.load(GW + rows * 4 + 0, mask=live, other=0.0).to(tl.float32)
        w1 = tl.load(GW + rows * 4 + 1, mask=live, other=0.0).to(tl.float32)
        w2 = tl.load(GW + rows * 4 + 2, mask=live, other=0.0).to(tl.float32)
        w3 = tl.load(GW + rows * 4 + 3, mask=live, other=0.0).to(tl.float32)
        dg0 = tl.zeros((ROWS,), dtype=tl.float32)
        dg1 = tl.zeros((ROWS,), dtype=tl.float32)
        dg2 = tl.zeros((ROWS,), dtype=tl.float32)
        dg3 = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            u = tl.load(UPD + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            g0 = tl.load(G_OUT + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            g1 = tl.load(G_OUT + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            g2 = tl.load(G_OUT + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            g3 = tl.load(G_OUT + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            dg0 += tl.sum(g0 * u, axis=1)
            dg1 += tl.sum(g1 * u, axis=1)
            dg2 += tl.sum(g2 * u, axis=1)
            dg3 += tl.sum(g3 * u, axis=1)
            du = w0[:, None] * g0 + w1[:, None] * g1 + w2[:, None] * g2 + w3[:, None] * g3
            tl.store(D_UPD + rows[:, None] * D + cols[None, :], du.to(tl.bfloat16), mask=mask)
        tl.store(D_GW + rows * 4 + 0, dg0, mask=live)
        tl.store(D_GW + rows * 4 + 1, dg1, mask=live)
        tl.store(D_GW + rows * 4 + 2, dg2, mask=live)
        tl.store(D_GW + rows * 4 + 3, dg3, mask=live)
    else:
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            u = tl.load(UPD + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            du = tl.zeros((ROWS, BD), dtype=tl.float32)
            for s in tl.static_range(N):
                ws = tl.load(GW + rows * N + s, mask=live, other=0.0).to(tl.float32)
                gs = tl.load(G_OUT + (rows[:, None] * N + s) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                du += ws[:, None] * gs
                tl.atomic_add(D_GW + rows * N + s, tl.sum(gs * u, axis=1), mask=live)
            tl.store(D_UPD + rows[:, None] * D + cols[None, :], du.to(tl.bfloat16), mask=mask)


def _write_tile(n, d):
    # One CTA per wide token lets all four gate dot products finish in one
    # reduction apiece and gives each thread up to eight BF16 values per load.
    if n == 4 and 512 <= d <= 2048:
        bd = triton.next_power_of_2(d)
        return 1, bd, bd // 256
    return 4, (256 if d >= 256 else 128), 4


_WRITE_SM90 = r'''
struct alignas(16) Pack { unsigned pair[4]; };

extern "C" __global__ void write_stats(const Pack *__restrict__ streams,
    const Pack *__restrict__ update, const float4 *__restrict__ gates,
    Pack *__restrict__ out, float *__restrict__ stats) {
    const unsigned token = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const long long base = (long long)token * 768 + tid;
    const Pack delta = update[(long long)token * 192 + tid];
    const float4 gate = gates[token];
    const float weights[] = {gate.x, gate.y, gate.z, gate.w};
    Pack values[4];
    #pragma unroll
    for (int stream = 0; stream < 4; ++stream)
        values[stream] = streams[base + stream * 192];
    __shared__ float partial[4][6];
    #pragma unroll
    for (int stream = 0; stream < 4; ++stream) {
        float sum = 0.f;
        Pack result;
        #pragma unroll
        for (int idx = 0; idx < 4; ++idx) {
            const unsigned src = values[stream].pair[idx];
            const unsigned inc = delta.pair[idx];
            float low = __fmaf_rn(weights[stream], __uint_as_float(inc << 16), __uint_as_float(src << 16));
            float high = __fmaf_rn(weights[stream], __uint_as_float(inc & 0xffff0000u), __uint_as_float(src & 0xffff0000u));
            unsigned bits;
            asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bits) : "f"(high), "f"(low));
            result.pair[idx] = bits;
            low = __uint_as_float(bits << 16);
            high = __uint_as_float(bits & 0xffff0000u);
            sum += low * low + high * high;
        }
        out[base + stream * 192] = result;
        #pragma unroll
        for (int step = 16; step; step >>= 1)
            sum += __shfl_xor_sync(0xffffffff, sum, step);
        if (!(tid & 31)) partial[stream][tid >> 5] = sum;
    }
    __syncthreads();
    if (tid < 32) {
        const unsigned lane = tid & 7;
        float sum = lane < 6 ? partial[tid >> 3][lane] : 0.f;
        #pragma unroll
        for (int step = 4; step; step >>= 1)
            sum += __shfl_xor_sync(0xffffffff, sum, step);
        if (!lane) stats[(long long)token * 4 + (tid >> 3)] = sum;
    }
}
'''


def _write_stats_sm90(streams, update, gates, out, stats, tokens):
    device = streams.device.index
    config = _sm90_kernel(device, 'write_stats', _WRITE_SM90)
    if config is None:
        return False
    pointers = array('Q', (streams.data_ptr(), update.data_ptr(), gates.data_ptr(), out.data_ptr(), stats.data_ptr()))
    if any(ptr % 16 for ptr in pointers):
        return False
    addr, count = pointers.buffer_info()
    args = array('Q', range(addr, addr + 8 * count, 8))
    kernel, launch = config
    launch(kernel.ptr, tokens, 1, 1, 192, 1, 1, 0,
           triton.runtime.driver.active.get_current_stream(device), args.buffer_info()[0], 0)
    return True


class FastGatedWrite(torch.autograd.Function):
    """Fused Qwen4 Gated Residual write kernel (`streams + g_write * update`)."""

    @staticmethod
    def forward(ctx, streams: torch.Tensor, update: torch.Tensor, g_write: torch.Tensor):
        s_c = streams if streams.is_contiguous() else streams.contiguous()
        u_c = update if update.is_contiguous() else update.contiguous()
        ctx.ordered = _ordered.supports(s_c)
        gw_c = g_write.contiguous()
        if ctx.ordered:
            gw_c = gw_c.bfloat16().resolve_neg()
            s_c, u_c = s_c.resolve_neg(), u_c.resolve_neg()
        b, t, n, d = s_c.shape
        m = b * t
        out = torch.empty_like(s_c)
        rows, bd, warps = _write_tile(n, d)
        stats = None
        if (
            not ctx.ordered and n == 4 and rows == 1 and d % 64 == 0 and m % 128 == 0
            and torch.version.cuda is not None and not out.is_inference()
        ):
            # Sum the rounded BF16 values so the following read can use
            # its own epsilon and normalization weights.
            stats = s_c.new_empty((m, n), dtype=torch.float32)
            out._gated_row_ss = stats
            warps = 4
        if not (
            stats is not None and d == 1536 and gw_c.dtype == torch.float32
            and s_c.dtype == u_c.dtype == torch.bfloat16 and not torch.compiler.is_compiling()
            and _write_stats_sm90(s_c, u_c, gw_c, out, stats, m)
        ):
            _launch(
                _gated_write_fwd_kernel, (triton.cdiv(m, rows), triton.cdiv(d, bd)),
                s_c, u_c, gw_c, out, stats, m, n, d, rows, bd, num_warps=warps,
            )
        # Keep only weak references. Saved-tensor hooks and checkpointing
        # can release either input, in which case the two kernels run separately.
        if (
            stats is not None and d == 1536 and gw_c.dtype == torch.float32
            and not torch.compiler.is_compiling() and not u_c.is_inference() and not gw_c.is_inference()
            and not (u_c.data_ptr() % 16 or gw_c.data_ptr() % 16)
        ):
            ctx._gated_source = (
                weakref.ref(u_c), weakref.ref(gw_c), triton.runtime.driver.active.get_current_stream(s_c.device.index),
                u_c._version, gw_c._version,
            )
        ctx.gw_dtype = g_write.dtype
        ctx.save_for_backward(u_c, gw_c)
        return out

    @staticmethod
    def backward(ctx, g_out):
        u_c, gw_c = ctx.saved_tensors
        grads = getattr(g_out, "_gated_write_grads", None)
        if grads is not None and g_out._version == 0:
            source, du, dg = grads
            if source is getattr(ctx, "_gated_source", None) and source[0]() is u_c and source[1]() is gw_c:
                del g_out._gated_write_grads
                return g_out, du, dg
        g_c = g_out.contiguous().resolve_neg()
        if ctx.ordered:
            du, dg = _ordered.write_backward(g_c, u_c, gw_c)
            return g_out, du, dg.to(ctx.gw_dtype)
        b, t, n, d = g_c.shape
        m = b * t
        d_upd = torch.empty_like(u_c)
        d_gw = torch.empty((b, t, n), device=g_c.device, dtype=torch.float32) if n == 4 else torch.zeros((b, t, n), device=g_c.device, dtype=torch.float32)
        rows, bd, warps = _write_tile(n, d)
        _launch(
            _gated_write_bwd_kernel, (triton.cdiv(m, rows),),
            g_c, u_c, gw_c, d_upd, d_gw, m, N=n, D=d, ROWS=rows, BD=bd, num_warps=warps,
        )
        # Zero-copy d_streams = g_out (streams + gw * update has identity Jacobian wrt streams)
        return g_out, d_upd, d_gw.to(ctx.gw_dtype)


def gated_read_fused(
    streams: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    bias_read: torch.Tensor | None = None,
    w_write: torch.Tensor | None = None,
    bias_write: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    *,
    eps: float = 1e-6,
    read_scale: float = 2.0,
    write_scale: float = 2.0,
    read_only: bool = False,
    save_read_gate: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    # Route the write's identity edge through the read only for an exact
    # input match. The extra output aliases the input and requires no copy.
    paired = not read_only and torch.is_grad_enabled() and streams.requires_grad and streams._base is None
    read = _PairedGatedRead if paired else FastGatedRead
    result = read.apply(
        streams, w_down, w_up, bias_read, w_write, bias_write, norm_weight,
        eps, read_scale, write_scale, read_only, save_read_gate,
    )
    if paired:
        out, gate, residual = result
        # The gate pairs these outputs without persistent per-module state.
        gate._gated_residual = residual
        return out, gate
    return result


def gated_write_fused(
    streams: torch.Tensor,
    update: torch.Tensor,
    g_write: torch.Tensor,
) -> torch.Tensor:
    # Transformed gates and unrelated streams use ordinary autograd addition.
    residual = getattr(g_write, "_gated_residual", None)
    if residual is not None and residual._base is streams and residual.grad_fn is g_write.grad_fn:
        streams = residual
    return FastGatedWrite.apply(streams, update, g_write)

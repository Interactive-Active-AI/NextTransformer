"""SM90 warp-level MMA CUDA C++ kernels and CuPy NVRTC launchers for iHC (Hy4).

Provides two specialized SM90 (`compute capability 9.0`) paths compiled lazily via CuPy NVRTC:
- `ihc_read_mma` (`_try_mma_read`): Fuses 4-stream RMS normalization, BF16 MMA projection,
  scalar sigmoid gating, and stream mixing in a single 8-token tile kernel, paired with
  `_ihc_pack_weights` for warp-grouped `8 x 32` weight transposition.
- `ihc_joint` (`_try_joint_backward`): Persistent `cp.async` (and 2-CTA cluster for `D > 1024`)
  joint backward kernel computing gate adjoints, `dX` (including residual skip), `dProjection`,
  and bias/scale reductions in one pass.
"""

from __future__ import annotations

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flash_residuals.ops.common._launch import (
    device_properties,
    launch_cupy_typed as _cuda_launch,
    launch_triton as _launch,
)

# Warp-level MMA keeps both operands of the stream mix local across
# the reduction. Compile lazily via NVRTC only on supported devices.
_IHC_MMA_SOURCE = r"""
#include <cuda_bf16.h>

using bf = __nv_bfloat16;
using bf2 = __nv_bfloat162;
struct __align__(16) Vec { unsigned pair[4]; };

constexpr int K = D * 4;
constexpr int Warps = D / (32 * Tiles);
// Wider channel tiles let fewer warps share the row reductions.
// For eight warps, budget 64 registers per thread for three tiles, 80 for four.
constexpr int MinBlocks = Tiles == 4 ? (Warps <= 8 ? 3 : 2)
                        : Tiles == 3 && Warps <= 8 ? 4
                        : Tiles == 2 && Warps <= 12 ? 3 : 2;
constexpr int Parts = Tiles == 3 && Warps <= 8 ? 2 : 1;

__device__ __forceinline__ float2 unpack(unsigned x) {
    // BF16 is the upper half of an FP32 word. Widen both lanes exactly.
    return make_float2(__uint_as_float(x << 16), __uint_as_float(x & 0xffff0000u));
}

__device__ __forceinline__ unsigned pack(float x, float y) {
    bf2 v = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<unsigned*>(&v);
}

__device__ __forceinline__ unsigned normalize(unsigned x, float inv) {
    float2 v = unpack(x);
    return pack(v.x * inv, v.y * inv);
}

// Each warp covers 32 * Tiles channels of every stream over eight
// tokens. Four lanes per token hold adjacent 16-byte vectors. An
// eight-row tile halves both the shared memory and the live X state
// compared to keeping all sixteen rows of the MMA in the same CTA.
extern "C" __global__ __launch_bounds__(Warps * 32, MinBlocks)
void ihc_read_mma(
    const bf* __restrict__ X, const bf* __restrict__ WT,
    float* __restrict__ raw, float* __restrict__ rstd,
    const float* __restrict__ scale, const float* __restrict__ bias,
    float* __restrict__ sigmoid, bf* __restrict__ pre,
    float* __restrict__ post, bf* __restrict__ out,
    float eps, float gate_eps
) {
    const int tid = threadIdx.x, warp = tid / 32;
    constexpr int Threads = Warps * 32;
    const int r = tid % 32 / 4, l = tid % 4;
    const int start = blockIdx.x * 8;
    const int d = warp * 32 * Tiles + l * 8;
    __shared__ float rms[Warps][8];
    __shared__ float dots[Warps][8][8];
    __shared__ float gate[8][4], inv[8];

    // Every thread writes and reuses its own aligned BF16 vectors.
    // Make the thread index contiguous to avoid shared bank conflicts.
    extern __shared__ Vec scratch[];
    Vec x[4][Tiles];
    float ss[4] = {};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        #pragma unroll
        for (int i = 0; i < Tiles; ++i) {
            int offset = ((start + r) * 4 + s) * D + d + i * 32;
            Vec t = *reinterpret_cast<const Vec*>(X + offset);
            x[s][i] = t;
            if (s * Tiles + i < StagedSlices)
                scratch[(s * Tiles + i) * Threads + tid] = t;
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                float2 z = unpack(t.pair[v]);
                ss[(2*v) % 4] += z.x * z.x;
                ss[(2*v+1) % 4] += z.y * z.y;
            }
        }
    }
    float sum = 0.f;
    #pragma unroll
    for (int v = 0; v < 4; ++v) sum += ss[v];
    sum += __shfl_xor_sync(0xffffffff, sum, 1);
    sum += __shfl_xor_sync(0xffffffff, sum, 2);
    if (l == 0) rms[warp][r] = sum;
    __syncthreads();
    if (tid < 8) {
        float z = 0;
        #pragma unroll
        for (int w = 0; w < Warps; ++w) z += rms[w][tid];
        inv[tid] = rsqrtf(z * (1.f / K) + eps);
        rstd[start + tid] = inv[tid];
    }
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        #pragma unroll
        for (int i = 0; i < Tiles; ++i)
            if (s * Tiles + i < StagedSlices)
                x[s][i] = scratch[(s * Tiles + i) * Threads + tid];
    }
    float p = inv[r];
    // Independent FP32 accumulators for the two halves of each
    // 32-channel slice shorten the dependency chain on small blocks.
    float acc[Parts][4] = {};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        #pragma unroll
        for (int i = 0; i < Tiles; ++i) {
            // Each warp reads a contiguous 8 x 32 tile of transposed weights.
            int offset = ((warp * 4 + s) * Tiles + i) * 256 + r * 32 + l * 8;
            Vec w;
            asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(w.pair[0]), "=r"(w.pair[1]), "=r"(w.pair[2]), "=r"(w.pair[3])
                         : "l"(WT + offset));
            #pragma unroll
            for (int j = 0; j < 4; j += 2) {
                float* t = acc[(j / 2) % Parts];
                // Use the first eight output rows and pad the other eight.
                unsigned a0 = normalize(x[s][i].pair[j], p);
                unsigned a2 = normalize(x[s][i].pair[j+1], p);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%6,%5,%6}, {%7,%8}, {%0,%1,%2,%3};"
                    : "+f"(t[0]), "+f"(t[1]), "+f"(t[2]), "+f"(t[3])
                    : "r"(a0), "r"(a2), "r"(0u), "r"(w.pair[j]), "r"(w.pair[j+1]));
            }
        }
    }
    if constexpr (Parts == 2) {
        acc[0][0] += acc[1][0];
        acc[0][1] += acc[1][1];
    }
    // On short reductions, assign one warp to each gate. Swap the
    // two halves of alternate 4-row groups so a gate warp can load
    // all 32 partials from distinct shared-memory banks.
    constexpr bool Separate = Parts == 2;
    int lane = Separate ? (2*l) ^ (r & 4) : 2*l;
    *reinterpret_cast<float2*>(&dots[warp][r][lane]) = make_float2(acc[0][0], acc[0][1]);
    __syncthreads();

    // On four-slice, eight-warp tiles let a different pair of warps
    // handle the gates after warp zero has reduced the RMS values.
    constexpr int GatePair = Tiles == 4 && Warps == 8 ? 1 : 0;
    if (warp / 2 == GatePair) {
        int row = Separate ? r : tid % 64 / 8;
        int col = Separate ? (warp % 2) * 4 + l : tid % 8;
        int slot = Separate ? col ^ (row & 4) : col;
        float val = 0;
        #pragma unroll
        for (int w = 0; w < Warps; ++w) val += dots[w][row][slot];
        val = __bfloat162float(__float2bfloat16(val));
        raw[(start + row) * 8 + col] = val;
        float sig = 1.f / (1.f + __expf(-(val * scale[col / 4] + bias[col])));
        sigmoid[(start + row) * 8 + col] = sig;
        if (col < 4) {
            bf h = __float2bfloat16(sig + gate_eps);
            pre[(start + row) * 4 + col] = h;
            gate[row][col] = __bfloat162float(h);
        } else {
            post[(start + row) * 4 + col - 4] = 2.f * sig + gate_eps;
        }
    }
    // Overlap the first aligned reload with gate calculation on all tiles.
    // Only the producing thread ever reads its own scratch entries.
    // All threads must rendezvous before the first access to gate.
    #pragma unroll
    for (int i = 0; i < Tiles; ++i) {
        #pragma unroll
        for (int s = 0; s < 4; ++s)
            if (s * Tiles + i < StagedSlices)
                x[s][i] = scratch[(s * Tiles + i) * Threads + tid];
        if (i == 0) __syncthreads();
        Vec y;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            float lo = 0, hi = 0;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                float2 z = unpack(x[s][i].pair[v]);
                float h = gate[r][s];
                lo += z.x * h;
                hi += z.y * h;
            }
            y.pair[v] = pack(lo, hi);
        }
        int offset = (start + r) * D + d + i * 32;
        *reinterpret_cast<Vec*>(out + offset) = y;
    }
}
"""


@lru_cache(maxsize=32)
def _mma_kernel(device, width, tiles):
    try:
        import cupy
    except ImportError:
        return None

    # Staging 11 of the 16 vectors leaves five live across the two
    # reductions, fitting three eight-warp blocks per SM without spills.
    # Larger blocks spend less shared memory by staging only two streams.
    warps = width // (32 * tiles)
    slices = (11 if warps == 8 else 8) if tiles == 4 else 3 * tiles
    source = (f"#define D {width}\n#define Tiles {tiles}\n#define StagedSlices {slices}\n"
              + _IHC_MMA_SOURCE)
    kernel = cupy.RawKernel(source, "ihc_read_mma", options=("--std=c++17",))
    try:
        kernel.compile()
    except cupy.cuda.compiler.CompileException:
        # CUDA headers for NVRTC are optional on a Triton installation.
        return None
    shared = 16 * warps * 32 * slices
    kernel.max_dynamic_shared_size_bytes = shared
    return kernel, shared


@triton.jit
def _ihc_pack_weights(W, WT, WARPS: tl.constexpr, TILES: tl.constexpr):
    """Transpose a 32-channel slice and group the four streams by consuming warp."""
    block = tl.program_id(0)
    tile = block % TILES
    warp = block // TILES % WARPS
    stream = block // (WARPS * TILES)
    dest = (warp * 4 + stream) * TILES + tile
    k = tl.arange(0, 32)
    c = tl.arange(0, 8)
    vals = tl.load(W + block * 256 + k[:, None] * 8 + c[None, :])
    tl.store(WT + dest * 256 + c[:, None] * 32 + k[None, :], tl.trans(vals.to(tl.bfloat16)))


def _try_mma_read(x, weights, scale, bias, raw, rstd, sig, pre, post, out, norm_eps, gate_eps):
    b, t, n, d = x.shape
    m = b * t
    # The 16-byte vector loads require an aligned base address as well
    # as full MMA tiles. Limit each CTA to 16 warps and keep some
    # vectors in shared memory once the streams would spill to local memory.
    if d >= 1024 and d % 128 == 0:
        tiles = 4
    elif d > 1024 or (d >= 768 and d % 96 == 0):
        tiles = 3
    else:
        tiles = 2
    if (n != 4 or post is None or m % 8 or d % (32 * tiles) or not 256 <= d <= 1536
            or x.numel() >= 2**31 or x.data_ptr() % 16
            or scale.dtype != torch.float32 or bias.dtype != torch.float32
            or device_properties(x.device).major != 9):
        return False
    compiled = _mma_kernel(x.device.index, d, tiles)
    if compiled is None:
        return False
    kernel, shared = compiled

    # All tensors belong to PyTorch. Pass their addresses by value and
    # launch on the current stream so allocator lifetimes remain valid.
    # Even BF16 weights need a physical transpose. A dtype conversion
    # alone can leave the permuted view backed by the original storage.
    wt = x.new_empty((d // 8, 8, 32))
    _launch(_ihc_pack_weights, (d // 8,), (weights, wt), (d // (32 * tiles), tiles), num_warps=1)
    args = (x, wt, raw, rstd, scale, bias, sig, pre, post, out)
    ptrs = tuple(a.data_ptr() for a in args)
    _cuda_launch(kernel, x.device, (m // 8, 1), d // tiles, "Q" * 10 + "ff",
                 ptrs + (norm_eps, gate_eps), shared)
    return True


_JOINT_SOURCE = r"""
#include <cuda_bf16.h>
using bf = __nv_bfloat16;
using bf2 = __nv_bfloat162;
using uint = unsigned int;
struct alignas(16) Vec { uint x[4]; };
__device__ __forceinline__ float2 fp(uint a) {
    return make_float2(__uint_as_float(a << 16), __uint_as_float(a & 0xffff0000u));
}
__device__ __forceinline__ uint pack(float a, float b) {
    bf2 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint*>(&v);
}
__device__ __forceinline__ uint trans(uint a) {
    uint b;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(b) : "r"(a));
    return b;
}
__device__ __forceinline__ void mma(float (&d)[4], uint a0, uint a1, uint b) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b));
}

// Repeat G along the diagonal of a 16 x 16 tile. Each half
// of the result then holds the projection through a separate
// eight-channel weight fragment, with no cross terms.
__device__ __forceinline__ void project(float (&v)[4], uint g, uint lo, uint hi) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%5,%4}, {%6,%7}, {%0,%1,%2,%3};"
        : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
        : "r"(g), "r"(0u), "r"(lo), "r"(hi));
}

constexpr int K = D * 4;
constexpr int Warps = D / (Splits * 32 * Tiles);
static_assert(Splits == 1 || Splits == 2);

// A single eight-token tile over wide rows would exceed the SM90
// shared memory budget. Split each stream in half across two blocks.
// Synchronize before peer loads and again before reusing the partials.
__device__ __forceinline__ void sync_tile() {
    if constexpr (Splits == 2)
        asm volatile("barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::: "memory");
    else
        __syncthreads();
}

constexpr int T = Warps * 32;
constexpr int Slices = 4 * Tiles;
// Keep the tail of X in registers between the gate dot and dX.
// Four tiles per stream need 32 more dW registers than three,
// leaving room for just one additional 16-byte vector per lane.
constexpr int Keep = Tiles == 3 ? 6 : (Tiles == 4 ? 1 : 0);
constexpr int Tail = Slices - Keep;
// With two blocks per row, fetch the first residual stream alongside
// the input. Both fit in a single group of asynchronous copies.
constexpr int Early = Splits == 2 ? Tiles : 0;
static_assert(Slices + Early <= 16);

__device__ __forceinline__ void fetch(void *dest, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
        "r"((uint)__cvta_generic_to_shared(dest)), "l"(src) : "memory");
}

struct alignas(16) Gates {
    float sig[64], raw[64], dp[32], inv[8];
};

// Issue all the short loads well before warp zero needs the gate values.
// Each lane also prefetches the dY vectors it will reuse across four streams.
__device__ __forceinline__ void next_inputs(
    int t, int d, Vec* sy, Gates& gates, const bf* dy,
    const float* sig, const float* raw, const float* dp, const float* inv
) {
    const int tid = threadIdx.x, row = tid % 32 / 4;
    #pragma unroll
    for (int i = 0; i < Tiles; ++i)
        fetch(sy + i*T, dy + (t+row)*D + d + i*32);
    if (tid < 16) {
        fetch(gates.sig + tid*4, sig + t*8 + tid*4);
        fetch(gates.raw + tid*4, raw + t*8 + tid*4);
        if (tid < 8) fetch(gates.dp + tid*4, dp + t*4 + tid*4);
        if (tid < 2) fetch(gates.inv + tid*4, inv + t + tid*4);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// Each block processes eight tokens at a time. Keep dW in registers
// across tiles and use the same shared X for both dPre and dX/dW.
extern "C" __global__
#if Splits == 2
__cluster_dims__(2, 1, 1)
#endif
__launch_bounds__(T, 1)
void ihc_joint(const bf* __restrict__ X, const bf* __restrict__ Dy, const bf* __restrict__ Skip,
               const float* __restrict__ W, const float* __restrict__ Raw, const float* __restrict__ Inv,
               const float* __restrict__ Sig, const float* __restrict__ Scale, const bf* __restrict__ Pre,
               const float* __restrict__ Dpost, bf* __restrict__ Dx, float* __restrict__ Dw, int m) {
    const int tid = threadIdx.x, warp = tid/32, lane = tid%4, row = tid%32/4;
    const int split = blockIdx.x % Splits;
    const int d = split*(D/Splits) + warp*32*Tiles + lane*8;
    const int kr = split*(D/Splits) + warp*32*Tiles + (row/2)*8 + row%2;
    constexpr uint mask = 0xffffffff;
    extern __shared__ Vec tmp[];
    Vec *sx = tmp+tid, *sk = sx+Slices*T, *wt = sk+Slices*T, *sy = wt+Slices*T;
    __shared__ Gates gates;
    __shared__ float dots[Warps][8][4], coeff[8];
    __shared__ uint g[8][4];
    float dw[Slices][2][4] = {};
    float sa = 0, sb = 0, sda = 0, sdb = 0;
    const int step = -int(gridDim.x/Splits)*8;
    const int first = m - int(blockIdx.x/Splits+1)*8;

    next_inputs(first, d, sy, gates, Dy, Sig, Raw, Dpost, Inv);
    #pragma unroll
    for (int i = 0; i < Slices; ++i)
        fetch(sx+i*T, X+(first+row)*K+d+(i/Tiles)*D+(i%Tiles)*32);
    #pragma unroll
    for (int i = 0; i < Early; ++i)
        fetch(sk+i*T, Skip+(first+row)*K+d+(i/Tiles)*D+(i%Tiles)*32);
    asm volatile("cp.async.commit_group;" ::: "memory");

    // Permute the weight rows so that each pair in an MMA result
    // corresponds to two adjacent channels in our eight-value vector.
    #pragma unroll
    for (int i = 0; i < Slices; ++i) {
        Vec w;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int k = kr + (i/Tiles)*D + (i%Tiles)*32 + j*2;
            float2 v = *reinterpret_cast<const float2*>(W+k*8+2*lane);
            w.x[j] = pack(v.x, v.y);
        }
        wt[i*T] = w;
    }

    #pragma unroll 1
    for (int t = first; t >= 0; t += step) {
        int r = t + row;
        Vec y[Tiles], last[Keep ? Keep : 1];
        uint2 vpre = *reinterpret_cast<const uint2*>(Pre+r*4);
        // The remaining residuals can arrive during the gate reduction.
        #pragma unroll
        for (int i = Early; i < Slices; ++i)
            fetch(sk+i*T, Skip+r*K+d+(i/Tiles)*D+(i%Tiles)*32);
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;" ::: "memory");
        #pragma unroll
        for (int i = 0; i < Tiles; ++i) y[i] = sy[i*T];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float a = 0, b = 0;
            #pragma unroll
            for (int i = 0; i < Tiles; ++i) {
                Vec v = sx[(s*Tiles+i)*T];
                if (s*Tiles+i >= Tail) last[s*Tiles+i-Tail] = v;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 u = fp(v.x[j]), z = fp(y[i].x[j]);
                    a += u.x*z.x;
                    b += u.y*z.y;
                }
            }
            a += b;
            a += __shfl_xor_sync(mask, a, 1);
            a += __shfl_xor_sync(mask, a, 2);
            if (lane == s) dots[warp][row][s] = a;
        }
        sync_tile();
        if (tid < 32) {
            float dp = 0.f, peer = 0.f;
            #pragma unroll
            for (int i = 0; i < Warps; ++i) {
                dp += dots[i][row][lane];
                if constexpr (Splits == 2) {
                    uint local = (uint)__cvta_generic_to_shared(&dots[i][row][lane]);
                    uint remote;
                    float across;
                    asm("mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(remote) : "r"(local), "r"(split^1));
                    asm volatile("ld.shared::cluster.f32 %0, [%1];"
                        : "=f"(across) : "r"(remote) : "memory");
                    peer += across;
                }
            }
            // Both blocks use the same gate adjoints, but only rank
            // zero contributes the resulting bias and scale gradients.
            if constexpr (Splits == 2) dp += peer;
            int j = row*8 + lane;
            float pre = gates.sig[j], post = gates.sig[j+4];
            float a = __bfloat162float(__float2bfloat16(dp))*pre*(1.f-pre);
            float b = 2.f*gates.dp[tid]*post*(1.f-post);
            float v = gates.inv[row];
            float a1 = a*Scale[0], b1 = b*Scale[1];
            float ra = gates.raw[j], rb = gates.raw[j+4];
            float c = a1*ra + b1*rb;
            sa += a;
            sb += b;
            float da = a*ra, db = b*rb;
            #pragma unroll
            for (int s = 1; s < 4; s *= 2) {
                c += __shfl_xor_sync(mask, c, s);
                da += __shfl_xor_sync(mask, da, s);
                db += __shfl_xor_sync(mask, db, s);
            }
            if (lane == 0) {
                sda += da;
                sdb += db;
                coeff[row] = v*v*(1.f/K)*c;
            }
            reinterpret_cast<bf*>(&g[row][0])[lane] = __float2bfloat16(a1*v);
            reinterpret_cast<bf*>(&g[row][0])[lane+4] = __float2bfloat16(b1*v);
        }
        // While the remaining residuals and gate sums are in flight,
        // refill the vacated tail slots with the next eight tokens.
        if constexpr (Keep > 0) {
            if (t+step >= 0) {
                #pragma unroll
                for (int i = Tail; i < Slices; ++i)
                    fetch(sx+i*T, X+(r+step)*K+d+(i/Tiles)*D+(i%Tiles)*32);
            }
            // Commit even an empty group so the residual is always ready.
            asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        sync_tile();

        uint gr = g[row][lane], gt = trans(gr);
        if (t+step >= 0)
            next_inputs(t+step, d, sy, gates, Dy, Sig, Raw, Dpost, Inv);
        float c = coeff[row];
        #pragma unroll
        for (int i = 0; i < Slices; ++i) {
            float2 pair = fp(i/Tiles < 2 ? vpre.x : vpre.y);
            float h = i/Tiles%2 ? pair.y : pair.x;
            Vec skip = sk[i*T], w = wt[i*T], out;
            // Only the issuing lane consumes this vector. Its shared slot
            // is available for the next tile as soon as we reload it.
            int k = d + (i/Tiles)*D + (i%Tiles)*32;
            Vec x;
            if (i >= Tail) {
                x = last[i-Tail];
            } else {
                x = sx[i*T];
                if (t+step >= 0) fetch(sx+i*T, X+(r+step)*K+k);
            }
            if constexpr (Splits == 2) {
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    float val[4] = {};
                    project(val, gr, w.x[2*p], w.x[2*p+1]);
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        int j = 2*p+q;
                        float2 u = fp(x.x[j]), z = fp(y[i%Tiles].x[j]), v = fp(skip.x[j]);
                        out.x[j] = pack((val[2*q]+h*z.x-u.x*c)+v.x, (val[2*q+1]+h*z.y-u.y*c)+v.y);
                    }
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 u = fp(x.x[j]), z = fp(y[i%Tiles].x[j]), v = fp(skip.x[j]);
                    float val[4] = {};
                    mma(val, gr, 0u, w.x[j]);
                    out.x[j] = pack((val[0]+h*z.x-u.x*c)+v.x, (val[1]+h*z.y-u.y*c)+v.y);
                }
            }
            *reinterpret_cast<Vec*>(Dx+r*K+k) = out;
            // Each lane owns its residual slot. Refill it for the next
            // eight tokens once this tile has consumed the previous value.
            if (i < Early && t+step >= 0) fetch(sk+i*T, Skip+(r+step)*K+k);
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                mma(dw[i][j], trans(x.x[2*j]), trans(x.x[2*j+1]), gt);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    // The ten bias/scale outputs follow the projection gradient.
    if (tid < 32 && split == 0) {
        #pragma unroll
        for (int k = 4; k < 32; k *= 2) {
            sa += __shfl_xor_sync(mask, sa, k);
            sb += __shfl_xor_sync(mask, sb, k);
            sda += __shfl_xor_sync(mask, sda, k);
            sdb += __shfl_xor_sync(mask, sdb, k);
        }
        float* totals = Dw + K*8;
        if (tid < 4) {
            atomicAdd(totals+tid, sa);
            atomicAdd(totals+tid+4, sb);
        }
        if (tid == 0) {
            atomicAdd(totals+8, sda);
            atomicAdd(totals+9, sdb);
        }
    }
    // Each MMA lane holds two columns in each of two rows. For
    // four-slice streams, exchange one pair with the neighboring lane
    // to halve the number of atomic instructions. The even lane owns
    // the first row and the odd lane the second. The eight-column
    // output stride keeps all four-column FP32 updates aligned.
    #pragma unroll
    for (int i = 0; i < Slices; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int k = kr + (i/Tiles)*D + (i%Tiles)*32 + 4*j;
            const float* p = dw[i][j];
            if constexpr (Tiles == 4) {
                bool odd = lane & 1;
                float a = __shfl_xor_sync(mask, odd ? p[0] : p[2], 1);
                float b = __shfl_xor_sync(mask, odd ? p[1] : p[3], 1);
                float4 v = make_float4(odd ? a : p[0], odd ? b : p[1],
                                       odd ? p[2] : a, odd ? p[3] : b);
                int offset = (k + 2*(lane & 1))*8 + 4*(lane/2);
                atomicAdd(reinterpret_cast<float4*>(Dw + offset), v);
            } else {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    atomicAdd(reinterpret_cast<float2*>(Dw + (k + 2*h)*8 + 2*lane),
                              make_float2(p[h*2], p[h*2+1]));
                }
            }
        }
    }
}
"""


@lru_cache(maxsize=16)
def _joint_kernel(device, width):
    try:
        import cupy
    except ImportError:
        return None
    # Reserve X, residual, BF16 weights and one dY tile per block.
    splits = 2 if width > 1024 else 1
    tiles = 2 if splits == 2 else width // 256
    shared = 8 * (3 * 4 + 1) * (width // splits) * 2
    source = f"#define D {width}\n#define Tiles {tiles}\n#define Splits {splits}\n" + _JOINT_SOURCE
    kernel = cupy.RawKernel(source, "ihc_joint", options=("--std=c++17",))
    try:
        kernel.compile()
    except cupy.cuda.compiler.CompileException:
        return None
    if shared + kernel.shared_size_bytes > device_properties(device).shared_memory_per_block_optin:
        return None
    kernel.max_dynamic_shared_size_bytes = shared
    return kernel, shared, splits, width // (splits * tiles)


def _try_joint_backward(x, dy, skip, weights, raw, inv, sig, scale, pre, dpost):
    m, d = raw.size(0), x.size(-1)
    if (skip is None or m % 8 or weights.dtype != torch.float32
            or scale.dtype != torch.float32 or device_properties(x.device).major != 9
            or not skip.is_contiguous() or not dpost.is_contiguous()):
        return None
    tensors = (x, dy, skip, weights, raw, inv, sig, scale, pre, dpost)
    addresses = tuple(t.data_ptr() for t in tensors)
    if any(ptr % 16 for ptr in addresses):
        return None
    compiled = _joint_kernel(x.device.index, d)
    if compiled is None:
        return None
    kernel, shared, splits, threads = compiled
    # Keep a single block resident per SM. Successive iterations of
    # the grid visit adjacent stripes of eight-token tiles in reverse.
    sms = device_properties(x.device).multi_processor_count
    blocks = min(m // 8, sms // splits) * splits
    if not blocks:
        return None
    dx = torch.empty_like(x)
    params = raw.new_zeros((4 * d * 8 + 10,))
    _cuda_launch(kernel, x.device, (blocks, 1), threads, "Q" * 12 + "i",
                 addresses + (dx.data_ptr(), params.data_ptr(), m), shared)
    return dx, params[:-10].view(4 * d, 8), params[-10:]

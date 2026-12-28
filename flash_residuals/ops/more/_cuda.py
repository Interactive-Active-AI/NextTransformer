"""SM90 warp-level MMA CUDA C++ kernels and CuPy NVRTC launchers for MoRE.

Compiles and launches three SM90 (`compute capability 9.0`) warp-specialized paths via CuPy:
- `more_read8` / `more_dual_proj` (`_dual_mma`, `_launch_dual_mma`): Fuses 4-stream RMSNorm,
  dual BF16 MMA projection (`common` + `latent`), optional TF32 `m16n8k8` rank-8 gate
  contraction, and channel-grouped stream mixing without materializing `[B, T, N, D]` gates.
- `more_dx` (`_warp_dx_kernel`, `_launch_warp_dx`): Double-buffered `cp.async` backward
  kernel fusing projection `dX`, direct group-mix `dX`, residual skip addition, and `dW`.
- `more_gate_grad` (`_gate_grad_warp`, `_launch_gate_grad_warp`): 1- or 2-warp FP32 gate
  adjoint kernel with warp-shuffle rank reductions and optional TF32 offset reconstruction.
"""

from __future__ import annotations

import os
from functools import lru_cache

import torch
import triton

from flash_residuals.ops.common._launch import device_properties, launch_cupy_typed

# Bits of the rank index to exchange with the lane index at pack time.
# The same mask drives the fixed shuffles in the single-warp adjoint.
_PACKED_RANK_MASK = {16: 6, 32: 7}


def _allow_gate_mma() -> bool:
    return torch.backends.cuda.matmul.allow_tf32 and os.environ.get("NVIDIA_TF32_OVERRIDE") != "0"


_GATE_OPERAND = r"""
// Match the library's rank-eight contraction when TF32 matmul is enabled.
// Only the operands to this product are converted. All sums, including
// the derivatives of V and the normalized latent, remain FP32.
__device__ __forceinline__ unsigned mma_operand(float x) {
    unsigned u;
    asm("cvt.rn.tf32.f32 %0, %1;" : "=r"(u) : "f"(x));
    return u;
}
"""


_GATE_MMA = r"""
// Each warp maps 32 channels across eight tokens. A lane computes
// four adjacent gates on each of two rows, matching the vector stores.
template<class T, int Rows, int Pitch>
__device__ __forceinline__ void gate_mma(
    const float (&feature)[3][Rows][8], T (&pre)[4][Rows][Pitch],
    const float* packed, const float* scale, const float* bias, const float* alpha,
    float* gates, int m, int start, float gate_eps
) {
    constexpr int C = 4 * Groups;
    const int tid = threadIdx.x, warp = tid / 32, l = tid % 4, r = tid % 32 / 4;
    const int side = warp / (C / 32) % 2, tile = warp / (2*C / 32) * 8;
    const int col = (warp * 32) % C + 4*r, s = col / Groups;
    const float* v = packed + side*9*C + col;
    // Switch the 4-column halves on odd sets of four tokens to
    // avoid shared-memory bank conflicts on the eight-token path.
    const int swap = Groups == 64 ? r & 4 : 0;
    unsigned b0 = mma_operand(feature[1+side][tile+r][l ^ swap]);
    unsigned b1 = mma_operand(feature[1+side][tile+r][(4+l) ^ swap]);
    struct __align__(16) Quad { float x[4]; };
    Quad lo = *reinterpret_cast<const Quad*>(v+l*C);
    Quad hi = *reinterpret_cast<const Quad*>(v+(l+4)*C);
    Quad bg = *reinterpret_cast<const Quad*>(v+8*C);
    Quad values[2] = {};
    #pragma unroll
    for (int i = 0; i < 4; i += 2) {
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(values[0].x[i]), "+f"(values[1].x[i]),
              "+f"(values[0].x[i+1]), "+f"(values[1].x[i+1])
            : "r"(mma_operand(lo.x[i])), "r"(mma_operand(lo.x[i+1])),
              "r"(mma_operand(hi.x[i])), "r"(mma_operand(hi.x[i+1])),
              "r"(b0), "r"(b1));
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int row = tile + l * 2 + j;
        float base = feature[0][row][side*4+s] * scale[side];
        Quad gate;
        struct __align__(4*sizeof(T)) Pre { T x[4]; } w;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float logit = __fadd_rn(base, values[j].x[i] * alpha[side]) + bias[side*4+s] + bg.x[i];
            float h;
            if constexpr (Groups == 64)
                h = (1.f+side) * __fdividef(1.f, 1.f + __expf(-logit)) + gate_eps;
            else
                h = (1.f+side) / (1.f + expf(-logit)) + gate_eps;
            gate.x[i] = h;
            w.x[i] = __float2bfloat16(h);
        }
        *reinterpret_cast<Quad*>(gates+(side*m+start+row)*C+col) = gate;
        if (!side) *reinterpret_cast<Pre*>(&pre[s][row][col % Groups]) = w;
    }
}
"""


_MORE_MMA_COMMON = r"""
#include <cuda_bf16.h>
using bf = __nv_bfloat16;
using bf2 = __nv_bfloat162;
struct __align__(16) Vector { unsigned v[4]; };
constexpr int Slices = K / (32 * Warps);
// Use sixteen independent partials for both RMS and the dot products.
// A smaller CTA processes two adjacent parts per warp in the same order.
constexpr int Parts = 16 / Warps;
constexpr int Span = Slices / Parts;

__device__ __forceinline__ float2 unpack(unsigned a) {
    // BF16 is the high half of an FP32 value.
    return make_float2(__uint_as_float(a << 16), __uint_as_float(a & 0xffff0000u));
}

__device__ __forceinline__ unsigned normalize(unsigned a, float scale) {
    float2 x = unpack(a);
    bf2 y = __floats2bfloat162_rn(x.x * scale, x.y * scale);
    return *reinterpret_cast<unsigned*>(&y);
}

"""

# Eight tokens fit both activations and gates in shared memory at two CTAs per SM.
_MORE_MMA_EIGHT = r"""
__device__ __forceinline__ unsigned pack(float a, float b) {
    bf2 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<unsigned*>(&v);
}

// On 64-channel groups a warp owns both 32-channel halves of one
// group in every stream, so the last stream can stay in registers.
__device__ __forceinline__ int input_tile(int warp, int i) {
    if constexpr (Groups == 16) return (i / 2) * (K / 128) + warp * 2 + i % 2;
    // With 24 tiles per stream, distribute the first eight over
    // two groups of eight warps and the last sixteen over all warps.
    if (i < 2) return (i * 2 + warp / 8) * 24 + warp % 8;
    return (i - 2) * 24 + warp + 8;
}

#if Persistent
// The long G64 path uses two eight-token buffers. Disable the copy
// for the final tile, which has no successor.
__device__ __forceinline__ void load_tile(Vector* dst, const bf* X, int start) {
    const int tid = threadIdx.x, warp = tid/32, row = tid%32/4, l = tid%4;
    #pragma unroll
    for (int i = 0; i < Span; ++i) {
        int tile = input_tile(warp, i);
        unsigned addr = (unsigned)__cvta_generic_to_shared(dst + i*512 + tid);
        const bf* src = X + (max(start,0)+row)*K + tile*32 + l*8;
        asm volatile("{ .reg .pred p; setp.ge.s32 p, %2, 0;"
                     " @p cp.async.cg.shared.global [%0], [%1], 16; }" ::
                     "r"(addr), "l"(src), "r"(start) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
#endif

extern "C" __global__ __launch_bounds__(32 * Warps, Persistent ? 1 : 2)
void more_read8(const bf* __restrict__ X, const bf* __restrict__ W,
                float* __restrict__ common, float* __restrict__ latent,
                float* __restrict__ rstd, float eps,
                const float* __restrict__ packed, const float* __restrict__ scale,
                const float* __restrict__ bias, const float* __restrict__ alpha,
                float* __restrict__ gates, bf* __restrict__ out, int m, float gate_eps,
                float* __restrict__ normalized) {
    constexpr int D = K / 4, C = 4 * Groups;
    static_assert(Warps == 16 && D <= 32 * Warps * 2);
    static_assert((Groups == 16 && D / Groups == 64) || (Groups == 64 && D / Groups == 12));
    constexpr unsigned mask = 0xffffffffu;
    const int tid = threadIdx.x, warp = tid / 32;
    const int lane = tid % 32, row = lane / 4, l = lane % 4;
    extern __shared__ Vector buffer[];
    Vector *spill = buffer;
    __shared__ float sums[16][8], inv[8];
    // Gate exchange starts after every warp finishes reading the MMA partials.
    __shared__ union __align__(8) {
        float partial[16][3][8][8];
        // One warp consumes a complete eight-token column. Eight
        // values of padding separate the rows into distinct banks.
        bf pre[4][8][Groups + 8];
    } scratch;
    __shared__ float feature[3][8][8];
    constexpr int T = 32 * Warps;
    static_assert(Span == Stage + (Groups == 16 ? 2 : 1));
#if Persistent
    constexpr int SharedW = 4;
    const int first = m - int(blockIdx.x+1)*8, step = int(gridDim.x)*8;
    // Keep one weight slice out of three in registers. Staging the other
    // two leaves room for the activation vectors reused by RMS and mix.
    static_assert(Groups == 64 && Span == 6 && SharedW == 4);
    Vector* sw = buffer + 2*Span*T;
    Vector reg[Span-SharedW][3];
    #pragma unroll
    for (int i = 0; i < Span; ++i) {
        int tile = input_tile(warp, i);
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            int off = (tile*24 + h*8 + row)*32 + l*8;
            Vector w = *reinterpret_cast<const Vector*>(W+off);
            if (i%3 == 0) reg[i/3][h] = w;
            else sw[((i - i/3 - 1)*3+h)*T+tid] = w;
        }
    }
    Vector* next = buffer + Span*T;
    load_tile(next, X, first);
    #pragma unroll 1
    for (int start = first; start >= 0; start -= step) {
        // Each lane reads its own async copy for the sum of squares.
        // The subsequent CTA barrier publishes the tile for mixing.
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        Vector* prev = spill;
        spill = next;
        next = prev;
#else
    {
        const int start = (gridDim.x - 1 - blockIdx.x) * 8;
#endif
        // Every persistent warp owns a prefix of two slices and then
        // one slice per stream. Retain the prefix through projection
        // and the last two streams through the final weighted sum.
        Vector cached[2], live[Span];
        // The longer eight-slice loop benefits from keeping the two
        // BF16 lanes independent until the final FP32 reduction.
        constexpr bool Split = Span == 8;
        float acc[Split ? 8 : 4] = {};
        #pragma unroll
        for (int i = 0; i < Span; ++i) {
            int tile = input_tile(warp, i);
            Vector a;
            if constexpr (Persistent) {
                a = spill[i*T+tid];
                live[i] = a;
            } else {
                a = *reinterpret_cast<const Vector*>(X + (start + row) * K + tile * 32 + l * 8);
                int slot = Groups == 16 ? warp * Stage + i : i * Warps + warp;
                if (i < Stage) spill[slot * 32 + lane] = a;
                else cached[i-Stage] = a;
            }
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                float2 v = unpack(a.v[t]);
                if constexpr (Split) {
                    acc[t] += v.x * v.x;
                    acc[t + 4] += v.y * v.y;
                } else {
                    acc[t] += v.x * v.x + v.y * v.y;
                }
            }
        }
        float norm = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        if constexpr (Split) norm += (acc[4] + acc[5]) + (acc[6] + acc[7]);
        norm += __shfl_xor_sync(mask, norm, 1);
        norm += __shfl_xor_sync(mask, norm, 2);
        if (l == 0) sums[warp][row] = norm;
        __syncthreads();
        if (tid < 8) {
            float total = 0;
            #pragma unroll
            for (int w = 0; w < 16; ++w) total += sums[w][tid];
            inv[tid] = rsqrtf(total * (1.f / K) + eps);
            rstd[start + tid] = inv[tid];
        }
        __syncthreads();
        float p = inv[row];
        // MMA rows hold weight columns and the eight tokens are the RHS.
        // Form the two 16-column fragments with zero padding on the last eight.
        float dot[2][4] = {};
        #pragma unroll
        for (int i = 0; i < Span; ++i) {
            int tile = input_tile(warp, i);
            int slot = Groups == 16 ? warp * Stage + i : i * Warps + warp;
            Vector x;
            if constexpr (Persistent) {
                x = i < 2 || i >= Span - 2 ? live[i] : spill[i*T+tid];
            } else {
                x = i < Stage ? spill[slot * 32 + lane] : cached[i - Stage];
            }
            Vector w[4] = {};
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
#if Persistent
                w[h] = i%3 == 0 ? reg[i/3][h] : sw[((i - i/3 - 1)*3+h)*T+tid];
#else
                int off = (tile * 24 + h * 8 + row) * 32 + l * 8;
                asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                    : "=r"(w[h].v[0]), "=r"(w[h].v[1]), "=r"(w[h].v[2]), "=r"(w[h].v[3])
                    : "l"(W + off));
#endif
            }
            #pragma unroll
            for (int t = 0; t < 4; t += 2) {
                unsigned a = normalize(x.v[t], p), b = normalize(x.v[t+1], p);
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(dot[h][0]), "+f"(dot[h][1]), "+f"(dot[h][2]), "+f"(dot[h][3])
                        : "r"(w[2*h].v[t]), "r"(w[2*h+1].v[t]), "r"(w[2*h].v[t+1]),
                          "r"(w[2*h+1].v[t+1]), "r"(a), "r"(b));
                }
            }
        }
        // Swap the two four-token halves for columns 4 through 7. This keeps
        // the float2 stores aligned and places a warp's transposed 4 x 8
        // tile in 32 distinct shared memory banks during the reduction.
        #pragma unroll
        for (int h = 0; h < 3; ++h)
            *reinterpret_cast<float2*>(&scratch.partial[warp][h][row][(2*l) ^ (row & 4)]) =
                make_float2(dot[h/2][2*(h%2)], dot[h/2][2*(h%2)+1]);
        __syncthreads();
        if (tid < 192) {
            int side = tid / 64, r = tid / 8 % 8, c = tid % 8;
            float sum = 0;
            #pragma unroll
            for (int w = 0; w < 16; ++w) sum += scratch.partial[w][side][c][r ^ (c & 4)];
            float v = __bfloat162float(__float2bfloat16(sum));
            if (side == 0) common[(start + r)*8+c] = v;
            else {
                latent[(start+r)*16+(side-1)*8+c] = v;
                float ss = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float z = __shfl_sync(mask, v, k, 8);
                    ss = __fmaf_rn(z, z, ss);
                }
                v *= rsqrtf(ss * .125f + eps);
                if constexpr (Groups == 64 && !GateMMA) {
                    if (normalized) normalized[((side-1)*m+start+r)*8+c] = v;
                }
            }
            int slot = (GateMMA && side) ? c ^ (r & 4) : c;
            feature[side][r][slot] = v;
        }
        __syncthreads();
#if Persistent
        // The previous mix has finished. Overlap next tile loads with
        // this tile's gate contraction and stream reduction.
        load_tile(next, X, start-step);
#endif
        // Each lane uses fixed gate coefficients on every iteration.
        const float* coefficients = packed;
#if GateMMA
        gate_mma(feature, scratch.pre, coefficients, scale, bias, alpha, gates, m, start, gate_eps);
#else
        // Each lane owns one gate for several tokens. The smaller gate
        // matrix lets us compute four tokens concurrently.
        constexpr int Rows = Warps * 32 / (C * 2);
        int side = tid / C % 2;
        int col = tid % C, s = col / Groups;
        const float *vv = coefficients + side * 9 * C + col;
        #pragma unroll
        for (int j = 0; j < 8 / Rows; ++j) {
            int r = j * Rows + tid / (C * 2);
            float offset = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) offset += feature[1+side][r][k] * vv[k*C];
            float base = feature[0][r][side*4+s];
            // Preserve the contraction order of the corresponding gate tiles.
            float scaled = Groups == 64 ? __fmaf_rn(offset, alpha[side], base * scale[side])
                                       : __fmaf_rn(base, scale[side], offset * alpha[side]);
            float logit = scaled + bias[side*4+s] + vv[8*C];
            float gate = (1.f+side) * __fdividef(1.f, 1.f + __expf(-logit)) + gate_eps;
            gates[(side*m+start+r)*C+col] = gate;
            if (!side) scratch.pre[s][r][col % Groups] = __float2bfloat16(gate);
        }
#endif
        __syncthreads();
        // A 12-channel group boundary can bisect an aligned BF16 vector.
        // For such a vector each half uses its own scalar read gate.
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int tile = Groups == 16 ? warp * 2 + i : (i ? warp : warp + 8);
            if (Groups == 16 || i == 0 || warp < 8) {
                int col = tile * 32 + l * 8;
                float2 val[4] = {};
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    Vector a;
                    if constexpr (Groups == 16) {
                        a = s == 3 ? cached[i] : spill[(warp * Stage + 2*s + i) * 32 + lane];
                    } else {
                        // Process the sixteen common tiles first. The
                        // remaining eight use the staged prefix of each stream.
                        if (i) a = spill[(s * 8 + warp) * 32 + lane];
                        else if constexpr (Persistent) a = s >= 2 ? live[s+2] : spill[(s+2)*T+tid];
                        else a = s == 3 ? cached[0] : spill[(s+2)*T+tid];
                    }
                    float g0, g1;
                    if constexpr (Groups == 64) {
                        // Three consecutive vectors share one aligned pair of
                        // 12-channel gates. Select the upper BF16 bits of each
                        // FP32 multiplier just as in the projection backward.
                        const bf* pair = scratch.pre[s][row] + (col / 24) * 2;
                        unsigned q = *reinterpret_cast<const unsigned*>(pair);
                        g0 = __uint_as_float(__byte_perm(q, 0, col % 24 >= 12 ? 0x3244 : 0x1044));
                        g1 = __uint_as_float(__byte_perm(q, 0, col % 24 >= 8 ? 0x3244 : 0x1044));
                    } else {
                        g0 = g1 = __bfloat162float(scratch.pre[s][row][col / 64]);
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 v = unpack(a.v[j]);
                        val[j].x += v.x * (j < 2 ? g0 : g1);
                        val[j].y += v.y * (j < 2 ? g0 : g1);
                    }
                }
                Vector y;
                #pragma unroll
                for (int j = 0; j < 4; ++j) y.v[j] = pack(val[j].x, val[j].y);
                *reinterpret_cast<Vector*>(out + (start+row)*D+col) = y;
            }
        }
    }
}
"""

_MORE_MMA_SOURCE = r"""
// In the fused mix each warp follows the same channels through all
// four streams. The projection-only path keeps contiguous K slices.
__device__ __forceinline__ int input_tile(int warp, int i) {
    return Groups ? i * Warps + warp : warp * Slices + i;
}

// Each CTA owns sixteen tokens. A group of four lanes holds a pair of
// rows eight apart, matching the m16n8k16 accumulator layout.
extern "C" __global__ __launch_bounds__(32 * Warps, Parts)
void more_dual_proj(const bf* __restrict__ X, const bf* __restrict__ W,
                    float* __restrict__ common, float* __restrict__ latent,
                    float* __restrict__ rstd, float eps
#if Groups
                    , const float* __restrict__ packed, const float* __restrict__ scale,
                    const float* __restrict__ bias, const float* __restrict__ alpha,
                    float* __restrict__ gates, bf* __restrict__ out, int m, float gate_eps,
                    float* __restrict__ normalized
#endif
) {
    const int tid = threadIdx.x, warp = tid / 32;
    const int row = tid % 32 / 4, lane = tid % 4;
    // Leave early rows in L2 for the following mix or write.
    const int start = (gridDim.x - 1 - blockIdx.x) * 16;
    __shared__ float sums[16][16], inv[16];
    __shared__ __align__(8) float partial[3][16][16][8];
    // Stage some input vectors to bound register usage without rereading X.
    extern __shared__ Vector spill[];
    Vector x[Slices][2];
    #pragma unroll
    for (int part = 0; part < Parts; ++part) {
        float acc[2][4] = {};
        #pragma unroll
        for (int step = 0; step < Span; ++step) {
            int i = part * Span + step;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int offset = (start + row + j * 8) * K + input_tile(warp, i) * 32 + lane * 8;
                // With enough L1 left after shared-memory allocation,
                // reserve it for reused weights and bypass it for X.
#if Stage <= 4
                Vector v;
                asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(v.v[0]), "=r"(v.v[1]), "=r"(v.v[2]), "=r"(v.v[3])
                    : "l"(X + offset));
#else
                Vector v = *reinterpret_cast<const Vector*>(X + offset);
#endif
                // Stage the prefix and retain the remaining slices in
                // registers through both the projection and the mix.
                if (i < Stage)
                    spill[(i * 2 + j) * Warps * 32 + tid] = v;
                if (i >= Stage) {
                    x[i][j] = v;
                }
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    float2 h = unpack(v.v[t]);
                    acc[j][t] += h.x * h.x + h.y * h.y;
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float s = (acc[j][0] + acc[j][1]) + (acc[j][2] + acc[j][3]);
            s += __shfl_xor_sync(0xffffffff, s, 1);
            s += __shfl_xor_sync(0xffffffff, s, 2);
            if (lane == 0) sums[warp * Parts + part][row + j * 8] = s;
        }
    }
    __syncthreads();
    if (tid < 16) {
        float total = 0;
        #pragma unroll
        for (int w = 0; w < 16; ++w) total += sums[w][tid];
        inv[tid] = rsqrtf(total * (1.f / K) + eps);
        rstd[start + tid] = inv[tid];
    }
    __syncthreads();

    // Reuse each BF16-normalized fragment in three separate MMA
    // accumulators. Operand pairs have the same K permutation.
    float p = inv[row], q = inv[row + 8];
    #pragma unroll
    for (int part = 0; part < Parts; ++part) {
        float dot[3][4] = {};
        #pragma unroll
        for (int step = 0; step < Span; ++step) {
            int i = part * Span + step;
            if (i < Stage) {
                x[i][0] = spill[(i * 2) * Warps * 32 + tid];
                x[i][1] = spill[(i * 2 + 1) * Warps * 32 + tid];
            }
            Vector weights[3];
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                int offset = (input_tile(warp, i) * 24 + c * 8 + row) * 32 + lane * 8;
#if Stage <= 4
                asm volatile("ld.global.L1::evict_last.v4.u32 {%0, %1, %2, %3}, [%4];"
#else
                asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
#endif
                    : "=r"(weights[c].v[0]), "=r"(weights[c].v[1]), "=r"(weights[c].v[2]), "=r"(weights[c].v[3])
                    : "l"(W + offset));
            }
            #pragma unroll
            for (int j = 0; j < 4; j += 2) {
                unsigned a = normalize(x[i][0].v[j], p);
                unsigned b = normalize(x[i][1].v[j], q);
                unsigned c = normalize(x[i][0].v[j+1], p);
                unsigned d = normalize(x[i][1].v[j+1], q);
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(dot[h][0]), "+f"(dot[h][1]), "+f"(dot[h][2]), "+f"(dot[h][3])
                        : "r"(a), "r"(b), "r"(c), "r"(d), "r"(weights[h].v[j]), "r"(weights[h].v[j+1]));
                }
            }
        }
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                *reinterpret_cast<float2*>(&partial[h][warp * Parts + part][row + j * 8][lane * 2]) =
                    make_float2(dot[h][2*j], dot[h][2*j+1]);
            }
        }
    }
    __syncthreads();
#if Groups
    __shared__ float feature[3][16][8];
#endif
    for (int t = tid; t < 384; t += Warps * 32) {
        int side = t / 128, r = t / 8 % 16, col = t % 8;
        float total = 0;
        #pragma unroll
        for (int w = 0; w < 16; ++w) total += partial[side][w][r][col];
        float v = __bfloat162float(__float2bfloat16(total));
        if (side == 0) common[(start + r) * 8 + col] = v;
        else latent[(start + r) * 16 + (side - 1) * 8 + col] = v;
#if Groups
        // Each eight-lane group owns the complete latent of one token.
        // Keep the serial contraction order used by the rank-8 Triton tile.
        if (side != 0) {
            float sum = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float h = __shfl_sync(0xffffffff, v, i, 8);
                sum = __fmaf_rn(h, h, sum);
            }
            v *= rsqrtf(sum * 0.125f + eps);
            normalized[((side-1)*m+start+r)*8+col] = v;
        }
        feature[side][r][col] = v;
#endif
    }
#if Groups
    __syncthreads();
    constexpr int D = K / 4, C = 4 * Groups, Width = D / Groups;
    // Pad the group axis to keep each set of eight rows on separate banks.
    __shared__ __align__(16) float pre[4][16][Groups + 4];
#if GateMMA
    gate_mma(feature, pre, packed, scale, bias, alpha, gates, m, start, gate_eps);
#else
    // Every lane handles a column within a stream. Read and write
    // coefficients use the same order as the separate FP32 gate pass.
    #pragma unroll
    for (int i = 0; i < 16 * C * 2 / (Warps * 32); ++i) {
        int t = tid + i * Warps * 32, r = t / (2 * C);
        int side = t / C % 2, col = t % C, stream = col / Groups;
        const float *vv = packed + side * 9 * C + col;
        float offset = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            offset += feature[1 + side][r][k] * vv[k * C];
        float base = feature[0][r][side * 4 + stream];
        float logit = __fmaf_rn(base, scale[side], offset * alpha[side]) + bias[side * 4 + stream] + vv[8 * C];
        float sig = __fdividef(1.f, 1.f + __expf(-logit));
        float gate = (1.f + side) * sig + gate_eps;
        gates[(side * m + start + r) * C + col] = gate;
        if (!side) pre[stream][r][col % Groups] = __bfloat162float(__float2bfloat16(gate));
    }
#endif
    __syncthreads();
    // Both halves of each 16-token tile have the same channel layout.
    // The resident vectors cover the complete mix without reloading X.
    constexpr int PerStream = Slices / 4;
    static_assert(Slices % 4 == 0);
    #pragma unroll
    for (int step = 0; step < 2 * PerStream; ++step) {
        int j = step / PerStream, i = step % PerStream;
        int r = row + j * 8;
        int col = input_tile(warp, i) * 32 + lane * 8;
        float2 val[4] = {};
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int slice = s * PerStream + i;
            Vector v = slice < Stage ? spill[(slice * 2 + j) * Warps * 32 + tid] : x[slice][j];
            float h = pre[s][r][col / Width];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 a = unpack(v.v[u]);
                val[u].x += a.x * h;
                val[u].y += a.y * h;
            }
        }
        Vector y;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            bf2 pair = __floats2bfloat162_rn(val[u].x, val[u].y);
            y.v[u] = *reinterpret_cast<unsigned*>(&pair);
        }
        *reinterpret_cast<Vector*>(out + (start + r) * D + col) = y;
    }
#endif
}
"""


@lru_cache(maxsize=32)
def _dual_mma(device, k, warps, stage, groups=0, gate_mma=False, persistent=False):
    try:
        import cupy
    except ImportError:
        return None
    src = f"#define Stage {stage}\n#define K {k}\n#define Warps {warps}\n" + _MORE_MMA_COMMON
    src = f"#define Groups {groups}\n#define GateMMA {int(gate_mma)}\n" + src
    if gate_mma:
        src += _GATE_OPERAND + _GATE_MMA
    if groups in (16, 64):
        src = f"#define Persistent {int(persistent)}\n" + src
        src, name, rows = src + _MORE_MMA_EIGHT, "more_read8", 8
    else:
        src, name, rows = src + _MORE_MMA_SOURCE, "more_dual_proj", 16
    kernel = cupy.RawKernel(src, name, options=("--std=c++17",))
    try:
        kernel.compile()
    except cupy.cuda.compiler.CompileException:
        return None
    # One BF16 vector per lane and slice for each set of eight rows.
    shared = stage * 32 * warps * (rows // 8) * 16
    if persistent:
        # Two activation buffers and four of six BF16 weight slices.
        shared = 2 * k * rows * 2 + k * 16 * 2
        if shared + kernel.shared_size_bytes > device_properties(device).shared_memory_per_block_optin:
            return None
    if shared:
        kernel.max_dynamic_shared_size_bytes = shared
    return kernel, shared, rows, persistent


def _launch_dual_mma(compiled, warps, x, wt, common, latent, rstd, eps, mix):
    kernel, shared, rows, persistent = compiled
    args = tuple(v.data_ptr() for v in (x, wt, common, latent, rstd)) + (eps,)
    signature = "QQQQQf"
    if mix is not None:
        packed, scales, bias, alpha, gates, out, gate_eps, normalized = mix
        args += tuple(v.data_ptr() for v in (packed, scales, bias, alpha, gates, out))
        args += (rstd.numel(), gate_eps, 0 if normalized is None else normalized.data_ptr())
        signature += "QQQQQQifQ"
    grid = device_properties(x.device).multi_processor_count if persistent else rstd.numel() // rows
    launch_cupy_typed(kernel, x.device, (grid, 1), warps * 32, signature, args, shared)


_MORE_DX_SOURCE = r"""
#include <cuda_bf16.h>
using bf = __nv_bfloat16;
using bf2 = __nv_bfloat162;
using uint = unsigned int;
struct alignas(16) Vec { uint x[4]; };

__device__ __forceinline__ float2 fp(uint a) {
    // Each BF16 value is the high half of its exact FP32 expansion.
    return make_float2(__uint_as_float(a << 16), __uint_as_float(a & 0xffff0000u));
}
__device__ __forceinline__ uint bfpack(float a, float b) {
    bf2 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint*>(&v);
}
__device__ __forceinline__ uint trans(uint a) {
    uint b;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(b) : "r"(a));
    return b;
}
__device__ __forceinline__ void mma(float (&d)[4], uint a0, uint a1, uint a2, uint a3, uint b0, uint b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
constexpr int K = D * 4;
constexpr int Warps = 4;
extern "C" __global__ __launch_bounds__(32 * Warps, 4)
void more_dx(const bf* __restrict__ X, const Vec* __restrict__ Grad,
             const bf* __restrict__ W,
             const bf* __restrict__ Skip, const bf* __restrict__ Dy,
             const float* __restrict__ Pre, bf* __restrict__ Dx,
             float* __restrict__ Dw, int m) {
    // Four adjacent CTAs share a 128-channel dY slab, one CTA per stream.
    // Each warp keeps its own 32 x 24 FP32 weight gradient for a token tile.
    // Channel offsets are nonnegative. Keep their divisions and
    // remainders unsigned, including the 12-channel gate selection.
    const uint warp = threadIdx.x / 32;
    const uint lane = threadIdx.x % 4, row = threadIdx.x % 32 / 4;
    const uint d = (blockIdx.x / 4 * Warps + warp) * 32;
    const uint k = (blockIdx.x % 4) * D + d;
    const uint ks = k + lane*8;
    // Each lane owns four consecutive BF16 pairs. Permute W rows
    // to match these pairs in the four m16n8 accumulator fragments.
    const int kr = k + (row/2)*8 + (row%2);
    uint w[4][3];
    float dw[2][3][4] = {};
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        #pragma unroll
        for (int c = 0; c < 3; ++c)
            w[j][c] = *reinterpret_cast<const uint*>(W + (kr+j*2)*32+c*8+lane*2);
    }
    // Walk from the last complete tile toward row zero. Adjacent
    // blocks work on consecutive 16-row tiles and reuse the L2 lines
    // left by the gradient pack. The host only dispatches whole tiles.
    const int first = m - 16 - int(blockIdx.y) * 16 + row;
    // Double-buffer the next 16 rows. Every thread both fills and
    // consumes its own shared slots, so no cross-thread barrier is needed.
    struct Tile {
        Vec x[2][32 * Warps], skip[2][32 * Warps], dy[2][32 * Warps];
    };
    __shared__ Tile tiles[2];
    // With a uniform gate per warp, also overlap the packed gradient
    // load. For narrower groups keep these loads in the L1 cache.
    constexpr bool StageGrad = DG == 64;
    __shared__ Vec grad[2][2][32 * Warps];
    auto copy = [](Vec* dst, const void* src) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"((uint)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
    };
    auto load_tile = [&](int base, int buf) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int r = base + h * 8;
            copy(&tiles[buf].x[h][threadIdx.x], X + r*K + ks);
            copy(&tiles[buf].skip[h][threadIdx.x], Skip + r*K + ks);
            copy(&tiles[buf].dy[h][threadIdx.x], Dy + r*D + d + lane*8);
            if constexpr (StageGrad)
                copy(&grad[buf][h][threadIdx.x], Grad + r*4 + lane);
        }
    };
    const int step = int(gridDim.y) * 16;
    int buf = 0;
    load_tile(first, buf);
    asm volatile("cp.async.commit_group;" ::: "memory");
    #pragma unroll 1
    for (int t = first; t >= 0; t -= step) {
        // Commit an empty group at the tail so wait_group 1 always
        // retires the copies for the current tile.
        if (t >= step) load_tile(t - step, buf ^ 1);
        asm volatile("cp.async.commit_group;" ::: "memory");
        Vec x[2], y[2], s[2];
        float coeff[2], pre[2][2];
        Vec packed[2];
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            int r = t+h*8;
            if constexpr (!StageGrad) packed[h] = Grad[r*4+lane];
            if constexpr (DG == 12) {
                // One aligned pair covers three consecutive 8-channel
                // vectors. Round both gates once and select each half's
                // gate as the high two bytes of an FP32 word. Byte 4
                // comes from the zero operand, so the low bytes vanish.
                float2 pair = *reinterpret_cast<const float2*>(Pre + r*(K/DG) + (ks/24)*2);
                uint gates = bfpack(pair.x, pair.y);
                pre[h][0] = __uint_as_float(__byte_perm(gates, 0, ks%24 >= 12 ? 0x3244 : 0x1044));
                pre[h][1] = __uint_as_float(__byte_perm(gates, 0, ks%24 >= 8 ? 0x3244 : 0x1044));
            } else {
                // Each vector is covered by exactly one gate. In the
                // 64-channel layout all lanes share the same gate.
                uint group = DG == 64 ? k/DG : ks/DG;
                pre[h][0] = Pre[r*(K/DG)+group];
            }
        }
        if constexpr (DG != 12) {
            // Round the two gates together, then widen them exactly.
            float2 p = fp(bfpack(pre[0][0], pre[1][0]));
            pre[0][0] = pre[0][1] = p.x;
            pre[1][0] = pre[1][1] = p.y;
        }
        uint g[2][3];
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            x[h] = tiles[buf].x[h][threadIdx.x];
            s[h] = tiles[buf].skip[h][threadIdx.x];
            y[h] = tiles[buf].dy[h][threadIdx.x];
            if constexpr (StageGrad) packed[h] = grad[buf][h][threadIdx.x];
            coeff[h] = __uint_as_float(packed[h].x[3]);
            #pragma unroll
            for (int c = 0; c < 3; ++c)
                g[h][c] = packed[h].x[c];
        }
        buf ^= 1;
        // Seed the accumulators with the direct mix derivative, just
        // as in the Triton dot. Skip the last eight padding columns.
        Vec out[2];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float a[4] = {};
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                float2 v = fp(y[h].x[j]);
                float l = pre[h][j/2];
                a[2*h] = l*v.x;
                a[2*h+1] = l*v.y;
            }
            mma(a, g[0][0], g[1][0], g[0][1], g[1][1], w[j][0], w[j][1]);
            asm("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3])
                : "r"(g[0][2]), "r"(g[1][2]), "r"(w[j][2]));
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                float2 u = fp(x[h].x[j]), b = fp(s[h].x[j]);
                float a0 = a[2*h];
                float a1 = a[2*h+1];
                out[h].x[j] = bfpack((a0-coeff[h]*u.x)+b.x, (a1-coeff[h]*u.y)+b.y);
            }
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            *reinterpret_cast<Vec*>(Dx+(t+h*8)*K+ks) = out[h];
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            // Transpose the same fragments in registers for X.T @ Grad.
            #pragma unroll
            for (int c = 0; c < 3; ++c)
                mma(dw[j][c], trans(x[0].x[2*j]), trans(x[0].x[2*j+1]),
                    trans(x[1].x[2*j]), trans(x[1].x[2*j+1]), trans(g[0][c]), trans(g[1][c]));
        }
    }
    // The 8-column projection and 16-column U gradient are contiguous.
    // Each lane owns an aligned FP32 pair in both matrices. SM90 adds
    // the pair in one instruction with independent per-component atomics.
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        #pragma unroll
        for (int c = 0; c < 3; c++) {
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                int channel = kr+4*j+h*2;
                int index = (c ? K*8+channel*16+(c-1)*8 : channel*8);
                atomicAdd(reinterpret_cast<float2*>(Dw+index+lane*2),
                          make_float2(dw[j][c][2*h], dw[j][c][2*h+1]));
            }
        }
    }
}
"""


@lru_cache(maxsize=16)
def _warp_dx_kernel(device, width, group_width):
    try:
        import cupy
    except ImportError:
        return None
    source = f"#define D {width}\n#define DG {group_width}\n" + _MORE_DX_SOURCE
    kernel = cupy.RawKernel(source, "more_dx", options=("--std=c++17",))
    try:
        kernel.compile()
    except cupy.cuda.compiler.CompileException:
        return None
    return kernel


def _launch_warp_dx(kernel, x, grad, weights, skip, dy, pre, dx, dw):
    # Four 128-thread blocks fit per SM. Balance token reductions
    # across one full wave to minimize dW atomics. Bound the per-block
    # work for very short or long sequences to 128–2048 tokens.
    m = grad.shape[0]
    blocks = x.shape[-1] // 32
    sms = device_properties(x.device).multi_processor_count
    per_wave = max(1, (4 * sms) // blocks)
    waves = triton.cdiv(m, 2048 * per_wave)
    splits = min(m // 128, per_wave * waves)

    ptrs = tuple(v.data_ptr() for v in (x, grad, weights, skip, dy, pre, dx, dw))
    launch_cupy_typed(kernel, x.device, (blocks, splits), 128, "Q" * 8 + "i", ptrs + (m,))


_GATE_GRAD_SOURCE = r"""
#include <cuda_bf16.h>

// Four FP32 channels fill a 128-bit load. Each thread keeps eight
// such vectors for V and another eight for dV.
constexpr int Vec = 4;
constexpr int Lanes = Groups / Vec;
constexpr int Rows = Groups == 16 ? 2 : 1;
static_assert(Groups == 16 || Groups == 32 || Groups == 64);
static_assert(Chunk % Rows == 0);
constexpr int C = Groups * 4;
constexpr unsigned Mask = 0xffffffffu;

__device__ __forceinline__ float sum8(float a) {
    #pragma unroll
    for (int i=4; i>0; i >>= 1)
        a += __shfl_xor_sync(Mask, a, i);
    return a;
}

// For each set bit the partner lane holds our rank in its upper half.
// G64 permutes ranks in registers, smaller tiles use the packed copy.
constexpr int RankMask = Groups == 64 ? (FuseOffsets ? 7 : 0) : PackedMask;

// Distribute the eight rank sums over lanes. Each shuffle exchanges one
// partial per pair and reduces the width of the remaining rank vector.
__device__ __forceinline__ float rank_reduce(float *a, int lane) {
    #pragma unroll
    for (int i=4; i>0; i >>= 1) {
        #pragma unroll
        for (int j=0; j<i; ++j) {
            if (i & RankMask) {
                a[j] += __shfl_xor_sync(Mask, a[j+i], i);
            } else {
                float lo = a[j], hi = a[j+i];
                float other = __shfl_xor_sync(Mask, (lane & i) ? lo : hi, i);
                a[j] = ((lane & i) ? hi : lo) + other;
            }
        }
    }
    float v = a[0];
    v += __shfl_xor_sync(Mask, v,8);
    if constexpr (Rows == 1) v += __shfl_xor_sync(Mask, v,16);
    return v;
}

template<class T>
struct __align__(sizeof(T)*Vec) Row { T x[Vec]; };

// The two MMAs for each 32-channel strip produce four consecutive
// coefficients for each of two tokens per lane. Store both float4s in
// the same order as the incoming gate gradients.
__device__ __forceinline__ void offsets8(
    float out[8][132], const unsigned v[8][136], const float* z, int lane
) {
    int l = lane % 4, c = lane / 4;
    unsigned b0 = mma_operand(z[c*8+l]), b1 = mma_operand(z[c*8+l+4]);
    #pragma unroll
    for (int n = 0; n < 128; n += 32) {
        int col = n + 4*c;
        Row<unsigned> lo = *reinterpret_cast<const Row<unsigned>*>(&v[l][col]);
        Row<unsigned> hi = *reinterpret_cast<const Row<unsigned>*>(&v[l+4][col]);
        Row<float> x = {}, y = {};
        #pragma unroll
        for (int i = 0; i < 4; i += 2) {
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(x.x[i]), "+f"(y.x[i]), "+f"(x.x[i+1]), "+f"(y.x[i+1])
                : "r"(lo.x[i]), "r"(lo.x[i+1]), "r"(hi.x[i]), "r"(hi.x[i+1]),
                  "r"(b0), "r"(b1));
        }
        *reinterpret_cast<Row<float>*>(&out[2*l][col]) = x;
        *reinterpret_cast<Row<float>*>(&out[2*l+1][col]) = y;
    }
}

extern "C" __global__
#if FuseOffsets
__launch_bounds__(64, 8)
#endif
void more_gate_grad(
    const float * __restrict__ common, const float * __restrict__ z,
    const float * __restrict__ packed, const float * __restrict__ scales, const float * __restrict__ alpha,
    const Row<float> * __restrict__ gates, const Row<__nv_bfloat16> * __restrict__ pre,
    const Row<float> * __restrict__ post, float * __restrict__ dc, float * __restrict__ dz,
    float * __restrict__ parts, const float * __restrict__ coeff,
    int m, float eps, float gate_eps)
{
    // Each token spans Groups threads. Two tokens share a warp at
    // G=16, while two warps split a single token at G=64.
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    int col = Rows == 2 ? tid % 16 : tid;
    int r = lane % 8, s = col / Lanes;
    // Adjacent blocks share the same token tile and its projection rows.
    int job = blockIdx.y * gridDim.x + blockIdx.x;
    int tile = job / 2, map = job % 2;
    __shared__ float partial[2][Chunk][8], ds_pair[2], da_pair[2];
    __shared__ float norm[Chunk][8], invs[Chunk], feature[Chunk][8];
    __shared__ Row<float> base[Chunk], dbase[Chunk];
    // Split read and write at compile time: their incoming gradients
    // have different dtypes. A warp takes just one uniform branch.
    #pragma unroll
    for (int side = 0; side < 2; ++side) {
        if (side != map) continue;
        constexpr int Extra = PackedMask ? 2 : 0;
        const Row<float>* vv = reinterpret_cast<const Row<float>*>(packed + (side+Extra)*9*C);
        float scale = scales[side], a = alpha[side], amp = side ? 0.5f : 1.f;
        Row<float> v[8], dv[8] = {}, db = {};
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = vv[k*Groups+col];
        // Swap G64 register pairs once per tile, after coalesced loads.
        // v[k] then contains the weights for rank k ^ (r & RankMask).
        #pragma unroll
        for (int i = 1; i < 8; i *= 2) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (Groups == 64 && (i & RankMask) && !(k & i) && (r & i)) {
                    Row<float> tmp = v[k];
                    v[k] = v[k+i];
                    v[k+i] = tmp;
                }
            }
        }
        constexpr int Warps = (Groups + 31) / 32;
        __shared__ __align__(16) float product[Warps][8][132];
        __shared__ __align__(16) unsigned mat[Warps][8][136];
        static_assert(!FuseOffsets || (Groups >= 32 && Chunk % 8 == 0));
        // The coefficient MMA consumes the original rank order.
        if constexpr (FuseOffsets) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                #pragma unroll
                for (int i = 0; i < Vec; ++i)
                    mat[warp][k ^ (r & RankMask)][lane*Vec+i] = mma_operand(v[k].x[i]);
            }
        }
        if constexpr (Groups == 64) {
            // Load all four projection values together for each token.
            // Both warps can then broadcast their columns from shared memory.
            static_assert(Groups != 64 || Chunk == Groups);
            base[tid] = reinterpret_cast<const Row<float>*>(common)[(tile*Chunk+tid)*2 + side];
            // Share each token between the two warps. Keep the tree sum
            // for dZ and dV, and reconstruct the exact forward FMA order
            // for d_alpha without storing a second latent in global memory.
            static_assert(Chunk % 8 == 0);
            #pragma unroll
            for (int k = 0; k < Chunk; k += 8) {
                int j = k + tid/8;
                float h = z[((tile*Chunk+j)*2+side)*8+r];
                if constexpr (FuseOffsets) {
                    float ss = 0;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float v_i = __shfl_sync(Mask, h, i, 8);
                        ss = __fmaf_rn(v_i, v_i, ss);
                    }
                    feature[j][r] = h*rsqrtf(ss*.125f+eps);
                }
                float inv = rsqrtf(sum8(h*h)*.125f+eps);
                if (!r) invs[j] = inv;
                norm[j][r] = h*inv;
            }
            __syncthreads();
        }
        float da = 0, ds = 0;
        #pragma unroll 4
        for (int j = 0; j < Chunk; j += Rows) {
            if constexpr (FuseOffsets) {
                if (j % 8 == 0) {
                    // Finish consuming the previous eight rows before reuse.
                    __syncwarp();
                    const float* z8 = Groups == 64 ? feature[j] : coeff + (side*m+tile*Chunk+j)*8;
                    offsets8(product[warp], mat[warp], z8, lane);
                    __syncwarp();
                }
            }
            int row = tile * Chunk + j + (Rows == 2 ? tid / 16 : 0);
            int off = row * Groups + col;
            int iz = (row*2+side)*8 + r, ic = (row*2+side)*4+s;
            Row<float> g = gates[side*m*Groups + off];
            Row<float> dg;
            if (side == 0) {
                Row<__nv_bfloat16> u = pre[off];
                #pragma unroll
                for (int i = 0; i < Vec; ++i) dg.x[i] = __bfloat162float(u.x[i]);
            } else dg = post[off];
            float h, inv;
            if constexpr (Groups != 64) {
                h = z[iz];
                inv = rsqrtf(sum8(h*h)*.125f+eps);
                h *= inv;
            }
            float dl[Vec], dcommon = 0;
            #pragma unroll
            for (int i = 0; i < Vec; ++i) {
                float t = g.x[i]-gate_eps;
                dl[i] = dg.x[i]*t*(1.f - amp*t);
                db.x[i] += dl[i];
                dcommon += dl[i];
            }
            if constexpr (Groups >= 32) {
                // Contract d_alpha against the FP32 coefficient product.
                const float* src = FuseOffsets ? &product[warp][j%8][lane*Vec]
                                               : coeff + (side*m*Groups+off)*Vec;
                Row<float> offset = *reinterpret_cast<const Row<float>*>(src);
                #pragma unroll
                for (int i = 0; i < Vec; ++i) da += dl[i]*offset.x[i];
            }
            // Each dlogit vector feeds both the outer product for dV and
            // the matrix-vector product for the latent gradient.
            // Wide tiles already have every rank in shared memory.
            // Broadcast from there to free the shuffle path for dZ.
            float sums[8] = {};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float zk = Groups == 64 ? norm[j][k] : __shfl_sync(Mask, h, k, 32 / Rows);
                #pragma unroll
                for (int i = 0; i < Vec; ++i) {
                    dv[k].x[i] += zk*dl[i];
                    sums[k] += v[k].x[i]*dl[i];
                }
            }
            float grad = rank_reduce(sums, lane);
            float d;
            if constexpr (Groups == 16) {
                d = dcommon + __shfl_xor_sync(Mask, dcommon, 2);
                d += __shfl_xor_sync(Mask, d, 1);
            } else {
                d = sum8(dcommon);
            }
            if constexpr (Groups == 64) {
                d += __shfl_xor_sync(Mask, d, 8);
                if (lane < 8) partial[warp][j][r] = grad;
            } else {
                float dot = sum8(grad*h);
                if constexpr (Groups == 16) da += dot;
                if (col < 8) dz[iz] = (grad - h*(dot*.125f))*inv*a;
            }
            ds += d*(Groups == 64 ? base[j].x[s] : common[ic]);
            if (tid % Lanes == 0) {
                if constexpr (Groups == 64) dbase[j].x[s] = d*scale;
                else dc[ic] = d*scale;
            }
        }
        if constexpr (Groups >= 32) {
            da = sum8(da);
            da += __shfl_xor_sync(Mask, da, 8);
        }
        da += __shfl_xor_sync(Mask, da, 16);
        if constexpr (Groups == 64) {
            // Exchange latent gradients once per tile. Each eight-lane
            // group now handles a different token and sums both warps
            // before differentiating the latent RMS normalization.
            ds += __shfl_xor_sync(Mask, ds, 16);
            if (!lane) {
                ds_pair[warp] = ds;
                da_pair[warp] = da;
            }
            __syncthreads();
            // Both warps contributed columns. Commit one float4 per token.
            reinterpret_cast<Row<float>*>(dc)[(tile*Chunk+tid)*2 + side] = dbase[tid];
            #pragma unroll
            for (int k = 0; k < Chunk; k += 8) {
                int j = k + tid/8;
                int iz = ((tile*Chunk+j)*2+side)*8+r;
                float h = norm[j][r], inv = invs[j];
                float grad = partial[0][j][r] + partial[1][j][r];
                float dot = sum8(grad*h);
                dz[iz] = (grad - h*(dot*.125f))*inv*a;
            }
            ds = ds_pair[0] + ds_pair[1];
            da = da_pair[0] + da_pair[1];
        } else {
            if constexpr (Rows == 2) {
                // Merge the two token accumulators for each parameter
                // before the lower half of the warp writes them out.
                ds += __shfl_xor_sync(Mask, ds, 4);
                #pragma unroll
                for (int i = 0; i < Vec; ++i)
                    db.x[i] += __shfl_xor_sync(Mask, db.x[i], 16);
            }
            ds += __shfl_xor_sync(Mask, ds, 8);
            ds += __shfl_xor_sync(Mask, ds, 16);
        }
        // Same partial layout as the Triton path, including the two scalar tails.
        auto out = reinterpret_cast<Row<float>*>(parts + (tile*2 + side)*9*C);
        if (Rows == 1 || tid < Groups) out[8*Groups+tid] = db;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            #pragma unroll
            for (int i = 0; i < Vec; ++i) {
                if constexpr (Rows == 2)
                    dv[k].x[i] += __shfl_xor_sync(Mask, dv[k].x[i], 16);
                dv[k].x[i] *= a;
            }
            if (Rows == 1 || tid < Groups) out[k*Groups+tid] = dv[k];
        }
        int tiles = m/Chunk;
        if (!tid) {
            parts[(18*C+side)*tiles+tile] = ds;
            parts[(18*C+side+2)*tiles+tile] = da;
        }
    }
}
"""


@lru_cache(maxsize=16)
def _gate_grad_warp(device, groups, chunk, fuse_offsets):
    """Compile a one- or two-warp FP32 gate reduction for full, paired tiles."""
    try:
        import cupy
    except ImportError:
        return None
    src = (f"#define Groups {groups}\n#define Chunk {chunk}\n"
           f"#define PackedMask {_PACKED_RANK_MASK.get(groups, 0)}\n"
           f"#define FuseOffsets {int(fuse_offsets)}\n" + _GATE_OPERAND + _GATE_GRAD_SOURCE)
    kernel = cupy.RawKernel(src, "more_gate_grad", options=("--std=c++17",))
    try:
        kernel.compile()
    except cupy.cuda.compiler.CompileException:
        return None
    return kernel, fuse_offsets


def _launch_gate_grad_warp(compiled, tiles, groups, common, z, packed, scales, alpha, gates, dpre,
                           dpost, dc, dz, parts, m, norm_eps, gate_eps, normalized):
    tensors = (common, z, packed, scales, alpha, gates, dpre, dpost, dc, dz, parts)
    # With many groups, millions of terms can cancel in d_alpha. Reuse
    # the small normalized latent to compute the reference FP32 offsets.
    # With fewer groups, reuse the dot from the latent RMS adjoint.
    kernel, fused = compiled
    coeff = normalized if fused else None
    if groups >= 32 and not fused:
        if normalized is None:
            normalized = torch.nn.functional.rms_norm(z.view(m, 2, 8), (8,), eps=norm_eps).transpose(0, 1)
        # Packed has eight coefficient rows and one bias row per side.
        # Expose both matrices in one view, skipping the bias at each stride.
        width = 4 * groups
        coeffs = packed.as_strided((2, 8, width), (packed.stride(0), width, 1))
        with torch.autocast(device_type=z.device.type, enabled=False):
            coeff = torch.bmm(normalized, coeffs)
    args = tuple(t.data_ptr() for t in tensors) + (0 if coeff is None else coeff.data_ptr(), m, norm_eps, gate_eps)
    launch_cupy_typed(kernel, common.device, (tiles, 2), max(32, groups), "Q" * 12 + "iff", args)

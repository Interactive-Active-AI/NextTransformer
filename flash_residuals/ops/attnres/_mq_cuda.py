"""Warp-specialized CUDA C++ kernels for multi-query and channel-grouped depth attention.

Compiled lazily via CuPy NVRTC (`sm_80+` and `sm_90` persistent `cp.async` paths) and
launched directly onto PyTorch's active raw CUDA stream. Pure-CPU safe at import time.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from flash_residuals.ops.common._launch import current_raw_stream, launch_cupy_words


def _get_cupy():
    """Return the `cupy` module for NVRTC compilation and driver launches, or `None` if unavailable."""
    try:
        import cupy as cp
    except ImportError:
        return None
    return cp


# Each thread loads one or two aligned BF16 vectors. The second vector
# halves the number of warp reductions per row for widths divisible by 512.
# Warp 0 combines the partials and computes the softmax in groups of
# eight lanes. The CTA needs two barriers regardless of history length.
_WARP_FORWARD = r"""
#include <cuda_bf16.h>
struct Sources {
    const uint4 *p[S];
};
union Vec {
    uint4 words[VECS];
    __nv_bfloat162 v[4 * VECS];
    __device__ Vec() {}
};
#if PIPE
template<int Begin, int End, int First = 0, int Last = VECS>
__device__ __forceinline__ void request(
    uint4 stage[][VECS][WARPS * 32], const Sources &srcs, int row
) {
    constexpr int NT = WARPS * 32;
    static_assert((End - Begin) * (Last - First) <= 16, "too many copies per group");
    int tid = threadIdx.x;
    #pragma unroll
    for (int s = Begin; s < End; ++s) {
        #pragma unroll
        for (int j = First; j < Last; ++j) {
            unsigned smem = __cvta_generic_to_shared(&stage[s][j][tid]);
            const uint4 *p = srcs.p[s] + (row * VECS + j) * NT + tid;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem), "l"(p) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
#endif

// With two vectors per lane, cap the register budget to keep at least
// twelve warps resident for long histories. Shorter histories fit more.
extern "C" __global__ void
#if VECS == 2
__launch_bounds__(WARPS * 32, (S <= 5 ? 15 : 12) / WARPS)
#elif S % 2 == 0 && Q == 1
__launch_bounds__(WARPS * 32, 2)
#elif S % 2 == 0 && S >= 6
__launch_bounds__(WARPS * 32, 144 / (WARPS * S))
#endif
warp_forward(
    SOURCE_ARGS, const float4 *queries, float *weights, float *rstd,
    uint4 *out, int rows, float eps, float *logits
) {
    constexpr unsigned FULL = 0xffffffff;
    constexpr int NT = WARPS * 32;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    Sources srcs = {{SOURCE_LIST}};
    float4 query[Q][2 * VECS];
#if PIPE
    // Each thread reads back its own 16-byte slots. Keep the first
    // part in registers and reload the rest after computing softmax.
    constexpr int EARLY = S - LATE;
    // Long QKV rows keep one complete stripe live through softmax.
    // The second stripe stays in shared memory until the first is mixed.
    constexpr bool STRIPED = Q == 3 && S > 8;
    static_assert(!STRIPED || VECS == 2);
    __shared__ uint4 stage[S][VECS][NT];
    request<0, EARLY>(stage, srcs, blockIdx.x);
    request<EARLY, S>(stage, srcs, blockIdx.x);
#else
    Vec values[S];
    int index = blockIdx.x * NT * VECS + tid;
    #pragma unroll
    for (int s = 0; s < S; ++s) {
        #pragma unroll
        for (int j = 0; j < VECS; ++j)
            values[s].words[j] = srcs.p[s][index + j * NT];
    }
#endif
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
        #pragma unroll
        for (int j = 0; j < VECS; ++j) {
            int k = ((q * VECS + j) * NT + tid) * 2;
            query[q][2*j] = queries[k];
            query[q][2*j+1] = queries[k+1];
        }
    }

#if PIPE && Q == 3 && S >= 8 && WARPS <= 3
    // The three query vectors would otherwise remain live across the
    // output mix, forcing spills when staging five or six sources early.
    // Each thread caches and reloads only its own channels.
    constexpr int CACHED = STRIPED ? 1 : 2;
    __shared__ float4 cached[CACHED][2 * VECS][NT];
    #pragma unroll
    for (int q = 0; q < CACHED; ++q) {
        #pragma unroll
        for (int k = 0; k < 2 * VECS; ++k)
            cached[q][k][tid] = query[q][k];
    }
#endif
    constexpr int STRIDE = S <= 8 ? 8 : S;
    constexpr int LANES = S <= 1 ? 1 : S <= 2 ? 2 : S <= 4 ? 4 : S <= 8 ? 8 : 16;
    __shared__ float partial[WARPS][4 * STRIDE];
    __shared__ float coeff[4 * STRIDE];
#if PIPE
    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        int index = row * NT * VECS + tid;
#if Q == 3 && S >= 8 && WARPS <= 3
        #pragma unroll
        for (int q = 0; q < CACHED; ++q) {
            #pragma unroll
            for (int k = 0; k < 2 * VECS; ++k) {
                float4 &v = query[q][k];
                unsigned addr = __cvta_generic_to_shared(&cached[q][k][tid]);
                asm volatile("ld.volatile.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                             : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
            }
        }
#endif
        Vec values[S];
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        #pragma unroll
        for (int s = 0; s < S; ++s) {
            #pragma unroll
            for (int j = 0; j < VECS; ++j)
                values[s].words[j] = stage[s][j][tid];
        }
        if (row + gridDim.x < rows) {
            if constexpr (STRIPED)
                request<0, S, 0, 1>(stage, srcs, row + gridDim.x);
            else
                request<0, EARLY>(stage, srcs, row + gridDim.x);
        }
#else
    {
        int row = blockIdx.x;
#endif
        #pragma unroll
        for (int s = 0; s < S; ++s) {
            float accum[Q+1] = {};
            #pragma unroll
            for (int i = 0; i < 4 * VECS; ++i) {
                float2 x = __bfloat1622float2(values[s].v[i]);
                accum[0] += x.x * x.x;
                accum[0] += x.y * x.y;
                #pragma unroll
                for (int q = 0; q < Q; ++q) {
                    float4 v = query[q][i/2];
                    accum[q+1] += (i % 2 == 0 ? v.x : v.z) * x.x;
                    accum[q+1] += (i % 2 == 0 ? v.y : v.w) * x.y;
                }
            }
            // Partition the reduction across lanes. Exchange the half of
            // the statistics which is being accumulated by each partner.
#if S == 1
            // With a single source the softmax is one for every query.
            // Only the sum of squares contributes to the output.
            float sum = accum[0];
#elif Q==3
            float a = (lane & 1) ? accum[1] : accum[0];
            float b = (lane & 1) ? accum[3] : accum[2];
            a += __shfl_xor_sync(FULL, (lane & 1) ? accum[0] : accum[1], 1);
            b += __shfl_xor_sync(FULL, (lane & 1) ? accum[2] : accum[3], 1);
            float sum = (lane & 2) ? b : a;
            sum += __shfl_xor_sync(FULL, (lane & 2) ? a : b, 2);
#else
            float sum = (lane & 1) ? accum[1] : accum[0];
            sum += __shfl_xor_sync(FULL, (lane & 1) ? accum[0] : accum[1], 1);
#endif
            #pragma unroll
            for (int i = S == 1 ? 1 : Q+1; i < 32; i <<= 1)
                sum += __shfl_xor_sync(FULL, sum, i);
            if (lane <= (S == 1 ? 0 : Q)) partial[warp][STRIDE * lane + s] = sum;
        }
        __syncthreads();
#if S == 1
        // Every warp can finish this scalar, saving the second barrier.
        float ms = 0.f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w)
            ms += partial[w][0];
        float r = rsqrtf(ms * (1.f / (NT*8*VECS)) + eps);
        if (tid == 0) rstd[row] = r;
        if (tid < Q) {
            weights[row*Q + tid] = 1.f;
            // The sole logit after subtracting the row maximum is zero.
            if (logits) logits[row*Q + tid] = 0.f;
        }
        Vec normalized;
        #pragma unroll
        for (int i = 0; i < 4 * VECS; ++i) {
            float2 x = __bfloat1622float2(values[0].v[i]);
            normalized.v[i] = __floats2bfloat162_rn(x.x * r, x.y * r);
        }
        #pragma unroll
        for (int q = 0; q < Q; ++q) {
            #pragma unroll
            for (int j = 0; j < VECS; ++j)
                out[(q * rows * VECS + j) * NT + index] = normalized.words[j];
        }
#else
#if S <= 8
        // One warp holds RMS and all query projections for short histories.
        if (warp == 0) {
            int s = lane % 8;
            int q = (lane / 8) - 1;
            int col = lane;
            bool live = s < S && q < Q;
            bool write = live;
#else
        // Longer histories use one query per warp. Each warp reduces
        // the inverse RMS in its low half. Only warp zero writes it.
        for (int j = warp; j < Q; j += WARPS) {
            int s = lane % 16;
            int q = lane < 16 ? -1 : j;
            int col = (q + 1) * STRIDE + s;
            bool live = s < S;
            bool write = live && (q >= 0 || j == 0);
#endif
            float sum = 0.f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w)
                if (live) sum += partial[w][col];
            float ms = __shfl_sync(FULL, sum, s);
            float r = rsqrtf(ms * (1.f / (NT*8*VECS)) + eps);
            float logit = live ? sum * r : -__int_as_float(0x7f800000);
            float high = logit;
            #pragma unroll
            for (int i = LANES / 2; i > 0; i >>= 1)
                high = fmaxf(high, __shfl_xor_sync(FULL, high, i));
            float expval = live ? __expf(logit - high) : 0.f;
            float den = expval;
            #pragma unroll
            for (int i = LANES / 2; i > 0; i >>= 1)
                den += __shfl_xor_sync(FULL, den, i);
            float weight = live ? __fdividef(expval, den) : 0.f;
            if (write) {
                coeff[col] = q < 0 ? r : weight;
                if (q < 0) rstd[s * rows + row] = r;
                else {
                    weights[(s * rows + row) * Q + q] = weight;
                    if (logits) logits[(row * Q + q) * S + s] = logit;
                }
            }
        }
        __syncthreads();
#if PIPE
        if constexpr (!STRIPED) {
            // Shorter rows retain both stripes of the early sources.
            #pragma unroll
            for (int s = EARLY; s < S; ++s) {
                #pragma unroll
                for (int j = 0; j < VECS; ++j)
                    values[s].words[j] = stage[s][j][tid];
            }
            if (row + gridDim.x < rows)
                request<EARLY, S>(stage, srcs, row + gridDim.x);
        }
#endif
        // Mix one output stripe at a time on long QKV reads. Both
        // stripes use the same coefficients in the same source order.
        constexpr int CHUNK = PIPE && Q == 3 ? 1 : VECS;
        #pragma unroll
        for (int base = 0; base < VECS; base += CHUNK) {
#if PIPE
            if (STRIPED && base == 1) {
                #pragma unroll
                for (int s = 0; s < S; ++s)
                    values[s].words[1] = stage[s][1][tid];
                if (row + gridDim.x < rows)
                    request<0, S, 1, 2>(stage, srcs, row + gridDim.x);
            }
#endif
            float2 y[Q][4 * CHUNK] = {};
            #pragma unroll
            for (int s = 0; s < S; ++s) {
                float r = coeff[s];
                #pragma unroll
                for (int i = 0; i < 4 * CHUNK; ++i) {
                    float2 x = __bfloat1622float2(values[s].v[4*base + i]);
                    float2 k = __bfloat1622float2(__floats2bfloat162_rn(x.x * r, x.y * r));
                    #pragma unroll
                    for (int q = 0; q < Q; ++q) {
                        float w = coeff[STRIDE * (q+1) + s];
                        y[q][i].x += k.x * w;
                        y[q][i].y += k.y * w;
                    }
                }
            }
            #pragma unroll
            for (int q = 0; q < Q; ++q) {
                Vec packed;
                #pragma unroll
                for (int i = 0; i < 4 * CHUNK; ++i)
                    packed.v[i] = __floats2bfloat162_rn(y[q][i].x, y[q][i].y);
                #pragma unroll
                for (int j = 0; j < CHUNK; ++j)
                    out[(q * rows * VECS + base + j) * NT + index] = packed.words[j];
            }
        }
#endif
    }
}
"""


@lru_cache(maxsize=64)
def _warp_forward_kernel(s: int, q: int, warps: int, vecs: int, late: int):
    cp = _get_cupy()
    if cp is None:
        return None
    params = ", ".join(f"const uint4 *p{i}" for i in range(s))
    pointers = ", ".join(f"p{i}" for i in range(s))
    code = _WARP_FORWARD.replace("SOURCE_ARGS", params).replace("SOURCE_LIST", pointers)
    options = (
        f"-DS={s}",
        f"-DQ={q}",
        f"-DWARPS={warps}",
        f"-DVECS={vecs}",
        f"-DPIPE={int(late >= 0)}",
        f"-DLATE={late}",
        "--std=c++17",
    )
    return cp, cp.RawKernel(code, "warp_forward", options=options)


def _try_warp_forward(srcs, queries, weights, rstd, out, m: int, eps: float):
    """Launch the full-width normalized-value CUDA forward kernel when preconditions hold."""
    q, _, d = queries.shape
    if not (q in (1, 3) and 1 <= len(srcs) <= 10 and d >= 1024 and d % 256 == 0):
        return False, None
    major = torch.cuda.get_device_capability(queries.device)[0] if torch.version.cuda else 0
    if major < 8:
        return False, None
    # Contiguous storage may still begin at a non-vector-aligned offset.
    ptrs = tuple(x.data_ptr() for x in (*srcs, queries, weights, rstd, out))
    if any(ptr % 16 for ptr in ptrs):
        return False, None
    vecs = 2 if d % 512 == 0 else 1
    warps = d // (256 * vecs)
    # Keep the single-row kernel on short histories. On longer rows
    # pipeline the next block of sources and reuse the query registers.
    late = -1
    if m >= 4096 and major == 9 and vecs == 2:
        if q == 1 and len(srcs) > 8:
            late = 3
        elif q == 3 and len(srcs) >= 8 and warps <= 3:
            # Split the initial copies into groups of at most 16 vectors.
            # Above eight sources, subsequent copies use channel stripes.
            late = len(srcs) - (6 if len(srcs) == 8 else 5)
        elif q == 3 and 6 <= len(srcs) <= 8:
            late = len(srcs) - (4 if len(srcs) < 8 else 3)
    entry = _warp_forward_kernel(len(srcs), q, warps, vecs, late)
    if entry is None:
        return False, None
    cp, kernel = entry
    stream = current_raw_stream(queries.device)
    # One additional FP32 scalar per source and query lets backward
    # evaluate the RMS projection without materializing a full dK row.
    save_logits = m >= 1024 and major == 9
    logits = queries.new_empty((m, q, len(srcs))) if save_logits else None
    args = (*ptrs, m, cp.float32(eps).view(cp.uint32), logits.data_ptr() if save_logits else 0)
    blocks = m
    if late >= 0:
        sms = torch.cuda.get_device_properties(queries.device).multi_processor_count
        blocks = min(m, sms * (12 // warps))
    launch_cupy_words(cp, kernel, blocks, warps * 32, args, stream)
    return True, logits


# Persistent full-width backward on sm_90. Recompute normalized keys from
# the original sources and accumulate query gradients across rows in FP32.
_NORM_BACKWARD = r"""
#include <cuda_bf16.h>

struct alignas(16) BFVec { __nv_bfloat16 v[8]; };
struct alignas(16) FVec { float v[8]; };

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int i = 16; i; i >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, i);
    return x;
}
__device__ __forceinline__ float broadcast(float x, int lane) {
    return __shfl_sync(0xffffffff, x, lane);
}

constexpr int NT = D / 8;
constexpr int NW = NT / 32;
constexpr int R = SHARED_GRAD ? 1 : Q;
// Each query gets P adjacent lanes. A single query can use a half-warp
// for dW and the other for the RMS projection. Long QKV rows need all
// three groups of S lanes, so leave those unpadded.
constexpr bool PAD = USE_LOGITS && (Q == 1 || S <= 8);
constexpr int P = PAD ? (S <= 4 ? 4 : S <= 8 ? 8 : 16) : S;

__device__ __forceinline__ void prefetch(BFVec *to, const BFVec *from) {
    unsigned smem = __cvta_generic_to_shared(to);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem), "l"(from) : "memory");
}

extern "C" __global__ __launch_bounds__(NT, BLOCKS_PER_SM)
void norm_backward(POINTERS, const BFVec *__restrict__ grad,
                   const FVec *__restrict__ q, const float *__restrict__ w,
                   const float *__restrict__ inv, FVec *__restrict__ dq, int m, const float *__restrict__ logits
#if EMIT || MERGE
                   , const BFVec *extra_grad, float *factors
#endif
                   ) {
    const BFVec *src[S] = { INPUTS };
    BFVec *dst[S] = { OUTPUTS };
#if ACCUM
    const BFVec *prior[ACCUM] = { PRIOR };
#endif
    int t = threadIdx.x, lane = t & 31, warp = t / 32;
#if USE_LOGITS
    // Alternate buffers so a warp cannot overwrite partials another
    // warp is still reading from the preceding iteration.
    __shared__ float dots[2][NW][(R+1)*P];
    int slot = 0;
#else
    __shared__ float dots[NW][S * R];
    __shared__ float means[NW][S];
#endif

    // Leave space for CTA reductions and, on long QKV rows, a query
    // stripe. Stage the other read's dY together with the row inputs.
    // When merging a deferred read with earlier gradients, the extra
    // query and gradient increase pressure one source sooner.
#if USE_LOGITS && !SHARED_GRAD && Q == 3 && D > 1024 && D <= 1536 && (S >= 7 || (PER_BLOCK && ACCUM && S >= 6))
#define CACHE_QUERY 1
#elif WIDE_MERGE || (MERGE && ACCUM && SHARED_GRAD && Q == 3 && D >= 1792 && S >= 4 && S <= 8)
#define CACHE_QUERY 1
#else
#define CACHE_QUERY 0
#endif
    // Cache the deferred query alongside the last QKV query. Long fixed
    // histories put the BF16 row buffers in dynamic shared memory, leaving
    // room for both FP32 vectors even with eight warps.
#define CACHE_EXTRA (WIDE_MERGE || (CACHE_QUERY && !SHARED_GRAD && PER_BLOCK && ACCUM && S <= 7))
    constexpr bool EXTRA = WIDE_MERGE || (MERGE && !LARGE_BUF &&
                           (R + S + 1 + (CACHE_QUERY + CACHE_EXTRA)*2) * D * 2 <= 46*1024);
#if LARGE_BUF
    extern __shared__ BFVec buf[][NT];
#else
    __shared__ BFVec buf[R + S + EXTRA][NT];
#endif
#if ACCUM
    // Dense gradients normally use two buffers. For long merged rows,
    // reusing each slot after its store frees registers for the dW reduction.
#if LARGE_BUF
    // Dynamic declarations share a base. Leave room for all source
    // and upstream rows, including the optional deferred gradient.
    auto incoming = reinterpret_cast<BFVec (*)[ACCUM][NT]>(buf + R + S + EXTRA);
#else
    extern __shared__ BFVec incoming[][ACCUM][NT];
#endif
#endif
#if MERGE
    if constexpr (EXTRA)
        prefetch(&buf[R+S][t], extra_grad + blockIdx.x * NT + t);
#endif
    #pragma unroll
    for (int j = 0; j < R; ++j)
        prefetch(&buf[j][t], grad + j * m * NT + blockIdx.x * NT + t);
    #pragma unroll
    for (int i = 0; i < S; ++i)
        prefetch(&buf[i+R][t], src[i] + blockIdx.x * NT + t);
#if ACCUM
    asm volatile("cp.async.commit_group;" ::: "memory");
    #pragma unroll
    for (int i = 0; i < ACCUM; ++i)
        prefetch(&incoming[0][i][t], prior[i] + blockIdx.x * NT + t);
#endif
    asm volatile("cp.async.commit_group;" ::: "memory");

    // Leave some sources in shared memory through the dW reduction.
    // A merged read also needs registers for the other read's factors.
    // The compact Q1 path writes at most one dense gradient.
    // Keep its sources live and start all next-row loads before dW,
    // except for long rows with seven or eight warps per CTA.
    constexpr int EARLY = WIDE_MERGE || (MERGE && ACCUM && ONE_STAGE && Q == 3) ?
                          (SHARED_GRAD ? 1 : (S <= 8 ? 4 : 3)) :
                          CACHE_EXTRA && S == 7 ? 5 :
                          EMIT && (D <= 1536 || S <= 7) ? S :
                          Q == 1 && USE_LOGITS && S >= 6 ? 4 :
                          (R == 3 || USE_LOGITS) && S >= 7 ? S - 4 : S;
    int source = lane % P, query_id = lane / P;
    bool active = query_id < Q && source < S;
    float rs_next = lane < S ? inv[lane * m + blockIdx.x] : 0.f;
    float w_next = active ? w[(source * m + blockIdx.x) * Q + query_id] : 0.f;

#if USE_LOGITS
    float logit_next = active ? logits[blockIdx.x * S*Q + query_id*S + source] : 0.f;
#endif
    FVec query[Q], partial[Q] = {};
    #pragma unroll
    for (int j = 0; j < Q; ++j)
        query[j] = q[j * NT + t];

    // Large QKV rows can spill registers if we keep all three
    // query vectors live through the projection. A thread
    // only accesses its own eight channels, so no barrier is needed.
#if CACHE_QUERY
    __shared__ float4 last_query[2][NT];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float *v = query[Q-1].v + 4*h;
        last_query[h][t] = make_float4(v[0], v[1], v[2], v[3]);
    }
#endif

#if EMIT
    // The compact single-query adjoint is (dY, query, dLogit, dValue, mean).
    // Snapshot the short query. A versioned private edge carries dY.
    // Four-token alignment keeps the FP32 factor stride vector aligned.
    // For evolving histories each completed block gets a self-contained
    // factor row. Its private edge may need to expand independently.
    if (blockIdx.x < EMIT)
        reinterpret_cast<FVec *>(factors + blockIdx.x * (D + m * 3))[t] = query[0];
#elif MERGE
    FVec other_q = reinterpret_cast<const FVec *>(factors)[t];
#if CACHE_EXTRA
    __shared__ float4 extra_q[2][NT];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float *v = other_q.v + 4*h;
        extra_q[h][t] = make_float4(v[0], v[1], v[2], v[3]);
    }
#endif
#if PER_BLOCK
    // Evolving histories store a separate contiguous factor row per
    // completed source so each can be expanded during a partial backward.
    int factor_base = (lane / 3) * (D + 3*m) + D + lane%3;
    constexpr int STEP = 3;
    bool valid_factor = lane < 3*MERGE;
#else
    int factor_base = D + lane;
    constexpr int STEP = 3*S;
    bool valid_factor = lane < 3*S;
#endif
    float other_next = valid_factor ? factors[factor_base + blockIdx.x * STEP] : 0.f;
#endif
    for (int row = blockIdx.x; row < m; row += gridDim.x) {
        int off = row * NT + t;
        BFVec dy[R], v[S];
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#if MERGE
        float other = other_next;
        BFVec other_grad;
        if constexpr (EXTRA)
            other_grad = buf[R+S][t];
        else
            other_grad = extra_grad[off];
#endif
        #pragma unroll
        for (int j = 0; j < R; ++j)
            dy[j] = buf[j][t];
        #pragma unroll
        for (int i = 0; i < S; ++i)
            v[i] = buf[i+R][t];
        float rs = rs_next, weight = w_next;
#if USE_LOGITS
        float logit = logit_next;
#endif
        if (row + gridDim.x < m) {
            #pragma unroll
            for (int j = 0; j < R; ++j)
                prefetch(&buf[j][t], grad + j * m * NT + off + gridDim.x * NT);
            #pragma unroll
            for (int i = 0; i < EARLY; ++i)
                prefetch(&buf[i+R][t], src[i] + off + gridDim.x * NT);
#if MERGE
            if (valid_factor)
                other_next = factors[factor_base + (row + gridDim.x) * STEP];
            if constexpr (EXTRA)
                prefetch(&buf[R+S][t], extra_grad + off + gridDim.x * NT);
#endif
#if ACCUM && !ONE_STAGE
            asm volatile("cp.async.commit_group;" ::: "memory");
            #pragma unroll
            for (int i = 0; i < ACCUM; ++i)
                prefetch(&incoming[slot ^ 1][i][t], prior[i] + off + gridDim.x * NT);
#endif
            if constexpr (EARLY == S)
                asm volatile("cp.async.commit_group;" ::: "memory");
            if (lane < S) rs_next = inv[lane * m + row + gridDim.x];
#if USE_LOGITS
            if (active) logit_next = logits[(row + gridDim.x) * S*Q + query_id*S + source];
#endif
            if (active) w_next = w[(source * m + row + gridDim.x) * Q + query_id];
        }
#if USE_LOGITS
        // dW uses rounded BF16 values. The RMS correction uses the
        // unrounded FP32 keys. Reduce both projections at the same time.
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            float r = broadcast(rs, i);
            float sums[R+1] = {};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float key = float(v[i].v[k]) * r;
                float val = float(__float2bfloat16_rn(key));
                float direct = 0.f;
                #pragma unroll
                for (int j = 0; j < R; ++j) {
                    float g = float(dy[j].v[k]);
                    sums[j] += g * val;
                    direct += (SHARED_GRAD ? 1.f : broadcast(weight, j*P+i)) * g;
                }
                sums[R] += direct * key;
            }
#if S == 1
            // The singleton softmax Jacobian vanishes. Keep the direct
            // RMS projection and its original low-to-high shuffle order.
            float d = sums[R];
            #pragma unroll
            for (int k = 1; k < 32; k <<= 1)
                d += __shfl_xor_sync(0xffffffff, d, k);
            if (lane == 0) dots[slot][warp][R*P] = d;
#else
            // Each pair of lanes combines two statistics. With distinct
            // QKV gradients, combine both pairs in groups of four lanes.
            float d = (lane & 1) ? sums[1] : sums[0];
            d += __shfl_xor_sync(0xffffffff, (lane & 1) ? sums[0] : sums[1], 1);
            if constexpr (R == 3) {
                float b = (lane & 1) ? sums[3] : sums[2];
                b += __shfl_xor_sync(0xffffffff, (lane & 1) ? sums[2] : sums[3], 1);
                float a = (lane & 2) ? b : d;
                a += __shfl_xor_sync(0xffffffff, (lane & 2) ? d : b, 2);
                d = a;
            }
            #pragma unroll
            for (int k = R+1; k < 32; k <<= 1)
                d += __shfl_xor_sync(0xffffffff, d, k);
            if (lane <= R) dots[slot][warp][lane*P+i] = d;
#endif
        }
#else
        // Reduce all rounded value projections with a single block barrier.
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            float r = broadcast(rs, i);
            float dot[R] = {};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float val = float(__float2bfloat16_rn(float(v[i].v[k]) * r));
                #pragma unroll
                for (int j = 0; j < R; ++j)
                    dot[j] += val * float(dy[j].v[k]);
            }
            // Exchange paired partials. Even and odd lanes finish one query each.
            if constexpr (R > 1) {
                float d = (lane & 1) ? dot[1] : dot[0];
                d += __shfl_xor_sync(0xffffffff, (lane & 1) ? dot[0] : dot[1], 1);
                #pragma unroll
                for (int k = 2; k < 32; k <<= 1)
                    d += __shfl_xor_sync(0xffffffff, d, k);
                if (lane < 2) dots[warp][lane * S + i] = d;
            }
            if constexpr (R != 2) {
                float d = warp_sum(dot[R-1]);
                if (lane == 0) dots[warp][(R-1)*S + i] = d;
            }
        }
#endif
        __syncthreads();

        // Reload the remaining vectors before reusing their slots for
        // the next row. Each thread only copies and reads its own slots.
        #pragma unroll
        for (int i = EARLY; i < S; ++i)
            v[i] = buf[i+R][t];
        if (EARLY < S && row + gridDim.x < m) {
            #pragma unroll
            for (int i = EARLY; i < S; ++i)
                prefetch(&buf[i+R][t], src[i] + off + gridDim.x * NT);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }

        // Distribute the softmax derivative over Q groups of lanes.
        float dot = 0.f;
#if USE_LOGITS
        // When all three dW vectors and the projection exceed a warp,
        // use a second accumulator in the first S lanes for the latter.
        float projection = 0.f;
        #pragma unroll
        for (int a = 0; a < NW; ++a) {
            if constexpr (S == 1) {
                if (lane == R*P) dot += dots[slot][a][lane];
            } else if constexpr ((R+1)*P > 32) {
                if (lane < R*P) dot += dots[slot][a][lane];
                if (lane < S) projection += dots[slot][a][R*P + lane];
            } else {
                if (lane < (R+1)*P && source < S) dot += dots[slot][a][lane];
            }
        }
        slot ^= 1;
#else
        #pragma unroll
        for (int a = 0; a < NW; ++a)
            dot += lane < S*R ? dots[a][lane] : 0.f;
#endif
        float dw = SHARED_GRAD ? broadcast(dot, source) : dot;
        float dl;
        if constexpr (S == 1) {
            dl = 0.f;
        } else if constexpr (USE_LOGITS && S <= 4) {
            // For short histories form the softmax Jacobian from pairwise
            // differences. This cancels a common dW offset before weighting,
            // even when the probabilities do not sum to exactly one in FP32.
            float diff = 0.f;
            #pragma unroll
            for (int k = 0; k < S; ++k) {
                float w = broadcast(weight, query_id * P + k);
                float d = broadcast(dw, query_id * P + k);
                diff += w * (dw - d);
            }
            dl = weight * diff;
        } else {
            float dot_w = dw * weight;
            if constexpr (PAD) {
                #pragma unroll
                for (int k = P/2; k > 0; k >>= 1)
                    dot_w += __shfl_xor_sync(0xffffffff, dot_w, k);
            } else if constexpr (USE_LOGITS) {
                // Three groups of 9 or 10 lanes fit without padding.
                // Fold each tail into its first eight lanes. Only the
                // leading lane of each group needs a complete reduction.
                float tail = __shfl_down_sync(0xffffffff, dot_w, 8);
                if (source < S - 8) dot_w += tail;
                #pragma unroll
                for (int k = 4; k; k >>= 1)
                    dot_w += __shfl_down_sync(0xffffffff, dot_w, k);
                dot_w = broadcast(dot_w, query_id * S);
            } else {
                dot_w = 0.f;
                #pragma unroll
                for (int i = 0; i < S; ++i)
                    dot_w += broadcast(dw * weight, (query_id < Q ? query_id * S : 0) + i);
            }
            dl = weight * (dw - dot_w);
        }

#if USE_LOGITS
        // The RMS correction projects both terms of dK onto the key.
        // The direct term above already includes weights for distinct
        // gradients. A broadcast gradient only needs their sum here.
        float proj = 0.f, wsum = 0.f;
        #pragma unroll
        for (int j = 0; j < Q; ++j) {
            if constexpr (S > 1) proj += broadcast(dl * logit, j * P + source);
            if constexpr (SHARED_GRAD) wsum += broadcast(weight, j * P + source);
        }
        float direct = (R+1)*P > 32 ? broadcast(projection, source) : broadcast(dot, R*P + source);
        float mean = (proj + (SHARED_GRAD ? wsum : 1.f) * direct) * (1.f / D);

        // Apply inverse RMS once to each scalar coefficient in FP32.
        // Both dQ and the RMS correction can then use the raw channels.
        float inv_source = broadcast(rs, source);
        mean = mean * inv_source * inv_source;
        dl *= inv_source;
        weight *= inv_source;
        wsum *= inv_source;
#if EMIT
#if PER_BLOCK
        if (t < EMIT) {
            float *coeff = factors + t * (D + 3*m) + D + 3*row;
            coeff[0] = dl;
            coeff[1] = wsum;
            coeff[2] = mean;
        }
#else
        if (t < S) {
            float *row_factors = factors + D + row * 3*S;
            row_factors[t] = dl;
            row_factors[S+t] = wsum;
            row_factors[2*S+t] = mean;
        }
#endif
#endif
        #pragma unroll
        for (int i = 0; i < S; ++i) {
#if CACHE_QUERY
            // Load the last vector per source, keeping its registers
            // available for the reduction and for the other sources.
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                float *v = query[Q-1].v + 4*h;
                unsigned addr = __cvta_generic_to_shared(&last_query[h][t]);
                asm volatile("ld.volatile.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                             : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]) : "r"(addr) : "memory");
            }
#endif
            float mu = broadcast(mean, i);
            float wt = broadcast(wsum, i);
            BFVec out;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float x = float(v[i].v[k]);
                float g = SHARED_GRAD ? wt * float(dy[0].v[k]) : 0.f;
                #pragma unroll
                for (int j = 0; j < Q; ++j) {
                    if constexpr (S > 1) {
                        float d = broadcast(dl, j * P + i);
                        partial[j].v[k] += d * x;
                        g += d * query[j].v[k];
                    }
                    if constexpr (!SHARED_GRAD)
                        g += broadcast(weight, j * P + i) * float(dy[j].v[k]);
                }
                // Without a query contribution, keep the value product
                // rounded before the fused RMS subtraction.
                float result = S == 1 ? __fmaf_rn(-x, mu, g) : g - x * mu;
                out.v[k] = __float2bfloat16_rn(result);
            }
#if MERGE
            if (!PER_BLOCK || i < MERGE) {
                float a = broadcast(other, PER_BLOCK ? 3*i : i);
                float b = broadcast(other, PER_BLOCK ? 3*i+1 : S+i);
                float c = broadcast(other, PER_BLOCK ? 3*i+2 : 2*S+i);
#if CACHE_EXTRA
                // The thread that saved this stripe owns both slots.
                // Reload after forming the current QKV contribution.
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float *v = other_q.v + 4*h;
                    unsigned addr = __cvta_generic_to_shared(&extra_q[h][t]);
                    asm volatile("ld.volatile.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]) : "r"(addr) : "memory");
                }
#endif
                BFVec additional;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    // Preserve standalone Q1 FMA order and BF16 rounding.
                    float g = __fmaf_rn(b, float(other_grad.v[k]), __fmul_rn(a, other_q.v[k]));
                    additional.v[k] = __float2bfloat16_rn(g - float(v[i].v[k]) * c);
                }
#if ACCUM
                BFVec prev = incoming[ONE_STAGE ? 0 : (slot ^ 1)][i][t];
#endif
                #pragma unroll
                for (int k = 0; k < 8; k += 2) {
                    auto pair = __halves2bfloat162(additional.v[k], additional.v[k+1]);
#if ACCUM
                    pair = __hadd2(__halves2bfloat162(prev.v[k], prev.v[k+1]), pair);
#endif
                    pair = __hadd2(pair, __halves2bfloat162(out.v[k], out.v[k+1]));
                    out.v[k] = pair.x;
                    out.v[k+1] = pair.y;
                }
            }
#elif ACCUM
            // Round the local gradient before adding it to the incoming
            // BF16 prefix, exactly as in a separate source reduction.
            if (i < ACCUM) {
                // The partial reduction already flipped slot for the next row.
                BFVec prev = incoming[ONE_STAGE ? 0 : (slot ^ 1)][i][t];
                #pragma unroll
                for (int k = 0; k < 8; k += 2) {
                    auto pair = __hadd2(__halves2bfloat162(prev.v[k], prev.v[k+1]),
                                        __halves2bfloat162(out.v[k], out.v[k+1]));
                    out.v[k] = pair.x;
                    out.v[k+1] = pair.y;
                }
            }
#endif
            // The changing last source feeds the next sublayer directly.
            if (!EMIT || (PER_BLOCK && i >= EMIT)) dst[i][off] = out;
#if ACCUM && ONE_STAGE && MERGE
            // Each lane owns its incoming vectors. Refill a slot as soon
            // as its gradient is consumed, overlapping the remaining merges.
            if (i < ACCUM && row + gridDim.x < m)
                prefetch(&incoming[0][i][t], prior[i] + off + gridDim.x * NT);
#endif
        }
#if ACCUM && ONE_STAGE
        if (row + gridDim.x < m) {
#if !MERGE
            #pragma unroll
            for (int i = 0; i < ACCUM; ++i)
                prefetch(&incoming[0][i][t], prior[i] + off + gridDim.x * NT);
#endif
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
#endif
#else
        extern __shared__ float4 scratch[][2][NT];
        FVec dk[S];
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            float r = broadcast(rs, i);
            float dot = 0.f;
            FVec tmp;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float key = float(v[i].v[k]) * r, g = 0.f;
                #pragma unroll
                for (int j = 0; j < Q; ++j) {
                    float d = broadcast(dl, j * S + i);
                    partial[j].v[k] += d * key;
                    g += d * query[j].v[k];
                    g += broadcast(weight, j * S + i) * float(dy[SHARED_GRAD ? 0 : j].v[k]);
                }
                dot += g * key;
                tmp.v[k] = g;
            }
            if (i >= SCRATCH_ROWS) {
                dk[i] = tmp;
            } else {
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                    scratch[i][h][t] = make_float4(tmp.v[h*4], tmp.v[h*4+1], tmp.v[h*4+2], tmp.v[h*4+3]);
            }
            float d = warp_sum(dot);
            if (lane == 0) means[warp][i] = d;
        }
        __syncthreads();

        float mean = 0.f;
        #pragma unroll
        for (int a = 0; a < NW; ++a)
            mean += lane < S ? means[a][lane] : 0.f;
        mean *= 1.f / D;
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            float r = broadcast(rs, i), mu = broadcast(mean, i);
            FVec tmp;
            if (i >= SCRATCH_ROWS) {
                tmp = dk[i];
            } else {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float4 u = scratch[i][h][t];
                    tmp.v[h*4] = u.x;
                    tmp.v[h*4+1] = u.y;
                    tmp.v[h*4+2] = u.z;
                    tmp.v[h*4+3] = u.w;
                }
            }
            BFVec out;
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                out.v[k] = __float2bfloat16_rn(r * (tmp.v[k] - (float(v[i].v[k]) * r) * mu));
            dst[i][off] = out;
        }
#endif
    }
    // A singleton has zero query gradient. Return one zero row
    // directly instead of writing and reducing one row per CTA.
    if (S > 1 || blockIdx.x == 0) {
        #pragma unroll
        for (int j = 0; j < Q; ++j)
            dq[(blockIdx.x * Q + j) * NT + t] = partial[j];
    }
}
"""


@lru_cache(maxsize=128)
def _norm_kernel(s, q, d, shared, device, project, accum, emit=False, merge=False, per_block=False):
    cp = _get_cupy()
    if cp is None:
        return None
    # Keep the tail of dK in registers across the second barrier. The
    # earlier vectors have longer lifetimes and fit better in shared memory.
    register_rows = 4 if q == 1 else (2 if q == 3 and not shared else 0)
    scratch_rows = 0 if s + q <= 7 or project else s - register_rows
    # Larger QKV rows exceed CUDA's static shared memory limit. Projected
    # kernels have no dK scratch, so expand the dynamic staging allocation.
    # Long fixed histories have two more live vectors when merging Q1.
    # Reserve space for its dY, even if there is no incoming prefix.
    wide_merge = bool(
        merge
        and not per_block
        and shared
        and q == 3
        and ((d >= 1536 and s >= 8) or (d >= 1792 and s >= 6))
    )
    buf_bytes = ((1 if shared else q) + s + int(wide_merge)) * d * 2
    large_buf = wide_merge or (project and buf_bytes > 46 * 1024)
    # Long merged QKV rows with five or six warps can spill when
    # double buffering the incoming gradients. Refill slots in place.
    one_stage = shared or (merge > 0 and q == 3 and 1024 < d <= 1536 and s >= 8)
    scratch = (buf_bytes if large_buf else scratch_rows * d * 4) + accum * d * (2 if one_stage else 4)
    # A single source or short single-query read fits in fewer registers. Use the
    # extra occupancy to hide latency in the persistent loop.
    blocks = 2
    if project and (s == 1 or (q == 1 and s <= 3)):
        blocks = (24 if s <= 2 else 18) // (d // 256)
    elif project and not shared and d >= 1792 and s >= 6:
        # At seven or eight warps per CTA, two resident QKV rows would
        # spill the long-lived query and dQ vectors to local memory.
        blocks = 1
    opts = (
        "-std=c++17",
        f"-DS={s}",
        f"-DQ={q}",
        f"-DD={d}",
        f"-DBLOCKS_PER_SM={blocks}",
        f"-DLARGE_BUF={int(large_buf)}",
        f"-DEMIT={int(emit)}",
        f"-DMERGE={int(merge)}",
        f"-DSHARED_GRAD={int(shared)}",
        f"-DSCRATCH_ROWS={scratch_rows}",
        f"-DWIDE_MERGE={int(wide_merge)}",
        f"-DPER_BLOCK={int(per_block)}",
        f"-DONE_STAGE={int(one_stage)}",
        f"-DUSE_LOGITS={int(project)}",
        f"-DACCUM={int(accum)}",
    )
    inputs = [f"x{i}" for i in range(s)]
    outputs = [f"dx{i}" for i in range(s)]
    pointers = ", ".join([f"const BFVec *{x}" for x in inputs] + [f"BFVec *{x}" for x in outputs])
    prior = [f"prev{i}" for i in range(accum)]
    for name in prior:
        pointers += f", const BFVec *{name}"
    src = _NORM_BACKWARD.replace("POINTERS", pointers).replace("PRIOR", ", ".join(prior))
    src = src.replace("INPUTS", ", ".join(inputs)).replace("OUTPUTS", ", ".join(outputs))
    kernel = cp.RawKernel(src, "norm_backward", options=opts)
    if scratch:
        kernel.max_dynamic_shared_size_bytes = scratch
    return cp, kernel, scratch, blocks


_SUM_QUERY_GRAD = r"""
// Each warp streams a row of 32 adjacent FP32 channels, or two rows
// of 16 channels when a wider tile would leave too few blocks.
extern "C" __global__ void sum_query_grad(const float *partial, float *out) {
    constexpr int STEP = 256 / COLS;
    __shared__ float sums[8][COLS];
    int tid = threadIdx.x;
    int lane = tid % COLS;
    int col = blockIdx.x * COLS + lane;
    float value = 0.f;
    #pragma unroll
    for (int i = 0; i < ROWS; i += STEP) {
        int row = i + tid / COLS;
        if (row < ROWS)
            value += partial[row * WIDTH + col];
    }
    if (COLS == 16)
        value += __shfl_xor_sync(0xffffffff, value, 16);
    if (tid % 32 < COLS) sums[tid / 32][lane] = value;
    __syncthreads();
    if (tid < COLS) {
        #pragma unroll
        for (int i = 1; i < 8; ++i) value += sums[i][lane];
        out[col] = value;
    }
}
"""


@lru_cache(maxsize=64)
def _sum_query_kernel(rows: int, width: int, cols: int):
    cp = _get_cupy()
    if cp is None:
        return None
    return cp.RawKernel(
        _SUM_QUERY_GRAD,
        "sum_query_grad",
        options=(f"-DROWS={rows}", f"-DWIDTH={width}", f"-DCOLS={cols}"),
    )


def _sum_query_grad(cp, partials: torch.Tensor, stream: int, cols: int = 16) -> torch.Tensor:
    # Both CUDA paths use complete channel groups and FP32 partials.
    rows = partials.shape[0]
    width = partials.numel() // rows
    out = partials.new_empty(partials.shape[1:])
    kernel = _sum_query_kernel(rows, width, cols)
    launch_cupy_words(cp, kernel, width // cols, 256, (partials.data_ptr(), out.data_ptr()), stream)
    return out


def _try_norm_backward(
    src,
    grad,
    queries,
    weights,
    rstd,
    dst,
    m: int,
    shared: bool,
    logits,
    prefix,
    emit: int | bool = False,
    factors=(),
):
    """Launch the persistent SM90 full-width normalized-value backward kernel when eligible."""
    s = len(src)
    q, _, d = queries.shape
    # Amortize the persistent grid over many tokens and use full warps.
    if m < 1024 or d < 1024 or d % 256:
        return None
    if not torch.version.cuda or queries.device.index != torch.cuda.current_device():
        return None
    props = torch.cuda.get_device_properties(queries.device)
    if props.major != 9:
        return None
    # The projected path needs one lane for every logit. Only the
    # two-barrier fallback needs additional FP32 dK storage.
    project = q in (1, 3) and s * q <= 32 and logits is not None and logits.is_contiguous()
    inputs = (s + (1 if shared else q)) * d * 2
    if not project and (inputs > 46 * 1024 or inputs + s * d * 4 > 110 * 1024):
        return None
    if (prefix or factors) and not project:
        return None
    # Only the changing tail needs a dense gradient when emitting factors.
    # Pass null output pointers for the deferred source gradients.
    outputs = (0,) * (s - len(dst)) + tuple(x.data_ptr() for x in dst)
    ptrs = (
        tuple(x.data_ptr() for x in src)
        + outputs
        + tuple(x.data_ptr() for x in (*prefix, grad, queries, weights, rstd))
    )
    if any(p % 16 for p in ptrs):
        return None
    # One query also has a single upstream gradient. Apply its weight
    # once after the projection, using the broadcast-gradient path.
    shared = shared or (project and q == 1)
    # One completed block and a fixed history both have one factor
    # row, but only the former leaves a changing tail to differentiate.
    per_block = bool(factors) and factors[1].ndim == 2
    merge = 0 if emit or not factors else (factors[1].shape[0] if per_block else 1)
    entry = _norm_kernel(s, q, d, shared, queries.device, project, len(prefix), int(emit), merge, per_block)
    if entry is None:
        return None
    cp, kernel, scratch, blocks = entry
    stream = current_raw_stream(queries.device)
    shards = min(m, blocks * props.multi_processor_count)
    partials = queries.new_empty((q, 1, d) if s == 1 else (shards, q, 1, d))
    args = (*ptrs, partials.data_ptr(), m, logits.data_ptr() if project else 0)
    if factors:
        args += tuple(x.data_ptr() for x in factors)
    launch_cupy_words(cp, kernel, shards, d // 8, args, stream, scratch)
    return partials if s == 1 else _sum_query_grad(cp, partials, stream)


# Persistent grouped forward on sm_90. Each warp reuses one
# group of FP32 query vectors and streams BF16 history through shared memory.
_GROUPED_WARP_FWD = r"""
#include <cuda_bf16.h>
using bf2 = __nv_bfloat162;
constexpr unsigned FULL = 0xffffffff;
// Narrow rows leave less arithmetic between successive copies.
constexpr int STAGES = DG < 192 ? 2 : 1;
constexpr int WIDTH = DG / 2;
static_assert(DG % 8 == 0, "cp.async requires full 16-byte channel vectors");
constexpr int W = (DG + 63) / 64;
// Q=4 gives each lane one source, Q=8 gives it a pair.
constexpr int PACK = Q / 4;
static_assert(Q == 4 || Q == 8);
static_assert(S <= 8);
struct alignas(16) Stage {
    bf2 src[S][WIDTH];
};

__device__ __forceinline__ void prefetch(
    Stage &tile, const bf2 **src, int row, int n
) {
    if (row < n) {
        #pragma unroll
        for (int x=0; x<WIDTH; x+=128) {
            int k = x + threadIdx.x * 4;
            if (k < WIDTH) {
                #pragma unroll
                for (int i=0; i<S; ++i) {
                    unsigned addr = __cvta_generic_to_shared(tile.src[i] + k);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                                 :: "r"(addr), "l"(src[i] + row*WIDTH + k) : "memory");
                }
            }
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// Combine two partial reductions. A lane keeps one and sends its
// partner the other so both statistics advance with a single shuffle.
__device__ __forceinline__ float exchange(float a, float b, int bit) {
    bool upper = threadIdx.x & bit;
    return (upper ? b : a) + __shfl_xor_sync(FULL, upper ? a : b, bit);
}

__device__ __forceinline__ void store_stats(float *row, int offset, const float (&value)[PACK]) {
    float *out = row + offset;
    // Odd row strides can misalign even the complete pairs. Store
    // scalars there and mask the missing half of the last pair.
    if constexpr (PACK == 2 && S % 2 == 0) {
        *reinterpret_cast<float2 *>(out) = make_float2(value[0], value[1]);
    } else {
        *out = value[0];
        if constexpr (PACK == 2)
            if (offset + 1 < S) out[1] = value[1];
    }
}

extern "C" __global__ __launch_bounds__(32, DG > 256 || (Q == 8 && DG > 192) ? 8 : 12) void grouped_fwd(
    SRC_DECL, const float2 *__restrict__ query, bf2 *__restrict__ out,
    float *__restrict__ rstd, float *__restrict__ weights, int n, float eps, float *raw_dots
) {
    int lane = threadIdx.x;
    int pid = blockIdx.x;
    int group = pid % G;
    const bf2 *src[S] = {SRC_NAMES};
    __shared__ Stage tile[STAGES];
    #pragma unroll
    for (int p=0; p<STAGES; ++p)
        prefetch(tile[p], src, pid + p*gridDim.x, n);

    // Lane l holds query (j XOR l) at register j. Each reduction
    // combines a pair of registers by exchanging just the odd member.
    float2 q[Q][W];
    #pragma unroll
    for (int j=0; j<Q; ++j) {
        int jx = j ^ (lane % Q);
        #pragma unroll
        for (int t=0; t<W; ++t)
            q[j][t] = WIDTH%32 == 0 || t*32+lane < WIDTH
                    ? query[(jx*G + group)*WIDTH + t*32 + lane] : make_float2(0.f, 0.f);
    }
    int phase = 0;
    for (int row=pid; row<n; row+=gridDim.x) {
        asm volatile("cp.async.wait_group %0;" :: "n"(STAGES-1) : "memory");
        __syncwarp();
        bf2 raw[S][W];
        #pragma unroll
        for (int i=0; i<S; ++i) {
            #pragma unroll
            for (int t=0; t<W; ++t)
                raw[i][t] = WIDTH%32 == 0 || t*32+lane < WIDTH
                          ? tile[phase].src[i][t*32+lane] : __float2bfloat162_rn(0.f);
        }
        __syncwarp();
        prefetch(tile[phase], src, row+STAGES*gridDim.x, n);
        phase = (phase+1)%STAGES;

        float dots[8] = {}, squares[8] = {};
        float2 x[S][W];
        #pragma unroll
        for (int i=0; i<S; ++i) {
            float sq=0.f, dot[Q]={};
            #pragma unroll
            for (int t=0; t<W; ++t) {
                float2 v = __bfloat1622float2(raw[i][t]);
                x[i][t] = v;
                sq += v.x * v.x;
                sq += v.y * v.y;
                #pragma unroll
                for (int j=0; j<Q; ++j) {
                    dot[j] += q[j][t].x * v.x;
                    dot[j] += q[j][t].y * v.y;
                }
            }
            #pragma unroll
            for (int stride=1; stride<Q; stride*=2) {
                #pragma unroll
                for (int j=0; j<Q; j+=2*stride)
                    dot[j] += __shfl_xor_sync(FULL, dot[j+stride], stride);
            }
            dots[i] = dot[0];
            squares[i] = sq;
        }

        // Keep the low-to-high dot and high-to-low RMS summation
        // orders. For four queries, bit 2 selects the source in a pair.
        if constexpr (Q == 4) {
            #pragma unroll
            for (int i=0; i<8; i+=2)
                dots[i] = exchange(dots[i], dots[i+1], 4);
        }
        int offset = (lane/Q)*PACK;
        bool valid = offset < S;
        float score[PACK], r[PACK], sq[2], raw_proj[PACK];
        #pragma unroll
        for (int i=0; i<2; ++i) {
            float even = exchange(squares[i], squares[i+4], 16);
            float odd = exchange(squares[i+2], squares[i+6], 16);
            sq[i] = exchange(even, odd, 8);
        }
        if constexpr (Q == 4) sq[0] = exchange(sq[0], sq[1], 4);
        #pragma unroll
        for (int i=0; i<PACK; ++i) {
            float lo = exchange(dots[i], dots[i+2], 8);
            float hi = exchange(dots[i+4], dots[i+6], 8);
            float dot = exchange(lo, hi, 16);
            raw_proj[i] = dot;
            bool live = S % PACK == 0 ? valid : offset + i < S;
            #pragma unroll
            for (int k=Q/2; k>0; k/=2)
                sq[i] += __shfl_xor_sync(FULL, sq[i], k);
            r[i] = rsqrtf(sq[i] * (1.f / DG) + eps);
            score[i] = live ? dot * r[i] : -__int_as_float(0x7f800000);
        }
        // In the narrow read, the projection and weight of each source
        // pair share an index. The wide read keeps one scalar per lane.
        if (raw_dots && valid) {
            if constexpr (Q == 8)
                store_stats(raw_dots + (row*Q + lane%Q)*S, offset, raw_proj);
            else
                raw_dots[row*Q*S + lane] = raw_proj[0];
        }
        if (valid && lane%Q==0)
            store_stats(rstd + row*S, offset, r);

        float high = score[0];
        if constexpr (PACK == 2) high = fmaxf(high, score[1]);
        #pragma unroll
        for (int k=Q; k<32; k*=2)
            high = fmaxf(high, __shfl_xor_sync(FULL, high, k));
        #pragma unroll
        for (int i=0; i<PACK; ++i) score[i] = __expf(score[i] - high);
        float sum = 0.f;
        #pragma unroll
        for (int i=0; i<S; ++i)
            sum += __shfl_sync(FULL, score[i%PACK], lane%Q+(i/PACK)*Q);
        float scale = __fdividef(1.f, sum);
        #pragma unroll
        for (int i=0; i<PACK; ++i) score[i] *= scale;
        if (!REPLAY && valid)
            store_stats(weights + (row*Q + lane%Q)*S, offset, score);

        // With eight queries and enough sources, two shared stores
        // per lane amortize the broadcasts across all output channels.
        // The next iteration syncs the warp before reusing this scratch.
        constexpr bool SHARE_WEIGHTS = Q == 8 && S >= 5;
        __shared__ float mix[PACK][32];
        if constexpr (SHARE_WEIGHTS) {
            #pragma unroll
            for (int i=0; i<PACK; ++i)
                mix[i][lane] = score[i];
            __syncwarp();
        }
        #pragma unroll
        for (int j=0; j<Q; ++j) {
            float2 y[W] = {};
            #pragma unroll
            for (int i=0; i<S; ++i) {
                int owner = j + (i/PACK)*Q;
                float w = SHARE_WEIGHTS ? mix[i%PACK][owner]
                                        : __shfl_sync(FULL, score[i%PACK], owner);
                #pragma unroll
                for (int t=0; t<W; ++t) {
                    y[t].x += x[i][t].x * w;
                    y[t].y += x[i][t].y * w;
                }
            }
            #pragma unroll
            for (int t=0; t<W; ++t)
                if (WIDTH%32 == 0 || t*32+lane < WIDTH)
                    out[(j*n + row)*WIDTH + t*32 + lane] = __floats2bfloat162_rn(y[t].x, y[t].y);
        }
    }
}
"""


@lru_cache(maxsize=64)
def _grouped_forward_kernel(s: int, q: int, g: int, dg: int, replay: bool = False):
    cp = _get_cupy()
    if cp is None:
        return None
    names = [f"p{i}" for i in range(s)]
    params = ", ".join(f"const bf2 *__restrict__ {name}" for name in names)
    code = _GROUPED_WARP_FWD.replace("SRC_NAMES", ", ".join(names)).replace("SRC_DECL", params)
    options = (f"-DS={s}", f"-DQ={q}", f"-DG={g}", f"-DDG={dg}", f"-DREPLAY={int(replay)}", "--std=c++17")
    return cp, cp.RawKernel(code, "grouped_fwd", options=options)


def _try_grouped_forward(src, q, out, rstd, weights, eps: float, raw_dots) -> bool:
    """Launch the persistent SM90 single-warp channel-grouped forward kernel when eligible."""
    nq, ng, dg = q.shape
    n, s = rstd.shape
    # Keep all queries in one warp. Wider rows use one statistic per
    # lane and a larger register budget for the extra channels.
    wide = nq == 4 and 256 <= dg <= 512 and s >= 5
    narrow = nq == 8 and 64 <= dg <= 256 and (s % 2 == 0 or s >= 5)
    if not (wide or narrow):
        return False
    if dg % 8 or s > 8 or n < 8192:
        return False
    if not torch.version.cuda or torch.cuda.get_device_capability(q.device)[0] != 9:
        return False
    ptrs = tuple(t.data_ptr() for t in (*src, q, out, rstd)) + (weights.data_ptr() if weights is not None else 0,)
    if any(p % 16 for p in ptrs):
        return False
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    blocks = (sms * (8 if dg > 256 or (nq == 8 and dg > 192) else 12) // ng) * ng
    if not blocks:
        return False
    entry = _grouped_forward_kernel(s, nq, ng, dg, replay=weights is None)
    if entry is None:
        return False
    cp, kernel = entry
    stream = current_raw_stream(q.device)
    args = (*ptrs, n, cp.float32(eps).view(cp.uint32), raw_dots.data_ptr() if raw_dots is not None else 0)
    launch_cupy_words(cp, kernel, blocks, 32, args, stream)
    return True


# Persistent raw-value backward when each query receives the same gradient.
# Each warp accumulates FP32 dQ across rows of one channel group. Pairs
# of warps can merge gradients across two nested channel partitions.
_GROUPED_WARP_BWD = r"""
#include <cuda_bf16.h>
using bf2 = __nv_bfloat162;
constexpr unsigned FULL = 0xffffffff;

__device__ __forceinline__ float sum_warp(float value) {
    #pragma unroll
    for (int i=16; i>0; i>>=1)
        value += __shfl_xor_sync(FULL, value, i);
    return value;
}

__device__ __forceinline__ void sum_pair(float &a, float &b) {
    bool high = (threadIdx.x & 16) != 0;
    float t = high ? b : a;
    t += __shfl_xor_sync(FULL, high ? a : b, 16);
    #pragma unroll
    for (int k=8; k>0; k>>=1)
        t += __shfl_xor_sync(FULL, t, k);
    a = __shfl_sync(FULL, t, 0);
    b = __shfl_sync(FULL, t, 16);
}

// Include the FP32 statistics in the same copy group as the BF16
// source vectors. One extra slot holds the common upstream gradient.
constexpr int WIDTH = DG / 2;
// Partition wide query banks by channels. Each warp stages its own
// contiguous stripe. Only the value gradient projection crosses warps.
constexpr int PART = WIDTH / WARPS;
static_assert(DG % (8 * WARPS) == 0, "cp.async requires full 16-byte channel vectors");
static_assert((!EMIT && !MERGE && !EXPAND) || PART % 32 == 0,
              "packed adjoints require full warp stripes");
constexpr int STAGES = PART <= 96 || MERGE ? 2 : 1;
constexpr int PACK = 4;
struct alignas(16) Stage {
    bf2 values[S + 1][PART];
#if !REPLAY
    float weights[Q * S];
#endif
    float inv[S];
#if MERGE || EMIT
    alignas(16) float projections[S*Q];
#endif
#if MERGE
    alignas(16) float md[10*S];
#if SAME_DY
    alignas(16) float stripe_dw[2*S];
#else
    bf2 mdy[PART];
#endif
#endif
};

__device__ __forceinline__ void request(
    Stage &dst, const float *r, const float *w, const bf2 **src, const bf2 *grad, int row, int n
#if MERGE
    , const bf2 *dy2, const float *coeff
#endif
#if EMIT || MERGE
    , const float *raw_dots
#endif
) {
    int lane = threadIdx.x % 32;
    int offset = (threadIdx.x / 32) * PART;
    if (row < n) {
#if MERGE
#if SAME_DY
        // Both narrow rows together have the same projection order as
        // the two stripes of this group. Fetch them in one transaction.
        if (lane < 2*S/4) {
            unsigned to = __cvta_generic_to_shared(dst.stripe_dw + 4*lane);
            const float *from = coeff + n*2*10*S + row*2*S + 4*lane;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(to), "l"(from) : "memory");
        }
#else
        if (lane < PART/4) {
            unsigned to = __cvta_generic_to_shared(dst.mdy + 4*lane);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(to), "l"(dy2 + row*WIDTH + offset + 4*lane) : "memory");
        }
#endif
#endif
#if MERGE || EMIT
        if (lane < Q*S/4) {
            unsigned to = __cvta_generic_to_shared(dst.projections + 4*lane);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(to), "l"(raw_dots + row*Q*S + 4*lane) : "memory");
        }
#endif
#if MERGE
        if (lane < 10*S/4) {
            unsigned to = __cvta_generic_to_shared(dst.md + 4*lane);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(to), "l"(coeff + (row*2 + threadIdx.x/32)*10*S + 4*lane) : "memory");
        }
#endif
        if (lane < S) {
            unsigned to = __cvta_generic_to_shared(dst.inv + lane);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                         :: "r"(to), "l"(r + row*S + lane) : "memory");
        }
#if !REPLAY
        if (lane < Q*S/4) {
            unsigned to = __cvta_generic_to_shared(dst.weights + lane*4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(to), "l"(w + row*Q*S + lane*4) : "memory");
        }
#endif
        #pragma unroll
        for (int start=0; start<PART; start+=PACK*32) {
            // Split long, wide rows so neither copy group exceeds 16
            // instructions per lane, including the two FP32 statistics.
            // These widths use a single stage and wait for both groups.
            if (S > 6 && start != 0)
                asm volatile("cp.async.commit_group;" ::: "memory");
            int col = start + lane * PACK;
            if (col < PART) {
                #pragma unroll
                for (int i=0; i<=S; ++i) {
                    const bf2 *in = i == S ? grad : src[i];
                    unsigned to = __cvta_generic_to_shared(&dst.values[i][col]);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                                 :: "r"(to), "l"(in + row*WIDTH + offset + col) : "memory");
                }
            }
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

#if REPLAY
// Reproduce the Q8 forward softmax from the raw dot pairs saved for
// the RMS projection. Preserve its rounded FP32 scores and source order.
static_assert(Q == 8 && (S == 6 || S == 8));
__device__ __forceinline__ float2 pair_weights(float2 proj, float2 inv, float (&w)[S]) {
    int lane = threadIdx.x & 31;
    float x = __fmul_rn(proj.x, inv.x), y = __fmul_rn(proj.y, inv.y);
    float high = lane < 4*S ? fmaxf(x, y) : -__int_as_float(0x7f800000);
    high = fmaxf(high, __shfl_xor_sync(FULL, high, 8));
    high = fmaxf(high, __shfl_xor_sync(FULL, high, 16));
    x = __expf(x - high);
    y = __expf(y - high);
    float den = 0.f;
    #pragma unroll
    for (int i=0; i<S; ++i) {
        w[i] = __shfl_sync(FULL, i%2 ? y : x, lane%Q + (i/2)*Q);
        den += w[i];
    }
    float scale = __fdividef(1.f, den);
    #pragma unroll
    for (int i=0; i<S; ++i) w[i] *= scale;
    return make_float2(x*scale, y*scale);
}

// Independent upstream gradients and unpaired reads still use the
// ordinary backward kernels. Restore their weights only on demand.
extern "C" __global__ void restore_weights(
    const float *dots, const float *rstd, float *weights
) {
    int lane = threadIdx.x;
    int k = (blockIdx.x*Q + lane%Q)*S + (lane/Q)*2;
    int r = blockIdx.x*S + (lane/Q)*2;
    float2 proj = {}, inv = {};
    if (lane < 4*S) {
        proj = make_float2(dots[k], dots[k+1]);
        inv = make_float2(rstd[r], rstd[r+1]);
    }
    float w[S];
    float2 pair = pair_weights(proj, inv, w);
    if (lane < 4*S) reinterpret_cast<float2 *>(weights)[k/2] = pair;
}
#endif

#if EXPAND
// A preceding read may have been pruned or received independent gradients.
// Reconstruct this contribution in isolation with the same FP32 order.
extern "C" __global__ void expand_grouped(
    SRC_DECL, DST_DECL, const bf2 *dy, const float *factors
) {
    int row = blockIdx.x;
    int lane = threadIdx.x;
    int group = row % G;
    int i = blockIdx.y;
    const bf2 *src[S] = {SRC_NAMES};
    bf2 *dst[S] = {DST_NAMES};
    constexpr int W = WIDTH / 32;
    const float2 *query = reinterpret_cast<const float2*>(factors);
    const float *params = factors + Q*G*DG + row*10*S;
    float2 dh[W] = {};
    #pragma unroll
    for (int j=0; j<Q; ++j) {
        float d = params[(i/2*Q+j)*2 + i%2];
        #pragma unroll
        for (int t=0; t<W; ++t) {
            float2 q = query[(j*G+group)*WIDTH + lane + t*32];
            dh[t].x += d * q.x;
            dh[t].y += d * q.y;
        }
    }
    int base = row * WIDTH + lane;
    float2 key[W];
    #pragma unroll
    for (int t=0; t<W; ++t)
        key[t] = __bfloat1622float2(src[i][base + 32*t]);
    float mix = params[8*S+2*i];
    float correction = params[8*S+2*i+1];
    #pragma unroll
    for (int t=0; t<W; ++t) {
        float2 up = __bfloat1622float2(dy[base + 32*t]);
        float x = (dh[t].x + up.x * mix) - key[t].x * correction;
        float y = (dh[t].y + up.y * mix) - key[t].y * correction;
        dst[i][base + 32*t] = __floats2bfloat162_rn(x,y);
    }
}
#else
extern "C" __global__ void grouped_shared(
    SRC_DECL, DST_DECL, const float2 *__restrict__ query, const bf2 *__restrict__ grad,
    const float *__restrict__ rstd, const float *__restrict__ weights,
    float2 *__restrict__ dq, int n
#if EMIT
    , float *__restrict__ coeff, float2 *__restrict__ q_out, const float *raw_dots
#elif MERGE
    , const bf2 *__restrict__ dy2, const float *__restrict__ coeff,
    const float2 *__restrict__ q2, const float *raw_dots
#endif
) {
    constexpr int W = (PART + 31) / 32;
    int warp = threadIdx.x / 32;
    int offset = PART * warp;
    // For many queries, shorten FP32 dependency chains by splitting
    // each dot into odd and even channels, and fold rstd into dLogits.
    constexpr bool prescale = Q >= 8 || MERGE;
    int lane = threadIdx.x & 31;
    int pid = blockIdx.x;
    int group = pid % G;
    const bf2 *src[S] = {SRC_NAMES};
    bf2 *dst[S] = {DST_NAMES};
#if ACCUM
    const bf2 *prior[S] = {PRIOR_NAMES};
#endif
    float2 q[Q][W], partial[Q][W] = {};
    #pragma unroll
    for (int j=0; j<Q; ++j) {
        #pragma unroll
        for (int t=0; t<W; ++t)
            q[j][t] = PART%32 == 0 || 32*t+lane < PART
                    ? query[(j*G + group) * WIDTH + offset + 32*t + lane] : make_float2(0.f, 0.f);
    }
#if MERGE
    // Each warp also owns one complete group of the deferred read.
    // With just one cross-warp reduction, both query banks fit in registers.
    static_assert(S <= 8 && S % 2 == 0, "each subgroup handles one source pair");
    float2 narrow_q[8][W];
    #pragma unroll
    for (int j=0; j<8; ++j)
        #pragma unroll
        for (int t=0; t<W; ++t)
            narrow_q[j][t] = q2[(j*G + group)*WIDTH + offset + 32*t + lane];
#endif
    // Commit even empty groups at the end so the wait count is constant.
    __shared__ Stage tiles[WARPS][STAGES];
    Stage *stages = tiles[warp];
#if MERGE
    static_assert(STAGES == 2 && WARPS == 2, "paired reductions need alternating stages");
#if !SAME_DY
    __shared__ float exchange_w[STAGES][WARPS][S];
#endif
#endif
    #pragma unroll
    for (int p=0; p<STAGES; ++p)
        request(stages[p], rstd, weights, src, grad, pid+p*gridDim.x, n
#if MERGE
                , dy2, coeff
#endif
#if MERGE || EMIT
                , raw_dots
#endif
        );
#if EMIT
    if (pid < G) {
        #pragma unroll
        for (int j=0; j<Q; ++j) {
            #pragma unroll
            for (int t=0; t<W; ++t)
                q_out[(j*G+group)*WIDTH+32*t+lane] = q[j][t];
        }
    }
#endif
    int phase = 0;
    for (int row=pid; row<n; row+=gridDim.x) {
        int base = row * WIDTH + offset + lane;
        bf2 v[S][W];
        float2 dy[W];
        float r[S], w[S];
        asm volatile("cp.async.wait_group %0;" :: "n"(STAGES-1) : "memory");
        __syncwarp();
        #pragma unroll
        for (int i=0; i<S; ++i) {
            r[i] = stages[phase].inv[i];
#if !REPLAY
            w[i] = stages[phase].weights[(lane%Q)*S + i];
#endif
        }

        #pragma unroll
        for (int t=0; t<W; ++t) {
            int x = lane + t*32;
            // Keep every lane in the warp reductions. An incomplete
            // stripe contributes zero and never accesses the next row.
            bool valid = PART%32 == 0 || x < PART;
            #pragma unroll
            for (int i=0; i<S; ++i)
                v[i][t] = valid ? stages[phase].values[i][x] : __float2bfloat162_rn(0.f);
            dy[t] = valid ? __bfloat1622float2(stages[phase].values[S][x]) : make_float2(0.f, 0.f);
        }
#if !MERGE
#if EMIT
        // Eight lanes handle one source pair. Weights are already
        // contiguous in the source dimension and S is even.
        float2 projected = {}, values = {}, inv_pair = {};
        if (lane < 4*S) {
            int k = (lane%Q)*(S/2) + lane/Q;
#if REPLAY
            inv_pair = reinterpret_cast<const float2*>(stages[phase].inv)[lane/Q];
#else
            values = reinterpret_cast<const float2*>(stages[phase].weights)[k];
#endif
            projected = reinterpret_cast<const float2*>(stages[phase].projections)[k];
        }
#endif
        __syncwarp();
        request(stages[phase], rstd, weights, src, grad, row+STAGES*gridDim.x, n
#if EMIT
                , raw_dots
#endif
        );
        phase = (phase+1)%STAGES;
#endif

#if REPLAY
        values = pair_weights(projected, inv_pair, w);
#endif
        // Lanes project the same upstream gradient onto all sources.
        // Each group of Q lanes evaluates one softmax Jacobian per lane.
        float dot = 0.f, dw[S];
#if SAME_DY
        // The narrow read used exactly the same FP32 reduction in each
        // half. Combine its two partials locally without a block barrier.
        #pragma unroll
        for (int i=0; i<S; ++i)
            dw[i] = stages[phase].stripe_dw[i] + stages[phase].stripe_dw[i+S];
#else
        #pragma unroll
        for (int i=0; i<S; ++i) {
            float sum = 0.f, odd = 0.f;
            #pragma unroll
            for (int t=0; t<W; ++t) {
                float2 val = __bfloat1622float2(v[i][t]);
                sum += val.x * dy[t].x;
                (prescale ? odd : sum) += val.y * dy[t].y;
            }
            dw[i] = prescale ? sum + odd : sum;
        }
        // Give each half-warp one source, preserving the high-to-low
        // reduction order. A lone final source uses a full warp.
        #pragma unroll
        for (int i=0; i<S; i+=2) {
            if (i+1<S) {
                sum_pair(dw[i], dw[i+1]);
            } else {
                dw[i] = sum_warp(dw[i]);
            }
        }
#if MERGE
        // Alternate phases so neither warp can overwrite an unfinished
        // reduction while the other finishes using the previous row.
        #pragma unroll
        for (int i=0; i<S; ++i)
            if (lane == i) exchange_w[phase][warp][i] = dw[i];
        __syncthreads();
        #pragma unroll
        for (int i=0; i<S; ++i)
            dw[i] += exchange_w[phase][1-warp][i];
#endif
#endif
        #pragma unroll
        for (int i=0; i<S; ++i)
            dot += dw[i] * w[i];

#if MERGE
        // Each four-lane subgroup handles a different wide source.
        // Reduce the value weight and the RMS correction (dLogit dot
        // raw projections) once per source, before expanding channels.
        int source = lane / Q;
        float weight = source < S ? stages[phase].weights[(lane%Q)*S + source] : 0.f;
        float raw = source < S ? stages[phase].projections[lane] : 0.f;
        float inv = source < S ? stages[phase].inv[source] : 0.f;
        float value = 0.f;
        #pragma unroll
        for (int i=0; i<S; ++i)
            if (source == i) value = dw[i];
        float jac = (value - dot) * weight * inv;
        float mix4 = weight, mu4 = jac * raw;
        #pragma unroll
        for (int k=Q/2; k>0; k>>=1) {
            mix4 += __shfl_xor_sync(FULL, mix4, k);
            mu4 += __shfl_xor_sync(FULL, mu4, k);
        }
        mu4 *= (1.f / DG)*inv*inv;

        // Before refilling the shared stage, broadcast each narrow
        // logit gradient to every lane. This avoids a shuffle per query and
        // source when expanding the paired gradients. Longer histories
        // and separate upstream gradients use the compact lane layout.
        constexpr bool BROADCAST = SAME_DY && ((S == 6 && DG <= 384) || (S == 4 && DG == 256));
        float d2[S], a2[S], b2[S];
        float2 narrow[S/2][8];
        if constexpr (BROADCAST) {
            const float2 *pairs = reinterpret_cast<const float2*>(stages[phase].md);
            #pragma unroll
            for (int i=0; i<S/2; ++i)
                #pragma unroll
                for (int j=0; j<8; ++j)
                    narrow[i][j] = pairs[i*8+j];
        }
        #pragma unroll
        for (int i=0; i<S; ++i) {
            if constexpr (!BROADCAST)
                d2[i] = stages[phase].md[(i/2*8 + lane%8)*2 + i%2];
            a2[i] = stages[phase].md[8*S+2*i];
            b2[i] = stages[phase].md[8*S+2*i+1];
        }
#if !SAME_DY
        bf2 dy_more[W];
        #pragma unroll
        for (int t=0; t<W; ++t)
            dy_more[t] = stages[phase].mdy[lane+32*t];
#elif S < 8 && PART <= 96
        // Without a second upstream vector, issue the next copies before
        // either gradient expansion. No cross-warp exchange is pending.
        __syncwarp();
        request(stages[phase], rstd, weights, src, grad, row+STAGES*gridDim.x, n, dy2, coeff, raw_dots);
        phase = (phase+1)%STAGES;
#endif
#endif
#if EMIT
        float2 logit_pair = {}, scale_pair = {};
#if REPLAY
        // Form each pair once and broadcast its two dLogits to the
        // channel lanes accumulating dQ. Keep the pair for the RMS term.
        #pragma unroll
        for (int i=0; i<S; i+=2) {
            if (lane/Q == i/2) logit_pair = make_float2(dw[i], dw[i+1]);
        }
        logit_pair.x = (logit_pair.x - dot) * values.x * inv_pair.x;
        logit_pair.y = (logit_pair.y - dot) * values.y * inv_pair.y;
#endif
#endif
        // Interleave the projections of adjacent sources, then reduce
        // the two RMSNorm gradient terms with a single set of shuffles.
        #pragma unroll
        for (int i=0; i<S; i+=2) {
            float2 key[2][W], dk[2][W] = {};
            float mix[2], d[2];
            #pragma unroll
            for (int z=0; z<2; ++z) {
                if (i+z < S) {
#if MERGE
                    mix[z] = __shfl_sync(FULL, mix4, (i+z)*Q);
#elif !REPLAY
                    d[z] = (dw[i+z] - dot) * w[i+z];
                    if (prescale) d[z] *= r[i+z];
#if !EMIT
                    mix[z] = w[i+z];
                    #pragma unroll
                    for (int k=Q/2; k>0; k>>=1)
                        mix[z] += __shfl_xor_sync(FULL, mix[z], k);
#endif
#endif
                    #pragma unroll
                    for (int t=0; t<W; ++t) {
                        float2 x = __bfloat1622float2(v[i+z][t]);
                        // Use the raw source when dLogits already includes rstd.
                        key[z][t] = prescale ? x : make_float2(x.x*r[i+z], x.y*r[i+z]);
                    }
                }
            }
            #pragma unroll
            for (int j=0; j<Q; ++j) {
                #pragma unroll
                for (int z=0; z<2; ++z) {
                    if (i+z < S) {
#if MERGE
                        float a = __shfl_sync(FULL, jac, (i+z)*Q + j);
#elif REPLAY
                        float a = __shfl_sync(FULL, z ? logit_pair.y : logit_pair.x, (i/2)*Q+j);
#else
                        float a = __shfl_sync(FULL, d[z], j);
#endif
                        #pragma unroll
                        for (int t=0; t<W; ++t) {
                            partial[j][t].x += a * key[z][t].x;
                            partial[j][t].y += a * key[z][t].y;
                            dk[z][t].x += a * q[j][t].x;
                            dk[z][t].y += a * q[j][t].y;
                        }
                    }
                }
            }
#if !MERGE && !EMIT
            float p[2] = {}, odd[2] = {};
            #pragma unroll
            for (int z=0; z<2; ++z) {
                if (i+z < S) {
                    #pragma unroll
                    for (int t=0; t<W; ++t) {
                        p[z] += dk[z][t].x * key[z][t].x;
                        (prescale ? odd[z] : p[z]) += dk[z][t].y * key[z][t].y;
                    }
                    if (prescale) p[z] += odd[z];
                }
            }
            if (i+1 < S) {
                sum_pair(p[0], p[1]);
            } else {
                p[0] = sum_warp(p[0]);
            }
#endif
            #pragma unroll
            for (int z=0; z<2; ++z) {
                if (i+z < S) {
#if MERGE
                    float2 dh[W] = {};
                    #pragma unroll
                    for (int j=0; j<8; ++j) {
                        float a = BROADCAST ? (z ? narrow[i/2][j].y : narrow[i/2][j].x)
                                            : __shfl_sync(FULL, d2[i+z], j);
                        #pragma unroll
                        for (int t=0; t<W; ++t) {
                            dh[t].x += a * narrow_q[j][t].x;
                            dh[t].y += a * narrow_q[j][t].y;
                        }
                    }
                    float correction = b2[i+z];
                    float mean = __shfl_sync(FULL, mu4, (i+z)*Q);
                    #pragma unroll
                    for (int t=0; t<W; ++t) {
                        float2 key = __bfloat1622float2(v[i+z][t]);
                        float x = (dk[z][t].x + dy[t].x * mix[z]) - key.x * mean;
                        float y = (dk[z][t].y + dy[t].y * mix[z]) - key.y * mean;
                        bf2 val = __floats2bfloat162_rn(x, y);
#if SAME_DY
                        float2 up = dy[t];
#else
                        float2 up = __bfloat1622float2(dy_more[t]);
#endif
                        float x2 = (dh[t].x + up.x * a2[i+z]) - key.x * correction;
                        float y2 = (dh[t].y + up.y * a2[i+z]) - key.y * correction;
                        val = __hadd2(__floats2bfloat162_rn(x2, y2), val);
                        dst[i+z][base + 32*t] = val;
                    }
#elif EMIT
                    if (lane == i+z) {
                        float inv = r[i+z];
                        scale_pair.y = (1.f / DG)*inv*inv;
                    }
#else
                    // With raw sources, dk = rstd * dKey. Apply the two
                    // remaining inverse factors to the projection scalar.
                    float inv = r[i+z];
                    float coeff = prescale ? (1.f / DG) * inv * inv : (1.f / DG);
                    float mean = p[z] * coeff;
                    #pragma unroll
                    for (int t=0; t<W; ++t) {
                        if (PART%32 && lane+32*t >= PART) continue;
                        float x, y;
                        if (prescale) {
                            x = (dk[z][t].x + dy[t].x * mix[z]) - key[z][t].x * mean;
                            y = (dk[z][t].y + dy[t].y * mix[z]) - key[z][t].y * mean;
                        } else {
                            x = (dk[z][t].x - key[z][t].x * mean) * inv + dy[t].x * mix[z];
                            y = (dk[z][t].y - key[z][t].y * mean) * inv + dy[t].y * mix[z];
                        }
                        bf2 val = __floats2bfloat162_rn(x, y);
#if ACCUM
                        val = __hadd2(prior[i+z][base + 32*t], val);
#endif
                        dst[i+z][base + 32*t] = val;
                    }
#endif
                }
            }
#if EMIT && !REPLAY
            if (lane / 8 == i / 2) logit_pair = make_float2(d[0], d[1]);
#endif
        }
#if EMIT
        // Each eight-lane subgroup owns a pair of adjacent sources.
        // Use the same shuffle tree for the value sums and both
        // RMS corrections, preserving the standalone FP32 order.
        float px = logit_pair.x * projected.x, py = logit_pair.y * projected.y;
        #pragma unroll
        for (int k=Q/2; k>1; k>>=1) {
            px += __shfl_xor_sync(FULL, px, k);
            py += __shfl_xor_sync(FULL, py, k);
            values.x += __shfl_xor_sync(FULL, values.x, k);
            values.y += __shfl_xor_sync(FULL, values.y, k);
        }
        // Even lanes finish the first source, odd lanes the second.
        // Gather both coefficients on the same S emitting lanes.
        float proj = (lane & 1 ? py : px) + __shfl_xor_sync(FULL, lane & 1 ? px : py, 1);
        int src_lane = (lane / 2 % 4) * Q + lane % 2;
        float mix = (lane & 1 ? values.y : values.x)
                  + __shfl_xor_sync(FULL, lane & 1 ? values.x : values.y, 1);
        scale_pair.x = __shfl_sync(FULL, mix, src_lane);
        scale_pair.y *= __shfl_sync(FULL, proj, src_lane);
        // Write adjacent sources together. The first 4*S pairs contain
        // the eight scaled logit gradients per source. The last S pairs
        // carry the summed value weights and the full RMS corrections.
        float2 *pairs = reinterpret_cast<float2*>(coeff + row*10*S);
        if (lane < 4*S) pairs[lane] = logit_pair;
        if (lane < S) pairs[4*S + lane] = scale_pair;
        // Append S FP32 dW partials per row after the coefficient bank.
        // A single scalar per lane keeps the stride unit-sized and uses
        // the same active lanes as the scale pairs.
        float stripe_dw = 0.f;
        #pragma unroll
        for (int i=0; i<S; ++i)
            if (lane == i) stripe_dw = dw[i];
        if (lane < S) coeff[n*10*S + row*S + lane] = stripe_dw;
#elif MERGE && (!SAME_DY || S == 8 || PART > 96)
        // Keep coefficients in shared memory through the last store for
        // large tiles, eight sources, or two upstream vectors.
        // The other stage already holds the following row.
        __syncwarp();
        request(stages[phase], rstd, weights, src, grad, row+STAGES*gridDim.x, n, dy2, coeff, raw_dots);
        phase = (phase+1)%STAGES;
#endif
    }
    #pragma unroll
    for (int j=0; j<Q; ++j) {
        int out = ((pid / G * Q + j) * G + group) * WIDTH + offset + lane;
        #pragma unroll
        for (int t=0; t<W; ++t)
            if (PART%32 == 0 || lane+32*t < PART) dq[out + 32*t] = partial[j][t];
    }
}
#endif
"""


@lru_cache(maxsize=96)
def _grouped_warp_kernel(
    s: int,
    q: int,
    g: int,
    dg: int,
    accum: bool,
    emit: bool = False,
    merge: bool = False,
    expand: bool = False,
    same_dy: bool = False,
    replay: bool = False,
    restore: bool = False,
):
    cp = _get_cupy()
    if cp is None:
        return None
    code = _GROUPED_WARP_BWD
    fields = [("SRC", "src_", "const "), ("DST", "dst_", "")]
    if accum:
        fields.append(("PRIOR", "prev_", "const "))
        code = code.replace("DST_DECL,", "DST_DECL, PRIOR_DECL,")
    for key, var, qualifier in fields:
        names = [f"{var}{i}" for i in range(s)]
        params = ", ".join(f"{qualifier}bf2 *__restrict__ {name}" for name in names)
        code = code.replace(key + "_NAMES", ", ".join(names)).replace(key + "_DECL", params)
    options = (
        f"-DS={s}",
        f"-DQ={q}",
        f"-DG={g}",
        f"-DDG={dg}",
        f"-DACCUM={int(accum)}",
        f"-DWARPS={2 if merge else 1}",
        f"-DSAME_DY={int(same_dy)}",
        f"-DEMIT={int(emit)}",
        f"-DMERGE={int(merge)}",
        f"-DEXPAND={int(expand)}",
        f"-DREPLAY={int(replay)}",
        "--std=c++17",
    )
    name = "restore_weights" if restore else "expand_grouped" if expand else "grouped_shared"
    return cp, cp.RawKernel(code, name, options=options)


def _try_grouped_backward(
    src,
    q,
    dy,
    rstd,
    weights,
    dsrc,
    sms: int,
    prefix,
    *,
    emit: bool = False,
    factors=(),
    raw_dots=None,
):
    """Launch the persistent warp-specialized channel-grouped backward kernel when eligible."""
    nq, ng, dg = q.shape
    # The shuffle reduction spans a power-of-two query group. Each lane
    # consumes pairs of channels, and all query vectors stay in registers.
    # Each asynchronous copy covers eight BF16 channels. Large four-query
    # groups and compact eight-query emissions use up to 32 pairs per lane.
    max_pairs = 32 if nq == 4 or emit else 24
    if nq not in (4, 8) or dg % 8 or nq * ((dg + 63) // 64) > max_pairs:
        return None
    # For short eight-query rows with a half-full final stripe, the
    # unpadded 32-channel Triton tiles keep more warps resident.
    if nq == 8 and dg < 128 and dg % 64 == 32:
        return None
    if not torch.version.cuda or torch.cuda.get_device_capability(q.device)[0] < 8:
        return None
    merge = bool(factors) and not emit
    if (merge or emit) and (raw_dots is None or not raw_dots.is_contiguous() or raw_dots.data_ptr() % 16):
        return None
    outputs = (0,) * len(src) if emit else tuple(t.data_ptr() for t in dsrc)
    ptrs = (
        tuple(t.data_ptr() for t in src)
        + outputs
        + tuple(t.data_ptr() for t in (*prefix, q, dy, rstd))
        + (weights.data_ptr() if weights is not None else 0,)
    )
    if any(p % 16 for p in ptrs):
        return None
    # _grouped_inputs checked the borrowed gradient's version. Only
    # identical contiguous BF16 planes can share their source projections.
    same_dy = merge and factors[0].data_ptr() == dy.data_ptr()
    entry = _grouped_warp_kernel(
        len(src), nq, ng, dg, bool(prefix), emit, merge, same_dy=same_dy, replay=weights is None
    )
    if entry is None:
        return None
    cp, kernel = entry
    blocks = 4 if merge else (12 if emit and dg <= 192 else 8)
    shards = max(1, min(512, sms * blocks // ng))
    dq = q.new_empty((shards, nq, ng, dg))
    stream = current_raw_stream(q.device)
    args = (*ptrs, dq.data_ptr(), rstd.shape[0])
    if factors:
        upstream, packed = factors
        bank = packed.data_ptr()
        coeffs = bank + 8 * ng * dg * packed.element_size()
        if emit:
            args += (coeffs, bank, raw_dots.data_ptr())
        else:
            args += (upstream.data_ptr(), coeffs, bank, raw_dots.data_ptr())
    launch_cupy_words(cp, kernel, shards * ng, 64 if merge else 32, args, stream)
    # Use full warps when every SM still gets at least one tile.
    cols = 32 if nq * ng * dg >= 32 * sms else 16
    return _sum_query_grad(cp, dq, stream, cols)


def _restore_grouped_weights(
    raw_dots: torch.Tensor,
    rstd: torch.Tensor,
    q: torch.Tensor,
    num_sources: int,
) -> torch.Tensor:
    """Replay the grouped `Q = 8` forward softmax from saved raw projections and inverse RMS."""
    nq, ng, dg = q.shape
    n = rstd.shape[0]
    entry = _grouped_warp_kernel(num_sources, nq, ng, dg, False, emit=True, replay=True, restore=True)
    if entry is None:
        raise RuntimeError("CuPy is required to restore replayed grouped attention weights")
    cp, kernel = entry
    weights = q.new_empty((n, nq, num_sources))
    dots, inv = raw_dots.contiguous(), rstd.contiguous()
    args = (dots.data_ptr(), inv.data_ptr(), weights.data_ptr())
    launch_cupy_words(cp, kernel, n, 32, args, current_raw_stream(q.device))
    return weights


def _expand_grouped(sources, dy: torch.Tensor, packed: torch.Tensor, ng: int):
    """Expand a deferred grouped adjoint into dense source gradients when unpaired."""
    b, t, d = dy.shape
    entry = _grouped_warp_kernel(len(sources), 8, ng, d // ng, False, expand=True)
    if entry is None:
        raise RuntimeError("CuPy is required to expand deferred grouped attention factors")
    cp, kernel = entry
    out = tuple(torch.empty_like(x) for x in sources)
    args = tuple(x.data_ptr() for x in (*sources, *out, dy, packed))
    launch_cupy_words(
        cp, kernel, b * t * ng, 32, args, current_raw_stream(dy.device), grid_y=len(sources)
    )
    return out

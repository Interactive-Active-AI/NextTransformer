// SM90 MSAR kernels. fast_read._compile selects one MSAR_* family per
// NVRTC compilation. Helpers are shared, but tile dimensions, launch bounds
// and feature flags remain specific to the selected operation.
// Forward: ONLINE, BOUNDARY, SCORES, SERIAL.
// Backward: ADJOINT, CONTRACT, SOURCE, TAIL, WINDOW, WRITER.
// Cooperative CONTRACT grids also need the row producers from ADJOINT.

// Shared building blocks for the SM90 MSAR training kernels.
// Compile with --fmad=false. Explicit __fmaf_rn calls identify fused operations.
using bf = unsigned short;
using u32 = unsigned int;
#define DEV __device__ __forceinline__
DEV float fp(bf x) { return __uint_as_float(unsigned(x) << 16); }
DEV bf b16(float x) {
    bf y;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
}
DEV float rnd(float x) { return fp(b16(x)); }
DEV float inverse(float x) {
    float r;
    asm("rsqrt.approx.f32 %0,%1;" : "=f"(r) : "f"(x));
    return r;
}
DEV float sum4(float x, float y, float z, float w) {
    x = ((x + y) + z) + w;
#pragma unroll
    for (int off = 1; off <= 16; off *= 2)
        x += __shfl_xor_sync(~0, x, off);
    return x;
}
constexpr int D = 1536, K = D * 4;
struct alignas(8) Quad {
    bf a[4];
};

// V and stored P are read once by a warp. Leave L1 available for the
// overlapping causal inputs and the query and projection weights.
DEV Quad stream_quad(const bf *ptr) {
    Quad v;
    asm("ld.global.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
        : "=r"(((u32 *)&v)[0]), "=r"(((u32 *)&v)[1])
        : "l"(ptr));
    return v;
}

DEV u32 add2(u32, u32);

template <bool Add = false>
DEV void expand_prefix(bf *streams, const bf *X, const bf *Taps, int row, int time, int tid,
                       const bf *previous = nullptr, int stride = D) {
    // Each vector loads the twelve causal samples once. Weights are tap-major.

    for (int j = 0; j < 3; j++) {
        int col = j * 512 + tid * 4;
        float acc[3][4] = {};
        Quad raw;
#pragma unroll
        for (int r = 0; r < 12; r++) {
            raw = Quad{};
            if (row % time + r >= 11) {
                int src = row + r - 11;
                raw = *(const Quad *)(X + src * D + col);
                if (Add) {
                    Quad prev = *(const Quad *)(previous + src * stride + col);
#pragma unroll
                    for (int u = 0; u < 2; u++)
                        ((u32 *)&raw)[u] = add2(((u32 *)&raw)[u], ((u32 *)&prev)[u]);
                }
            }
#pragma unroll
            for (int s = 0; s < 3; s++) {
                int k = 4 * s + 4;
                if (r >= 12 - k) {
                    Quad wt = *(const Quad *)(Taps + ((s * (s + 1) * 2) + r + k - 12) * D + col);
#pragma unroll
                    for (int h = 0; h < 4; h++)
                        acc[s][h] = __fmaf_rn(fp(raw.a[h]), fp(wt.a[h]), acc[s][h]);
                }
            }
        }
        *(Quad *)(streams + col) = raw;
#pragma unroll
        for (int s = 0; s < 3; s++) {
            Quad out;
#pragma unroll
            for (int h = 0; h < 4; h++)
                out.a[h] = b16(acc[s][h]);
            *(Quad *)(streams + (s + 1) * D + col) = out;
        }
    }
}

// Keep both BF16 roundings of a multiply followed by an add. Each
// instruction handles two neighboring features without changing their order.
DEV u32 mul2(u32 a, u32 b) {
    u32 out;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}
DEV u32 add2(u32 a, u32 b) {
    u32 out;
    asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}
DEV u32 pack2(float x, float y) {
    u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(x), "f"(y));
    return out;
}
DEV float low2(u32 a) { return fp((bf)a); }
DEV float high2(u32 a) { return fp((bf)(a >> 16)); }
DEV Quad mix2(Quad v, Quad p, float wc, float wp) {
    u32 a = pack2(wc, wc), b = pack2(wp, wp);
    Quad z;
#pragma unroll
    for (int j = 0; j < 2; j++)
        ((u32 *)&z)[j] = add2(mul2(((u32 *)&v)[j], a), mul2(((u32 *)&p)[j], b));
    return z;
}

// Per-lane pairs cover the same two channels in several consecutive
// tokens. Reuse all overlapping raw samples and all 24 tap weights.
// The supported sequence lengths are multiples of Rows.
template <int Rows, int Threads, bool Add, int Unroll = 1, int Pack = 1>
DEV void expand_rows(bf *data, int pitch, const bf *X, const bf *Prev, const bf *Taps, int start,
                     int time, int stride, int tid) {
    static_assert(Pack == 1 || Pack == 4);
    static_assert(D % (2 * Threads) == 0, "a block covers a whole number of channel tiles");
#pragma unroll Unroll
    for (int h = 0; h < D / (2 * Threads); h++) {
        int col = (h * Threads + tid) * 2;
        u32 samples[11 + Rows];
        // All samples are valid past the first eleven tokens. Keep
        // the straight-line loads together, including for a strided carry.
        if (Pack == 4 && Rows > 1 && start % time >= 11) {
#pragma unroll
            for (int r = 0; r < 11 + Rows; ++r) {
                int src = start + r - 11;
                u32 x = *(const u32 *)(X + src * D + col);
                if (Add)
                    x = add2(x, *(const u32 *)(Prev + src * stride + col));
                samples[r] = x;
            }
        } else {
#pragma unroll
            for (int r = 0; r < 11 + Rows; r++) {
                u32 x = 0;
                if (start % time + r >= 11) {
                    int src = start + r - 11;
                    x = *(const u32 *)(X + src * D + col);
                    if (Add)
                        x = add2(x, *(const u32 *)(Prev + src * stride + col));
                }
                samples[r] = x;
            }
        }
#pragma unroll
        for (int k = 0; k < 3; k++) {
            int len = 4 * (k + 1);
            float lo[Rows] = {}, hi[Rows] = {};
#pragma unroll
            for (int it = 0; it < len; it += Pack) {
                // The packed variant reads four consecutive taps for
                // two channels with one 128-bit load.
                alignas(16) u32 chunk[Pack];
                const bf *pwt = Taps + (2 * k * (k + 1) + it) * D + col * Pack;
                if constexpr (Pack == 1)
                    chunk[0] = *(const u32 *)pwt;
                if constexpr (Pack == 4)
                    *(uint4 *)chunk = *(const uint4 *)pwt;
#pragma unroll
                for (int j = 0; j < Pack; ++j) {
                    int r = it + j;
                    u32 wt = chunk[j];
#pragma unroll
                    for (int i = 0; i < Rows; i++) {
                        u32 x = samples[i + 12 - len + r];
                        lo[i] = __fmaf_rn(low2(x), low2(wt), lo[i]);
                        hi[i] = __fmaf_rn(high2(x), high2(wt), hi[i]);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < Rows; i++)
                *(u32 *)(data + i * pitch + (k + 1) * D + col) = pack2(lo[i], hi[i]);
        }
#pragma unroll
        for (int i = 0; i < Rows; i++)
            *(u32 *)(data + i * pitch + col) = samples[11 + i];
    }
}

// The six-reader value adjoint adds queries 4 and 5 to queries 0
// and 1 before folding the four partials. Keep the BF16 product
// rounding and FP32 sum in sync with _value_grad and the tail pairs.
DEV u32 sum_values(const u32 *z, int count) {
    float a = 0, b = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float x = low2(z[i]), y = high2(z[i]);
        if (i + 4 < count) {
            x += low2(z[i + 4]);
            y += high2(z[i + 4]);
        }
        a += x;
        b += y;
    }
    return pack2(a, b);
}

// Tensor Memory Accelerator and barriers --------------------------------------------------

#if defined(MSAR_CONTRACT) || defined(MSAR_WINDOW) || defined(MSAR_SERIAL)

// TMA descriptors and per-stage transaction barriers for SM90.
struct alignas(128) Desc {
    unsigned long long d[16];
};
DEV u32 addr(const void *p) { return __cvta_generic_to_shared(p); }
DEV void init(u32 a, int n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(n) : "memory");
}
DEV void arrive(u32 a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory"); }
DEV void expect(u32 a, int n) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(n) : "memory");
}
DEV void wait(u32 a, int parity) {
    int done;
    do {
        asm volatile(
            "{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; selp.b32 %0,1,0,p;}"
            : "=r"(done)
            : "r"(a), "r"(parity)
            : "memory");
    } while (!done);
}

DEV void copy_tma(bf *dst, const Desc *map, int col, int row, u32 bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], "
                 "[%1, {%2,%3}], [%4];" ::"r"(addr(dst)),
                 "l"(map), "r"(col), "r"(row), "r"(bar)
                 : "memory");
}

#endif

// L2 eviction policies --------------------------------------------------------------------

#if defined(MSAR_SOURCE) || (defined(MSAR_CONTRACT) && PIPE)

// L2 placement hints for data shared between CTAs. Correctness never
// depends on a load hitting the cache.
DEV unsigned long long preserve() {
    unsigned long long policy;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}
DEV unsigned long long temporary() {
    unsigned long long policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}
DEV Quad policy_quad(const bf *src, unsigned long long policy) {
    Quad a;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1},[%2],%3;"
        : "=r"(((u32 *)&a)[0]), "=r"(((u32 *)&a)[1])
        : "l"(src), "l"(policy));
    return a;
}
DEV uint4 policy_two(const bf *src) {
    uint4 a;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3},[%4],%5;"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
        : "l"(src), "l"(preserve()));
    return a;
}
DEV void policy_store(bf *dst, Quad a) {
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0],{%1,%2},%3;" ::"l"(dst), "r"(((u32 *)&a)[0]),
                 "r"(((u32 *)&a)[1]), "l"(temporary())
                 : "memory");
}

#endif

extern "C" {

// Live and history reads, HPre projection and normalization -------------------------------
#if defined(MSAR_ONLINE)
struct alignas(16) Tile {
    float tmp[32], g[4], r;
};
#if HISTORY
// The first reader in each completed group has no live prefix.
// Its history already is the exact BF16 projection input.
__global__ void
#if CS
__launch_bounds__(128 * ROWS, ROWS == 2 ? 3 : (CS >= 6 ? 5 : 7))
#endif
    history_msar(
#if CS
        const bf *__restrict__ V0, const bf *__restrict__ V1, const bf *__restrict__ V2,
        const bf *__restrict__ V3, const bf *__restrict__ V4, const bf *__restrict__ V5,
        const bf *__restrict__ V6, const bf *__restrict__ V7, const bf *__restrict__ We,
        bf *__restrict__ Out,
#else
    const bf *__restrict__ V,
#endif
        const uint4 *__restrict__ W, const float *Alpha, const float *Bias, bf *Raw, float *Inv,
        float *G, float *NR, bf *Y)
#else
__global__ void __launch_bounds__(256, 4)
    online_msar(const bf *__restrict__ V, const bf *__restrict__ X, const float *__restrict__ Q,
                const float *__restrict__ LSE, float *R, float *A, const uint4 *__restrict__ W,
                const float *Alpha, const float *Bias, bf *Raw, float *Inv, float *G, float *NR, bf *Y,
                bf *Saved, const bf *Taps, int time, int sb, int st, int sn, const bf *Prev, int stride
#if TERMINAL
                ,
                float *Skip
#endif
    )
#endif
{
    static_assert(SPLIT <= 8);
    __shared__ Tile shared[ROWS];
    // Offset adjacent rows by four banks for the projection loads.
    constexpr int pitch = K + (ROWS > 1 ? 8 : 0);
    int tid = threadIdx.x % 128, lane = tid % 32, warp = tid / 32;
#if !HISTORY
    // Eight warps cover two tokens at a time. Expand the entire
    // four-token tile once and keep all merged streams for one HPre.
    static_assert(ROWS == 4);
    constexpr int active = 2;
    extern __shared__ __align__(16) bf data[];
    int nt = gridDim.x * ROWS;
    expand_rows<ROWS, 256, ADD, 1, 4>(data, pitch, X, Prev, Taps, blockIdx.x * ROWS, time, stride,
                                      threadIdx.x);
    __syncthreads();
#pragma unroll 1
    for (int sub = threadIdx.x / 128; sub < ROWS; sub += active) {
        int row = blockIdx.x * ROWS + sub;
        bf *local = data + sub * pitch;
        int pos = row * 4 + warp;
        bf *p = local + warp * D;
        // Warp n computes stream n. Preserve the adjacent-lane RMS tree.
        float sq[4] = {};
        float lse = LSE[(row / time) * sb + (row % time) * st + warp * sn];
#pragma unroll
        for (int i = 0; i < 12; i++) {
            int col = i * 128 + lane * 4;
            Quad v = *(Quad *)(p + col);
            if (SAVE)
                *(Quad *)(Saved + pos * D + col) = v;
            else if (ADD && !warp)
                *(Quad *)(Saved + row * D + col) = v;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float x = fp(v.a[j]);
                sq[j] += x * x;
            }
        }
        float inv = inverse(sum4(sq[0], sq[1], sq[2], sq[3]) * (1.f / D) + 1.e-6f);
        if (!lane)
            R[pos] = inv;
        __syncwarp();
        // Sixteen serial FMA chains over three 512-element partitions.
        // Eight lanes cover one partition with paired loads. The first
        // eight lanes then add partitions 0, 1 and 2 in order. The fourth
        // group only participates in the full-warp shuffles.
        // Delay each successive partition by one iteration. Their
        // 16-channel reads now use different shared memory banks.
        float a = 0, b = 0;
        int group = (lane >= 24 ? 2 : lane / 8);
#pragma unroll
        for (int i = 0; i < 34; i++) {
            int k = i - group;
            if ((i >= 2 && i < 32) || (k >= 0 && k < 32)) {
                int col = 512 * group + k * 16 + 2 * (lane % 8);
                u32 x = *(const u32 *)(p + col);
                float2 q = *(const float2 *)(Q + warp * D + col);
                a = __fmaf_rn(low2(x) * inv, q.x, a);
                b = __fmaf_rn(high2(x) * inv, q.y, b);
            }
        }
        a = (a + __shfl_xor_sync(~0, a, 8)) + __shfl_xor_sync(~0, a, 16);
        b = (b + __shfl_xor_sync(~0, b, 8)) + __shfl_xor_sync(~0, b, 16);
        float score = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            score += __shfl_sync(~0, a, i);
            score += __shfl_sync(~0, b, i);
        }
        float mx = fmaxf(score, lse);
        float x = expf(lse - mx), y = expf(score - mx);
        float wc = __fdiv_rn(x, x + y), wp = __fdiv_rn(y, x + y);
        if (!lane) {
            A[pos] = wc;
            A[pos + nt * 4] = wp;
        }
        // Reuse the prefix storage for the merged BF16 values. Each operand
        // rounds separately before addition, including the BF16 mixture weights.

        __syncwarp();
#pragma unroll
        for (int i = 0; i < 12; i++) {
            int col = i * 128 + lane * 4;
            Quad v = stream_quad(V + pos * D + col);
            Quad z = mix2(v, *(Quad *)(p + col), wc, wp);
            *(Quad *)(p + col) = z;
        }
    }
    __syncthreads();
#else
    constexpr int active = ROWS;
    __shared__ __align__(16) bf data[ROWS * pitch];
    int sub = threadIdx.x / 128;
    int row = blockIdx.x * ROWS + sub;
    bf *local = data + sub * pitch;
#if CS
    int m = gridDim.x * ROWS;
    int pos = row * 4 + warp;
    const bf *const vals[8] = {V0, V1, V2, V3, V4, V5, V6, V7};
    constexpr int NQ = CS == 8 ? 4 : 6;
    constexpr int P = 4;
    // At most 42 coefficients belong to this warp. Give one or two
    // to each lane and broadcast the packed BF16 pairs on demand.
    // This leaves room for six 128-bit accumulators and a vector load.
    constexpr int parts = (NQ * CS + 31) / 32;
    u32 wt[parts];
#pragma unroll
    for (int i = 0; i < parts; i++) {
        int k = i * 32 + lane;
        wt[i] = k < NQ * CS ? u32(We[k * m * 4 + pos]) * 0x10001u : 0u;
    }
#pragma unroll 1
    for (int h = 0; h < 24 / P; h++) {
        int col = h * 64 * P + 2 * P * lane;
        int off = pos * D + col;
        alignas(16) u32 mix[NQ][P] = {};
#pragma unroll
        for (int c = 0; c < CS; c++) {
            alignas(16) u32 vv[P];
            *(uint4 *)vv = *((uint4 *)(vals[c] + off));
#pragma unroll
            for (int j = 0; j < NQ; j++) {
                int k = j * CS + c;
                u32 w = __shfl_sync(~0, wt[k / 32], k % 32);
#pragma unroll
                for (int x = 0; x < P; x++)
                    mix[j][x] = add2(mul2(vv[x], w), mix[j][x]);
            }
        }
#pragma unroll
        // Recompute reconstructs the first retrieval from the weights.
        // Keep that row entirely on chip in forward.
        for (int j = OMIT_HEAD; j < NQ; j++) {
            bf *o = Out + (j - OMIT_HEAD) * m * K + off;
            *(uint4 *)o = *(uint4 *)mix[j];
        }
        bf *dst = local + warp * D + col;
        *(uint4 *)dst = *(uint4 *)mix[0];
    }
#else
    // A separate warp reproduces the 128 sum-of-square lanes of each
    // token. The remaining warps can begin the projection immediately.
#pragma unroll
    for (int i = 0; i < 6; i++) {
        int col = i * 1024 + 8 * tid;
        *(uint4 *)(local + col) = *(const uint4 *)(V + row * K + col);
    }
#endif
    __syncthreads();
#endif
    // One warp computes the ordered RMS for each token. The other
    // warps can already start the first projection slices.
    int owner = threadIdx.x / 32 - (4 * active - ROWS);
    if (owner >= 0) {
        Tile &t0 = shared[owner];
        float sums[4] = {};
#pragma unroll 12
        for (int i = 0; i < 48; i++) {
            Quad z = *(Quad *)(data + owner * pitch + i * 128 + lane * 4);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float x = fp(z.a[j]);
                sums[j] += x * x;
            }
        }
        float avg = sum4(sums[0], sums[1], sums[2], sums[3]) * (1.f / K);
        if (!lane) {
            t0.r = inverse(avg > 0 ? avg : 1.f);
            Inv[blockIdx.x * ROWS + owner] = t0.r;
        }
    }
    // Each split-K warp processes four gates and up to four tokens.
    // Replicate the tokens across the unused rows of the A operand.
    for (int s = threadIdx.x / 32; s < SPLIT; s += active * 4) {
        float f0 = 0, f1 = 0, f2 = 0, f3 = 0;
        // One 128-bit weight load supplies two consecutive K tiles.
        // Keep the MMA accumulator chain in its original order.
        constexpr int pairs = 192 / SPLIT;
        // Keep the unroll count within the split. The large history
        // mix needs space for the per-query source weights as well.
#if HISTORY && SPLIT == 2
#pragma unroll 48
#else
#pragma unroll pairs
#endif
        for (int j = s * pairs; j < (s + 1) * pairs; j++) {
            uint4 weights = W[j * 16 + lane % 16];
#pragma unroll
            for (int half = 0; half < 2; half++) {
                const u32 *z = (const u32 *)(data + (lane / 4 % ROWS) * pitch + (2 * j + half) * 16);
                u32 l = z[lane % 4], h = z[lane % 4 + 4];
                uint2 b = ((uint2 *)&weights)[half];
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%4,%5,%5}, {%6,%7}, {%0,%1,%2,%3};"
                    : "+f"(f0), "+f"(f1), "+f"(f2), "+f"(f3)
                    : "r"(l), "r"(h), "r"(b.x), "r"(b.y));
            }
        }
        if (lane % 4 < 2 && lane / 4 < ROWS) {
            float *tmp = shared[lane / 4].tmp;
            tmp[s * 4 + lane % 4 * 2] = ROUND ? rnd(f0) : f0;
            tmp[s * 4 + lane % 4 * 2 + 1] = ROUND ? rnd(f1) : f1;
        }
    }
    __syncthreads();
#if HISTORY
    Tile &t = shared[sub];
    if (tid < 4) {
#else
    // The first half warp finishes all four gates for all four
    // tokens. Both pairs can now share one publication barrier.
    if (threadIdx.x < ROWS * 4) {
        int index = threadIdx.x / 4;
        int row = blockIdx.x * ROWS + index;
        int tid = threadIdx.x % 4;
        Tile &t = shared[index];
#endif
        float u = 0;
#pragma unroll
        for (int i = 0; i < SPLIT; i++)
            u += t.tmp[4 * i + tid];
        Raw[row * 4 + tid] = b16(u);
        float g = __fdiv_rn(1.f, 1.f + expf(-(rnd(u) * t.r * rnd(*Alpha) + rnd(Bias[tid]))));
        G[row * 4 + tid] = g;
        t.g[tid] = g;
    }
    __syncthreads();
#if !HISTORY
    // The same eight warps now finish the two pairs of sublayer inputs.
#pragma unroll 1
    for (int sub = threadIdx.x / 128; sub < ROWS; sub += active) {
        int row = blockIdx.x * ROWS + sub;
        Tile &t = shared[sub];
        bf *local = data + sub * pitch;
#endif
        // FP32 stream reduction and the following sublayer RMSNorm.
        float hs[12], var = 0;
#pragma unroll
        for (int i = 0; i < 3; i++) {
            float h[4] = {};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                Quad z = *(Quad *)(local + j * D + i * 512 + tid * 4);
#pragma unroll
                for (int k = 0; k < 4; k++)
                    h[k] += fp(z.a[k]) * t.g[j];
            }
#pragma unroll
            for (int k = 0; k < 4; k++) {
                hs[i * 4 + k] = h[k];
#if TERMINAL
                Skip[row * D + i * 512 + tid * 4 + k] = h[k];
#endif
                var = __fmaf_rn(h[k], h[k], var);
            }
        }
#pragma unroll
        for (int s = 16; s >= 1; s /= 2)
            var += __shfl_xor_sync(~0, var, s);
        if (!lane)
            t.tmp[warp] = var;
        __syncthreads();
        float ss = (t.tmp[0] + t.tmp[2]) + (t.tmp[1] + t.tmp[3]);
        float norm = rsqrtf(__fdiv_rn(ss, 1536.f) + 1.1920928955078125e-7f);
        if (!tid)
            NR[row] = norm;
#pragma unroll
        for (int i = 0; i < 3; i++) {
            Quad o;
#pragma unroll
            for (int k = 0; k < 4; k++)
                o.a[k] = b16(hs[i * 4 + k] * norm);
            *(Quad *)(Y + row * D + i * 512 + tid * 4) = o;
        }
#if !HISTORY
    }
#endif
}
#endif

// Completed source expansion and early scores ---------------------------------------------
#if defined(MSAR_BOUNDARY)
// Materialize exactly one completed per-block source. Compute the key
// scale in the same pass, before dropping the shared-memory tile.
#if SCORES
__global__ void __launch_bounds__(256, 2)
    boundary_score(const bf *X, const bf *Prev, const bf *Taps, int time, int stride, bf *Saved,
                   float *R, const float *Q, float *Out, int N) {
    constexpr int rows = 8, threads = 256, q_per_lane = PACKED ? 4 : 1, width = q_per_lane * 4;
    extern __shared__ __align__(16) bf data[];
    __shared__ float scales[4 * rows];
#else
__global__ void boundary_writer(const bf *X, const bf *Prev, const bf *Taps, int time, int stride,
                                bf *Saved, float *R) {
    constexpr int rows = 4, threads = 192;
    __shared__ __align__(16) bf data[rows * K];
#endif
    int start = blockIdx.x * rows;
    int tid = threadIdx.x;
#if SCORES
    expand_rows<rows, threads, ADD, 3, 4>(data, K, X, Prev, Taps, start, time, stride, tid);
#else
    expand_rows<rows, threads, ADD>(data, K, X, Prev, Taps, start, time, stride, tid);
#endif
    __syncthreads();
    int lane = tid % 32;
#if SCORES
#pragma unroll
#endif
    for (int w = tid / 32; w < 4 * rows; w += threads / 32) {
        float sq[4] = {};
#pragma unroll
        for (int i = 0; i < 12; i++) {
            int col = i * 128 + lane * 4;
            Quad y = *(Quad *)(data + w * D + col);
            *(Quad *)(Saved + (start * 4 + w) * D + col) = y;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float x = fp(y.a[j]);
                sq[j] += x * x;
            }
        }
        float r = inverse(sum4(sq[0], sq[1], sq[2], sq[3]) * (1.f / D) + 1.e-6f);
        if (!lane) {
            R[start * 4 + w] = r;
#if SCORES
            scales[w] = r;
#endif
        }
    }
#if SCORES
    __syncthreads();
    int n = tid / (threads / 4);
    int base = (tid / 16) % (width / q_per_lane) * q_per_lane, id = tid % 16;
    float inv[rows];
#pragma unroll
    for (int i = 0; i < rows; i++)
        inv[i] = scales[i * 4 + n];
    // Preserve the original six 256-term segments, each computed as
    // sixteen independent FP32 FMA chains before the serial lane sum.
    float acc[rows][q_per_lane] = {};
#pragma unroll 1
    for (int k = 0; k < 6; k++) {
        float part[rows][q_per_lane] = {};
#pragma unroll 16
        for (int h = 0; h < 16; h++) {
            int col = k * 256 + h * 16 + id;
            float x[rows];
            alignas(16) float q[q_per_lane];
#if PACKED
            *(float4 *)q = *(const float4 *)(Q + ((n * 4 + base / 4) * D + col) * 4);
#else
            q[0] = Q[(base * 4 + n) * D + col];
#endif
#pragma unroll
            for (int i = 0; i < rows; i++)
                x[i] = fp(data[(i * 4 + n) * D + col]) * inv[i];
#pragma unroll
            for (int i = 0; i < rows; i++) {
#pragma unroll
                for (int j = 0; j < q_per_lane; j++)
                    part[i][j] = __fmaf_rn(x[i], q[j], part[i][j]);
            }
        }
#pragma unroll
        for (int i = 0; i < rows; i++) {
#pragma unroll
            for (int j = 0; j < q_per_lane; j++)
                acc[i][j] += part[i][j];
        }
    }
    __syncthreads();
    // All scores are in registers. Reuse the source tile for the padded
    // transpose that gives each lane a full, ordered 16-element sum.
    float (*tmp)[17] = reinterpret_cast<float (*)[17]>(data);
#pragma unroll
    for (int i = 0; i < rows; i++) {
#pragma unroll
        for (int j = 0; j < q_per_lane; j++)
            tmp[((n * width + base + j) * rows + i)][id] = acc[i][j];
    }
    __syncthreads();
    for (int i = tid; i < 4 * width * rows; i += threads) {
        float sum = 0;
#pragma unroll
        for (int j = 0; j < 16; j++)
            sum += tmp[i][j];
        int row = i % rows, query = i / rows % width, stream = i / (width * rows);
        if (query < N)
            Out[(stream * N + query) * gridDim.x * rows + start + row] = sum;
    }
#endif
}
#endif

// Segmented history scores ----------------------------------------------------------------
#if defined(MSAR_SCORES)
// Six independent 256-feature slices. The low four lane bits select
// a position in each group of 16 terms. Keep the FMA order within
// each slice, then add slices and lanes in the original FP32 order.
__global__ void
#if PACKED
__launch_bounds__(32, 8)
#endif
    score_seg(const bf *__restrict__ P, const float *__restrict__ R, const float *__restrict__ Q,
              float *Out, int M, int N) {
    constexpr int RA = 8, QA = BQ == 16 ? 8 : 4;
    constexpr int NT = BR * BQ * 16 / (RA * QA);
    int tid = threadIdx.x, lane = tid % 16;
    int a0 = (tid / 16) % (BR / RA) * RA;
    int b0 = (tid / 16) / (BR / RA) * QA;
    int start = blockIdx.x * BR;
    int base = blockIdx.z * BQ;
    int n = blockIdx.y;
    float acc[RA][QA] = {};
    float r[RA];
#pragma unroll
    for (int i = 0; i < RA; i++)
        r[i] = R[(start + a0 + i) * 4 + n];
#pragma unroll 1
    for (int k = 0; k < 6; k++) {
        float sub[RA][QA] = {};
#pragma unroll
        for (int h = 0; h < 16; h++) {
            int col = k * 256 + h * 16 + lane;
            float p[RA];
            alignas(16) float q[QA];
#pragma unroll
            for (int i = 0; i < RA; i++)
                p[i] = fp(P[((start + a0 + i) * 4 + n) * D + col]) * r[i];
#if PACKED
#pragma unroll
            for (int j = 0; j < QA; j += 4)
                *(float4 *)(q + j) = *(const float4 *)(Q + ((n * 4 + (b0 + j) / 4) * D + col) * 4);
#else
#pragma unroll
            for (int j = 0; j < QA; j++)
                q[j] = base + b0 + j < N ? Q[((base + b0 + j) * 4 + n) * D + col] : 0.f;
#endif
#pragma unroll
            for (int i = 0; i < RA; i++) {
#pragma unroll
                for (int j = 0; j < QA; j++)
                    sub[i][j] = __fmaf_rn(p[i], q[j], sub[i][j]);
            }
        }
#pragma unroll
        for (int i = 0; i < RA; i++) {
#pragma unroll
            for (int j = 0; j < QA; j++)
                acc[i][j] += sub[i][j];
        }
    }
    // A padded transpose gives each thread one complete set of 16
    // accumulators with contiguous reads in the final serial loop.
    __shared__ __align__(16) float tmp[BQ * BR][17];
#pragma unroll
    for (int i = 0; i < RA; i++) {
#pragma unroll
        for (int j = 0; j < QA; j++)
            tmp[(b0 + j) * BR + a0 + i][lane] = acc[i][j];
    }
    __syncthreads();
    for (int id = tid; id < BR * BQ; id += NT) {
        int row = id % BR + start, query = id / BR + base;
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++)
            sum += tmp[id][i];
        if (query < N)
            Out[(n * N + query) * M + row] = sum;
    }
}
#endif

// Serial history scores -------------------------------------------------------------------
#if defined(MSAR_SERIAL)
// The serial GEMM path uses one ordered FP32 FMA chain over all
// 1536 features per output. Keep several independent dot products per
// lane and feed them with a ring of 32-channel TMA transfers.
constexpr int BR = 128, ST = 3;
constexpr int NT = BR * BQ / (AR * AQ), BK = 32, STAGE = ((BR + BQ * 2) * BK + 511) / 512 * 512;
static_assert(NT % 32 == 0 && STAGE % 512 == 0 && BQ % AQ == 0 && BR % AR == 0);
__global__ void __launch_bounds__(NT + 32, 1)
    score_serial(const __grid_constant__ Desc P, const __grid_constant__ Desc Q, const float *R,
                 float *Out, int M, int N) {
    int tid = threadIdx.x;
    int start = blockIdx.x * BR, n = blockIdx.y, cq = 0;
    extern __shared__ __align__(128) bf smem[];
    bf *s = smem + ((1024 - (addr(smem) & 1023)) & 1023) / 2;
    __shared__ unsigned long long full[ST], empty[ST];
    if (tid == 0) {
        for (int k = 0; k < ST; ++k) {
            init(addr(full + k), 1);
            init(addr(empty + k), NT);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    // A full 32-element P row is 64 bytes. Q is FP32, addressed in
    // 16-bit units so the same map loader handles both inputs.
    if (tid >= NT) {
        if (tid == NT) {
#pragma unroll 1
            for (int i = 0; i < D / BK; i++) {
                int j = i % ST;
                if (i >= ST) {
                    wait(addr(empty + j), ((i / ST) & 1) ^ 1);
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                }
                bf *ptr = s + j * STAGE;
                int c = n * D + i * BK;
                u32 bar = addr(full + j);
                copy_tma(ptr, &P, c, start, bar);
                copy_tma(ptr + BK * BR, &Q, c * 2, cq, bar);
                expect(bar, 2 * (BR + BQ * 2) * BK);
            }
        }
        return;
    }
    constexpr int RN = BR / AR, QN = BQ / AQ;
    int a0 = tid % RN, b0 = tid / RN;
    float inv[AR];
#pragma unroll
    for (int i = 0; i < AR; i++)
        inv[i] = R[(start + a0 + i * RN) * 4 + n];
    float acc[AR][AQ] = {};
#pragma unroll 1
    for (int i = 0; i < D / BK; i++) {
        int j = i % ST;
        wait(addr(full + j), (i / ST) & 1);
        const bf *pa = s + j * STAGE;
        const float *qb = (const float *)(pa + BR * BK);
#pragma unroll 1
        for (int h = 0; h < BK / 4; h++) {
            // Read the 64-byte P and 128-byte Q swizzles in vectors of
            // four. Each stage starts on a 1024-byte boundary.
            Quad p[AR];
            float4 q[AQ];
#pragma unroll
            for (int x = 0; x < AR; x++) {
                int off = (a0 + x * RN) * BK + 4 * h;
                p[x] = *(const Quad *)(pa + (off ^ ((off >> 3) & 24)));
            }
#pragma unroll
            for (int y = 0; y < AQ; y++) {
                int off = (b0 + y * QN) * BK + 4 * h;
                q[y] = *(const float4 *)(qb + (off ^ ((off >> 3) & 28)));
            }
#pragma unroll
            for (int z = 0; z < 4; z++) {
#pragma unroll
                for (int x = 0; x < AR; x++) {
                    float val = fp(p[x].a[z]) * inv[x];
#pragma unroll
                    for (int y = 0; y < AQ; y++) {
                        acc[x][y] = __fmaf_rn(val, ((float *)&q[y])[z], acc[x][y]);
                    }
                }
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        arrive(addr(empty + j));
    }
#pragma unroll
    for (int y = 0; y < AQ; y++) {
        int col = cq + b0 + QN * y;
        if (col < N) {
#pragma unroll
            for (int x = 0; x < AR; x++)
                Out[(n * N + col) * M + start + a0 + RN * x] = acc[x][y];
        }
    }
}
#endif

// HPre and live read gradients, including cooperative row producers -----------------------
#if defined(MSAR_ADJOINT) || (defined(MSAR_CONTRACT) && PIPE)
#if PIPE
#if CS
constexpr int TILE_ROWS = 64, RING = 8;
#elif HISTORY
constexpr int TILE_ROWS = 128;
#else
constexpr int TILE_ROWS = 64;
#endif
// One release per row. Every writer orders its stores for the TMA
// consumer before thread zero publishes the tile completion count.
DEV void publish_row(int *counts, int row) {
    asm volatile("fence.proxy.async.global;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        int old;
        asm volatile("atom.release.gpu.global.add.s32 %0, [%1], 1;"
                     : "=r"(old)
                     : "l"(counts + row / TILE_ROWS)
                     : "memory");
    }
}
#endif
DEV Quad adjoint_load(const bf *src) {
#if PIPE
    return policy_quad(src, preserve());
#else
    return stream_quad(src);
#endif
}
DEV void adjoint_store(bf *dst, Quad value) {
#if PIPE
    policy_store(dst, value);
#else
    *(Quad *)dst = value;
#endif
}
DEV void pair(const u32 *a, u32 b0, u32 b1, float &x, float &y) {
    float s, t;
    uint4 w = *(const uint4 *)a;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=f"(x), "=f"(s), "=f"(y), "=f"(t)
        : "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w), "r"(b0), "r"(b1), "f"(0.f));
}
struct GradTile {
#if !HISTORY
    alignas(16) bf p[K];
#endif
    alignas(16) bf z[K];
    alignas(16) float dh[D];
    float tmp[4], scaled[4];
    alignas(4) bf dp[4];
};
DEV void hpre_barrier() {
#if HISTORY && CS
    // Only the first four warps produce the first reader's gradient.
    asm volatile("bar.sync 1, 128;" ::: "memory");
#else
    __syncthreads();
#endif
}
#if HISTORY && CS
DEV void history_tile(const bf *V, const float *G, const bf *DY, const float *NR, const bf *Raw,
                      const float *Inv, const float *Alpha, const u32 *W, float *DL, float *DA,
                      bf *DProj, GradTile &t, int row)
#elif HISTORY && PIPE
DEV void history_row(const bf *V, const float *G, const bf *DY, const float *NR, const bf *Raw,
                     const float *Inv, const float *Alpha, const u32 *W, float *DL, float *DA,
                     bf *DProj, bf *DV, int row, GradTile &t, int *counts)
#elif HISTORY
__global__ void history_adjoint(const bf *V, const float *G, const bf *DY, const float *NR,
                                const bf *Raw, const float *Inv, const float *Alpha, const u32 *W,
                                float *DL, float *DA, bf *DProj, bf *DV)
#elif PIPE
DEV void
produce_row(const bf *__restrict__ V, bf *P, const bf *__restrict__ X, const bf *__restrict__ Taps,
            int time, const float *__restrict__ A, const float *__restrict__ G,
            const bf *__restrict__ DY, const float *__restrict__ NR, const bf *__restrict__ Raw,
            const float *__restrict__ Inv, const float *__restrict__ Alpha, const u32 *__restrict__ W,
            const float *__restrict__ Q, const float *__restrict__ R, float *DL, float *DA, bf *DProj,
            bf *DV, bf *DP, float *DS, int row, GradTile &t, int *counts)
#else
__global__ void __launch_bounds__(128, 6)
    online_adjoint(const bf *V, bf *P, const bf *X, const bf *Taps, int time, const float *A,
                   const float *G, const bf *DY, const float *NR, const bf *Raw, const float *Inv,
                   const float *Alpha, const u32 *W, const float *Q, const float *R, float *DL,
                   float *DA, bf *DProj, bf *DV, bf *DP, float *DS
#if TERMINAL
                   ,
                   const float *Skip
#endif
    )
#endif
{
#if !PIPE && !(HISTORY && CS)
    __shared__ GradTile t;
    int row = blockIdx.x;
#endif
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int pos = row * 4 + warp;
    Quad dys[3];
#if !HISTORY
#if PIPE
    constexpr int rows = ROWS;
#else
    int rows = gridDim.x;
#endif
    int m = rows * 4;
    // The paired contraction expands X in its own tile. Only fallback
    // contractions require a global copy of the reconstructed prefix.
    if (REPLAY) {
#if RAW_PREFIX
        expand_rows<1, 128, false, 3, 4>(t.p, K, X, X, Taps, row, time, D, tid);
#else
        expand_prefix(t.p, X, Taps, row, time, tid);
#endif
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 3; ++i)
#if PIPE
        dys[i] = stream_quad(DY + row * D + i * 512 + tid * 4);
#else
        dys[i] = *(const Quad *)(DY + row * D + i * 512 + tid * 4);
#endif
    // Stage the merged streams once and keep this warp's V fragment in registers.
    Quad vs[12];
#pragma unroll
    for (int i = 0; i < 12; i++) {
        int col = i * 128 + 4 * lane, idx = warp * D + col;
        Quad v = adjoint_load(V + pos * D + col);
        Quad p = REPLAY ? *(Quad *)(t.p + idx) : adjoint_load(P + pos * D + col);
        if (!REPLAY)
            *(Quad *)(t.p + idx) = p;
#if !RAW_PREFIX
        else
            *(Quad *)(P + pos * D + col) = p;
#endif
        vs[i] = v;

        *(Quad *)(t.z + idx) = mix2(v, p, A[pos], A[pos + m]);
    }
    __syncthreads();
#endif
    // Reconstruct the exact BF16 inputs to HPre without writing global Z.
    float var = 0, hs[12];

    float norm = NR[row];
#pragma unroll
    for (int i = 0; i < 3; i++) {
        int f = i * 512 + 4 * tid;
        float h[4] = {};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int l = row * 4 + j, idx = j * D + f;
#if HISTORY && !(PIPE && CS)
#if PIPE
            Quad z = adjoint_load(V + l * D + f);
#else
            Quad z = *(const Quad *)(V + l * D + f);
#endif
            *(Quad *)(t.z + idx) = z;
#else
            Quad z = *(Quad *)(t.z + idx);
#endif
#pragma unroll
            for (int k = 0; k < 4; k++)
                h[k] += G[l] * fp(z.a[k]);
        }
#if HISTORY
        dys[i] = *(const Quad *)(DY + row * D + f);
#endif
#pragma unroll
        for (int k = 0; k < 4; k++) {
            hs[4 * i + k] = h[k];
            var = __fmaf_rn(fp(dys[i].a[k]) * h[k], norm, var);
        }
    }
#pragma unroll
    for (int i = 16; i > 0; i /= 2)
        var += __shfl_xor_sync(~0, var, i);
    if (!lane)
        t.tmp[warp] = var;
    hpre_barrier();
    float total = (t.tmp[0] + t.tmp[2]) + (t.tmp[1] + t.tmp[3]);
#pragma unroll
    for (int i = 0; i < 3; i++) {
        float4 vec;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            float sub = hs[4 * i + k] * norm * total;
            ((float *)&vec)[k] = __fmaf_rn(1536.f, fp(dys[i].a[k]), -sub) * ((1.f / D) * norm);
#if TERMINAL
            ((float *)&vec)[k] += Skip[row * D + i * 512 + tid * 4 + k];
#endif
        }
        *(float4 *)(t.dh + i * 512 + tid * 4) = vec;
    }
    hpre_barrier();
    // A warp now owns one stream. Reuse dH locally for all four dots.
    float dg[4] = {};
#pragma unroll
    for (int i = 0; i < 12; i++) {
        int col = i * 128 + lane * 4;
        Quad z = *(Quad *)(t.z + warp * D + col);
        float4 dh = *(float4 *)(t.dh + col);
#pragma unroll
        for (int k = 0; k < 4; k++)
            dg[k] += fp(z.a[k]) * ((float *)&dh)[k];
    }
    float g = G[pos], inv = Inv[row];
    float dl = sum4(dg[0], dg[1], dg[2], dg[3]) * (1.f - g) * g;
    float scaled = dl * rnd(*Alpha);
    if (!lane) {
        DL[pos] = dl;
        DA[pos] = dl * (fp(Raw[pos]) * inv);
        t.scaled[warp] = scaled * fp(Raw[pos]);
        t.dp[warp] = b16(scaled * inv);
#if CONTRACT
        // Adjacent tokens provide the pair of K elements for one
        // MMA operand. The first eight rows are the left overlap.
        int slot = 4 * (row / 2 + 4) + row % 2;
        int offset = 2 * warp * (rows + 8) + slot;
        DProj[offset] = b16(A[pos]);
        DProj[offset + 2] = b16(A[m + pos]);
        DProj[8 * (rows + 8) + 8 * (row / 2 + 4) + 2 * warp + row % 2] = t.dp[warp];
#elif PIPE
        // Pairs of projection gradients form one MMA operand. A history
        // row has no live mixture weights or query coefficients.
        DProj[(row / 2 * 4 + warp) * 2 + row % 2] = t.dp[warp];
#else
        DProj[pos] = t.dp[warp];
#endif
    }
#if PIPE && HISTORY && !CS
    publish_row(counts, row);
#else
    hpre_barrier();
#endif
    // All four gates are visible. The sparse MMA layout gives four BF16
    // projection gradients per lane with the reference tensor-core rounding.
    float dm =
        (-.5f * ((t.scaled[0] + t.scaled[1]) + (t.scaled[2] + t.scaled[3])) * ((inv * inv) * inv)) *
        (1.f / K);
#if !HISTORY
    float a0 = A[pos], a1 = A[m + pos];
#endif
    u32 wt = ((u32 *)t.dp)[lane % 2];
    u32 b0 = lane / 4 == (lane % 4) / 2 * 2 ? wt : 0;
    u32 b1 = lane / 4 == (lane % 4) / 2 * 2 + 4 ? wt : 0;
    // Unroll the channel tiles to overlap the independent weight loads
    // and MMA instructions. Preserve the per-lane accumulation order.
#if !HISTORY
    float av[4] = {}, ap[4] = {};
#endif
#pragma unroll
    for (int i = 0; i < 12; i++) {
        int col = i * 128 + lane * 4, idx = warp * D + col;
        const u32 *w = W + (warp * D + i * 128) * 2 + 4 * lane;
        float pr[4];
        pair(w, b0, b1, pr[0], pr[1]);
        pair(w + 128, b0, b1, pr[2], pr[3]);
        Quad z = *(Quad *)(t.z + idx), dv;
#if !HISTORY
        Quad v = vs[i], p = *(Quad *)(t.p + idx);
#endif
        float4 dh = *(float4 *)(t.dh + col);
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int k = 2 * j;
            u32 direct = pack2(((float *)&dh)[k] * g, ((float *)&dh)[k + 1] * g);
            u32 rms = pack2((fp(z.a[k]) * 2.f) * dm, (fp(z.a[k + 1]) * 2.f) * dm);
            u32 adj = add2(pack2(pr[k], pr[k + 1]), rms);
            u32 dz = add2(direct, adj);
#if HISTORY
            ((u32 *)&dv)[j] = dz;
#else
            u32 gv = mul2(((u32 *)&v)[j], dz), gp = mul2(((u32 *)&p)[j], dz);
            av[k] += low2(gv);
            av[k + 1] += high2(gv);
            ap[k] += low2(gp);
            ap[k + 1] += high2(gp);
            ((u32 *)&dv)[j] = mul2(dz, pack2(a0, a0));
            ((u32 *)&z)[j] = mul2(dz, pack2(a1, a1));
#endif
        }
#if HISTORY && CS
        *(Quad *)(t.z + idx) = dv;
#else
        adjoint_store(DV + pos * D + col, dv);
#endif
#if !HISTORY
        *(Quad *)(t.z + idx) = z;
#endif
    }
#if !HISTORY
    // V and P adjoints use the original two-way softmax, then query RMS.
    // The Z tile now holds the rounded value-path term for dP.
    float gv = rnd(sum4(av[0], av[1], av[2], av[3])) * a0;
    float gp = rnd(sum4(ap[0], ap[1], ap[2], ap[3])) * a1;
    float ds = __fmaf_rn(-a1, gv + gp, gp);
    if (!lane) {
        DS[pos] = __fmaf_rn(-a0, gv + gp, gv);
#if CONTRACT
        float2 *coeff = (float2 *)(DProj + 12 * (rows + 8));
        coeff[warp * rows + row] = float2{R[pos], ds};
#else
        DS[pos + m] = ds;
#endif
    }
#if PIPE
    // Publish all four streams before the independent prefix gradient.
    publish_row(counts, row);
#else
    __syncwarp();
#endif
    float grad[4] = {};
    // Preserve the last few query products in registers. The five-block
    // cooperative schedule can retain two more vectors per lane.
#if PIPE
    constexpr int keep = 5;
#else
    constexpr int keep = 3;
#endif
    constexpr int first = 12 - keep;
    float4 products[keep];
#pragma unroll 12
    for (int i = 0; i < 12; i++) {
        int idx = warp * D + i * 128 + lane * 4;
        float4 q = *(const float4 *)(Q + idx);
        Quad p = *(Quad *)(t.p + idx);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            float a = ds * ((float *)&q)[k];
            if (i >= first)
                ((float *)&products[i - first])[k] = a;
            grad[k] += a * fp(p.a[k]);
        }
    }
    // The old lane read offsets 0, 32, 64 and 96. Those four terms
    // now belong to lanes 8 positions apart. Preserve the serial fold
    // across quarters, then the XOR tree over the original 32 lanes.
#pragma unroll
    for (int k = 0; k < 4; k++) {
        float v = grad[k];
        grad[k] = ((v + __shfl_down_sync(~0, v, 8)) + __shfl_down_sync(~0, v, 16)) +
                  __shfl_down_sync(~0, v, 24);
    }
    float dr = (grad[0] + grad[1]) + (grad[2] + grad[3]);
#pragma unroll
    for (int off = 1; off <= 4; off *= 2)
        dr += __shfl_xor_sync(~0, dr, off);
    dr = __shfl_sync(~0, dr, 0);
    float r = R[pos];
    float dms = (-.5f * dr * ((r * r) * r)) * (1.f / D);
#pragma unroll
    for (int i = 0; i < 12; i++) {
        int col = i * 128 + lane * 4, idx = warp * D + col;
        float4 q;
        if (i >= first)
            q = products[i - first];
        else {
            q = *(const float4 *)(Q + idx);
            q.x *= ds;
            q.y *= ds;
            q.z *= ds;
            q.w *= ds;
        }
        Quad p = *(Quad *)(t.p + idx), z = *(Quad *)(t.z + idx), dp;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int k = j * 2;
            float x = ((float *)&q)[k] * r + (2.f * fp(p.a[k])) * dms;
            float y = ((float *)&q)[k + 1] * r + (2.f * fp(p.a[k + 1])) * dms;
            ((u32 *)&dp)[j] = add2(pack2(x, y), ((u32 *)&z)[j]);
        }
        adjoint_store(DP + pos * D + col, dp);
    }
#endif
}

#if HISTORY && CS
// Consume the first gradient in shared memory and combine it with the
// five live gradients and each source's contribution from later groups.
#if PIPE
DEV void group_row(int row, int *counts, GradTile &t, bf *V,
#else
__global__ void __launch_bounds__(256, 1)
    history_values(const bf *V,
#endif
                   const float *G, const bf *DY, const float *NR, const bf *Raw, const float *Inv,
                   const float *Alpha, const u32 *W, float *DL, float *DA, bf *DProj,
                   const bf *__restrict__ S0, const bf *__restrict__ S1, const bf *__restrict__ S2,
                   const bf *__restrict__ S3, const bf *__restrict__ B0, const bf *__restrict__ B1,
                   const bf *__restrict__ B2, const bf *__restrict__ B3, const bf *__restrict__ G1,
                   const bf *__restrict__ G2, const bf *__restrict__ G3, const bf *__restrict__ G4,
                   const bf *__restrict__ G5, const bf *__restrict__ We, bf *__restrict__ DW,
                   bf *__restrict__ O0, bf *__restrict__ O1, bf *__restrict__ O2, bf *__restrict__ O3) {
    static_assert(CS >= 2 && CS <= 4);
#if PIPE
    constexpr int m = ROWS * 4;
#else
    __shared__ GradTile t;
    int row = blockIdx.x, m = gridDim.x * 4;
#endif
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const bf *sx[4] = {S0, S1, S2, S3};
    const bf *future[4] = {B0, B1, B2, B3};
    const bf *dy[5] = {G1, G2, G3, G4, G5};
    bf *out[4] = {O0, O1, O2, O3};
    constexpr int N = 6;

    // Each pair of warps covers a stream. Reuse each value-gradient
    // vector across all completed sources.
    int id = tid % 64;
    int stream = tid / 64;
    int cur = row * 4 + stream;
#if PIPE
    // Regenerate the first read while bringing in the sources for dW.
    // Cache both sources after the projection scratch in shared memory.
    // The TMA reader only needs a bounded row ring for the projection.
    bf *saved = (bf *)(&t + 1);
    u32 coeff[CS];
#pragma unroll
    for (int i = 0; i < CS; ++i)
        coeff[i] = u32(We[i * m + cur]) * 0x10001u;
#pragma unroll
    for (int j = 0; j < 3; j++) {
        int idx = stream * D + (j * 64 + id) * 8;
        uint4 x = {};
#pragma unroll
        for (int i = 0; i < CS; i++) {
            uint4 a = *(const uint4 *)(sx[i] + row * K + idx);
            *(uint4 *)(saved + i * K + idx) = a;
#pragma unroll
            for (int k = 0; k < 4; k++)
                ((u32 *)&x)[k] = add2(mul2(((u32 *)&a)[k], coeff[i]), ((u32 *)&x)[k]);
        }
        *(uint4 *)(t.z + idx) = x;
        bf *dst = V + (row % (RING * TILE_ROWS)) * K + idx;
        asm volatile("st.global.L2::cache_hint.v4.u32 [%0],{%1,%2,%3,%4},%5;" ::"l"(dst), "r"(x.x),
                     "r"(x.y), "r"(x.z), "r"(x.w), "l"(preserve())
                     : "memory");
    }
    __syncthreads();
#endif
    if (tid < 128)
        history_tile(V, G, DY, NR, Raw, Inv, Alpha, W, DL, DA, DProj, t, row);
#if PIPE
    publish_row(counts, row);
#else
    __syncthreads();
#endif
    float dw[CS][N][2] = {};
    // One packed coefficient per lane leaves space for all the dW partials.
    u32 weight = lane < CS * N ? u32(We[lane * m + cur]) * 0x10001u : 0;
#if PIPE
    constexpr int unroll = 3;
#else
    constexpr int unroll = CS == 3 ? 4 : 2;
#endif
#pragma unroll unroll
    for (int j = 0; j < 12; j++) {
        int col = j * 128 + id * 2, off = cur * D + col;
        u32 dv[N];
        dv[0] = *(u32 *)(t.z + stream * D + col);
#pragma unroll
        for (int q = 1; q < N; q++)
            dv[q] = *(const u32 *)(dy[q - 1] + off);
#pragma unroll
        for (int c = 0; c < CS; c++) {
#if PIPE
            u32 v = *(const u32 *)(saved + c * K + stream * D + col), w[N];
#else
            u32 v = *(const u32 *)(sx[c] + off), w[N];
#endif
            u32 prev = *(const u32 *)(future[c] + off);
#pragma unroll
            for (int q = 0; q < N; q++) {
                u32 prod = mul2(v, dv[q]);
                dw[c][q][0] += low2(prod);
                dw[c][q][1] += high2(prod);
                w[q] = mul2(dv[q], __shfl_sync(~0, weight, q * CS + c));
            }
            *(u32 *)(out[c] + off) = add2(sum_values(w, N), prev);
        }
    }
    // Two adjacent lanes reconstruct the original four-channel serial
    // fold. Use the old dH tile for the final cross-warp add.
#pragma unroll
    for (int c = 0; c < CS; c++) {
#pragma unroll
        for (int q = 0; q < N; q++) {
            float x = dw[c][q][0], y = dw[c][q][1];
            x = ((x + y) + __shfl_down_sync(~0, x, 1)) + __shfl_down_sync(~0, y, 1);
#pragma unroll
            for (int a = 2; a < 32; a *= 2)
                x += __shfl_xor_sync(~0, x, a);
            if (!lane)
                t.dh[(warp * CS + c) * N + q] = x;
        }
    }
    __syncthreads();
    if (tid < CS * N * 4) {
        int s = tid / (CS * N), i = tid % (CS * N);
        DW[((i % N) * CS + (i / N)) * m + 4 * row + s] =
            b16(t.dh[s * 2 * CS * N + i] + t.dh[(s * 2 + 1) * CS * N + i]);
    }
}
#endif
#endif

// Cross-token contractions and cooperative grids ------------------------------------------
#if defined(MSAR_CONTRACT)
// Contract the HPre and query gradients from one TMA pass over V and P.
// A history-only read reuses the split-K projection with just V and dProj.
// One producer warp feeds two projection warps and one, two or eight
// query warps. For the cooperative grid, keep incomplete 16-token MMA
// fragments in registers. The independent reductions use overlapping tiles.
#ifndef RAW_PREFIX
#define RAW_PREFIX 0
#endif
#if HISTORY
constexpr int H = TILE_ROWS, ST = 2, AHEAD = 0, HALO = 0;
#elif PIPE
constexpr int H = TILE_ROWS, ST = 3, AHEAD = 1, HALO = 0;
#else
constexpr int H = 128, ST = RAW_PREFIX ? 3 : 2, AHEAD = 0, HALO = 8;
#endif
constexpr int NS = ROWS > 8192 ? 11 : 5;
#if CS
// Six warps each contract two sets of 16 columns. The seventh
// feeds the TMA stages, the eighth only works on producer CTAs.
constexpr int PACKS = 2, COLS = 96 * PACKS, QT = 0, NW = 7;
#else
constexpr int PACKS = 1, COLS = 32;
#if HISTORY
constexpr int QT = 0, NW = 3;
#else
constexpr int QT = ROWS == 4096 ? 8 * COLS : (H / 64) * COLS, NW = QT / 32 + 3;
#endif
#endif
#if ROWS == 4096
using Partial = float;
#else
using Partial = bf;
#endif
constexpr int SPAN = ((ROWS + 8 * NS - 1) / (8 * NS)) * 8;

constexpr int PLANE = (H + 2 * HALO) * COLS;
#if HISTORY
constexpr int STAGE = PLANE + 512;
#elif RAW_PREFIX
constexpr int STAGE = 2 * PLANE + 2560;
#elif PIPE
constexpr int STAGE = 2 * PLANE + 768;
#else
constexpr int STAGE = 2 * PLANE + (((H + 8) * 12 + H * 8 + 1023) / 1024 * 512);
#endif

DEV void bulk(void *dst, const void *src, int size, u32 bar) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
            addr(dst)),
        "l"(src), "r"(size), "r"(bar)
        : "memory");
}

DEV int loc(int k, int col) {
#if RAW_PREFIX
    return (col / 16) * (PLANE / 2) + k * 16 + col % 16;
#else
    // Wide tiles use a sequence of 32-column planes.
    int idx = ((col / 32) * H + k) * 32 + col % 32;
    // Invert the 64-byte TMA swizzle within the aligned stage.
    idx ^= (idx >> 3) & 24;
    return idx;
#endif
}
struct Acc {
    float v[4];
};
#if PIPE
// The split on K may bisect a 16-row fragment. Cache both mixed
// columns and the corresponding eight rows of projection gradients.
struct Part8 {
    u32 x, y, b;
};
DEV Part8 fragment8(const bf *z, int row, const uint2 *__restrict__ A, const u32 *__restrict__ Y,
                    int lane) {
    int ip = row / 2 + lane % 4;
    u32 b = Y[ip * 4 + lane / 4 % 4];
    u32 p0, p1;
    int col = (threadIdx.x - QT) / 32 * 16;
    unsigned s = addr(z + loc(row + lane % 8, col + (lane / 8 % 2) * 8));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(p0), "=r"(p1)
                 : "r"(s)
                 : "memory");
#if HISTORY
    return {p0, p1, b};
#else
    uint2 lo = A[ip];
    u32 v0, v1;
    s += PLANE * 2;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(v0), "=r"(v1)
                 : "r"(s)
                 : "memory");
    return {add2(mul2(v0, lo.x), mul2(p0, lo.y)), add2(mul2(v1, lo.x), mul2(p1, lo.y)), b};
#endif
}
DEV void mat_pair(Acc &a, Part8 l, Part8 h) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(a.v[0]), "+f"(a.v[1]), "+f"(a.v[2]), "+f"(a.v[3])
        : "r"(l.x), "r"(l.y), "r"(h.x), "r"(h.y), "r"(l.b), "r"(h.b));
}
#endif
DEV void mat(Acc &a, const bf *z, int row, const uint2 *__restrict__ A, const u32 *__restrict__ Y,
             int lane, bool half) {
    int j = lane / 4 % 4, u = lane % 4;
    int ip = row / 2 + u;
    u32 b0 = Y[ip * 4 + j], b1 = half ? 0 : Y[(ip + 4) * 4 + j];
    u32 p0, p1, p2, p3;
    int col = (threadIdx.x - QT) / 32 * 16;
    int r = (lane % 8) + (half ? 0 : (lane / 16) * 8);
    unsigned s = addr(z + loc(row + r, col + (lane / 8 % 2) * 8));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(p0), "=r"(p1), "=r"(p2), "=r"(p3)
                 : "r"(s)
                 : "memory");
#if HISTORY
    u32 z0 = p0, z1 = p1, z2 = p2, z3 = p3;
#else
    uint2 lo = A[ip], hi = half ? uint2{} : A[ip + 4];
    u32 v0, v1, v2, v3;
#if RAW_PREFIX
    // V has a 32-byte TMA swizzle. The regenerated P is planar.
    int vi = loc(row + r, col + (lane / 8 % 2) * 8);
    s = addr(z + PLANE + (vi ^ ((vi >> 3) & 8)));
#else
    s += PLANE * 2;
#endif
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                 : "r"(s)
                 : "memory");
    u32 z0 = add2(mul2(v0, lo.x), mul2(p0, lo.y)), z1 = add2(mul2(v1, lo.x), mul2(p1, lo.y));
    u32 z2 = add2(mul2(v2, hi.x), mul2(p2, hi.y)), z3 = add2(mul2(v3, hi.x), mul2(p3, hi.y));
#endif
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(a.v[0]), "+f"(a.v[1]), "+f"(a.v[2]), "+f"(a.v[3])
        : "r"(z0), "r"(z1), "r"(z2), "r"(z3), "r"(b0), "r"(b1));
}
DEV void write_w(Partial *w, Acc &a, int lane, int off, int j) {
    if (lane % 4 < 2) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int idx = (j * K + off + lane / 4 + (i / 2) * 8) * 4 + lane % 4 * 2 + i % 2;
#if ROWS == 4096
            w[idx] = a.v[i];
#else
            w[idx] = b16(a.v[i]);
#endif
        }
    }
    a = Acc{};
}
DEV void gate_part(const float *DA, const float *DB, float *Gates, int bid) {
    int lane = threadIdx.x % 32;
    // Reuse the producer warp once the last channel tile is in flight.
    // Each lane folds one coefficient in increasing token order, exactly
    // as the Triton fallback. The reduction has 64 disjoint parts.
    if (bid >= 64)
        return;
    int start = bid * 32 + lane;
    float a = 0, b = 0;
#pragma unroll 4
    for (int t = 0; t < ROWS / 512; t++) {
        a += DA[t * 2048 + start];
        b += DB[t * 2048 + start];
    }
    Gates[start] = a;
    Gates[2048 + start] = b;
}
#if RAW_PREFIX
// Four warps cover 144 positions of two streams, sharing the same
// causal window. Pair streams 0 and 3, or 1 and 2. Each pair uses
// exactly twelve ordered tap products per channel.
constexpr int CW = 4, R = 36 / CW, PRE = 2, SX = ST + PRE, XX = 160 * 16;
DEV void filtered_pair(bf *dst, int b, int ch, const u32 *samples, const float2 *taps, bool two_filters,
                       bool boundary) {
    float f[R] = {}, g[R] = {}, u[R] = {}, y[R] = {};
#pragma unroll
    for (int j = 0; j < 12; j++) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            bool short_filter = two_filters && j < 4;
            int lag = short_filter ? 3 - j : 11 - j;
            u32 v = samples[r + 11 - lag];
            // The first eight rows are the preceding tile's overlap.
            // Only the rows in the current sequence need left padding.
            if (boundary && b + r >= 8 && b + r < 8 + lag)
                v = 0;
            if (short_filter) {
                u[r] = __fmaf_rn(low2(v), taps[j].x, u[r]);
                y[r] = __fmaf_rn(high2(v), taps[j].y, y[r]);
            } else {
                f[r] = __fmaf_rn(low2(v), taps[j].x, f[r]);
                g[r] = __fmaf_rn(high2(v), taps[j].y, g[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        *(u32 *)(dst + loc(b + r, ch)) = two_filters ? pack2(u[r], y[r]) : samples[11 + r];
        *(u32 *)(dst + loc(b + r, ch + 16)) = pack2(f[r], g[r]);
    }
}
__global__ void __launch_bounds__((NW + CW) * 32, 2)
    replay_cross_grad(const __grid_constant__ Desc V, const __grid_constant__ Desc P,
                      const bf *__restrict__ aux, Partial *__restrict__ PW, float *__restrict__ PQ,
                      const bf *__restrict__ W, const float *DA, const float *DB, float *Gates)
#elif CS
__global__ void __launch_bounds__(256, 3)
    history_group(const __grid_constant__ Desc V, bf *Vp, const float *__restrict__ G,
                  const bf *__restrict__ DY, const float *__restrict__ NR, const bf *__restrict__ Raw,
                  const float *__restrict__ Inv, const float *__restrict__ Alpha,
                  const u32 *__restrict__ W, float *__restrict__ DL, float *__restrict__ DG,
                  bf *__restrict__ DProj, const bf *__restrict__ S0, const bf *__restrict__ S1,
                  const bf *__restrict__ B0, const bf *__restrict__ B1, const bf *__restrict__ G1,
                  const bf *__restrict__ G2, const bf *__restrict__ G3, const bf *__restrict__ G4,
                  const bf *__restrict__ G5, const bf *__restrict__ We, bf *__restrict__ DW,
                  bf *__restrict__ O0, bf *__restrict__ O1, Partial *__restrict__ PW,
                  float *__restrict__ Gates, int *__restrict__ counts)
#elif HISTORY
// The retrieved streams are already the BF16 projection input. Two warps
// consume the completed rows for dW. There is no query gradient here.
__global__ void __launch_bounds__(128, 8)
    history_joint(const __grid_constant__ Desc V, const bf *Vp, const float *G, const bf *DY,
                  const float *NR, const bf *Raw, const float *Inv, const float *Alpha, const u32 *W,
                  float *DL, float *DG, bf *DProj, bf *DV, Partial *PW, float *Gates, int *counts)
#elif PIPE
// A cooperative launch keeps the entire grid resident. Producers handle
// token rows in increasing ticket order. Consumers revisit the same
// activation tiles while the rows are still recent in L2.
__global__ void __launch_bounds__(128, 5)
    joint_adjoint(const __grid_constant__ Desc V, const __grid_constant__ Desc P, const bf *Vp, bf *Pp,
                  const bf *X, const bf *Taps, int time, const float *At, const float *G, const bf *DY,
                  const float *NR, const bf *Raw, const float *Inv, const float *Alpha, const u32 *W,
                  const float *Q, const float *R, float *DL, float *DG, bf *DProj, bf *DV, bf *DP,
                  float *DS, Partial *PW, float *PQ, float *Gates, int *counts)
#else
__global__ void cross_grad(const __grid_constant__ Desc V, const __grid_constant__ Desc P,
                           const bf *__restrict__ aux, Partial *__restrict__ PW, float *__restrict__ PQ,
                           const float *DA, const float *DB, float *Gates)
#endif
{
    extern __shared__ __align__(128) bf _z[];
#if PIPE
    static_assert(ROWS % 512 == 0);
    constexpr int consumers = K / COLS;
#if CS
    static_assert(CS == 2 && H == 64 && RING == 8 && sizeof(GradTile) == 18480);
    constexpr int lead = RING;
#elif HISTORY
    static_assert(sizeof(GradTile) <= 18480 && STAGE == 4608 && H == 128);
    constexpr int lead = 8;
#else
    static_assert(NW == 4 && STAGE == 4864 && H == 64);
    static_assert(sizeof(GradTile) <= 30848);
    constexpr int lead = 9;
#endif
#if CS
    // Every consumer acknowledges the completed TMA transfer before
    // producers may overwrite any row of this ring slot.
    constexpr int sample = 1;
#else
    // Bound the producer lead so recent P and V tiles can still be
    // served from L2. This sampled pacing never protects ring storage.
    constexpr int sample = 32;
#endif
    static_assert(consumers % sample == 0);
    int *done = counts + ROWS / H + 1;
    int producers = int(gridDim.x) - consumers;
    int bid = int(blockIdx.x) - producers;
    if (bid < 0) {
        GradTile &t = *(GradTile *)_z;
        // Alternate slots so a fast warp cannot overwrite a ticket
        // while a peer is still reading it after the end-of-row barrier.
        __shared__ int ticket[2];
        int phase = 0;
#pragma unroll 1
        for (int row = blockIdx.x; row < ROWS;) {
            int &next = ticket[phase];
            phase ^= 1;
            if (threadIdx.x == 0) {
                int v;
                asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;"
                             : "=r"(v)
                             : "l"(counts + ROWS / H)
                             : "memory");
                next = producers + v;
            }
#if CS
            group_row(row, counts, t, Vp, G, DY, NR, Raw, Inv, Alpha, W, DL, DG, DProj, S0, S1, nullptr,
                      nullptr, B0, B1, nullptr, nullptr, G1, G2, G3, G4, G5, We, DW, O0, O1, nullptr,
                      nullptr);
#elif HISTORY
            history_row(Vp, G, DY, NR, Raw, Inv, Alpha, W, DL, DG, DProj, DV, row, t, counts);
#else
            produce_row(Vp, Pp, X, Taps, time, At, G, DY, NR, Raw, Inv, Alpha, W, Q, R, DL, DG, DProj,
                        DV, DP, DS, row, t, counts);
#endif
            if (threadIdx.x == 0 && next < ROWS && next / H >= lead) {
                int idx = (next / H) - lead;
                while (true) {
                    int flag;
#if CS
                    asm volatile("ld.acquire.gpu.global.s32 %0,[%1];"
#else
                    asm volatile("ld.relaxed.gpu.global.s32 %0,[%1];"
#endif
                                 : "=r"(flag)
                                 : "l"(done + idx)
                                 : "memory");
                    if (flag >= consumers / sample)
                        break;
                    asm volatile("nanosleep.u32 64;");
                }
            }
            __syncthreads();
            row = next;
        }
        return;
    }
    const bf *aux = DProj;
    const float *DA = DG, *DB = DL;
#else
    int bid = blockIdx.x;
    // Allow an independent window kernel to start once all CTAs are resident.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
#if HISTORY
    const u32 *Y = (const u32 *)aux;
#else
    const uint2 *A = (const uint2 *)aux;
    const u32 *Y = (const u32 *)(aux + 8 * (ROWS + 8));
    const float2 *META = (const float2 *)(aux + 12 * (ROWS + 8));
#endif
    bf *z = _z + ((1024 - (addr(_z) & 1023)) & 1023) / 2;
#if RAW_PREFIX
    __shared__ unsigned long long full[ST], empty[ST], ready[ST], first[SX];
    int tid = threadIdx.x, lane = tid % 32;
    int n = blockIdx.x % 2, off = blockIdx.x / 2 * 16;
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < ST; i++) {
            init(addr(full + i), 1);
            init(addr(ready + i), CW * 32);
            init(addr(empty + i), (NW - 1) * 32);
        }
#pragma unroll
        for (int i = 0; i < SX; i++)
            init(addr(first + i), 1);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    // The raw window is issued two stages before V. Slot reuse waits
    // for both reductions and the convolution that supplies them.
    bf *xt = z + ST * STAGE;
    if (tid >= (NW - 1) * 32 && tid < NW * 32) {
        if (tid == (NW - 1) * 32) {
#pragma unroll
            for (int i = 0; i < PRE; i++) {
                copy_tma(xt + XX * i, &P, off, i * H - 24, addr(first + i));
                expect(addr(first + i), XX * 2);
            }
#pragma unroll 1
            for (int tile = 0; tile < ROWS / H; tile++) {
                int s = tile % ST;
                if (tile >= ST) {
                    wait(addr(empty + s), ((tile / ST) & 1) ^ 1);
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                }
                u32 bar = addr(full + s);
                bf *buf = z + s * STAGE;
                int row = tile * H - 8;
                if (tile + PRE < ROWS / H) {
                    int next = (tile + PRE) % SX;
                    copy_tma(xt + XX * next, &P, off, (tile + PRE) * H - 24, addr(first + next));
                    expect(addr(first + next), 2 * XX);
                }
                copy_tma(buf + PLANE, &V, off + n * D, row, bar);
                copy_tma(buf + PLANE + PLANE / 2, &V, off + (3 - n) * D, row, bar);

                char *meta = (char *)(buf + 2 * PLANE);
                bulk(meta, A + n * ((ROWS + 8) / 2) + tile * H / 2, (H + 8) * 4, bar);
                bulk(meta + (H + 8) * 4, A + (3 - n) * ((ROWS + 8) / 2) + tile * H / 2, (H + 8) * 4,
                     bar);
                bulk(meta + (H + 8) * 8, Y + tile * H * 2, (H + 8) * 8, bar);
                bulk(meta + (H + 8) * 16 + H * 8, META + (3 - n) * ROWS + tile * H, H * 8, bar);
                bulk(meta + (H + 8) * 16, META + n * ROWS + tile * H, H * 8, bar);
                expect(bar, PLANE * 2 + (H + 8) * 16 + H * 16);
            }
        }
        gate_part(DA, DB, Gates, bid);
        return;
    }

    if (tid >= NW * 32) {
        int tx = tid - NW * 32;
        int ch = tx % 8 * 2;

        int b = (tx / 8) * R;
        float2 taps[12];
#pragma unroll
        for (int j = 0; j < 12; j++) {
            u32 w = *(const u32 *)(W + ((n ? 0 : 12) + j) * D + off + ch);
            taps[j] = float2{low2(w), high2(w)};
        }
#pragma unroll 1
        for (int tile = 0; tile < ROWS / H; tile++) {
            int s = tile % ST;
            wait(addr(first + tile % SX), (tile / SX) & 1);
            if (tile >= ST)
                wait(addr(empty + s), ((tile / ST) & 1) ^ 1);
            bf *dst = z + s * STAGE;
            const bf *src = xt + XX * (tile % SX);
            u32 samples[R + 11];
#pragma unroll
            for (int j = 0; j < R + 11; j++)
                samples[j] = *(const u32 *)(src + (b + 5 + j) * 16 + ch);

            if (tile % (TIME / H) == 0 && b < 19 && b + R > 8) {
                if (n)
                    filtered_pair(dst, b, ch, samples, taps, true, true);
                else
                    filtered_pair(dst, b, ch, samples, taps, false, true);
            } else {
                if (n)
                    filtered_pair(dst, b, ch, samples, taps, true, false);
                else
                    filtered_pair(dst, b, ch, samples, taps, false, false);
            }
            arrive(addr(ready + s));
        }
        return;
    }
#else
    __shared__ unsigned long long full[ST], empty[ST];
    int tid = threadIdx.x, lane = tid % 32;
    int off = bid * COLS;
#if !HISTORY
    int n = off / D;
#endif
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < ST; i++) {
            init(addr(full + i), 1);
            init(addr(empty + i), (NW - 1) * 32);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
#if HISTORY
    // The consumer CTA needs one fewer warp than the row producer.
    if (tid >= NW * 32)
        return;
#endif
    if (tid >= (NW - 1) * 32) {
        if (tid == (NW - 1) * 32) {
            // Immutable inputs can be prefetched before the coefficients.
            // A reconstructed retrieval must wait for the row publication.
#pragma unroll 1
            for (int step = 0; step < ROWS / H + AHEAD; ++step) {
                if (step < ROWS / H) {
                    int future = step % ST;
                    if (step >= ST) {
                        wait(addr(empty + future), ((step / ST) & 1) ^ 1);
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    }
#if !CS
                    u32 bar = addr(full + future);
                    bf *buf = z + future * STAGE;
                    int row = step * H - HALO;
#if HISTORY
                    copy_tma(buf, &V, off, row, bar);
#else
                    copy_tma(buf, &P, off, row, bar);
                    copy_tma(buf + PLANE, &V, off, row, bar);
#endif
#endif
                }
                if (step < AHEAD)
                    continue;
                int tile = step - AHEAD, s = tile % ST;
                bf *buf = z + s * STAGE;
                u32 bar = addr(full + s);
#if PIPE
                // Each increment is a release RMW. The last value
                // covers all H rows of this tile.
                while (true) {
                    int ready;
                    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];"
                                 : "=r"(ready)
                                 : "l"(counts + tile)
                                 : "memory");
                    if (ready == H)
                        break;
                    asm volatile("nanosleep.u32 32;");
                }
                asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
#if CS
#pragma unroll
                for (int i = 0; i < COLS / 32; ++i)
                    copy_tma(buf + i * H * 32, &V, off + i * 32, (tile % RING) * H, bar);
#endif
#if HISTORY
                bulk(buf + PLANE, Y + tile * H * 2, H * 8, bar);
                expect(bar, PLANE * 2 + H * 8);
#else
                char *meta = (char *)(buf + 2 * PLANE);
                // Skip the leading padding when the preceding eight rows
                // are already held in the projection warps' registers.
                int first = tile * H + 8 - HALO;
                bulk(meta, A + n * ((ROWS + 8) / 2) + first / 2, (H + HALO) * 4, bar);
                bulk(meta + (H + HALO) * 4, Y + first * 2, (H + HALO) * 8, bar);
                bulk(meta + (H + HALO) * 12, META + n * ROWS + tile * H, H * 8, bar);
                expect(bar, PLANE * 4 + (H + HALO) * 12 + H * 8);
#endif
            }
        }
#if PIPE
        // All lanes must see the gate inputs acquired by the TMA issuer.
        __syncwarp();
#endif
#if CS
        for (int j = bid; j < 64; j += consumers)
            gate_part(DA, DB, Gates, j);
#else
        gate_part(DA, DB, Gates, bid);
#endif
        return;
    }
#endif
    int col = (tid - QT) / 32 * 16;
#if HISTORY
    int out_first = off + col;
#else
    int c = tid % COLS, j = tid / COLS;
#if RAW_PREFIX
    int out_c = off + (c >= 16 ? 3 - n : n) * D + c % 16;
    int out_w = off + (col ? 3 - n : n) * D;
#else
    int out_c = off + c, out_w = off + col;
#endif

#if ROWS == 4096
    float acc = 0;
#else
    float acc[512 / H] = {};
#endif

#endif
    int position[PACKS] = {}, segment[PACKS] = {};
    Acc sums[PACKS] = {};
#if PIPE
    Part8 fragments[PACKS] = {};
#endif

#pragma unroll 1
    for (int tile = 0; tile < ROWS / H; tile++) {
        int s = tile % ST;
#if RAW_PREFIX
        wait(addr(ready + s), (tile / ST) & 1);
#endif
        wait(addr(full + s), (tile / ST) & 1);
#if PIPE
        if (tid == 0 && bid % sample == 0) {
            int v;
#if CS
            asm volatile("fence.proxy.async.global;" ::: "memory");
            asm volatile("atom.release.gpu.global.add.s32 %0,[%1],1;"
#else
            asm volatile("atom.relaxed.gpu.global.add.s32 %0,[%1],1;"
#endif
                         : "=r"(v)
                         : "l"(done + tile)
                         : "memory");
        }

#endif
        const bf *src = z + s * STAGE;
        int begin = tile * H;
#if !HISTORY
        const char *meta = (const char *)(src + 2 * PLANE);
        if (tid < QT) {
            // The reference GEMM reduces eight interleaved rows at 4096
            // tokens, otherwise eight groups of 64 consecutive rows.
#if RAW_PREFIX
            const float2 *coeff = (const float2 *)(meta + (H + 8) * 16 + (c / 16) * (H * 8));
#else
            const float2 *coeff = (const float2 *)(meta + (H + HALO) * 12);
#endif
#if ROWS == 4096
#pragma unroll
            for (int r = 0; r < H / 8; r++) {
                int k = r * 8 + j;
                acc = __fmaf_rn(fp(src[loc(HALO + k, c)]) * coeff[k].x, coeff[k].y, acc);
            }
#else
            int pack = tile % (512 / H);
            float tmp = 0;
#pragma unroll
            for (int u = 0; u < 512 / H; u++)
                if (pack == u)
                    tmp = acc[u];
#pragma unroll 16
            for (int r = 0; r < 64; r++) {
                int k = j * 64 + r;
                tmp = __fmaf_rn(fp(src[loc(HALO + k, c)]) * coeff[k].x, coeff[k].y, tmp);
            }
#pragma unroll
            for (int u = 0; u < 512 / H; u++)
                if (pack == u)
                    acc[u] = tmp;
#endif
        } else
#endif
        {
            // cuBLAS handles the leading partial 32-token tile first.
            // Keep its 16- and 8-token fragments in that order and
            // carry unfinished MMA accumulators across stage boundaries.
#if HISTORY
            const uint2 *aa = nullptr;
            const u32 *yy = (const u32 *)(src + PLANE);
#elif RAW_PREFIX
            const uint2 *aa = (const uint2 *)(meta + (col / 16) * (H + 8) * 4);
            const u32 *yy = (const u32 *)(meta + (H + 8) * 8);
#else
            const uint2 *aa = (const uint2 *)meta;
            const u32 *yy = (const u32 *)(meta + (H + HALO) * 4);
#endif
#pragma unroll
            for (int stripe = 0; stripe < PACKS; ++stripe) {
                int &pos = position[stripe], &split = segment[stripe];
                Acc &a = sums[stripe];
#if PIPE
                Part8 &carry = fragments[stripe];
#endif
#if HISTORY
                int out_w = out_first + stripe * 96;
                const bf *src = z + s * STAGE + stripe * 96 * H;
#endif
                int until = begin + H;
#if PIPE
                // The interior of a split has a fixed number of MMA operations,
                // with either zero or one spanning a tile boundary.
                if (begin >= split * SPAN + 32 && until < min(ROWS, (split + 1) * SPAN)) {
                    if (pos == begin) {
#pragma unroll
                        for (int n = 0; n < H / 16; n++)
                            mat(a, src, n * 16, aa, yy, lane, false);
                        pos = until;
                    } else {
                        mat_pair(a, carry, fragment8(src, 0, aa, yy, lane));
#pragma unroll
                        for (int n = 0; n < H / 16 - 1; n++)
                            mat(a, src, n * 16 + 8, aa, yy, lane, false);
                        carry = fragment8(src, H - 8, aa, yy, lane);
                        pos = until - 8;
                    }
                } else {
                    if (pos < begin) {
                        mat_pair(a, carry, fragment8(src, 0, aa, yy, lane));
                        pos += 16;
                        if (pos == min((split + 1) * SPAN, ROWS)) {
                            write_w(PW, a, lane, out_w, split);
                            split++;
                        }
                    }
#endif
                    while (pos < until) {
                        int start = split * SPAN;
                        int stop = min(start + SPAN, ROWS);
                        int pad = (stop - start) % 32;
                        if ((pos == start && pad % 16 != 0) || (pos == start + 16 && pad == 24)) {
                            if (pad == 24 && pos == start) {
                                if (pos + 16 > until)
                                    break;
                                mat(a, src, HALO + pos - begin, aa, yy, lane, false);
                                pos += 16;
                                if (pos >= until)
                                    break;
                            }
                            mat(a, src, HALO + pos - begin, aa, yy, lane, true);
                            pos += 8;
                        }
                        int end = min(until, stop);
                        while (pos + 16 * 8 <= end) {
#pragma unroll 8
                            for (int i = 0; i < 8; i++)
                                mat(a, src, HALO + pos - begin + i * 16, aa, yy, lane, false);
                            pos += 16 * 8;
                        }
                        while (pos + 16 <= end) {
                            mat(a, src, HALO + pos - begin, aa, yy, lane, false);
                            pos += 16;
                        }
                        if (pos != stop)
                            break;
                        write_w(PW, a, lane, out_w, split);
                        split++;
                    }
#if PIPE
                    if (pos < until)
                        carry = fragment8(src, H - 8, aa, yy, lane);
                }
#endif
            }
        }

        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        arrive(addr(empty + s));
    }
#if !HISTORY
    if (tid < QT) {
#if ROWS == 4096
        PQ[j * K + out_c] = acc;
#else
#pragma unroll
        for (int i = 0; i < 512 / H; i++)
            PQ[(j + i * (H / 64)) * K + out_c] = acc[i];
#endif
    }
#endif
}
#endif

// Source and query gradient tiles ---------------------------------------------------------
#if defined(MSAR_SOURCE)
#if NQ
// Several blocks visit one 256-token slab. Keep the BF16 source available
// to the query and source products, and stream the single-use value gradient.
// Cache hints affect placement only. The blocks do not exchange results.
// Each query warp forms an independent 256-term FP32 dot product
// for each channel and query. The shared buffers are private to the warp.
constexpr int AR = 8;
constexpr int BD = RN * AR;
constexpr int BQ = 32 / RN * AQ;
static_assert(BK * BD % 256 == 0 && D % (4 * BD) == 0);
// A lane writes eight adjacent scaled values as two float4 vectors.
// Swap neighboring vectors every eight vectors so the first and second
// stores each cover distinct banks. Both indices include the row offset.
DEV int scaled_slot(int i) { return (i ^ ((i >> 3) & 1)) * 4; }
DEV void query_parts(const bf *__restrict__ P, const float *const *S, const float *__restrict__ R,
                     float *__restrict__ Out, int M, int job, float *buffer) {
    int lane = threadIdx.x % 32, start = job % (1536 / BD) * BD, n = blockIdx.z,
        by = job / (1536 / BD) * BQ, base = blockIdx.y * 256;
    int a0 = lane % RN, b0 = lane / RN;
    alignas(16) float acc[AQ][AR] = {};
    float *scaled = buffer + (threadIdx.x / 32) * (BD + BQ) * BK;
    float *grad = scaled + BD * BK;
    constexpr int NUM = (BQ * BK + 127) / 128;
    // Reverse the group pointers to restore forward order for dQ.
    const float *scores[NUM];
#pragma unroll
    for (int i = 0; i < NUM; i++) {
        int k = i * 32 + lane;
        int q = by + k / (BK / 4);
        int tok = base + k % (BK / 4) * 4;
        int off = 0;
        scores[i] = nullptr;
#pragma unroll
        for (int g = NG - 1; g >= 0; g--) {
            int len = (COUNTS >> (4 * g)) & 15;
            if (q >= off && q < off + len)
                scores[i] = S[g] + (n * len + q - off) * M + tok;
            off += len;
        }
    }
    // Pipeline the next source vectors and their RMS factors while this
    // warp consumes the current tile. The first tile has no predecessor.
    constexpr int blocks = BK * BD / 256;
    uint4 pending[blocks];
    float scale[blocks];
    float4 ds[NUM];
#pragma unroll
    for (int i = 0; i < blocks; i++) {
        int k = i * 32 + lane;
        int j = k / (BD / 8), col = k % (BD / 8) * 8;
        int idx = (base + j) * 4 + n;
        pending[i] = policy_two(P + idx * D + start + col);
        scale[i] = R[idx];
    }
#pragma unroll 1
    for (int h = 0; h < 256; h += BK) {
#pragma unroll
        for (int i = 0; i < NUM; i++) {
            int k = i * 32 + lane;
            int j = k / (BK / 4);
            ds[i] = (j < BQ && scores[i]) ? *(const float4 *)(scores[i] + h) : float4{};
        }
#pragma unroll
        for (int i = 0; i < blocks; i++) {
            int k = i * 32 + lane;
            int j = k / (BD / 8), col = k % (BD / 8) * 8;
            int idx = (base + h + j) * 4 + n;
            uint4 p = pending[i];
            float inv = scale[i];
            if (h + BK < 256) {
                pending[i] = policy_two(P + (idx + 4 * BK) * D + start + col);
                scale[i] = R[idx + 4 * BK];
            }
#pragma unroll
            for (int z = 0; z < 2; z++) {
                float4 v;
#pragma unroll
                for (int d = 0; d < 4; d++)
                    ((float *)&v)[d] = fp(((bf *)&p)[z * 4 + d]) * inv;
                *(float4 *)(scaled + scaled_slot(2 * k + z)) = v;
            }
        }
#pragma unroll
        for (int i = 0; i < NUM; i++)
            if (i * 32 + lane < BQ * BK / 4)
                ((float4 *)grad)[i * 32 + lane] = ds[i];
        __syncwarp();
#pragma unroll
        for (int k = 0; k < BK; k++) {
            alignas(16) float v[AR];
#pragma unroll
            for (int j = 0; j < AR / 4; j++)
                *(float4 *)(v + 4 * j) =
                    *(const float4 *)(scaled + scaled_slot(k * (BD / 4) + a0 + j * RN));
#pragma unroll
            for (int y = 0; y < AQ; y++) {
                float a = grad[(b0 + y * (32 / RN)) * BK + k];
#pragma unroll
                for (int x = 0; x < AR; x++)
                    acc[y][x] = __fmaf_rn(a, v[x], acc[y][x]);
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int y = 0; y < AQ; y++) {
        int query = by + b0 + y * (32 / RN);
        if (NQ % BQ == 0 || query < NQ) {
#pragma unroll
            for (int j = 0; j < AR / 4; j++) {
                float *dst = Out + ((blockIdx.y * 4 + n) * NQ + query) * D + start + 4 * (a0 + j * RN);
                *(float4 *)dst = *(float4 *)(acc[y] + 4 * j);
            }
        }
    }
}
#endif

// A CTA contracts four tokens with the same queries. The FP32 adjoint
// for each channel remains in registers through the final BF16 value add.
// Each group's serial FMA chain precedes the reverse-order group sum.
__global__ void __launch_bounds__(128, 3)
    source_grad(const bf *P, const float *R, const float *Q0, const float *S0, const float *Q1,
                const float *S1, const float *Q2, const float *S2, const float *Q3, const float *S3,
                const float *Q4, const float *S4, const float *Q5, const float *S5, const float *Q6,
                const float *S6, const float *Q7, const float *S7, const bf *V, bf *Out, int M
#if NQ
                ,
                float *Part
#endif
    ) {
#if NQ
    // Schedule query CTAs just ahead of the 64 source CTAs reading
    // the same slab. Adjacent slabs use the same stream and weights.
    constexpr int num = (D / BD) * ((NQ + BQ - 1) / BQ) / 4;
    int job = (blockIdx.x + 64) % (64 + num);
    __shared__ __align__(16) float work[(BD + BQ) * BK * 4 > 4 * D ? (BD + BQ) * BK * 4 : 4 * D];
    if (job >= 64) {
        const float *GS[8] = {S0, S1, S2, S3, S4, S5, S6, S7};
        int idx = (job - 64) * 4 + threadIdx.x / 32;
        if (idx < (D / BD) * ((NQ + BQ - 1) / BQ))
            query_parts(P, GS, R, Part, M, idx, work);
        return;
    }
    int b = blockIdx.y * 256 + job * 4, n = blockIdx.z;
#else
    int b = blockIdx.x * 4, n = blockIdx.y;
#endif
    constexpr int BR = 4, VEC = 12;
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;

    constexpr int NT = 1536 / VEC;

    constexpr int L = VEC / 4;
    const float *qptr[8] = {Q0, Q1, Q2, Q3, Q4, Q5, Q6, Q7},
                *sptr[8] = {S0, S1, S2, S3, S4, S5, S6, S7};
    // Finish one four-channel slice across all groups before starting
    // the next. The per-channel FMA chain and group order are unchanged.
    float acc[BR][VEC] = {};
#pragma unroll
    for (int o = 0; o < L; o++) {
#pragma unroll
        for (int g = 0; g < NG; g++) {
            const float *Q = qptr[g], *DS = sptr[g];
            int len = (COUNTS >> (4 * g)) & 15;
            float partial[BR][4] = {};
#pragma unroll
            for (int j = 0; j < 6; j++) {
                if (j >= len)
                    continue;
                const float *ptr = DS + (n * len + j) * M + b;
                const float *q = Q + (j * 4 + n) * D + tid * 4 + o * NT * 4;
                float4 w = *(const float4 *)q;
                alignas(16) float x[BR];
                *(float4 *)x = *(const float4 *)ptr;
#pragma unroll
                for (int k = 0; k < BR; k++) {
#pragma unroll
                    for (int i = 0; i < 4; i++)
                        partial[k][i] = __fmaf_rn(x[k], ((float *)&w)[i], partial[k][i]);
                }
            }
#pragma unroll
            for (int k = 0; k < BR; k++) {
#pragma unroll
                for (int i = 0; i < 4; i++)
                    acc[k][4 * o + i] += partial[k][i];
            }
        }
    }
    // Transpose each row's products into the same 128 serial sums
    // and adjacent-lane reduction as the reference RMS backward.
#if NQ
    float (*tmp)[D] = (float (*)[D])work;
#else
    __shared__ __align__(16) float tmp[BR][D];
#endif
    Quad src[BR][L], val[BR][L];
#pragma unroll
    for (int k = 0; k < BR; k++) {
#pragma unroll
        for (int o = 0; o < L; o++) {
            int col = tid * 4 + o * NT * 4, pos = ((b + k) * 4 + n) * D + col;
#if NQ
            src[k][o] = policy_quad(P + pos, preserve());
            val[k][o] = policy_quad(V + pos, temporary());
#else
            src[k][o] = stream_quad(P + pos);
            val[k][o] = stream_quad(V + pos);
#endif
            float4 z;
#pragma unroll
            for (int i = 0; i < 4; i++)
                ((float *)&z)[i] = fp(src[k][o].a[i]) * acc[k][4 * o + i];
            *(float4 *)(tmp[k] + col) = z;
        }
    }
    __syncthreads();
    {
        int u = warp;
        float g[4] = {};
#pragma unroll
        for (int i = 0; i < 12; i++) {
#pragma unroll
            for (int j = 0; j < 4; j++)
                g[j] += tmp[u][128 * i + 32 * j + lane];
        }
        float dr = sum4(g[0], g[1], g[2], g[3]);
        float r = R[(b + u) * 4 + n];
        __syncwarp();
        if (lane == 0) {
            tmp[u][0] = r;
            tmp[u][1] = (-.5f * dr * ((r * r) * r)) * (1.f / D);
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < BR; k++) {
        float r = tmp[k][0], dm = tmp[k][1];
#pragma unroll
        for (int o = 0; o < L; o++) {
            Quad dst;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float x = fp(src[k][o].a[i]);
                float v = r * acc[k][4 * o + i] + (2.f * x) * dm;
                dst.a[i] = b16(rnd(v) + fp(val[k][o].a[i]));
            }
            bf *out = Out + ((b + k) * 4 + n) * D + tid * 4 + o * NT * 4;
#if NQ
            policy_store(out, dst);
#else
            *(Quad *)out = dst;
#endif
        }
    }
}
#endif

// Paired history value gradients ----------------------------------------------------------
#if defined(MSAR_TAIL)
// Adjacent pairs of grouped reads send the later weights and input
// gradients back one group. Only the newest source is needed immediately.
// Each warp reduces one full stream row in the same order as _value_grad.
#if MIDDLE && !LAST
__global__ void __launch_bounds__(160, 3)
#else
__global__ void
#endif
    tail_value_grad(const bf *W, bf *DW, const bf *V0, const bf *V1, const bf *V2, const bf *V3,
                    const bf *V4,
#if !MIDDLE || LAST
                    const bf *V5,
#endif
#if !MIDDLE
                    const bf *V6,
#endif
                    const bf *G0, const bf *G1, const bf *G2, const bf *G3,
#if MIDDLE || !LAST
                    const bf *G4, const bf *G5,
#endif
#if LAST
#if MIDDLE
                    const bf *Future,
#else
                    const bf *V7,
#endif
                    bf *Out
#else
                const bf *Next, const bf *G6, const bf *G7, const bf *G8, const bf *G9,
#if MIDDLE
                const bf *G10, const bf *G11, const bf *F0, const bf *F1, const bf *F2, const bf *F3,
                const bf *F4,
#endif
                bf *O0, bf *O1, bf *O2, bf *O3, bf *O4
#if !MIDDLE
                ,
                bf *O5, bf *O6
#endif
#endif
    ) {
#if MIDDLE && LAST
    constexpr int C = 6, Q = 6, N = 6, EXTRA = 3;
    const bf *gr[N] = {G0, G1, G2, G3, G4, G5};
    const bf *source[C] = {V0, V1, V2, V3, V4, V5};
#elif LAST
    constexpr int C = 8, Q = 4, N = 4, EXTRA = 4;
    const bf *gr[N] = {G0, G1, G2, G3};
    const bf *source[C] = {V0, V1, V2, V3, V4, V5, V6, V7};
#elif MIDDLE
    constexpr int C = 5, Q = 6, N = 12;
    const bf *source[C] = {V0, V1, V2, V3, V4};
    const bf *gr[N] = {G0, G1, G2, G3, G4, G5, G6, G7, G8, G9, G10, G11};
    const bf *next[C] = {F0, F1, F2, F3, F4};
    const bf *future = F0;
    bf *dst[C] = {O0, O1, O2, O3, O4};
#else
    constexpr int C = 7, Q = 6, N = 10;
    const bf *source[C] = {V0, V1, V2, V3, V4, V5, V6};
    const bf *gr[N] = {G0, G1, G2, G3, G4, G5, G6, G7, G8, G9};
    bf *dst[C] = {O0, O1, O2, O3, O4, O5, O6};
#endif
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, row = blockIdx.x, m = gridDim.x;
    const bf *v = V0;
#if !LAST
    bf *out = O0;
#endif
#pragma unroll
    for (int i = 1; i < C; i++)
        if (warp == i) {
            v = source[i];
#if !LAST
            out = dst[i];
#if MIDDLE
            future = next[i];
#endif
#endif
        }
    __shared__ __align__(16) bf tile[N * D];
#pragma unroll
    for (int item = 0; item < (N + C - 1) / C; item++) {
        int k = warp + item * C;
        if (k < N) {
            const bf *src = gr[0];
#pragma unroll
            for (int j = 1; j < N; j++)
                if (k == j)
                    src = gr[j];
            src += row * D;
#pragma unroll
            for (int j = 0; j < 6; j++) {
                int pos = lane * 8 + j * 256;
                unsigned int addr = __cvta_generic_to_shared(tile + k * D + pos);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(addr), "l"(src + pos)
                             : "memory");
            }
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
#if MIDDLE && !LAST
    // Overlap the five source and incoming gradient reads with staging
    // of all twelve input gradients. Each thread retains 48 BF16 pairs.
    uint2 val[12], prev[12];
#pragma unroll
    for (int i = 0; i < 12; i++) {
        val[i] = *(const uint2 *)(v + row * D + i * 128 + lane * 4);
        prev[i] = *(const uint2 *)(future + row * D + i * 128 + lane * 4);
    }
#endif
    u32 ws[N];
#if LAST
    if (warp >= C) {
#pragma unroll
        for (int i = 0; i < Q; i++)
            ws[i] = u32(W[(i * C + C - 1) * m + row]) * 0x10001u;
    }
#else
#pragma unroll
    for (int i = 0; i < N; i++)
        ws[i] = u32(i < Q ? W[(i * C + warp) * m + row] : Next[((i - Q) * (C + 1) + warp) * m + row]) *
                0x10001u;
#endif
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
#if LAST
    // Extra warps compute the new source while the other warps
    // independently accumulate all the weight dot products.
    if (warp >= C) {
#pragma unroll
        for (int j = 0; j < 24 / EXTRA; j++) {
            int col = j * EXTRA * 64 + (warp - C) * 64 + 2 * lane;
            u32 z[Q];
#pragma unroll
            for (int i = 0; i < Q; i++)
                z[i] = mul2(*(u32 *)(tile + i * D + col), ws[i]);
            u32 merged = sum_values(z, Q);
#if MIDDLE
            merged = add2(merged, *(const u32 *)(Future + row * D + col));
#endif
            *(u32 *)(Out + row * D + col) = merged;
        }
        return;
    }
#endif
    float dw[Q][4] = {};
#if LAST || MIDDLE
#pragma unroll
#else
#pragma unroll 2
#endif
    for (int j = 0; j < 12; j++) {
        int col = j * 128 + 4 * lane;
#if MIDDLE && !LAST
        uint2 x = val[j];
#else
        uint2 x = *(const uint2 *)(v + row * D + col);
#endif
#if !LAST
        uint2 z[N], res;
#endif
#pragma unroll
        for (int i = 0; i < N; i++) {
            uint2 g = *(const uint2 *)(tile + i * D + col);
            if (i < Q) {
                u32 a = mul2(g.x, x.x), b = mul2(g.y, x.y);
                dw[i][0] += low2(a);
                dw[i][1] += high2(a);
                dw[i][2] += low2(b);
                dw[i][3] += high2(b);
            }
#if !LAST
            z[i].x = mul2(g.x, ws[i]);
            z[i].y = mul2(g.y, ws[i]);
#endif
        }
#if !LAST
#pragma unroll
        for (int pack = 0; pack < 2; pack++) {
            u32 vec[N];
#pragma unroll
            for (int i = 0; i < N; i++)
                vec[i] = pack == 0 ? z[i].x : z[i].y;
            u32 second = sum_values(vec + Q, N - Q);
#if MIDDLE
            second = add2(second, ((u32 *)(prev + j))[pack]);
#endif
            ((u32 *)&res)[pack] = add2(sum_values(vec, Q), second);
        }
        *(uint2 *)(out + row * D + col) = res;
#endif
    }
#pragma unroll
    for (int i = 0; i < Q; i++) {
        bf y = b16(sum4(dw[i][0], dw[i][1], dw[i][2], dw[i][3]));
        if (lane == 0)
            DW[(i * C + warp) * m + row] = y;
    }
}
#endif

// TMA convolution backward ----------------------------------------------------------------
#if defined(MSAR_WINDOW)
// A 32-row lane keeps the same tap accumulator over successive slices
// of a larger TMA tile. Align dX with dW at the same time index and put
// the halo on opposite sides of X and G. Both ends use TMA zero fill.
// Skip stream zero when the embedding carries its own direct gradient.
#ifndef INITIAL
#define INITIAL 0
#endif
constexpr int H = SPAN + 11, PRE = 1;
DEV void load_pair(bf *dst, const Desc *map, int col, int row, int b, u32 bar) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], "
                 "[%1, {%2,%3,%4}], [%5];" ::"r"(addr(dst)),
                 "l"(map), "r"(col), "r"(row), "r"(b), "r"(bar)
                 : "memory");
}

DEV void load_all(bf *dst, const Desc *map, int col, int row, int b, u32 bar) {
    asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], "
                 "[%1, {%2,%3,%4,%5}], [%6];" ::"r"(addr(dst)),
                 "l"(map), "r"(col), "r"(row), "r"(INITIAL), "r"(b), "r"(bar)
                 : "memory");
}
constexpr int T = (SPAN + 12) * BD, NT = 16 * BD;
static_assert(PRE <= ST - 2 && SPAN % 32 == 0 && (BD == 16 || BD == 32));
__global__ void __launch_bounds__(NT, 32 / BD)
    window_grad(const __grid_constant__ Desc X, const __grid_constant__ Desc G,
                const __grid_constant__ Desc Carry, const bf *W, bf *DX, float *Parts, int time,
                int carry) {
    int l = threadIdx.x % (BD / 2) * 2, r = threadIdx.x / (BD / 2);
    int b = blockIdx.y, c = blockIdx.x * BD + l;
    int start = b * time;
    extern __shared__ __align__(128) float v[];
    __shared__ unsigned long long full[ST];
    bf *stages = (bf *)v;
    int tid = threadIdx.x;
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < ST; i++) {
            init(addr(full + i), 1);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }

    __syncthreads();
    float acc[24][2] = {};
    u32 wt[24];
#pragma unroll
    for (int k = 0; k < 24; k++)
        wt[k] = *(const u32 *)(W + k * D + c);
// Preload the next tile. The block barrier after its wait also
// protects the previous slot until the last reader has left.
#pragma unroll 1
    for (int loop = 0; loop < time / SPAN + PRE; loop++) {
        int wr = loop % ST;
        if (!tid && loop < time / SPAN) {
            int col = blockIdx.x * BD;
            bf *dst = stages + wr * T * 6;
            int pos = loop * SPAN;
            u32 bar = addr(full + wr);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            load_all(dst, &G, col, pos, b, bar);
            load_pair(dst + 4 * T, &X, col, pos - 11, b, bar);
            if (carry)
                load_pair(dst + 5 * T, &Carry, col, pos, b, bar);
            expect(bar, ((5 - INITIAL) * H + carry * SPAN) * 2 * BD);
        }
        if (loop < PRE)
            continue;
        int step = loop - PRE;
        int slot = step % ST;
        wait(addr(full + slot), (step / ST) & 1);
        __syncthreads();
#pragma unroll 1
        for (int offset = 0; offset < SPAN; offset += 32) {
            int t = step * SPAN + r + offset;
            int ix = slot * T * 6 + 2 * tid + offset * BD;
            u32 direct = INITIAL ? 0 : *(u32 *)(stages + ix);
            if (carry)
                direct = add2(direct, *(u32 *)(stages + 5 * T + ix));
            u32 dx = 0;
#pragma unroll
            for (int i = 2; i >= 0; i--) {
                u32 cur = *(u32 *)(stages + (i + 1 - INITIAL) * H * BD + ix);
                float f = 0, b = 0;
#pragma unroll
                for (int j = 0; j < 4 * (i + 1); j++) {
                    int k = i * (i + 1) * 2 + j;
                    int lag = 4 * (i + 1) - 1 - j;
                    u32 x = *(u32 *)(stages + 4 * T + (ix + (11 - lag) * BD));
                    u32 gy = *(u32 *)(stages + (i + 1 - INITIAL) * H * BD + (ix + lag * BD));
                    acc[k][0] = __fmaf_rn(low2(cur), low2(x), acc[k][0]);
                    acc[k][1] = __fmaf_rn(high2(cur), high2(x), acc[k][1]);
                    f = __fmaf_rn(low2(gy), low2(wt[k]), f);
                    b = __fmaf_rn(high2(gy), high2(wt[k]), b);
                }
                dx = add2(dx, pack2(f, b));
            }
            *(u32 *)(DX + (start + t) * D + c) = INITIAL ? dx : add2(dx, direct);
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 24; k++) {
        *(float2 *)(v + (k * 32 + r) * BD + l) = float2{acc[k][0], acc[k][1]};
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 24; k += 8) {
        int a = k + r / 4, y = r % 4;
#pragma unroll
        for (int e = 0; e < 2; e++) {
            float parts[2];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                float *p = v + (a * 32 + y + i * 4) * BD + l + e;
                parts[i] = p[0] + p[16 * BD];
                parts[i] += p[8 * BD] + p[24 * BD];
            }
            v[(a * 32 + y) * BD + l + e] = parts[0] + parts[1];
        }
    }
    __syncthreads();
    if (r < 24) {
#pragma unroll
        for (int e = 0; e < 2; e++) {
            float *p = v + r * 32 * BD + l + e;
            Parts[(b * 24 + r) * D + c + e] = (p[0] + p[2 * BD]) + (p[BD] + p[3 * BD]);
        }
    }
    // The window uses no output from the concurrent channel reduction.
    // Join before returning so that the next kernel can consume both.
    asm volatile("griddepcontrol.wait;" ::: "memory");
}
#endif

// Convolution backward without TMA --------------------------------------------------------
#if defined(MSAR_WRITER)
// Each thread owns a pair of channels and one of 32 time lanes.
// Keep the FP32 tap accumulations separate and round only the residual
// paths with packed BF16 additions.
#ifndef INITIAL
#define INITIAL 0
#endif
constexpr int STAGES = 5;
constexpr int PREF = 2;
static_assert(BD == 8 || BD == 16);
static_assert(PREF <= STAGES - 3);
__global__ void __launch_bounds__(16 * BD, BD == 16 ? 2 : 3)
    writer_grad(const bf *X, const bf *G, const bf *W, const bf *Carry, bf *DX, float *Parts, int time,
                int stride, int carry) {
    int l = threadIdx.x % (BD / 2) * 2, r = threadIdx.x / (BD / 2);
    int b = blockIdx.y, c = blockIdx.x * BD + l;
    int start = b * time;
    __shared__ __align__(16) float v[24 * 32 * BD];
    float acc[24][2] = {};
    u32 wt[24];
#pragma unroll
    for (int k = 0; k < 24; k++)
        wt[k] = *(const u32 *)(W + k * D + c);
    constexpr int T = 32 * BD;
    constexpr int PITCH = (STAGES + 1) * T;
    // Stage the four dP streams, X and the carry in separate rings.
    // Adjacent 32-token slots give every lane a contiguous causal window.
    // Two slots behind the reader stay untouched until every warp advances.
    static_assert(6 * PITCH * sizeof(bf) <= sizeof(v));
    bf *stages = (bf *)v;
    int tid = threadIdx.x;
    int row = tid / (BD / 8) % 32;
    int group = tid / (4 * BD);
    int x0 = tid % (BD / 8) * 8;
    int cbase = blockIdx.x * BD + x0;

    const bf *ptr = G + ((start + row) * 4 + (group + 1) % 4) * D + cbase;
    const bf *side = group == 0 ? X + (start + row) * stride + cbase
                                : (carry ? Carry : X) + (start + row) * D + cbase;
    int wr = T, rd = T;
    for (int base = -PREF * 32; base <= time; base += 32) {
        int pre = base + PREF * 32;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int s = group + 4 * j;
            if (s < 6 && (!INITIAL || s < 3 || s == 4)) {
                int delay = s == 3 || s == 5 ? 11 : 0;
                int pitch = j ? (group ? D : stride) : 4 * D;
                const bf *p = j ? side : ptr;
                int sample = pre + row - delay;
                int valid = sample >= 0 && sample < time && (s != 5 || carry);
                unsigned int addr = __cvta_generic_to_shared(stages + s * PITCH + wr + row * BD + x0);
                const bf *from = valid ? p + (pre - delay) * pitch : p;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(from),
                             "r"(valid * 16)
                             : "memory");
                // Slot zero mirrors the last 11 samples before a wrap.
                // The first window starts with zeros at the sequence edge.
                if (wr == T && row >= 21 && delay == 0) {
                    int valid = pre >= 32 && pre - 32 + row < time;
                    unsigned int addr = __cvta_generic_to_shared(stages + s * PITCH + row * BD + x0);
                    const bf *from = valid ? p + (pre - 32) * pitch : p;
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(from),
                                 "r"(valid * 16)
                                 : "memory");
                }
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        wr = wr == T * STAGES ? T : wr + T;
        if (base < 0)
            continue;
        asm volatile("cp.async.wait_group %0;" ::"n"(PREF) : "memory");
        __syncthreads();
        // Delay dX by 11 positions to consume the full forward halo.
        int t = base + r;
        int ix = rd + 2 * tid;
        rd = rd == T * STAGES ? T : rd + T;
        u32 direct =
            INITIAL ? 0 : add2(*(u32 *)(stages + 3 * PITCH + ix), *(u32 *)(stages + 5 * PITCH + ix));
        u32 dx = 0;
#pragma unroll
        for (int i = 2; i >= 0; i--) {
            u32 cur = *(u32 *)(stages + i * PITCH + ix);
            float f = 0, b = 0;
#pragma unroll
            for (int j = 0; j < 4 * (i + 1); j++) {
                int k = i * (i + 1) * 2 + j;
                int lag = 4 * (i + 1) - 1 - j;
                u32 x = *(u32 *)(stages + 4 * PITCH + ix - lag * BD);
                u32 gy = *(u32 *)(stages + i * PITCH + ix + (lag - 11) * BD);
                acc[k][0] = __fmaf_rn(low2(cur), low2(x), acc[k][0]);
                acc[k][1] = __fmaf_rn(high2(cur), high2(x), acc[k][1]);
                f = __fmaf_rn(low2(gy), low2(wt[k]), f);
                b = __fmaf_rn(high2(gy), high2(wt[k]), b);
            }
            dx = add2(dx, pack2(f, b));
        }
        if (t >= 11 && t < time + 11)
            *(u32 *)(DX + (start + t - 11) * D + c) = INITIAL ? dx : add2(dx, direct);
    }
    // Reuse the shared storage for the original 16, 8, 4, 2, 1 tree.
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 24; k++) {
        *(float2 *)(v + (k * 32 + r) * BD + l) = float2{acc[k][0], acc[k][1]};
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 24; k += 8) {
        int a = k + r / 4, y = r % 4;
#pragma unroll
        for (int e = 0; e < 2; e++) {
            float parts[2];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                float *p = v + (a * 32 + y + i * 4) * BD + l + e;
                parts[i] = p[0] + p[16 * BD];
                parts[i] += p[8 * BD] + p[24 * BD];
            }
            v[(a * 32 + y) * BD + l + e] = parts[0] + parts[1];
        }
    }
    __syncthreads();
    if (r < 24) {
#pragma unroll
        for (int e = 0; e < 2; e++) {
            float *p = v + r * 32 * BD + l + e;
            Parts[(b * 24 + r) * D + c + e] = (p[0] + p[2 * BD]) + (p[BD] + p[3 * BD]);
        }
    }
}
#endif

} // extern "C"

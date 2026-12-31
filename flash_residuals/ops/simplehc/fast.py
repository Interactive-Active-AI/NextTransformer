"""High-performance fused Triton kernels for SimpleHC (grouped identity Hyper-Connections).

Exploits SimpleHC's identity residual (H_res = I) and K-sublayer gate sharing to amortize
all N*D-wide stream traffic across K consecutive sublayers, while fusing Eq. 4 scalar
corrections with sublayer pre-RMSNorm and Eq. 5 deferred group write-back.
"""

from __future__ import annotations

import math
import threading
import weakref
from contextvars import ContextVar
from functools import lru_cache

import torch
import triton
import triton.language as tl

_modern_tma = False
try:
    from triton.tools.experimental_descriptor import create_2d_tma_descriptor as _tma_descriptor
except ImportError:
    _tma_descriptor = None
    try:
        from cuda.bindings import driver as _driver
        from triton.tools.tensor_descriptor import TensorDescriptor
    except ImportError:
        pass
    else:
        _modern_tma = True

        class _tma_descriptor:
            def __init__(self, ptr, rows, cols, height, width, itemsize):
                self.mapping = _cuda_result(_driver.cuTensorMapEncodeTiled(
                    _driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
                    2, ptr, [_driver.cuuint64_t(cols), _driver.cuuint64_t(rows)],
                    [_driver.cuuint64_t(cols * itemsize)],
                    [_driver.cuuint32_t(min(width, 64)), _driver.cuuint32_t(height)],
                    [_driver.cuuint32_t(1)] * 2,
                    _driver.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
                    _driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
                    _driver.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                    _driver.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
                ))

            def tma_desc_cpu_ptr(self):
                return self.mapping.getPtr()


if _modern_tma:
    @triton.jit
    def _load_tile(desc, offsets, shape: tl.constexpr):
        return desc.load(offsets)
else:
    @triton.jit
    def _load_tile(desc, offsets, shape: tl.constexpr):
        return tl._experimental_descriptor_load(desc, offsets, shape, tl.bfloat16)

from flash_residuals.ops.mhc.fast import (
    _F32_EPS,
    _mhc_bwd_k3_dx_add_dproj_kernel,
    _norm_proj_fwd_1pass_kernel,
    _rstd_only_kernel,
)
from flash_residuals.utils.precision import is_cuda_bf16


@triton.jit
def _simplehc_widen_grad_kernel(X, Y, SIZE, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    grad = tl.load(X + idx, mask=idx < SIZE)
    tl.store(Y + idx, grad.to(tl.float32), mask=idx < SIZE)


class _AutocastWeight(torch.autograd.Function):
    """Autocast as usual, then vectorize the contiguous BF16 to FP32 gradient copy."""

    @staticmethod
    def forward(ctx, weight, precast):
        ctx.set_materialize_grads(False)
        return weight.to(torch.bfloat16) if precast is None else precast

    @staticmethod
    def backward(ctx, grad):
        if grad is None:
            return None, None
        if torch.is_grad_enabled() or not is_cuda_bf16(grad) or not grad.is_contiguous() or grad.is_neg():
            return grad.float(), None
        out = torch.empty_like(grad, dtype=torch.float32)
        block = 2048
        with torch.cuda.device(grad.device):
            _simplehc_widen_grad_kernel[(triton.cdiv(grad.numel(), block),)](grad, out, grad.numel(), block)
        return out, None


# Share a cast between tied projections within one invocation of the chain.
_weight_cache = ContextVar("simplehc_weight_cache", default=None)


class _CastUse:
    shared = False


def _linear_weight(x, weight, precast=None):
    if not (
        is_cuda_bf16(x) and type(weight) is torch.nn.Parameter and weight.device == x.device
        and weight.dtype == torch.float32 and weight.requires_grad and weight.ndim == 2
        and weight.is_contiguous() and (1 << 20) <= weight.numel() < (1 << 31)
        and torch.is_grad_enabled() and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    ):
        return weight
    cache = _weight_cache.get()
    if cache is None or not torch.is_autocast_cache_enabled():
        return _AutocastWeight.apply(weight, precast)
    if weight not in cache:
        cache[weight] = _AutocastWeight.apply(weight, precast), _CastUse()
    else:
        cache[weight][1].shared = True
    return cache[weight][0]


@triton.jit
def _simplehc_relu_square_kernel(X, DY, OUT, length, BACKWARD: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = offs < length
    x = tl.load(X + offs, mask=valid, other=0.).to(tl.float32)
    if BACKWARD:
        dy = tl.load(DY + offs, mask=valid, other=0.).to(tl.float32)
        result = tl.where(x <= 0., 0., dy * (2.0 * x))
    else:
        result = tl.where(x <= 0., 0., x * x)
    tl.store(OUT + offs, result, mask=valid)


class _AutocastReLUSquare(torch.autograd.Function):
    """Save the original BF16 activation. Compute the square and its VJP in FP32."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        y = torch.empty_like(x)
        _simplehc_relu_square_kernel[(triton.cdiv(x.numel(), 1024),)](
            x, None, y, x.numel(), BACKWARD=False, BLOCK=1024,
        )
        return y

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        if torch.is_grad_enabled() or not dy.is_contiguous() or dy.is_neg():
            grad = dy.float() * (2.0 * x.float())
            return torch.where(x <= 0., 0., grad).to(x.dtype)
        dx = torch.empty_like(x)
        _simplehc_relu_square_kernel[(triton.cdiv(x.numel(), 1024),)](
            x, dy, dx, x.numel(), BACKWARD=True, BLOCK=1024,
        )
        return dx


_TMA_HELPERS = r"""
struct __align__(64) Map { unsigned long long words[16]; };
using u64 = unsigned long long;

__device__ __forceinline__ void wait_phase(unsigned bar, int phase) {
    int ok;
    do {
        asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared.b64 p,[%1],%2; selp.b32 %0,1,0,p;}"
                     : "=r"(ok) : "r"(bar), "r"(phase) : "memory");
    } while (!ok);
}

__device__ __forceinline__ void fill(unsigned dst, const Map* m, int x, int y, unsigned bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2,%3}], [%4];" :: "r"(dst), "l"(m), "r"(x), "r"(y), "r"(bar) : "memory");
}

"""


# Each consumer warp group owns a complete output tile. Alternate consumers so
# that one can store both BF16 outputs while the other uses the tensor cores.
# The ring holds six pairs of 128x64 tiles, or four pairs with 192x64 weights.
_MLP_SOURCE = r"""
constexpr int BM = 128, BN = TILE_N, STAGES = TILE_N == 192 ? 4 : 6;
__device__ __forceinline__ void mma(u64 a, u64 b, float* acc, int add) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %ADD, 0; "
                 "wgmma.mma_async.sync.aligned.m64n%WIDTHk16.f32.bf16.bf16 {%REGS}, %A, %B, p, 1, 1, 0, " TRANSPOSE "; }"
                 : %OUTPUTS : "l"(a), "l"(b), "r"(add));
}

__device__ __forceinline__ unsigned narrow(float a, float b) {
    unsigned v;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(b), "f"(a));
    return v;
}

__device__ __forceinline__ unsigned square(unsigned x) {
    unsigned y;
    asm("{.reg .b32 zero; mov.b32 zero,0; max.NaN.bf16x2 %0,%1,zero;}" : "=r"(y) : "r"(x));
#if TILE_N == 192
    // The product of two BF16 values needs at most 16 significant bits.
    // Round once to BF16, keeping the wide epilogue in packed registers.
    unsigned z;
    asm("mul.rn.bf16x2 %0,%1,%1;" : "=r"(z) : "r"(y));
    return z;
#else
    float a = __uint_as_float(y << 16);
    float b = __uint_as_float(y & 0xffff0000u);
    return narrow(a*a,b*b);
#endif
}

__device__ __forceinline__ unsigned grad(unsigned x, unsigned dy) {
    // Doubling is exact, including subnormals, with the same overflow
    // threshold as FP32. A BF16 product has at most 16 significant bits,
    // so FP32 represents it exactly down to the BF16 underflow midpoint
    // (2^-134). The single final BF16 rounding is therefore unchanged.
    unsigned y;
    asm("{.reg .b32 zero, mask, twice, product; mov.b32 zero,0; "
        "set.gtu.u32.bf16x2 mask,%1,zero; add.rn.bf16x2 twice,%1,%1; "
        "mul.rn.bf16x2 product,twice,%2; and.b32 %0,product,mask;}"
        : "=r"(y) : "r"(x), "r"(dy));
    return y;
}

// Row-major scheduling shares the same gradient rows across many
// CTAs. Larger weights need a grouped walk to bound the L2 footprint.
__device__ __forceinline__ int2 tile_origin(int tile, int cols, int group) {
#if ROW_MAJOR
    return make_int2(tile/cols*BM, tile%cols*BN);
#else
    return make_int2((tile/(group*cols)*group + tile%group)*BM, tile/group%cols*BN);
#endif
}

extern "C" __global__ __launch_bounds__(384,1) void project(
    const __grid_constant__ Map X, const __grid_constant__ Map W, uint4* H, uint4* Y,
#if LINEAR && !BACKWARD
    const float4* WO, int count,
#endif
    int tiles, int n, int ksteps, int group) {
    constexpr int bytes = 128*(BM+BN);
    extern __shared__ __align__(1024) unsigned char mem[];
    const unsigned base = __cvta_generic_to_shared(mem);
    const unsigned full = base + STAGES * bytes + 2*64*BN*2;
    const unsigned empty = full + 8 * STAGES;
    const int wg = threadIdx.x / 128, t = threadIdx.x % 128;
    if (threadIdx.x == 0) {
        #pragma unroll
        for(int i=0; i<STAGES; ++i) {
            asm volatile("mbarrier.init.shared.b64 [%0],1;" :: "r"(full + i*8) : "memory");
            asm volatile("mbarrier.init.shared.b64 [%0],4;" :: "r"(empty + i*8) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    const int cols = n / BN;
    if (wg == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
#if LINEAR && !BACKWARD
        // Only the first warp issues TMA copies. The other three
        // cast the next projection's weight while QKV or the MLP runs.
        if (t >= 32) {
            #pragma unroll 2
            for (int i=blockIdx.x*96+t-32; i<count; i+=gridDim.x*96) {
                float4 p = WO[i*2], q = WO[i*2+1];
                Y[i] = make_uint4(narrow(p.x,p.y),narrow(p.z,p.w),
                                  narrow(q.x,q.y),narrow(q.z,q.w));
            }
            return;
        }
#endif
        if (t != 0) return;
        int s=0, phase=1;
        for(int tile=blockIdx.x; tile<tiles; tile+=gridDim.x) {
            int2 origin = tile_origin(tile, cols, group);
            int m0 = origin.x, n0 = origin.y;
            for(int k=0; k<ksteps; ++k) {
                wait_phase(empty+8*s,phase);
                const unsigned bar = full+8*s, dest=base+bytes*s;
                asm volatile("mbarrier.arrive.expect_tx.shared.b64 _,[%0],%1;" ::
                             "r"(bar), "n"(bytes) : "memory");
                fill(dest,&X,k*64,m0,bar);
#if BACKWARD
                // The down projection is stored [K,N], split at the 128B swizzle boundary.
                #pragma unroll
                for (int j=0; j<BN/64; ++j)
                    fill(dest+BM*128+j*8192,&W,n0+j*64,k*64,bar);
#else
                fill(dest+BM*128,&W,k*64,n0,bar);
#endif
                if(++s==STAGES) {s=0;phase^=1;}
            }
        }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
    const unsigned scratch = base + STAGES * bytes + wg * 64 * BN * 2;
    const int warp=t/32, lane=t%32;
    const int start = blockIdx.x + wg * gridDim.x;
    for(int tile=start, serial=wg; tile<tiles; tile+=2*gridDim.x,serial+=2) {
        int2 origin = tile_origin(tile, cols, group);
        int m0 = origin.x, n0 = origin.y;
        int s = serial*ksteps%STAGES, phase = serial*ksteps/STAGES%2;
        float acc[BM/64][BN/2] = {};
        // Hand off the ring after the last MMA issue, before draining its results.
        if (serial) asm volatile("bar.sync %0,256;" :: "r"(1+wg) : "memory");
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        #pragma unroll 1
        for(int k=0;k<ksteps;++k) {
            wait_phase(full+8*s,phase);
            unsigned addr=(base+bytes*s)>>4;
            // 128B swizzle, 1024B stride. Descriptor offsets are in 16-byte units.
            u64 a=0x4000004000000000ULL + ((u64)(BM*8)<<16) + addr;
            u64 b=0x4000004000000000ULL + ((u64)((BACKWARD ? 64 : BN)*8)<<16) + addr + BM*8;
            // Alternate independent accumulators for each 16-element K slice.
            // Each half of the tile still accumulates K in increasing order.
            #pragma unroll
            for(int j=0;j<4;++j) {
                #pragma unroll
                for(int i=0;i<BM/64;++i)
                    mma(a+i*512+j*2,b+j*(BACKWARD ? 128 : 2),acc[i],k+j);
            }
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
            if(k && lane==0)
                asm volatile("mbarrier.arrive.shared.b64 _,[%0];" :: "r"(empty+8*((s+STAGES-1)%STAGES)) : "memory");
            if(++s==STAGES) {s=0;phase^=1;}
        }
        asm volatile("bar.arrive %0,256;" :: "r"(2-wg) : "memory");
#if BACKWARD && !LINEAR && TILE_N == 128
        uint4 saved[BM*BN/1024];
        #pragma unroll
        for(int i=0;i<BM/64;++i) {
            #pragma unroll
            for(int j=0;j<BN/16;++j) {
                int el = j*32+lane;
                int r = i*64+warp*16+el/(BN/8), c = el%(BN/8);
                int idx=(m0+r)*(n/8)+n0/8+c;
                saved[i*(BN/16)+j]=H[idx];
            }
        }
#endif
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        if(lane==0)
            asm volatile("mbarrier.arrive.shared.b64 _,[%0];" :: "r"(empty+8*((s+STAGES-1)%STAGES)) : "memory");
        // One 16-row strip per warp. Transpose pairs from WGMMA into 16-byte stores.
        #pragma unroll
        for(int i=0;i<BM/64;++i) {
#if BACKWARD && !LINEAR && TILE_N == 192
            // The 192 FP32 accumulators leave room for just 128 columns
            // of the current strip. Fetch the final 64 after narrowing.
            uint4 saved[8];
            #pragma unroll
            for(int j=0;j<8;++j) {
                int r = i*64+warp*16+(j%4)*4+lane/8, c = (j/4)*8+lane%8;
                saved[j]=H[(m0+r)*(n/8)+n0/8+c];
            }
#endif
            int r=warp*16;
            #pragma unroll
            for(int j=0;j<BN/16;++j) {
                float* f=acc[i]+j*8;
                unsigned p=scratch+(r+(lane%16))*BN*2+(((j*2+lane/16)^(lane%8))*16);
                asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0],{%1,%2,%3,%4};"
                    :: "r"(p), "r"(narrow(f[0],f[1])), "r"(narrow(f[2],f[3])),
                       "r"(narrow(f[4],f[5])), "r"(narrow(f[6],f[7])) : "memory");
            }
            __syncwarp();
            #pragma unroll
            for(int j=0;j<BN/16;++j) {
#if TILE_N == 192
                // Map the warp to four rows of a 64-column stripe.
                int r = i*64+warp*16+(j%4)*4+lane/8, c = (j/4)*8+lane%8;
#else
                int el = j*32+lane;
                int r = i*64+warp*16+el/(BN/8), c = el%(BN/8);
#endif
                unsigned p=scratch+(r%64)*BN*2+(c^(r%8))*16;
                uint4 v;
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];"
                    : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(p) : "memory");
                int idx=(m0+r)*(n/8)+n0/8+c;
#if BACKWARD && !LINEAR
#if TILE_N == 192
                uint4 z=j<8?saved[j]:H[idx];
#else
                uint4 z=saved[i*(BN/16)+j];
#endif
                Y[idx]=make_uint4(grad(z.x,v.x),grad(z.y,v.y),grad(z.z,v.z),grad(z.w,v.w));
#else
                H[idx]=v;
#if !RECOMPUTE && !LINEAR
                Y[idx]=make_uint4(square(v.x),square(v.y),square(v.z),square(v.w));
#endif
#endif
            }
            __syncwarp();
        }
    }
}
"""


# The weight gradient has a long reduction axis. Two or three warp groups
# share each pair of input tiles, each computing a 64-row strip in FP32.
# Both tile shapes use the same shared memory and producer schedule.
_DW_SOURCE = r"""

// Warp zero of the producer group feeds TMA. Its other three warps
// process independent activation gradients while WGMMA reduces dW.
#if CORR_D || PREFIX_D
__device__ __forceinline__ float2 widen(unsigned v) {
    return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
}

__device__ __forceinline__ unsigned narrow(float a, float b) {
    unsigned v;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(v) : "f"(b), "f"(a));
    return v;
}

#endif

#if CORR_D
__device__ __forceinline__ float dot8(float sum, uint4 a, uint4 b, bool first) {
    #pragma unroll
    for (int j=0; j<4; ++j) {
        float2 g=widen(reinterpret_cast<unsigned*>(&a)[j]);
        float2 h=widen(reinterpret_cast<unsigned*>(&b)[j]);
        if (j==0 && first) sum=__fmaf_rn(g.x,h.x,g.y*h.y);
        else { sum+=g.x*h.x; sum+=g.y*h.y; }
    }
    return sum;
}

// On a single rectangular wave the most read-intensive corrections
// run as long as the GEMM. Follow its K tiles and allow the compiler
// to issue read-only loads early. Wider rows need the shorter live
// ranges of the regular loads to keep the accumulators in registers.
#if RECT && CORR_D == 1024 && A_IDX < 3
#define CORR_INPUT __restrict__
constexpr bool forward_rows = true;
#else
#define CORR_INPUT
constexpr bool forward_rows = false;
#endif

__device__ __forceinline__ void correct(
        const uint4* CORR_INPUT gn, const uint4* CORR_INPUT nh,
        const float* CORR_INPUT rs, const float* CORR_INPUT dots,
        uint4* db, const uint4* CORR_INPUT dout, const uint4* CORR_INPUT db1,
        const uint4* CORR_INPUT db2, uint4* updated, int rows) {
    // Match the four-warp Triton reduction. Each virtual warp starts
    // with 256 columns, then advances in steps of 1024.
    constexpr int count=CORR_D/256;
    static_assert(count >= 4 && count <= 16 && CORR_D%256 == 0);
    const int w=threadIdx.x%128/32-1, lane=threadIdx.x%32;
    for (int r=blockIdx.x*3+w; r<rows; r+=gridDim.x*3) {
        int row=forward_rows ? r : rows-1-r;
        int start=row*(CORR_D/8)+lane;
        const float* p=dots+row*16+(4*A_IDX+A_IDX-1);
        float inv=rs[row], c0=p[0], c1=0, c2=0;
        if (A_IDX<3) c1=p[4];
        if (A_IDX<2) c2=p[8];
        // For short rows keep both BF16 inputs in registers. For wider
        // rows a second, tiled pass costs less than spilling the vectors.
        constexpr bool keep=count<=8;
        uint4 g[count], h[count];
        if (keep) {
            #pragma unroll
            for (int i=0; i<count; ++i) {
                g[i]=gn[start+i*32];
                h[i]=nh[start+i*32];
            }
        }
        float sums[4];
        #pragma unroll
        for (int i=0; i<4; ++i) {
            float v=0;
            #pragma unroll
            for (int j=0; j<count; j+=4) {
                int t=i+j;
                if (t<count) {
                    uint4 a=keep ? g[t] : gn[start+t*32];
                    uint4 b=keep ? h[t] : nh[start+t*32];
                    v=dot8(v,a,b,j==0);
                }
            }
            #pragma unroll
            for (int b=16; b>0; b/=2) v+=__shfl_xor_sync(0xffffffff,v,b);
            sums[i]=v;
        }
        float factor=((sums[0]+sums[2])+(sums[1]+sums[3]))*(-1.f/CORR_D);
#if CORR_D > 2048
        #pragma unroll 4
#else
        #pragma unroll
#endif
        for (int i=0; i<count; ++i) {
            int j=start+i*32;
            uint4 gi=keep ? g[i] : gn[j], hi=keep ? h[i] : nh[j];
            uint4 d=dout[j], a, b, v, u;
            if (A_IDX<3) a=db1[j];
            if (A_IDX<2) b=db2[j];
            #pragma unroll
            for (int k=0; k<4; ++k) {
                float2 x=widen(reinterpret_cast<unsigned*>(&gi)[k]);
                float2 y=widen(reinterpret_cast<unsigned*>(&hi)[k]);
                float2 z=widen(reinterpret_cast<unsigned*>(&d)[k]);
                x.x=inv*(x.x+y.x*factor);
                x.y=inv*(x.y+y.y*factor);
                reinterpret_cast<unsigned*>(&v)[k]=narrow(x.x,x.y);
                z.x+=c0*x.x; z.y+=c0*x.y;
                if (A_IDX<3) {
                    float2 e=widen(reinterpret_cast<unsigned*>(&a)[k]);
                    z.x+=c1*e.x; z.y+=c1*e.y;
                }
                if (A_IDX<2) {
                    float2 e=widen(reinterpret_cast<unsigned*>(&b)[k]);
                    z.x+=c2*e.x; z.y+=c2*e.y;
                }
                reinterpret_cast<unsigned*>(&u)[k]=narrow(z.x,z.y);
            }
            db[j]=v;
            updated[j]=u;
        }
    }
}
#undef CORR_INPUT
#endif

#if PREFIX_D
// Compute a prefix of K1 with one warp per token, before the remaining
// rows run in Triton. Keep the same half-warp and lane reduction order.
struct Vec {
    float v[8];
    __device__ __forceinline__ Vec(uint4 a) {
        #pragma unroll
        for (int j=0;j<4;j++) {
            float2 p=widen(reinterpret_cast<unsigned*>(&a)[j]);
            v[2*j]=p.x;
            v[2*j+1]=p.y;
        }
    }
    __device__ __forceinline__ uint4 pack() const {
        return make_uint4(narrow(v[0],v[1]),narrow(v[2],v[3]),narrow(v[4],v[5]),narrow(v[6],v[7]));
    }
};

__device__ __forceinline__ float dot(const Vec& a, const Vec& b) {
    float s=__fmaf_rn(a.v[0],b.v[0],a.v[1]*b.v[1]);
    #pragma unroll
    for (int i=2;i<8;++i) s+=a.v[i]*b.v[i];
    return s;
}

// Each lane ultimately owns one pre or post gradient. Pair sums in
// the same XOR order as the scalar reductions, exchanging only the
// half that the partner still needs at each step.
template<int step>
__device__ __forceinline__ void reduce_gates(float* sums, int lane) {
    const bool upper = (lane & step) != 0;
    #pragma unroll
    for (int i=0; i<step; ++i) {
        float a=sums[i], b=sums[i+step];
        float other=__shfl_xor_sync(0xffffffff, upper ? a : b, step);
        sums[i]=(upper ? b : a)+other;
    }
    if constexpr (step>1) reduce_gates<step/2>(sums, lane);
}

__device__ __forceinline__ void k1(
        const uint4* x, const uint4* gs, const uint4* gn, const uint4* nh, const float* rs,
        const uint4* db1, const uint4* db2, const uint4* db3,
        const uint4* o0, const uint4* o1, const uint4* o2, const float* pre,
        uint4* ds, float* dp, float* dd, const uint4* o3, float* dq, int rows) {
    const int w=threadIdx.x%128/32-1, lane=threadIdx.x%32;
    static_assert(PREFIX_D%256 == 0);
    constexpr int width=PREFIX_D/8;
    for (int r=blockIdx.x*3+w; r<rows; r+=gridDim.x*3) {
        int start=r*width+lane;
        float inv=rs[r], p=pre[r*16+lane%16];
        float norm=0;
        #pragma unroll
        for (int i=0;i<width;i+=32) {
            int j=start+i;
            float v=dot(Vec(gn[j]),Vec(nh[j]));
            #pragma unroll
            for(int b=8;b>0;b/=2) v+=__shfl_xor_sync(0xffffffff,v,b);
            norm+=__shfl_sync(0xffffffff,v,0);
            norm+=__shfl_sync(0xffffffff,v,16);
        }
        norm*=-1.f/PREFIX_D;
        // 16 pre, 16 post, then six strictly lower triangle dot products.
        float sums[38]={};
        #pragma unroll 1
        for (int i=0;i<width;i+=32) {
            int j=start+i;
            Vec h[4]={gn[j],db1[j],db2[j],db3[j]};
            Vec ref(nh[j]);
            #pragma unroll
            for(int l=0;l<8;l++) h[0].v[l]=(h[0].v[l]+ref.v[l]*norm)*inv;
            Vec out[4]={o0[j],o1[j],o2[j],o3[j]};
            #pragma unroll
            for (int u=1;u<4;++u) {
                #pragma unroll
                for (int a=0;a<u;++a) sums[32+u*(u-1)/2+a]+=dot(h[u],out[a]);
            }
            #pragma unroll
            for (int a=0;a<4;a++) {
                int idx=(4*r+a)*width+lane+i;
                Vec s(x[idx]), g(gs[idx]);
                #pragma unroll
                for (int u=0;u<4;++u) {
                    sums[u*4+a]+=dot(h[u],s);
                    sums[16+u*4+a]+=dot(out[u],g);
                }
                #pragma unroll
                for (int u=0;u<4;++u) {
                    float c=__shfl_sync(0xffffffff,p,u*4+a);
                    #pragma unroll
                    for (int l=0;l<8;l++) g.v[l]+=h[u].v[l]*c;
                }
                ds[idx]=g.pack();
            }
        }
        // The rectangular tile has only two consumer groups and enough
        // registers to pipeline independent scalar reductions efficiently.
        if (!RECT) {
            reduce_gates<16>(sums, lane);
            if (lane<16) dp[r*16+lane]=sums[0];
            else dq[r*16+lane-16]=sums[0];
        }
        #pragma unroll
        for (int a=RECT ? 0 : 32;a<38;++a) {
            float v=sums[a];
            #pragma unroll
            for(int b=16;b>0;b/=2) v+=__shfl_xor_sync(0xffffffff,v,b);
            if (lane==0) {
                if (a<16) dp[r*16+a]=v;
                else if (a<32) dq[r*16+(a-16)]=v;
                else {
                    constexpr int lower[6]={4,8,9,12,13,14};
                    dd[r*16+lower[a-32]]=v;
                }
            }
        }
    }
}
#endif

#if RECT
constexpr int BM = 128, BN = 256;
#define WGMMA_N "256"
#else
constexpr int BM = 192, BN = 192;
#define WGMMA_N "192"
#endif
constexpr int BK = 64, STAGES = 4, CONSUMERS = BM / 64;

// The down projection uses [tokens, hidden] @ [width, hidden].T.
// Its weight VJP computes the transpose, [hidden, tokens] @ [tokens, width].
// Both consume the same preactivation in operand A and round the square
// once to BF16. A product of two BF16 values fits exactly in FP32 down to
// the midpoint between zero and the smallest BF16 subnormal.
#if SQUARE_INPUT
#if DOWN_FORWARD
#define B_TRANSPOSE "0"
#else
#define B_TRANSPOSE "1"
#endif
__device__ __forceinline__ unsigned activate(unsigned x) {
    unsigned y;
    asm("{.reg .b32 zero, h; mov.b32 zero,0; max.NaN.bf16x2 h,%1,zero; mul.rn.bf16x2 %0,h,h;}"
        : "=r"(y) : "r"(x));
    return y;
}

__device__ __forceinline__ void mma(uint4 a, u64 b, float* acc, int add) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %RADD, 0; "
                 "wgmma.mma_async.sync.aligned.m64n" WGMMA_N "k16.f32.bf16.bf16 "
                 "{%REGS}, {%RA0,%RA1,%RA2,%RA3}, %RB, p, 1, 1, " B_TRANSPOSE "; }"
                 : %OUTPUTS : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(b), "r"(add));
}

// Each warp rearranges one 16x64 strip into contiguous vector stores.
// The transpose in dW puts the master gradient in the parameter layout.
__device__ __forceinline__ void store_strip(
    unsigned scratch, float* acc, float2* out, int m, int n, int row, int col, int lane) {
    #pragma unroll
    for(int j=0;j<4;++j) {
        unsigned a[4];
        #pragma unroll
        for(int u=0;u<4;++u)
            asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(a[u]) : "f"(acc[8*j+2*u+1]),"f"(acc[8*j+2*u]));
#if DOWN_FORWARD
        unsigned p=scratch+(lane%16)*128+((j*2+lane/16)^(lane%8))*16;
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0],{%1,%2,%3,%4};"
#else
        unsigned p=scratch+512*j+lane*16;
        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0],{%1,%2,%3,%4};"
#endif
            :: "r"(p), "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]) : "memory");
    }
    __syncwarp();
#if DOWN_FORWARD
    #pragma unroll
    for(int j=0;j<4;++j) {
        int r=j*4+lane/8, c=lane%8;
        unsigned p=scratch+r*128+((r%8)^c)*16;
        uint4 v;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];"
            : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(p) : "memory");
        ((uint4*)out)[((row+r)*n+col)/8+c]=v;
    }
#else
    #pragma unroll
    for(int j=0;j<8;++j) {
        unsigned p=scratch+256*j+(lane/4)*16+(lane%2)*8+(lane/2%2)*128;
        unsigned v,w;
        asm volatile("ld.shared.v2.b32 {%0,%1},[%2];" : "=r"(v),"=r"(w) : "r"(p) : "memory");
        float4 a=make_float4(__uint_as_float(v<<16),__uint_as_float(v&0xffff0000u),
                             __uint_as_float(w<<16),__uint_as_float(w&0xffff0000u));
        ((float4*)out)[((col+j*8+lane/4)*m+row)/4+lane%4]=a;
    }
#endif
    __syncwarp();
}
#else
__device__ __forceinline__ void mma(u64 a, u64 b, float* acc, int add) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %ADD, 0; "
                 "wgmma.mma_async.sync.aligned.m64n" WGMMA_N "k16.f32.bf16.bf16 {%REGS}, %A, %B, p, 1, 1, 1, 1; }"
                 : %OUTPUTS : "l"(a), "l"(b), "r"(add));
}

#endif

__device__ __forceinline__ float round_bf16(float x) {
    float f;
    asm("{.reg .b16 y; cvt.rn.bf16.f32 y,%1; cvt.f32.bf16 %0,y;}" : "=f"(f) : "f"(x));
    return f;
}

extern "C" __global__ __launch_bounds__((CONSUMERS+1)*128,1) void weight_grad(
    const __grid_constant__ Map A, const __grid_constant__ Map B,
#if PAIRED
    const __grid_constant__ Map A2, const __grid_constant__ Map B2, float2* D2,
#endif
    float2* D,
#if CORR_D
    const uint4* gn, const uint4* nh, const float* rs, const float* dots,
    uint4* db, const uint4* dout, const uint4* db1, const uint4* db2, uint4* updated,
#endif
#if PREFIX_D
    const uint4* x, const uint4* gs, const uint4* gn, const uint4* nh, const float* rs,
    const uint4* db1, const uint4* db2, const uint4* db3,
    const uint4* o0, const uint4* o1, const uint4* o2, const float* pre,
    uint4* ds, float* dp, float* dd, const uint4* o3, float* dq,
    int ksteps, int prefix) {
    // Prefix work is only issued alongside a complete pair of QKV
    // and output weight gradients. Their width already specializes K1.
    constexpr int n=PREFIX_D, m=4*n, group=4;
#elif CORR_D
    int m, int ksteps) {
    // The normalized input fixes the output stride, including when the
    // expansion of the paired MLP is not a multiple of its input width.
    constexpr int n=CORR_D, group=4;
#else
    int m, int n, int ksteps, int group) {
#endif
    constexpr int bytes = BK*2*(BM+BN);
    extern __shared__ __align__(1024) unsigned char mem[];
    const unsigned base = __cvta_generic_to_shared(mem);
    const unsigned full = base + STAGES * bytes;
    const unsigned empty = full + 8 * STAGES;
    const int wg = threadIdx.x / 128, t = threadIdx.x % 128;
    if (threadIdx.x == 0) {
        #pragma unroll
        for(int i=0; i<STAGES; ++i) {
            asm volatile("mbarrier.init.shared.b64 [%0],1;" :: "r"(full + i*8) : "memory");
            asm volatile("mbarrier.init.shared.b64 [%0],%1;" :: "r"(empty + i*8), "n"(4*CONSUMERS) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    const int cols = n/BN;
    const int tiles = m/BM * cols;
    int s=0, phase=0;
    if (wg == CONSUMERS) {
#if PREFIX_D
        if (t >= 32) {
            k1(x,gs,gn,nh,rs,db1,db2,db3,o0,o1,o2,pre,ds,dp,dd,o3,dq,prefix);
            return;
        }
#elif CORR_D
        if (t >= 32) {
            correct(gn,nh,rs,dots,db,dout,db1,db2,updated,ksteps*64);
            return;
        }
#else
        asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
#endif
        if (t != 0) return;
        for(int tile=blockIdx.x; tile<tiles; tile+=gridDim.x) {
            int m0=(tile/(group*cols)*group+tile%group)*BM, n0=tile/group%cols*BN;
            const Map *a=&A, *b=&B;
#if PAIRED
            // Stack the two output grids vertically. Each CTA stays within
            // one projection for the entire token reduction.
            if (m0 >= 3*n) { m0-=3*n; a=&A2; b=&B2; }
#endif
            for(int k=0; k<ksteps; ++k) {
                wait_phase(empty+8*s,phase^1);
                const unsigned bar=full+8*s, dest=base+bytes*s;
                asm volatile("mbarrier.arrive.expect_tx.shared.b64 _,[%0],%1;" ::
                             "r"(bar), "n"(bytes) : "memory");
#if DOWN_FORWARD
                #pragma unroll
                for(int i=0; i<BM/64; ++i)
                    fill(dest+i*BK*128,a,k*BK,m0+i*64,bar);
                #pragma unroll
                for(int i=0; i<BN/64; ++i)
                    fill(dest+(BM/64+i)*BK*128,b,k*BK,n0+i*64,bar);
#else
                #pragma unroll
                for(int i=0; i<BM/64; ++i)
                    fill(dest+i*BK*128,a,m0+i*64,k*BK,bar);
                #pragma unroll
                for(int i=0; i<BN/64; ++i)
                    fill(dest+(BM/64+i)*BK*128,b,n0+i*64,k*BK,bar);
#endif
                if(++s==STAGES) {s=0;phase^=1;}
            }
        }
        return;
    }
#if PREFIX_D || CORR_D
    // Keep the same register budget for producers and consumers.
#elif RECT
    asm volatile("setmaxnreg.inc.sync.aligned.u32 224;");
#else
    asm volatile("setmaxnreg.inc.sync.aligned.u32 152;");
#endif
    const int warp=t/32, lane=t%32;
    for(int tile=blockIdx.x; tile<tiles; tile+=gridDim.x) {
        int m0=(tile/(group*cols)*group+tile%group)*BM, n0=tile/group%cols*BN;
        float2* out=D;
#if PAIRED
        if (m0 >= 3*n) { m0-=3*n; out=D2; }
#endif
        float acc[BN/2]={};
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        #pragma unroll 1
        for(int k=0;k<ksteps;++k) {
            wait_phase(full+8*s,phase);
            constexpr u64 layout=0x4000004000000000ULL + ((u64)(BK*8)<<16);
            const unsigned offset=(base+bytes*s)>>4;
#if SQUARE_INPUT
            u64 b=layout+offset+BM*BK/8;
            const unsigned p=base+bytes*s+wg*BK*128;
            uint4 frag[4];
            #pragma unroll
            for(int j=0;j<4;++j) {
                uint4 v;
#if DOWN_FORWARD
                int r=warp*16+lane%16, c=2*j+lane/16;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
#else
                int r=16*j+lane%8+(lane/16)*8, c=warp*2+lane/8%2;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
#endif
                    : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(p+r*128+(c^(r%8))*16) : "memory");
                frag[j]=make_uint4(activate(v.x),activate(v.y),activate(v.z),activate(v.w));
            }
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            #pragma unroll
            for(int j=0;j<4;++j)
                mma(frag[j],b+j*(DOWN_FORWARD ? 2 : 128),acc,k+j);
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            // Drain before reusing the A registers on the next K tile.
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#else
#if CORR_D
            // With correction warps active, keep the per-tile descriptor
            // offsets in 32-bit registers. They occupy the low 14 bits,
            // in 16-byte units, below the fixed layout fields.
            unsigned a=offset+wg*(BK*8), b=offset+BM*BK/8;
            #pragma unroll
            for(int j=0;j<BK/16;++j)
                mma(layout | (a+j*128), layout | (b+j*128), acc, j ? 1 : k);
#else
            u64 a=layout+offset+wg*(BK*8), b=layout+offset+BM*BK/8;
            #pragma unroll
            for(int j=0;j<BK/16;++j)
                mma(a+j*128,b+j*128,acc,k+j);
#endif
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#endif
            if(k && lane==0)
                asm volatile("mbarrier.arrive.shared.b64 _,[%0];" :: "r"(empty+8*((s+STAGES-1)%STAGES)) : "memory");
            if(++s==STAGES) {s=0;phase^=1;}
        }
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        if(lane==0)
            asm volatile("mbarrier.arrive.shared.b64 _,[%0];" :: "r"(empty+8*((s+STAGES-1)%STAGES)) : "memory");
#if SQUARE_INPUT
        const unsigned scratch=empty+8*STAGES+16*64*2*(wg*4+warp);
        #pragma unroll
        for(int j=0;j<BN/64;++j)
            store_strip(scratch,acc+32*j,out,m,n,m0+wg*64+warp*16,n0+64*j,lane);
#else
        #pragma unroll
        for(int i=0;i<BN/4;++i) {
            int r=m0+wg*64+warp*16+lane/4+(i%2)*8;
            int c=n0+(i/2)*8+(lane%4)*2;
            out[(r*n+c)/2]=make_float2(round_bf16(acc[2*i]),round_bf16(acc[2*i+1]));
        }
#endif
    }
}
"""


def _mma_operands(source, count):
    # Each lane holds half the number of columns in an m64 WGMMA tile.
    regs = ",".join(f"%{i}" for i in range(count))
    outputs = ",".join(f'"+f"(acc[{i}])' for i in range(count))
    source = source.replace("%REGS", regs).replace("%OUTPUTS", outputs)
    source = source.replace("%ADD", f"%{count + 2}").replace("%A", f"%{count}").replace("%B", f"%{count + 1}")
    for i, arg in enumerate(("RA0", "RA1", "RA2", "RA3", "RB", "RADD")):
        source = source.replace("%" + arg, f"%{count + i}")
    return _TMA_HELPERS + source


def _mlp_tile_width(n, k):
    # Large aligned expansions amortize the larger epilogue and need
    # fewer input tiles for each row. Keep the deeper ring for short K.
    return 192 if k >= 1024 and n % 192 == 0 else 128


def _mlp_cuda_source(backward, row_major, bn):
    source = _mma_operands(_MLP_SOURCE.replace("%WIDTH", str(bn)), bn // 2)
    source = f'#define TILE_N {bn}\n#define ROW_MAJOR {int(row_major)}\n' + source
    return f'#define BACKWARD {int(backward)}\n#define TRANSPOSE "{int(backward)}"\n' + source


def _cuda_result(result):
    if int(result[0]):
        raise RuntimeError(str(result[0]))
    if len(result) > 1:
        return result[1]


@lru_cache(None)
def _mlp_cuda_plan(
    device, backward, row_major=False, weight_grad=False, paired=False, rect=False, bn=128,
    corr=None, recompute=False, prefix_d=0, linear=False,
):
    # Optional CUDA bindings. The Triton implementation remains available for
    # installations without NVRTC or support for Hopper-specific instructions.
    if torch.cuda.get_device_capability(device) != (9, 0):
        return None
    try:
        from cuda.bindings import driver, nvrtc

        if weight_grad:
            flags = f"#define PAIRED {int(paired)}\n#define RECT {int(rect)}\n"
            if prefix_d:
                flags += f"#define PREFIX_D {prefix_d}\n"
            if corr is not None:
                flags += f"#define CORR_D {corr[0]}\n#define A_IDX {corr[1]}\n"
            flags += f"#define SQUARE_INPUT {int(recompute)}\n"
            flags += f"#define DOWN_FORWARD {int(recompute and not backward)}\n"
            code = (flags + _mma_operands(_DW_SOURCE, 128 if rect else 96)).encode()
            name = b"weight_grad"
            smem = 4 * (2 * 192 * 64 * 2 + 16)
            if recompute:
                smem += (128 if rect else 192) * 64 * 2
        else:
            flags = f"#define RECOMPUTE {int(recompute)}\n"
            flags += f"#define LINEAR {int(linear)}\n"
            code = (flags + _mlp_cuda_source(backward, row_major, bn)).encode()
            name = b"project"
            stages = 4 if bn == 192 else 6
            smem = stages * ((128 + bn) * 128 + 16) + 2 * 128 * bn
        prog = _cuda_result(nvrtc.nvrtcCreateProgram(code, b"simplehc_mlp.cu", 0, [], []))
        try:
            _cuda_result(nvrtc.nvrtcCompileProgram(prog, 2, [b"-arch=sm_90a", b"-std=c++17"]))
            data = bytearray(_cuda_result(nvrtc.nvrtcGetCUBINSize(prog)))
            _cuda_result(nvrtc.nvrtcGetCUBIN(prog, data))
        finally:
            nvrtc.nvrtcDestroyProgram(prog)
        module = _cuda_result(driver.cuModuleLoadData(bytes(data)))
        function = _cuda_result(driver.cuModuleGetFunction(module, name))
        attr = driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        _cuda_result(driver.cuFuncSetAttribute(function, attr, smem))
        return driver, module, function, smem
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError, TypeError):
        return None


def _launch_tma(plan, a, b, outputs, dims, sms, threads, extra_maps=()):
    import ctypes

    driver, module, function, smem = plan
    # Pass the tensor maps by value. The launch copies the parameters
    # before returning, and the tensors stay on the caller's stream.
    scalars = [ctypes.c_void_p(t.data_ptr()) for t in outputs]
    scalars += [ctypes.c_int(i) for i in dims]
    args = (ctypes.c_void_p * (len(scalars) + 2 + len(extra_maps)))(
        a.tma_desc_cpu_ptr(), b.tma_desc_cpu_ptr(), *(m.tma_desc_cpu_ptr() for m in extra_maps),
        *(ctypes.addressof(s) for s in scalars),
    )
    stream = torch.cuda.current_stream(outputs[0].device).cuda_stream
    _cuda_result(driver.cuLaunchKernel(
        function, sms, 1, 1, threads, 1, 1, smem, stream, ctypes.addressof(args), 0,
    ))


def _launch_linear_cast(plan, a, b, out, cast, weight, m, n, k, bn, group, sms):
    """Produce one linear output and cast an independent FP32 weight in groups of eight."""
    dims = (weight.numel() // 8, m * n // (128 * bn), n, k // 64, group)
    _launch_tma(plan, a, b, (out, cast, weight), dims, sms, 384)


def _launch_mlp(plan, a, b, h, out, m, n, k, sms, cast_weight=None):
    group = 4 if n * k * 2 <= (8 << 20) else (16 if m % 2048 == 0 else 8)
    bn = _mlp_tile_width(n, k)
    if cast_weight is not None:
        _launch_linear_cast(plan, a, b, h, out, cast_weight, m, n, k, bn, group, sms)
        return
    _launch_tma(plan, a, b, (h, out), (m * n // (128 * bn), n, k // 64, group), sms, 384)


@triton.jit
def _simplehc_square_mm_kernel(
    A, B, H, OUT, M, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr, BACKWARD: tl.constexpr,
):
    """Project into the wide MLP dimension and apply the activation or its derivative."""
    grid_n: tl.constexpr = N // BN
    for tile in tl.range(tl.program_id(0), (M // BM) * grid_n, tl.num_programs(0), flatten=True):
        m = (tile // (GROUP * grid_n) * GROUP + tile % GROUP) * BM
        n = tile // GROUP % grid_n * BN
        acc = tl.zeros((BM, BN), tl.float32)
        for k in range(0, K, BK):
            a = _load_tile(A, [m, k], [BM, BK])
            if BACKWARD:
                b = _load_tile(B, [k, n], [BK, BN])
                acc = tl.dot(a, b, acc)
            else:
                w = _load_tile(B, [n, k], [BN, BK])
                acc = tl.dot(a, tl.trans(w), acc)
        idx = (m + tl.arange(0, BM))[:, None] * N + (n + tl.arange(0, BN))[None, :]
        # Preserve the BF16 rounding of both GEMMs before the FP32 elementwise operations.
        rounded = acc.to(tl.bfloat16)
        if BACKWARD:
            h = tl.load(H + idx)
            value = rounded.to(tl.float32) * (2. * h.to(tl.float32))
            # Round two FP32 products together. Mask after rounding so a
            # nonpositive preactivation produces +0 even for nonfinite dy.
            # Unordered compares keep NaNs, as in where(h <= 0, 0, value).
            out = tl.inline_asm_elementwise(
                """
                {
                    .reg .b32 mask, v, zero;
                    mov.b32 zero, 0;
                    set.gtu.u32.bf16x2 mask, $1, zero;
                    cvt.rn.bf16x2.f32 v, $3, $2;
                    and.b32 $0, v, mask;
                }
                """,
                constraints="=r,r,f,f", args=[h, value], dtype=tl.bfloat16, is_pure=True, pack=2,
            )
        else:
            tl.store(H + idx, rounded)
            z = tl.maximum(rounded.to(tl.float32), 0., propagate_nan=tl.PropagateNan.ALL)
            out = z * z
        tl.store(OUT + idx, out.to(tl.bfloat16))


@triton.jit
def _simplehc_mlp_wgrad_kernel(
    A, B, DW, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, SMS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr, TRANSPOSE: tl.constexpr,
):
    """Widen a rounded MLP gradient directly in the GEMM epilogue."""
    grid_m: tl.constexpr = M // BM
    grid_n: tl.constexpr = N // BN
    for tile in tl.range(tl.program_id(0), grid_m * grid_n, SMS, flatten=True):
        m = (tile // (GROUP * grid_n) * GROUP + tile % GROUP) * BM
        n = tile // GROUP % grid_n * BN
        acc = tl.zeros((BM, BN), tl.float32)
        for i in range(K // BK):
            a = _load_tile(A, [i * BK, m], [BK, BM])
            b = _load_tile(B, [i * BK, n], [BK, BN])
            acc = tl.dot(tl.trans(a), b, acc)
        rows = m + tl.arange(0, BM)
        cols = n + tl.arange(0, BN)
        out = acc.to(tl.bfloat16).to(tl.float32)
        if TRANSPOSE:
            tl.store(DW + cols[:, None] * M + rows[None, :], tl.trans(out))
        else:
            tl.store(DW + rows[:, None] * N + cols[None, :], out)


def _mlp_grad_target(weight, cast):
    # Retain just the usage flag on the autograd context. The tensor inputs
    # provide both routes to the parameter, with only one used in backward.
    cache = _weight_cache.get()
    if (
        cache is not None and weight is not cast and weight.numel() >= (1 << 22)
        and weight in cache and cache[weight][0] is cast
    ):
        return weight, cache[weight][1]
    return None, None


_pending_boundary = ContextVar("simplehc_boundary", default=None)
_pending_corr = ContextVar("simplehc_correction", default=None)


class _CorrectionVJP:
    """Share work only between a correction and its immediate linear consumer."""

    result = None

    def __init__(self, slot, index):
        self.slot = slot
        self.index = index
        self.stream = torch.cuda.current_stream().cuda_stream

    def prepare(self, dx, rstd, dots):
        ready, do, later, fused = self.slot
        if (
            not ready or do is None or fused is not False or do.requires_grad
            or dx.is_inference() or torch.cuda.current_stream(dx.device).cuda_stream != self.stream
            or any(j not in later for j in range(self.index + 1, 4))
            or rstd.dtype != torch.float32 or dots.dtype != torch.float32
            or any(t.device != dx.device or t.is_neg() or not t.is_contiguous() for t in (rstd, dots))
            or rstd.numel() != dx.numel() // dx.shape[-1] or dots.numel() != rstd.numel() * 16
        ):
            return None
        db1, db2 = (later.get(self.index + j, dx) for j in (1, 2))
        if any(
            not is_cuda_bf16(t) or t.is_neg() or t.shape != dx.shape or t.device != dx.device
            or not t.is_contiguous() or t.data_ptr() % 16
            for t in (dx, do, db1, db2)
        ):
            return None
        return torch.empty_like(dx), do, db1, db2, torch.empty_like(dx)

    def publish(self, dx, buffers):
        # A selective VJP can prune the correction entirely. Its speculative
        # results must not survive the incoming gradient in that case.
        owner = weakref.ref(self)

        def release(ref):
            task = owner()
            if task is not None and task.result is not None and task.result[0] is ref:
                task.result = None

        db, do, db1, db2, updated = buffers
        self.result = (
            weakref.ref(dx, release), dx._version, db, updated, do,
            db1 if self.index < 3 else None, db2 if self.index < 2 else None,
        )

    def take(self, dx):
        result, self.result = self.result, None
        if result is None:
            return None
        ref, version, db, updated, do, db1, db2 = result
        # A gradient hook or an additional consumer can replace or add to
        # dX. In that case use the regular kernel with the actual gradient.
        if (
            ref() is dx and dx._version == version and self.slot[1] is do
            and torch.cuda.current_stream(dx.device).cuda_stream == self.stream
            and self.slot[2].get(self.index + 1) is db1
            and self.slot[2].get(self.index + 2) is db2
        ):
            return db, updated
        return None


def _save_projection(ctx, x, *tensors):
    pending = _pending_corr.get()
    if pending and pending[0] is x and x.requires_grad:
        ctx.correction = pending[1]
        ctx.save_for_backward(x, *tensors, *pending[2:])
    else:
        ctx.correction = None
        ctx.save_for_backward(x, *tensors)


def _joint_grad(grad, x, maps, rows, sms, rect, correction):
    task, dx, rstd, dots = correction
    paired = len(maps) == 4
    m, d = x.shape
    buffers = task.prepare(dx, rstd, dots)
    if buffers is None:
        return None
    plan = _mlp_cuda_plan(x.device, True, weight_grad=True, paired=paired, rect=rect, corr=(d, task.index))
    if plan is None:
        return None
    outputs = (grad.new_empty((grad.shape[1], d), dtype=torch.float32),)
    if paired:
        outputs += (grad.new_empty((d, d), dtype=torch.float32),)
    args = (*reversed(outputs), dx, x, rstd, dots, *buffers)
    _launch_tma(plan, maps[0], maps[1], args, (rows, m // 64), sms, 384 if rect else 512, maps[2:])
    task.publish(dx, buffers)
    return outputs


def _mlp_weight_grad(grad, x, use, correction=None):
    # A tied weight must accumulate its BF16 contributions before widening.
    if use is not None and not use.shared and not torch.is_grad_enabled():
        k, rows = grad.shape
        cols = x.shape[1]
        if (
            k % 64 or any(not is_cuda_bf16(t) or not t.is_contiguous() or t.is_neg()
                          or t.data_ptr() % 16 for t in (grad, x))
        ):
            return grad.t().mm(x), None
        sms = torch.cuda.get_device_properties(grad.device).multi_processor_count
        rect = correction is not None and cols % 192 != 0 and rows % 512 == 0 and cols % 256 == 0
        if (
            k >= 4096 and (rect or (rows % (192 * 4) == 0 and cols % 192 == 0))
            and (rows < cols or rows * cols < (1 << 25) or correction is not None)
            and not torch.cuda.is_current_stream_capturing()
        ):
            # For wide down projections, store contiguous FP32 rows directly.
            # For wide up projections, use the producer warps for CorrNorm
            # if possible, otherwise keep the asymmetric Triton tile below.
            # Use complete tiles and avoid a lightly occupied final wave.
            tiles = rows * cols // (128 * 256 if rect else 192 * 192)
            if 16 * tiles >= 15 * triton.cdiv(tiles, sms) * sms:
                with torch.cuda.device(grad.device):
                    try:
                        ad = _tma_descriptor(grad.data_ptr(), k, rows, 64, 64, 2)
                        bd = _tma_descriptor(x.data_ptr(), k, cols, 64, 64, 2)
                    except (AttributeError, RuntimeError, TypeError, ValueError):
                        pass
                    else:
                        if correction is not None:
                            result = _joint_grad(grad, x, (ad, bd), rows, sms, rect, correction)
                            if result is not None:
                                return None, result[0]
                        if not rect and (rows < cols or rows * cols < (1 << 25)):
                            plan = _mlp_cuda_plan(grad.device, True, weight_grad=True)
                            if plan is not None:
                                out = grad.new_empty((rows, cols), dtype=torch.float32)
                                _launch_tma(plan, ad, bd, (out,), (rows, cols, k // 64, 4), sms, 512)
                                return None, out

        bm, bn, bk, group = 128, 256, 64, 4
        # A single full wave can also amortize the fused widening for
        # smaller matrices. Write contiguous rows in both orientations.
        tiles = rows * cols // (bm * bn)
        single_wave = k >= 4096 and 15 * sms <= 16 * tiles <= 16 * sms
        large = rows * cols >= (1 << 25)
        transpose = large and rows < cols
        a, b = (x, grad) if transpose else (grad, x)
        m, n = a.shape[1], b.shape[1]
        if (large or single_wave) and m % (bm * group) == 0 and n % bn == 0:
            with torch.cuda.device(grad.device):
                try:
                    if _modern_tma:
                        ad = TensorDescriptor.from_tensor(a, [bk, bm])
                        bd = TensorDescriptor.from_tensor(b, [bk, bn])
                    else:
                        ad = _tma_descriptor(a.data_ptr(), k, m, bk, bm, 2)
                        bd = _tma_descriptor(b.data_ptr(), k, n, bk, bn, 2)
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    pass
                else:
                    out = grad.new_empty((grad.shape[1], x.shape[1]), dtype=torch.float32)
                    _simplehc_mlp_wgrad_kernel[(sms,)](
                        ad, bd, out, m, n, k, sms, bm, bn, bk, group, transpose, num_warps=8, num_stages=3,
                    )
                    return None, out
    return grad.t().mm(x), None


def _can_recompute_square(m, n, k, sms):
    # Both projection shapes must have full tiles and well-filled final
    # waves. The transposed FP32 stores also use 32-bit indexing.
    if k % 256 or m % 512 or max(n * k, m * n, m * k) >= (1 << 31):
        return False
    if k % 768 == 0 and n % 768 == 0:
        dw_tiles = n * k // (192 * 192)
    else:
        # Use a 128x256 rectangle for the single-wave weight gradient.
        dw_tiles = n * k // (128 * 256)
        if n % 512 or dw_tiles > sms:
            return False
    tiles = (m * k // (128 * 256), dw_tiles)
    return all(16 * t >= 15 * triton.cdiv(t, sms) * sms for t in tiles)


def _square_project(x, w, *, wgrad):
    """Square the positive BF16 preactivation in registers, with no saved copy."""
    if (
        torch.cuda.is_current_stream_capturing() or x.device != w.device
        or x.device.index != torch.cuda.current_device()
        or any(not is_cuda_bf16(a) or not a.is_contiguous() or a.is_neg() or a.data_ptr() % 16 for a in (x, w))
    ):
        return None
    n = x.shape[-1]
    m = x.numel() // n
    k = w.shape[1] if wgrad else w.shape[0]
    if w.shape != ((m, k) if wgrad else (k, n)):
        return None
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    if not _can_recompute_square(m, n, k, sms):
        return None
    try:
        a = _tma_descriptor(x.data_ptr(), m, n, 64, 64, 2)
        b = _tma_descriptor(w.data_ptr(), *w.shape, 64, 64, 2)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None
    rect = not wgrad or k % 768 != 0 or n % 768 != 0
    plan = _mlp_cuda_plan(x.device, wgrad, weight_grad=True, rect=rect, recompute=True)
    if plan is None:
        return None
    if wgrad:
        out = x.new_empty((k, n), dtype=torch.float32)
        _launch_tma(plan, a, b, (out,), (n, k, m // 64, 4), sms, 384 if rect else 512)
    else:
        out = x.new_empty((*x.shape[:-1], k))
        _launch_tma(plan, a, b, (out,), (m, k, n // 64, 4), sms, 384)
    return out


class _UpProjection(torch.autograd.Function):
    """Return the linear output and optionally its squared ReLU for _SquareLinear."""

    @staticmethod
    def forward(ctx, x, weight, a, b, group, plan, master, use, recompute, down):
        ctx.use = use
        n, k = weight.shape
        m = x.numel() // k
        h = _large_activation(x, (*x.shape[:-1], n))
        y = None if recompute else _large_activation(h, h.shape)
        sms = torch.cuda.get_device_properties(x.device).multi_processor_count
        cast = None
        if down is not None:
            cast = torch.empty_like(down, dtype=x.dtype)
            _launch_mlp(plan, a, b, h, cast, m, n, k, sms, cast_weight=down)
        elif plan is not None:
            _launch_mlp(plan, a, b, h, h if recompute else y, m, n, k, sms)
        elif recompute:
            # Long reductions can use the ordinary BF16 projection now
            # that the down projection forms its own activation tiles.
            torch.mm(x.view(m, k), weight.t(), out=h.view(m, n))
        else:
            if _modern_tma:
                a = TensorDescriptor.from_tensor(x.view(m, k), [128, 64])
                b = TensorDescriptor.from_tensor(weight, [256, 64])
            _simplehc_square_mm_kernel[(sms,)](
                a, b, h, y, m, n, k, 128, 256, 64, group, False, num_stages=3, num_warps=8,
            )
        # _SquareLinear differentiates the square with respect to h.
        # When present, y is only a cached intermediate.
        if y is not None:
            ctx.mark_non_differentiable(y)
        elif cast is not None:
            # The cached weight has its own _AutocastWeight edge. A tied
            # reuse can request its gradient independently of this layer.
            ctx.mark_non_differentiable(cast)
        ctx.set_materialize_grads(False)
        _save_projection(ctx, x, weight)
        return h, y, cast

    @staticmethod
    def backward(ctx, dh, _dy, _dcast):
        x, weight, *saved = ctx.saved_tensors
        n, k = weight.shape
        grad = dh.reshape(-1, n)
        dw = dmaster = dx = correction = None
        if ctx.correction is not None and ctx.needs_input_grad[0] and not torch.is_grad_enabled():
            dx = grad.mm(weight).view_as(x)
            correction = (ctx.correction, dx, *saved)
        if ctx.needs_input_grad[1]:
            dw, dmaster = _mlp_weight_grad(grad, x.view(-1, k), ctx.use, correction)
        if dx is None and ctx.needs_input_grad[0]:
            dx = grad.mm(weight).view_as(x)
        return dx, dw, None, None, None, None, dmaster, None, None, None


class _SquareLinear(torch.autograd.Function):
    """Fuse the wide input gradient with the activation VJP on Hopper."""

    @staticmethod
    def forward(ctx, x, weight, y, master, use):
        ctx.use = use
        if y is None:
            out = _square_project(x, weight, wgrad=False) if use is not None else None
            if out is not None:
                ctx.save_for_backward(x, weight, None)
                return out
            y = _AutocastReLUSquare.apply(x)
        ctx.save_for_backward(x, weight, y if weight.requires_grad else None)
        return torch.nn.functional.linear(y, weight)

    @staticmethod
    def backward(ctx, dout):
        x, weight, y = ctx.saved_tensors
        k, n = weight.shape
        grad = dout.reshape(-1, k)
        m = grad.shape[0]
        dw = dmaster = None
        if ctx.needs_input_grad[1]:
            if y is None and not torch.is_grad_enabled() and not ctx.use.shared:
                dmaster = _square_project(x, grad, wgrad=True)
            if dmaster is None:
                # Rebuild for higher derivatives, tied casts and unsupported VJPs.
                if y is None or torch.is_grad_enabled():
                    y = _AutocastReLUSquare.apply(x)
                dw, dmaster = _mlp_weight_grad(grad, y.reshape(m, n), ctx.use)

        dx = None
        if (
            not torch.is_grad_enabled() and is_cuda_bf16(grad)
            and grad.is_contiguous() and not grad.is_neg() and grad.data_ptr() % 16 == 0
            and weight.is_contiguous() and weight.data_ptr() % 16 == 0
            and x.is_contiguous() and not x.is_neg() and not weight.is_neg()
        ):
            bm, bn, bk = 128, 256, 64
            with torch.cuda.device(grad.device):
                sms = torch.cuda.get_device_properties(grad.device).multi_processor_count
                try:
                    a = _tma_descriptor(grad.data_ptr(), m, k, bm, bk, 2)
                    b = _tma_descriptor(weight.data_ptr(), k, n, bk, bn, 2)
                except RuntimeError:
                    # A fresh backward thread may have no CUDA driver context yet.
                    # In this case let PyTorch initialize it via the native GEMM.
                    pass
                else:
                    dx = _try_pooled_activation(x, x.shape, x.numel() * x.element_size(), reuse_only=True)
                    if dx is None:
                        dx = torch.empty_like(x)
                    plan = None
                    # For long reductions the 192-column tile amortizes the
                    # activation loads while alternating the two warp groups.
                    # Keep the wider Triton tile when 192 would leave a tail.
                    tile_n = _mlp_tile_width(n, k)
                    if (
                        (k <= 2048 or (k <= 4096 and tile_n == 192))
                        and m * n >= (1 << 25) and x.data_ptr() % 16 == 0
                        and not torch.cuda.is_current_stream_capturing()
                    ):
                        # Leave space in L2 for the saved preactivations and dX.
                        plan = _mlp_cuda_plan(
                            grad.device, True, row_major=n * k * 2 <= (24 << 20), bn=tile_n
                        )
                    if plan is not None:
                        # The inner descriptor dimension is clamped at 64 BF16 elements.
                        _launch_mlp(plan, a, b, x, dx, m, n, k, sms)
                    else:
                        if _modern_tma:
                            a = TensorDescriptor.from_tensor(grad, [bm, bk])
                            b = TensorDescriptor.from_tensor(weight, [bk, bn])
                        _simplehc_square_mm_kernel[(sms,)](
                            a, b, x, dx, m, n, k, bm, bn, bk, 8, True, num_stages=3, num_warps=8,
                        )
        if dx is None:
            dy = grad.mm(weight).reshape_as(x)
            dx = torch.where(x <= 0., 0., dy.float() * (2. * x.float())).to(x.dtype)
        return dx, dw, None, dmaster, None


def _can_fuse_square_linear(x, weight):
    if (
        not torch.is_grad_enabled() or not x.requires_grad or x.ndim < 2
        or weight.ndim != 2 or not weight.is_contiguous() or weight.is_neg()
        or _tma_descriptor is None or not (_modern_tma or hasattr(tl, "_experimental_descriptor_load"))
        or torch.cuda.get_device_capability(x.device) != (9, 0)
    ):
        return False
    k, n = weight.shape
    # TMA requires aligned operands. The persistent kernel needs enough
    # full tiles for the saved activation traffic to justify custom dispatch.
    if (
        k < 512 or k % 64 or n != x.shape[-1] or n % 256 or n < 2 * k
        or x.numel() // n % (8 * 128) or not (1 << 24) <= x.numel() < (1 << 31)
    ):
        return False
    return True


# Below ~48 MiB of packed QKV, the cost of dispatching a custom backward
# outweighs the saved concatenation on SM90.
_MIN_PACKED_ELEMENTS = 3 * (1 << 23)


class _SplitQKV(torch.autograd.Function):
    """Reverse a last-axis split without a copy if its gradients are still packed."""

    @staticmethod
    def forward(ctx, x):
        return x.chunk(3, dim=-1)

    @staticmethod
    def backward(ctx, dq, dk, dv):
        packed = dq._base
        b, t, width = dq.shape
        if (
            packed is not None and packed is dk._base and packed is dv._base
            and packed.shape == (b, t, 3 * width) and packed.is_contiguous()
            and packed.dtype == dq.dtype and not torch.is_grad_enabled()
            and all(
                g.stride() == packed.stride() and not g.is_neg()
                and g.storage_offset() == packed.storage_offset() + i * width
                for i, g in enumerate((dq, dk, dv))
            )
        ):
            return packed
        return torch.cat((dq, dk, dv), dim=-1)


class _PackedAttentionPlan:
    """cuDNN SDPA backward with three output views into one [B, T, 3*H*D] gradient."""

    def __init__(self, cudnn, shape, stream):
        b, h, t, d = shape
        width = h * d
        packed = (t * 3 * width, d, 3 * width, 1)
        dense = (t * width, d, width, 1)
        self.shape = shape
        self.packed_stride = packed
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.handle = cudnn.create_handle()
        weakref.finalize(self, cudnn.destroy_handle, self.handle)
        cudnn.set_stream(self.handle, stream)
        graph = cudnn.pygraph(
            io_data_type=cudnn.data_type.BFLOAT16,
            intermediate_data_type=cudnn.data_type.FLOAT,
            compute_data_type=cudnn.data_type.FLOAT,
            handle=self.handle,
        )
        q, k, v, o, do = [graph.tensor(dim=shape, stride=s) for s in (packed, packed, packed, dense, dense)]
        stats = graph.tensor(dim=(b, h, t, 1), stride=(h * t, t, 1, 1), data_type=cudnn.data_type.FLOAT)
        grads = graph.sdpa_backward(q, k, v, o, do, stats, attn_scale=1.0 / math.sqrt(d), use_causal_mask=True)
        for grad in grads:
            grad.set_output(True).set_dim(shape).set_stride(packed)
        graph.build([cudnn.heur_mode.A])
        self.graph = graph
        self.tensors = tuple(x.get_uid() for x in (q, k, v, o, do, stats, *grads))

    def run(self, q, k, v, out, dout, stats, packed_output=False):
        # Saved-tensor hooks can restore a view as a dense copy. cuDNN
        # uses the fixed graph strides even when it receives a new pointer.
        b, h, t, d = self.shape
        if (
            any(x.shape != self.shape or x.dtype != torch.bfloat16 or x.device != self.device
                for x in (q, k, v, out, dout))
            or stats.numel() != b * h * t or stats.dtype != torch.float32 or stats.device != self.device
        ):
            raise RuntimeError("Saved attention tensors no longer match the cuDNN plan")
        if any(x.stride() != self.packed_stride or x.is_neg() or x.data_ptr() % 16 for x in (q, k, v)):
            packed = torch.stack([x.transpose(1, 2) for x in (q, k, v)], dim=2).contiguous()
            q, k, v = (x.transpose(1, 2) for x in packed.unbind(2))

        def aligned(x):
            x = x.resolve_neg().contiguous()
            return x.clone() if x.data_ptr() % 16 else x

        out = aligned(out.transpose(1, 2)).transpose(1, 2)
        dout = aligned(dout.transpose(1, 2)).transpose(1, 2)
        stats = aligned(stats)
        buf = q.new_empty((b, t, 3 * h * d))
        grads = tuple(x.view(b, t, h, d).transpose(1, 2) for x in buf.chunk(3, dim=-1))
        workspace = q.new_empty(self.graph.get_workspace_size(), dtype=torch.uint8)
        args = (q, k, v, out, dout, stats, *grads)
        self.graph.execute(dict(zip(self.tensors, args)), workspace, handle=self.handle)
        return buf if packed_output else grads


@lru_cache(maxsize=16)
def _attention_plan(shape, device, stream):
    # The cuDNN Python frontend is optional. Keep the native path on unsupported stacks.
    try:
        import cudnn
        with torch.cuda.device(device):
            return _PackedAttentionPlan(cudnn, shape, stream)
    except (ImportError, OSError, AttributeError, TypeError, RuntimeError):
        return None


class _PackedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, plan):
        out, stats, *_ = torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, v, None, True, 0.0, True)
        ctx.save_for_backward(q, k, v, out, stats)
        # Autograd runs the CUDA backward node on the stream used by forward.
        ctx.plan = plan
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dout):
        q, k, v, out, stats = ctx.saved_tensors
        with torch.cuda.device(q.device):
            return (*ctx.plan.run(q, k, v, out, dout, stats), None)


def _packed_plan(q, k, v):
    if is_cuda_bf16(q) and q.ndim == 4 and q.numel() * 3 >= _MIN_PACKED_ELEMENTS:
        _, h, t, d = q.shape
        stride = (t * 3 * h * d, d, 3 * h * d, 1)
        if (
            d == 128 and t % 128 == 0
            and all(
                type(x) is torch.Tensor and x.shape == q.shape and x.stride() == stride
                and x.dtype == q.dtype and x.device == q.device and x.requires_grad and not x.is_neg()
                and x.storage_offset() % 8 == 0
                for x in (q, k, v)
            )
            and torch.cuda.get_device_capability(q.device) == (9, 0)
            and hasattr(torch, "_fused_sdp_choice")
            and torch._fused_sdp_choice(q, k, v, is_causal=True) == torch.nn.attention.SDPBackend.CUDNN_ATTENTION.value
        ):
            return _attention_plan(q.shape, q.device, torch.cuda.current_stream(q.device).cuda_stream)
    return None


def _packed_attention_op(func, args, kwargs):
    """Specialize the packed BF16 self-attention layout when PyTorch selects cuDNN."""
    if not torch.is_grad_enabled():
        return func(*args, **kwargs)
    if func is torch.Tensor.chunk and len(args) == 2 and args[1] == 3 and len(kwargs) == 1 and kwargs.get("dim") == -1:
        x = args[0]
        if (
            is_cuda_bf16(x) and x.ndim == 3 and x.requires_grad
            and x.numel() >= _MIN_PACKED_ELEMENTS and x.shape[-1] % (3 * 128) == 0 and x.is_contiguous()
        ):
            return _SplitQKV.apply(x)
    elif func is torch.nn.functional.scaled_dot_product_attention and len(args) == 3 and len(kwargs) == 1 and kwargs.get("is_causal") is True:
        plan = _packed_plan(*args)
        if plan is not None:
            return _PackedAttention.apply(*args, plan)
    return func(*args, **kwargs)


def _chain_chunk(x, chunks, dim):
    return _packed_attention_op(torch.Tensor.chunk, (x, chunks), {"dim": dim})


def _chain_attention(q, k, v, is_causal):
    return _packed_attention_op(torch.nn.functional.scaled_dot_product_attention, (q, k, v), {"is_causal": is_causal})


class _BoundaryPrefix:
    """Overlap independent K1 rows with the first attention's weight gradients.

    The boundary remains the sole owner of its saved tensors. Hooks,
    checkpointing and pruned backward graphs can drop or replace them.
    In that case the unmodified K1 grid computes every row.
    """

    result = None
    upstream = None

    def __init__(self, streams, pre, rs):
        self.stream = torch.cuda.current_stream(streams.device).cuda_stream
        self.saved = tuple(map(weakref.ref, (streams, pre, rs)))
        self.bases = {}

    def launch(self, hub, gn, nh, maps, sms, rect):
        if (
            self.upstream is None or len(self.bases) != 3 or len(hub.k1_outs) != 4
            or torch.cuda.current_stream(gn.device).cuda_stream != self.stream
        ):
            return None
        d = gn.shape[-1]
        m = gn.numel() // d
        streams, pre, rs = (ref() for ref in self.saved)
        gs = self.upstream()
        bases = [self.bases[j]() for j in (1, 2, 3)]
        outs = [hub.k1_outs[j] for j in range(4)]
        if (
            streams is None or pre is None or rs is None or gs is None
            or streams.shape != gs.shape or streams.numel() != 4 * m * d
            or pre.numel() != 16 * m or rs.numel() != m
            or any(t is None or t.numel() != m * d for t in (*bases, *outs))
            or any(t.dtype != torch.bfloat16 for t in (streams, gs, gn, nh, *bases, *outs))
            or pre.dtype != torch.float32 or rs.dtype != torch.float32
        ):
            return None
        inputs = (streams, gs, gn, nh, rs, *bases, *outs[:3], pre, outs[3])
        if any(
            t.device != gn.device or not t.is_contiguous() or t.is_neg() or t.is_inference() or t.data_ptr() % 16
            for t in inputs
        ):
            return None
        # Three warps per SM. Schedule only whole rounds, scaling the
        # fraction of rows by the reduction time available in the GEMM.
        wave = 3 * sms
        # Longer square-tile GEMMs can hide another round of K1 rows.
        work_per_warp = 4352 if not rect and d > 2048 else 4608
        prefix = (m * d // work_per_warp) // wave * wave
        if not prefix:
            return None
        plan = _mlp_cuda_plan(gn.device, True, weight_grad=True, paired=True, rect=rect, prefix_d=d)
        if plan is None:
            return None
        ds = torch.empty_like(streams)
        dp, dd, dq = (torch.empty_like(pre) for _ in range(3))
        wq = pre.new_empty((3 * d, d))
        wo = pre.new_empty((d, d))
        args = (wo, wq, *inputs[:-1], ds, dp, dd, outs[3], dq)
        _launch_tma(plan, maps[0], maps[1], args, (m // 64, prefix), sms, 384 if rect else 512, maps[2:])

        # Release speculative buffers if autograd prunes the boundary.
        owner = weakref.ref(self)

        def release(ref):
            task = owner()
            if task is not None and task.result is not None and task.result[0][2][0] is ref:
                task.result = None

        saved = tuple((weakref.ref(t, release if t is gn else None), t._version) for t in inputs)
        # The boundary saves NH as an output, so autograd can rebuild
        # its Python wrapper. Pin the storage until the pointer check.
        self.result = (saved, nh.detach(), (prefix, ds, dp, dd, dq))
        return wq, wo

    def take(self, *inputs):
        result, self.result = self.result, None
        self.upstream = None
        self.bases.clear()
        if result is None or torch.cuda.current_stream(inputs[0].device).cuda_stream != self.stream:
            return None
        saved, nh, outputs = result
        for i, ((ref, version), t) in enumerate(zip(saved, inputs, strict=True)):
            if t.is_inference() or version != t._version:
                return None
            if i == 3:
                if t.is_neg() or not t.is_set_to(nh):
                    return None
            elif ref() is not t:
                return None
        return outputs


def _paired_weight_grads(dqkv, x, dout, y, correction=None, boundary=None):
    """Compute the two attention weight gradients on a shared grid of full tiles."""
    d = x.shape[-1]
    m = x.numel() // d
    inputs = (dqkv, x, dout, y)
    if (
        d % 512 or m % 64 or torch.cuda.is_current_stream_capturing()
        or any(not is_cuda_bf16(a) or not a.is_contiguous() or a.is_neg() or a.data_ptr() % 16 for a in inputs)
    ):
        return None
    # A lightly occupied last wave can erase the saving from combining dW.
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    rect = d % (4 * 192) != 0
    tiles = 4 * d * d // (128 * 256 if rect else 192 * 192)
    if 16 * tiles < 15 * triton.cdiv(tiles, sms) * sms:
        return None
    try:
        maps = [_tma_descriptor(a.data_ptr(), m, a.shape[-1], 64, 64, 2) for a in inputs]
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None
    if boundary is not None:
        hub, gn, nh = boundary
        result = hub.prefix.launch(hub, gn, nh, maps, sms, rect)
        if result is not None:
            return result
    if correction is not None:
        result = _joint_grad(dqkv, x, maps, 4 * d, sms, rect, correction)
        if result is not None:
            return result
    plan = _mlp_cuda_plan(x.device, True, weight_grad=True, paired=True, rect=rect)
    if plan is None:
        return None
    dq = x.new_empty((3 * d, d), dtype=torch.float32)
    do = x.new_empty((d, d), dtype=torch.float32)
    _launch_tma(plan, maps[0], maps[1], (do, dq), (4 * d, d, m // 64, 4), sms, 384 if rect else 512, maps[2:])
    return dq, do


def _attention_input_grad(dqkv, wq):
    """Use the single-output attention tile with a transposed TMA weight operand."""
    m, k = dqkv.shape
    d = wq.shape[1]
    if (
        d > 3072 or d % 192 or m % 128 or m * k >= (1 << 31) or k != 3 * d or wq.shape[0] != k
        or torch.cuda.is_current_stream_capturing()
        or any(not is_cuda_bf16(v) or v.is_neg() or not v.is_contiguous() or v.data_ptr() % 16
               for v in (dqkv, wq))
    ):
        return dqkv.mm(wq)
    # A mostly empty last wave would outweigh the faster main loop.
    tiles = (m // 128) * (d // 192)
    sms = torch.cuda.get_device_properties(dqkv.device).multi_processor_count
    if tiles * 16 < 15 * triton.cdiv(tiles, sms) * sms:
        return dqkv.mm(wq)
    try:
        a = _tma_descriptor(dqkv.data_ptr(), m, k, 128, 64, 2)
        b = _tma_descriptor(wq.data_ptr(), k, d, 64, 64, 2)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return dqkv.mm(wq)
    plan = _mlp_cuda_plan(dqkv.device, True, row_major=True, bn=192, linear=True)
    if plan is None:
        return dqkv.mm(wq)
    dx = dqkv.new_empty((m, d))
    # Both pointers refer to the same output. Only H is used for attention dX.
    _launch_tma(plan, a, b, (dx, dx), (tiles, d, k // 64, 1), sms, 384)
    return dx


class _ProjectedAttention(torch.autograd.Function):
    """Defer the output-weight VJP until the packed SDPA backward produces dQKV."""

    @staticmethod
    def forward(ctx, x, wq, wo, master_q, master_o, uses, plan, q, k, v):
        out, stats, *_ = torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, v, None, True, 0.0, True)
        _save_projection(ctx, x, wq, wo, q, k, v, out, stats)
        ctx.plan = plan
        ctx.uses = uses
        pending = _pending_boundary.get()
        ctx.boundary = pending[1] if pending and pending[0] is x else None
        return torch.nn.functional.linear(out.transpose(1, 2).reshape_as(x), wo)

    @staticmethod
    def backward(ctx, dout):
        x, wq, wo, q, k, v, out, stats, *saved = ctx.saved_tensors
        b, h, t, head_dim = q.shape
        d = h * head_dim
        if torch.is_grad_enabled():
            # Keep the differentiable linear operations around the existing
            # once-differentiable SDPA for higher-order gradient requests.
            # Separate views isolate this use if a weight is also used upstream.
            inp, w1, w2 = x.view_as(x), wq.view_as(wq), wo.view_as(wo)
            packed = torch.nn.functional.linear(inp, w1)
            heads = [a.view(b, t, h, head_dim).transpose(1, 2) for a in packed.chunk(3, dim=-1)]
            y = _PackedAttention.apply(*heads, ctx.plan).transpose(1, 2).reshape_as(inp)
            result = torch.nn.functional.linear(y, w2)
            inputs = (inp, w1, w2) if inp.requires_grad else (w1, w2)
            grads = torch.autograd.grad(result, inputs, dout, create_graph=True)
            if not inp.requires_grad:
                grads = (None, *grads)
            return (*grads, *(None,) * 7)
        g = dout.reshape(-1, d)
        with torch.cuda.device(x.device):
            dy = g.mm(wo).view(b, t, h, head_dim).transpose(1, 2)
            dqkv = ctx.plan.run(q, k, v, out, dy, stats, packed_output=True).view(-1, 3 * d)
            x2 = x.reshape(-1, d)
            y = out.transpose(1, 2).reshape(-1, d)
            # Preserve accumulation in BF16 when another use of either
            # cast appeared later in the chain, including partial tying.
            pair = dx = correction = boundary = None
            if not any(use.shared for use in ctx.uses):
                if ctx.correction is not None and ctx.needs_input_grad[0]:
                    dx = _attention_input_grad(dqkv, wq).view_as(x)
                    correction = (ctx.correction, dx, *saved)
                elif ctx.boundary is not None and ctx.needs_input_grad[0] and 3 in ctx.boundary.k1_outs:
                    dx = _attention_input_grad(dqkv, wq).view_as(x)
                    boundary = (ctx.boundary, dx, x)
                pair = _paired_weight_grads(dqkv, x2, g, y, correction, boundary)
            if dx is None and ctx.needs_input_grad[0]:
                dx = _attention_input_grad(dqkv, wq).view_as(x)
            if pair is None:
                return dx, dqkv.t().mm(x2), g.t().mm(y), None, None, None, None, None, None, None
            return dx, None, None, *pair, None, None, None, None, None


class _QKVAndCast(torch.autograd.Function):
    """Keep the output cast differentiable if it is later used by a tied layer."""

    @staticmethod
    def forward(ctx, x, wq, out_weight, a, b, plan, bn, group):
        d = x.shape[-1]
        m = x.numel() // d
        qkv = x.new_empty((*x.shape[:-1], 3 * d))
        wo = torch.empty_like(out_weight, dtype=x.dtype)
        sms = torch.cuda.get_device_properties(x.device).multi_processor_count
        _launch_linear_cast(plan, a, b, qkv, wo, out_weight, m, 3 * d, d, bn, group, sms)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, wq)
        return qkv, wo

    @staticmethod
    def backward(ctx, grad, dwo):
        # _ProjectedAttention normally owns the QKV VJP. A different
        # SDPA backend can also consume the differentiable packed result.
        dx = dwq = None
        if grad is not None:
            x, wq = ctx.saved_tensors
            d = x.shape[-1]
            g = grad.reshape(-1, 3 * d)
            if ctx.needs_input_grad[0]:
                dx = g.mm(wq).view_as(x)
            if ctx.needs_input_grad[1]:
                dwq = g.t().mm(x.reshape(-1, d))
        return dx, dwq, dwo.float() if dwo is not None else None, None, None, None, None, None


def _try_qkv_cast(x, wq, out_weight, cache, m, d):
    # Use whole 128 x 192 tiles. Each group has a complete set of
    # 128-row tiles and the packed output fits the kernel's index range.
    if (
        not 1024 <= d <= 3072 or d % 512 or m % 1024 or m * d < (1 << 23) or 3 * m * d >= (1 << 31)
        or cache is None or not torch.is_autocast_cache_enabled() or not torch.is_grad_enabled()
        or type(out_weight) is not torch.nn.Parameter or out_weight in cache
        or out_weight.dtype != torch.float32 or not out_weight.requires_grad or out_weight.shape != (d, d)
        or type(x) is not torch.Tensor or not is_cuda_bf16(x) or type(wq) is not torch.Tensor
        or not is_cuda_bf16(wq) or wq.shape != (3 * d, d)
        or x.shape[-1] != d or x.numel() != m * d or x.device.index != torch.cuda.current_device()
        or any(t.device != x.device or t.is_neg() or not t.is_contiguous() or t.data_ptr() % 16
               for t in (x, wq, out_weight))
        or not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16
        or torch.cuda.is_current_stream_capturing() or _tma_descriptor is None
        or torch.cuda.get_device_capability(x.device) != (9, 0)
    ):
        return None
    # For small QKV weights each row of X can be reused across all
    # output columns. Group rows when the weights outgrow L2.
    bn = 192
    group = 1 if d <= 2048 else (32 if m % 4096 == 0 else 8)
    try:
        a = _tma_descriptor(x.data_ptr(), m, d, 128, 64, 2)
        b = _tma_descriptor(wq.data_ptr(), 3 * d, d, bn, 64, 2)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None
    plan = _mlp_cuda_plan(x.device, False, bn=bn, row_major=group == 1, linear=True)
    if plan is None:
        return None
    packed, cast = _QKVAndCast.apply(x, wq, out_weight, a, b, plan, bn, group)
    cache[out_weight] = cast, _CastUse()
    return packed, cast


def _projected_attention(x, qkv_weight, out_weight, b, t, h):
    d = h * 128
    wq = _linear_weight(x, qkv_weight)
    cache = _weight_cache.get()
    pair = _try_qkv_cast(x, wq, out_weight, cache, b * t, d)
    if pair is None:
        packed = torch.nn.functional.linear(x, wq)
        wo = None
    else:
        packed, wo = pair
    q, k, v = (a.view(b, t, h, 128).transpose(1, 2) for a in _chain_chunk(packed, 3, -1))
    plan = _packed_plan(q, k, v) if torch.is_grad_enabled() else None
    if (
        plan is not None and cache is not None and torch.is_autocast_cache_enabled()
        and type(x) is torch.Tensor and is_cuda_bf16(x) and x.shape == (b, t, d) and x.is_contiguous()
        and wq.shape == (3 * d, d) and type(out_weight) is torch.nn.Parameter and out_weight.shape == (d, d)
        and x.device.index == torch.cuda.current_device()
        and _tma_descriptor is not None and d % 512 == 0 and t % 128 == 0 and b * t >= 4096
        and d * d * 4 < (1 << 31) and 3 * b * t * d < (1 << 31)
        and qkv_weight in cache and cache[qkv_weight][0] is wq
    ):
        if wo is None:
            wo = _linear_weight(x, out_weight)
        if out_weight in cache and cache[out_weight][0] is wo:
            uses = (cache[qkv_weight][1], cache[out_weight][1])
            # The QKV projection is part of this VJP. Keep only its values.
            return _ProjectedAttention.apply(
                x, wq, wo, qkv_weight, out_weight, uses, plan, q.detach(), k.detach(), v.detach(),
            )
    if plan is not None:
        out = _PackedAttention.apply(q, k, v, plan)
    else:
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    y = out.transpose(1, 2).contiguous().view(b, t, d)
    return torch.nn.functional.linear(y, _linear_weight(y, out_weight) if wo is None else wo)


def _square_linear(x, weight):
    # F.linear will cast its input to BF16 in this context. Store the FP32
    # square directly at that rounding boundary, and feed its BF16 gradient
    # straight to the fused derivative.
    if (
        is_cuda_bf16(x) and x.is_contiguous() and x.numel() > 0 and not x.is_neg()
        and x.device.index == torch.cuda.current_device()
        and type(weight) in (torch.Tensor, torch.nn.Parameter) and weight.device == x.device
        and weight.dtype in (torch.float32, torch.bfloat16)
        and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
    ):
        if _can_fuse_square_linear(x, weight):
            return _SquareLinear.apply(x, weight.to(torch.bfloat16), None, None, None)
        y = _AutocastReLUSquare.apply(x)
    else:
        y = torch.nn.functional.relu(x).square()
    return torch.nn.functional.linear(y, weight)


def _square_mlp(x, up, down):
    """Use the fused up projection only for aligned, complete SM90 tiles."""
    master_up = up
    up = _linear_weight(x, up)
    if (
        type(x) is torch.Tensor and is_cuda_bf16(x) and x.ndim >= 2 and x.is_contiguous()
        and not x.is_neg() and x.device.index == torch.cuda.current_device()
        and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
        and all(
            type(w) in (torch.Tensor, torch.nn.Parameter) and w.device == x.device
            and w.ndim == 2 and w.is_contiguous() and not w.is_neg() for w in (up, down)
        )
        and up.dtype == torch.bfloat16 and down.dtype in (torch.float32, torch.bfloat16)
        and x.shape[-1] == up.shape[1] and down.shape == up.shape[::-1]
        and torch.is_grad_enabled() and (x.requires_grad or up.requires_grad)
        and _tma_descriptor is not None and (_modern_tma or hasattr(tl, "_experimental_descriptor_load"))
        and torch.cuda.get_device_capability(x.device) == (9, 0)
    ):
        n, k = up.shape
        m = math.prod(x.shape[:-1])
        # Keep groups of rows small enough to reuse the projection tiles in L2.
        group = 16 if k > 2048 else 4
        if (
            512 <= k <= 4096 and k % 64 == 0 and n >= 2 * k and n % 256 == 0
            and m % (128 * max(group, 8)) == 0 and (1 << 25) <= m * n < (1 << 31)
            and x.data_ptr() % 16 == 0 and up.data_ptr() % 16 == 0
        ):
            try:
                a = _tma_descriptor(x.data_ptr(), m, k, 128, 64, 2)
                plan = None
                recompute = False
                cast_down = None
                if not torch.cuda.is_current_stream_capturing():
                    cache = _weight_cache.get()
                    recompute = (
                        type(down) is torch.nn.Parameter and down.dtype == torch.float32 and down.requires_grad
                        and cache is not None and torch.is_autocast_cache_enabled()
                        and n * k >= (1 << 22)
                        and _can_recompute_square(
                            m, n, k, torch.cuda.get_device_properties(x.device).multi_processor_count,
                        )
                    )
                    if k > 2048 and recompute:
                        recompute = _mlp_cuda_plan(
                            x.device, False, weight_grad=True, rect=True, recompute=True
                        ) is not None
                    if recompute and down not in cache and down.data_ptr() % 16 == 0:
                        plan = _mlp_cuda_plan(x.device, False, bn=_mlp_tile_width(n, k), linear=True)
                        if plan is not None:
                            cast_down = down.detach()
                    if k <= 2048 and plan is None:
                        plan = _mlp_cuda_plan(x.device, False, bn=_mlp_tile_width(n, k), recompute=recompute)
                        recompute = recompute and plan is not None
                bn = _mlp_tile_width(n, k) if plan is not None else 256
                b = _tma_descriptor(up.data_ptr(), n, k, bn, 64, 2)
            except (AttributeError, RuntimeError, TypeError, ValueError):
                pass
            else:
                h, y, cast = _UpProjection.apply(
                    x, up, a, b, group, plan, *_mlp_grad_target(master_up, up), recompute, cast_down
                )
                weight = _linear_weight(h, down, cast).to(torch.bfloat16)
                return _SquareLinear.apply(h, weight, y, *_mlp_grad_target(down, weight))
    h = torch.nn.functional.linear(x, up)
    return _square_linear(h, _linear_weight(h, down))


def _fuse_projected_attention(graph):
    """Match an unbranched pair of bias-free linears around causal packed SDPA."""
    import operator

    nodes = [n for n in graph.nodes if n.op not in ("placeholder", "output")]
    if len(nodes) != 16:
        return False
    first, split, q, k, v, qv, qt, kv, kt, vv, vt, attn, trans, contiguous, view, last = nodes
    linear = torch.nn.functional.linear
    for node in (first, last):
        if (
            node.op != "call_function" or node.target is not linear or node.kwargs
            or len(node.args) not in (2, 3) or node.args[2:] not in ((), (None,))
            or not isinstance(node.args[1], torch.fx.Node) or node.args[1].op != "placeholder"
        ):
            return False
    x, wq = first.args[:2]
    if (
        not isinstance(x, torch.fx.Node) or x.op != "placeholder" or last.args[0] is not view
        or any(len(n.users) != (3 if n is split else 1) for n in nodes[:-1])
        or split.op != "call_method" or split.target != "chunk" or split.args != (first, 3)
        or split.kwargs != {"dim": -1} or len(qv.args) != 5
    ):
        return False
    b, t, h, head_dim = qv.args[1:]
    if not all(type(i) is int and i > 0 for i in (b, t, h, head_dim)) or head_dim != 128:
        return False
    if h * 128 % 512 or b * t < 4096 or t % 128:
        return False

    def method(node, name, *args):
        return node.op == "call_method" and node.target == name and node.args == args and not node.kwargs

    for i, (part, reshape, heads) in enumerate(((q, qv, qt), (k, kv, kt), (v, vv, vt))):
        if (
            part.op != "call_function" or part.target is not operator.getitem
            or part.args != (split, i) or part.kwargs
            or not method(reshape, "view", part, b, t, h, 128) or not method(heads, "transpose", reshape, 1, 2)
        ):
            return False
    if (
        attn.op != "call_function" or attn.target is not torch.nn.functional.scaled_dot_product_attention
        or attn.kwargs != {"is_causal": True} or attn.args != (qt, kt, vt)
        or not method(trans, "transpose", attn, 1, 2) or not method(contiguous, "contiguous", trans)
        or not method(view, "view", contiguous, b, t, h * 128)
    ):
        return False
    with graph.inserting_before(last):
        out = graph.call_function(_projected_attention, (x, wq, last.args[1], b, t, h))
    last.replace_all_uses_with(out)
    for node in reversed(nodes):
        graph.erase_node(node)
    return True


def _fuse_sublayer(gm, example_inputs):
    """Dispatch packed attention and fuse single-use ReLU -> square -> autocast linear."""
    graph = gm.graph
    changed = _fuse_projected_attention(graph)
    for node in list(graph.nodes):
        if (
            node.op == "call_method" and node.target == "chunk" and len(node.args) == 2
            and node.args[1] == 3 and node.kwargs == {"dim": -1}
        ):
            node.op = "call_function"
            node.target = _chain_chunk
            changed = True
            continue
        if (
            node.op == "call_function" and node.target is torch.nn.functional.scaled_dot_product_attention
            and len(node.args) == 3 and node.kwargs == {"is_causal": True}
        ):
            node.target = _chain_attention
            changed = True
            continue
        linear = node
        if (
            linear.op != "call_function" or linear.target is not torch.nn.functional.linear
            or len(linear.args) not in (2, 3) or linear.kwargs
            or (len(linear.args) == 3 and linear.args[2] is not None)
        ):
            continue
        square, weight = linear.args[:2]
        if (
            not isinstance(square, torch.fx.Node) or square.op != "call_method" or square.target != "square"
            or square.kwargs or len(square.args) != 1 or square.next is not linear or len(square.users) != 1
            or not isinstance(weight, torch.fx.Node) or weight.op != "placeholder"
        ):
            continue
        relu = square.args[0]
        if (
            not isinstance(relu, torch.fx.Node) or relu.op != "call_function"
            or relu.target is not torch.nn.functional.relu or len(relu.args) != 1
            or relu.kwargs or relu.next is not square or len(relu.users) != 1
        ):
            continue
        # Saving the pre-activation is safe when it is a fresh intermediate
        # with no other users, even if the caller mutates its own inputs later.
        up = relu.args[0]
        if (
            not isinstance(up, torch.fx.Node) or up.op != "call_function"
            or up.target is not torch.nn.functional.linear or len(up.users) != 1
        ):
            continue
        fuse_up = (
            up.next is relu and not up.kwargs and len(up.args) in (2, 3)
            and (len(up.args) == 2 or up.args[2] is None)
            and isinstance(up.args[1], torch.fx.Node) and up.args[1].op == "placeholder"
        )
        with graph.inserting_before(linear):
            if fuse_up:
                projected = graph.call_function(_square_mlp, (*up.args[:2], weight))
            else:
                projected = graph.call_function(_square_linear, (up, weight))
        linear.replace_all_uses_with(projected)
        graph.erase_node(linear)
        graph.erase_node(square)
        graph.erase_node(relu)
        if fuse_up:
            graph.erase_node(up)
        changed = True
    for node in list(graph.nodes):
        if (
            node.op != "call_function" or node.target not in (torch.nn.functional.linear, _square_linear)
            or len(node.args) not in (2, 3) or node.kwargs
            or (len(node.args) == 3 and node.args[2] is not None)
        ):
            continue
        x, weight = node.args[:2]
        if isinstance(weight, torch.fx.Node) and weight.op == "placeholder" and isinstance(x, torch.fx.Node):
            with graph.inserting_before(node):
                cast = graph.call_function(_linear_weight, (x, weight))
            node.update_arg(1, cast)
            changed = True
    if changed:
        gm.recompile()
    return gm.forward


class _SublayerCall(torch.nn.Module):
    """A stable compile site per position, with no weights or activations."""

    def forward(self, fn, nh):
        # Specialize per module so each position has its own shape budget.
        # Dynamo still guards the actual callable and its parameters.
        id(self)
        return fn(nh)


@lru_cache(maxsize=128)
def _compiled_sublayer(position):
    try:
        return torch.compile(_SublayerCall(), backend=_fuse_sublayer, fullgraph=True, dynamic=False,
                             isolate_recompiles=True)
    except TypeError as error:
        if 'isolate_recompiles' not in str(error):
            raise
    return torch.compile(_SublayerCall(), backend=_fuse_sublayer, fullgraph=True, dynamic=False)


def run_corrected_sublayer(fn, state, index, outputs, position, weight_cache):
    """Offer a single correction to the projection that consumes it."""
    token = _pending_corr.set([])
    try:
        nh = simplehc_corr_norm_fast(state, index, outputs)
        return run_linear_sublayer(fn, nh, position, weight_cache)
    finally:
        _pending_corr.reset(token)


def run_linear_sublayer(fn, nh, position, weight_cache=None, first_hub=None):
    # Trace on first use so checkpoint recomputation saves the same tensors.
    # Dynamic or untraceable sublayers retain the eager implementation.
    if not torch.cuda.is_current_stream_capturing():
        token = _weight_cache.set(weight_cache)
        pending = (nh, first_hub) if first_hub is not None and first_hub.prefix is not None else None
        boundary_token = _pending_boundary.set(pending)
        try:
            return _compiled_sublayer(position)(fn, nh)
        except (torch._dynamo.exc.Unsupported, torch._dynamo.exc.FailOnRecompileLimitHit):
            pass
        finally:
            _pending_boundary.reset(boundary_token)
            _weight_cache.reset(token)
    return fn(nh)


@triton.jit
def _simplehc_gating_fwd_kernel(
    RAW, RSTD, ALPHA, BIAS, PRE, POST, DOTS,
    M, N: tl.constexpr, K_GRP: tl.constexpr, K_P2: tl.constexpr, ROWS: tl.constexpr,
):
    """Fused SimpleHC gating: pre = sigmoid(...), post = 2*sigmoid(...), dots = pre @ post^T."""
    KN: tl.constexpr = K_GRP * N
    C: tl.constexpr = 2 * KN
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    r = tl.full((ROWS,), 1., tl.float32) if RSTD is None else tl.load(RSTD + rows, mask=live, other=0.0)

    kn = tl.arange(0, K_P2 * N)
    kn_live = kn < KN
    mask_kn = live[:, None] & kn_live[None, :]
    raw_pre = tl.load(RAW + rows[:, None] * C + kn[None, :], mask=mask_kn, other=0.0).to(tl.float32) * r[:, None]
    raw_post = tl.load(RAW + rows[:, None] * C + (KN + kn)[None, :], mask=mask_kn, other=0.0).to(tl.float32) * r[:, None]

    k_idx = kn // N
    a_pre = tl.load(ALPHA + k_idx, mask=kn_live, other=0.0).to(tl.float32)
    a_post = tl.load(ALPHA + K_GRP + k_idx, mask=kn_live, other=0.0).to(tl.float32)
    b_pre = tl.load(BIAS + kn, mask=kn_live, other=0.0).to(tl.float32)
    b_post = tl.load(BIAS + KN + kn, mask=kn_live, other=0.0).to(tl.float32)

    pre = tl.where(mask_kn, tl.sigmoid(raw_pre * a_pre[None, :] + b_pre[None, :]), 0.0)
    post = tl.where(mask_kn, 2.0 * tl.sigmoid(raw_post * a_post[None, :] + b_post[None, :]), 0.0)

    tl.store(PRE + rows[:, None] * KN + kn[None, :], pre, mask=mask_kn)
    tl.store(POST + rows[:, None] * KN + kn[None, :], post, mask=mask_kn)

    # dots[a, b] = sum_n pre[a, n] * post[b, n] in registers (handles K_GRP=1,2,3,4!)
    pre_3d = tl.reshape(pre, (ROWS, K_P2, N))
    post_3d = tl.reshape(post, (ROWS, K_P2, N))
    dots_3d = tl.sum(pre_3d[:, :, None, :] * post_3d[:, None, :, :], axis=3)
    kk = tl.arange(0, K_P2 * K_P2)
    a_kk = kk // K_P2
    b_kk = kk % K_P2
    kk_live = (a_kk < K_GRP) & (b_kk < K_GRP)
    out_kk = a_kk * K_GRP + b_kk
    tl.store(
        DOTS + rows[:, None] * (K_GRP * K_GRP) + out_kk[None, :],
        tl.reshape(dots_3d, (ROWS, K_P2 * K_P2)),
        mask=live[:, None] & kk_live[None, :],
    )


@triton.jit
def _simplehc_read_base_norm0_fwd_kernel(
    STREAMS, PRE, NH0, RSTD0, B1, B2, B3,
    M, EPS, N: tl.constexpr, K_GRP: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr, REVERSE: tl.constexpr = False,
):
    """Single-pass read of streams: computes RMSNorm(base_0) and raw base_1..base_{K-1}."""
    if REVERSE:
        # The boundary just wrote the last rows. Consume those first, then
        # finish at the start of NH0 where the next projection begins.
        tl.static_assert(ROWS == 1)
        rows = tl.num_programs(0) - 1 - tl.program_id(0) + tl.arange(0, ROWS)
        live = tl.full((ROWS,), 1, tl.int1)
    else:
        rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        live = rows < M
    cols = tl.arange(0, BD)
    mask = live[:, None] & (cols < D)[None, :]

    # Load pre weights for a=0..K_GRP-1
    b0 = tl.zeros((ROWS, BD), dtype=tl.float32)
    if K_GRP >= 2:
        b1 = tl.zeros((ROWS, BD), dtype=tl.float32)
    if K_GRP >= 3:
        b2 = tl.zeros((ROWS, BD), dtype=tl.float32)
    if K_GRP >= 4:
        b3 = tl.zeros((ROWS, BD), dtype=tl.float32)

    for j in tl.static_range(N):
        sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        p0 = tl.load(PRE + rows * (K_GRP * N) + 0 * N + j, mask=live, other=0.0)[:, None]
        b0 += p0 * sj
        if K_GRP >= 2:
            p1 = tl.load(PRE + rows * (K_GRP * N) + 1 * N + j, mask=live, other=0.0)[:, None]
            b1 += p1 * sj
        if K_GRP >= 3:
            p2 = tl.load(PRE + rows * (K_GRP * N) + 2 * N + j, mask=live, other=0.0)[:, None]
            b2 += p2 * sj
        if K_GRP >= 4:
            p3 = tl.load(PRE + rows * (K_GRP * N) + 3 * N + j, mask=live, other=0.0)[:, None]
            b3 += p3 * sj

    # RMSNorm(b0) in registers (zero unnormalized base_0 HBM!)
    b0_bf = b0.to(tl.bfloat16).to(tl.float32)
    ssq = tl.sum(b0_bf * b0_bf, axis=1)
    rstd0 = tl.rsqrt(ssq * (1.0 / D) + EPS)
    nh0 = (b0_bf * rstd0[:, None]).to(tl.bfloat16)
    # The other bases are consumed only after this sublayer has finished.
    tl.store(NH0 + rows[:, None] * D + cols[None, :], nh0, mask=mask,
             eviction_policy="evict_last" if REVERSE else "")
    tl.store(RSTD0 + rows, rstd0, mask=live)

    if K_GRP >= 2:
        tl.store(B1 + rows[:, None] * D + cols[None, :], b1.to(tl.bfloat16), mask=mask)
    if K_GRP >= 3:
        tl.store(B2 + rows[:, None] * D + cols[None, :], b2.to(tl.bfloat16), mask=mask)
    if K_GRP >= 4:
        tl.store(B3 + rows[:, None] * D + cols[None, :], b3.to(tl.bfloat16), mask=mask)




@triton.jit
def _simplehc_read_base_norm0_bcast_fwd_kernel(
    X, PRE, NH0, RSTD0, B1, B2, B3,
    M, EPS, N: tl.constexpr, K_GRP: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr, DEFER_BASES: tl.constexpr,
):
    """Group-0 broadcast read_base_norm0: reads X (50MB) instead of streams (201MB)."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M
    cols = tl.arange(0, BD)
    mask = live[:, None] & (cols < D)[None, :]

    x = tl.load(X + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    p0 = tl.zeros((ROWS,), dtype=tl.float32)
    for j in tl.static_range(N):
        p0 += tl.load(PRE + rows * (K_GRP * N) + 0 * N + j, mask=live, other=0.0)
    b0_bf = (p0[:, None] * x).to(tl.bfloat16).to(tl.float32)
    ssq = tl.sum(b0_bf * b0_bf, axis=1)
    rstd0 = tl.rsqrt(ssq * (1.0 / D) + EPS)
    tl.store(NH0 + rows[:, None] * D + cols[None, :], (b0_bf * rstd0[:, None]).to(tl.bfloat16), mask=mask)
    tl.store(RSTD0 + rows, rstd0, mask=live)

    if DEFER_BASES:
        return

    if K_GRP >= 2:
        p1 = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p1 += tl.load(PRE + rows * (K_GRP * N) + 1 * N + j, mask=live, other=0.0)
        tl.store(B1 + rows[:, None] * D + cols[None, :], (p1[:, None] * x).to(tl.bfloat16), mask=mask)
    if K_GRP >= 3:
        p2 = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p2 += tl.load(PRE + rows * (K_GRP * N) + 2 * N + j, mask=live, other=0.0)
        tl.store(B2 + rows[:, None] * D + cols[None, :], (p2[:, None] * x).to(tl.bfloat16), mask=mask)
    if K_GRP >= 4:
        p3 = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p3 += tl.load(PRE + rows * (K_GRP * N) + 3 * N + j, mask=live, other=0.0)
        tl.store(B3 + rows[:, None] * D + cols[None, :], (p3[:, None] * x).to(tl.bfloat16), mask=mask)


@triton.jit
def _simplehc_group_write_bcast_fwd_kernel(
    X, POST, O0, O1, O2, O3, Y,
    M, N: tl.constexpr, K_GRP: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Group-0 broadcast group_write_fwd: reads X (50MB) ONCE instead of streams (201MB)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]

    x = tl.load(X + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    if K_GRP >= 2:
        o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    if K_GRP >= 3:
        o2 = tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    if K_GRP >= 4:
        o3 = tl.load(O3 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    for j in tl.static_range(N):
        acc = x + tl.load(POST + rows * (K_GRP * N) + 0 * N + j, mask=live, other=0.0)[:, None] * o0
        if K_GRP >= 2:
            acc += tl.load(POST + rows * (K_GRP * N) + 1 * N + j, mask=live, other=0.0)[:, None] * o1
        if K_GRP >= 3:
            acc += tl.load(POST + rows * (K_GRP * N) + 2 * N + j, mask=live, other=0.0)[:, None] * o2
        if K_GRP >= 4:
            acc += tl.load(POST + rows * (K_GRP * N) + 3 * N + j, mask=live, other=0.0)[:, None] * o3
        tl.store(Y + (rows[:, None] * N + j) * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _simplehc_bwd_k1_bcast_kernel(
    X, G_STREAMS, GN0, NH0, RSTD0, DB1, DB2, DB3, O0, O1, O2, PRE, DX, DPRE, DDOTS,
    M, N: tl.constexpr, K_GRP: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr, COMPUTE_DDOTS: tl.constexpr = False,
    GS_BCAST: tl.constexpr = False,
):
    """Group-0 broadcast K1: reads X (50MB), writes DX (50MB) directly (eliminates 201MB d_streams + reduce_kernel!)."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    dot_gn = tl.zeros((ROWS,), dtype=tl.float32)
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        gn = tl.load(GN0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        nh = tl.load(NH0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        dot_gn += tl.sum(gn * nh, axis=1)
    dot_gn = (dot_gn * (1.0 / D))[:, None]
    rstd0 = tl.load(RSTD0 + rows, mask=live, other=0.0)[:, None]

    p0_sum = tl.zeros((ROWS,), dtype=tl.float32)
    for j in tl.static_range(N):
        p0_sum += tl.load(PRE + rows * (K_GRP * N) + 0 * N + j, mask=live, other=0.0)
    dp0 = tl.zeros((ROWS,), dtype=tl.float32)
    if K_GRP >= 2:
        p1_sum = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p1_sum += tl.load(PRE + rows * (K_GRP * N) + 1 * N + j, mask=live, other=0.0)
        dp1 = tl.zeros((ROWS,), dtype=tl.float32)
    if K_GRP >= 3:
        p2_sum = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p2_sum += tl.load(PRE + rows * (K_GRP * N) + 2 * N + j, mask=live, other=0.0)
        dp2 = tl.zeros((ROWS,), dtype=tl.float32)
    if K_GRP >= 4:
        p3_sum = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p3_sum += tl.load(PRE + rows * (K_GRP * N) + 3 * N + j, mask=live, other=0.0)
        dp3 = tl.zeros((ROWS,), dtype=tl.float32)

    if COMPUTE_DDOTS and K_GRP == 4:
        dd10 = tl.zeros((ROWS,), dtype=tl.float32)
        dd20 = tl.zeros((ROWS,), dtype=tl.float32); dd21 = tl.zeros((ROWS,), dtype=tl.float32)
        dd30 = tl.zeros((ROWS,), dtype=tl.float32); dd31 = tl.zeros((ROWS,), dtype=tl.float32); dd32 = tl.zeros((ROWS,), dtype=tl.float32)
    elif COMPUTE_DDOTS and K_GRP == 2:
        dd10 = tl.zeros((ROWS,), dtype=tl.float32)

    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        x = tl.load(X + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        gn = tl.load(GN0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        nh = tl.load(NH0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        gh0 = rstd0 * (gn - nh * dot_gn)

        dx = tl.zeros((ROWS, BD), dtype=tl.float32)
        for j in tl.static_range(N):
            row = rows if GS_BCAST else rows * N + j
            dx += tl.load(G_STREAMS + row[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

        dp0 += tl.sum(gh0 * x, axis=1)
        dx += p0_sum[:, None] * gh0
        if K_GRP >= 2:
            db1 = tl.load(DB1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dp1 += tl.sum(db1 * x, axis=1)
            dx += p1_sum[:, None] * db1
        if K_GRP >= 3:
            db2 = tl.load(DB2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dp2 += tl.sum(db2 * x, axis=1)
            dx += p2_sum[:, None] * db2
        if K_GRP >= 4:
            db3 = tl.load(DB3 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dp3 += tl.sum(db3 * x, axis=1)
            dx += p3_sum[:, None] * db3

        if COMPUTE_DDOTS and K_GRP == 4:
            o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dd10 += tl.sum(db1 * o0, axis=1); dd20 += tl.sum(db2 * o0, axis=1); dd30 += tl.sum(db3 * o0, axis=1)
            o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dd21 += tl.sum(db2 * o1, axis=1); dd31 += tl.sum(db3 * o1, axis=1)
            o2 = tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dd32 += tl.sum(db3 * o2, axis=1)
        elif COMPUTE_DDOTS and K_GRP == 2:
            o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dd10 += tl.sum(db1 * o0, axis=1)

        tl.store(DX + rows[:, None] * D + cols[None, :], dx.to(tl.bfloat16), mask=mask)

    if COMPUTE_DDOTS and K_GRP == 4:
        tl.store(DDOTS + rows * 16 + 4, dd10, mask=live)
        tl.store(DDOTS + rows * 16 + 8, dd20, mask=live); tl.store(DDOTS + rows * 16 + 9, dd21, mask=live)
        tl.store(DDOTS + rows * 16 + 12, dd30, mask=live); tl.store(DDOTS + rows * 16 + 13, dd31, mask=live); tl.store(DDOTS + rows * 16 + 14, dd32, mask=live)
    elif COMPUTE_DDOTS and K_GRP == 2:
        tl.store(DDOTS + rows * 4 + 2, dd10, mask=live)

    for j in tl.static_range(N):
        tl.store(DPRE + rows * (K_GRP * N) + 0 * N + j, dp0, mask=live)
        if K_GRP >= 2:
            tl.store(DPRE + rows * (K_GRP * N) + 1 * N + j, dp1, mask=live)
        if K_GRP >= 3:
            tl.store(DPRE + rows * (K_GRP * N) + 2 * N + j, dp2, mask=live)
        if K_GRP >= 4:
            tl.store(DPRE + rows * (K_GRP * N) + 3 * N + j, dp3, mask=live)


@triton.jit
def _correct_base(h, dot, out, NATIVE: tl.constexpr):
    if NATIVE:
        # Match the BF16 correction multiply and residual addition in Eq. 4.
        term = (dot.to(tl.bfloat16).to(tl.float32) * out).to(tl.bfloat16)
        return (h + term.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    else:
        return h + dot * out


@triton.jit
def _simplehc_corr_norm_fwd_kernel(
    BASE, DOTS, O0, O1, O2, NH, RSTD, BCAST_PRE,
    M, EPS, K_GRP: tl.constexpr, A_IDX: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr, REVERSE: tl.constexpr = False, SAVED=None,
):
    """Fused Eq. 4 scalar correction + RMSNorm for sublayer A_IDX (1, 2, or 3)."""
    if REVERSE:
        # Start with the newest rows of the preceding output, then finish
        # at the first rows the following projection will consume.
        tl.static_assert(ROWS == 1)
        rows = tl.num_programs(0) - 1 - tl.program_id(0) + tl.arange(0, ROWS)
        live = tl.full((ROWS,), 1, tl.int1)
    else:
        pid_m = tl.program_id(0).to(tl.int64)
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        live = rows < M
    cols = tl.arange(0, BD)
    mask = live[:, None] & (cols < D)[None, :]

    h = tl.load(BASE + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    if BCAST_PRE is not None:
        # Broadcast bases are scaled copies of the same input. Match
        # prepare's FP32 sum and the BF16 store before adding corrections.
        scale = tl.zeros((ROWS,), tl.float32)
        for j in tl.static_range(4):
            scale += tl.load(BCAST_PRE + (rows * K_GRP + A_IDX) * 4 + j, live, 0.)
        h = (scale[:, None] * h).to(tl.bfloat16).to(tl.float32)
    if A_IDX >= 1:
        d0 = tl.load(DOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 0, mask=live, other=0.0)[:, None]
        o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        h = _correct_base(h, d0, o0, SAVED is not None)
    if A_IDX >= 2:
        d1 = tl.load(DOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 1, mask=live, other=0.0)[:, None]
        o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        h = _correct_base(h, d1, o1, SAVED is not None)
    if A_IDX >= 3:
        d2 = tl.load(DOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 2, mask=live, other=0.0)[:, None]
        o2 = tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        h = _correct_base(h, d2, o2, SAVED is not None)

    h_bf = h.to(tl.bfloat16).to(tl.float32)
    if SAVED is not None:
        tl.store(SAVED + rows[:, None] * D + cols[None, :], h_bf.to(tl.bfloat16), mask=mask)
    ssq = tl.sum(h_bf * h_bf, axis=1)
    rstd = tl.rsqrt(ssq * (1.0 / D) + EPS)
    nh = (h_bf * rstd[:, None]).to(tl.bfloat16)
    tl.store(NH + rows[:, None] * D + cols[None, :], nh, mask=mask)
    tl.store(RSTD + rows, rstd, mask=live)


@triton.jit
def _correction_grad(dot, gh, NATIVE: tl.constexpr):
    if NATIVE:
        dot = dot.to(tl.bfloat16).to(tl.float32)
    return (dot * gh).to(tl.bfloat16)


@triton.jit
def _correction_dot(gh, out, NATIVE: tl.constexpr):
    if NATIVE:
        prod = (gh * out).to(tl.bfloat16).to(tl.float32)
        return tl.sum(prod, axis=1).to(tl.bfloat16).to(tl.float32)
    else:
        return tl.sum(gh * out, axis=1)


@triton.jit
def _simplehc_corr_norm_bwd_kernel(
    GNORM, NH, RSTD, DOTS, O0, O1, O2,
    DBASE, DO0, DO1, DO2, DDOTS,
    M, K_GRP: tl.constexpr, A_IDX: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr, NATIVE: tl.constexpr = False,
):
    """Fused backward for Eq. 4 correction + RMSNorm."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M
    cols = tl.arange(0, BD)
    mask = live[:, None] & (cols < D)[None, :]

    gn = tl.load(GNORM + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    nh = tl.load(NH + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    rstd = tl.load(RSTD + rows, mask=live, other=0.0)[:, None]
    if NATIVE:
        nh = nh * rstd
    dot_gn = (tl.sum(gn * nh, axis=1) * (1.0 / D))[:, None]
    gh = rstd * (gn - nh * dot_gn)
    if NATIVE:
        gh = gh.to(tl.bfloat16).to(tl.float32)

    tl.store(DBASE + rows[:, None] * D + cols[None, :], gh.to(tl.bfloat16), mask=mask)

    if A_IDX >= 1:
        d0 = tl.load(DOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 0, mask=live, other=0.0)[:, None]
        o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        tl.store(DO0 + rows[:, None] * D + cols[None, :], _correction_grad(d0, gh, NATIVE), mask=mask)
        tl.store(DDOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 0, _correction_dot(gh, o0, NATIVE), mask=live)
    if A_IDX >= 2:
        d1 = tl.load(DOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 1, mask=live, other=0.0)[:, None]
        o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        tl.store(DO1 + rows[:, None] * D + cols[None, :], _correction_grad(d1, gh, NATIVE), mask=mask)
        tl.store(DDOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 1, _correction_dot(gh, o1, NATIVE), mask=live)
    if A_IDX >= 3:
        d2 = tl.load(DOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 2, mask=live, other=0.0)[:, None]
        o2 = tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        tl.store(DO2 + rows[:, None] * D + cols[None, :], _correction_grad(d2, gh, NATIVE), mask=mask)
        tl.store(DDOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 2, _correction_dot(gh, o2, NATIVE), mask=live)


@triton.jit
def _simplehc_corr_norm_bwd_db_only_kernel(
    GNORM, NH, RSTD, O0, O1, O2, DBASE, DDOTS,
    M, K_GRP: tl.constexpr, A_IDX: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr, COMPUTE_DDOTS: tl.constexpr,
):
    """Deferred-do CorrNorm backward: computes d_base (and optionally d_dots) without allocating per-edge d_out."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M
    cols = tl.arange(0, BD)
    mask = live[:, None] & (cols < D)[None, :]

    gn = tl.load(GNORM + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    nh = tl.load(NH + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    rstd = tl.load(RSTD + rows, mask=live, other=0.0)[:, None]
    dot_gn = (tl.sum(gn * nh, axis=1) * (1.0 / D))[:, None]
    gh = rstd * (gn - nh * dot_gn)
    tl.store(DBASE + rows[:, None] * D + cols[None, :], gh.to(tl.bfloat16), mask=mask)

    if COMPUTE_DDOTS:
        if A_IDX >= 1:
            o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            tl.store(DDOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 0, tl.sum(gh * o0, axis=1), mask=live)
        if A_IDX >= 2:
            o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            tl.store(DDOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 1, tl.sum(gh * o1, axis=1), mask=live)
        if A_IDX >= 3:
            o2 = tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            tl.store(DDOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 2, tl.sum(gh * o2, axis=1), mask=live)


@triton.jit
def _simplehc_corr_norm_bwd_fused_do_kernel(
    GNORM, NH, RSTD, DOTS, O0, O1, O2,
    DBASE, DO_PREV, DB_NEXT1, DB_NEXT2, DDOTS,
    M, K_GRP: tl.constexpr, A_IDX: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr, COMPUTE_DDOTS: tl.constexpr,
):
    """Fused linear-chain CorrNorm backward: computes d_base and updates do_{a-1} in-place in 1 pass."""
    # Start at the tail of the preceding input-gradient GEMM.
    pid_m = (tl.num_programs(0) - 1 - tl.program_id(0)).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M
    cols = tl.arange(0, BD)
    mask = live[:, None] & (cols < D)[None, :]

    gn = tl.load(GNORM + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    nh = tl.load(NH + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    rstd = tl.load(RSTD + rows, mask=live, other=0.0)[:, None]
    dot_gn = (tl.sum(gn * nh, axis=1) * (1.0 / D))[:, None]
    gh = rstd * (gn - nh * dot_gn)
    tl.store(DBASE + rows[:, None] * D + cols[None, :], gh.to(tl.bfloat16), mask=mask)

    if COMPUTE_DDOTS:
        if A_IDX >= 1:
            o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            tl.store(DDOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 0, tl.sum(gh * o0, axis=1), mask=live)
        if A_IDX >= 2:
            o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            tl.store(DDOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 1, tl.sum(gh * o1, axis=1), mask=live)
        if A_IDX >= 3:
            o2 = tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            tl.store(DDOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + 2, tl.sum(gh * o2, axis=1), mask=live)

    PREV: tl.constexpr = A_IDX - 1
    do_cur = tl.load(DO_PREV + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    d_self = tl.load(DOTS + rows * (K_GRP * K_GRP) + A_IDX * K_GRP + PREV, mask=live, other=0.0)[:, None]
    do_cur += d_self * gh
    if A_IDX + 1 < K_GRP:
        d_n1 = tl.load(DOTS + rows * (K_GRP * K_GRP) + (A_IDX + 1) * K_GRP + PREV, mask=live, other=0.0)[:, None]
        db_n1 = tl.load(DB_NEXT1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        do_cur += d_n1 * db_n1
    if A_IDX + 2 < K_GRP:
        d_n2 = tl.load(DOTS + rows * (K_GRP * K_GRP) + (A_IDX + 2) * K_GRP + PREV, mask=live, other=0.0)[:, None]
        db_n2 = tl.load(DB_NEXT2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        do_cur += d_n2 * db_n2
    tl.store(DO_PREV + rows[:, None] * D + cols[None, :], do_cur.to(tl.bfloat16), mask=mask)


@triton.jit
def _simplehc_add_deferred_do_kernel(
    GRAD, OUT, DOTS, DB0, DB1, DB2,
    M, D: tl.constexpr, K_GRP: tl.constexpr, J_IDX: tl.constexpr,
    N_TERMS: tl.constexpr, A0: tl.constexpr, A1: tl.constexpr, A2: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Single-pass fused hook kernel: OUT = GRAD + sum_{k=0..N_TERMS-1} dots[A_k, J_IDX] * DB_k."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]

    acc = tl.load(GRAD + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if N_TERMS >= 1:
        c0 = tl.load(DOTS + rows * (K_GRP * K_GRP) + A0 * K_GRP + J_IDX, mask=live, other=0.0)[:, None]
        b0 = tl.load(DB0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        acc += c0 * b0
    if N_TERMS >= 2:
        c1 = tl.load(DOTS + rows * (K_GRP * K_GRP) + A1 * K_GRP + J_IDX, mask=live, other=0.0)[:, None]
        b1 = tl.load(DB1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        acc += c1 * b1
    if N_TERMS >= 3:
        c2 = tl.load(DOTS + rows * (K_GRP * K_GRP) + A2 * K_GRP + J_IDX, mask=live, other=0.0)[:, None]
        b2 = tl.load(DB2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        acc += c2 * b2
    tl.store(OUT + rows[:, None] * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _simplehc_group_write_fwd_kernel(
    STREAMS, POST, O0, O1, O2, O3, Y,
    M, N: tl.constexpr, K_GRP: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fused Eq. 5 group write-back: Y[m, n, d] = streams[m, n, d] + sum_k post[m, k, n] * o_k[m, d]."""
    # In a pair, read the most recently produced rows first. Streaming
    # stores leave more of the sublayer outputs resident for backward.
    pair: tl.constexpr = (N == 4 and K_GRP == 2) and BD >= D
    pid = tl.num_programs(0) - 1 - tl.program_id(0) if pair else tl.program_id(0)
    pid_m = pid.to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]

    o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if K_GRP >= 2:
        o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if K_GRP >= 3:
        o2 = tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if K_GRP >= 4:
        o3 = tl.load(O3 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    for j in tl.static_range(N):
        acc = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if POST.dtype.element_ty == tl.bfloat16:
            # Add the residual after the compact BF16 contraction.
            residual = acc
            acc = tl.zeros((ROWS, BD), tl.float32)
        p0 = tl.load(POST + rows * (K_GRP * N) + 0 * N + j, mask=live, other=0.0)[:, None]
        acc += p0 * o0
        if K_GRP >= 2:
            p1 = tl.load(POST + rows * (K_GRP * N) + 1 * N + j, mask=live, other=0.0)[:, None]
            acc += p1 * o1
        if K_GRP >= 3:
            p2 = tl.load(POST + rows * (K_GRP * N) + 2 * N + j, mask=live, other=0.0)[:, None]
            acc += p2 * o2
        if K_GRP >= 4:
            p3 = tl.load(POST + rows * (K_GRP * N) + 3 * N + j, mask=live, other=0.0)[:, None]
            acc += p3 * o3
        if POST.dtype.element_ty == tl.bfloat16:
            acc = residual + acc.to(tl.bfloat16).to(tl.float32)
        tl.store(
            Y + (rows[:, None] * N + j) * D + cols[None, :], acc.to(tl.bfloat16),
            mask=mask, eviction_policy="evict_first" if pair else "",
        )


@triton.jit
def _simplehc_write_do_kernel(G, POST, DO0, DO1, DO2, DO3, D: tl.constexpr, BS: tl.constexpr):
    """Propagate the write to sublayer outputs. K1 handles the post gradient."""
    # The projection VJP finishes at row zero. Read whole rows in
    # that order while their stream gradients are still in L2.
    tiles: tl.constexpr = D // BS
    pid = tl.program_id(0)
    row = pid // tiles
    cols = pid % tiles * BS + tl.arange(0, BS)
    g0 = tl.load(G + (row * 4) * D + cols).to(tl.float32)
    g1 = tl.load(G + (row * 4 + 1) * D + cols).to(tl.float32)
    g2 = tl.load(G + (row * 4 + 2) * D + cols).to(tl.float32)
    g3 = tl.load(G + (row * 4 + 3) * D + cols).to(tl.float32)
    out = (DO0, DO1, DO2, DO3)
    for j in tl.static_range(4):
        pos = row * 16 + j * 4
        # Match the FP32 multiply-add order of the vectorized group
        # write backward, including the two halves of each BF16 pair.
        p0 = tl.load(POST + pos)
        p1 = tl.load(POST + pos + 1)
        acc = tl.fma(g0, p0, g1 * p1)
        if j != 0:
            acc = tl.where(cols % 2 == 0, tl.fma(g1, p1, g0 * p0), acc)
        acc += g2 * tl.load(POST + pos + 2)
        acc += g3 * tl.load(POST + pos + 3)
        tl.store(out[j] + row * D + cols, acc.to(tl.bfloat16))


@triton.jit
def _k1_load_halves(ptr, REUSE: tl.constexpr = False):
    # Load eight BF16 elements per lane together. Delay FP32 widening
    # until each group of four elements is consumed.
    # K3 reuses the input streams in reverse order. Let their most
    # recent rows stay in cache while streaming the other operands.
    if REUSE:
        row = tl.load(ptr)
    else:
        row = tl.load(ptr, eviction_policy="evict_first")
    return tl.split(tl.permute(tl.reshape(row, (32, 2, 4)), (0, 2, 1)))


@triton.jit
def _k1_lane_dot(total, x, y, HALF: tl.constexpr):
    # Match the eight-element lane reduction. Continue from the first
    # half's result in order before accumulating into the row sum.
    if HALF == 0:
        return tl.sum(x * y, axis=1)
    else:
        xe, xo = tl.split(tl.reshape(x, (32, 2, 2)))
        ye, yo = tl.split(tl.reshape(y, (32, 2, 2)))
        x0, x2 = tl.split(xe)
        x1, x3 = tl.split(xo)
        y0, y2 = tl.split(ye)
        y1, y3 = tl.split(yo)
        total += x0 * y0
        total += x1 * y1
        total += x2 * y2
        return total + x3 * y3


@triton.jit
def _simplehc_paired_k1_kernel(
    STREAMS, GS, GN0, NH0, RSTD0, DB1, DB2, DB3, O0, O1, O2, PRE, DS, DPRE, DDOTS, O3, DPOST,
    D: tl.constexpr, BD: tl.constexpr, V: tl.constexpr, offset=0,
):
    """Use the same GS and O vectors for the post, base and dot gradients."""
    row = tl.program_id(0) + offset
    start = row * D
    # Keep the original K1 reduction order. Two half warps reduce
    # 128 columns each, with eight contiguous values per lane. Gather
    # both half sums in order without a shared-memory layout conversion.
    tl.static_assert(BD == 256 and V == 8)
    dot_gn = tl.full((32,), 0., tl.float32)
    for i in range(0, D, 256):
        idx = start + i + tl.arange(0, 256)
        gn = tl.load(GN0 + idx, eviction_policy="evict_last").to(tl.float32)
        nh = tl.load(NH0 + idx, eviction_policy="evict_last").to(tl.float32)
        part = tl.sum(tl.reshape(gn * nh, (32, 8)), 1)
        for shift in tl.static_range(4):
            part += tl.gather(part, tl.arange(0, 32) ^ (8 >> shift), 0)
        first = tl.gather(part, tl.full((32,), 0, tl.int32), 0)
        second = tl.gather(part, tl.full((32,), 16, tl.int32), 0)
        dot_gn = (dot_gn + first) + second
    dot_gn *= (1.0 / D)
    rstd0 = tl.load(RSTD0 + row)
    # Keep 38 FP32 sums per lane until the end of the row.
    # A warp can keep all 16 coefficients in a single register per
    # lane. Duplicate the row in the upper half and broadcast by index.
    packed = tl.load(PRE + row * 16 + (tl.arange(0, 32) % 16))
    acc = ()
    for k in tl.static_range(38):
        acc += (tl.full((32,), 0., tl.float32),)
    for i in range(0, D, BD):
        cols = i + tl.arange(0, BD)
        idx = start + cols
        outputs = (
            _k1_load_halves(O0 + idx), _k1_load_halves(O1 + idx),
            _k1_load_halves(O2 + idx), _k1_load_halves(O3 + idx),
        )
        bases = (_k1_load_halves(DB1 + idx), _k1_load_halves(DB2 + idx), _k1_load_halves(DB3 + idx))
        grads = _k1_load_halves(GN0 + idx)
        norms = _k1_load_halves(NH0 + idx)
        streams = ()
        upstream = ()
        for j in tl.static_range(4):
            streams += (_k1_load_halves(STREAMS + (4 * row + j) * D + cols, REUSE=True),)
        for j in tl.static_range(4):
            upstream += (_k1_load_halves(GS + (4 * row + j) * D + cols),)

        partial = ()
        for k in tl.static_range(38):
            partial += (tl.full((32,), 0., tl.float32),)
        for u in tl.static_range(2):
            gn = grads[u].to(tl.float32)
            nh = norms[u].to(tl.float32)
            h = (rstd0 * (gn - nh * dot_gn[:, None]),)
            for k in tl.static_range(3):
                h += (bases[k][u].to(tl.float32),)
            o = ()
            for k in tl.static_range(4):
                o += (outputs[k][u].to(tl.float32),)

            updated = ()
            ds_part = ()
            for j in tl.static_range(4):
                x = streams[j][u].to(tl.float32)
                g = upstream[j][u].to(tl.float32)
                ds = g
                for k in tl.static_range(4):
                    updated += (_k1_lane_dot(partial[j * 8 + k], h[k], x, u),)
                    p = tl.gather(packed, tl.full((32,), 4 * k + j, tl.int32), 0)
                    ds += p[:, None] * h[k]
                for k in tl.static_range(4):
                    updated += (_k1_lane_dot(partial[j * 8 + 4 + k], o[k], g, u),)
                ds_part += (ds.to(tl.bfloat16),)
            for k in tl.static_range(1, 4):
                for j in tl.static_range(k):
                    updated += (_k1_lane_dot(partial[32 + k * (k - 1) // 2 + j], h[k], o[j], u),)
            partial = updated
            if u == 0:
                first_ds = ds_part
            else:
                # Recombine the halves for a contiguous 16-byte store.
                for j in tl.static_range(4):
                    both = tl.permute(tl.join(first_ds[j], ds_part[j]), (0, 2, 1))
                    tl.store(DS + (4 * row + j) * D + cols, tl.reshape(both, (BD,)), cache_modifier=".cs")
        sums = ()
        for k in tl.static_range(38):
            sums += (acc[k] + partial[k],)
        acc = sums
    # Reduce and scatter the 32 gate gradients in five rounds. Match
    # the CUDA prefix's lane order for both halves and all four streams.
    lane = tl.arange(0, 32)
    gates = ()
    for i in tl.static_range(32):
        gates += (acc[(i % 4) * 8 + (i % 16) // 4 + (i // 16) * 4],)
    for stage in tl.static_range(5):
        upper = (lane & (16 >> stage)) != 0
        reduced = ()
        for i in tl.static_range(16 >> stage):
            lo = gates[i]
            hi = gates[i + (16 >> stage)]
            send = tl.where(upper, lo, hi)
            other = tl.gather(send, lane ^ (16 >> stage), 0)
            reduced += (tl.where(upper, hi, lo) + other,)
        gates = reduced
    pos = row * 16 + (lane % 16)
    tl.store(DPRE + pos, gates[0], lane < 16)
    tl.store(DPOST + pos, gates[0], lane >= 16)
    if DDOTS is not None:
        for k in tl.static_range(1, 4):
            for j in tl.static_range(k):
                tl.store(DDOTS + row * 16 + k * 4 + j, tl.sum(acc[32 + k * (k - 1) // 2 + j], 0))


@triton.jit
def _simplehc_group_write_bwd_kernel(
    G, POST, O0, O1, O2, O3, DO0, DO1, DO2, DO3, DPOST,
    M, N: tl.constexpr, K_GRP: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fused Eq. 5 group write backward: computes d_o_0..K-1 and d_post in 1 pass over G."""
    pid_m = tl.program_id(0).to(tl.int64)
    if (N == 4 and K_GRP == 2) and ROWS == 1:
        # Start with the rows kept hot by the reversed forward write.
        # Then walk backwards so the next sublayer sees recent gradients.
        count = tl.num_programs(0)
        pid_m = count // 8 - 1 - pid_m
        pid_m = tl.where(pid_m < 0, pid_m + count, pid_m)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    # Accumulate d_post[k, j] across D tiles
    if N == 4 and K_GRP == 4:
        po00 = tl.load(POST + rows * 16 + 0, mask=live, other=0.0)[:, None]
        po01 = tl.load(POST + rows * 16 + 1, mask=live, other=0.0)[:, None]
        po02 = tl.load(POST + rows * 16 + 2, mask=live, other=0.0)[:, None]
        po03 = tl.load(POST + rows * 16 + 3, mask=live, other=0.0)[:, None]
        po10 = tl.load(POST + rows * 16 + 4, mask=live, other=0.0)[:, None]
        po11 = tl.load(POST + rows * 16 + 5, mask=live, other=0.0)[:, None]
        po12 = tl.load(POST + rows * 16 + 6, mask=live, other=0.0)[:, None]
        po13 = tl.load(POST + rows * 16 + 7, mask=live, other=0.0)[:, None]
        po20 = tl.load(POST + rows * 16 + 8, mask=live, other=0.0)[:, None]
        po21 = tl.load(POST + rows * 16 + 9, mask=live, other=0.0)[:, None]
        po22 = tl.load(POST + rows * 16 + 10, mask=live, other=0.0)[:, None]
        po23 = tl.load(POST + rows * 16 + 11, mask=live, other=0.0)[:, None]
        po30 = tl.load(POST + rows * 16 + 12, mask=live, other=0.0)[:, None]
        po31 = tl.load(POST + rows * 16 + 13, mask=live, other=0.0)[:, None]
        po32 = tl.load(POST + rows * 16 + 14, mask=live, other=0.0)[:, None]
        po33 = tl.load(POST + rows * 16 + 15, mask=live, other=0.0)[:, None]

        dp00 = tl.zeros((ROWS,), dtype=tl.float32); dp01 = tl.zeros((ROWS,), dtype=tl.float32)
        dp02 = tl.zeros((ROWS,), dtype=tl.float32); dp03 = tl.zeros((ROWS,), dtype=tl.float32)
        dp10 = tl.zeros((ROWS,), dtype=tl.float32); dp11 = tl.zeros((ROWS,), dtype=tl.float32)
        dp12 = tl.zeros((ROWS,), dtype=tl.float32); dp13 = tl.zeros((ROWS,), dtype=tl.float32)
        dp20 = tl.zeros((ROWS,), dtype=tl.float32); dp21 = tl.zeros((ROWS,), dtype=tl.float32)
        dp22 = tl.zeros((ROWS,), dtype=tl.float32); dp23 = tl.zeros((ROWS,), dtype=tl.float32)
        dp30 = tl.zeros((ROWS,), dtype=tl.float32); dp31 = tl.zeros((ROWS,), dtype=tl.float32)
        dp32 = tl.zeros((ROWS,), dtype=tl.float32); dp33 = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            o2 = tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            o3 = tl.load(O3 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

            g0 = tl.load(G + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dp00 += tl.sum(g0 * o0, axis=1); dp10 += tl.sum(g0 * o1, axis=1)
            dp20 += tl.sum(g0 * o2, axis=1); dp30 += tl.sum(g0 * o3, axis=1)
            do0 = po00 * g0; do1 = po10 * g0; do2 = po20 * g0; do3 = po30 * g0

            g1 = tl.load(G + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dp01 += tl.sum(g1 * o0, axis=1); dp11 += tl.sum(g1 * o1, axis=1)
            dp21 += tl.sum(g1 * o2, axis=1); dp31 += tl.sum(g1 * o3, axis=1)
            do0 += po01 * g1; do1 += po11 * g1; do2 += po21 * g1; do3 += po31 * g1

            g2 = tl.load(G + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dp02 += tl.sum(g2 * o0, axis=1); dp12 += tl.sum(g2 * o1, axis=1)
            dp22 += tl.sum(g2 * o2, axis=1); dp32 += tl.sum(g2 * o3, axis=1)
            do0 += po02 * g2; do1 += po12 * g2; do2 += po22 * g2; do3 += po32 * g2

            g3 = tl.load(G + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dp03 += tl.sum(g3 * o0, axis=1); dp13 += tl.sum(g3 * o1, axis=1)
            dp23 += tl.sum(g3 * o2, axis=1); dp33 += tl.sum(g3 * o3, axis=1)
            do0 += po03 * g3; do1 += po13 * g3; do2 += po23 * g3; do3 += po33 * g3

            tl.store(DO0 + rows[:, None] * D + cols[None, :], do0.to(tl.bfloat16), mask=mask)
            tl.store(DO1 + rows[:, None] * D + cols[None, :], do1.to(tl.bfloat16), mask=mask)
            tl.store(DO2 + rows[:, None] * D + cols[None, :], do2.to(tl.bfloat16), mask=mask)
            tl.store(DO3 + rows[:, None] * D + cols[None, :], do3.to(tl.bfloat16), mask=mask)

        tl.store(DPOST + rows * 16 + 0, dp00, mask=live); tl.store(DPOST + rows * 16 + 1, dp01, mask=live)
        tl.store(DPOST + rows * 16 + 2, dp02, mask=live); tl.store(DPOST + rows * 16 + 3, dp03, mask=live)
        tl.store(DPOST + rows * 16 + 4, dp10, mask=live); tl.store(DPOST + rows * 16 + 5, dp11, mask=live)
        tl.store(DPOST + rows * 16 + 6, dp12, mask=live); tl.store(DPOST + rows * 16 + 7, dp13, mask=live)
        tl.store(DPOST + rows * 16 + 8, dp20, mask=live); tl.store(DPOST + rows * 16 + 9, dp21, mask=live)
        tl.store(DPOST + rows * 16 + 10, dp22, mask=live); tl.store(DPOST + rows * 16 + 11, dp23, mask=live)
        tl.store(DPOST + rows * 16 + 12, dp30, mask=live); tl.store(DPOST + rows * 16 + 13, dp31, mask=live)
        tl.store(DPOST + rows * 16 + 14, dp32, mask=live); tl.store(DPOST + rows * 16 + 15, dp33, mask=live)
    elif N == 4 and K_GRP == 2:
        dp00 = tl.zeros((ROWS,), dtype=tl.float32); dp01 = tl.zeros((ROWS,), dtype=tl.float32)
        dp02 = tl.zeros((ROWS,), dtype=tl.float32); dp03 = tl.zeros((ROWS,), dtype=tl.float32)
        dp10 = tl.zeros((ROWS,), dtype=tl.float32); dp11 = tl.zeros((ROWS,), dtype=tl.float32)
        dp12 = tl.zeros((ROWS,), dtype=tl.float32); dp13 = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            g0 = tl.load(G + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dp00 += tl.sum(g0 * o0, axis=1); dp10 += tl.sum(g0 * o1, axis=1)
            do0 = tl.load(POST + rows * 8 + 0, mask=live, other=0.0)[:, None] * g0
            do1 = tl.load(POST + rows * 8 + 4, mask=live, other=0.0)[:, None] * g0
            g1 = tl.load(G + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dp01 += tl.sum(g1 * o0, axis=1); dp11 += tl.sum(g1 * o1, axis=1)
            do0 += tl.load(POST + rows * 8 + 1, mask=live, other=0.0)[:, None] * g1
            do1 += tl.load(POST + rows * 8 + 5, mask=live, other=0.0)[:, None] * g1
            g2 = tl.load(G + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dp02 += tl.sum(g2 * o0, axis=1); dp12 += tl.sum(g2 * o1, axis=1)
            do0 += tl.load(POST + rows * 8 + 2, mask=live, other=0.0)[:, None] * g2
            do1 += tl.load(POST + rows * 8 + 6, mask=live, other=0.0)[:, None] * g2
            g3 = tl.load(G + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            dp03 += tl.sum(g3 * o0, axis=1); dp13 += tl.sum(g3 * o1, axis=1)
            do0 += tl.load(POST + rows * 8 + 3, mask=live, other=0.0)[:, None] * g3
            do1 += tl.load(POST + rows * 8 + 7, mask=live, other=0.0)[:, None] * g3
            # dO1 feeds the second sublayer first. Keep more of it in cache.
            tl.store(DO0 + rows[:, None] * D + cols[None, :], do0.to(tl.bfloat16), mask=mask, eviction_policy="evict_first")
            tl.store(DO1 + rows[:, None] * D + cols[None, :], do1.to(tl.bfloat16), mask=mask)
        tl.store(DPOST + rows * 8 + 0, dp00, mask=live); tl.store(DPOST + rows * 8 + 1, dp01, mask=live)
        tl.store(DPOST + rows * 8 + 2, dp02, mask=live); tl.store(DPOST + rows * 8 + 3, dp03, mask=live)
        tl.store(DPOST + rows * 8 + 4, dp10, mask=live); tl.store(DPOST + rows * 8 + 5, dp11, mask=live)
        tl.store(DPOST + rows * 8 + 6, dp12, mask=live); tl.store(DPOST + rows * 8 + 7, dp13, mask=live)
    else:
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            do0 = tl.zeros((ROWS, BD), dtype=tl.float32)
            if K_GRP >= 2:
                o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                do1 = tl.zeros((ROWS, BD), dtype=tl.float32)
            if K_GRP >= 3:
                o2 = tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                do2 = tl.zeros((ROWS, BD), dtype=tl.float32)
            if K_GRP >= 4:
                o3 = tl.load(O3 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                do3 = tl.zeros((ROWS, BD), dtype=tl.float32)

            for j in tl.static_range(N):
                gj = tl.load(G + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                do0 += tl.load(POST + rows * (K_GRP * N) + 0 * N + j, mask=live, other=0.0)[:, None] * gj
                tl.atomic_add(DPOST + rows * (K_GRP * N) + 0 * N + j, tl.sum(gj * o0, axis=1), mask=live)
                if K_GRP >= 2:
                    do1 += tl.load(POST + rows * (K_GRP * N) + 1 * N + j, mask=live, other=0.0)[:, None] * gj
                    tl.atomic_add(DPOST + rows * (K_GRP * N) + 1 * N + j, tl.sum(gj * o1, axis=1), mask=live)
                if K_GRP >= 3:
                    do2 += tl.load(POST + rows * (K_GRP * N) + 2 * N + j, mask=live, other=0.0)[:, None] * gj
                    tl.atomic_add(DPOST + rows * (K_GRP * N) + 2 * N + j, tl.sum(gj * o2, axis=1), mask=live)
                if K_GRP >= 4:
                    do3 += tl.load(POST + rows * (K_GRP * N) + 3 * N + j, mask=live, other=0.0)[:, None] * gj
                    tl.atomic_add(DPOST + rows * (K_GRP * N) + 3 * N + j, tl.sum(gj * o3, axis=1), mask=live)

            tl.store(DO0 + rows[:, None] * D + cols[None, :], do0.to(tl.bfloat16), mask=mask)
            if K_GRP >= 2:
                tl.store(DO1 + rows[:, None] * D + cols[None, :], do1.to(tl.bfloat16), mask=mask)
            if K_GRP >= 3:
                tl.store(DO2 + rows[:, None] * D + cols[None, :], do2.to(tl.bfloat16), mask=mask)
            if K_GRP >= 4:
                tl.store(DO3 + rows[:, None] * D + cols[None, :], do3.to(tl.bfloat16), mask=mask)


@triton.jit
def _simplehc_group_write_sum_fwd_kernel(
    STREAMS, POST, O0, O1, O2, O3, Y_SUM,
    M, N: tl.constexpr, K_GRP: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr, IS_BCAST: tl.constexpr = False,
):
    """Final-group fused write + sum(dim=2): returns BF16 [B, T, D]."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]

    acc = tl.zeros((ROWS, BD), dtype=tl.float32)
    for j in tl.static_range(N):
        row = rows if IS_BCAST else rows * N + j
        acc += tl.load(STREAMS + row[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    p0_sum = tl.zeros((ROWS,), dtype=tl.float32)
    for j in tl.static_range(N):
        p0_sum += tl.load(POST + rows * (K_GRP * N) + 0 * N + j, mask=live, other=0.0)
    acc += p0_sum[:, None] * tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    if K_GRP >= 2:
        p1_sum = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p1_sum += tl.load(POST + rows * (K_GRP * N) + 1 * N + j, mask=live, other=0.0)
        acc += p1_sum[:, None] * tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if K_GRP >= 3:
        p2_sum = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p2_sum += tl.load(POST + rows * (K_GRP * N) + 2 * N + j, mask=live, other=0.0)
        acc += p2_sum[:, None] * tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if K_GRP >= 4:
        p3_sum = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p3_sum += tl.load(POST + rows * (K_GRP * N) + 3 * N + j, mask=live, other=0.0)
        acc += p3_sum[:, None] * tl.load(O3 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)

    tl.store(Y_SUM + rows[:, None] * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _simplehc_group_write_sum_bwd_kernel(
    GSUM, POST, O0, O1, O2, O3, DO0, DO1, DO2, DO3, DPOST,
    M, N: tl.constexpr, K_GRP: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fused backward for final-group write_sum."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    p0_sum = tl.zeros((ROWS,), dtype=tl.float32)
    for j in tl.static_range(N):
        p0_sum += tl.load(POST + rows * (K_GRP * N) + 0 * N + j, mask=live, other=0.0)
    dot0 = tl.zeros((ROWS,), dtype=tl.float32)
    if K_GRP >= 2:
        p1_sum = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p1_sum += tl.load(POST + rows * (K_GRP * N) + 1 * N + j, mask=live, other=0.0)
        dot1 = tl.zeros((ROWS,), dtype=tl.float32)
    if K_GRP >= 3:
        p2_sum = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p2_sum += tl.load(POST + rows * (K_GRP * N) + 2 * N + j, mask=live, other=0.0)
        dot2 = tl.zeros((ROWS,), dtype=tl.float32)
    if K_GRP >= 4:
        p3_sum = tl.zeros((ROWS,), dtype=tl.float32)
        for j in tl.static_range(N):
            p3_sum += tl.load(POST + rows * (K_GRP * N) + 3 * N + j, mask=live, other=0.0)
        dot3 = tl.zeros((ROWS,), dtype=tl.float32)

    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        gs = tl.load(GSUM + rows[:, None] * D + cols[None, :], mask=mask, other=0.0)
        gs_f = gs.to(tl.float32)
        tl.store(DO0 + rows[:, None] * D + cols[None, :], (gs_f * p0_sum[:, None]).to(tl.bfloat16), mask=mask)
        dot0 += tl.sum(gs_f * tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32), axis=1)
        if K_GRP >= 2:
            tl.store(DO1 + rows[:, None] * D + cols[None, :], (gs_f * p1_sum[:, None]).to(tl.bfloat16), mask=mask)
            dot1 += tl.sum(gs_f * tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32), axis=1)
        if K_GRP >= 3:
            tl.store(DO2 + rows[:, None] * D + cols[None, :], (gs_f * p2_sum[:, None]).to(tl.bfloat16), mask=mask)
            dot2 += tl.sum(gs_f * tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32), axis=1)
        if K_GRP >= 4:
            tl.store(DO3 + rows[:, None] * D + cols[None, :], (gs_f * p3_sum[:, None]).to(tl.bfloat16), mask=mask)
            dot3 += tl.sum(gs_f * tl.load(O3 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32), axis=1)

    for j in tl.static_range(N):
        tl.store(DPOST + rows * (K_GRP * N) + 0 * N + j, dot0, mask=live)
        if K_GRP >= 2:
            tl.store(DPOST + rows * (K_GRP * N) + 1 * N + j, dot1, mask=live)
        if K_GRP >= 3:
            tl.store(DPOST + rows * (K_GRP * N) + 2 * N + j, dot2, mask=live)
        if K_GRP >= 4:
            tl.store(DPOST + rows * (K_GRP * N) + 3 * N + j, dot3, mask=live)


@triton.jit
def _simplehc_bwd_k1_rmsnorm0_dpre_dstreams_kernel(
    STREAMS, G_STREAMS, GN0, NH0, RSTD0, DB1, DB2, DB3, O0, O1, O2, PRE, D_STREAMS, DPRE, DDOTS,
    M, N: tl.constexpr, K_GRP: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr, GS_BCAST: tl.constexpr = False, COMPUTE_DDOTS: tl.constexpr = False,
):
    """Fused K1 (ZERO tl.dot, ZERO gh0 HBM): RMSNorm0 bwd + d_pre + d_streams = g_streams + pre^T @ d_base."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    dot_gn = tl.zeros((ROWS,), dtype=tl.float32)
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        gn = tl.load(GN0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        nh = tl.load(NH0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        dot_gn += tl.sum(gn * nh, axis=1)
    dot_gn = (dot_gn * (1.0 / D))[:, None]
    rstd0 = tl.load(RSTD0 + rows, mask=live, other=0.0)[:, None]

    if N == 4 and K_GRP == 4:
        pr00 = tl.load(PRE + rows * 16 + 0, mask=live, other=0.0)[:, None]
        pr01 = tl.load(PRE + rows * 16 + 1, mask=live, other=0.0)[:, None]
        pr02 = tl.load(PRE + rows * 16 + 2, mask=live, other=0.0)[:, None]
        pr03 = tl.load(PRE + rows * 16 + 3, mask=live, other=0.0)[:, None]
        pr10 = tl.load(PRE + rows * 16 + 4, mask=live, other=0.0)[:, None]
        pr11 = tl.load(PRE + rows * 16 + 5, mask=live, other=0.0)[:, None]
        pr12 = tl.load(PRE + rows * 16 + 6, mask=live, other=0.0)[:, None]
        pr13 = tl.load(PRE + rows * 16 + 7, mask=live, other=0.0)[:, None]
        pr20 = tl.load(PRE + rows * 16 + 8, mask=live, other=0.0)[:, None]
        pr21 = tl.load(PRE + rows * 16 + 9, mask=live, other=0.0)[:, None]
        pr22 = tl.load(PRE + rows * 16 + 10, mask=live, other=0.0)[:, None]
        pr23 = tl.load(PRE + rows * 16 + 11, mask=live, other=0.0)[:, None]
        pr30 = tl.load(PRE + rows * 16 + 12, mask=live, other=0.0)[:, None]
        pr31 = tl.load(PRE + rows * 16 + 13, mask=live, other=0.0)[:, None]
        pr32 = tl.load(PRE + rows * 16 + 14, mask=live, other=0.0)[:, None]
        pr33 = tl.load(PRE + rows * 16 + 15, mask=live, other=0.0)[:, None]

        p00 = tl.zeros((ROWS,), dtype=tl.float32); p01 = tl.zeros((ROWS,), dtype=tl.float32)
        p02 = tl.zeros((ROWS,), dtype=tl.float32); p03 = tl.zeros((ROWS,), dtype=tl.float32)
        p10 = tl.zeros((ROWS,), dtype=tl.float32); p11 = tl.zeros((ROWS,), dtype=tl.float32)
        p12 = tl.zeros((ROWS,), dtype=tl.float32); p13 = tl.zeros((ROWS,), dtype=tl.float32)
        p20 = tl.zeros((ROWS,), dtype=tl.float32); p21 = tl.zeros((ROWS,), dtype=tl.float32)
        p22 = tl.zeros((ROWS,), dtype=tl.float32); p23 = tl.zeros((ROWS,), dtype=tl.float32)
        p30 = tl.zeros((ROWS,), dtype=tl.float32); p31 = tl.zeros((ROWS,), dtype=tl.float32)
        p32 = tl.zeros((ROWS,), dtype=tl.float32); p33 = tl.zeros((ROWS,), dtype=tl.float32)
        if COMPUTE_DDOTS:
            dd10 = tl.zeros((ROWS,), dtype=tl.float32)
            dd20 = tl.zeros((ROWS,), dtype=tl.float32); dd21 = tl.zeros((ROWS,), dtype=tl.float32)
            dd30 = tl.zeros((ROWS,), dtype=tl.float32); dd31 = tl.zeros((ROWS,), dtype=tl.float32); dd32 = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            gn = tl.load(GN0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            nh = tl.load(NH0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            gh0 = rstd0 * (gn - nh * dot_gn)

            db1 = tl.load(DB1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            db2 = tl.load(DB2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            db3 = tl.load(DB3 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if COMPUTE_DDOTS:
                o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                dd10 += tl.sum(db1 * o0, axis=1); dd20 += tl.sum(db2 * o0, axis=1); dd30 += tl.sum(db3 * o0, axis=1)
                o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                dd21 += tl.sum(db2 * o1, axis=1); dd31 += tl.sum(db3 * o1, axis=1)
                o2 = tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                dd32 += tl.sum(db3 * o2, axis=1)
            s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p00 += tl.sum(gh0 * s0, axis=1); p10 += tl.sum(db1 * s0, axis=1)
            p20 += tl.sum(db2 * s0, axis=1); p30 += tl.sum(db3 * s0, axis=1)
            gs_shared = tl.load(G_STREAMS + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) if GS_BCAST else tl.load(G_STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            ds0 = gs_shared + pr00 * gh0 + pr10 * db1 + pr20 * db2 + pr30 * db3
            tl.store(D_STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], ds0.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

            s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p01 += tl.sum(gh0 * s1, axis=1); p11 += tl.sum(db1 * s1, axis=1)
            p21 += tl.sum(db2 * s1, axis=1); p31 += tl.sum(db3 * s1, axis=1)
            ds1 = (gs_shared if GS_BCAST else tl.load(G_STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)) + pr01 * gh0 + pr11 * db1 + pr21 * db2 + pr31 * db3
            tl.store(D_STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], ds1.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

            s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p02 += tl.sum(gh0 * s2, axis=1); p12 += tl.sum(db1 * s2, axis=1)
            p22 += tl.sum(db2 * s2, axis=1); p32 += tl.sum(db3 * s2, axis=1)
            ds2 = (gs_shared if GS_BCAST else tl.load(G_STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)) + pr02 * gh0 + pr12 * db1 + pr22 * db2 + pr32 * db3
            tl.store(D_STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], ds2.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

            s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p03 += tl.sum(gh0 * s3, axis=1); p13 += tl.sum(db1 * s3, axis=1)
            p23 += tl.sum(db2 * s3, axis=1); p33 += tl.sum(db3 * s3, axis=1)
            ds3 = (gs_shared if GS_BCAST else tl.load(G_STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)) + pr03 * gh0 + pr13 * db1 + pr23 * db2 + pr33 * db3
            tl.store(D_STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], ds3.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

        tl.store(DPRE + rows * 16 + 0, p00, mask=live); tl.store(DPRE + rows * 16 + 1, p01, mask=live)
        tl.store(DPRE + rows * 16 + 2, p02, mask=live); tl.store(DPRE + rows * 16 + 3, p03, mask=live)
        tl.store(DPRE + rows * 16 + 4, p10, mask=live); tl.store(DPRE + rows * 16 + 5, p11, mask=live)
        tl.store(DPRE + rows * 16 + 6, p12, mask=live); tl.store(DPRE + rows * 16 + 7, p13, mask=live)
        tl.store(DPRE + rows * 16 + 8, p20, mask=live); tl.store(DPRE + rows * 16 + 9, p21, mask=live)
        tl.store(DPRE + rows * 16 + 10, p22, mask=live); tl.store(DPRE + rows * 16 + 11, p23, mask=live)
        tl.store(DPRE + rows * 16 + 12, p30, mask=live); tl.store(DPRE + rows * 16 + 13, p31, mask=live)
        tl.store(DPRE + rows * 16 + 14, p32, mask=live); tl.store(DPRE + rows * 16 + 15, p33, mask=live)
        if COMPUTE_DDOTS:
            tl.store(DDOTS + rows * 16 + 4, dd10, mask=live)
            tl.store(DDOTS + rows * 16 + 8, dd20, mask=live); tl.store(DDOTS + rows * 16 + 9, dd21, mask=live)
            tl.store(DDOTS + rows * 16 + 12, dd30, mask=live); tl.store(DDOTS + rows * 16 + 13, dd31, mask=live); tl.store(DDOTS + rows * 16 + 14, dd32, mask=live)
    elif N == 4 and K_GRP == 2:
        pr00 = tl.load(PRE + rows * 8 + 0, mask=live, other=0.0)[:, None]
        pr01 = tl.load(PRE + rows * 8 + 1, mask=live, other=0.0)[:, None]
        pr02 = tl.load(PRE + rows * 8 + 2, mask=live, other=0.0)[:, None]
        pr03 = tl.load(PRE + rows * 8 + 3, mask=live, other=0.0)[:, None]
        pr10 = tl.load(PRE + rows * 8 + 4, mask=live, other=0.0)[:, None]
        pr11 = tl.load(PRE + rows * 8 + 5, mask=live, other=0.0)[:, None]
        pr12 = tl.load(PRE + rows * 8 + 6, mask=live, other=0.0)[:, None]
        pr13 = tl.load(PRE + rows * 8 + 7, mask=live, other=0.0)[:, None]
        p00 = tl.zeros((ROWS,), dtype=tl.float32); p01 = tl.zeros((ROWS,), dtype=tl.float32)
        p02 = tl.zeros((ROWS,), dtype=tl.float32); p03 = tl.zeros((ROWS,), dtype=tl.float32)
        p10 = tl.zeros((ROWS,), dtype=tl.float32); p11 = tl.zeros((ROWS,), dtype=tl.float32)
        p12 = tl.zeros((ROWS,), dtype=tl.float32); p13 = tl.zeros((ROWS,), dtype=tl.float32)
        if COMPUTE_DDOTS:
            dd10 = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            gn = tl.load(GN0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            nh = tl.load(NH0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            gh0 = rstd0 * (gn - nh * dot_gn)
            db1 = tl.load(DB1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if COMPUTE_DDOTS:
                o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                dd10 += tl.sum(db1 * o0, axis=1)
            if GS_BCAST:
                gs_shared = tl.load(G_STREAMS + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

            s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p00 += tl.sum(gh0 * s0, axis=1); p10 += tl.sum(db1 * s0, axis=1)
            ds0 = (gs_shared if GS_BCAST else tl.load(G_STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)) + pr00 * gh0 + pr10 * db1
            tl.store(D_STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], ds0.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

            s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p01 += tl.sum(gh0 * s1, axis=1); p11 += tl.sum(db1 * s1, axis=1)
            ds1 = (gs_shared if GS_BCAST else tl.load(G_STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)) + pr01 * gh0 + pr11 * db1
            tl.store(D_STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], ds1.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

            s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p02 += tl.sum(gh0 * s2, axis=1); p12 += tl.sum(db1 * s2, axis=1)
            ds2 = (gs_shared if GS_BCAST else tl.load(G_STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)) + pr02 * gh0 + pr12 * db1
            tl.store(D_STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], ds2.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

            s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p03 += tl.sum(gh0 * s3, axis=1); p13 += tl.sum(db1 * s3, axis=1)
            ds3 = (gs_shared if GS_BCAST else tl.load(G_STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)) + pr03 * gh0 + pr13 * db1
            tl.store(D_STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], ds3.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

        tl.store(DPRE + rows * 8 + 0, p00, mask=live); tl.store(DPRE + rows * 8 + 1, p01, mask=live)
        tl.store(DPRE + rows * 8 + 2, p02, mask=live); tl.store(DPRE + rows * 8 + 3, p03, mask=live)
        tl.store(DPRE + rows * 8 + 4, p10, mask=live); tl.store(DPRE + rows * 8 + 5, p11, mask=live)
        tl.store(DPRE + rows * 8 + 6, p12, mask=live); tl.store(DPRE + rows * 8 + 7, p13, mask=live)
        if COMPUTE_DDOTS:
            tl.store(DDOTS + rows * 4 + 2, dd10, mask=live)
    else:
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            gn = tl.load(GN0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            nh = tl.load(NH0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            gh0 = rstd0 * (gn - nh * dot_gn)
            if K_GRP >= 2:
                db1 = tl.load(DB1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            if K_GRP >= 3:
                db2 = tl.load(DB2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            if K_GRP >= 4:
                db3 = tl.load(DB3 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            for j in tl.static_range(N):
                sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                dsj = tl.load(G_STREAMS + (rows[:, None] * D if GS_BCAST else (rows[:, None] * N + j) * D) + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                tl.atomic_add(DPRE + rows * (K_GRP * N) + 0 * N + j, tl.sum(gh0 * sj, axis=1), mask=live)
                dsj += tl.load(PRE + rows * (K_GRP * N) + 0 * N + j, mask=live, other=0.0)[:, None] * gh0
                if K_GRP >= 2:
                    tl.atomic_add(DPRE + rows * (K_GRP * N) + 1 * N + j, tl.sum(db1 * sj, axis=1), mask=live)
                    dsj += tl.load(PRE + rows * (K_GRP * N) + 1 * N + j, mask=live, other=0.0)[:, None] * db1
                if K_GRP >= 3:
                    tl.atomic_add(DPRE + rows * (K_GRP * N) + 2 * N + j, tl.sum(db2 * sj, axis=1), mask=live)
                    dsj += tl.load(PRE + rows * (K_GRP * N) + 2 * N + j, mask=live, other=0.0)[:, None] * db2
                if K_GRP >= 4:
                    tl.atomic_add(DPRE + rows * (K_GRP * N) + 3 * N + j, tl.sum(db3 * sj, axis=1), mask=live)
                    dsj += tl.load(PRE + rows * (K_GRP * N) + 3 * N + j, mask=live, other=0.0)[:, None] * db3
                tl.store(D_STREAMS + (rows[:, None] * N + j) * D + cols[None, :], dsj.to(tl.bfloat16), mask=mask)


@triton.jit
def _simplehc_gating_bwd_kernel(
    RAW, RSTD, ALPHA, PRE, POST, DPRE, DPOST, DDOTS,
    G_SCALED, COEFF, DALPHA, DBIAS,
    M, INV_K, N: tl.constexpr, K_GRP: tl.constexpr, ROWS: tl.constexpr,
):
    """Fused gating + dots backward: produces g_scaled, coeff, d_alpha, d_bias in 1 pass."""
    C: tl.constexpr = 2 * K_GRP * N
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    r = tl.load(RSTD + rows, mask=live, other=0.0)
    dot_gy = tl.zeros((ROWS,), dtype=tl.float32)

    for a in tl.static_range(K_GRP):
        a_pre = tl.load(ALPHA + a).to(tl.float32)
        a_post = tl.load(ALPHA + K_GRP + a).to(tl.float32)
        acc_da_pre = 0.0
        acc_da_post = 0.0
        for j in tl.static_range(N):
            off_aj = rows * (K_GRP * N) + a * N + j
            dp = tl.load(DPRE + off_aj, mask=live, other=0.0)
            dq = tl.load(DPOST + off_aj, mask=live, other=0.0)
            # Add d_dots contributions: dots[a, b] = sum_j pre[a, j] * post[b, j]
            for b in tl.static_range(a):
                dd = tl.load(DDOTS + rows * (K_GRP * K_GRP) + a * K_GRP + b, mask=live, other=0.0)
                q_bj = tl.load(POST + rows * (K_GRP * N) + b * N + j, mask=live, other=0.0)
                dp += dd * q_bj
            for a2 in tl.static_range(a + 1, K_GRP):
                dd = tl.load(DDOTS + rows * (K_GRP * K_GRP) + a2 * K_GRP + a, mask=live, other=0.0)
                p_a2j = tl.load(PRE + rows * (K_GRP * N) + a2 * N + j, mask=live, other=0.0)
                dq += dd * p_a2j

            p_aj = tl.load(PRE + off_aj, mask=live, other=0.0)
            q_aj = tl.load(POST + off_aj, mask=live, other=0.0) * 0.5
            dup = tl.where(live, dp * p_aj * (1.0 - p_aj), 0.0)
            duq = tl.where(live, (dq * 2.0) * q_aj * (1.0 - q_aj), 0.0)

            lp = tl.load(RAW + rows * C + (a * N + j), mask=live, other=0.0).to(tl.float32) * r
            lq = tl.load(RAW + rows * C + (K_GRP * N + a * N + j), mask=live, other=0.0).to(tl.float32) * r

            dl_p = dup * a_pre
            dl_q = duq * a_post
            tl.store(G_SCALED + rows * C + (a * N + j), (dl_p * r).to(tl.bfloat16), mask=live)
            tl.store(G_SCALED + rows * C + (K_GRP * N + a * N + j), (dl_q * r).to(tl.bfloat16), mask=live)

            dot_gy += dl_p * lp + dl_q * lq
            tl.atomic_add(DBIAS + a * N + j, tl.sum(dup))
            tl.atomic_add(DBIAS + K_GRP * N + a * N + j, tl.sum(duq))
            acc_da_pre += tl.sum(dup * lp)
            acc_da_post += tl.sum(duq * lq)

        tl.atomic_add(DALPHA + a, acc_da_pre)
        tl.atomic_add(DALPHA + K_GRP + a, acc_da_post)

    tl.store(COEFF + rows, (r * r * INV_K) * dot_gy, mask=live)



@triton.jit
def _simplehc_gating_bwd_fast_n4k4_kernel(
    RAW, RSTD, ALPHA, PRE, POST, DPRE, DPOST, DDOTS,
    G_SCALED, COEFF, DALPHA, DBIAS,
    M, INV_K, ROWS: tl.constexpr,
):
    """Fast specialized gating_bwd for N=4, K_GRP=4: coalesced (ROWS, 4) loads, no 4D broadcast, vectorized atomics."""
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    j = tl.arange(0, 4)
    m4 = live[:, None]

    r = tl.load(RSTD + rows, mask=live, other=0.0)[:, None]
    p0 = tl.load(PRE + rows[:, None] * 16 + (0 + j)[None, :], mask=m4, other=0.0)
    p1 = tl.load(PRE + rows[:, None] * 16 + (4 + j)[None, :], mask=m4, other=0.0)
    p2 = tl.load(PRE + rows[:, None] * 16 + (8 + j)[None, :], mask=m4, other=0.0)
    p3 = tl.load(PRE + rows[:, None] * 16 + (12 + j)[None, :], mask=m4, other=0.0)

    q0 = tl.load(POST + rows[:, None] * 16 + (0 + j)[None, :], mask=m4, other=0.0)
    q1 = tl.load(POST + rows[:, None] * 16 + (4 + j)[None, :], mask=m4, other=0.0)
    q2 = tl.load(POST + rows[:, None] * 16 + (8 + j)[None, :], mask=m4, other=0.0)
    q3 = tl.load(POST + rows[:, None] * 16 + (12 + j)[None, :], mask=m4, other=0.0)

    dp0 = tl.load(DPRE + rows[:, None] * 16 + (0 + j)[None, :], mask=m4, other=0.0)
    dp1 = tl.load(DPRE + rows[:, None] * 16 + (4 + j)[None, :], mask=m4, other=0.0)
    dp2 = tl.load(DPRE + rows[:, None] * 16 + (8 + j)[None, :], mask=m4, other=0.0)
    dp3 = tl.load(DPRE + rows[:, None] * 16 + (12 + j)[None, :], mask=m4, other=0.0)

    dq0 = tl.load(DPOST + rows[:, None] * 16 + (0 + j)[None, :], mask=m4, other=0.0)
    dq1 = tl.load(DPOST + rows[:, None] * 16 + (4 + j)[None, :], mask=m4, other=0.0)
    dq2 = tl.load(DPOST + rows[:, None] * 16 + (8 + j)[None, :], mask=m4, other=0.0)
    dq3 = tl.load(DPOST + rows[:, None] * 16 + (12 + j)[None, :], mask=m4, other=0.0)

    dd10 = tl.load(DDOTS + rows * 16 + 4, mask=live, other=0.0)[:, None]
    dd20 = tl.load(DDOTS + rows * 16 + 8, mask=live, other=0.0)[:, None]
    dd21 = tl.load(DDOTS + rows * 16 + 9, mask=live, other=0.0)[:, None]
    dd30 = tl.load(DDOTS + rows * 16 + 12, mask=live, other=0.0)[:, None]
    dd31 = tl.load(DDOTS + rows * 16 + 13, mask=live, other=0.0)[:, None]
    dd32 = tl.load(DDOTS + rows * 16 + 14, mask=live, other=0.0)[:, None]

    dp1 += dd10 * q0
    dp2 += dd20 * q0 + dd21 * q1
    dp3 += dd30 * q0 + dd31 * q1 + dd32 * q2
    dq0 += dd10 * p1 + dd20 * p2 + dd30 * p3
    dq1 += dd21 * p2 + dd31 * p3
    dq2 += dd32 * p3

    dup0 = tl.where(m4, dp0 * p0 * (1.0 - p0), 0.0)
    dup1 = tl.where(m4, dp1 * p1 * (1.0 - p1), 0.0)
    dup2 = tl.where(m4, dp2 * p2 * (1.0 - p2), 0.0)
    dup3 = tl.where(m4, dp3 * p3 * (1.0 - p3), 0.0)

    qh0 = q0 * 0.5; qh1 = q1 * 0.5; qh2 = q2 * 0.5; qh3 = q3 * 0.5
    duq0 = tl.where(m4, (dq0 * 2.0) * qh0 * (1.0 - qh0), 0.0)
    duq1 = tl.where(m4, (dq1 * 2.0) * qh1 * (1.0 - qh1), 0.0)
    duq2 = tl.where(m4, (dq2 * 2.0) * qh2 * (1.0 - qh2), 0.0)
    duq3 = tl.where(m4, (dq3 * 2.0) * qh3 * (1.0 - qh3), 0.0)

    lp0 = tl.load(RAW + rows[:, None] * 32 + (0 + j)[None, :], mask=m4, other=0.0).to(tl.float32) * r
    lp1 = tl.load(RAW + rows[:, None] * 32 + (4 + j)[None, :], mask=m4, other=0.0).to(tl.float32) * r
    lp2 = tl.load(RAW + rows[:, None] * 32 + (8 + j)[None, :], mask=m4, other=0.0).to(tl.float32) * r
    lp3 = tl.load(RAW + rows[:, None] * 32 + (12 + j)[None, :], mask=m4, other=0.0).to(tl.float32) * r
    lq0 = tl.load(RAW + rows[:, None] * 32 + (16 + j)[None, :], mask=m4, other=0.0).to(tl.float32) * r
    lq1 = tl.load(RAW + rows[:, None] * 32 + (20 + j)[None, :], mask=m4, other=0.0).to(tl.float32) * r
    lq2 = tl.load(RAW + rows[:, None] * 32 + (24 + j)[None, :], mask=m4, other=0.0).to(tl.float32) * r
    lq3 = tl.load(RAW + rows[:, None] * 32 + (28 + j)[None, :], mask=m4, other=0.0).to(tl.float32) * r

    ap0 = tl.load(ALPHA + 0).to(tl.float32); ap1 = tl.load(ALPHA + 1).to(tl.float32)
    ap2 = tl.load(ALPHA + 2).to(tl.float32); ap3 = tl.load(ALPHA + 3).to(tl.float32)
    aq0 = tl.load(ALPHA + 4).to(tl.float32); aq1 = tl.load(ALPHA + 5).to(tl.float32)
    aq2 = tl.load(ALPHA + 6).to(tl.float32); aq3 = tl.load(ALPHA + 7).to(tl.float32)

    dlp0 = dup0 * ap0; dlp1 = dup1 * ap1; dlp2 = dup2 * ap2; dlp3 = dup3 * ap3
    dlq0 = duq0 * aq0; dlq1 = duq1 * aq1; dlq2 = duq2 * aq2; dlq3 = duq3 * aq3

    tl.store(G_SCALED + rows[:, None] * 32 + (0 + j)[None, :], (dlp0 * r).to(tl.bfloat16), mask=m4)
    tl.store(G_SCALED + rows[:, None] * 32 + (4 + j)[None, :], (dlp1 * r).to(tl.bfloat16), mask=m4)
    tl.store(G_SCALED + rows[:, None] * 32 + (8 + j)[None, :], (dlp2 * r).to(tl.bfloat16), mask=m4)
    tl.store(G_SCALED + rows[:, None] * 32 + (12 + j)[None, :], (dlp3 * r).to(tl.bfloat16), mask=m4)
    tl.store(G_SCALED + rows[:, None] * 32 + (16 + j)[None, :], (dlq0 * r).to(tl.bfloat16), mask=m4)
    tl.store(G_SCALED + rows[:, None] * 32 + (20 + j)[None, :], (dlq1 * r).to(tl.bfloat16), mask=m4)
    tl.store(G_SCALED + rows[:, None] * 32 + (24 + j)[None, :], (dlq2 * r).to(tl.bfloat16), mask=m4)
    tl.store(G_SCALED + rows[:, None] * 32 + (28 + j)[None, :], (dlq3 * r).to(tl.bfloat16), mask=m4)

    dot_gy = tl.sum(
        dlp0 * lp0 + dlp1 * lp1 + dlp2 * lp2 + dlp3 * lp3 +
        dlq0 * lq0 + dlq1 * lq1 + dlq2 * lq2 + dlq3 * lq3,
        axis=1,
    )
    r1d = tl.reshape(r, (ROWS,))
    tl.store(COEFF + rows, (r1d * r1d * INV_K) * dot_gy, mask=live)

    tl.atomic_add(DBIAS + 0 + j, tl.sum(dup0, axis=0))
    tl.atomic_add(DBIAS + 4 + j, tl.sum(dup1, axis=0))
    tl.atomic_add(DBIAS + 8 + j, tl.sum(dup2, axis=0))
    tl.atomic_add(DBIAS + 12 + j, tl.sum(dup3, axis=0))
    tl.atomic_add(DBIAS + 16 + j, tl.sum(duq0, axis=0))
    tl.atomic_add(DBIAS + 20 + j, tl.sum(duq1, axis=0))
    tl.atomic_add(DBIAS + 24 + j, tl.sum(duq2, axis=0))
    tl.atomic_add(DBIAS + 28 + j, tl.sum(duq3, axis=0))
    tl.atomic_add(DALPHA + 0, tl.sum(dup0 * lp0))
    tl.atomic_add(DALPHA + 1, tl.sum(dup1 * lp1))
    tl.atomic_add(DALPHA + 2, tl.sum(dup2 * lp2))
    tl.atomic_add(DALPHA + 3, tl.sum(dup3 * lp3))
    tl.atomic_add(DALPHA + 4, tl.sum(duq0 * lq0))
    tl.atomic_add(DALPHA + 5, tl.sum(duq1 * lq1))
    tl.atomic_add(DALPHA + 6, tl.sum(duq2 * lq2))
    tl.atomic_add(DALPHA + 7, tl.sum(duq3 * lq3))


@triton.jit
def _simplehc_gw_normproj_gating_fwd_kernel(
    STREAMS, POST_PREV, O0, O1, O2, O3, PROJ_NEXT_BF16, ALPHA_NEXT, BIAS_NEXT,
    OUT_STREAMS, RAW_NEXT, RSTD_NEXT, PRE_NEXT, POST_NEXT, DOTS_NEXT,
    M, EPS, D: tl.constexpr, K_NEXT: tl.constexpr,
    BM: tl.constexpr, BD: tl.constexpr, IS_BCAST: tl.constexpr = False,
):
    """Single-pass fused group_write_fwd(g-1, N=4, K=4) + norm_proj_fwd(g) + gating_fwd(g) for K_NEXT in (2, 4)."""
    KN_NEXT: tl.constexpr = K_NEXT * 4
    C_NEXT: tl.constexpr = 2 * KN_NEXT
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BM + tl.arange(0, BM)
    live = rows < M
    rc = tl.arange(0, C_NEXT)

    q00 = tl.load(POST_PREV + rows * 16 + 0, mask=live, other=0.0)[:, None]
    q01 = tl.load(POST_PREV + rows * 16 + 1, mask=live, other=0.0)[:, None]
    q02 = tl.load(POST_PREV + rows * 16 + 2, mask=live, other=0.0)[:, None]
    q03 = tl.load(POST_PREV + rows * 16 + 3, mask=live, other=0.0)[:, None]
    q10 = tl.load(POST_PREV + rows * 16 + 4, mask=live, other=0.0)[:, None]
    q11 = tl.load(POST_PREV + rows * 16 + 5, mask=live, other=0.0)[:, None]
    q12 = tl.load(POST_PREV + rows * 16 + 6, mask=live, other=0.0)[:, None]
    q13 = tl.load(POST_PREV + rows * 16 + 7, mask=live, other=0.0)[:, None]
    q20 = tl.load(POST_PREV + rows * 16 + 8, mask=live, other=0.0)[:, None]
    q21 = tl.load(POST_PREV + rows * 16 + 9, mask=live, other=0.0)[:, None]
    q22 = tl.load(POST_PREV + rows * 16 + 10, mask=live, other=0.0)[:, None]
    q23 = tl.load(POST_PREV + rows * 16 + 11, mask=live, other=0.0)[:, None]
    q30 = tl.load(POST_PREV + rows * 16 + 12, mask=live, other=0.0)[:, None]
    q31 = tl.load(POST_PREV + rows * 16 + 13, mask=live, other=0.0)[:, None]
    q32 = tl.load(POST_PREV + rows * 16 + 14, mask=live, other=0.0)[:, None]
    q33 = tl.load(POST_PREV + rows * 16 + 15, mask=live, other=0.0)[:, None]

    ssq = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, C_NEXT), dtype=tl.float32)

    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask_d = cols < D
        mask = live[:, None] & mask_d[None, :]

        if IS_BCAST:
            x_tile = tl.load(STREAMS + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        o0 = tl.load(O0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        o1 = tl.load(O1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        o2 = tl.load(O2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        o3 = tl.load(O3 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

        for j in range(4):
            q0 = tl.where(j == 0, q00, tl.where(j == 1, q01, tl.where(j == 2, q02, q03)))
            q1 = tl.where(j == 0, q10, tl.where(j == 1, q11, tl.where(j == 2, q12, q13)))
            q2 = tl.where(j == 0, q20, tl.where(j == 1, q21, tl.where(j == 2, q22, q23)))
            q3 = tl.where(j == 0, q30, tl.where(j == 1, q31, tl.where(j == 2, q32, q33)))
            sj = x_tile if IS_BCAST else tl.load(STREAMS + (rows[:, None] * 4 + j) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            yj = (sj + q0 * o0 + q1 * o1 + q2 * o2 + q3 * o3).to(tl.bfloat16)
            tl.store(OUT_STREAMS + (rows[:, None] * 4 + j) * D + cols[None, :], yj, mask=mask, cache_modifier=".cs")
            yjf = yj.to(tl.float32)
            ssq += tl.sum(yjf * yjf, axis=1)
            wj = tl.load(PROJ_NEXT_BF16 + (j * D + cols)[:, None] * C_NEXT + rc[None, :], mask=mask_d[:, None], other=0.0)
            acc = tl.dot(yj, wj, acc=acc, out_dtype=tl.float32)

    rstd = tl.rsqrt(ssq * (1.0 / (4 * D)) + EPS)
    tl.store(RSTD_NEXT + rows, rstd, mask=live)
    raw_bf = acc.to(tl.bfloat16)
    tl.store(RAW_NEXT + rows[:, None] * C_NEXT + rc[None, :], raw_bf, mask=live[:, None])

    # Split the accumulator in registers. A global reload from RAW_NEXT could
    # race the other warps writing it with a different layout.
    raw_pre, raw_post = tl.split(tl.permute(tl.reshape(raw_bf, (BM, 2, KN_NEXT)), (0, 2, 1)))
    raw_pre = raw_pre.to(tl.float32) * rstd[:, None]
    raw_post = raw_post.to(tl.float32) * rstd[:, None]
    kn = tl.arange(0, KN_NEXT)
    k_idx = kn // 4
    a_pre = tl.load(ALPHA_NEXT + k_idx).to(tl.float32)
    a_post = tl.load(ALPHA_NEXT + K_NEXT + k_idx).to(tl.float32)
    b_pre = tl.load(BIAS_NEXT + kn).to(tl.float32)
    b_post = tl.load(BIAS_NEXT + KN_NEXT + kn).to(tl.float32)
    pre = tl.where(live[:, None], tl.sigmoid(raw_pre * a_pre[None, :] + b_pre[None, :]), 0.0)
    post_n = tl.where(live[:, None], 2.0 * tl.sigmoid(raw_post * a_post[None, :] + b_post[None, :]), 0.0)
    tl.store(PRE_NEXT + rows[:, None] * KN_NEXT + kn[None, :], pre, mask=live[:, None])
    tl.store(POST_NEXT + rows[:, None] * KN_NEXT + kn[None, :], post_n, mask=live[:, None])

    pre_3d = tl.reshape(pre, (BM, K_NEXT, 4))
    post_3d = tl.reshape(post_n, (BM, K_NEXT, 4))
    dots_3d = tl.sum(pre_3d[:, :, None, :] * post_3d[:, None, :, :], axis=3)
    kk = tl.arange(0, K_NEXT * K_NEXT)
    tl.store(DOTS_NEXT + rows[:, None] * (K_NEXT * K_NEXT) + kk[None, :], tl.reshape(dots_3d, (BM, K_NEXT * K_NEXT)), mask=live[:, None])


def _make_deferred_do_hook(dots: torch.Tensor, size: int, j_idx: int, slot: list):
    """Return an autograd tensor hook for sublayer output o_{j_idx}.

    `slot` is `[write_ran: bool, write_do: Tensor | None, deferred_dbs: dict[int, Tensor], fused_update: bool | Tensor]`.
    The hook closure never references `o_{j_idx}` or the group hub, guaranteeing zero
    Python reference cycles and instant tensor deallocation after backward.
    """
    def _hook(grad: torch.Tensor) -> torch.Tensor:
        write_do = slot[1]
        deferred = slot[2]
        fused_update = slot[3]
        if fused_update is not False:
            slot[0] = False
            slot[1] = None
            slot[3] = False
            deferred.clear()
            if grad is not write_do:
                raise RuntimeError(
                    "SimpleHC linear-chain fast path detected an external gradient branch "
                    "(e.g., an auxiliary loss on a sublayer output). Use "
                    "apply_simplehc_groups_prenormed(..., linear=False) for branching graphs."
                )
            return grad if fused_update is True else fused_update
        if not deferred:
            slot[0] = False
            slot[1] = None
            slot[3] = False
            return grad
        items = sorted(deferred.items())
        deferred.clear()
        slot[0] = False
        slot[1] = None

        n_terms = len(items)
        a0, db0 = items[0]
        a1, db1 = items[1] if n_terms >= 2 else (a0, db0)
        a2, db2 = items[2] if n_terms >= 3 else (a0, db0)

        g_c = grad if grad.is_contiguous() else grad.contiguous()
        if grad is write_do and grad.is_contiguous() and not grad.requires_grad:
            out = grad
        else:
            out = torch.empty_like(g_c)
        b, t, d = g_c.shape
        m = b * t
        rows, bd, warps = (2, 512, 8) if d >= 512 else (4, (256 if d >= 256 else 128), 4)
        _simplehc_add_deferred_do_kernel[(triton.cdiv(m, rows), triton.cdiv(d, bd))](
            g_c, out, dots, db0, db1, db2, m,
            D=d, K_GRP=size, J_IDX=j_idx, N_TERMS=n_terms, A0=a0, A1=a1, A2=a2,
            ROWS=rows, BD=bd, num_warps=warps,
        )
        return out

    return _hook


class _SimpleHCGroupHub:
    """Per-forward-invocation backward coordinator for one SimpleHC group."""

    __slots__ = (
        "size",
        "n",
        "dots",
        "can_defer_ddots",
        "linear_chain",
        "broadcast_pre",
        "out_ids",
        "k1_outs",
        "can_defer_do",
        "slots",
        "deferred_ddots_rows",
        "internal",
        "from_boundary",
        "compact",
        "prefix",
    )

    def __init__(self, size: int, n: int, dots: torch.Tensor, *, can_defer_ddots: bool, linear_chain: bool = False):
        self.size = size
        self.n = n
        self.dots = dots.detach()
        self.can_defer_ddots = can_defer_ddots
        self.linear_chain = linear_chain
        self.broadcast_pre = None
        self.out_ids: dict[int, int] = {}
        self.k1_outs: dict[int, torch.Tensor] = {}
        self.can_defer_do: list[bool] = [False] * size
        self.slots: list[list] = [[False, None, {}, False] for _ in range(size)]
        self.deferred_ddots_rows: set[int] = set()
        self.internal = False
        self.from_boundary = False
        self.compact = False
        self.prefix = None

    def register_output(self, j: int, out: torch.Tensor) -> None:
        if j >= self.size - 1:
            return
        oid = id(out)
        prev_id = self.out_ids.get(j)
        if prev_id is None:
            self.out_ids[j] = oid
            self.k1_outs[j] = out.detach()
            if out.requires_grad and out.is_leaf:
                self.can_defer_ddots = False
            elif torch.is_grad_enabled() and out.requires_grad:
                out.register_hook(_make_deferred_do_hook(self.dots, self.size, j, self.slots[j]))
                self.can_defer_do[j] = True
        elif prev_id != oid:
            self.can_defer_do[j] = False
            self.can_defer_ddots = False

    def verify_write_outputs(self, outputs) -> None:
        for j in range(min(len(outputs), self.size - 1)):
            prev_id = self.out_ids.get(j)
            if prev_id is not None and prev_id != id(outputs[j]):
                self.can_defer_do[j] = False
                self.can_defer_ddots = False

    def record_write_grads(self, d_outs, needs_out_grads) -> None:
        for j in range(min(len(d_outs), self.size - 1)):
            if self.can_defer_do[j] and needs_out_grads[j]:
                slot = self.slots[j]
                slot[0] = True
                slot[1] = d_outs[j]
                slot[2].clear()
                slot[3] = False


def _k1_o_tensor(hub: _SimpleHCGroupHub | None, j: int, fallback: torch.Tensor) -> torch.Tensor:
    if hub is None:
        return fallback
    t = hub.k1_outs.get(j)
    if t is None:
        return fallback
    return t if t.is_contiguous() else t.contiguous()


@triton.jit
def _simplehc_proj_bwd_aligned_kernel(
    X, G_SCALED, PROJ, COEFF, D_STREAMS, D_PROJ, M,
    K: tl.constexpr, C: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
    CHUNK_M: tl.constexpr, REVERSE: tl.constexpr,
):
    """Accumulate projection and stream gradients over whole, aligned token tiles."""
    cols = tl.program_id(0) * BK + tl.arange(0, BK)
    c = tl.arange(0, C)
    proj_idx = cols[:, None] * C + c[None, :]
    p = tl.load(PROJ + proj_idx).to(tl.bfloat16)
    dp = tl.zeros((BK, C), tl.float32)
    start = tl.program_id(1) * CHUNK_M * BM
    for i in range(tl.minimum(CHUNK_M, (M - start) // BM)):
        # Consume the most recent base gradients first. End at row zero,
        # where the following group write backward begins its traversal.
        row = start + i * BM
        if REVERSE:
            row = M - BM - row
        rows = row + tl.arange(0, BM)
        idx = rows[:, None] * K + cols[None, :]
        g = tl.load(G_SCALED + rows[:, None] * C + c[None, :])
        x = tl.load(X + idx, eviction_policy="evict_first")
        # The write VJP immediately reads these updated rows. Give
        # them priority over X on the wide K4 projection tiles.
        if REVERSE and (BK == 128 and C == 32):
            grad = tl.load(D_STREAMS + idx, eviction_policy="evict_last")
        else:
            grad = tl.load(D_STREAMS + idx)
        coeff = tl.load(COEFF + rows)
        dp = tl.dot(tl.trans(x), g, acc=dp)
        dx = tl.dot(g, tl.trans(p))
        grad = grad.to(tl.float32) + dx - coeff[:, None] * x.to(tl.float32)
        tl.store(D_STREAMS + idx, grad.to(tl.bfloat16))
    tl.atomic_add(D_PROJ + proj_idx, dp, sem="relaxed")


def _simplehc_proj_backward(x, g_scaled, projection, coeff, d_streams, d_projection):
    """Update the contiguous stream gradient while accumulating d_projection in FP32."""
    m, k = x.shape
    c = projection.shape[1]
    bm = 64
    chunk_m = 24 if m >= 4096 else 4
    if c in (16, 32) and k % 64 == 0 and m % bm == 0 and m * k < 2**31:
        bk = 128 if k >= 6144 and k % 128 == 0 and m >= 4096 else 64
        # Small projections finish before the extra blocks pay for themselves.
        if bk == 64 and m >= 4096 and m * k > (1 << 23) and torch.version.cuda is not None:
            # The narrow tile fits three blocks per SM at 32 channels and
            # four at 16. Balance token tiles across full waves of blocks.
            sms = torch.cuda.get_device_properties(x.device).multi_processor_count
            groups = max(1, sms * (3 if c == 32 else 4) // (k // bk))
            waves = triton.cdiv(m // bm, chunk_m * groups)
            chunk_m = max(4, triton.cdiv(m // bm, waves * groups))
        _simplehc_proj_bwd_aligned_kernel[(k // bk, triton.cdiv(m, bm * chunk_m))](
            x, g_scaled, projection, coeff, d_streams, d_projection, m,
            K=k, C=c, BM=bm, BK=bk, CHUNK_M=chunk_m, REVERSE=m > bm * chunk_m, num_warps=4, num_stages=3,
        )
        return

    bk = 128
    _mhc_bwd_k3_dx_add_dproj_kernel[(triton.cdiv(k, bk), triton.cdiv(m, bm * chunk_m))](
        x, g_scaled, projection, coeff, d_streams, d_projection, m,
        K=k, C=c, BM=bm, BK=bk, BC=max(16, triton.next_power_of_2(c)), CHUNK_M=chunk_m,
        num_warps=4, num_stages=3,
    )


class FastSimpleHCPrepare(torch.autograd.Function):
    """Fused SimpleHC group prepare: RMSNorm+proj + gating+dots + read_base + RMSNorm(base_0)."""

    @staticmethod
    def forward(ctx, streams, projection, alpha, bias, size, hub_box):
        # Backward handles unused outputs explicitly. When all dot gradients
        # are deferred to K1, leave the incoming gradient absent to avoid
        # clearing and summing two redundant buffers.
        ctx.set_materialize_grads(False)
        is_3d = streams.ndim == 3
        is_bcast = is_3d or (not streams.requires_grad and streams.stride(2) == 0)
        if is_bcast:
            if is_3d:
                x = streams if streams.is_contiguous() else streams.contiguous()
                b, t, d = x.shape
                n = projection.shape[0] // d
            else:
                b, t, n, d = streams.shape
                x_slice = streams[:, :, 0, :]
                x = x_slice if x_slice.is_contiguous() else x_slice.contiguous()
            m = b * t
            c = projection.shape[1]
            proj_sum = projection.view(n, d, c).sum(dim=0).contiguous()
            x2d = x.view(m, d)
            rstd = torch.empty(m, device=x.device, dtype=torch.float32)
            pre = torch.empty((b, t, size, n), device=x.device, dtype=torch.float32)
            post = torch.empty((b, t, size, n), device=x.device, dtype=torch.float32)
            dots = torch.empty((b, t, size, size), device=x.device, dtype=torch.float32)
            # The 32-channel gate benefits from smaller tiles while a
            # single wave of 16-row blocks covers the whole projection.
            fuse_gates = size == 2 or (size == 4 and m <= 2048)
            if fuse_gates and n == 4 and m % 64 == 0 and d % 128 == 0:
                bm, warps = (64, 4) if size == 2 else (16, 2)
                raw = torch.empty((m, c), device=x.device, dtype=torch.float32)
                _simplehc_gate_proj_fwd_kernel[(m // bm,)](
                    x2d, proj_sum, alpha, bias, raw, rstd, pre, post, dots, _F32_EPS,
                    WIDTH=d, K_GRP=size, BM=bm, BK=128, num_warps=warps, num_stages=3,
                )
            else:
                bc = max(16, triton.next_power_of_2(c))
                if m >= 64:
                    raw = torch.empty((m, c), device=x.device, dtype=torch.float32)
                    _norm_proj_fwd_1pass_kernel[(triton.cdiv(m, 64), 1)](
                        x2d, proj_sum, raw, rstd, m, _F32_EPS,
                        K=d, C=c, BM=64, BK=128, BC=bc, num_warps=8, num_stages=3,
                    )
                else:
                    bk = 2048 if d >= 2048 else (1024 if d >= 1024 else 256)
                    _rstd_only_kernel[(triton.cdiv(m, 4),)](x2d, rstd, m, _F32_EPS, K=d, ROWS=4, BK=bk)
                    raw = torch.mm(x2d, proj_sum if proj_sum.dtype == torch.bfloat16 else proj_sum.to(torch.bfloat16))

                rows_g = 16
                _simplehc_gating_fwd_kernel[(triton.cdiv(m, rows_g), 1)](
                    raw, rstd, alpha, bias, pre, post, dots, m,
                    N=n, K_GRP=size, K_P2=triton.next_power_of_2(size), ROWS=rows_g, num_warps=2,
                )

            nh0 = torch.empty((b, t, d), device=x.device, dtype=torch.bfloat16)
            rstd0 = torch.empty(m, device=x.device, dtype=torch.float32)
            defer_bases = len(hub_box) > 1 and hub_box[1] and n == 4 and size in (2, 4)
            if defer_bases:
                # Separate views give each correction its own autograd edge.
                # Backward still receives the derivative w.r.t. each rounded
                # base, so the gate and input VJPs stay in prepare backward.
                b1, b2, b3 = x.view_as(x), x.view_as(x), x.view_as(x)
            else:
                b1 = torch.empty_like(nh0) if size >= 2 else nh0
                b2 = torch.empty_like(nh0) if size >= 3 else nh0
                b3 = torch.empty_like(nh0) if size >= 4 else nh0
            bd_rb = triton.next_power_of_2(d)
            rows_rb = 1 if bd_rb >= 1024 else 4
            warps_rb = 4
            _simplehc_read_base_norm0_bcast_fwd_kernel[(triton.cdiv(m, rows_rb), 1)](
                x, pre, nh0, rstd0, b1, b2, b3, m, _F32_EPS,
                N=n, K_GRP=size, D=d, ROWS=rows_rb, BD=bd_rb, DEFER_BASES=defer_bases, num_warps=warps_rb,
            )

            hub = _SimpleHCGroupHub(size, n, dots, can_defer_ddots=(size in (2, 4)))
            if defer_bases:
                hub.broadcast_pre = pre
            hub_box[0] = hub
            ctx.size = size
            ctx.n = n
            ctx.is_bcast = True
            ctx.hub = hub
            ctx.alpha_shape = alpha.shape
            ctx.bias_shape = bias.shape
            ctx.proj_dtype = projection.dtype
            ctx.alpha_dtype = alpha.dtype
            ctx.bias_dtype = bias.dtype
            ctx.save_for_backward(x, proj_sum, alpha, raw, rstd, pre, post, nh0, rstd0)
            streams_view = x[:, :, None, :].expand(b, t, n, d)
            bases_rest = tuple([b1, b2, b3][: size - 1])
            return (streams_view, post, dots, nh0, *bases_rest)

        streams = streams if streams.is_contiguous() else streams.contiguous()
        b, t, n, d = streams.shape
        m = b * t
        k_tot = n * d
        c = projection.shape[1]
        x2d = streams.view(m, k_tot)

        rstd = torch.empty(m, device=streams.device, dtype=torch.float32)
        if n <= 4 and m >= 64:
            raw = torch.empty((m, c), device=streams.device, dtype=torch.float32)
            bc = max(16, triton.next_power_of_2(c))
            _norm_proj_fwd_1pass_kernel[(triton.cdiv(m, 64), 1)](
                x2d, projection, raw, rstd, m, _F32_EPS,
                K=k_tot, C=c, BM=64, BK=128, BC=bc, num_warps=8, num_stages=3,
            )
        else:
            bk = 2048 if k_tot >= 2048 else (1024 if k_tot >= 1024 else 256)
            _rstd_only_kernel[(triton.cdiv(m, 4),)](x2d, rstd, m, _F32_EPS, K=k_tot, ROWS=4, BK=bk)
            proj_bf = projection if projection.dtype == torch.bfloat16 else projection.to(torch.bfloat16)
            raw = torch.mm(x2d, proj_bf)

        pre = torch.empty((b, t, size, n), device=streams.device, dtype=torch.float32)
        post = torch.empty((b, t, size, n), device=streams.device, dtype=torch.float32)
        dots = torch.empty((b, t, size, size), device=streams.device, dtype=torch.float32)
        rows_g = 16
        _simplehc_gating_fwd_kernel[(triton.cdiv(m, rows_g), 1)](
            raw, rstd, alpha, bias, pre, post, dots, m,
            N=n, K_GRP=size, K_P2=triton.next_power_of_2(size), ROWS=rows_g, num_warps=2,
        )

        nh0 = torch.empty((b, t, d), device=streams.device, dtype=torch.bfloat16)
        rstd0 = torch.empty(m, device=streams.device, dtype=torch.float32)
        b1 = torch.empty((b, t, d), device=streams.device, dtype=torch.bfloat16) if size >= 2 else nh0
        b2 = torch.empty((b, t, d), device=streams.device, dtype=torch.bfloat16) if size >= 3 else nh0
        b3 = torch.empty((b, t, d), device=streams.device, dtype=torch.bfloat16) if size >= 4 else nh0
        bd_rb = triton.next_power_of_2(d)
        rows_rb = 1 if bd_rb >= 1024 else 4
        warps_rb = 4
        _simplehc_read_base_norm0_fwd_kernel[(triton.cdiv(m, rows_rb), 1)](
            streams, pre, nh0, rstd0, b1, b2, b3, m, _F32_EPS,
            N=n, K_GRP=size, D=d, ROWS=rows_rb, BD=bd_rb, num_warps=warps_rb,
        )

        hub = _SimpleHCGroupHub(size, n, dots, can_defer_ddots=(n == 4 and size in (2, 4)))
        hub_box[0] = hub
        ctx.size = size
        ctx.n = n
        ctx.is_bcast = False
        ctx.hub = hub
        ctx.alpha_shape = alpha.shape
        ctx.bias_shape = bias.shape
        ctx.proj_dtype = projection.dtype
        ctx.alpha_dtype = alpha.dtype
        ctx.bias_dtype = bias.dtype
        ctx.save_for_backward(streams, projection, alpha, raw, rstd, pre, post, nh0, rstd0)
        bases_rest = tuple([b1, b2, b3][: size - 1])
        return (streams.view_as(streams), post, dots, nh0, *bases_rest)

    @staticmethod
    def backward(ctx, g_streams, d_post, d_dots, g_norm0, *d_bases_rest):
        hub: _SimpleHCGroupHub = ctx.hub
        if ctx.is_bcast:
            x, proj_sum, alpha, raw, rstd, pre, post, nh0, rstd0 = ctx.saved_tensors
            size = ctx.size
            n = ctx.n
            b, t, d = x.shape
            m = b * t
            c = proj_sum.shape[1]

            # In a single group, write_sum returns a shared gradient for every stream.
            gs_bcast = g_streams is None or g_streams.stride(2) == 0
            if g_streams is None:
                gs_c = torch.zeros_like(x)
            elif gs_bcast:
                gs_c = g_streams[:, :, 0, :].contiguous()
            else:
                gs_c = g_streams.contiguous()
            gn0_c = g_norm0 if (g_norm0 is not None and g_norm0.is_contiguous()) else (g_norm0.contiguous() if g_norm0 is not None else torch.zeros_like(nh0))
            d_post_c = d_post if (d_post is not None and d_post.is_contiguous()) else (d_post.contiguous() if d_post is not None else torch.zeros_like(post))
            zero_btd = None
            if size >= 2 and d_bases_rest[0] is not None:
                db1 = d_bases_rest[0] if d_bases_rest[0].is_contiguous() else d_bases_rest[0].contiguous()
            elif size >= 2:
                zero_btd = torch.zeros_like(nh0)
                db1 = zero_btd
            else:
                db1 = nh0
            if size >= 3 and d_bases_rest[1] is not None:
                db2 = d_bases_rest[1] if d_bases_rest[1].is_contiguous() else d_bases_rest[1].contiguous()
            elif size >= 3:
                if zero_btd is None:
                    zero_btd = torch.zeros_like(nh0)
                db2 = zero_btd
            else:
                db2 = nh0
            if size >= 4 and d_bases_rest[2] is not None:
                db3 = d_bases_rest[2] if d_bases_rest[2].is_contiguous() else d_bases_rest[2].contiguous()
            elif size >= 4:
                if zero_btd is None:
                    zero_btd = torch.zeros_like(nh0)
                db3 = zero_btd
            else:
                db3 = nh0

            dx = torch.empty_like(x)
            d_pre = torch.empty((b, t, size, n), device=x.device, dtype=torch.float32)
            bd_k1 = 256 if d >= 256 else 128
            compute_ddots = bool(hub.can_defer_ddots and hub.deferred_ddots_rows)
            if compute_ddots:
                hub.deferred_ddots_rows.clear()
                o0_d = _k1_o_tensor(hub, 0, nh0)
                o1_d = _k1_o_tensor(hub, 1, nh0)
                o2_d = _k1_o_tensor(hub, 2, nh0)
                d_dots_k1 = torch.zeros((b, t, size, size), device=x.device, dtype=torch.float32) if d_dots is not None else torch.empty((b, t, size, size), device=x.device, dtype=torch.float32)
            else:
                o0_d = o1_d = o2_d = nh0
                d_dots_k1 = d_dots if (d_dots is not None and d_dots.is_contiguous()) else (d_dots.contiguous() if d_dots is not None else torch.zeros((b, t, size, size), device=x.device, dtype=torch.float32))
            _simplehc_bwd_k1_bcast_kernel[(triton.cdiv(m, 4), 1)](
                x, gs_c, gn0_c, nh0, rstd0, db1, db2, db3, o0_d, o1_d, o2_d, pre, dx, d_pre, d_dots_k1, m,
                N=n, K_GRP=size, D=d, ROWS=4, BD=bd_k1, COMPUTE_DDOTS=compute_ddots,
                GS_BCAST=gs_bcast, num_warps=4,
            )
            d_dots_c = (d_dots_k1 + d_dots).contiguous() if (compute_ddots and d_dots is not None) else d_dots_k1

            d_all = torch.zeros(d * c + 2 * size + c, device=x.device, dtype=torch.float32)
            d_proj_sub = d_all[: d * c].view(d, c)
            d_alpha_f32 = d_all[d * c : d * c + 2 * size]
            d_bias_f32 = d_all[d * c + 2 * size :]

            g_scaled = torch.empty((m, c), device=x.device, dtype=torch.bfloat16)
            coeff = torch.empty(m, device=x.device, dtype=torch.float32)
            rows_gb = 64 if m >= 4096 else 16
            if n == 4 and size == 4:
                _simplehc_gating_bwd_fast_n4k4_kernel[(triton.cdiv(m, rows_gb), 1)](
                    raw, rstd, alpha, pre, post, d_pre, d_post_c, d_dots_c, g_scaled, coeff, d_alpha_f32,
                    d_bias_f32, m, 1.0 / d,
                    ROWS=rows_gb, num_warps=2,
                )
            else:
                _simplehc_gating_bwd_kernel[(triton.cdiv(m, rows_gb), 1)](
                    raw, rstd, alpha, pre, post, d_pre, d_post_c, d_dots_c, g_scaled, coeff, d_alpha_f32,
                    d_bias_f32, m, 1.0 / d,
                    N=n, K_GRP=size, ROWS=rows_gb, num_warps=2,
                )

            _simplehc_proj_backward(x.view(m, d), g_scaled, proj_sum, coeff, dx.view(m, d), d_proj_sub)

            d_proj_b = d_proj_sub if ctx.proj_dtype == torch.float32 else d_proj_sub.to(ctx.proj_dtype)
            d_proj = d_proj_b.unsqueeze(0).expand(n, d, c).reshape(n * d, c).contiguous()
            d_alpha = d_alpha_f32.view(ctx.alpha_shape) if ctx.alpha_dtype == torch.float32 else d_alpha_f32.view(ctx.alpha_shape).to(ctx.alpha_dtype)
            d_bias = d_bias_f32.view(ctx.bias_shape) if ctx.bias_dtype == torch.float32 else d_bias_f32.view(ctx.bias_shape).to(ctx.bias_dtype)
            return dx if ctx.needs_input_grad[0] else None, d_proj, d_alpha, d_bias, None, None

        streams, projection, alpha, raw, rstd, pre, post, nh0, rstd0 = ctx.saved_tensors
        size = ctx.size
        b, t, n, d = streams.shape
        m = b * t
        k_tot = n * d
        c = projection.shape[1]
        x2d = streams.view(m, k_tot)

        gs_bcast = g_streams is not None and g_streams.ndim == 4 and g_streams.stride(2) == 0
        if gs_bcast:
            gs_s = g_streams[:, :, 0, :]
            gs_c = gs_s if gs_s.is_contiguous() else gs_s.contiguous()
        else:
            gs_c = g_streams if (g_streams is not None and g_streams.is_contiguous()) else (g_streams.contiguous() if g_streams is not None else torch.zeros_like(streams))
        gn0_c = g_norm0 if (g_norm0 is not None and g_norm0.is_contiguous()) else (g_norm0.contiguous() if g_norm0 is not None else torch.zeros_like(nh0))
        d_post_c = d_post if (d_post is not None and d_post.is_contiguous()) else (d_post.contiguous() if d_post is not None else torch.zeros_like(post))

        zero_btd = None
        if size >= 2 and d_bases_rest[0] is not None:
            db1 = d_bases_rest[0] if d_bases_rest[0].is_contiguous() else d_bases_rest[0].contiguous()
        elif size >= 2:
            zero_btd = torch.zeros_like(nh0)
            db1 = zero_btd
        else:
            db1 = nh0
        if size >= 3 and d_bases_rest[1] is not None:
            db2 = d_bases_rest[1] if d_bases_rest[1].is_contiguous() else d_bases_rest[1].contiguous()
        elif size >= 3:
            if zero_btd is None:
                zero_btd = torch.zeros_like(nh0)
            db2 = zero_btd
        else:
            db2 = nh0
        if size >= 4 and d_bases_rest[2] is not None:
            db3 = d_bases_rest[2] if d_bases_rest[2].is_contiguous() else d_bases_rest[2].contiguous()
        elif size >= 4:
            if zero_btd is None:
                zero_btd = torch.zeros_like(nh0)
            db3 = zero_btd
        else:
            db3 = nh0

        d_streams = torch.empty_like(streams)
        d_pre = torch.empty((b, t, size, n), device=streams.device, dtype=torch.float32) if (n == 4 and size in (2, 4)) else torch.zeros((b, t, size, n), device=streams.device, dtype=torch.float32)
        if n == 4 and size == 4 and d >= 128:
            rows_k1, bd_k1, ns_k1 = 8, 128, 3
        else:
            rows_k1, bd_k1, ns_k1 = 4, (256 if d >= 256 else 128), 2
        compute_ddots = bool(hub.can_defer_ddots and hub.deferred_ddots_rows)
        if compute_ddots:
            hub.deferred_ddots_rows.clear()
            o0_d = _k1_o_tensor(hub, 0, nh0)
            o1_d = _k1_o_tensor(hub, 1, nh0)
            o2_d = _k1_o_tensor(hub, 2, nh0)
            d_dots_k1 = torch.zeros((b, t, size, size), device=streams.device, dtype=torch.float32) if d_dots is not None else torch.empty((b, t, size, size), device=streams.device, dtype=torch.float32)
        else:
            o0_d = o1_d = o2_d = nh0
            d_dots_k1 = d_dots if (d_dots is not None and d_dots.is_contiguous()) else (d_dots.contiguous() if d_dots is not None else torch.zeros((b, t, size, size), device=streams.device, dtype=torch.float32))
        _simplehc_bwd_k1_rmsnorm0_dpre_dstreams_kernel[(triton.cdiv(m, rows_k1), 1)](
            streams, gs_c, gn0_c, nh0, rstd0, db1, db2, db3, o0_d, o1_d, o2_d, pre, d_streams, d_pre, d_dots_k1, m,
            N=n, K_GRP=size, D=d, ROWS=rows_k1, BD=bd_k1, GS_BCAST=gs_bcast, COMPUTE_DDOTS=compute_ddots,
            num_warps=4, num_stages=ns_k1,
        )
        d_dots_c = (d_dots_k1 + d_dots).contiguous() if (compute_ddots and d_dots is not None) else d_dots_k1

        d_all = torch.zeros(k_tot * c + 2 * size + c, device=streams.device, dtype=torch.float32)
        d_proj_f32 = d_all[: k_tot * c].view(k_tot, c)
        d_alpha_f32 = d_all[k_tot * c : k_tot * c + 2 * size]
        d_bias_f32 = d_all[k_tot * c + 2 * size :]

        g_scaled = torch.empty((m, c), device=streams.device, dtype=torch.bfloat16)
        coeff = torch.empty(m, device=streams.device, dtype=torch.float32)
        rows_gb = 64 if m >= 4096 else 16
        if n == 4 and size == 4:
            _simplehc_gating_bwd_fast_n4k4_kernel[(triton.cdiv(m, rows_gb), 1)](
                raw, rstd, alpha, pre, post, d_pre, d_post_c, d_dots_c, g_scaled, coeff, d_alpha_f32, d_bias_f32,
                m, 1.0 / k_tot,
                ROWS=rows_gb, num_warps=2,
            )
        else:
            _simplehc_gating_bwd_kernel[(triton.cdiv(m, rows_gb), 1)](
                raw, rstd, alpha, pre, post, d_pre, d_post_c, d_dots_c, g_scaled, coeff, d_alpha_f32, d_bias_f32,
                m, 1.0 / k_tot,
                N=n, K_GRP=size, ROWS=rows_gb, num_warps=2,
            )

        _simplehc_proj_backward(x2d, g_scaled, projection, coeff, d_streams.view(m, k_tot), d_proj_f32)

        d_proj = d_proj_f32 if ctx.proj_dtype == torch.float32 else d_proj_f32.to(ctx.proj_dtype)
        d_alpha = d_alpha_f32.view(ctx.alpha_shape) if ctx.alpha_dtype == torch.float32 else d_alpha_f32.view(ctx.alpha_shape).to(ctx.alpha_dtype)
        d_bias = d_bias_f32.view(ctx.bias_shape) if ctx.bias_dtype == torch.float32 else d_bias_f32.view(ctx.bias_shape).to(ctx.bias_dtype)
        return d_streams, d_proj, d_alpha, d_bias, None, None


class FastSimpleHCCorrNorm(torch.autograd.Function):
    """Fused Eq. 4 correction + RMSNorm. Index zero applies only RMSNorm."""

    @staticmethod
    def forward(ctx, base_a, dots, size, a_idx, hub, *outs):
        base_c = base_a if base_a.is_contiguous() else base_a.contiguous()
        outs_c = tuple(o if o.is_contiguous() else o.contiguous() for o in outs)
        b, t, d = base_c.shape
        m = b * t
        o0 = outs_c[0] if a_idx else base_c
        o1 = outs_c[1] if a_idx >= 2 else o0
        o2 = outs_c[2] if a_idx >= 3 else o0

        nh = torch.empty_like(base_c)
        rstd = torch.empty(m, device=base_c.device, dtype=torch.float32)
        bd = triton.next_power_of_2(d)
        rows = 1 if bd >= 1024 else 4
        warps = 8 if bd >= 1024 else 4
        compact = a_idx == 0 or (hub is not None and hub.compact)
        saved = torch.empty_like(nh) if compact and a_idx else None
        _simplehc_corr_norm_fwd_kernel[(triton.cdiv(m, rows), 1)](
            base_c, dots, o0, o1, o2, nh, rstd, hub.broadcast_pre if hub is not None else None, m, _F32_EPS,
            K_GRP=size, A_IDX=a_idx, D=d, ROWS=rows, BD=bd, num_warps=warps,
            SAVED=saved, enable_fp_fusion=not compact,
            REVERSE=(size == 4 and a_idx >= 2 and 1024 <= d < 2048 and d % 64 == 0
                     and m >= 4096 and m * d + bd < (1 << 31)),
        )
        ctx.size = size
        ctx.a_idx = a_idx
        ctx.hub = hub
        pending = _pending_corr.get()
        ctx.correction = None
        if (
            pending is not None and not pending and hub is not None and size == 4
            and hub.linear_chain and hub.can_defer_ddots and a_idx in (1, 2, 3)
            and 1024 <= d <= 4096 and d % 256 == 0 and m >= 4096 and m % 64 == 0
            and m * d < (1 << 31) and ctx.needs_input_grad[0] and ctx.needs_input_grad[4 + a_idx]
        ):
            ctx.correction = _CorrectionVJP(hub.slots[a_idx - 1], a_idx)
            pending.extend((nh, ctx.correction, rstd, dots))
        # In the compact path reconstruct the FP32 normalized value in
        # backward. For index zero, base_c already holds the RMSNorm input.
        ctx.compact = compact
        norm_input = saved if a_idx else base_c
        ctx.save_for_backward(dots, norm_input if compact else nh, rstd, *outs_c)
        return nh

    @staticmethod
    def backward(ctx, g_norm):
        dots, nh, rstd, *outs = ctx.saved_tensors
        size = ctx.size
        a_idx = ctx.a_idx
        hub: _SimpleHCGroupHub | None = ctx.hub
        gn_c = g_norm if g_norm.is_contiguous() else g_norm.contiguous()
        b, t, d = gn_c.shape
        m = b * t
        o0 = outs[0] if a_idx else nh
        o1 = outs[1] if a_idx >= 2 else o0
        o2 = outs[2] if a_idx >= 3 else o0

        prepared = ctx.correction.take(gn_c) if ctx.correction is not None else None
        d_base = prepared[0] if prepared is not None else torch.empty_like(gn_c)
        bd = triton.next_power_of_2(d)
        rows = 1 if bd >= 1024 else 4
        warps = 4

        need_dots = ctx.needs_input_grad[1]
        defer_ddots = bool(hub is not None and hub.can_defer_ddots and need_dots and ctx.needs_input_grad[0])

        can_defer_all_do = hub is not None and not hub.compact and all(
            (not ctx.needs_input_grad[5 + j]) or (hub.can_defer_do[j] and hub.slots[j][0])
            for j in range(a_idx)
        )

        if can_defer_all_do:
            compute_ddots_here = bool(need_dots and not defer_ddots)
            d_dots = torch.zeros_like(dots) if compute_ddots_here else dots
            prev_j = a_idx - 1
            prev_slot = hub.slots[prev_j]
            use_fused_linear_do = (
                hub.linear_chain
                and ctx.needs_input_grad[5 + prev_j]
                and prev_slot[1] is not None
                and prev_slot[1].is_contiguous()
                and not prev_slot[1].requires_grad
                and all(b_i in prev_slot[2] for b_i in range(a_idx + 1, size))
            )
            if use_fused_linear_do:
                db_n1 = prev_slot[2][a_idx + 1] if a_idx + 1 < size else d_base
                db_n2 = prev_slot[2][a_idx + 2] if a_idx + 2 < size else d_base
                if prepared is not None and not compute_ddots_here:
                    prev_slot[3] = prepared[1]
                else:
                    _simplehc_corr_norm_bwd_fused_do_kernel[(triton.cdiv(m, rows), 1)](
                        gn_c, nh, rstd, dots, o0, o1, o2,
                        d_base, prev_slot[1], db_n1, db_n2, d_dots, m,
                        K_GRP=size, A_IDX=a_idx, D=d, ROWS=rows, BD=bd, COMPUTE_DDOTS=compute_ddots_here, num_warps=warps,
                    )
                    prev_slot[3] = True
                prev_slot[2].clear()
                for j in range(prev_j):
                    if ctx.needs_input_grad[5 + j]:
                        hub.slots[j][2][a_idx] = d_base
            else:
                _simplehc_corr_norm_bwd_db_only_kernel[(triton.cdiv(m, rows), 1)](
                    gn_c, nh, rstd, o0, o1, o2, d_base, d_dots, m,
                    K_GRP=size, A_IDX=a_idx, D=d, ROWS=rows, BD=bd, COMPUTE_DDOTS=compute_ddots_here, num_warps=warps,
                )
                for j in range(a_idx):
                    if ctx.needs_input_grad[5 + j]:
                        hub.slots[j][2][a_idx] = d_base
            if defer_ddots:
                hub.deferred_ddots_rows.add(a_idx)
                if hub.prefix is not None:
                    hub.prefix.bases[a_idx] = weakref.ref(d_base)
            d_dots_ret = d_dots if compute_ddots_here else None
            return (d_base, d_dots_ret, None, None, None, *(None,) * a_idx)

        do0 = torch.empty_like(gn_c) if a_idx else None
        do1 = torch.empty_like(gn_c) if a_idx >= 2 else do0
        do2 = torch.empty_like(gn_c) if a_idx >= 3 else do0
        d_dots = torch.zeros_like(dots) if a_idx else None
        _simplehc_corr_norm_bwd_kernel[(triton.cdiv(m, rows), 1)](
            gn_c, nh, rstd, dots, o0, o1, o2, d_base, do0, do1, do2, d_dots, m,
            K_GRP=size, A_IDX=a_idx, D=d, ROWS=rows, BD=bd, num_warps=warps,
            NATIVE=ctx.compact,
        )
        d_outs = [do0, do1, do2][:a_idx]
        if ctx.compact and hub is not None and hub.linear_chain:
            # Use the write gradient as the accumulator. Keeping its identity
            # lets the existing output hook detect an external gradient branch.
            for j, grad in enumerate(d_outs):
                slot = hub.slots[j]
                if hub.can_defer_do[j] and slot[0] and slot[1] is not None and not slot[1].requires_grad:
                    slot[1].add_(grad)
                    slot[3] = True
                    d_outs[j] = None
        return (d_base, d_dots if need_dots else None, None, None, None, *d_outs)


# Reuse the compiled launchers for the short sequence of raw group kernels.
# Only cache the launch metadata. The stream and tensor arguments are always
# taken from the caller, including when replaying a retained backward graph.
_raw_launchers = {}


_cuda_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def _raw_stream(device):
    if _cuda_raw_stream is not None:
        return _cuda_raw_stream(device.index)
    return torch.cuda.current_stream(device).cuda_stream


def _launch_raw(kernel, grid, tensors, scalars, **opts):
    # Triton 3.3's CUDA launcher accepts device pointers and the full argument
    # list including constexprs. Leave other ABIs and instrumented calls to JIT.
    device = tensors[0].device
    if (
        not triton.__version__.startswith("3.3.") or torch.version.cuda is None
        or getattr(kernel, "pre_run_hooks", None) != [] or torch.compiler.is_compiling()
        or triton.compiler.CompiledKernel.launch_enter_hook is not None
        or triton.compiler.CompiledKernel.launch_exit_hook is not None
        or device.type != "cuda" or device.index != torch.cuda.current_device()
    ):
        kernel[grid](*tensors, *scalars, **opts)
        return
    # Use each pointer for both alignment and launch. No address or stream
    # survives this call, even for cached kernels and captured graphs.
    ptrs, signature = [], []
    for t in tensors:
        if (type(t) is not torch.Tensor and type(t) is not torch.nn.Parameter) or t.device != device:
            kernel[grid](*tensors, *scalars, **opts)
            return
        ptr = t.data_ptr()
        ptrs.append(ptr)
        signature.append((t.dtype, ptr % 16))
    key = (kernel, device, grid, scalars, tuple(opts.items()), tuple(signature))
    launch = _raw_launchers.get(key)
    if launch is None:
        compiled = kernel[grid](*tensors, *scalars, **opts)
        if compiled is not None:
            if len(_raw_launchers) >= 128:
                _raw_launchers.clear()
            dims = grid + (1,) * (3 - len(grid))
            _raw_launchers[key] = (compiled, compiled.run, dims, compiled.function, compiled.packed_metadata)
    else:
        # Call the same launcher as CompiledKernel to preserve scratch allocation.
        _, run, dims, function, metadata = launch
        run(*dims, _raw_stream(device), function, metadata, None, None, None, *ptrs, *scalars)


def _simplehc_stream_tile(n, size, d):
    # Process a complete row per block for two sublayers, avoiding a
    # second pass over the gates and a partially used second block.
    if n == 4 and size == 2 and 512 < d <= 1024:
        return 1, 1024, 4
    return (2, 512, 8) if d >= 512 else (4, (256 if d >= 256 else 128), 4)


# The long-lived residual streams and wide MLP activations often have the
# same size. Keep them apart from the small, short-lived gate allocations.
# Use the native allocator for stream ordering, storage and memory accounting.
_activation_lock = threading.RLock()
_activation_pools = {}


def clear_simplehc_activation_cache():
    """Release idle blocks from the native SimpleHC activation pools.

    Training can reserve up to 1/40 of device memory (at most 3 GiB) per
    CUDA device. Call when switching to other models on a shared device.
    Live activations retain their own storage.
    """
    with _activation_lock:
        _activation_pools.clear()


class _ActivationPool:
    def __init__(self, stream, limit):
        self.stream = stream
        self.pool = torch.cuda.MemPool()
        self.limit = limit
        self.live = weakref.WeakSet()
        self.largest = 0
        self.seen = {}
        self.reserved = 0

    def allocate(self, x, shape, nbytes):
        # Allow enough space even if a smaller activation occupies an
        # entire larger block. Use the default allocator for overflow.
        self.largest = max(nbytes, self.largest)
        with torch.cuda.use_mem_pool(self.pool, x.device):
            y = x.new_empty(shape)
        self.live.add(y.untyped_storage())
        # Count each block at its largest requested size. A split can
        # overestimate usage. Only inspect segments if the bound is reached.
        ptr = y.data_ptr()
        prior = self.seen.get(ptr, 0)
        if nbytes > prior:
            self.seen[ptr] = nbytes
            self.reserved += nbytes - prior
            if self.reserved > self.limit:
                self.reserved = sum(s["total_size"] for s in self.pool.snapshot())
        return y


def _try_pooled_activation(x, shape, nbytes, *, reuse_only):
    """Use the native pool only on its owning stream and within its budget."""
    if not (32 << 20) <= nbytes <= (256 << 20) or nbytes % (2 << 20):
        return None
    if torch.version.cuda is None or not hasattr(getattr(torch.cuda, "MemPool", None), "snapshot"):
        return None
    ctx = getattr(torch.cuda.memory, "MemPoolContext", None)
    if (
        not hasattr(ctx, "active_pool") or ctx.active_pool() is not None
        or torch.cuda.is_current_stream_capturing()
        or torch.cuda.memory.get_allocator_backend() != "native"
    ):
        return None
    with _activation_lock:
        state = _activation_pools.get(x.device)
        # Standalone writes can borrow idle capacity. If there is none,
        # keep batching their allocations in the caller's normal allocator.
        if reuse_only and state is None:
            return None
        stream = torch.cuda.current_stream(x.device).cuda_stream
        if state is not None:
            if state.stream != stream:
                return None
            budget = state.reserved if reuse_only else state.limit
            if (len(state.live) + 1) * max(nbytes, state.largest) > budget:
                return None

        # Checking allocator statistics doesn't synchronize the CUDA stream.
        total = torch.cuda.get_device_properties(x.device).total_memory
        limit = min(3 << 30, total // 40)
        allocated = torch.cuda.memory_stats_as_nested_dict(x.device)["allocated_bytes"]["all"]["current"]
        if total < (32 << 30) or allocated > total - 2 * limit:
            _activation_pools.pop(x.device, None)
            return None
        if state is None:
            state = _activation_pools[x.device] = _ActivationPool(stream, limit)
        try:
            y = state.allocate(x, shape, nbytes)
        except torch.cuda.OutOfMemoryError:
            _activation_pools.pop(x.device, None)
            return None
        if state.reserved > limit:
            _activation_pools.pop(x.device, None)
        return y


def _large_activation(x, shape):
    y = _try_pooled_activation(x, shape, math.prod(shape) * x.element_size(), reuse_only=False)
    return x.new_empty(shape) if y is None else y


# A chain of group writes can keep many large stream tensors alive for
# backward. When consecutive outputs stay live, grow the allocation in
# small batches to amortize cudaMalloc. Only the tensors own the storage.
_write_buffers = threading.local()


def _group_write_buffer(x):
    nbytes = x.numel() * x.element_size()
    cached = _try_pooled_activation(x, x.shape, nbytes, reuse_only=True)
    if cached is not None:
        return cached
    pool_ctx = getattr(torch.cuda.memory, "MemPoolContext", None)
    if (
        not (16 << 20) <= nbytes <= (256 << 20)
        or torch.cuda.is_current_stream_capturing()
        or torch.cuda.memory.get_allocator_backend() != "native"
        or (pool_ctx is not None and pool_ctx.active_pool() is not None)
    ):
        return torch.empty(x.shape, dtype=x.dtype, device=x.device)
    key = (x.device, _raw_stream(x.device), x.dtype, x.shape)
    last = getattr(_write_buffers, "last", None)
    slot, capacity = 0, 1
    older = storage = None
    if last is not None and last[0] == key:
        _, prev, recent, used, size = last
        buf = recent()
        if buf is not None and buf.nbytes() == size * nbytes:
            if used < size:
                older, storage, slot, capacity = prev, buf, used, size
            else:
                older = recent
                if prev is not None and prev() is not None:
                    capacity = min(4, size * 2)

    if storage is None:
        try:
            storage = torch.empty(capacity * x.numel(), device=x.device, dtype=x.dtype).untyped_storage()
        except torch.cuda.OutOfMemoryError:
            if capacity == 1:
                raise
            _write_buffers.last = None
            return torch.empty(x.shape, dtype=x.dtype, device=x.device)
    # Assign each range only once. Separate version counters let autograd
    # detect in-place changes to each output independently of its siblings.
    _write_buffers.last = (key, older, weakref.ref(storage), slot + 1, capacity)
    return torch.empty(0, device=x.device, dtype=x.dtype).set_(storage, slot * x.numel(), x.shape)


def _join_raw_grads(x):
    # On large vectors another traversal for the BF16 gradient addition
    # costs more than routing the two edges to a shared autograd node.
    return x.numel() >= (20 << 20) and x.shape[-1] % 256 == 0


def _write_product(x, out, *, join=False):
    """Find a direct broadcast product or base + product without unpacking saved tensors."""
    if type(x) is not torch.Tensor or type(out) is not torch.Tensor or torch.compiler.is_compiling():
        return None
    fn = out.grad_fn
    if fn is None:
        return None
    edges = fn.next_functions if fn.name() == "AddBackward0" else ((fn, 0),)
    for node, _ in edges:
        if not join and isinstance(node, _RawScale._backward_cls) and node.product[0]() is x:
            return node.product
        if join and isinstance(node, _RawProduct._backward_cls) and node.write_input is not None:
            alias = node.write_input
            if (
                alias.grad_fn.product[0]() is x and alias.shape == x.shape and x.requires_grad
                and x.is_contiguous() and alias.data_ptr() == x.data_ptr()
            ):
                node.write_input = None
                return alias
    return None


class FastSimpleHCGroupWrite(torch.autograd.Function):
    """Fused Eq. 5 deferred group write-back."""

    @staticmethod
    def forward(ctx, streams_pass, post, size, hub, *outs):
        is_bcast = streams_pass.ndim == 4 and streams_pass.stride(2) == 0
        outs_c = tuple(o if o.is_contiguous() else o.contiguous() for o in outs)
        b, t, n, d = streams_pass.shape
        m = b * t
        o0 = outs_c[0]
        o1 = outs_c[1] if size >= 2 else o0
        o2 = outs_c[2] if size >= 3 else o0
        o3 = outs_c[3] if size >= 4 else o0

        if hub is None and any(ctx.needs_input_grad):
            y = _group_write_buffer(streams_pass)
        else:
            y = torch.empty((b, t, n, d), device=streams_pass.device, dtype=streams_pass.dtype)
        rows_w, bd_w, warps_w = _simplehc_stream_tile(n, size, d)
        if is_bcast:
            x_slice = streams_pass[:, :, 0, :]
            x_c = x_slice if x_slice.is_contiguous() else x_slice.contiguous()
            _simplehc_group_write_bcast_fwd_kernel[(triton.cdiv(m, rows_w), triton.cdiv(d, bd_w))](
                x_c, post, o0, o1, o2, o3, y, m,
                N=n, K_GRP=size, D=d, ROWS=rows_w, BD=bd_w, num_warps=warps_w,
            )
        else:
            s_c = streams_pass if streams_pass.is_contiguous() else streams_pass.contiguous()
            _launch_raw(
                _simplehc_group_write_fwd_kernel, (triton.cdiv(m, rows_w), triton.cdiv(d, bd_w)),
                (s_c, post, o0, o1, o2, o3, y), (m, n, size, d, rows_w, bd_w), num_warps=warps_w,
            )
        ctx.size = size
        ctx.hub = hub
        ctx.product = ctx.write_input = None
        if hub is None and n == 4 and size == 2 and d % 256 == 0 and m * n * d < (1 << 31):
            if (
                not torch.compiler.is_compiling() and type(o0) is torch.Tensor
                and isinstance(o0.grad_fn, _RawScale._backward_cls) and o0.output_nr == 1
            ):
                ctx.product = o0.grad_fn.product
                ctx.write_input = weakref.ref(o0)
            else:
                ctx.product = _write_product(o0, o1)
        ctx.save_for_backward(post, *outs_c)
        return y

    @staticmethod
    def backward(ctx, g_out):
        post, *outs = ctx.saved_tensors
        size = ctx.size
        hub: _SimpleHCGroupHub | None = ctx.hub
        g_c = g_out if g_out.is_contiguous() else g_out.contiguous()
        b, t, n, d = g_c.shape
        m = b * t
        o0 = outs[0]
        o1 = outs[1] if size >= 2 else o0
        o2 = outs[2] if size >= 3 else o0
        o3 = outs[3] if size >= 4 else o0

        do0 = torch.empty_like(o0)
        do1 = torch.empty_like(o0) if size >= 2 else do0
        do2 = torch.empty_like(o0) if size >= 3 else do0
        do3 = torch.empty_like(o0) if size >= 4 else do0
        d_post = torch.empty_like(post) if (n == 4 and size in (2, 4)) else torch.zeros_like(post)

        rows_wb, bd_wb = (4, 256) if d >= 256 else (4, 128)
        warps_wb = 4
        if n == 4 and size == 2:
            # A single warp can reduce a stream without a CTA barrier.
            rows_wb, warps_wb = 1, 1
        product = ctx.product
        scale = product[1]() if product is not None else None
        join = ctx.write_input is not None
        if (
            scale is not None and not torch.is_grad_enabled() and (ctx.write_input if join else product[0])() is o0
            and scale.is_contiguous() and scale.shape == (b, t, 1) and not scale.is_neg()
            and scale.device == o0.device and scale.dtype == o0.dtype == torch.bfloat16
            and type(g_c) is torch.Tensor and not g_c.is_neg() and not torch.is_inference_mode_enabled()
            and o0.is_contiguous() and o1.is_contiguous() and not o0.is_neg() and not o1.is_neg()
        ):
            ds, dx = torch.empty_like(scale), torch.empty_like(o0)
            _launch_raw(
                _raw_write_scale_bwd, (m,), (g_c, post, o0, o1, do0, do1, d_post, scale, ds, dx),
                (d, 4 * m * d <= (48 << 20), join), num_warps=1, num_stages=1,
            )
            # An addition forwards dO1 unchanged. A hook or an extra
            # contribution can replace it or change its version in place.
            do1._simplehc_product = (
                product, weakref.ref(do1), do1._version, _raw_stream(o0.device), ds, dx,
                (weakref.ref(do0), do0._version) if join else None,
            )
        else:
            _launch_raw(
                _simplehc_group_write_bwd_kernel, (triton.cdiv(m, rows_wb), 1),
                (g_c, post, o0, o1, o2, o3, do0, do1, do2, do3, d_post),
                (m, n, size, d, rows_wb, bd_wb), num_warps=warps_wb,
            )
        d_outs = (do0, do1, do2, do3)[:size]
        if hub is not None:
            hub.record_write_grads(d_outs, ctx.needs_input_grad[4 : 4 + size])
        return (g_c, d_post, None, None, *d_outs)


class FastSimpleHCGroupWriteSum(torch.autograd.Function):
    """Final-group fused Eq. 5 write-back + stream sum returning BF16 [B, T, D]."""

    @staticmethod
    def forward(ctx, streams_pass, post, size, hub, *outs):
        b, t, n, d = streams_pass.shape
        is_bcast = streams_pass.stride(2) == 0
        s_c = (streams_pass[:, :, 0, :] if is_bcast else streams_pass).contiguous()
        outs_c = tuple(o if o.is_contiguous() else o.contiguous() for o in outs)
        m = b * t
        o0 = outs_c[0]
        o1 = outs_c[1] if size >= 2 else o0
        o2 = outs_c[2] if size >= 3 else o0
        o3 = outs_c[3] if size >= 4 else o0

        y_sum = torch.empty((b, t, d), device=s_c.device, dtype=s_c.dtype)
        # Load the post gates only once per token on wide rows.
        rows_w, bd_w, warps_w = (1, triton.next_power_of_2(d), 8) if d >= 512 else (4, 256 if d >= 256 else 128, 4)
        _simplehc_group_write_sum_fwd_kernel[(triton.cdiv(m, rows_w), triton.cdiv(d, bd_w))](
            s_c, post, o0, o1, o2, o3, y_sum, m,
            N=n, K_GRP=size, D=d, ROWS=rows_w, BD=bd_w, IS_BCAST=is_bcast, num_warps=warps_w,
        )
        ctx.size = size
        ctx.n = n
        ctx.hub = hub
        ctx.save_for_backward(post, *outs_c)
        return y_sum

    @staticmethod
    def backward(ctx, g_sum):
        post, *outs = ctx.saved_tensors
        size = ctx.size
        n = ctx.n
        hub: _SimpleHCGroupHub | None = ctx.hub
        gs_c = g_sum if g_sum.is_contiguous() else g_sum.contiguous()
        b, t, d = gs_c.shape
        m = b * t
        o0 = outs[0]
        o1 = outs[1] if size >= 2 else o0
        o2 = outs[2] if size >= 3 else o0
        o3 = outs[3] if size >= 4 else o0

        do0 = torch.empty_like(o0)
        do1 = torch.empty_like(o0) if size >= 2 else do0
        do2 = torch.empty_like(o0) if size >= 3 else do0
        do3 = torch.empty_like(o0) if size >= 4 else do0
        d_post = torch.empty_like(post)

        # Keep two warps per token and one token per block for the post reductions.
        rows_wb, bd_wb, warps_wb = (1, 512, 2) if d >= 512 else (4, 256 if d >= 256 else 128, 4)
        _simplehc_group_write_sum_bwd_kernel[(triton.cdiv(m, rows_wb), 1)](
            gs_c, post, o0, o1, o2, o3, do0, do1, do2, do3, d_post, m,
            N=n, K_GRP=size, D=d, ROWS=rows_wb, BD=bd_wb, num_warps=warps_wb,
        )
        d_outs = (do0, do1, do2, do3)[:size]
        if hub is not None:
            hub.record_write_grads(d_outs, ctx.needs_input_grad[4 : 4 + size])
        g_exp_view = gs_c[:, :, None, :].expand(b, t, n, d)
        return (g_exp_view, d_post, None, None, *d_outs)


def can_use_simplehc_fast_triton(
    streams: torch.Tensor,
    projection: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    size: int,
) -> bool:
    if not (is_cuda_bf16(streams) and streams.ndim in (3, 4) and size in (1, 2, 3, 4)):
        return False
    if projection.ndim != 2 or streams.shape[-1] == 0 or streams.device.index != torch.cuda.current_device():
        return False
    if streams.ndim == 4:
        b, t, n, d = streams.shape
    else:
        b, t, d = streams.shape
        if projection.shape[0] % d != 0:
            return False
        n = projection.shape[0] // d
    if n not in (2, 4, 8) or d % 64 != 0 or d > 4096 or b * t == 0:
        return False
    return (
        all(
            param.device == streams.device and param.is_contiguous()
            and param.dtype in (torch.float32, torch.bfloat16)
            for param in (projection, alpha, bias)
        )
        and alpha.numel() == 2 * size
        and bias.numel() == 2 * size * n
        and projection.shape == (n * d, 2 * size * n)
    )


class _CompactRead(torch.autograd.Function):
    """Gate an already normalized projection and contract four streams into contiguous bases.

    Sigmoids, dot products and the gate VJP accumulate in FP32. Only
    the operand of a BF16 contraction takes on the activation dtype.
    """

    @staticmethod
    def forward(ctx, streams, logits, alpha, bias, size):
        b, t, n, d = streams.shape
        m = b * t
        pre = logits.new_empty((b, t, size, n), dtype=torch.float32)
        post = torch.empty_like(pre)
        dots = pre.new_empty((b, t, size, size))
        _simplehc_gating_fwd_kernel[(triton.cdiv(m, 16),)](
            logits, None, alpha, bias, pre, post, dots, m, n, size, triton.next_power_of_2(size), 16,
            num_warps=2, enable_fp_fusion=False,
        )
        bases = tuple(streams.new_empty((b, t, d)) for _ in range(size))
        weights = pre.to(streams.dtype)
        _simplehc_read_base_raw_fwd_kernel[(m, triton.cdiv(d, 512))](
            streams, weights, *bases, *([None] * (4 - size)), m, n, size, d, 1, 512, num_warps=2,
        )
        ctx.save_for_backward(streams, logits, alpha, pre, post, weights)
        ctx.bias_shape = bias.shape
        return post, dots, *bases

    @staticmethod
    def backward(ctx, dpost, ddots, *dbases):
        streams, logits, alpha, pre, post, weights = ctx.saved_tensors
        b, t, n, d = streams.shape
        m = b * t
        size = len(dbases)
        # The residual is a separate autograd edge. Use zero for its
        # contribution here. Each K1 thread reads and writes its own ds.
        ds = torch.zeros_like(streams)
        dp = torch.empty_like(pre) if size == 2 else torch.zeros_like(pre)
        bases = tuple(db.contiguous() for db in dbases)
        _simplehc_bwd_k1_raw_kernel[(m,)](
            streams, ds, *bases, *([None] * (4 - size)), weights, ds, dp,
            m, n, size, d, 1, 256, num_warps=1,
        )
        grad = torch.empty_like(logits)
        da = torch.zeros_like(alpha)
        db = pre.new_zeros(ctx.bias_shape)
        _simplehc_raw_gating_bwd_kernel[(triton.cdiv(m, 16),)](
            logits, None, alpha, pre, post, dp, dpost.contiguous(), ddots.contiguous(),
            grad, None, da, db, m, 1., 16, size, num_warps=1,
        )
        return ds, grad, da, db, None


def _compact_prepare(streams, projection, alpha, bias, size, n, linear):
    if streams.ndim == 3:
        streams = streams.unsqueeze(2).expand(-1, -1, n, -1)
    streams = streams.contiguous()
    b, t, _, d = streams.shape
    flat = FastSimpleHCCorrNorm.apply(streams.view(b, t, n * d), None, size, 0, None).view(b * t, n * d)
    logits = torch.mm(flat, projection.to(flat.dtype))
    post, dots, b0, *rest = _CompactRead.apply(streams, logits, alpha, bias, size)
    hub = _SimpleHCGroupHub(size, n, dots, can_defer_ddots=False)
    hub.compact = True
    hub.linear_chain = linear
    norm = FastSimpleHCCorrNorm.apply(b0, None, size, 0, None)
    return norm, (streams, post, dots, size, tuple(rest), hub)


def _compact_write(streams, post, outputs, hub):
    hub.verify_write_outputs(outputs)
    return FastSimpleHCGroupWrite.apply(streams, post.to(streams.dtype), len(outputs), hub, *outputs)


def simplehc_group_prepare_fast(
    streams: torch.Tensor,
    projection: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    size: int,
    *,
    linear: bool = False,
    _defer_bases: bool = False,
):
    if not can_use_simplehc_fast_triton(streams, projection, alpha, bias, size):
        raise ValueError("fused simplehc_group_prepare preconditions not met")
    # A narrow projection grid with fewer than one wave has little
    # parallelism. For native BF16 contractions preserve the separate
    # normalization, projection and residual rounding boundaries here.
    if (
        not torch.is_autocast_enabled("cuda") and size in (2, 4)
        and alpha.dtype == bias.dtype == torch.float32 and torch.version.cuda is not None
    ):
        n = projection.shape[0] // streams.shape[-1]
        m = streams.shape[0] * streams.shape[1]
        if (
            n == 4 and n * streams.shape[-1] <= 4096
            and m < 16 * torch.cuda.get_device_properties(streams.device).multi_processor_count
        ):
            return _compact_prepare(streams, projection, alpha, bias, size, n, linear)
    hub_box = [None, linear and _defer_bases]
    streams_pass, post, dots, nh0, *bases_rest = FastSimpleHCPrepare.apply(
        streams, projection, alpha, bias, size, hub_box
    )
    if hub_box[0] is not None:
        hub_box[0].linear_chain = bool(linear)
    state = (streams_pass, post, dots, size, tuple(bases_rest), hub_box[0])
    return nh0, state


def _check_outputs(streams, outputs, count):
    b, t, _, d = streams.shape
    if streams.device.index != torch.cuda.current_device():
        raise ValueError("SimpleHC state must be on the active CUDA device")
    if len(outputs) != count:
        raise ValueError(f"expected {count} SimpleHC sublayer outputs, got {len(outputs)}")
    for out in outputs:
        if not is_cuda_bf16(out) or out.shape != (b, t, d) or out.device != streams.device:
            raise ValueError("SimpleHC outputs must match the streams' [B, T, D] shape, device and dtype")


def simplehc_corr_norm_fast(state, a_idx: int, outputs):
    streams_pass, _post, dots, size, bases_rest, hub = state
    if not 1 <= a_idx < size:
        raise ValueError("invalid SimpleHC correction index")
    _check_outputs(streams_pass, outputs, a_idx)
    # Only the explicitly linear API guarantees a single consumer per correction.
    # A general graph can visit the same row twice, with different outputs or
    # gradients. Return each edge to autograd instead of overwriting a hook slot.
    if hub is not None and not hub.linear_chain and not hub.compact:
        hub = None
    if hub is not None and hub.linear_chain:
        for j, out in enumerate(outputs):
            hub.register_output(j, out)
    return FastSimpleHCCorrNorm.apply(bases_rest[a_idx - 1], dots, size, a_idx, hub, *outputs)


def simplehc_group_write_fast(state, outputs):
    streams_pass, post, _dots, size, _bases_rest, hub = state
    _check_outputs(streams_pass, outputs, size)
    if hub is not None and hub.compact:
        return _compact_write(streams_pass, post, outputs, hub)
    if hub is not None:
        hub.verify_write_outputs(outputs)
    elif (
        size == 2 and torch.is_grad_enabled() and not torch.compiler.is_compiling()
        and type(outputs[0]) is torch.Tensor and _join_raw_grads(outputs[0])
    ):
        # Route the direct use of the first output through the product
        # node so its two gradients can be accumulated there.
        alias = _write_product(*outputs, join=True)
        if alias is not None:
            outputs = (alias, outputs[1])
    return FastSimpleHCGroupWrite.apply(streams_pass, post, size, hub, *outputs)


def simplehc_group_write_sum_fast(state, outputs):
    streams_pass, post, _dots, size, _bases_rest, hub = state
    _check_outputs(streams_pass, outputs, size)
    if hub is not None and hub.compact:
        return _compact_write(streams_pass, post, outputs, hub).sum(dim=2)
    if hub is not None:
        hub.verify_write_outputs(outputs)
    return FastSimpleHCGroupWriteSum.apply(streams_pass, post, size, hub, *outputs)


_SM90_MMA = r"""
__device__ __forceinline__ float2 widen(unsigned v) {
    return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
}

__device__ __forceinline__ unsigned narrow(float a, float b) {
    unsigned v;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(v) : "f"(b), "f"(a));
    return v;
}

__device__ __forceinline__ void mma(float* f, unsigned a, unsigned b, unsigned c,
                                    unsigned d, unsigned u, unsigned v) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(f[0]), "+f"(f[1]), "+f"(f[2]), "+f"(f[3])
        : "r"(a), "r"(b), "r"(c), "r"(d), "r"(u), "r"(v));
}

"""


_BOUNDARY_SOURCE = _SM90_MMA + r"""
__device__ __forceinline__ uint4 read_y(unsigned addr) {
    uint4 a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(addr) : "memory");
    return a;
}

// Use the same base-2 exponential and division as tl.sigmoid.
__device__ __forceinline__ float sigmoid(float x) {
    float z;
    asm("ex2.approx.f32 %0,%1;" : "=f"(z) : "f"(-x * 0x1.715476p+0f));
    asm("div.full.f32 %0,%1,%2;" : "=f"(z) : "f"(1.f), "f"(1.f + z));
    return z;
}

extern "C" __global__ __launch_bounds__(128, 4)
void gate_mma(const uint4* __restrict__ X, const float4* __restrict__ post,
              const uint4* __restrict__ O0, const uint4* __restrict__ O1,
              const uint4* __restrict__ O2, const uint4* __restrict__ O3,
              const uint4* __restrict__ W, const float* alpha, const float* bias,
              uint4* __restrict__ Y, unsigned* raw, float* rstd, float* pre_next,
              float* post_next, float* dots, long long rows) {
    constexpr int KN = 4*K_NEXT;
    const int t = threadIdx.x, w = t / 32, lane = t % 32, m = blockIdx.x * 16, r = t / 8;
    // The last tile can have fewer than 16 tokens. Keep the entire
    // warp active for the MMA and shuffles, but only publish live rows.
    const int token = !TAIL || m+r < rows ? m+r : m;
    __shared__ __align__(128) uint4 ys[2][4][128];
    __shared__ __align__(8) float norm[16], result[16][2*KN];
    float4 gates[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) gates[i] = post[4*token + i];
    float z[4] = {}, ssq = 0;
    const int row = token*(D/8) + t%8;
    const int xrow = token*4*(D/8) + t%8;
    const int ar = lane % 16;
    const int ax = ar*8 + ((ar%8) ^ (lane/16));
    unsigned yaddr = (unsigned)__cvta_generic_to_shared(&ys[0][0][ax]);

    // Eight lanes load a full 128-byte line for each input. All four
    // residual streams reuse the same four sublayer outputs.
    uint4 s[4], o[4];
    auto fill = [&](int c) {
        o[0] = O0[row+c];
        o[1] = O1[row+c];
        o[2] = O2[row+c];
        o[3] = O3[row+c];
        #pragma unroll
        for (int j = 0; j < 4; j++) s[j] = X[BCAST ? row+c : xrow+c+j*(D/8)];
    };
    fill(0);
    #pragma unroll 1
    for (int tile = 0; tile < D/64; tile++) {
        int col = tile*8;
        uint4 wt[8];
        // Unconditional loads keep the prefetch schedule uniform. For
        // 16 projection channels the second pair of warps hits the same lines.
        const int wt_lane = K_NEXT == 4 ? t : t % 64;
        #pragma unroll
        for (int k = 0; k < 8; k++) wt[k] = W[(tile*8 + k)*(K_NEXT*32) + wt_lane];
        float2 a[4][4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            #pragma unroll
            for (int k = 0; k < 4; k++)
                a[i][k] = widen(reinterpret_cast<unsigned*>(&o[i])[k]);
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            uint4 y;
            float sum = 0;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float2 v = widen(reinterpret_cast<unsigned*>(&s[j])[k]);
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    float c = reinterpret_cast<float*>(&gates[i])[j];
                    v.x += a[i][k].x * c;
                    v.y += a[i][k].y * c;
                }
                unsigned bv = narrow(v.x, v.y);
                reinterpret_cast<unsigned*>(&y)[k] = bv;
                float2 h = widen(bv);
                sum += h.x * h.x;
                sum += h.y * h.y;
            }
            // Swizzle each row by its index to avoid bank conflicts in ldmatrix.
            ys[tile%2][j][t ^ (r%8)] = y;
            if (!TAIL || m+r < rows) Y[xrow + col + j*(D/8)] = y;
            #pragma unroll
            for (int b = 4; b; b >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, b);
            ssq += sum;
        }
        // Overlap the next input loads with this projection. The two
        // shared buffers let us use just one barrier per tile.
        if (tile + 1 < D/64) fill(col + 8);
        __syncthreads();
        if (K_NEXT == 4 || w < K_NEXT) {
            unsigned addr = yaddr + (tile%2)*sizeof(ys[0]);
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                // Each warp owns eight output columns for all sixteen rows.
                // Consume both halves of each stream in the original K order.
                uint4 b = wt[k];
                unsigned start = addr + (k/2)*sizeof(ys[0][0]);
                uint4 a0 = read_y(start ^ ((k%2)*64));
                uint4 a1 = read_y(start ^ ((k%2)*64 + 32));
                mma(z, a0.x, a0.y, a0.z, a0.w, b.x, b.y);
                mma(z, a1.x, a1.y, a1.z, a1.w, b.z, b.w);
            }
        }
    }
    if (t%8 == 0) norm[r] = rsqrtf(ssq*(1.f/(4*D)) + 0x1p-23f);
    if (K_NEXT == 4 || w < K_NEXT) {
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            int rr = lane/4 + i*8, c = w*8 + (lane%4)*2;
            unsigned b = narrow(z[2*i], z[2*i+1]);
            if (!TAIL || m+rr < rows) raw[(m+rr)*KN + c/2] = b;
            *reinterpret_cast<float2*>(&result[rr][c]) = widen(b);
        }
    }
    __syncthreads();
    if (t < 16 && (!TAIL || m+t < rows)) rstd[m+t] = norm[t];
    #pragma unroll
    for (int i = 0; i < K_NEXT/2; i++) {
        int rr = t/KN + i*8, c = t%KN;
        float p = sigmoid(result[rr][c] * norm[rr] * alpha[c/4] + bias[c]);
        float q = 2.f * sigmoid(result[rr][c+KN] * norm[rr] * alpha[K_NEXT+c/4] + bias[c+KN]);
        if (!TAIL || m+rr < rows) {
            pre_next[(m+rr)*KN + c] = p;
            post_next[(m+rr)*KN + c] = q;
        }
        #pragma unroll
        for (int j = 0; j < K_NEXT; j++) {
            float v = p * __shfl_sync(0xffffffff, q, j*4 + c%4, KN);
            v += __shfl_xor_sync(0xffffffff, v, 2);
            v += __shfl_xor_sync(0xffffffff, v, 1);
            if (c%4 == 0 && (!TAIL || m+rr < rows))
                dots[((m+rr)*K_NEXT + c/4)*K_NEXT + j] = v;
        }
    }
}
"""


@triton.jit
def _pack_boundary_proj(W, OUT, D: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    # Cast and pack the two k16 fragments for each lane in a single pass.
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tile = idx // (256*C)
    stream = (idx // (64*C)) % 4
    half = (idx // (32*C)) % 2
    col = (idx // 32) % C
    lane = (idx // 8) % 4
    row = stream * D + tile * 64 + half * 32 + (idx % 8 // 2) * 8 + lane * 2 + idx % 2
    tl.store(OUT + idx, tl.load(W + row * C + col).to(tl.bfloat16))


@lru_cache(None)
def _boundary_plan(device, d, bcast, k, tail):
    if torch.cuda.get_device_capability(device) != (9, 0):
        return None
    try:
        import cupy
        from cupy.cuda.compiler import CompileException
    except (ImportError, OSError, RuntimeError):
        return None
    try:
        opts = ("-std=c++17", f"-DD={d}", f"-DBCAST={int(bcast)}", f"-DK_NEXT={k}", f"-DTAIL={int(tail)}")
        kernel = cupy.RawKernel(_BOUNDARY_SOURCE, "gate_mma", options=opts)
        kernel.compile()
    except (CompileException, OSError, RuntimeError):
        return None
    return kernel, cupy.cuda.ExternalStream


def _write_and_project(x, post, o0, o1, o2, o3, proj, alpha, bias, y, raw, rstd, pre_n, post_n, dots, bcast):
    m, d = rstd.numel(), x.shape[-1]
    if (
        torch.version.cuda is None or m < 512 or m * 4 * d >= (1 << 31)
        or d % 64 or proj.shape[1] not in (16, 32) or alpha.dtype != torch.float32 or bias.dtype != torch.float32
        or any(t.data_ptr() % 16 for t in (x, post, o0, o1, o2, o3))
    ):
        return False
    plan = _boundary_plan(x.device, d, bcast, proj.shape[1] // 8, m % 16 != 0)
    if plan is None:
        return False
    kernel, stream_type = plan
    packed = torch.empty_like(proj, dtype=torch.bfloat16)
    _pack_boundary_proj[(proj.numel() // 256,)](
        proj, packed, D=d, C=proj.shape[1], BLOCK=256, num_warps=2,
    )
    args = (x, post, o0, o1, o2, o3, packed, alpha, bias, y, raw, rstd, pre_n, post_n, dots)
    stream = stream_type(torch.cuda.current_stream().cuda_stream)
    kernel((triton.cdiv(m, 16),), (128,), tuple(t.data_ptr() for t in args) + (m,), stream=stream)
    return True


class FastSimpleHCGroupWriteAndPrepareNext(torch.autograd.Function):
    """Cross-group fused boundary: group_write_fwd(g-1) + norm_proj_fwd(g) + gating_fwd(g) + read_base_norm0(g)."""

    @staticmethod
    def forward(ctx, streams_prev, post_prev, proj_next, alpha_next, bias_next, next_size, prev_hub, next_hub_box, o0, o1, o2, o3):
        # Backward handles unused outputs explicitly. When all dot gradients
        # are deferred to K1, leave the incoming gradient absent to avoid
        # clearing and summing two redundant buffers.
        ctx.set_materialize_grads(False)
        is_bcast = streams_prev.ndim == 4 and streams_prev.stride(2) == 0
        b, t, n, d = streams_prev.shape
        if is_bcast:
            x_slice = streams_prev[:, :, 0, :]
            s_prev = x_slice if x_slice.is_contiguous() else x_slice.contiguous()
        else:
            s_prev = streams_prev if streams_prev.is_contiguous() else streams_prev.contiguous()
        o0_c = o0 if o0.is_contiguous() else o0.contiguous()
        o1_c = o1 if o1.is_contiguous() else o1.contiguous()
        o2_c = o2 if o2.is_contiguous() else o2.contiguous()
        o3_c = o3 if o3.is_contiguous() else o3.contiguous()
        m = b * t
        c_next = 2 * next_size * n

        out_streams = s_prev.new_empty((b, t, n, d))
        raw_next = torch.empty((m, c_next), device=s_prev.device, dtype=torch.bfloat16)
        rstd_next = torch.empty(m, device=s_prev.device, dtype=torch.float32)
        pre_next = torch.empty((b, t, next_size, n), device=s_prev.device, dtype=torch.float32)
        post_next = torch.empty((b, t, next_size, n), device=s_prev.device, dtype=torch.float32)
        dots_next = torch.empty((b, t, next_size, next_size), device=s_prev.device, dtype=torch.float32)

        if not _write_and_project(
            s_prev, post_prev, o0_c, o1_c, o2_c, o3_c, proj_next, alpha_next, bias_next,
            out_streams, raw_next, rstd_next, pre_next, post_next, dots_next, is_bcast,
        ):
            proj_bf16 = proj_next if proj_next.dtype == torch.bfloat16 else proj_next.to(torch.bfloat16)
            bm, bd = 16, 64
            _simplehc_gw_normproj_gating_fwd_kernel[(triton.cdiv(m, bm), 1)](
                s_prev, post_prev, o0_c, o1_c, o2_c, o3_c, proj_bf16, alpha_next, bias_next, out_streams, raw_next,
                rstd_next, pre_next, post_next, dots_next, m, _F32_EPS,
                D=d, K_NEXT=next_size, BM=bm, BD=bd, IS_BCAST=is_bcast, num_warps=4, num_stages=5,
            )

        nh0_next = torch.empty((b, t, d), device=s_prev.device, dtype=s_prev.dtype)
        rstd0_next = torch.empty(m, device=s_prev.device, dtype=torch.float32)
        b1 = torch.empty((b, t, d), device=s_prev.device, dtype=s_prev.dtype) if next_size >= 2 else nh0_next
        b2 = torch.empty((b, t, d), device=s_prev.device, dtype=s_prev.dtype) if next_size >= 3 else nh0_next
        b3 = torch.empty((b, t, d), device=s_prev.device, dtype=s_prev.dtype) if next_size >= 4 else nh0_next
        bd_rb = triton.next_power_of_2(d)
        rows_rb = 1 if bd_rb >= 1024 else 4
        _simplehc_read_base_norm0_fwd_kernel[(triton.cdiv(m, rows_rb), 1)](
            out_streams, pre_next, nh0_next, rstd0_next, b1, b2, b3, m, _F32_EPS,
            N=n, K_GRP=next_size, D=d, ROWS=rows_rb, BD=bd_rb,
            REVERSE=(n == 4 and next_size == 4 and 1024 <= d < 2048 and d % 64 == 0
                     and m >= 4096 and m * n * d + bd_rb < (1 << 31)),
            num_warps=4,
        )

        next_hub = _SimpleHCGroupHub(next_size, n, dots_next, can_defer_ddots=(n == 4 and next_size in (2, 4)))
        next_hub.from_boundary = True
        if (
            prev_hub is not None and prev_hub.internal and next_size == n == 4 and m >= 4096 and m % 64 == 0
            and 1024 <= d <= 3072 and d % 512 == 0 and m * 4 * d < (1 << 31)
            and torch.version.cuda is not None and torch.cuda.get_device_capability(s_prev.device) == (9, 0)
        ):
            next_hub.prefix = _BoundaryPrefix(out_streams, pre_next, rstd0_next)
        next_hub_box[0] = next_hub
        # Only the module's private, single-consumer intermediate states
        # can move the post gradient across this edge. Its derivative
        # uses exactly the same G that is passed through to the last group.
        if (
            prev_hub is not None and prev_hub.internal and prev_hub.from_boundary
            and prev_hub.linear_chain and prev_hub.can_defer_ddots and all(prev_hub.can_defer_do[:3])
            and o3.requires_grad and m >= 4096 and 1024 <= d <= 4096 and d % 512 == 0
            and m * 4 * d < (1 << 31) and torch.version.cuda is not None
            and torch.cuda.get_device_capability(s_prev.device) == (9, 0)
        ):
            prev_hub.k1_outs[3] = o3_c.detach()
        ctx.next_size = next_size
        ctx.prev_hub = prev_hub
        ctx.next_hub = next_hub
        ctx.alpha_shape = alpha_next.shape
        ctx.bias_shape = bias_next.shape
        ctx.proj_dtype = proj_next.dtype
        ctx.alpha_dtype = alpha_next.dtype
        ctx.bias_dtype = bias_next.dtype
        ctx.save_for_backward(
            post_prev, o0_c, o1_c, o2_c, o3_c,
            out_streams, proj_next, alpha_next, raw_next, rstd_next, pre_next, post_next, nh0_next, rstd0_next,
        )
        bases_rest = tuple([b1, b2, b3][: next_size - 1])
        return (out_streams.view_as(out_streams), post_next, dots_next, nh0_next, *bases_rest)

    @staticmethod
    def backward(ctx, g_streams_next, d_post_next, d_dots_next, g_norm0_next, *d_bases_rest):
        (
            post_prev, o0, o1, o2, o3,
            out_streams, proj_next, alpha_next, raw_next, rstd_next, pre_next, post_next, nh0_next, rstd0_next,
        ) = ctx.saved_tensors
        size = ctx.next_size
        prev_hub: _SimpleHCGroupHub | None = ctx.prev_hub
        next_hub: _SimpleHCGroupHub = ctx.next_hub
        b, t, n, d = out_streams.shape
        m = b * t
        k_tot = n * d
        c = proj_next.shape[1]
        x2d = out_streams.view(m, k_tot)

        gs_bcast = g_streams_next is not None and g_streams_next.ndim == 4 and g_streams_next.stride(2) == 0
        if gs_bcast:
            gs_s = g_streams_next[:, :, 0, :]
            gs_c = gs_s if gs_s.is_contiguous() else gs_s.contiguous()
        else:
            gs_c = g_streams_next if (g_streams_next is not None and g_streams_next.is_contiguous()) else (g_streams_next.contiguous() if g_streams_next is not None else torch.zeros_like(out_streams))
        gn0_c = g_norm0_next if (g_norm0_next is not None and g_norm0_next.is_contiguous()) else (g_norm0_next.contiguous() if g_norm0_next is not None else torch.zeros_like(nh0_next))
        paired = 3 in next_hub.k1_outs
        if paired:
            if gs_bcast:
                gs_c = g_streams_next.contiguous()
        else:
            d_post_c = d_post_next if (d_post_next is not None and d_post_next.is_contiguous()) else (d_post_next.contiguous() if d_post_next is not None else torch.zeros_like(post_next))

        zero_btd = None
        if size >= 2 and d_bases_rest[0] is not None:
            db1 = d_bases_rest[0] if d_bases_rest[0].is_contiguous() else d_bases_rest[0].contiguous()
        elif size >= 2:
            zero_btd = torch.zeros_like(nh0_next)
            db1 = zero_btd
        else:
            db1 = nh0_next
        if size >= 3 and d_bases_rest[1] is not None:
            db2 = d_bases_rest[1] if d_bases_rest[1].is_contiguous() else d_bases_rest[1].contiguous()
        elif size >= 3:
            if zero_btd is None:
                zero_btd = torch.zeros_like(nh0_next)
            db2 = zero_btd
        else:
            db2 = nh0_next
        if size >= 4 and d_bases_rest[2] is not None:
            db3 = d_bases_rest[2] if d_bases_rest[2].is_contiguous() else d_bases_rest[2].contiguous()
        elif size >= 4:
            if zero_btd is None:
                zero_btd = torch.zeros_like(nh0_next)
            db3 = zero_btd
        else:
            db3 = nh0_next

        partial = None
        if paired and next_hub.prefix is not None and d_dots_next is None:
            partial = next_hub.prefix.take(
                out_streams, gs_c, gn0_c, nh0_next, rstd0_next, db1, db2, db3,
                *(next_hub.k1_outs[j] for j in range(3)), pre_next, next_hub.k1_outs[3],
            )
        if partial is not None:
            offset, d_streams_mid, d_pre_next, d_dots_k1, d_post_c = partial
        else:
            offset = 0
            d_streams_mid = torch.empty_like(out_streams)
            d_pre_next = torch.empty_like(pre_next)
            if paired:
                d_post_c = torch.empty_like(post_next)
        if n == 4 and size == 4 and d >= 128:
            rows_k1, bd_k1, ns_k1 = 8, 128, 3
        else:
            rows_k1, bd_k1, ns_k1 = 4, (256 if d >= 256 else 128), 2
        compute_ddots = bool(next_hub.can_defer_ddots and next_hub.deferred_ddots_rows)
        if compute_ddots:
            next_hub.deferred_ddots_rows.clear()
            o0_d = _k1_o_tensor(next_hub, 0, nh0_next)
            o1_d = _k1_o_tensor(next_hub, 1, nh0_next)
            o2_d = _k1_o_tensor(next_hub, 2, nh0_next)
            if partial is None:
                d_dots_k1 = torch.zeros((b, t, size, size), device=out_streams.device, dtype=torch.float32) if d_dots_next is not None else torch.empty((b, t, size, size), device=out_streams.device, dtype=torch.float32)
        else:
            o0_d = o1_d = o2_d = nh0_next
            d_dots_k1 = d_dots_next if (d_dots_next is not None and d_dots_next.is_contiguous()) else (d_dots_next.contiguous() if d_dots_next is not None else torch.zeros((b, t, size, size), device=out_streams.device, dtype=torch.float32))

        if paired:
            # Even if sublayer gradients are pruned, the four original
            # outputs are needed by dPost. Ignore unused dDot entries.
            if not compute_ddots:
                o0_d, o1_d, o2_d = (_k1_o_tensor(next_hub, i, nh0_next) for i in range(3))
            _simplehc_paired_k1_kernel[(m - offset,)](
                out_streams, gs_c, gn0_c, nh0_next, rstd0_next, db1, db2, db3, o0_d, o1_d, o2_d,
                pre_next, d_streams_mid, d_pre_next, d_dots_k1 if compute_ddots else None, next_hub.k1_outs[3], d_post_c,
                D=d, BD=256, V=8, offset=offset, num_warps=1, num_stages=1, maxnreg=160,
            )
        else:
            _simplehc_bwd_k1_rmsnorm0_dpre_dstreams_kernel[(triton.cdiv(m, rows_k1), 1)](
                out_streams, gs_c, gn0_c, nh0_next, rstd0_next, db1, db2, db3, o0_d, o1_d, o2_d, pre_next, d_streams_mid, d_pre_next, d_dots_k1, m,
                N=n, K_GRP=size, D=d, ROWS=rows_k1, BD=bd_k1, GS_BCAST=gs_bcast, COMPUTE_DDOTS=compute_ddots,
                num_warps=4, num_stages=ns_k1,
            )
        d_dots_c = (d_dots_k1 + d_dots_next).contiguous() if (compute_ddots and d_dots_next is not None) else d_dots_k1

        d_all = torch.zeros(k_tot * c + 2 * size + c, device=out_streams.device, dtype=torch.float32)
        d_proj_f32 = d_all[: k_tot * c].view(k_tot, c)
        d_alpha_f32 = d_all[k_tot * c : k_tot * c + 2 * size]
        d_bias_f32 = d_all[k_tot * c + 2 * size :]

        g_scaled = torch.empty((m, c), device=out_streams.device, dtype=torch.bfloat16)
        coeff = torch.empty(m, device=out_streams.device, dtype=torch.float32)
        rows_gb = 64 if m >= 4096 else 16
        if n == 4 and size == 4:
            _simplehc_gating_bwd_fast_n4k4_kernel[(triton.cdiv(m, rows_gb), 1)](
                raw_next, rstd_next, alpha_next, pre_next, post_next, d_pre_next, d_post_c, d_dots_c, g_scaled,
                coeff, d_alpha_f32, d_bias_f32, m, 1.0 / k_tot,
                ROWS=rows_gb, num_warps=2,
            )
        else:
            _simplehc_gating_bwd_kernel[(triton.cdiv(m, rows_gb), 1)](
                raw_next, rstd_next, alpha_next, pre_next, post_next, d_pre_next, d_post_c, d_dots_c, g_scaled,
                coeff, d_alpha_f32, d_bias_f32, m, 1.0 / k_tot,
                N=n, K_GRP=size, ROWS=rows_gb, num_warps=2,
            )

        _simplehc_proj_backward(x2d, g_scaled, proj_next, coeff, d_streams_mid.view(m, k_tot), d_proj_f32)

        do0 = torch.empty_like(o0)
        do1 = torch.empty_like(o0)
        do2 = torch.empty_like(o0)
        do3 = torch.empty_like(o0)
        if prev_hub is not None and 3 in prev_hub.k1_outs:
            _simplehc_write_do_kernel[(m * (d // 512),)](
                d_streams_mid, post_prev, do0, do1, do2, do3, d, 512, num_warps=4,
            )
            d_post_prev = None
        else:
            d_post_prev = torch.empty_like(post_prev)
            rows_wb, bd_wb = (4, 256) if d >= 256 else (4, 128)
            _simplehc_group_write_bwd_kernel[(triton.cdiv(m, rows_wb), 1)](
                d_streams_mid, post_prev, o0, o1, o2, o3, do0, do1, do2, do3, d_post_prev, m,
                N=4, K_GRP=4, D=d, ROWS=rows_wb, BD=bd_wb, num_warps=4,
            )
        if prev_hub is not None:
            prev_hub.record_write_grads((do0, do1, do2, do3), ctx.needs_input_grad[8:12])
            if prev_hub.prefix is not None:
                prev_hub.prefix.upstream = weakref.ref(d_streams_mid)

        d_proj_next = d_proj_f32 if ctx.proj_dtype == torch.float32 else d_proj_f32.to(ctx.proj_dtype)
        d_alpha_next = d_alpha_f32.view(ctx.alpha_shape) if ctx.alpha_dtype == torch.float32 else d_alpha_f32.view(ctx.alpha_shape).to(ctx.alpha_dtype)
        d_bias_next = d_bias_f32.view(ctx.bias_shape) if ctx.bias_dtype == torch.float32 else d_bias_f32.view(ctx.bias_shape).to(ctx.bias_dtype)
        return (
            d_streams_mid, d_post_prev,
            d_proj_next, d_alpha_next, d_bias_next, None, None, None,
            do0, do1, do2, do3,
        )


def simplehc_group_write_and_prepare_next_fast(
    prev_state,
    prev_outputs,
    next_projection: torch.Tensor,
    next_alpha: torch.Tensor,
    next_bias: torch.Tensor,
    next_size: int,
    *,
    linear: bool = False,
):
    streams_prev, post_prev, _dots_prev, prev_size, _bases_prev, prev_hub = prev_state
    if not can_use_simplehc_fast_triton(streams_prev, next_projection, next_alpha, next_bias, next_size):
        raise ValueError("fused SimpleHC next-group preconditions not met")
    _check_outputs(streams_prev, prev_outputs, prev_size)
    if (
        prev_size == 4
        and not (prev_hub is not None and prev_hub.compact)
        and next_size in (2, 4)
        and streams_prev.ndim == 4
        and streams_prev.shape[2] == 4
        and streams_prev.shape[3] >= 64
        and streams_prev.shape[3] % 64 == 0
        and streams_prev.shape[0] * streams_prev.shape[1] >= 64
    ):
        if prev_hub is not None:
            prev_hub.verify_write_outputs(prev_outputs)
        next_hub_box = [None]
        streams_pass, post_next, dots_next, nh0_next, *bases_rest = FastSimpleHCGroupWriteAndPrepareNext.apply(
            streams_prev, post_prev,
            next_projection, next_alpha, next_bias, next_size, prev_hub, next_hub_box,
            prev_outputs[0], prev_outputs[1], prev_outputs[2], prev_outputs[3],
        )
        if next_hub_box[0] is not None:
            next_hub_box[0].linear_chain = bool(linear)
        next_state = (streams_pass, post_next, dots_next, next_size, tuple(bases_rest), next_hub_box[0])
        return nh0_next, next_state
    streams = simplehc_group_write_fast(prev_state, prev_outputs)
    return simplehc_group_prepare_fast(streams, next_projection, next_alpha, next_bias, next_size, linear=linear)




@triton.jit
def _simplehc_read_base_raw_fwd_kernel(
    STREAMS, PRE, B0, B1, B2, B3,
    M, N: tl.constexpr, K_GRP: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fused raw read_base without pre-RMSNorm (for sublayers with learned RMSNorm, e.g. MoE)."""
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
        for a in tl.static_range(K_GRP):
            p0 = tl.load(PRE + rows * (K_GRP * 4) + a * 4 + 0, mask=live, other=0.0)[:, None]
            p1 = tl.load(PRE + rows * (K_GRP * 4) + a * 4 + 1, mask=live, other=0.0)[:, None]
            p2 = tl.load(PRE + rows * (K_GRP * 4) + a * 4 + 2, mask=live, other=0.0)[:, None]
            p3 = tl.load(PRE + rows * (K_GRP * 4) + a * 4 + 3, mask=live, other=0.0)[:, None]
            ba = (p0 * s0 + p1 * s1 + p2 * s2 + p3 * s3).to(tl.bfloat16)
            if a == 0:
                tl.store(B0 + rows[:, None] * D + cols[None, :], ba, mask=mask)
            elif a == 1:
                tl.store(B1 + rows[:, None] * D + cols[None, :], ba, mask=mask)
            elif a == 2:
                tl.store(B2 + rows[:, None] * D + cols[None, :], ba, mask=mask)
            elif a == 3:
                tl.store(B3 + rows[:, None] * D + cols[None, :], ba, mask=mask)
    else:
        for a in tl.static_range(K_GRP):
            acc = tl.zeros((ROWS, BD), dtype=tl.float32)
            for j in tl.static_range(N):
                sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                pj = tl.load(PRE + rows * (K_GRP * N) + a * N + j, mask=live, other=0.0)[:, None]
                acc += pj * sj
            ba = acc.to(tl.bfloat16)
            if a == 0:
                tl.store(B0 + rows[:, None] * D + cols[None, :], ba, mask=mask)
            elif a == 1:
                tl.store(B1 + rows[:, None] * D + cols[None, :], ba, mask=mask)
            elif a == 2:
                tl.store(B2 + rows[:, None] * D + cols[None, :], ba, mask=mask)
            elif a == 3:
                tl.store(B3 + rows[:, None] * D + cols[None, :], ba, mask=mask)


@triton.jit
def _simplehc_bwd_k1_raw_kernel(
    STREAMS, G_STREAMS, DB0, DB1, DB2, DB3, PRE, D_STREAMS, DPRE,
    M, N: tl.constexpr, K_GRP: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fused K1 backward for raw prepare (no RMSNorm0): d_pre and d_streams = g_streams + pre^T @ d_base."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    if N == 4 and K_GRP == 2:
        pr00 = tl.load(PRE + rows * 8 + 0, mask=live, other=0.0)[:, None]
        pr01 = tl.load(PRE + rows * 8 + 1, mask=live, other=0.0)[:, None]
        pr02 = tl.load(PRE + rows * 8 + 2, mask=live, other=0.0)[:, None]
        pr03 = tl.load(PRE + rows * 8 + 3, mask=live, other=0.0)[:, None]
        pr10 = tl.load(PRE + rows * 8 + 4, mask=live, other=0.0)[:, None]
        pr11 = tl.load(PRE + rows * 8 + 5, mask=live, other=0.0)[:, None]
        pr12 = tl.load(PRE + rows * 8 + 6, mask=live, other=0.0)[:, None]
        pr13 = tl.load(PRE + rows * 8 + 7, mask=live, other=0.0)[:, None]
        p00 = tl.zeros((ROWS,), dtype=tl.float32); p01 = tl.zeros((ROWS,), dtype=tl.float32)
        p02 = tl.zeros((ROWS,), dtype=tl.float32); p03 = tl.zeros((ROWS,), dtype=tl.float32)
        p10 = tl.zeros((ROWS,), dtype=tl.float32); p11 = tl.zeros((ROWS,), dtype=tl.float32)
        p12 = tl.zeros((ROWS,), dtype=tl.float32); p13 = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            db0 = tl.load(DB0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            db1 = tl.load(DB1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

            s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p00 += tl.sum(db0 * s0, axis=1); p10 += tl.sum(db1 * s0, axis=1)
            ds0 = tl.load(G_STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) + pr00 * db0 + pr10 * db1
            tl.store(D_STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], ds0.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

            s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p01 += tl.sum(db0 * s1, axis=1); p11 += tl.sum(db1 * s1, axis=1)
            ds1 = tl.load(G_STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) + pr01 * db0 + pr11 * db1
            tl.store(D_STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], ds1.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

            s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p02 += tl.sum(db0 * s2, axis=1); p12 += tl.sum(db1 * s2, axis=1)
            ds2 = tl.load(G_STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) + pr02 * db0 + pr12 * db1
            tl.store(D_STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], ds2.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

            s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            p03 += tl.sum(db0 * s3, axis=1); p13 += tl.sum(db1 * s3, axis=1)
            ds3 = tl.load(G_STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32) + pr03 * db0 + pr13 * db1
            tl.store(D_STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], ds3.to(tl.bfloat16), mask=mask, cache_modifier=".cs")

        tl.store(DPRE + rows * 8 + 0, p00, mask=live); tl.store(DPRE + rows * 8 + 1, p01, mask=live)
        tl.store(DPRE + rows * 8 + 2, p02, mask=live); tl.store(DPRE + rows * 8 + 3, p03, mask=live)
        tl.store(DPRE + rows * 8 + 4, p10, mask=live); tl.store(DPRE + rows * 8 + 5, p11, mask=live)
        tl.store(DPRE + rows * 8 + 6, p12, mask=live); tl.store(DPRE + rows * 8 + 7, p13, mask=live)
    else:
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            db0 = tl.load(DB0 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            if K_GRP >= 2:
                db1 = tl.load(DB1 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            if K_GRP >= 3:
                db2 = tl.load(DB2 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            if K_GRP >= 4:
                db3 = tl.load(DB3 + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            for j in tl.static_range(N):
                sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                dsj = tl.load(G_STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                tl.atomic_add(DPRE + rows * (K_GRP * N) + 0 * N + j, tl.sum(db0 * sj, axis=1), mask=live)
                dsj += tl.load(PRE + rows * (K_GRP * N) + 0 * N + j, mask=live, other=0.0)[:, None] * db0
                if K_GRP >= 2:
                    tl.atomic_add(DPRE + rows * (K_GRP * N) + 1 * N + j, tl.sum(db1 * sj, axis=1), mask=live)
                    dsj += tl.load(PRE + rows * (K_GRP * N) + 1 * N + j, mask=live, other=0.0)[:, None] * db1
                if K_GRP >= 3:
                    tl.atomic_add(DPRE + rows * (K_GRP * N) + 2 * N + j, tl.sum(db2 * sj, axis=1), mask=live)
                    dsj += tl.load(PRE + rows * (K_GRP * N) + 2 * N + j, mask=live, other=0.0)[:, None] * db2
                if K_GRP >= 4:
                    tl.atomic_add(DPRE + rows * (K_GRP * N) + 3 * N + j, tl.sum(db3 * sj, axis=1), mask=live)
                    dsj += tl.load(PRE + rows * (K_GRP * N) + 3 * N + j, mask=live, other=0.0)[:, None] * db3
                tl.store(D_STREAMS + (rows[:, None] * N + j) * D + cols[None, :], dsj.to(tl.bfloat16), mask=mask)


@triton.jit
def _simplehc_raw_dpre_kernel(
    X, DB0, DB1, DPRE, M, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Compute both raw gate gradients without materializing a partial stream gradient."""
    # Finish with the rows that the stream gradient kernel consumes first.
    pid = tl.num_programs(0) - 1 - tl.program_id(0)
    rows = pid.to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    for j in tl.static_range(4):
        dp0 = tl.zeros((ROWS,), tl.float32)
        dp1 = tl.zeros((ROWS,), tl.float32)
        for start in tl.static_range(0, D, BD):
            cols = start + tl.arange(0, BD)
            mask = live[:, None] & (cols[None, :] < D)
            off = rows[:, None] * D + cols[None, :]
            db0 = tl.load(DB0 + off, mask, 0.).to(tl.float32)
            db1 = tl.load(DB1 + off, mask, 0.).to(tl.float32)
            x = tl.load(X + (4 * rows[:, None] + j) * D + cols[None, :], mask, 0.).to(tl.float32)
            dp0 += tl.sum(x * db0, axis=1)
            dp1 += tl.sum(x * db1, axis=1)
        tl.store(DPRE + rows * 8 + j, dp0, live)
        tl.store(DPRE + rows * 8 + 4 + j, dp1, live)


@triton.jit
def _simplehc_raw_dx_dproj_kernel(
    X, GS, DB0, DB1, PRE, G_SCALED, PROJ, COEFF, DX, DPROJ,
    M, D: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr, CHUNK: tl.constexpr, ALIGNED: tl.constexpr,
    STRIPE: tl.constexpr,
):
    """Accumulate residual, base and projection gradients in one stream write."""
    # Consecutive CTAs reuse the same DB tiles across the four streams.
    pid = tl.program_id(0)
    j = pid % 4
    d = (pid // 4) * BD + tl.arange(0, BD)
    k = j * D + d
    c = tl.arange(0, 16)
    w = tl.load(PROJ + k[:, None] * 16 + c[None, :]).to(tl.bfloat16)
    dp = tl.zeros((BD, 16), tl.float32)
    tile = tl.program_id(1) if ALIGNED else tl.program_id(1).to(tl.int64)
    # Interleave the row blocks of neighboring CTAs. The first iterations
    # consume rows still in L2 from the reverse dPre pass. Across a stripe
    # each row contributes to exactly one FP32 projection accumulator.
    start = (tile // STRIPE) * (BM * CHUNK * STRIPE) + (tile % STRIPE) * BM
    for i in range(CHUNK):
        rows = start + i * (BM * STRIPE) + tl.arange(0, BM)
        live = tl.full((BM,), 1, tl.int1) if ALIGNED else rows < M
        off = rows[:, None] * (4 * D) + k[None, :]
        base = rows[:, None] * D + d[None, :]
        g = tl.load(G_SCALED + rows[:, None] * 16 + c[None, :], live[:, None], 0.)
        x = tl.load(X + off, live[:, None], 0., eviction_policy="evict_first")
        dp += tl.dot(tl.trans(x), g)
        du = tl.dot(g, tl.trans(w))
        coeff = tl.load(COEFF + rows, live, 0.)
        p0 = tl.load(PRE + rows * 8 + j, live, 0.)
        p1 = tl.load(PRE + rows * 8 + 4 + j, live, 0.)
        db0 = tl.load(DB0 + base, live[:, None], 0.).to(tl.float32)
        db1 = tl.load(DB1 + base, live[:, None], 0.).to(tl.float32)
        # Large tiles only read the residual gradient once. Bypass L1 so
        # neighboring stream tiles can reuse the two base gradients there.
        if ALIGNED and CHUNK >= 16:
            gs = tl.load(GS + off, cache_modifier=".cg").to(tl.float32)
        else:
            gs = tl.load(GS + off, live[:, None], 0., eviction_policy="evict_first").to(tl.float32)
        # Preserve the BF16 rounding of the original stream gradient store.
        cur = (gs + p0[:, None] * db0 + p1[:, None] * db1).to(tl.bfloat16)
        out = cur.to(tl.float32) + du - coeff[:, None] * x.to(tl.float32)
        tl.store(DX + off, out.to(tl.bfloat16), live[:, None])
    tl.atomic_add(DPROJ + k[:, None] * 16 + c[None, :], dp, sem="relaxed")


@triton.jit
def _simplehc_raw_gating_bwd_kernel(
    RAW, RSTD, ALPHA, PRE, POST, DPRE, DPOST, DDOTS,
    G_SCALED, COEFF, DALPHA, DBIAS, M, INV_K, ROWS: tl.constexpr, K: tl.constexpr,
):
    """Vectorize the raw and compact gating derivatives across four streams."""
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    r = tl.full((ROWS,), 1., tl.float32) if RSTD is None else tl.load(RSTD + rows, live, 0.)
    j = tl.arange(0, 4)
    off = rows[:, None] * (4 * K) + j[None, :]
    dot = tl.zeros((ROWS, 4), tl.float32)
    for a in tl.static_range(K):
        idx = off + a * 4
        p = tl.load(PRE + idx, live[:, None], 0.)
        q = tl.load(POST + idx, live[:, None], 0.)
        dp = tl.load(DPRE + idx, live[:, None], 0.)
        if RSTD is None:
            # Compact bases use BF16 weights and return BF16 weight gradients.
            dp = dp.to(tl.bfloat16).to(tl.float32)
        dq = tl.load(DPOST + idx, live[:, None], 0.)
        # Raw prepare exposes the entire dots matrix, including the diagonal.
        for b in tl.static_range(K):
            dab = tl.load(DDOTS + rows * (K * K) + K * a + b, live, 0.)
            dba = tl.load(DDOTS + rows * (K * K) + K * b + a, live, 0.)
            dp += dab[:, None] * tl.load(POST + off + b * 4, live[:, None], 0.)
            dq += dba[:, None] * tl.load(PRE + off + b * 4, live[:, None], 0.)
        dup = dp * p * (1. - p)
        duq = dq * q * (1. - 0.5 * q)
        dlp = dup * tl.load(ALPHA + a).to(tl.float32)
        dlq = duq * tl.load(ALPHA + a + K).to(tl.float32)
        col = a * 4 + j
        raw_off = rows[:, None] * (8 * K) + col[None, :]
        lp = tl.load(RAW + raw_off, live[:, None], 0.).to(tl.float32) * r[:, None]
        lq = tl.load(RAW + raw_off + (4 * K), live[:, None], 0.).to(tl.float32) * r[:, None]
        tl.store(G_SCALED + raw_off, dlp * r[:, None], live[:, None])
        tl.store(G_SCALED + raw_off + (4 * K), dlq * r[:, None], live[:, None])
        dot += dlp * lp + dlq * lq
        # These independent reductions are read only after kernel completion.
        tl.atomic_add(DBIAS + col, tl.sum(dup, axis=0), sem="relaxed")
        tl.atomic_add(DBIAS + col + 4 * K, tl.sum(duq, axis=0), sem="relaxed")
        tl.atomic_add(DALPHA + a, tl.sum(dup * lp), sem="relaxed")
        tl.atomic_add(DALPHA + a + K, tl.sum(duq * lq), sem="relaxed")
    if COEFF is not None:
        tl.store(COEFF + rows, (r * r * INV_K) * tl.sum(dot, axis=1), live)


@triton.jit
def _simplehc_gate_proj_fwd_kernel(
    X, W, ALPHA, BIAS, RAW, RSTD, PRE, POST, DOTS,
    EPS, WIDTH: tl.constexpr, K_GRP: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
):
    """RMS projection and gating for aligned four-stream groups, including broadcast inputs."""
    KN: tl.constexpr = K_GRP * 4
    C: tl.constexpr = 2 * KN
    KK: tl.constexpr = K_GRP * K_GRP
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    c = tl.arange(0, C)
    ssq = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, C), tl.float32)
    for start in range(0, WIDTH, BK):
        k = start + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * WIDTH + k[None, :], eviction_policy="evict_first")
        w = tl.load(W + k[:, None] * C + c[None, :]).to(tl.bfloat16)
        xf = x.to(tl.float32)
        ssq += tl.sum(xf * xf, axis=1)
        acc = tl.dot(x, w, acc=acc)
    r = tl.rsqrt(ssq * (1.0 / WIDTH) + EPS)
    tl.store(RSTD + rows, r)
    tl.store(RAW + rows[:, None] * C + c[None, :], acc)
    z = acc * r[:, None]
    a = tl.load(ALPHA + c // 4).to(tl.float32)
    b = tl.load(BIAS + c).to(tl.float32)
    gates = tl.sigmoid(z * a[None, :] + b[None, :])
    pre, q = tl.split(tl.permute(tl.reshape(gates, (BM, 2, KN)), (0, 2, 1)))
    post = q * 2.
    off = rows[:, None] * KN + tl.arange(0, KN)[None, :]
    tl.store(PRE + off, pre)
    tl.store(POST + off, post)
    p = tl.reshape(pre, (BM, K_GRP, 4))
    h = tl.reshape(post, (BM, K_GRP, 4))
    dots = tl.sum(p[:, :, None, :] * h[:, None, :, :], axis=3)
    tl.store(DOTS + rows[:, None] * KK + tl.arange(0, KK)[None, :], tl.reshape(dots, (BM, KK)))


# Each warp keeps 32 features of the four streams for 16 tokens. The two
# eight-column MMA fragments are the pre and post projections. Splitting
# the contraction between warps leaves the input in registers for both
# base reads, eliminating a second global load of all four streams.
_RAW_READ_SOURCE = _SM90_MMA + r"""
__device__ __forceinline__ int swizzle(int off) {
    // Map the eight row addresses of each ldmatrix to separate banks.
    return off ^ ((off >> 2) & 4) ^ ((off >> 5) & 1);
}
extern "C" __global__ __launch_bounds__(NW * 32)
void raw_gate_read(const uint4* X, const uint4* W, const float* alpha, const float* bias,
                   float* raw, float* rstd, float* pre, float* post, float* dots,
                   uint4* B0, uint4* B1, int rows) {
    constexpr int D = NW * 32;
    const int t = threadIdx.x, lane = t % 32, w = t / 32, r = lane / 4, q = lane % 4;
    extern __shared__ uint4 cache[];
    __shared__ __align__(16) float partial[NW][16][16], norm[NW][16], p[16][8];

    // Keep the BF16 projection on chip for every tile processed by this SM.
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int index = j * D + t;
#if FP32_WEIGHTS
        auto weights = reinterpret_cast<const float4*>(W);
        float4 a = weights[2*index], b = weights[2*index + 1];
        cache[swizzle(index)] = make_uint4(
            narrow(a.x, a.y), narrow(a.z, a.w), narrow(b.x, b.y), narrow(b.z, b.w));
#else
        cache[swizzle(index)] = W[index];
#endif
    }
    __syncthreads();

    // Each pair of warps copies complete 128-byte lines. Swap the two
    // 64-byte halves on odd rows to avoid bank conflicts on the MMA read.
    auto prefetch = [&](int start) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int row = (t / 8) % 8;
                auto src = X + ((start + row + i*8) * 4 + j) * (D/8) + (t/64)*8 + t%8;
                auto dst = cache + (8 + j*2 + i) * D + (t ^ ((t >> 1) & 4));
                unsigned addr = (unsigned)__cvta_generic_to_shared(dst);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    // Finish at the start of B0 so the first sublayer can reuse its rows in L2.
    const int stride = int(gridDim.x) * 16;
    const int first = rows - 16 - int(blockIdx.x) * 16;
    prefetch(first);
    for (int m = first; m >= 0; m -= stride) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        int dst = (w/2)*64 + r*8 + ((w%2) ^ (r%2))*4 + q;
        uint4 x[4][2];
        float acc[2][4] = {}, rms[2] = {};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            // Each group of four lanes covers two rows of 32 packed BF16 values.
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                uint4 a = cache[(8 + j*2 + i) * D + dst];
                x[j][i] = a;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 v = widen(reinterpret_cast<unsigned*>(&a)[k]);
                    rms[i] += v.x * v.x + v.y * v.y;
                }
            }
            uint4 a = x[j][0], b = x[j][1];
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                uint4 wt;
                // Order columns of W to match the lane-local feature permutation.
                int k_frag = (lane % 8) / 2 * 8 + 2 * (lane / 8) + lane % 2;
                auto ptr = cache + swizzle(((j * NW + w) * 32 + k_frag) * 2 + n);
                unsigned addr = (unsigned)__cvta_generic_to_shared(ptr);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" :
                    "=r"(wt.x), "=r"(wt.y), "=r"(wt.z), "=r"(wt.w) : "r"(addr));
                mma(acc[n], a.x, b.x, a.y, b.y, wt.x, wt.y);
                mma(acc[n], a.z, b.z, a.w, b.w, wt.z, wt.w);
            }
        }

        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            float f = rms[i];
            f += __shfl_xor_sync(0xffffffff, f, 2);
            f += __shfl_xor_sync(0xffffffff, f, 1);
            if (q == 0) norm[w][r + 8*i] = f;
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                float2 pair = make_float2(acc[n][2*i], acc[n][2*i+1]);
                *reinterpret_cast<float2*>(&partial[w][r + i*8][8*n + 2*q]) = pair;
            }
        }
        __syncthreads();

        if (t < 256) {
            // One half warp per token computes all 16 gates and the full 2x2 dots.
            int row = t / 16, c = t % 16;
            float z = 0, s = 0;
            #pragma unroll
            for (int k = 0; k < NW; ++k) {
                z += partial[k][row][c];
                s += norm[k][row];
            }
            float inv = rsqrtf(s * (1.f / (4 * D)) + 0x1p-23f);
            raw[m * 16 + t] = z;
            if (c == 0) rstd[m + row] = inv;
            float gate = (c < 8 ? 1.f : 2.f) / (1.f + __expf(-(z * inv * alpha[c/4] + bias[c])));
            if (c < 8) {
                p[row][c] = gate;
                pre[(m + row) * 8 + c] = gate;
            } else {
                post[(m + row) * 8 + c - 8] = gate;
            }
            float other = __shfl_xor_sync(0xffffffff, gate, 8);
            float diag = gate * other, off = gate * __shfl_xor_sync(0xffffffff, other, 4);
            #pragma unroll
            for (int k = 2; k >= 1; k >>= 1) {
                diag += __shfl_xor_sync(0xffffffff, diag, k);
                off += __shfl_xor_sync(0xffffffff, off, k);
            }
            if (c == 0 || c == 4) {
                dots[(m + row) * 4 + (c / 4) * 3] = diag;
                dots[(m + row) * 4 + (c / 4) + 1] = off;
            }
        }
        __syncthreads();
        // Overlap the next load with the base reads from registers.
        if (m >= stride) prefetch(m - stride);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            float4 f0 = *reinterpret_cast<float4*>(&p[r + 8*i][0]);
            float4 f1 = *reinterpret_cast<float4*>(&p[r + 8*i][4]);
            uint4 out0, out1;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 v0 = {}, v1 = {};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 a = widen(reinterpret_cast<unsigned*>(&x[j][i])[k]);
                    float c0 = reinterpret_cast<float*>(&f0)[j], c1 = reinterpret_cast<float*>(&f1)[j];
                    v0.x += a.x * c0;
                    v0.y += a.y * c0;
                    v1.x += a.x * c1;
                    v1.y += a.y * c1;
                }
                reinterpret_cast<unsigned*>(&out0)[k] = narrow(v0.x, v0.y);
                reinterpret_cast<unsigned*>(&out1)[k] = narrow(v1.x, v1.y);
            }
            int o = (m + r + 8*i) * (D / 8) + w * 4 + q;
            B0[o] = out0;
            B1[o] = out1;
        }
    }
}
"""


@lru_cache(None)
def _raw_read_kernel(device, d, fp32):
    if torch.cuda.get_device_capability(device) != (9, 0):
        return None
    try:
        import cupy
        from cupy.cuda.compiler import CompileException
    except (ImportError, OSError, RuntimeError):
        return None
    # One BF16 projection and one 16-token tile in dynamic shared memory.
    shared = d * 256
    props = torch.cuda.get_device_properties(device)
    try:
        opts = ("-std=c++17", f"-DNW={d // 32}", f"-DFP32_WEIGHTS={int(fp32)}")
        kernel = cupy.RawKernel(_RAW_READ_SOURCE, "raw_gate_read", options=opts)
        kernel.compile()
        kernel.max_dynamic_shared_size_bytes = shared
    except (CompileException, OSError, RuntimeError):
        return None
    blocks = props.multi_processor_count * (2 if d <= 384 else 1)
    # Keep the compiled module alive and use CuPy's own driver entry point
    # for this fixed signature, avoiding scalar inference on each call.
    launch = getattr(getattr(cupy.cuda, "driver", None), "launchKernel", None)
    if not hasattr(getattr(kernel, "kernel", None), "ptr"):
        launch = None
    return kernel, cupy.cuda.ExternalStream, blocks, shared, launch


def _raw_read_pair(x, projection, alpha, bias, raw, rstd, pre, post, dots, b0, b1):
    m, d = rstd.numel(), x.size(-1)
    # At least eight warps cover the reduction. Limit the width so that both
    # the weight tile and the next input tile fit in shared memory.
    if (
        not 256 <= d <= 768 or d % 64 or m < 4096 or m * 4 * d >= 2**31
        or torch.version.cuda is None or alpha.dtype != torch.float32 or bias.dtype != torch.float32
        or x.data_ptr() % 16
    ):
        return False
    plan = _raw_read_kernel(x.device, d, projection.dtype == torch.float32)
    if plan is None:
        return False
    import ctypes

    kernel, stream_type, blocks, shared, launch = plan
    # Vector weight loads need an aligned pointer even for contiguous views.
    if projection.data_ptr() % 16:
        projection = projection.clone()
    # cuLaunchKernel copies all eleven pointers and the row count before
    # returning. Both arrays are local, including during graph capture.
    tensors = (x, projection, alpha, bias, raw, rstd, pre, post, dots, b0, b1)
    stream = _raw_stream(x.device)
    grid = min(m // 16, blocks)
    if launch is None:
        args = tuple(t.data_ptr() for t in tensors) + (m,)
        kernel((grid,), (d,), args, stream=stream_type(stream), shared_mem=shared)
        return True
    ptrs = (ctypes.c_void_p * 11)(*(t.data_ptr() for t in tensors))
    rows = ctypes.c_int(m)
    base = ctypes.addressof(ptrs)
    addresses = range(base, base + ctypes.sizeof(ptrs), ctypes.sizeof(ctypes.c_void_p))
    args = (ctypes.c_void_p * 12)(*addresses, ctypes.addressof(rows))
    launch(kernel.kernel.ptr, grid, 1, 1, d, 1, 1, shared, stream, ctypes.addressof(args), 0)
    return True


class FastSimpleHCPrepareRaw(torch.autograd.Function):
    """Fused SimpleHC prepare returning raw (un-normed) base_0..base_{K-1} for learned-RMSNorm sublayers (MoE)."""

    @staticmethod
    def forward(ctx, streams, projection, alpha, bias, size):
        streams_c = streams if streams.is_contiguous() else streams.contiguous()
        b, t, n, d = streams_c.shape
        m = b * t
        k_tot = n * d
        c = projection.shape[1]
        x2d = streams_c.view(m, k_tot)

        dots = torch.empty((b, t, size, size), device=streams_c.device, dtype=torch.float32)
        b0 = torch.empty((b, t, d), device=streams_c.device, dtype=torch.bfloat16)
        b1 = torch.empty((b, t, d), device=streams_c.device, dtype=torch.bfloat16) if size >= 2 else b0
        b2 = torch.empty((b, t, d), device=streams_c.device, dtype=torch.bfloat16) if size >= 3 else b0
        b3 = torch.empty((b, t, d), device=streams_c.device, dtype=torch.bfloat16) if size >= 4 else b0
        read_pair = False
        if n == 4 and size == 2 and m % 64 == 0:
            # These four FP32 tensors are saved and released together. Pack
            # their storage but keep the caller-visible dots independent.
            saved = torch.empty((33, m), device=streams_c.device, dtype=torch.float32)
            raw = saved[:16].view(m, 16)
            pre = saved[16:24].view(b, t, 2, 4)
            post = saved[24:32].view(b, t, 2, 4)
            rstd = saved[32]
            read_pair = _raw_read_pair(
                streams_c, projection, alpha, bias, raw, rstd, pre, post, dots, b0, b1
            )
            if not read_pair:
                _simplehc_gate_proj_fwd_kernel[(m // 64,)](
                    streams_c, projection, alpha, bias, raw, rstd, pre, post, dots, _F32_EPS,
                    WIDTH=k_tot, K_GRP=size, BM=64, BK=128, num_warps=4, num_stages=3,
                )
        else:
            rstd = torch.empty(m, device=streams_c.device, dtype=torch.float32)
            if n <= 4 and m >= 64:
                raw = torch.empty((m, c), device=streams_c.device, dtype=torch.float32)
                bc = max(16, triton.next_power_of_2(c))
                _norm_proj_fwd_1pass_kernel[(triton.cdiv(m, 64), 1)](
                    x2d, projection, raw, rstd, m, _F32_EPS,
                    K=k_tot, C=c, BM=64, BK=128, BC=bc, num_warps=8, num_stages=3,
                )
            else:
                bk = 2048 if k_tot >= 2048 else (1024 if k_tot >= 1024 else 256)
                _rstd_only_kernel[(triton.cdiv(m, 4),)](x2d, rstd, m, _F32_EPS, K=k_tot, ROWS=4, BK=bk)
                proj_bf = projection if projection.dtype == torch.bfloat16 else projection.to(torch.bfloat16)
                raw = torch.mm(x2d, proj_bf)

            pre = torch.empty((b, t, size, n), device=streams_c.device, dtype=torch.float32)
            post = torch.empty((b, t, size, n), device=streams_c.device, dtype=torch.float32)
            rows_g = 16
            _simplehc_gating_fwd_kernel[(triton.cdiv(m, rows_g), 1)](
                raw, rstd, alpha, bias, pre, post, dots, m,
                N=n, K_GRP=size, K_P2=triton.next_power_of_2(size), ROWS=rows_g, num_warps=2,
            )

        if not read_pair:
            rows_rb, bd_rb, warps_rb = _simplehc_stream_tile(n, size, d)
            _simplehc_read_base_raw_fwd_kernel[(triton.cdiv(m, rows_rb), triton.cdiv(d, bd_rb))](
                streams_c, pre, b0, b1, b2, b3, m,
                N=n, K_GRP=size, D=d, ROWS=rows_rb, BD=bd_rb, num_warps=warps_rb,
            )

        ctx.size = size
        ctx.alpha_shape = alpha.shape
        ctx.bias_shape = bias.shape
        ctx.proj_dtype = projection.dtype
        ctx.alpha_dtype = alpha.dtype
        ctx.bias_dtype = bias.dtype
        ctx.save_for_backward(streams_c, projection, alpha, raw, rstd, pre, post)
        bases = tuple([b0, b1, b2, b3][:size])
        return (streams_c.view_as(streams_c), post, dots, *bases)

    @staticmethod
    def backward(ctx, g_streams, d_post, d_dots, *d_bases):
        streams, projection, alpha, raw, rstd, pre, post = ctx.saved_tensors
        size = ctx.size
        b, t, n, d = streams.shape
        m = b * t
        k_tot = n * d
        c = projection.shape[1]
        x2d = streams.view(m, k_tot)

        gs_c = g_streams if (g_streams is not None and g_streams.is_contiguous()) else (g_streams.contiguous() if g_streams is not None else torch.zeros_like(streams))
        d_post_c = d_post if (d_post is not None and d_post.is_contiguous()) else (d_post.contiguous() if d_post is not None else torch.zeros_like(post))
        d_dots_c = d_dots if (d_dots is not None and d_dots.is_contiguous()) else (d_dots.contiguous() if d_dots is not None else torch.zeros((b, t, size, size), device=streams.device, dtype=torch.float32))

        zero_btd = None
        dbs = []
        for idx in range(4):
            if idx < size and d_bases[idx] is not None:
                db = d_bases[idx]
                dbs.append(db if db.is_contiguous() else db.contiguous())
            elif idx < size:
                if zero_btd is None:
                    zero_btd = torch.zeros((b, t, d), device=streams.device, dtype=streams.dtype)
                dbs.append(zero_btd)
            else:
                dbs.append(dbs[0])

        d_streams = torch.empty_like(streams)
        if n == 4 and size == 2:
            # Short-lived buffers only, never shared with parameter gradients.
            scratch = torch.empty((17, m), device=streams.device, dtype=torch.float32)
            d_pre = scratch[:8].view(m, 8)
            g_scaled = scratch[8:16].view(torch.bfloat16).view(m, 16)
            coeff = scratch[16]
        else:
            d_pre = torch.zeros((b, t, size, n), device=streams.device, dtype=torch.float32)
            g_scaled = torch.empty((m, c), device=streams.device, dtype=torch.bfloat16)
            coeff = torch.empty(m, device=streams.device, dtype=torch.float32)
        # For compact, aligned rows do just the two dot products here.
        # Fold the remaining base gradients into the projection backward below.
        fuse_dx = n == 4 and size == 2 and d <= 1024 and d % 128 == 0 and m >= 1024
        if fuse_dx:
            _launch_raw(
                _simplehc_raw_dpre_kernel, (m,), (streams, dbs[0], dbs[1], d_pre),
                (m, d, 1, 256), num_warps=1,
            )
        else:
            rows_k1, bd_k1 = 4, (256 if d >= 256 else 128)
            _simplehc_bwd_k1_raw_kernel[(triton.cdiv(m, rows_k1), 1)](
                streams, gs_c, dbs[0], dbs[1], dbs[2], dbs[3], pre, d_streams, d_pre, m,
                N=n, K_GRP=size, D=d, ROWS=rows_k1, BD=bd_k1, num_warps=4,
            )

        d_all = torch.zeros(k_tot * c + 2 * size + c, device=streams.device, dtype=torch.float32)
        d_proj_f32 = d_all[: k_tot * c].view(k_tot, c)
        d_alpha_f32 = d_all[k_tot * c : k_tot * c + 2 * size]
        d_bias_f32 = d_all[k_tot * c + 2 * size :]

        rows_gb = 64 if m >= 4096 else 16
        if n == 4 and size == 2:
            _launch_raw(
                _simplehc_raw_gating_bwd_kernel, (triton.cdiv(m, 128),),
                (raw, rstd, alpha, pre, post, d_pre, d_post_c, d_dots_c, g_scaled, coeff, d_alpha_f32, d_bias_f32),
                (m, 1.0 / k_tot, 128, 2), num_warps=2,
            )
        elif n == 4 and size == 4:
            _simplehc_gating_bwd_fast_n4k4_kernel[(triton.cdiv(m, rows_gb), 1)](
                raw, rstd, alpha, pre, post, d_pre, d_post_c, d_dots_c, g_scaled, coeff, d_alpha_f32, d_bias_f32,
                m, 1.0 / k_tot, ROWS=rows_gb, num_warps=2,
            )
        else:
            _simplehc_gating_bwd_kernel[(triton.cdiv(m, rows_gb), 1)](
                raw, rstd, alpha, pre, post, d_pre, d_post_c, d_dots_c, g_scaled, coeff, d_alpha_f32, d_bias_f32,
                m, 1.0 / k_tot, N=n, K_GRP=size, ROWS=rows_gb, num_warps=2,
            )

        if fuse_dx:
            bm = 64
            chunk_m = 16 if m >= 16384 else 4
            aligned = m % (bm * chunk_m) == 0 and m * k_tot < (1 << 31) and torch.version.cuda is not None
            # Four warps and a 128-register cap allow four resident CTAs on SM90.
            # Keep the wider, single-stage pipeline for partial row blocks.
            bd = 64 if aligned else 128
            config = dict(num_warps=4, num_stages=3, maxnreg=128) if aligned else dict(num_warps=8, num_stages=1)
            # Only interleave complete stripes, preserving the masked tail path.
            stripe = 16 if aligned and m % (16 * bm * chunk_m) == 0 else 1
            _launch_raw(
                _simplehc_raw_dx_dproj_kernel, (k_tot // bd, triton.cdiv(m, bm * chunk_m)),
                (streams, gs_c, dbs[0], dbs[1], pre, g_scaled, projection, coeff, d_streams, d_proj_f32),
                (m, d, bm, bd, chunk_m, aligned, stripe), **config,
            )
        else:
            bc = max(16, triton.next_power_of_2(c))
            bm, bk, chunk_m = 64, 128, (24 if m >= 4096 else 4)
            _mhc_bwd_k3_dx_add_dproj_kernel[(triton.cdiv(k_tot, bk), triton.cdiv(m, bm * chunk_m))](
                x2d, g_scaled, projection, coeff, d_streams.view(m, k_tot), d_proj_f32, m,
                K=k_tot, C=c, BM=bm, BK=bk, BC=bc, CHUNK_M=chunk_m, num_warps=4, num_stages=3,
            )

        d_proj = d_proj_f32 if ctx.proj_dtype == torch.float32 else d_proj_f32.to(ctx.proj_dtype)
        d_alpha = d_alpha_f32.view(ctx.alpha_shape) if ctx.alpha_dtype == torch.float32 else d_alpha_f32.view(ctx.alpha_shape).to(ctx.alpha_dtype)
        d_bias = d_bias_f32.view(ctx.bias_shape) if ctx.bias_dtype == torch.float32 else d_bias_f32.view(ctx.bias_shape).to(ctx.bias_dtype)
        return d_streams, d_proj, d_alpha, d_bias, None


@triton.jit
def _raw_scale_fwd(SCALE, X, Y, D: tl.constexpr, BD: tl.constexpr):
    # Consume the tail of X first, then leave the head of Y hot for the base add.
    row = tl.num_programs(0) - 1 - tl.program_id(0)
    col = tl.arange(0, BD)
    idx = row * D + col
    s = tl.load(SCALE + row).to(tl.float32)
    x = tl.load(X + idx, col < D, 0.).to(tl.float32)
    tl.store(Y + idx, s * x, col < D)


@triton.jit
def _raw_store_scale_grad(DS, row, acc):
    """Finish the ordered FP32 sum of four partial products per lane."""
    even, odd = tl.split(tl.reshape(acc, (64, 2)))
    x0, x2 = tl.split(tl.reshape(even, (32, 2)))
    x1, x3 = tl.split(tl.reshape(odd, (32, 2)))
    part = x0 + x1 + x2 + x3
    for i in tl.static_range(5):
        part += tl.inline_asm_elementwise(
            "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
            constraints="=f,f,r", args=[part, tl.full((32,), 1 << i, tl.int32)],
            dtype=tl.float32, is_pure=True, pack=1,
        )
    tl.store(DS + row + tl.arange(0, 32), part, tl.arange(0, 32) == 0)


@triton.jit
def _raw_scale_bwd(SCALE, X, DY, DS, DX, D: tl.constexpr):
    # One warp owns the reduction for a token. Keep four FP32 sums
    # per lane, in the same order as the vectorized PyTorch sum.
    row = tl.program_id(0)
    s = tl.load(SCALE + row).to(tl.float32)
    acc = tl.zeros((128,), tl.float32)
    for start in tl.static_range(0, D, 128):
        idx = row * D + start + tl.arange(0, 128)
        x = tl.load(X + idx).to(tl.float32)
        g = tl.load(DY + idx).to(tl.float32)
        tl.store(DX + idx, g * s)
        # Match the BF16 pointwise product before the FP32 reduction.
        acc += (x * g).to(tl.bfloat16).to(tl.float32)
    _raw_store_scale_grad(DS, row, acc)


@triton.jit
def _raw_write_scale_bwd(
    G, POST, O0, O1, DO0, DO1, DPOST, SCALE, DS, DX, D: tl.constexpr, CACHE_PAIR: tl.constexpr, JOIN: tl.constexpr,
):
    """One warp per token for both the K2 write and the raw scalar correction VJPs."""
    # Keep the write kernel's 256-wide reduction.
    BD: tl.constexpr = 256
    count = tl.num_programs(0)
    # When the two BF16 contributions to dO0 fit together in SM90 L2,
    # stream the source vectors and retain the pair for the following add.
    policy: tl.constexpr = "evict_first" if CACHE_PAIR else ""
    if JOIN:
        # dPre reads the two base gradients from the end. Finish with
        # those rows and keep both gradients in L2 for the next pass.
        row = tl.program_id(0)
    else:
        row = count // (4 if CACHE_PAIR else 8) - 1 - tl.program_id(0)
        row = tl.where(row < 0, row + count, row)
    s = tl.load(SCALE + row).to(tl.float32)
    acc = tl.zeros((128,), tl.float32)
    dp00 = 0.
    dp10 = 0.
    dp01 = 0.
    dp11 = 0.
    dp02 = 0.
    dp12 = 0.
    dp03 = 0.
    dp13 = 0.
    for start in range(0, D, BD):
        cols = start + tl.arange(0, BD)
        idx = row * D + cols
        x = tl.load(O0 + idx, eviction_policy=policy).to(tl.float32)
        y = tl.load(O1 + idx, eviction_policy=policy).to(tl.float32)
        g0 = tl.load(G + (4 * row + 0) * D + cols, eviction_policy=policy).to(tl.float32)
        dp00 += tl.sum(g0 * x, 0)
        dp10 += tl.sum(g0 * y, 0)
        do0 = tl.load(POST + row * 8 + 0) * g0
        do1 = tl.load(POST + row * 8 + 4) * g0
        g1 = tl.load(G + (4 * row + 1) * D + cols, eviction_policy=policy).to(tl.float32)
        dp01 += tl.sum(g1 * x, 0)
        dp11 += tl.sum(g1 * y, 0)
        do0 += tl.load(POST + row * 8 + 1) * g1
        do1 += tl.load(POST + row * 8 + 5) * g1
        g2 = tl.load(G + (4 * row + 2) * D + cols, eviction_policy=policy).to(tl.float32)
        dp02 += tl.sum(g2 * x, 0)
        dp12 += tl.sum(g2 * y, 0)
        do0 += tl.load(POST + row * 8 + 2) * g2
        do1 += tl.load(POST + row * 8 + 6) * g2
        g3 = tl.load(G + (4 * row + 3) * D + cols, eviction_policy=policy).to(tl.float32)
        dp03 += tl.sum(g3 * x, 0)
        dp13 += tl.sum(g3 * y, 0)
        do0 += tl.load(POST + row * 8 + 3) * g3
        do1 += tl.load(POST + row * 8 + 7) * g3
        dy = do1.to(tl.bfloat16)
        tl.store(DO1 + idx, dy, eviction_policy="evict_last" if JOIN else "evict_first")
        if JOIN:
            # Keep the individual gradient for hooks or additional consumers.
            direct = do0.to(tl.bfloat16)
            tl.store(DO0 + idx, direct, eviction_policy="evict_first")
            indirect = (dy.to(tl.float32) * s).to(tl.bfloat16)
            # Explicit addition keeps the compiler from contracting the
            # indirect multiplication and the sum into a BF16 FMA.
            combined = tl.inline_asm_elementwise(
                "add.rn.bf16x2 $0, $1, $2;", constraints="=r,r,r",
                args=[direct, indirect], dtype=tl.bfloat16, is_pure=True, pack=2,
            )
            tl.store(DX + idx, combined, eviction_policy="evict_last")
        else:
            tl.store(DO0 + idx, do0)
            tl.store(DX + idx, dy.to(tl.float32) * s)
        prod = (x * dy.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        # Feed two 128-element halves in the order used by _raw_scale_bwd.
        lo, hi = tl.split(tl.trans(tl.reshape(prod, (2, 128))))
        acc = acc + lo + hi
    tl.store(DPOST + row * 8 + 0, dp00)
    tl.store(DPOST + row * 8 + 1, dp01)
    tl.store(DPOST + row * 8 + 2, dp02)
    tl.store(DPOST + row * 8 + 3, dp03)
    tl.store(DPOST + row * 8 + 4, dp10)
    tl.store(DPOST + row * 8 + 5, dp11)
    tl.store(DPOST + row * 8 + 6, dp12)
    tl.store(DPOST + row * 8 + 7, dp13)
    _raw_store_scale_grad(DS, row, acc)


class _RawProduct(torch.autograd.Function):
    """Keep the direct edge until the first group write or backward.

    Own the identity output downstream of _RawScale to avoid a reference
    cycle with its producing node. The product's storage is unchanged.
    """

    @staticmethod
    def forward(ctx, y, write_input):
        ctx.write_input = write_input
        ctx.set_materialize_grads(False)
        return y.detach()

    @staticmethod
    def backward(ctx, dy):
        ctx.write_input = None
        return dy, None


class _RawScale(torch.autograd.Function):
    """Eq. 4 product and identity with a shared input gradient."""

    @staticmethod
    def forward(ctx, scale, x):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(scale, x)
        join = _join_raw_grads(x)
        ctx.product = (weakref.ref(x), weakref.ref(scale))
        y = torch.empty_like(x)
        d = x.shape[-1]
        _launch_raw(_raw_scale_fwd, (scale.numel(),), (scale, x, y), (d, triton.next_power_of_2(d)), num_warps=1)
        # The second output is the identity. An extra consumer of x
        # accumulates after this pair of separately rounded BF16 terms.
        return (y, x.detach()) if join else y

    @staticmethod
    def backward(ctx, dy, direct=None):
        if dy is None:
            return None, direct
        scale, x = ctx.saved_tensors
        if torch.is_grad_enabled() or type(dy) is not torch.Tensor or not dy.is_contiguous() or dy.is_neg():
            ds, dx = (dy * x).sum(-1, keepdim=True), dy * scale
        else:
            pair = getattr(dy, "_simplehc_product", None)
            if pair is not None and pair[0] is ctx.product:
                product, ref, version, stream, ds, dx, other = pair
                del dy._simplehc_product
                if (
                    ref() is dy and dy._version == version
                    and (other is None or (direct is not None and other[0]() is direct and direct._version == other[1]))
                    and product[0]() is x and product[1]() is scale and _raw_stream(x.device) == stream
                ):
                    return ds, dx
            ds, dx = torch.empty_like(scale), torch.empty_like(x)
            with torch.cuda.device(x.device):
                _launch_raw(_raw_scale_bwd, (scale.numel(),), (scale, x, dy, ds, dx), (x.shape[-1],), num_warps=1)
        return ds, dx if direct is None else direct + dx


class _RawGateDots(torch.Tensor):
    """Keep the gate specialization local to indexing and casting the raw dot matrix.

    MoE uses a learned normalization, so the caller applies the scalar correction
    directly to its sublayer output. Other tensor operations use ordinary dispatch.
    """

    __torch_function__ = torch._C._disabled_torch_function_impl

    def __getitem__(self, key):
        # Selecting a gate for all tokens needs only one select backward.
        # Flattening the two gate dimensions preserves the view and strides.
        if (
            self.ndim == 4 and type(key) is tuple and len(key) == 4
            and type(key[0]) is slice and type(key[1]) is slice and key[0] == key[1] == slice(None)
            and type(key[2]) is int and type(key[3]) is int
            and 0 <= key[2] < self.size(2) and 0 <= key[3] < self.size(3)
            and self.is_contiguous()
        ):
            col = key[2] * self.size(3) + key[3]
            return self.flatten(2).select(2, col).as_subclass(_RawGateDots)
        out = super().__getitem__(key)
        if type(out) is torch.Tensor and out.ndim in (2, 3):
            return out.as_subclass(_RawGateDots)
        return out

    def to(self, *args, **kwargs):
        out = super().to(*args, **kwargs)
        if type(out) is torch.Tensor and is_cuda_bf16(out):
            return out.as_subclass(_RawGateDots)
        return out

    def __mul__(self, x):
        if (
            type(x) is torch.Tensor and x.ndim == 3 and self.shape == (*x.shape[:-1], 1)
            and is_cuda_bf16(x) and self.dtype == x.dtype and self.device == x.device
            and x.is_contiguous() and self.is_contiguous() and not x.is_neg() and not self.is_neg()
            and torch.is_grad_enabled() and x.requires_grad and self.requires_grad
            and 256 <= x.shape[-1] <= 2048 and x.shape[-1] % 128 == 0
            and self.numel() >= 4096 and x.numel() < (1 << 31)
            and x.device.index == torch.cuda.current_device() and not torch.compiler.is_compiling()
        ):
            scaled = _RawScale.apply(self.as_subclass(torch.Tensor), x)
            return _RawProduct.apply(*scaled) if isinstance(scaled, tuple) else scaled
        return super().__mul__(x)


def simplehc_group_prepare_raw_fast(
    streams: torch.Tensor,
    projection: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    size: int,
):
    if not can_use_simplehc_fast_triton(streams, projection, alpha, bias, size):
        raise ValueError("fused simplehc_group_prepare_raw preconditions not met")
    if streams.ndim == 3:
        b, t, d = streams.shape
        n = projection.shape[0] // d
        streams_4d = streams[:, :, None, :].expand(b, t, n, d).contiguous()
    else:
        streams_4d = streams
    streams_pass, post, dots, *bases = FastSimpleHCPrepareRaw.apply(
        streams_4d, projection, alpha, bias, size
    )
    if (
        type(dots) is torch.Tensor and dots.requires_grad and torch.is_grad_enabled() and dots.shape[0] * dots.shape[1] >= 4096
        and size == 2 and 256 <= streams.shape[-1] <= 2048 and streams.shape[-1] % 128 == 0
        and torch.version.cuda is not None and not torch.compiler.is_compiling()
        and torch.cuda.get_device_capability(streams.device) == (9, 0)
    ):
        dots = dots.as_subclass(_RawGateDots)
    state = (streams_pass, post, dots, size, tuple(bases[1:]), None)
    return tuple(bases), dots, state


__all__ = [
    "clear_simplehc_activation_cache",
    "FastSimpleHCPrepareRaw",
    "simplehc_group_prepare_raw_fast",
    "FastSimpleHCCorrNorm",
    "FastSimpleHCGroupWrite",
    "FastSimpleHCGroupWriteSum",
    "FastSimpleHCPrepare",
    "can_use_simplehc_fast_triton",
    "simplehc_corr_norm_fast",
    "simplehc_group_prepare_fast",
    "simplehc_group_write_fast",
    "simplehc_group_write_sum_fast",
    "simplehc_group_write_and_prepare_next_fast",
    "FastSimpleHCGroupWriteAndPrepareNext",
]

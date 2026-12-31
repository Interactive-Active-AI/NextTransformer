"""On-demand SM90 C++/CUDA extension for bit-exact parameter-free RMSNorm."""

from __future__ import annotations

from functools import lru_cache

import torch

_CPP = r"""
#include <ATen/SavedTensorHooks.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/TensorOperators.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/csrc/utils/pybind.h>

using at::Tensor;
using torch::autograd::AutogradContext;
using torch::autograd::variable_list;

void rms_launch(const void* x, const void* grad, float* stat, void* out,
                int rows, int width, cudaStream_t stream, int64_t row_stride = 0, bool broadcast = false,
                int group_rows = 0, int64_t group_pitch = 0);

struct Rms : torch::autograd::Function<Rms> {
    static Tensor compute(const Tensor& x, Tensor& r) {
        const c10::cuda::CUDAGuard device(x.device());
        const int width = x.size(-1);
        const int rows = x.numel() / width;
        auto y = at::empty_like(x);
        r = at::empty({rows}, x.options().dtype(at::kFloat));
        rms_launch(x.resolve_neg().data_ptr(), nullptr, r.data_ptr<float>(), y.data_ptr(), rows,
                   width, c10::cuda::getCurrentCUDAStream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return y;
    }

    static Tensor forward(AutogradContext* ctx, const Tensor& x) {
        Tensor r;
        auto y = compute(x, r);
        ctx->save_for_backward({x, r});
        return y;
    }

    static variable_list backward(AutogradContext* ctx, variable_list grads) {
        auto saved = ctx->get_saved_variables();
        // Saved-tensor hooks can return strided views, even for dense
        // forward inputs. The vector kernel reads four aligned BF16s.
        const auto& g = grads[0];
        auto x = saved[0];
        auto r = saved[1].resolve_neg().contiguous();
        TORCH_CHECK(x.sizes() == g.sizes() && x.scalar_type() == at::kBFloat16
                    && x.device() == g.device() && r.device() == g.device()
                    && r.scalar_type() == at::kFloat && r.numel() == g.numel() / g.size(-1),
                    "RMSNorm saved tensors must preserve shape, device and dtype");
        if (x.is_neg() || !x.is_contiguous() || reinterpret_cast<uintptr_t>(x.data_ptr()) % 8)
            x = x.clone(at::MemoryFormat::Contiguous);
        return grad(x, r, g);
    }

    // Collapse adjacent outer dimensions into rows, then groups of rows.
    // A sum over time uses pitch=0; a sum over batch uses group_pitch=0.
    // Keep the ATen fallback for permutations and overlapping vector rows.
    static bool row_layout(const Tensor& g, int64_t& pitch, int& group_rows, int64_t& group_pitch) {
        int count = 1;
        pitch = 0;
        for (int i = g.dim() - 2; i >= 0; --i) {
            if (g.size(i) == 1) continue;
            if (count == 1) pitch = g.stride(i);
            if (g.stride(i) != (group_rows ? group_pitch : pitch) * count) {
                if (group_rows) return false;
                group_rows = count;
                group_pitch = g.stride(i);
                count = 1;
            }
            count *= g.size(i);
        }
        const int64_t span = g.stride(-1) ? g.size(-1) : 1;
        if (pitch && pitch < span) return false;
        if (group_pitch && group_pitch < (pitch ? pitch * group_rows : span))
            return false;
        return g.stride(-1) == 0 || (g.stride(-1) == 1 && pitch % 4 == 0
                && group_pitch % 4 == 0 && reinterpret_cast<uintptr_t>(g.data_ptr()) % 8 == 0);
    }

    static variable_list grad(const Tensor& x, const Tensor& r, Tensor g) {
        const c10::cuda::CUDAGuard device(x.device());
        int64_t pitch = x.size(-1), group_pitch = 0;
        int group_rows = 0;
        bool scalar = false;
        if (g.is_contiguous()) {
            if (g.is_neg() || reinterpret_cast<uintptr_t>(g.data_ptr()) % 8) g = g.clone();
        } else {
            scalar = g.stride(-1) == 0;
            if (!row_layout(g, pitch, group_rows, group_pitch) || g.is_neg()
                    || at::GradMode::is_enabled() || g.scalar_type() != at::kBFloat16) {
                // A strided incoming gradient can change the reduction layout.
                auto xf = x.to(at::kFloat);
                auto gf = g.to(at::kFloat);
                auto shape = x.sizes().vec();
                shape.back() = 1;
                auto scale = r.view(shape);
                auto dot = (gf * xf).sum(-1, true);
                auto coeff = (-0.5 * dot) * (scale * scale * scale) / x.size(-1);
                return {(gf * scale + (2 * xf) * coeff).to(x.scalar_type())};
            }
        }
        auto dx = at::empty_like(x);
        rms_launch(x.data_ptr(), g.data_ptr(), r.data_ptr<float>(), dx.data_ptr(),
                   r.numel(), x.size(-1), c10::cuda::getCurrentCUDAStream(),
                   pitch, scalar, group_rows, group_pitch);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {dx};
    }
};

// The ordinary eager path has one fresh output and one gradient edge.
struct RmsBackward final : torch::autograd::Node {
    torch::autograd::SavedVariable input;
    Tensor rstd;
    RmsBackward(const Tensor& x, Tensor stat)
        : Node(torch::autograd::collect_next_edges(x)), input(x, false), rstd(std::move(stat)) {}

    variable_list apply(variable_list&& grads) override {
        std::lock_guard<std::mutex> lock(mutex_);
        return Rms::grad(input.unpack().resolve_neg(), rstd, std::move(grads[0]));
    }
    void release_variables() override {
        std::lock_guard<std::mutex> lock(mutex_);
        input.reset_data();
        rstd.reset();
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rms", [](const Tensor& x) {
        // For width > 128, ATen 2.8 vectorizes four values per lane.
        // At least 16 output rows keep one warp on each row. Accept
        // whole 128-element stripes only, so no tail changes the sum.
        // Return an undefined Tensor (Python None) to request a fallback.
        if (!x.is_cuda() || x.scalar_type() != at::kBFloat16 || !x.dim()
                || !x.is_contiguous()) return Tensor();
        const int64_t width = x.size(-1);
        if (width <= 128 || width > 2048 || width % 128 != 0
                || x.numel() < 16 * width || x.numel() >= INT_MAX
                || reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 != 0)
            return Tensor();
        // Keep custom Function semantics when PyTorch needs to wrap outputs
        // or save the private statistic through user-provided hooks.
        if (at::functorch::functorchTLSAccessor() || x._fw_grad(0).defined()
                || at::SavedTensorDefaultHooks::get_hooks())
            return Rms::apply(x);
        const bool track = at::GradMode::is_enabled() && x.requires_grad();
        at::NoGradGuard guard;
        Tensor r;
        auto y = Rms::compute(x, r);
        if (track) {
            auto node = std::shared_ptr<RmsBackward>(
                new RmsBackward(x, std::move(r)), torch::autograd::deleteNode);
            torch::autograd::create_gradient_edge(y, std::move(node));
        }
        return y;
    });
}
"""

_CUDA = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <type_traits>

struct alignas(8) Quad {
    __nv_bfloat162 lo, hi;
};

__device__ __forceinline__ float4 unpack(Quad q) {
    float2 lo = __bfloat1622float2(q.lo);
    float2 hi = __bfloat1622float2(q.hi);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

// Issue one 64-bit load per lane. Keep input rows available for the
// reverse scan, and stream gradients through L2 without reserving cache.
template<bool Reuse>
__device__ __forceinline__ unsigned long long policy() {
    unsigned long long hint;
    if constexpr (Reuse)
        asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(hint));
    else
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(hint));
    return hint;
}

template<bool Reuse>
__device__ __forceinline__ Quad load_input(const Quad* p) {
#if __CUDA_ARCH__ >= 800
    unsigned short a, b, c, d;
    asm("ld.global.L2::cache_hint.v4.b16 {%0,%1,%2,%3}, [%4], %5;"
        : "=h"(a), "=h"(b), "=h"(c), "=h"(d) : "l"(p), "l"(policy<Reuse>()));
    return {{__ushort_as_bfloat16(a), __ushort_as_bfloat16(b)},
            {__ushort_as_bfloat16(c), __ushort_as_bfloat16(d)}};
#else
    return *p;
#endif
}

__device__ __forceinline__ void store_output(Quad* p, Quad q) {
#if __CUDA_ARCH__ >= 800
    asm volatile("st.global.L2::cache_hint.v4.b16 [%0], {%1,%2,%3,%4}, %5;"
        : : "l"(p), "h"(__bfloat16_as_ushort(q.lo.x)), "h"(__bfloat16_as_ushort(q.lo.y)),
            "h"(__bfloat16_as_ushort(q.hi.x)), "h"(__bfloat16_as_ushort(q.hi.y)),
            "l"(policy<false>()) : "memory");
#else
    *p = q;
#endif
}

// PyTorch 2.8 uses an FP32 mean and sum on the contiguous innermost
// dimension. One warp reduces a row, accumulating the four elements
// of each aligned vector separately (Reduce.cuh).
template<bool Backward>
__device__ __forceinline__ float finish(float x, float g, float scale, float coeff) {
    if constexpr (!Backward) return x * scale;
    // Preserve the two distinct multiply nodes in the composite VJP.
    return __fadd_rn(__fmul_rn(g, scale), __fmul_rn(2.0f * x, coeff));
}

template<int Width, bool Backward, bool Broadcast = false>
__global__ void rms(const Quad* x, const void* grad, float* rstd, Quad* out,
                    unsigned rows, int64_t stride, unsigned group_rows, int64_t group_stride) {
    constexpr int Rounds = Width / 128;
    constexpr float InvWidth = 1.0f / Width;
    int lane = threadIdx.x & 31;
    unsigned row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (row >= rows) return;
    // Walk backward from the most recently visited end of the input.
    if constexpr (Backward) row = rows - 1 - row;
    int i = row * (Width / 4) + lane;
    float scale = Backward ? rstd[row] : 1.0f;
    Quad xs[Rounds], gs[Rounds];
    const auto* vector_grad = static_cast<const Quad*>(grad);
    int64_t offset = row * stride;
    if (Backward && group_rows)
        offset = (row / group_rows) * group_stride + (row % group_rows) * stride;
    Quad expanded;
    if constexpr (Broadcast) {
        const auto v = static_cast<const __nv_bfloat16*>(grad)[offset];
        expanded = {{v, v}, {v, v}};
    }
    float4 s = {};
    #pragma unroll
    for (int c = 0; c < Rounds; ++c) {
        const Quad* p = x + i + c*32;
        xs[c] = load_input<true>(p);
        if constexpr (Broadcast) gs[c] = expanded;
        else if constexpr (Backward)
            gs[c] = load_input<false>(vector_grad + offset + lane + c*32);
        float4 v = unpack(xs[c]);
        float4 u = Backward ? unpack(gs[c]) : v;
        s.x += __fmul_rn(u.x, v.x);
        s.y += __fmul_rn(u.y, v.y);
        s.z += __fmul_rn(u.z, v.z);
        s.w += __fmul_rn(u.w, v.w);
    }
    float total = ((s.x + s.y) + s.z) + s.w;
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) total += __shfl_down_sync(0xffffffffu, total, d);
    total = __shfl_sync(0xffffffffu, total, 0);
    float coeff = 0.0f;
    if constexpr (Backward) {
        coeff = (-0.5f * total) * (scale * scale * scale) * InvWidth;
    } else {
        scale = rsqrtf(__fmul_rn(total, InvWidth) + 0x1p-23f);
        if (lane == 0) rstd[row] = scale;
    }
    #pragma unroll
    for (int c = 0; c < Rounds; ++c) {
        float4 v = unpack(xs[c]);
        float4 u = Backward ? unpack(gs[c]) : v;
        store_output(out + i + c*32, {
            __floats2bfloat162_rn(finish<Backward>(v.x,u.x,scale,coeff),
                                  finish<Backward>(v.y,u.y,scale,coeff)),
            __floats2bfloat162_rn(finish<Backward>(v.z,u.z,scale,coeff),
                                  finish<Backward>(v.w,u.w,scale,coeff))
        });
    }
}

void rms_launch(const void* x, const void* grad, float* stat, void* out,
                int rows, int width, cudaStream_t stream, int64_t row_stride, bool broadcast,
                int group_rows, int64_t group_pitch) {
    const int64_t stride = broadcast ? row_stride : row_stride / 4;
    const int64_t group_stride = broadcast ? group_pitch : group_pitch / 4;
    auto launch = [&](auto kernel) {
        kernel<<<(rows+3)/4,128,0,stream>>>(
            static_cast<const Quad*>(x), grad, stat, static_cast<Quad*>(out),
            rows, stride, group_rows, group_stride);
    };
    auto dispatch = [&](auto width_tag) {
        constexpr int D = decltype(width_tag)::value;
        if (broadcast) launch(rms<D, true, true>);
        else launch(grad ? rms<D, true> : rms<D, false>);
    };
    switch (width) {
        case 256:  dispatch(std::integral_constant<int, 256>{}); break;
        case 384:  dispatch(std::integral_constant<int, 384>{}); break;
        case 512:  dispatch(std::integral_constant<int, 512>{}); break;
        case 640:  dispatch(std::integral_constant<int, 640>{}); break;
        case 768:  dispatch(std::integral_constant<int, 768>{}); break;
        case 896:  dispatch(std::integral_constant<int, 896>{}); break;
        case 1024: dispatch(std::integral_constant<int, 1024>{}); break;
        case 1152: dispatch(std::integral_constant<int, 1152>{}); break;
        case 1280: dispatch(std::integral_constant<int, 1280>{}); break;
        case 1408: dispatch(std::integral_constant<int, 1408>{}); break;
        case 1536: dispatch(std::integral_constant<int, 1536>{}); break;
        case 1664: dispatch(std::integral_constant<int, 1664>{}); break;
        case 1792: dispatch(std::integral_constant<int, 1792>{}); break;
        case 1920: dispatch(std::integral_constant<int, 1920>{}); break;
        case 2048: dispatch(std::integral_constant<int, 2048>{}); break;
    }
}
"""


@lru_cache(maxsize=1)
def _native_rms():
    """Build the PyTorch 2.8 SM90 RMSNorm extension lazily; return None otherwise."""
    if not torch.__version__.startswith("2.8."):
        return None
    import hashlib
    import warnings
    from torch.utils.cpp_extension import CUDA_HOME, load_inline

    if not CUDA_HOME:
        return None
    tag = hashlib.sha256((_CPP + _CUDA).encode()).hexdigest()[:12]
    try:
        ext = load_inline(
            name="fr_rms_" + tag,
            cpp_sources=_CPP,
            cuda_sources=_CUDA,
            extra_cflags=["-O2"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90,code=sm_90"],
            no_implicit_headers=True,
        )
        return ext.rms
    except (ImportError, OSError, RuntimeError, TypeError) as exc:
        warnings.warn(f"CUDA RMSNorm extension unavailable, using Triton: {exc}", RuntimeWarning)
        return None


__all__ = ["_native_rms"]

"""On-demand SM90 C++/CUDA extension for ReZero scalar gate and LayerScale channel gate+RMSNorm."""

from __future__ import annotations

from functools import lru_cache

import torch

# Keep the scalar add and its shared-update edge in one native autograd
# node. Python dispatch can otherwise take longer than both kernels combined.
_GRAD_VIEW = r"""
#include <cstdint>

// Row pitch in BF16 elements. A scalar row broadcasts one value across
// all channels. For grouped tokens, either stride can be zero when
// a reduction shares the upstream gradient over batch or time.
struct GradView {
    const void* data;
    int64_t pitch;
    bool scalar;
    int group_rows;
    int64_t group_pitch;

    bool strided(int d) const { return scalar || pitch != d || group_rows != 0; }
};
"""

_GATE_CPP = _GRAD_VIEW + r"""
#include <mutex>
#include <ATen/SavedTensorHooks.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/csrc/autograd/engine.h>
#include <torch/csrc/autograd/graph_task.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/version.h>

using at::Tensor;
using torch::autograd::AutogradContext;
using torch::autograd::variable_list;

void gate_launch(GradView, const void*, const float*, GradView, void*,
                 float*, int, int, cudaStream_t);

static bool aligned(const Tensor& x) {
    return x.is_contiguous() && (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0);
}

// Forward the ordinary dx and dy unchanged. A producer may reuse the
// extra joint derivative only when both arrive without any intervening
// accumulation, mutation or hook replacement. The graph task owns the
// temporary result, even for grad() calls that stop at the intermediate.
struct Prepared {
    Tensor dx, dy, joined, scalar;
};

struct ScalarLink : torch::CustomClassHolder {
    Tensor alpha;
    c10::cuda::CUDAStream stream;
    std::mutex mutex;
    // Keep only a weak handle. The residual may already have been released
    // by the time its consumer runs backward.
    c10::WeakIValue residual;
    std::vector<std::weak_ptr<Prepared>> pending;
    ScalarLink(const Tensor& gate, const Tensor& out)
        : alpha(gate.detach()), stream(c10::cuda::getCurrentCUDAStream(gate.get_device())),
          residual(at::IValue(out)) {}
    bool on_stream(const Tensor& x) const {
        return stream == c10::cuda::getCurrentCUDAStream(x.get_device());
    }

    void publish(std::shared_ptr<Prepared> result) {
        torch::autograd::Engine::get_default_engine().queue_callback([result]() {});
        std::lock_guard<std::mutex> lock(mutex);
        // More than one graph task may be differentiating a retained graph.
        pending.erase(std::remove_if(pending.begin(), pending.end(),
                         [](auto& p) { return p.expired(); }), pending.end());
        pending.emplace_back(result);
    }

    Prepared take(const Tensor& dx, const Tensor& dy) {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto& weak : pending) {
            auto p = weak.lock();
            if (p && dx.is_same(p->dx) && dy.is_same(p->dy)
                    && dx._version() == 0 && dy._version() == 0) {
                weak.reset();
                return std::move(*p);
            }
        }
        return {};
    }
};

static ScalarLink* get_link(AutogradContext* ctx) {
    auto it = ctx->saved_data.find("link");
    if (it == ctx->saved_data.end()) return nullptr;
    return static_cast<ScalarLink*>(it->second.toCapsule().get());
}

static Tensor pack_aligned(const Tensor& x) {
    return aligned(x) && !x.is_neg() ? x : x.clone(at::MemoryFormat::Contiguous);
}

// The scalar gate also supports widths that split a vector across rows.
// Keep flat, contiguous packs for these widths.
static GradView pack_gradient(Tensor& g, const Tensor& s, int d) {
    if (!g.defined()) return {nullptr, d, false};
    TORCH_CHECK(g.device() == s.device() && g.sizes() == s.sizes()
                && g.scalar_type() == at::kBFloat16);
    if (d % 8 == 0 && !g.is_neg() && !g.is_contiguous() && g.layout() == at::kStrided) {
        // Collapse token axes into rows and at most one outer group
        // dimension. Preserve the original pitches, including zero
        // strides and padding. More complex layouts use the dense copy.
        int count = 1, group_rows = 0;
        int64_t pitch = 0, group_pitch = 0;
        bool regular = true;
        for (int i = g.dim() - 2; i >= 0; --i) {
            if (g.size(i) == 1) continue;
            if (count == 1) pitch = g.stride(i);
            if (g.stride(i) != (group_rows ? group_pitch : pitch) * count) {
                if (group_rows) {
                    regular = false;
                    break;
                }
                group_rows = count;
                group_pitch = g.stride(i);
                count = 1;
            }
            count *= g.size(i);
        }
        const bool scalar = g.stride(-1) == 0;
        const bool vector = g.stride(-1) == 1 && pitch % 8 == 0 && group_pitch % 8 == 0
            && reinterpret_cast<uintptr_t>(g.data_ptr()) % 16 == 0;
        if (regular && (scalar || vector))
            return {g.data_ptr(), pitch, scalar, group_rows, group_pitch};
    }
    g = pack_aligned(g);
    return {g.data_ptr(), d, false};
}

struct ScalarGate : torch::autograd::Function<ScalarGate> {
    static variable_list forward(AutogradContext* ctx, const Tensor& x,
                                 const Tensor& y, const Tensor& gate) {
        const c10::cuda::CUDAGuard device(x.device());
        TORCH_CHECK(x.scalar_type() == at::kBFloat16 && y.scalar_type() == at::kBFloat16
                    && x.sizes() == y.sizes() && gate.numel() == 1
                    && x.device() == y.device() && x.device() == gate.device()
                    && aligned(x) && aligned(y) && x.numel() % 8 == 0
                    && x.numel() > 0 && x.numel() <= INT_MAX);
        auto out = at::empty_like(x);
        gate_launch({x.resolve_neg().data_ptr(), x.size(-1), false}, y.resolve_neg().data_ptr(),
                    gate.resolve_neg().data_ptr<float>(), {}, out.data_ptr(), nullptr,
                    x.numel(), x.size(-1), c10::cuda::getCurrentCUDAStream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if (!gate.is_neg() && !at::SavedTensorDefaultHooks::get_hooks()) {
            ctx->saved_data["link"] = at::IValue::make_capsule(c10::make_intrusive<ScalarLink>(gate, out));
        }
        ctx->save_for_backward({y, gate});
        ctx->set_materialize_grads(false);
        return {out, y.view_as(y)};
    }

    static variable_list backward(AutogradContext* ctx, variable_list grads) {
        if (!grads[0].defined()) return {Tensor(), grads[1], Tensor()};
        auto saved = ctx->get_saved_variables();
        auto y = saved[0];
        const auto gate = saved[1].resolve_neg();
        const c10::cuda::CUDAGuard device(y.device());
        auto g = grads[0];
        auto extra = grads[1];
        // Saved tensor hooks may have packed the update into a different layout.
        TORCH_CHECK(y.scalar_type() == at::kBFloat16 && y.sizes() == g.sizes()
                    && y.device() == g.device() && y.device() == gate.device()
                    && gate.numel() == 1);
        if (auto link = get_link(ctx); link && extra.defined() && link->on_stream(g)) {
            auto joint = link->take(g, extra);
            if (joint.joined.defined()) {
                return {g, joint.joined, joint.scalar.view(gate.sizes())};
            }
        }
        y = pack_aligned(y);
        const int d = y.size(-1);
        auto upstream = pack_gradient(g, y, d);
        auto update = grads[0].is_same(extra) ? upstream : pack_gradient(extra, y, d);
        auto dy = at::empty_like(y);
        const int64_t blocks = (y.numel() + 4095) / 4096;
        auto partials = at::empty({blocks}, y.options().dtype(at::kFloat));
        gate_launch(upstream, y.data_ptr(), gate.data_ptr<float>(), update, dy.data_ptr(),
                    partials.data_ptr<float>(), y.numel(), d, c10::cuda::getCurrentCUDAStream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {grads[0], dy, partials.sum().view(gate.sizes())};
    }
};

// Each lane handles eight channels. The backward writes one partial
// per group of rows for the subsequent FP32 reduction.
void norm_forward(const void*, const void*, const float*, void*, void*, float*,
                  int, int, float, cudaStream_t);
void norm_backward(const void*, const void*, const float*, const float*, GradView,
                   GradView, void*, void*, float*, int, int, int, cudaStream_t,
                   const float*, void*, float*);

void sum_launch(const float*, float*, int, const float*, float*, cudaStream_t);

// A private update edge can carry the combined gradient directly if
// nothing else observes it, and neither input receives another contribution.
static bool private_pair(ScalarLink* link, const Tensor& update) {
#if TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR == 8
    using namespace torch::autograd;
    const auto* info = get_current_graph_task_exec_info();
    if (!info || !info->empty() || get_current_graph_task_keep_graph()
            || at::GradMode::is_enabled()) return false;
    auto consumer = get_current_node();
    if (!consumer || !consumer->post_hooks().empty()) return false;
    const auto& edges = consumer->next_edges();
    const auto& producer = update.grad_fn();
    if (!producer || edges.size() < 2 || edges[0].function != producer
            || edges[1].function != producer || !producer->pre_hooks().empty()
            || !producer->tensor_pre_hooks().empty() || !producer->post_hooks().empty()
            || !producer->retains_grad_hooks().empty()) return false;
    // Two edges owned by this consumer and the saved identity view each
    // keep a reference to the producer. Pin its other output, if live,
    // while accounting for its reference. Any other owner (e.g. a branch
    // or an additional backward root) requires the standalone derivative.
    const auto out = link->residual.lock();
    const bool live = out.isTensor() && out.toTensor().grad_fn() == producer;
    return producer.use_count() == 3 + int(live);
#else
    return false;
#endif
}

// Both fresh outputs have the same shape. Share the launchers across
// the eager node and the custom Function used for tensor transforms.
struct ChannelGateNorm : torch::autograd::Function<ChannelGateNorm> {
    static variable_list compute(const Tensor& x, const Tensor& y, const Tensor& gate,
                                 double epsilon, Tensor& rstd) {
        const c10::cuda::CUDAGuard device(x.device());
        const int d = x.size(-1);
        TORCH_CHECK(x.scalar_type() == at::kBFloat16 && y.scalar_type() == at::kBFloat16
                    && x.sizes() == y.sizes() && gate.dim() == 1 && gate.numel() == d
                    && x.device() == y.device() && x.device() == gate.device()
                    && aligned(x) && aligned(y) && aligned(gate)
                    && d >= 512 && d <= 2048 && d % 256 == 0
                    && x.numel() > 0 && x.numel() <= INT_MAX);
        const int rows = x.numel() / d;
        auto s = at::empty_like(x);
        auto n = at::empty_like(x);
        rstd = at::empty({rows}, gate.options());
        norm_forward(x.resolve_neg().data_ptr(), y.resolve_neg().data_ptr(), gate.resolve_neg().data_ptr<float>(),
                     s.data_ptr(), n.data_ptr(), rstd.data_ptr<float>(), rows, d,
                     float(epsilon), c10::cuda::getCurrentCUDAStream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {s, n};
    }

    static variable_list gradients(const variable_list& saved, const variable_list& grads,
                                   ScalarLink* link) {
        // Saved-tensor hooks can replace s. Use an actual upstream
        // gradient as the shape and device authority before indexing.
        const auto& upstream = grads[0].defined() ? grads[0] : grads[1];
        TORCH_CHECK(upstream.defined() && upstream.sizes() == saved[0].sizes()
                    && upstream.device() == saved[0].device());
        const c10::cuda::CUDAGuard device(upstream.device());
        auto s = pack_aligned(saved[0]);
        auto y = pack_aligned(saved[1]);
        auto gate = pack_aligned(saved[2]);
        auto rstd = saved[3].resolve_neg().contiguous();
        const int d = upstream.size(-1);
        const int rows = upstream.numel() / d;
        TORCH_CHECK(y.sizes() == s.sizes()
                    && s.scalar_type() == at::kBFloat16 && y.scalar_type() == at::kBFloat16
                    && gate.numel() == d && rstd.numel() == rows
                    && s.device() == y.device() && s.device() == gate.device()
                    && s.device() == rstd.device());
        // Retain any packed storage through the launch.
        Tensor first = grads[0], second = grads[1];
        auto gs = pack_gradient(first, s, d);
        auto gn = grads[0].is_same(grads[1]) ? gs : pack_gradient(second, s, d);
        auto dx = at::empty_like(s);
        const int group = std::min(16, (rows + 1023) / 1024);
        auto partials = at::empty({(rows + group - 1) / group, d}, gate.options());
        // Keep the temporary buffers on the producer stream. Calls to the
        // backward node outside a graph task have no completion callback.
        if (link && (!link->on_stream(s) || dx.is_inference()
                     || torch::autograd::get_current_graph_task_id() < 0))
            link = nullptr;
        const bool direct = link && private_pair(link, y);
        Tensor joined, da;
        if (link) {
            joined = at::empty_like(y);
            da = at::empty({partials.size(0)}, gate.options());
        }
        auto dy = direct ? joined : at::empty_like(y);
        norm_backward(s.data_ptr(), y.data_ptr(), gate.data_ptr<float>(), rstd.data_ptr<float>(),
                      gs, gn, dx.data_ptr(), direct ? nullptr : dy.data_ptr(),
                      partials.data_ptr<float>(), rows, d, group, c10::cuda::getCurrentCUDAStream(),
                      link ? link->alpha.data_ptr<float>() : nullptr,
                      link ? joined.data_ptr() : nullptr, link ? da.data_ptr<float>() : nullptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        Tensor dg, scalar;
#if TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR == 8
        if (partials.size(0) == 1024) {
            dg = at::empty_like(gate);
            if (link) scalar = at::empty({}, gate.options());
            sum_launch(partials.data_ptr<float>(), dg.data_ptr<float>(), d,
                       link ? da.data_ptr<float>() : nullptr,
                       link ? scalar.data_ptr<float>() : nullptr,
                       c10::cuda::getCurrentCUDAStream());
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else
#endif
        {
            dg = partials.sum(0);
            if (link) scalar = da.sum();
        }
        if (link) link->publish(std::make_shared<Prepared>(Prepared{dx, dy, joined, scalar}));
        return {dx, dy, dg};
    }

    static variable_list forward(AutogradContext* ctx, const Tensor& x, const Tensor& y,
                                 const Tensor& gate, double epsilon) {
        Tensor rstd;
        auto out = compute(x, y, gate, epsilon, rstd);
        ctx->save_for_backward({out[0], y, gate, rstd});
        return out;
    }

    static variable_list backward(AutogradContext* ctx, variable_list grads) {
        auto result = gradients(ctx->get_saved_variables(), grads, nullptr);
        result.emplace_back();  // epsilon
        return result;
    }
};

// In ordinary eager execution only x, y and gate have gradient edges.
// Save the residual as an output to avoid a reference cycle through
// grad_fn. The scalar producer, when present, lives on both input edges.
struct ChannelBackward final : torch::autograd::Node {
    torch::autograd::SavedVariable residual, update, scale;
    Tensor stats;
    c10::intrusive_ptr<torch::CustomClassHolder> owner;

    ChannelBackward(const Tensor& x, const Tensor& y, const Tensor& gate, Tensor rstd)
        : Node(torch::autograd::collect_next_edges(x, y, gate)),
          update(y, false), scale(gate, false), stats(std::move(rstd)) {
        if (y.output_nr() == 1 && x.output_nr() == 0 && x.grad_fn() == y.grad_fn()) {
            auto* source = dynamic_cast<torch::autograd::CppNode<ScalarGate>*>(next_edges()[1].function.get());
            if (source) {
                auto* scalar = get_link(&source->ctx_);
                if (scalar && scalar->on_stream(x))
                    owner = source->ctx_.saved_data.at("link").toCapsule();
            }
        }
    }

    variable_list apply(variable_list&& grads) override {
        std::lock_guard<std::mutex> lock(mutex_);
        return ChannelGateNorm::gradients(
            {residual.unpack(shared_from_this()), update.unpack(), scale.unpack(), stats}, grads,
            static_cast<ScalarLink*>(owner.get()));
    }

    void release_variables() override {
        std::lock_guard<std::mutex> lock(mutex_);
        residual.reset_data();
        update.reset_data();
        scale.reset_data();
        stats.reset();
        owner.reset();
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("norm", [](const Tensor& x, const Tensor& y, const Tensor& gate, double eps) {
        if (at::functorch::functorchTLSAccessor() || at::SavedTensorDefaultHooks::get_hooks()
                || x._fw_grad(0).defined() || y._fw_grad(0).defined() || gate._fw_grad(0).defined()) {
            auto out = ChannelGateNorm::apply(x, y, gate, eps);
            return std::make_tuple(out[0], out[1]);
        }
        const bool track = at::GradMode::is_enabled()
            && (x.requires_grad() || y.requires_grad() || gate.requires_grad());
        at::NoGradGuard guard;
        Tensor rstd;
        auto out = ChannelGateNorm::compute(x, y, gate, eps, rstd);
        if (track) {
            auto node = std::shared_ptr<ChannelBackward>(
                new ChannelBackward(x, y, gate, std::move(rstd)), torch::autograd::deleteNode);
            torch::autograd::create_gradient_edge(out[0], node);
            torch::autograd::create_gradient_edge(out[1], node);
            node->residual = torch::autograd::SavedVariable(out[0], true);
        }
        return std::make_tuple(out[0], out[1]);
    });
    m.def("add", [](const Tensor& x, const Tensor& y, const Tensor& gate) {
        return ScalarGate::apply(x, y, gate);
    });
}
"""

_GATE_CUDA = _GRAD_VIEW + r"""
#include <array>
#include <cuda_pipeline.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

struct alignas(16) Pack { __nv_bfloat16 v[8]; };

// Limit cache priority to the most recently produced end of each
// residual, which is read first by the reverse traversal that follows.
// Leave some of SM90's L2 for the update, statistics and coefficients.
// These are eviction hints only. No cache space is reserved.
constexpr int recent_packs = (40 << 20) / sizeof(Pack);

__device__ __forceinline__ unsigned long long cache_hint(bool reuse) {
    unsigned long long high, low;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(high));
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(low));
    return reuse ? high : low;
}

__device__ __forceinline__ Pack load_pack(const Pack* p, bool reuse) {
#if __CUDA_ARCH__ >= 800
    uint4 q;
    asm("ld.global.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w) : "l"(p), "l"(cache_hint(reuse)));
    Pack data;
    memcpy(&data, &q, sizeof(data));
    return data;
#else
    return *p;
#endif
}

__device__ __forceinline__ void store_residual(Pack* p, Pack data, bool reuse) {
#if __CUDA_ARCH__ >= 800
    uint4 q;
    memcpy(&q, &data, sizeof(q));
    asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(p), "r"(q.x), "r"(q.y), "r"(q.z), "r"(q.w), "l"(cache_hint(reuse)) : "memory");
#else
    *p = data;
#endif
}

template<bool Strided, bool Required = false>
__device__ __forceinline__ Pack read_grad(GradView g, int row, int index, int column = threadIdx.x) {
    if constexpr (!Required) {
        if (!g.data) return {};
    }
    if constexpr (!Strided) {
        return static_cast<const Pack*>(g.data)[index];
    } else {
        int64_t base = 0;
        if (g.group_rows) {
            const int group = row / g.group_rows;
            row -= group * g.group_rows;
            base = group * g.group_pitch;
        }
        const auto* p = static_cast<const __nv_bfloat16*>(g.data) + base + row * g.pitch;
        if (!g.scalar) return reinterpret_cast<const Pack*>(p)[column];
        const auto value = *p;
        Pack v;
        #pragma unroll
        for (int k = 0; k < 8; ++k) v.v[k] = value;
        return v;
    }
}

template<bool Backward, bool Accumulate, bool Strided = false>
__global__ void scalar_gate(GradView x, const Pack* y, const float* gate,
                            GradView extra, Pack* out, float* partials, int n, int width) {
    const float a = *gate;
    // Traverse recently produced gradients first without changing
    // the reduction order of either the scalar or channel gradients.
    const int block = Backward ? gridDim.x - 1 - blockIdx.x : blockIdx.x;
    float dot = 0.f;
    constexpr int iterations = Backward ? 2 : 1;
    #pragma unroll
    for (int j = 0; j < iterations; ++j) {
        const int i = (block * iterations + j) * blockDim.x + threadIdx.x;
        if (i < n) {
            // Map a flat pack to a token only for non-dense gradients.
            // Keep the two packs per lane and the original FP32 sum tree.
            const int row = Strided ? i / width : 0;
            const int column = i - row * width;
            Pack u = Backward ? read_grad<Strided, true>(x, row, i, column)
                              : load_pack(static_cast<const Pack*>(x.data) + i, false);
            Pack v = y[i], z, e;
            if constexpr (Accumulate) e = read_grad<Strided, true>(extra, row, i, column);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float g = __bfloat162float(u.v[k]);
                float update = __bfloat162float(v.v[k]);
                if constexpr (Backward) {
                    dot += g * update;
                    auto dy = __float2bfloat16_rn(g * a);
                    // Round each contribution before the BF16 gradient join.
                    if constexpr (Accumulate) dy = __hadd(dy, e.v[k]);
                    z.v[k] = dy;
                } else {
                    z.v[k] = __float2bfloat16_rn(__fmaf_rn(a, update, g));
                }
            }
            if constexpr (Backward) out[i] = z;
            else store_residual(out + i, z, i >= n - recent_packs);
        }
    }
    if constexpr (Backward) {
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, d);
        __shared__ float sums[8];
        if ((threadIdx.x & 31) == 0) sums[threadIdx.x >> 5] = dot;
        __syncthreads();
        if (threadIdx.x < 8) {
            dot = sums[threadIdx.x];
            #pragma unroll
            for (int d = 4; d > 0; d >>= 1) dot += __shfl_down_sync(0xffu, dot, d, 8);
            if (!threadIdx.x) partials[block] = dot;
        }
    }
}

void gate_launch(GradView x, const void* y, const float* gate, GradView extra,
                 void* out, float* partials, int count, int d, cudaStream_t stream) {
    const int n = count / 8;
    const int packs = partials ? 512 : 256;
    auto kernel = !partials ? scalar_gate<false, false> :
                  (extra.data ? scalar_gate<true, true> : scalar_gate<true, false>);
    if (partials && (x.strided(d) || extra.strided(d)))
        kernel = extra.data ? scalar_gate<true, true, true> : scalar_gate<true, false, true>;
    kernel<<<(n + packs - 1) / packs, 256, 0, stream>>>(
        x, static_cast<const Pack*>(y), gate, extra, static_cast<Pack*>(out), partials, n, d / 8);
}

// The aligned FP32 sum over 1024 partial rows in ATen 2.8 uses
// 16 groups of 4 rows, four accumulators per thread and a final
// tree across the groups. Keep that order but fit all groups for
// eight adjacent channels in one block, avoiding global staging.
__device__ __forceinline__ float reduce_four_rows(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    return v;
}

__global__ void channel_sum(const float* in, float* out, int d,
                            const float* da, float* scalar) {
    const int t = threadIdx.x;
    // The optional first block sums the scalar gate alongside the channel
    // gradient. Match ATen's contiguous FP32 sum of 1024 elements: four per
    // thread, then a tree across the eight warps and ascending lane strides.
    if (da && blockIdx.x == 0) {
        __shared__ float sums[256];
        if (t < 256) {
            const float4 v = reinterpret_cast<const float4*>(da)[t];
            sums[t] = ((v.x + v.y) + v.z) + v.w;
        }
        __syncthreads();
        if (t < 32) {
            float total = ((sums[t] + sums[t + 128]) + (sums[t + 64] + sums[t + 192]))
                        + ((sums[t + 32] + sums[t + 160]) + (sums[t + 96] + sums[t + 224]));
            #pragma unroll
            for (int stride = 1; stride < 32; stride *= 2)
                total += __shfl_down_sync(0xffffffffu, total, stride);
            if (!t) *scalar = total;
        }
        return;
    }
    const int c = (blockIdx.x - int(da != nullptr)) * 8 + (t & 7);
    const int row = t / 8;
    float sums[4] = {};
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        sums[i % 4] += in[(row + 64 * i) * d + c];
    }
    float v = reduce_four_rows(((sums[0] + sums[1]) + sums[2]) + sums[3]);
    __shared__ float groups[16 * 8];
    if ((t & 31) < 8) groups[(t / 32) * 8 + (t & 7)] = v;
    __syncthreads();
    if (t < 32) {
        float total = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) total += groups[t + 32 * i];
        total = reduce_four_rows(total);
        if (t < 8) out[c] = total;
    }
}

void sum_launch(const float* in, float* out, int d, const float* da,
                float* scalar, cudaStream_t stream) {
    channel_sum<<<d / 8 + int(da != nullptr), 512, 0, stream>>>(in, out, d, da, scalar);
}

struct alignas(16) Coeff { float v[8]; };

// Alternate shared slots. The barrier for the next row also ensures
// that every warp finished reading the preceding row before reuse.
template<int Warps>
__device__ __forceinline__ float row_sum(float a, int row) {
    __shared__ float slots[2][Warps];
    float* partial = slots[row & 1];
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) a += __shfl_xor_sync(0xffffffffu, a, d);
    if (!(threadIdx.x & 31)) partial[threadIdx.x >> 5] = a;
    __syncthreads();
    constexpr int padded = Warps <= 2 ? 2 : (Warps <= 4 ? 4 : 8);
    float b[padded] = {};
    #pragma unroll
    for (int i = 0; i < Warps; ++i) b[i] = partial[i];
    #pragma unroll
    for (int d = padded / 2; d > 0; d >>= 1) {
        #pragma unroll
        for (int i = 0; i < d; ++i) b[i] += b[i + d];
    }
    return b[0];
}

// Keep enough blocks resident to overlap row reductions with the
// next memory transfers without spilling the live gradient accumulators.
// In the joint VJP with a shared upstream gradient, groups of four
// or eight blocks balance the grid of roughly 1024 blocks on SM90.
// With two warps per block, eight still leaves ample registers.
template<int Warps, bool Shared>
constexpr int joint_blocks = Shared && (Warps == 2 || Warps == 4) ? 8 :
                             Shared && Warps == 8 ? 4 : 24 / Warps;

template<int Warps, bool Backward, bool Shared, bool Joint, bool Strided>
__global__ __launch_bounds__(Warps * 32, (Joint ? joint_blocks<Warps, Shared> : 1))
void channel_norm(
        const Pack* x, const Pack* y, const Coeff* gate, GradView gs,
        GradView gn, const float* saved, Pack* __restrict__ out, Pack* __restrict__ second,
        float* __restrict__ stats, int rows, int group, float eps,
        const float* alpha, Pack* __restrict__ joined, float* da) {
    const float scalar = Joint ? *alpha : 0.f;
    // Bound the length of the scalar reduction chain across a row group.
    // Four independent FP32 accumulators also allow the products to overlap.
    float accum[4] = {};
    constexpr int packs = Warps * 32;
    constexpr int width = packs * 8;
    const int t = threadIdx.x;
    const Coeff scale = gate[t];
    const float inv = 1.f / float(width);
    Coeff dg = {};
    // Start from recently produced residuals in forward. Backward
    // writes its partials in the same order as the reduction consumes.
    const int block = Backward ? blockIdx.x : gridDim.x - 1 - blockIdx.x;
    const int begin = block * group;
    const int end = Backward ? min(begin + group, rows) : begin + 1;
    // Load the next row before the current row's dependent reduction.
    int first = begin * packs + t;
    // In the joint backward both gate gradients remain live across the
    // loop. Pair the residual and update copies in one asynchronous
    // group per row. Each lane reads only its own double-buffered data.
    constexpr bool stage = Joint;
    // For two and five warps the third copy shortens the lifetime of
    // gradient registers enough to run a single iteration per loop.
    // Shared implies a live, identical upstream on both output edges.
    constexpr bool stage_grad = Joint && Shared && !Strided && (Warps == 2 || Warps == 5);
    __shared__ Pack gradients[2][stage_grad ? packs : 1];
    __shared__ Pack residuals[2][stage ? packs : 1];
    __shared__ Pack updates[2][stage ? packs : 1];
    Pack a_next, u_next;
    if constexpr (stage) {
        __pipeline_memcpy_async(&updates[0][t], y + first, sizeof(Pack));
        __pipeline_memcpy_async(&residuals[0][t], x + first, sizeof(Pack));
        if constexpr (stage_grad)
            __pipeline_memcpy_async(&gradients[0][t], static_cast<const Pack*>(gn.data) + first, sizeof(Pack));
        __pipeline_commit();
    } else {
        a_next = x[first];
        // A later backward may reuse the update.
        u_next = load_pack(y + first, true);
    }
    Pack gs_next, gn_next;
    float rs_next;
    if constexpr (Backward) {
        rs_next = saved[begin];
        // Materialize a missing output gradient in registers. Keep the
        // same FP32 operations and rounding order as for all-zero tensors.
        if constexpr (!stage_grad) gn_next = read_grad<Strided, Shared>(gn, begin, first);
        if constexpr (!Shared) gs_next = read_grad<Strided>(gs, begin, first);
    }
    // With distinct gradients the second iteration spills registers
    // on wide rows. Four- and five-warp blocks have headroom for it.
    // At seven warps one iteration allows a fourth resident block.
    // At 32 resident warps the one-row loop keeps register use below
    // the 64-register limit for each lane.
    constexpr bool unroll_pair = Shared ? (Warps != 4 && Warps < 7) : (Warps == 4 || Warps == 5);
    constexpr int unroll_rows = stage && !stage_grad && unroll_pair ? 2 : 1;
    #pragma unroll unroll_rows
    for (int row = begin; row < end; ++row) {
        const int i = row * packs + t;
        Pack a, u;
        if constexpr (stage) {
            const int slot = (row - begin) & 1;
            if (row + 1 < end) {
                __pipeline_memcpy_async(&updates[slot ^ 1][t], y + i + packs, sizeof(Pack));
                __pipeline_memcpy_async(&residuals[slot ^ 1][t], x + i + packs, sizeof(Pack));
                if constexpr (stage_grad)
                    __pipeline_memcpy_async(&gradients[slot ^ 1][t],
                                            static_cast<const Pack*>(gn.data) + i + packs, sizeof(Pack));
            }
            // Commit an empty group on the last row so the same wait
            // completes the current copy, including for one-row tails.
            __pipeline_commit();
            __pipeline_wait_prior(1);
            if constexpr (stage_grad) gn_next = gradients[slot][t];
            a = residuals[slot][t];
            u = updates[slot][t];
        } else {
            a = a_next;
            u = u_next;
        }
        Pack r, n, s_grad, n_grad, joint;
        float dot = 0.f, z[8];
        float rs;
        if constexpr (Backward) {
            rs = rs_next;
            n_grad = gn_next;
            s_grad = Shared ? n_grad : gs_next;
            if (row + 1 < end) {
                rs_next = saved[row + 1];
                if constexpr (!stage) {
                    a_next = x[i + packs];
                    u_next = load_pack(y + i + packs, true);
                }
                if constexpr (!stage_grad)
                    gn_next = read_grad<Strided, Shared>(gn, row + 1, i + packs);
                if constexpr (!Shared) gs_next = read_grad<Strided>(gs, row + 1, i + packs);
            }
        }
        // Match the eight consecutive products in the Triton reduction.
        // The compiler rounds the second product before the first FMA.
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k = j < 2 ? 1 - j : j;
            if constexpr (Backward) {
                z[k] = __bfloat162float(a.v[k]) * rs;
                dot = __fmaf_rn(__bfloat162float(n_grad.v[k]), z[k], dot);
            } else {
                r.v[k] = __float2bfloat16_rn(__fmaf_rn(
                    scale.v[k], __bfloat162float(u.v[k]), __bfloat162float(a.v[k])));
                z[k] = __bfloat162float(r.v[k]);
                dot = __fmaf_rn(z[k], z[k], dot);
            }
        }
        const float total = row_sum<Warps>(dot, row);
        if constexpr (!Backward) {
            rs = rsqrtf(__fmaf_rn(total, inv, eps));
            if (!t) stats[row] = rs;
        }
        if constexpr (Backward) {
            // Convert adjacent channels together. Both update terms round
            // to BF16 before the join, while both reductions use FP32.
            #pragma unroll
            for (int k = 0; k < 8; k += 2) {
                float g[2];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int c = k + j;
                    const float v = __bfloat162float(n_grad.v[c]) - z[c] * (total * inv);
                    g[j] = __bfloat162float(s_grad.v[c]) + rs * v;
                    dg.v[c] += g[j] * __bfloat162float(u.v[c]);
                }
                const auto residual = __floats2bfloat162_rn(g[0], g[1]);
                const auto channel = __floats2bfloat162_rn(g[0] * scale.v[k], g[1] * scale.v[k + 1]);
                memcpy(&r.v[k], &residual, sizeof(residual));
                memcpy(&n.v[k], &channel, sizeof(channel));
                if constexpr (Joint) {
                    // ReZero sees the rounded residual gradient.
                    const float2 grad = __bfloat1622float2(residual);
                    accum[k & 3] += grad.x * __bfloat162float(u.v[k]);
                    accum[(k + 1) & 3] += grad.y * __bfloat162float(u.v[k + 1]);
                    const auto both = __hadd2(__floats2bfloat162_rn(grad.x * scalar, grad.y * scalar), channel);
                    memcpy(&joint.v[k], &both, sizeof(both));
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) n.v[k] = __float2bfloat16_rn(z[k] * rs);
        }
        if constexpr (Backward) out[i] = r;
        else store_residual(out + i, r, i < recent_packs);
        if constexpr (Joint) {
            if (second) second[i] = n;
        } else {
            second[i] = n;
        }
        if constexpr (Joint) joined[i] = joint;
    }
    if constexpr (Joint) {
        const float sum = (accum[0] + accum[1]) + (accum[2] + accum[3]);
        float dot = row_sum<Warps>(sum, end);
        if (!t) da[block] = dot;
    }
    if constexpr (Backward) {
        reinterpret_cast<Coeff*>(stats)[blockIdx.x * packs + t] = dg;
    }
}

template<bool Backward, bool Shared=false, bool Joint=false, bool Strided=false>
static void norm_launch(const void* x, const void* y, const float* gate, const float* saved,
                 GradView gs, GradView gn, void* out, void* second, float* stats,
                 int rows, int d, int group, float eps, cudaStream_t stream,
                 const float* alpha=nullptr, void* joined=nullptr, float* da=nullptr) {
    // Each warp handles 256 channels. Specialize both the row stride
    // and the number of partials in the shared-memory reduction.
    static constexpr auto kernels = std::array{
        channel_norm<2,Backward,Shared,Joint,Strided>, channel_norm<3,Backward,Shared,Joint,Strided>,
        channel_norm<4,Backward,Shared,Joint,Strided>, channel_norm<5,Backward,Shared,Joint,Strided>,
        channel_norm<6,Backward,Shared,Joint,Strided>, channel_norm<7,Backward,Shared,Joint,Strided>,
        channel_norm<8,Backward,Shared,Joint,Strided>};
    auto kernel = kernels[d / 256 - 2];
    kernel<<<(rows + group - 1) / group, d / 8, 0, stream>>>(
        static_cast<const Pack*>(x), static_cast<const Pack*>(y), reinterpret_cast<const Coeff*>(gate),
        gs, gn, saved, static_cast<Pack*>(out),
        static_cast<Pack*>(second), stats, rows, group, eps, alpha, static_cast<Pack*>(joined), da);
}

void norm_forward(const void* x, const void* y, const float* gate, void* s, void* n,
                  float* rstd, int rows, int d, float eps, cudaStream_t stream) {
    norm_launch<false>(x, y, gate, nullptr, {}, {}, s, n, rstd, rows, d, 1, eps, stream);
}

void norm_backward(const void* s, const void* y, const float* gate, const float* rstd,
                   GradView gs, GradView gn, void* dx, void* dy, float* partial,
                   int rows, int d, int group, cudaStream_t stream,
                   const float* alpha, void* joined, float* da) {
    // Equal pointers can describe different broadcasts or row strides.
    const bool strided = gs.strided(d) || gn.strided(d);
    const bool shared = gs.data && gs.data == gn.data
                        && gs.scalar == gn.scalar && gs.pitch == gn.pitch
                        && gs.group_rows == gn.group_rows && gs.group_pitch == gn.group_pitch;
    auto launch = alpha ? (shared ? norm_launch<true,true,true> : norm_launch<true,false,true>)
                        : (shared ? norm_launch<true,true> : norm_launch<true,false>);
    if (strided)
        launch = alpha ? (shared ? norm_launch<true,true,true,true> : norm_launch<true,false,true,true>)
                       : (shared ? norm_launch<true,true,false,true> : norm_launch<true,false,false,true>);
    launch(s, y, gate, rstd, gs, gn, dx, dy, partial, rows, d, group, 0.f, stream, alpha, joined, da);
}
"""


@lru_cache(maxsize=1)
def _native_gate():
    """Build the PyTorch 2.8 SM90 scaled-residual extension lazily; return None otherwise."""
    if not torch.__version__.startswith("2.8."):
        return None
    import hashlib
    import warnings
    from torch.utils.cpp_extension import CUDA_HOME, load_inline

    if not CUDA_HOME:
        return None
    tag = hashlib.sha256((_GATE_CPP + _GATE_CUDA).encode()).hexdigest()[:12]
    try:
        return load_inline(
            name="fr_scaled_" + tag,
            cpp_sources=_GATE_CPP,
            cuda_sources=_GATE_CUDA,
            extra_cflags=["-O2"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90,code=sm_90"],
            no_implicit_headers=True,
        )
    except (ImportError, OSError, RuntimeError, TypeError) as exc:
        warnings.warn(f"CUDA scaled residuals unavailable, using Triton: {exc}", RuntimeWarning)
        return None


__all__ = ["_native_gate"]

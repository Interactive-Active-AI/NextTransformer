"""On-demand SM90 C++/CUDA extension and dispatch helpers for paired xHC read, sparse write, and causal temporal mixing."""

from __future__ import annotations

from functools import lru_cache

import torch

from flash_residuals.ops.common._launch import current_raw_stream, is_sm90


def _restore_projection(tiles: torch.Tensor) -> torch.Tensor:
    """Undo `pack_mma` for a standalone read or a partial backward.

    Each 16-row tile contains two 16-column MMA fragments followed by
    a four-column tail. Copy the BF16 pairs directly into padded rows.
    """
    src = tiles.reshape(-1, 576)
    w = tiles.new_zeros((src.size(0), 16, 64))
    # MMA lane = (row % 8) * 4 + column_pair % 4. Packed words
    # alternate low/high rows, then low/high column groups.
    body = src[:, :512].view(-1, 2, 8, 4, 2, 2, 2)
    w[:, :, :32].view(-1, 2, 8, 2, 2, 4, 2).copy_(body.permute(0, 5, 2, 1, 4, 3, 6))
    tail = src[:, 512:].view(-1, 8, 2, 2, 2)
    w[:, :, 32:36].view(-1, 2, 8, 2, 2).copy_(tail.permute(0, 3, 1, 2, 4))
    return w.view(-1, 64)


def _native_write(device: int):
    """Return the SM90 native sparse-write entry point for `device`, or None."""
    if not is_sm90(device):
        return None
    ops = _native_xhc()
    return ops.write if ops is not None else None


def _try_native_eager_read(
    streams: torch.Tensor,
    active_idx: torch.Tensor,
    params: tuple,
    temporal: tuple,
    eps: float | int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Run the SM90 native paired xHC read when eligible, or return None."""
    if not (type(eps) is float and is_sm90(streams.get_device()) and streams.size(-1) in (1024, 1536)):
        return None
    native = _native_xhc()
    if native is None:
        return None
    result = native.eager_read(
        streams, active_idx, params, temporal, eps, torch.is_autocast_enabled("cuda")
    )
    if result is None:
        return None
    out, local, post, residual, staged = result
    if residual._base is streams:
        residual._xhc_prefill = staged
        local._xhc_residual = residual
        local._xhc_idx = active_idx
    return out, local, post


def _try_native_paired_write(
    streams: torch.Tensor,
    output: torch.Tensor,
    active_idx: torch.Tensor,
    h_local: torch.Tensor,
    h_post: torch.Tensor,
) -> torch.Tensor | None:
    """Consume a staged paired-read buffer via the SM90 native sparse write when eligible."""
    staged = streams.__dict__.get("_xhc_prefill")
    if staged is None or streams.size(-1) not in (1024, 1536) or torch.compiler.is_compiling():
        return None
    dest, version, idx_version, producer, (valid, idx), active_dots = staged
    device = streams.get_device()
    if not (
        streams._version == version
        and active_idx._version == idx_version
        and torch.cuda.current_device() == device
        and current_raw_stream(device) == producer
        and type(streams) is type(h_local) is type(output) is torch.Tensor
        and type(h_post) is torch.Tensor
    ):
        return None
    write = _native_write(device)
    if write is None or streams.__dict__.pop("_xhc_prefill", None) is not staged:
        return None
    result = write(streams, output, idx, h_local, h_post, dest, valid, active_dots)
    if result is not None:
        return result
    streams._xhc_prefill = staged
    return None


# The paired write fills the private read buffer with four active
# streams. Its VJP passes the full incoming gradient back to _XhcRead.
_XHC_CPP = r"""
#include <ATen/ops/empty.h>
#include <ATen/ops/mm.h>
#include <ATen/autocast_mode.h>
#include <ATen/ops/t.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/SavedTensorHooks.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/csrc/autograd/engine.h>
#include <torch/csrc/autograd/graph_task.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <torch/csrc/utils/pybind.h>

using at::Tensor;

cudaError_t project_rms(const void*, const void*, const void*, const int64_t*,
                        const float*, const void*, const float*, const float*,
                        const void*, void*, void*, int, int, cudaStream_t, bool);

// A reduction across streams can return a zero-stride view of [B, T, D].
// Recheck at both consumers since the autograd engine may accumulate
// other contributions, and hooks can change the gradient or its layout.
static bool shared_stream_grad(const Tensor& g, const Tensor& x) {
    if (g.is_contiguous() || !g.sizes().equals(x.sizes()) || g.stride(2) != 0) return false;
    const auto d = x.size(3);
    return g.device() == x.device() && g.scalar_type() == at::kBFloat16 && !g.is_neg() &&
           g.stride(3) == 1 && (g.size(1) == 1 || g.stride(1) == d) &&
           (g.size(0) == 1 || g.stride(0) == g.size(1)*d) &&
           reinterpret_cast<uintptr_t>(g.data_ptr()) % 16 == 0;
}

static bool paired_backward(const Tensor& w, const Tensor& dl, const Tensor& x, const Tensor& idx,
                            const Tensor& r, const Tensor& dr, const Tensor& local,
                            const Tensor& pre, const Tensor& dout, const Tensor& ds, bool compact) {
    // Check actual storage on each call, including tensors restored by
    // saved-tensor hooks. The generic Triton path handles other layouts.
    if (x.dim() != 4 || !x.is_cuda() || x.size(2) != 16 || x.numel() > INT_MAX)
        return false;
    const auto d = x.size(3);
    if (d != 1024 && d != 1536) return false;
    const auto m = x.numel() / (16*d);
    if (m < 1024 || m % 8) return false;
    auto valid = [&](const Tensor& a, int64_t count, at::ScalarType type) {
        return a.device() == x.device() && a.scalar_type() == type &&
               a.numel() == count && a.is_contiguous() &&
               (reinterpret_cast<uintptr_t>(a.data_ptr()) % 8 == 0);
    };
    const bool shared = shared_stream_grad(dr, x);
    if (!valid(x, x.numel(), at::kBFloat16) || !valid(ds, x.numel(), at::kBFloat16) ||
        (!shared && (!valid(dr, x.numel(), at::kBFloat16) || dr.is_neg())) ||
        !valid(dout, m*d, at::kBFloat16) ||
        !valid(idx, 4, at::kLong) || !valid(r, m, at::kFloat) ||
        !valid(local, m*16, at::kFloat) || !valid(pre, m*16, at::kFloat) ||
        !valid(w, 4*d*(compact ? 36 : 64), at::kBFloat16) || !valid(dl, m*64, at::kBFloat16) ||
        (compact && (reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 != 0 || w.is_neg())))
        return false;
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = c10::cuda::getCurrentCUDAStream();
    auto packed = compact ? Tensor() : at::empty({4*d, 36}, w.options());
    C10_CUDA_CHECK(project_rms(w.data_ptr(), dl.data_ptr(), x.data_ptr(), idx.data_ptr<int64_t>(),
                               r.data_ptr<float>(), dr.data_ptr(), local.data_ptr<float>(),
                               pre.data_ptr<float>(), dout.data_ptr(), ds.data_ptr(),
                               compact ? nullptr : packed.data_ptr(), d, m, stream, shared));
    return true;
}

using torch::autograd::SavedVariable;
using torch::autograd::variable_list;

void write_launch(const void*, const void*, const int*, const float*, const float*, void*,
                  const bool*, int, int, cudaStream_t);
void write_backward(const void*, const void*, const int*, const float*, const void*,
                    void*, float*, float*, int, int, cudaStream_t, float*, bool);

namespace {
bool aligned(const Tensor& a) {
    return a.is_contiguous() && !a.is_neg() && (reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0);
}

// The sparse VJP can form the four active dot products while both
// operands are in registers. The read can consume them only if it
// receives that very same gradient, unmodified, on the producer stream.
// A graph callback bounds the lifetime even for a partial backward.
// Concurrent backward calls can miss the hint and recompute all dots.
struct ActiveDots {
    struct Result {
        c10::WeakIValue gradient;
        Tensor partial;
        c10::cuda::CUDAStream stream;
        int task;
    };
    std::mutex mutex;
    std::weak_ptr<Result> pending;

    void publish(const Tensor& grad, Tensor partial, int task) {
        auto result = std::make_shared<Result>(Result{
            c10::WeakIValue(at::IValue(grad)), std::move(partial),
            c10::cuda::getCurrentCUDAStream(), task});
        torch::autograd::Engine::get_default_engine().queue_callback([result]() {});
        std::lock_guard<std::mutex> lock(mutex);
        pending = result;
    }

    Tensor take(const Tensor& grad) {
        std::lock_guard<std::mutex> lock(mutex);
        auto p = pending.lock();
        if (!p || p->task != torch::autograd::get_current_graph_task_id() ||
            p->stream != c10::cuda::getCurrentCUDAStream()) return {};
        auto original = p->gradient.lock();
        if (!original.isTensor() || !original.toTensor().is_same(grad) || grad._version() != 0)
            return {};
        pending.reset();
        return std::move(p->partial);
    }
};

// The destination is fresh, and the index snapshot has no gradient.
// Keep four input edges in the same order as the Python sparse write.
struct PairedWriteBackward final : torch::autograd::Node {
    SavedVariable streams, output, indices, local, weights;
    std::shared_ptr<ActiveDots> dots;

    // Only speculate on short paths between read and write. This check
    // limits extra work. Identity and version are checked again at use.
    bool direct_read() const {
        const auto& read = next_edges()[0].function;
        const auto& layer = next_edges()[1];
        if (!read || !layer.function || !read->tensor_pre_hooks().empty()) return false;
        if (layer.function == read) return layer.input_nr == 0;
        for (const auto& edge : layer.function->next_edges())
            if (edge.function == read && edge.input_nr == 0) return true;
        return false;
    }

    PairedWriteBackward(const Tensor& x, const Tensor& out, const Tensor& idx,
                        const Tensor& mix, const Tensor& post)
        : Node(torch::autograd::collect_next_edges(x, out, mix, post)),
          streams(x, false), output(out, false), indices(idx, false),
          local(mix, false), weights(post, false) {}

    variable_list apply(variable_list&& grads) override {
        std::lock_guard<std::mutex> lock(mutex_);
        const c10::cuda::CUDAGuard guard(grads[0].device());
        // Unpack the local coefficients as well for the version check.
        // Their values are consumed in the following read gradient.
        auto x = streams.unpack(), out = output.unpack(), idx = indices.unpack();
        local.unpack();
        auto post = weights.unpack();
        auto g = grads[0];
        bool shared = false;
        if (!aligned(g)) {
            // Scalar, per-token and irregular views need at most one
            // dense feature vector per token when all streams agree.
            if ((x.size(3) == 1024 || x.size(3) == 1536) && g.stride(2) == 0) {
                shared = true;
                if (!shared_stream_grad(g, x))
                    g = g.narrow(2, 0, 1).clone(at::MemoryFormat::Contiguous).expand_as(x);
            } else {
                g = g.clone(at::MemoryFormat::Contiguous);
            }
        }
        const int rows = g.size(0) * g.size(1), d = g.size(3);
        TORCH_CHECK(x.scalar_type() == at::kBFloat16 && g.scalar_type() == at::kBFloat16 &&
                    out.scalar_type() == at::kBFloat16 && x.numel() == g.numel() &&
                    out.numel() == rows*d && idx.numel() == 4 && post.numel() == rows*4);
        auto dy = at::empty(out.sizes(), g.options());
        auto dl = at::empty({g.size(0), g.size(1), 4, 4}, post.options());
        auto dp = at::empty({g.size(0), g.size(1), 4}, post.options());
        Tensor partial;
        const int task = dots ? torch::autograd::get_current_graph_task_id() : -1;
        if (task >= 0 && !at::GradMode::is_enabled() && !dy.is_inference())
            partial = at::empty({g.size(0), g.size(1), 16}, post.options());
        write_backward(x.data_ptr(), out.data_ptr(), idx.data_ptr<int>(), post.data_ptr<float>(),
                       g.data_ptr(), dy.data_ptr(), dl.data_ptr<float>(), dp.data_ptr<float>(),
                       rows, d, c10::cuda::getCurrentCUDAStream(),
                       partial.defined() ? partial.data_ptr<float>() : nullptr, shared);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if (partial.defined()) dots->publish(dy, std::move(partial), task);
        return {g, dy, dl, dp};
    }

    void release_variables() override {
        std::lock_guard<std::mutex> lock(mutex_);
        streams.reset_data();
        output.reset_data();
        indices.reset_data();
        local.reset_data();
        weights.reset_data();
    }
};

Tensor try_write(const Tensor& x, const Tensor& out, const Tensor& idx, const Tensor& local,
                 const Tensor& post, const Tensor& dest, const Tensor& valid,
                 const std::shared_ptr<ActiveDots>& dots) {
    if (!x.is_cuda() || x.dim() != 4 || x.size(2) != 16 || x.scalar_type() != at::kBFloat16 ||
        !aligned(x) || x.numel() <= 0 || x.numel() >= INT_MAX) return {};
    const auto b = x.size(0), t = x.size(1), d = x.size(3);
    auto matches = [&](const Tensor& a, at::IntArrayRef shape, at::ScalarType type) {
        return a.device() == x.device() && a.sizes() == shape && a.scalar_type() == type && aligned(a);
    };
    if (d < 256 || d > 2048 || d % 256 || !matches(out, {b,t,d}, at::kBFloat16) ||
        !matches(idx, {4}, at::kInt) || !matches(local, {b,t,4,4}, at::kFloat) ||
        !matches(post, {b,t,4}, at::kFloat) || !matches(valid, {}, at::kBool) ||
        !matches(dest, x.sizes(), at::kBFloat16) || dest.requires_grad()) return {};
    // The generic Function owns any tensor transforms and saved-tensor
    // hooks. Its fallback will consume the original staged destination.
    if (at::functorch::functorchTLSAccessor() || at::SavedTensorDefaultHooks::get_hooks() ||
        x._fw_grad(0).defined() || out._fw_grad(0).defined() ||
        local._fw_grad(0).defined() || post._fw_grad(0).defined()) return {};
    const bool track = at::GradMode::is_enabled() &&
        (x.requires_grad() || out.requires_grad() || local.requires_grad() || post.requires_grad());
    at::NoGradGuard no_grad;
    const c10::cuda::CUDAGuard guard(x.device());
    write_launch(x.data_ptr(), out.data_ptr(), idx.data_ptr<int>(), local.data_ptr<float>(),
                 post.data_ptr<float>(), dest.data_ptr(), valid.data_ptr<bool>(),
                 b*t, d, c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto result = dest;
    if (track) {
        auto node = std::shared_ptr<PairedWriteBackward>(
            new PairedWriteBackward(x, out, idx, local, post), torch::autograd::deleteNode);
        if (dots && (d == 1024 || d == 1536) && node->direct_read()) node->dots = dots;
        torch::autograd::create_gradient_edge(result, std::move(node));
    }
    return result;
}
} // namespace

void launch_temporal_dw(const void*, const float*, const void*, const void*, float*, float*,
                        int, int, int, bool, cudaStream_t);

void launch_temporal_forward(const void*, const float*, const void*, void*,
                             int, int, int, bool, cudaStream_t);

static bool temporal_tensor(const Tensor& v, const Tensor& x, int64_t numel,
                            at::ScalarType type, int align) {
    return v.device() == x.device() && v.scalar_type() == type && v.numel() == numel &&
           v.is_contiguous() && !v.is_neg() && reinterpret_cast<uintptr_t>(v.data_ptr()) % align == 0;
}

void launch_gate_gradients(const void*, const float*, const float*, const float*, const float*,
                           const float*, const float*, const float*, void*, float*, int, int, int,
                           const float*, const float*, float*, float*, float*, float*, bool, bool, cudaStream_t);

void unpack_gradients(const void*, const float*, float*, float*, float*, float*, float*,
                      float*, float*, int, int, cudaStream_t);

struct TemporalGradients {
    Tensor taps, mix, filters[3], gate;
};

// Called only with validated full reads. Keep the temporary buffers on
// the current stream through their last consumer, including the native
// gate reductions, then release them before allocating the GEMM output.
static variable_list joint_backward(const Tensor& x, const Tensor& pre, Tensor& dout,
                                 const Tensor& dr, const Tensor& idx, const Tensor& logits,
                                 const Tensor& ds, Tensor& dp, Tensor& dl,
                                 const Tensor& partial, TemporalGradients& t, bool amp,
                                 at::TensorList inputs, bool compact) {
    const auto m = x.size(0)*x.size(1), d = x.size(3), kd = 4*d, groups = m/32;
    if (inputs.size() != 8 || m % 32 || groups <= 64 || groups > 256) return {};
    const auto w = inputs[0], r = inputs[1];
    const auto local = inputs[2], flat = inputs[3];
    const auto scales = inputs[4], post = inputs[5];
    const auto dpost = inputs[6], dlocal = inputs[7];
    if (flat.dim() != 2 || flat.size(0) != m || logits.size(0) != m ||
        !temporal_tensor(flat, x, m*kd, at::kBFloat16, 2) ||
        reinterpret_cast<uintptr_t>(logits.data_ptr()) % 8 ||
        !temporal_tensor(scales, x, 3, at::kFloat, 4) ||
        !temporal_tensor(pre, x, m*16, at::kFloat, 16) ||
        !temporal_tensor(post, x, m*4, at::kFloat, 4) ||
        !temporal_tensor(dpost, x, m*4, at::kFloat, 4) ||
        !temporal_tensor(local, x, m*16, at::kFloat, 16) ||
        !temporal_tensor(dlocal, x, m*16, at::kFloat, 16)) return {};
    const float *taps = nullptr, *mix = nullptr;
    float *filters[3] = {}, *dgate = nullptr;
    if (t.taps.defined()) {
        taps = t.taps.data_ptr<float>();
        mix = t.mix.data_ptr<float>();
        dgate = t.gate.data_ptr<float>();
        for (int i = 0; i < 3; ++i) {
            if (t.filters[i].scalar_type() != at::kFloat) return {};
            filters[i] = t.filters[i].data_ptr<float>();
        }
    }
    launch_gate_gradients(logits.data_ptr(), scales.data_ptr<float>(), pre.data_ptr<float>(),
                          post.data_ptr<float>(), local.data_ptr<float>(), dp.data_ptr<float>(),
                          dpost.data_ptr<float>(), dlocal.data_ptr<float>(), dl.data_ptr(),
                          partial.data_ptr<float>(), groups, logits.size(1)/4, d, taps, mix, filters[0], filters[1],
                          filters[2], dgate, amp, dp.numel() == 3*pre.numel(), c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (!paired_backward(w, dl, x, idx, r, dr, local, pre, dout, ds, compact))
        return {};

    t.taps.reset();
    t.mix.reset();
    dp.reset();
    dout.reset();
    auto dw = at::mm(at::t(flat), dl);
    // The GEMM is the last reader of these padded rows. The unpacked
    // parameters can reuse their storage on the same CUDA stream.
    dl.reset();
    const auto opts = partial.options();
    auto wp = at::empty({kd, 16}, opts), wo = at::empty({kd, 4}, opts);
    auto wl = at::empty({kd, 16}, opts), bp = at::empty({16}, opts);
    auto bo = at::empty({4}, opts), bl = at::empty({16}, opts), gates = at::empty({3}, opts);
    TORCH_CHECK(dw.is_contiguous() && dw.size(0) == kd && dw.size(1) == 64);
    unpack_gradients(dw.data_ptr<at::BFloat16>(), partial.data_ptr<float>(), wp.data_ptr<float>(),
                     wo.data_ptr<float>(), wl.data_ptr<float>(), bp.data_ptr<float>(),
                     bo.data_ptr<float>(), bl.data_ptr<float>(), gates.data_ptr<float>(),
                     kd, groups, c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {wp, wo, wl, bp, bo, bl, gates};
}

void launch_read_grad(const void*, const float*, const void*, void*, float*, const void*,
                      const int64_t*, int, int, cudaStream_t, bool, bool);

void launch_temporal_dx(const void*, const float*, const void*, void*,
                        int, int, int, bool, cudaStream_t);

void launch_temporal_read(const void*, const float*, const void*, void*, int, bool,
                          const void*, const float*, void*, float*, const void*,
                          const int64_t*, int, cudaStream_t);

// A complete projection returns parameter gradients directly. The
// generic dispatcher also accepts a partial read and finishes in Triton.
struct ReadGradients {
    Tensor ds, dp, dl, partial, grad;
    variable_list params;
    TemporalGradients sums;
};

static ReadGradients compute_read_gradients(const Tensor& x, const Tensor& pre, const Tensor& dout,
                                 const Tensor& residual, const Tensor& idx, const Tensor& logits,
                                 at::TensorList temporal, bool amp,
                                 const std::shared_ptr<ActiveDots>& dots, at::TensorList projection, bool compact) {
    if (!x.is_cuda() || x.dim() != 4 || !x.numel() || x.numel() > INT_MAX || x.size(2) != 16)
        return {};
    const int d = x.size(3), m = x.size(0) * x.size(1);
    const bool shared = shared_stream_grad(residual, x);
    if ((d != 1024 && d != 1536) ||
        !temporal_tensor(x, x, x.numel(), at::kBFloat16, 16) ||
        !temporal_tensor(pre, x, m*16, at::kFloat, 4) ||
        !temporal_tensor(dout, x, m*d, at::kBFloat16, 16) ||
        (!shared && !temporal_tensor(residual, x, x.numel(), at::kBFloat16, 16)) ||
        !temporal_tensor(idx, x, 4, at::kLong, 8) ||
        logits.dim() != 2 || (logits.size(1) != 36 && logits.size(1) != 64) ||
        !temporal_tensor(logits, x, m*logits.size(1), at::kBFloat16, 2)) return {};
    const c10::cuda::CUDAGuard guard(x.device());
    // Only enter the paired path for full causal windows. Preserve the
    // original weight dtypes and shapes for the final reduction.
    const auto stream = c10::cuda::getCurrentCUDAStream();
    Tensor grad = dout;
    TemporalGradients sums;
    // The 512-thread read recovers its halo and partial reduction cost
    // on large dense grids. Keep the short and shared-gradient paths.
    const bool tiled = !temporal.empty() && !shared && !projection.empty() &&
                       d == 1536 && m >= 4096 && m <= 8192;
    if (temporal.size()) {
        const int t = x.size(1), tiles = m / 128, parts = tiles * (d / 64);
        if (temporal.size() != 6 || t % 128) return {};
        auto input = temporal[0], gate = temporal[1];
        auto packed = temporal[2];
        if (input.dim() != 3 || input.size(1) != t || input.size(2) != d ||
            !temporal_tensor(input, x, m*d, at::kBFloat16, 16) ||
            !temporal_tensor(gate, x, 4, at::kFloat, 4) ||
            !temporal_tensor(packed, x, 24*d, at::kBFloat16, 4)) return {};
        Tensor filters[3];
        for (int i = 0; i < 3; ++i) {
            filters[i] = temporal[i+3];
            const auto type = filters[i].scalar_type();
            if ((type != at::kFloat && type != at::kBFloat16) ||
                !temporal_tensor(filters[i], x, 4*(i+1)*d, type, 2)) return {};
        }
        grad = at::empty(input.sizes(), x.options());
        if (!tiled) {
            launch_temporal_dx(dout.data_ptr(), gate.data_ptr<float>(), packed.data_ptr(),
                               grad.data_ptr(), m, t, d, amp, stream);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        sums.taps = at::empty({tiles, 24, d}, pre.options());
        sums.mix = at::empty({parts, 4}, pre.options());
        launch_temporal_dw(input.data_ptr(), gate.data_ptr<float>(), packed.data_ptr(),
                           dout.data_ptr(), sums.taps.data_ptr<float>(), sums.mix.data_ptr<float>(),
                           tiles, t/128, d, amp, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        for (int i = 0; i < 3; ++i) sums.filters[i] = at::empty_like(filters[i]);
        sums.gate = at::empty_like(gate);
    }
    auto ds = at::empty(x.sizes(), x.options());
    auto dp = dots && !temporal.size() ? dots->take(grad) : Tensor();
    const bool active_ready = dp.defined() && dp.device() == x.device() && dp.sizes() == pre.sizes();
    if (tiled) {
        // Each plane holds one 512-channel contribution per stream.
        dp = at::empty({3, m, 16}, pre.options());
        launch_temporal_read(dout.data_ptr(), temporal[1].data_ptr<float>(), temporal[2].data_ptr(),
                             grad.data_ptr(), x.size(1), amp, x.data_ptr(), pre.data_ptr<float>(),
                             ds.data_ptr(), dp.data_ptr<float>(), residual.data_ptr(),
                             idx.data_ptr<int64_t>(), m, stream);
    } else {
        if (!active_ready) dp = at::empty(pre.sizes(), pre.options());
        launch_read_grad(x.data_ptr(), pre.data_ptr<float>(), grad.data_ptr(), ds.data_ptr(),
                         dp.data_ptr<float>(), residual.data_ptr(), idx.data_ptr<int64_t>(),
                         m, d, stream, active_ready, shared);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // Allocate gate scratch while the full-stream loads are in flight.
    auto dl = at::empty({m,64}, x.options()), partial = at::empty({(m+31)/32, 39}, pre.options());
    variable_list params;
    if (!projection.empty())
        params = joint_backward(x, pre, grad, residual, idx, logits, ds, dp, dl,
                                partial, sums, amp, projection, compact);
    if (tiled && params.empty()) {
        // A projection with an unsupported parameter layout falls back
        // to Triton, which expects a single contiguous pre gradient.
        auto first = dp.select(0, 0);
        first.add_(dp.select(0, 1)).add_(dp.select(0, 2));
        dp = first.view(pre.sizes());
    }
    return {ds, dp, dl, partial, grad, std::move(params), std::move(sums)};
}

static py::object read_gradients(const Tensor& x, const Tensor& pre, const Tensor& dout,
                                 const Tensor& residual, const Tensor& idx, const Tensor& logits,
                                 const variable_list& temporal, bool amp,
                                 const std::shared_ptr<ActiveDots>& dots, const py::tuple& projection) {
    variable_list inputs;
    bool compact = false;
    if (projection.size() == 9) {
        inputs.reserve(8);
        for (int i = 0; i < 8; ++i) inputs.push_back(projection[i].cast<Tensor>());
        compact = projection[8].cast<bool>();
    }
    auto result = compute_read_gradients(x, pre, dout, residual, idx, logits, temporal,
                                         amp, dots, inputs, compact);
    if (!result.ds.defined()) return py::none();
    auto& sums = result.sums;
    if (!result.params.empty()) {
        auto grads = temporal.empty() ? py::make_tuple()
            : py::make_tuple(sums.gate, sums.filters[0], sums.filters[1], sums.filters[2]);
        return py::make_tuple(result.ds, result.params, grads);
    }
    py::object temp = py::none();
    if (temporal.size()) {
        auto grads = py::make_tuple(sums.filters[0], sums.filters[1], sums.filters[2]);
        temp = py::make_tuple(sums.taps, grads, sums.mix, sums.gate);
    }
    return py::make_tuple(result.ds, result.dp, result.dl, result.partial, result.grad, temp);
}

static bool temporal_inputs(const Tensor& x, const Tensor& gate, const Tensor& w) {
    if (!x.is_cuda() || x.dim() != 3 || !x.numel() || x.numel() > INT_MAX) return false;
    const auto t = x.size(1), d = x.size(2);
    return t % 128 == 0 && d % 64 == 0 && d / 64 <= 65535 &&
           temporal_tensor(x, x, x.numel(), at::kBFloat16, 16) &&
           temporal_tensor(gate, x, 4, at::kFloat, 4) &&
           temporal_tensor(w, x, 24*d, at::kBFloat16, 4);
}

static bool temporal_full(const Tensor& x, int d) {
    const int tiles = x.size(0) * (x.size(1) / 128);
    if (tiles > 65535) return false;
    // The long, single-warp tiles advance in groups of four per SM.
    // A sparse last group can cost nearly a full tile of latency.
    const int group = 4 * at::cuda::getDeviceProperties(x.get_device())->multiProcessorCount;
    const int blocks = tiles * (d / 64);
    const int groups = (blocks + group - 1) / group;
    return blocks * 20 >= groups * group * 19;
}

static bool temporal_grid(const Tensor& x, const Tensor& gate, const Tensor& w) {
    return temporal_inputs(x, gate, w) && temporal_full(x, x.size(2));
}

static Tensor run_temporal(const Tensor& x, const Tensor& gate, const Tensor& w, bool amp) {
    const int t = x.size(1), d = x.size(2), tiles = x.size(0) * (t / 128);
    auto out = at::empty(x.sizes(), x.options());
    launch_temporal_forward(x.data_ptr(), gate.data_ptr<float>(), w.data_ptr(), out.data_ptr(),
                            tiles, t/128, d, amp, c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

static Tensor temporal_forward(const Tensor& x, const Tensor& gate, const Tensor& w, bool amp) {
    if (!temporal_grid(x, gate, w)) return {};
    const c10::cuda::CUDAGuard guard(x.device());
    return run_temporal(x, gate, w, amp);
}

void launch_prefill(const void*, const float*, const int64_t*, void*, void*, int, int, cudaStream_t);

static py::object read_temporal(const Tensor& streams, const Tensor& pre, const Tensor& idx,
                                const Tensor& x, const Tensor& gate, const Tensor& w, bool amp) {
    if (!temporal_grid(x, gate, w) || streams.numel() > INT_MAX || x.size(2) % 128 ||
        !temporal_tensor(streams, x, x.numel()*16, at::kBFloat16, 8) ||
        !temporal_tensor(pre, x, x.size(0)*x.size(1)*16, at::kFloat, 4) ||
        !temporal_tensor(idx, x, 4, at::kLong, 8)) return py::none();
    const c10::cuda::CUDAGuard guard(x.device());
    auto dest = at::empty(streams.sizes(), streams.options());
    launch_prefill(streams.data_ptr(), pre.data_ptr<float>(), idx.data_ptr<int64_t>(),
                   x.data_ptr(), dest.data_ptr(), x.numel()/128, x.size(2),
                   c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return py::make_tuple(dest, run_temporal(x, gate, w, amp));
}

void gather_launch(const void*, const int64_t*, const float*, const float*, const float*,
                   const float*, const float*, const float*, void*, void*, void*, float*,
                   bool*, int*, float, int, int, cudaStream_t);

void launch_gates(const void*, const float*, const float*, const float*, const float*,
                  float*, float*, float*, int, const void*, void*, void*, int, cudaStream_t);

// Batch the two independent producers of the forward GEMM. The general
// path handles strided or mixed parameters and other reduction layouts.
struct ProjectedRead {
    Tensor weights, check, indices, flat, rstd, packed, logits;
    Tensor pre, post, local, out, dest, filtered;
    std::shared_ptr<ActiveDots> dots;
};

static ProjectedRead compute_projection(const Tensor& x, const Tensor& idx,
                                  const Tensor& wp, const Tensor& wo, const Tensor& wl,
                                  const Tensor& bp, const Tensor& bo, const Tensor& bl, const Tensor& gates,
                                  at::TensorList temporal, float eps, bool amp) {
    if (!x.is_cuda() || x.dim() != 4 || x.size(2) != 16 || !x.numel() || x.numel() > INT_MAX ||
        (x.size(3) != 1024 && x.size(3) != 1536) || at::functorch::functorchTLSAccessor())
        return {};
    const auto d = x.size(3), m = x.numel() / (16*d);
    auto valid = [&](const Tensor& t, int64_t count, at::ScalarType dtype, int align = 16) {
        return t.device() == x.device() && t.scalar_type() == dtype && t.numel() == count &&
               !t.is_neg() && t.is_contiguous() && reinterpret_cast<uintptr_t>(t.data_ptr()) % align == 0;
    };
    if (!valid(x, x.numel(), at::kBFloat16) || !valid(idx, 4, at::kLong, 8) ||
        !valid(wp, 64*d, at::kFloat) || !valid(wo, 16*d, at::kFloat) ||
        !valid(wl, 64*d, at::kFloat) || !valid(bp, 16, at::kFloat) ||
        !valid(bo, 4, at::kFloat, 4) || !valid(bl, 16, at::kFloat) ||
        !valid(gates, 3, at::kFloat, 4)) return {};

    const float* taps[3] = {};
    Tensor conv_gate;
    if (temporal.size()) {
        if (temporal.size() != 4) return {};
        conv_gate = temporal[0];
        for (int j = 0; j < 3; ++j) {
            const auto w = temporal[j+1];
            if (!valid(w, 4*(j+1)*d, at::kFloat, 4)) return {};
            taps[j] = w.data_ptr<float>();
        }
    }
    const c10::cuda::CUDAGuard guard(x.device());
    const auto opts = x.options();
    auto weights = at::empty({4*d,64}, opts), flat = at::empty({m,4*d}, opts);
    auto rstd = at::empty({m}, opts.dtype(at::kFloat));
    auto distinct = at::empty({}, opts.dtype(at::kBool));
    auto narrow = at::empty({4}, opts.dtype(at::kInt));
    auto packed = taps[0] ? at::empty({24,d}, opts) : Tensor();
    gather_launch(x.data_ptr(), idx.data_ptr<int64_t>(), wp.data_ptr<float>(), wo.data_ptr<float>(),
                  wl.data_ptr<float>(), taps[0], taps[1], taps[2], weights.data_ptr(),
                  taps[0] ? packed.data_ptr() : nullptr, flat.data_ptr(), rstd.data_ptr<float>(),
                  distinct.data_ptr<bool>(), narrow.data_ptr<int>(),
                  eps, m, d, c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto logits = at::mm(flat, weights);
    const auto fp = opts.dtype(at::kFloat);
    const auto b = x.size(0), t = x.size(1);
    auto pre = at::empty({b,t,16}, fp), post = at::empty({b,t,4}, fp), local = at::empty({b,t,4,4}, fp);
    const auto stream = c10::cuda::getCurrentCUDAStream();
    TORCH_CHECK(valid(logits, m*64, at::kBFloat16, 8));
    // Only the GEMMs use all 64 columns. Save the live BF16 logits
    // from the gate kernel alongside the compact projection weights.
    const bool compact = m >= 1024 && m % 8 == 0;
    auto saved = compact ? at::empty({4*d,36}, opts) : weights;
    auto live = compact ? at::empty({m,36}, opts) : logits;
    launch_gates(logits.data_ptr(), gates.data_ptr<float>(), bp.data_ptr<float>(),
                 bo.data_ptr<float>(), bl.data_ptr<float>(), pre.data_ptr<float>(),
                 post.data_ptr<float>(), local.data_ptr<float>(), m, weights.data_ptr(),
                 compact ? saved.data_ptr() : nullptr, compact ? live.data_ptr() : nullptr, d, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto out = at::empty({b,t,d}, opts), dest = at::empty(x.sizes(), opts);
    launch_prefill(x.data_ptr(), pre.data_ptr<float>(), idx.data_ptr<int64_t>(), out.data_ptr(),
                   dest.data_ptr(), m*d/128, d, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    Tensor filtered;
    if (packed.defined() && m*d >= (1<<21) && temporal_grid(out, conv_gate, packed))
        filtered = run_temporal(out, conv_gate, packed, amp);
    std::shared_ptr<ActiveDots> dots;
    if (compact && !packed.defined() && !at::SavedTensorDefaultHooks::get_hooks())
        dots = std::make_shared<ActiveDots>();
    return {saved, distinct, narrow, flat, rstd, packed, live, pre, post, local,
            out, dest, filtered, std::move(dots)};
}

static py::object project_forward(const Tensor& x, const Tensor& idx,
                                  const Tensor& wp, const Tensor& wo, const Tensor& wl,
                                  const Tensor& bp, const Tensor& bo, const Tensor& bl, const Tensor& gates,
                                  const variable_list& temporal, float eps, bool amp) {
    auto p = compute_projection(x, idx, wp, wo, wl, bp, bo, bl, gates, temporal, eps, amp);
    if (!p.out.defined()) return py::none();
    return py::make_tuple(p.weights, py::make_tuple(p.check, p.indices), p.flat, p.rstd, p.packed,
                          p.logits, p.pre, p.post, p.local, p.out, p.dest, p.filtered, p.dots);
}

// Keep the packed intermediates in SavedVariable until the ordinary
// paired backward. Output views and version checks are owned by PyTorch.
struct ReadState : torch::CustomClassHolder {
    bool amp;
    std::shared_ptr<ActiveDots> dots;
    ReadState(bool autocast, std::shared_ptr<ActiveDots> active)
        : amp(autocast), dots(std::move(active)) {}
};

struct PairedRead final : torch::autograd::Function<PairedRead> {
    using Context = torch::autograd::AutogradContext;

    static variable_list forward(Context* ctx, at::TensorList args, const ProjectedRead& p, bool amp) {
        variable_list saved = {args[0], args[1], p.flat, p.rstd, p.weights, p.logits,
                               args[8], p.pre, p.post, p.local};
        if (p.packed.defined()) {
            saved.insert(saved.end(), {p.out, args[9], p.packed, args[10], args[11], args[12]});
        }
        ctx->save_for_backward(std::move(saved));
        ctx->set_materialize_grads(false);
        ctx->saved_data["state"] = at::IValue::make_capsule(c10::make_intrusive<ReadState>(amp, p.dots));
        return {p.filtered.defined() ? p.filtered : p.out, p.local, p.post, args[0].view_as(args[0])};
    }

    static variable_list backward(Context* ctx, variable_list grads) {
        auto saved = ctx->get_saved_variables();
        auto holder = ctx->saved_data.at("state").toCapsule();
        const auto& state = *static_cast<ReadState*>(holder.get());
        const auto temporal = at::TensorList(saved).slice(10);
        if (grads[0].defined() && grads[1].defined() && grads[2].defined() && grads[3].defined()
                && aligned(grads[1]) && grads[2].is_contiguous() && !grads[2].is_neg()
                && !at::GradMode::is_enabled() && (!at::autocast::is_autocast_enabled(at::kCUDA)
                    || at::autocast::get_autocast_dtype(at::kCUDA) == at::kBFloat16)) {
            const Tensor projection[] = {saved[4], saved[3], saved[9], saved[2],
                                         saved[6], saved[8], grads[2], grads[1]};
            auto result = compute_read_gradients(saved[0], saved[7], grads[0], grads[3],
                saved[1], saved[5], temporal, state.amp, state.dots, projection, true);
            if (!result.params.empty()) {
                variable_list out = {result.ds, Tensor()};
                out.insert(out.end(), result.params.begin(), result.params.end());
                auto& t = result.sums;
                if (!temporal.empty())
                    out.insert(out.end(), {t.gate, t.filters[0], t.filters[1], t.filters[2]});
                out.resize(out.size() + 2);  // ProjectedRead and autocast flag
                return out;
            }
        }
        // Unpaired reads, higher-order requests and irregular gradients
        // retain the general VJP and its logical-layout conversions.
        py::gil_scoped_acquire acquire;
        auto fallback = py::module_::import("flash_residuals.ops.xhc.fused").attr("_read_vjp");
        auto values = fallback(py::tuple(py::cast(saved)), grads, state.amp).cast<py::tuple>();
        variable_list result;
        result.reserve(values.size());
        for (auto value : values)
            result.push_back(value.is_none() ? Tensor() : value.cast<Tensor>());
        return result;
    }
};

// The caller checked the public shape and dtype contract. Only hand
// eager tensors to this Function when projection and temporal launch
// geometry permit a complete native backward.
static py::object eager_read(const Tensor& x, const Tensor& idx, const variable_list& params,
                             const variable_list& temporal, float eps, bool amp) {
    if (at::functorch::functorchTLSAccessor() || at::SavedTensorDefaultHooks::get_hooks() ||
        x.dim() != 4 || x.size(2) != 16 || !x.is_cuda() || !x.requires_grad() ||
        x.numel() > INT_MAX || params.size() != 7 || idx.is_neg() ||
        !(params[0].requires_grad() || params[1].requires_grad() || params[2].requires_grad()))
        return py::none();
    const auto m = x.size(0) * x.size(1), d = x.size(3);
    if (m <= 2048 || m > 8192 || m % 32 || (d != 1024 && d != 1536)) return py::none();
    if (!temporal.empty() && (temporal.size() != 4 || x.size(1) % 128 ||
            !temporal_tensor(temporal[0], x, 4, at::kFloat, 4) || !temporal_full(x, d)))
        return py::none();
    variable_list args = {x, idx};
    args.insert(args.end(), params.begin(), params.end());
    args.insert(args.end(), temporal.begin(), temporal.end());
    for (const auto& v : args) if (v._fw_grad(0).defined()) return py::none();
    const auto version = x._version(), index_version = idx._version();
    const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device());
    auto p = [&]() {
        at::NoGradGuard guard;
        return compute_projection(x, idx, params[0], params[1], params[2], params[3],
                                  params[4], params[5], params[6], temporal, eps, amp);
    }();
    if (!p.out.defined()) return py::none();
    TORCH_INTERNAL_ASSERT(temporal.empty() || p.filtered.defined());
    auto outputs = PairedRead::apply(at::TensorList(args), p, amp);
    auto staged = py::make_tuple(p.dest, version, index_version,
        reinterpret_cast<uintptr_t>(stream.stream()), py::make_tuple(p.check, p.indices), p.dots);
    return py::make_tuple(outputs[0], outputs[1], outputs[2], outputs[3], staged);
}

static bool temporal_partials(const Tensor& x, const Tensor& gate, const Tensor& w, const Tensor& dy,
                              const Tensor& dw, const Tensor& dg, bool amp) {
    if (!temporal_inputs(x, gate, w)) return false;
    const auto t = x.size(1), d = x.size(2), tiles = x.size(0) * (t / 128);
    if (!temporal_tensor(dy, x, x.numel(), at::kBFloat16, 16) ||
        !temporal_tensor(dw, x, tiles*24*d, at::kFloat, 8) ||
        !temporal_tensor(dg, x, tiles*(d/64)*4, at::kFloat, 4)) return false;
    const c10::cuda::CUDAGuard guard(x.device());
    launch_temporal_dw(x.data_ptr(), gate.data_ptr<float>(), w.data_ptr(), dy.data_ptr(),
                       dw.data_ptr<float>(), dg.data_ptr<float>(), tiles, t/128, d, amp,
                       c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<ActiveDots, std::shared_ptr<ActiveDots>>(m, "ActiveDots", py::module_local());
    m.def("eager_read", &eager_read);
    m.def("read_gradients", &read_gradients);
    m.def("read_temporal", &read_temporal);
    m.def("temporal_forward", &temporal_forward);
    m.def("temporal_partials", &temporal_partials);
    m.def("backward", &paired_backward);
    m.def("project_forward", &project_forward);
    m.def("write", &try_write);
}
"""

_XHC_CUDA = r"""
#include <cuda_bf16.h>
#include <c10/macros/Macros.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
struct alignas(16) Vec { __nv_bfloat16 v[8]; };

// The Triton expression combines streams 0 and 1 with the first FMA
// applied to stream 0. Preserve this rounding order in both directions.
__device__ __forceinline__ float mix(const Vec* x, const float* w, int k) {
    float v = __fmul_rn(w[1], __bfloat162float(x[1].v[k]));
    v = __fmaf_rn(w[0], __bfloat162float(x[0].v[k]), v);
    v = __fmaf_rn(w[2], __bfloat162float(x[2].v[k]), v);
    return __fmaf_rn(w[3], __bfloat162float(x[3].v[k]), v);
}

// update_grad revisits the update and the paired projection revisits
// dout. Favor these compact vectors over the full 16-stream outputs.
__device__ __forceinline__ Vec load_reused(const Vec* p, bool keep = true) {
#if __CUDA_ARCH__ >= 800
    uint4 bits;
    unsigned long long last, normal;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(last));
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(normal));
    const auto cache = keep ? last : normal;
    asm("ld.global.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(bits.x), "=r"(bits.y), "=r"(bits.z), "=r"(bits.w) : "l"(p), "l"(cache));
    Vec v;
    memcpy(&v, &bits, sizeof(v));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ void store_streaming(Vec* dest, const Vec& v) {
    uint4 bits;
    memcpy(&bits, &v, sizeof(bits));
    __stcs(reinterpret_cast<uint4*>(dest), bits);
}

__global__ void update(const Vec* x, const Vec* out, const int* idx, const float* local,
                       const float* post, Vec* __restrict__ dest, const bool* valid, int m, int width) {
    // The index snapshot is zeroed for invalid writes. Validate the
    // accompanying flag on device even in release builds and graph replay.
    if (!blockIdx.x && !threadIdx.x) {
        CUDA_KERNEL_ASSERT_MSG(*valid, "xHC active indices must be distinct and in range");
    }
    // Adjacent warps share a row of coefficients. Each warp handles
    // 256 channels, including for widths with an odd number of tiles.
    const int tiles = width / 32;
    const int row = m - 1 - blockIdx.x / tiles;
    const int col = threadIdx.x + (blockIdx.x % tiles) * 32;
    int offset[4];
    Vec s[4];
    const Vec y = load_reused(out + row * width + col);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        offset[j] = (row * 16 + idx[j]) * width + col;
        s[j] = x[offset[j]];
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        Vec z;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float v = mix(s, local + row * 16 + 4 * j, k);
            z.v[k] = __float2bfloat16_rn(__fmaf_rn(post[4 * row + j], __bfloat162float(y.v[k]), v));
        }
        store_streaming(dest + offset[j], z);
    }
}

// Reduce a power-of-two number of independent dots across a warp.
// Each exchange gives both halves the next pair of operands for one
// dot, so only half as many values are live at the next step. Keep the
// original XOR order (16, 8, 4, 2, 1) within every dot product.
template<int N, int Span = N / 2>
__device__ __forceinline__ float warp_dots(float (&values)[N]) {
    if constexpr (Span) {
        constexpr int step = Span * (32 / N);
        const bool high = threadIdx.x & step;
        #pragma unroll
        for (int k = 0; k < Span; ++k) {
            const float lo = values[k], hi = values[k + Span];
            const float other = __shfl_xor_sync(0xffffffff, high ? lo : hi, step);
            values[k] = (high ? hi : lo) + other;
        }
        return warp_dots<N, Span / 2>(values);
    } else {
        float v = values[0];
        #pragma unroll
        for (int step = 16 / N; step; step >>= 1) v += __shfl_xor_sync(0xffffffff, v, step);
        return v;
    }
}

// One warp owns the twenty FP32 dot products and the BF16 update
// gradient for a token. The read VJP computes the local transpose.
// Allow a few more registers when also forming the active read dots.
template<int UNROLL, bool READ_DOTS = false, bool SHARED = false>
__global__ __launch_bounds__(32, READ_DOTS ? 14 : (SHARED ? 20 : 16))
void update_grad(const Vec* x, const Vec* out, const int* idx, const float* post,
                 const Vec* grad, Vec* __restrict__ dy, float* dl, float* dp, int width,
                 float* dpre) {
    const int row = blockIdx.x, lane = threadIdx.x;
    int offset[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) offset[j] = (row * 16 + idx[j]) * width;
    static_assert(!READ_DOTS || UNROLL == 2);
    // A broadcast gradient gives identical local and post dots for
    // all four destinations. Only accumulate the distinct products.
    constexpr int rows = SHARED ? 1 : 4;
    float sums[rows][5] = {}, contribution = 0.f;
    for (int tile = 0; tile < width; tile += UNROLL * 32) {
        float dots[4];
        #pragma unroll
        for (int part = 0; part < UNROLL; ++part) {
            const int c = lane + tile + part * 32;
            Vec s[5], g[4], y;
            s[4] = out[row * width + c];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s[j] = x[offset[j] + c];
                g[j] = grad[(SHARED ? row * width : offset[j]) + c];
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                y.v[k] = __float2bfloat16_rn(mix(g, post + 4 * row, k));
            dy[row * width + c] = y;
            #pragma unroll
            for (int i = 0; i < rows; ++i) {
                #pragma unroll
                for (int j = 0; j < 5; ++j) {
                    float z = __fmul_rn(__bfloat162float(g[i].v[1]), __bfloat162float(s[j].v[1]));
                    z = __fmaf_rn(__bfloat162float(g[i].v[0]), __bfloat162float(s[j].v[0]), z);
                    #pragma unroll
                    for (int k = 2; k < 8; ++k)
                        z = __fmaf_rn(__bfloat162float(g[i].v[k]), __bfloat162float(s[j].v[k]), z);
                    sums[i][j] += z;
                }
            }
            if constexpr (READ_DOTS) {
                // read_grad sums two vectors per lane and reduces each
                // 512-channel tile separately. Use its rounded BF16 dy.
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (part == 0) {
                        dots[i] = __fmul_rn(__bfloat162float(y.v[1]), __bfloat162float(s[i].v[1]));
                        dots[i] = __fmaf_rn(__bfloat162float(y.v[0]), __bfloat162float(s[i].v[0]), dots[i]);
                    }
                    #pragma unroll
                    for (int k = part == 0 ? 2 : 0; k < 8; ++k)
                        dots[i] = __fmaf_rn(__bfloat162float(y.v[k]), __bfloat162float(s[i].v[k]), dots[i]);
                }
            }
        }
        if constexpr (READ_DOTS) {
            const float v = warp_dots(dots);
            contribution += v;
        }
    }
    // Each group of 32/N lanes now holds the same dot. Store one
    // value from each group so a single instruction writes all N.
    if constexpr (READ_DOTS) {
        if (lane % 8 == 0) dpre[row * 16 + idx[lane / 8]] = contribution;
    }
    float local[4 * rows], post_dot[rows];
    #pragma unroll
    for (int i = 0; i < rows; ++i) {
        post_dot[i] = sums[i][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) local[4*i+j] = sums[i][j];
    }
    const float l = warp_dots(local);
    const float p = warp_dots(post_dot);
    if constexpr (SHARED) {
        // Each group of eight lanes has one local sum. Write that
        // column to every destination without changing the XOR tree.
        if (lane % 8 < 4) dl[row * 16 + (lane % 8) * 4 + lane / 8] = l;
        if (lane < 4) dp[row * 4 + lane] = p;
    } else {
        if (lane % 2 == 0) dl[row * 16 + lane / 2] = l;
        if (lane % 8 == 0) dp[row * 4 + lane / 8] = p;
    }
}
} // namespace

void write_launch(const void* x, const void* out, const int* idx, const float* local,
                  const float* post, void* dest, const bool* valid, int m, int d, cudaStream_t stream) {
    update<<<m * (d / 256), 32, 0, stream>>>(
        static_cast<const Vec*>(x), static_cast<const Vec*>(out), idx, local, post,
        static_cast<Vec*>(dest), valid, m, d / 8);
}

void write_backward(const void* x, const void* out, const int* idx, const float* post,
                    const void* grad, void* dy, float* dl, float* dp, int m, int d, cudaStream_t stream,
                    float* dpre, bool shared) {
    // The paired read dots need two adjacent vectors per lane. For
    // ordinary writes, keep a single vector live to avoid spills.
    auto kernel = dpre ? update_grad<2,true> : update_grad<1>;
    if (shared) kernel = dpre ? update_grad<2,true,true> : update_grad<1,false,true>;
    kernel<<<m, 32, 0, stream>>>(
        static_cast<const Vec*>(x), static_cast<const Vec*>(out), idx, post,
        static_cast<const Vec*>(grad), static_cast<Vec*>(dy), dl, dp, d / 8, dpre);
}

// Eight warps share one row of dout. Visit tokens in reverse so the first
// rows are still in L2 when the paired projection starts.
template<int D, bool ACTIVE_READY=false, bool SHARED=false>
__global__ void read_grad(const Vec* x, const float* pre, const Vec* dout, Vec* __restrict__ ds,
                          float* __restrict__ dpre, const Vec* residual, const int64_t* idx, int rows) {
    constexpr int width = D / 8, W = 8;
    const int lane = threadIdx.x % 32;
    const int warp = blockIdx.x * W + threadIdx.x / 32;
    const int tok = rows - 1 - warp / 16;
    const int s = warp % 16, row = tok * 16 + s;
    bool active = false;
    #pragma unroll
    for (int j = 0; j < 4; ++j) active |= idx[j] == s;
    if (ACTIVE_READY && active) return;
    float weight = pre[row], dp = 0.f;
    #pragma unroll
    for (int t = 0; t < width; t += 64) {
        const int col = t + lane;
        Vec g[2], v[2], r[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int at = row * width + col + i * 32;
            auto ptr = dout + tok * width + col + i * 32;
            g[i] = load_reused(ptr);
            // When forming all 16 dots the projection will reuse the
            // four active rows. Retain a prefix alongside dout in L2.
            constexpr int prefix = (16 << 20) / (4 * D * sizeof(__nv_bfloat16));
            if constexpr (ACTIVE_READY || SHARED || D == 1024) v[i] = x[at];
            else v[i] = load_reused(x + at, active && tok < prefix);
            if (!active) r[i] = residual[SHARED ? tok * width + col + i * 32 : at];
        }
        // Preserve Triton's 512-element tiles, multiplying element 1
        // first, then accumulating 0 and 2..15 in lane order.
        float z = __fmul_rn(__bfloat162float(g[0].v[1]), __bfloat162float(v[0].v[1]));
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (j != 1)
                z = __fmaf_rn(__bfloat162float(g[j/8].v[j%8]), __bfloat162float(v[j/8].v[j%8]), z);
        }
        #pragma unroll
        for (int i = 16; i > 0; i >>= 1) z += __shfl_xor_sync(0xffffffff, z, i);
        dp += z;
        if (!active) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                Vec y;
                #pragma unroll
                for (int k = 0; k < 8; ++k)
                    y.v[k] = __hadd(r[i].v[k], __float2bfloat16_rn(weight * __bfloat162float(g[i].v[k])));
                store_streaming(ds + row * width + col + i * 32, y);
            }
        }
    }
    if (!lane) dpre[row] = dp;
}

void launch_read_grad(const void* x, const float* pre, const void* dout, void* ds, float* dp,
                      const void* residual, const int64_t* idx, int m, int d, cudaStream_t stream,
                      bool active_ready, bool shared) {
    auto kernel = active_ready ? (d == 1536 ? read_grad<1536,true> : read_grad<1024,true>)
                               : (d == 1536 ? read_grad<1536> : read_grad<1024>);
    if (shared)
        kernel = active_ready ? (d == 1536 ? read_grad<1536,true,true> : read_grad<1024,true,true>)
                              : (d == 1536 ? read_grad<1536,false,true> : read_grad<1024,false,true>);
    kernel<<<m * 2, 256, 0, stream>>>(static_cast<const Vec*>(x), pre, static_cast<const Vec*>(dout),
        static_cast<Vec*>(ds), dp, static_cast<const Vec*>(residual), idx, m);
}

using bf = __nv_bfloat16;

namespace {
struct alignas(8) Four { __nv_bfloat162 lo, hi; };

__device__ __forceinline__ float4 expand(Four v) {
    float2 lo = __bfloat1622float2(v.lo), hi = __bfloat1622float2(v.hi);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__global__ void unpack_weights(const Four* packed, const float* partial,
                               float4* wp, float4* wo, float4* wl,
                               float* bp, float* bo, float* bl, float* gates,
                               int blocks, int groups) {
    const int thread = threadIdx.x;
    if (blockIdx.x < blocks) {
        // Each group of four lanes converts one row from the padded
        // 64-column GEMM. Only 16 + 4 + 16 columns are live.
        const int i = blockIdx.x * 128 + thread;
        const auto p = packed + (i / 4) * 16 + (i % 4);
        wp[i] = expand(p[0]);
        wl[i] = expand(p[5]);
        if (thread < 32) {
            const int row = blockIdx.x * 32 + thread;
            wo[row] = expand(packed[row * 16 + 4]);
        }
        return;
    }
    // Match the 128-thread Triton reduction for 65..256 partial rows.
    // With a 256-wide tile each lane adds its two values before shuffling.
    const int col = blockIdx.x - blocks;
    float v = thread < groups ? partial[thread * 39 + col] : 0.f;
    if (groups > 128)
        v += thread + 128 < groups ? partial[(thread + 128) * 39 + col] : 0.f;
    #pragma unroll
    for (int i = 16; i; i >>= 1) v += __shfl_xor_sync(0xffffffffu, v, i);
    __shared__ float sums[4];
    if (!(thread & 31)) sums[thread >> 5] = v;
    __syncthreads();
    if (!thread) {
        const float total = (sums[0] + sums[2]) + (sums[1] + sums[3]);
        if (col < 16) bp[col] = total;
        else if (col < 20) bo[col - 16] = total;
        else if (col < 36) bl[col - 20] = total;
        else gates[col - 36] = total;
    }
}
} // namespace

void unpack_gradients(const void* dw, const float* partial, float* wp, float* wo, float* wl,
                      float* bp, float* bo, float* bl, float* gates, int kd, int groups,
                      cudaStream_t stream) {
    const int blocks = kd / 32;
    unpack_weights<<<blocks + 39, 128, 0, stream>>>(
        static_cast<const Four*>(dw), partial, reinterpret_cast<float4*>(wp),
        reinterpret_cast<float4*>(wo), reinterpret_cast<float4*>(wl),
        bp, bo, bl, gates, blocks, groups);
}

// Prepack each group of 16 output channels as two complete MMA tiles
// and one 4-column tail. There are 36 live columns (16 + 4 + 16).
// The last 28 columns in both operands are zero padding.
__device__ __forceinline__ void pack_tile(const unsigned* weights, uint4* packed) {
    // Split the two full tiles across adjacent warps. The first warp
    // also writes the four live columns of the last fragment.
    const int tile = (blockIdx.x * blockDim.x + threadIdx.x) / 64;
    const int lane = threadIdx.x % 32;
    const int half = (threadIdx.x / 32) % 2;
    const auto src = weights + (tile * 16 + lane / 4) * 32 + lane % 4;
    const auto p = src + half * 8;
    auto out = packed + tile * 72;
    out[half * 32 + lane] = {p[0], p[256], p[4], p[260]};
    if (half == 0 && lane % 4 < 2)
        reinterpret_cast<uint2*>(out + 64)[lane / 4 * 2 + lane % 4] = {src[16], src[272]};
}

__global__ void pack_mma(const unsigned* weights, uint4* packed) {
    pack_tile(weights, packed);
}

__device__ __forceinline__ unsigned pack_pair(float a, float b) {
    auto pair = __floats2bfloat162_rn(a, b);
    unsigned word;
    memcpy(&word, &pair, sizeof(word));
    return word;
}

__device__ __forceinline__ void mma(float4& c, uint4 a, uint2 b) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},"
        "{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
#else
    asm volatile("trap;");
#endif
}

struct alignas(8) Pack { bf v[4]; };

// Stage every stream before writing the inactive subset. The layer input
// is consumed immediately by temporal_fwd, unlike the larger sparse output.
__global__ void prefill16(const Pack* __restrict__ x, const float* __restrict__ pre,
                          const int64_t* idx, Pack* __restrict__ y,
                          Pack* __restrict__ dest, int stride) {
#if __CUDA_ARCH__ >= 800
    const int tiles = stride / 32;
    const int row = blockIdx.x / tiles, col = (blockIdx.x % tiles) * 32 + threadIdx.x;
    const int off = row * 16 * stride + col;
    unsigned active = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) active |= 1u << (unsigned(idx[i]) & 31u);

    float w[16], acc[4] = {};
    Pack v[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        w[i] = pre[row * 16 + i];
        v[i] = x[off + i * stride];
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (!(active & (1u << i))) {
            uint2 bits;
            memcpy(&bits, v+i, sizeof(bits));
            asm volatile("st.global.cs.v2.b32 [%0], {%1, %2};"
                         :: "l"(dest + off + i * stride), "r"(bits.x), "r"(bits.y) : "memory");
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[j] = __fmaf_rn(w[i], __bfloat162float(v[i].v[j]), acc[j]);
    }
    const uint2 result = {pack_pair(acc[0], acc[1]), pack_pair(acc[2], acc[3])};
    unsigned long long cache;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(cache));
    asm volatile("st.global.L2::cache_hint.v2.b32 [%0], {%1, %2}, %3;"
                 :: "l"(y + row*stride + col), "r"(result.x), "r"(result.y), "l"(cache) : "memory");
#else
    asm volatile("trap;");
#endif
}

void launch_prefill(const void* x, const float* pre, const int64_t* idx, void* out, void* dest,
                    int blocks, int d, cudaStream_t stream) {
    prefill16<<<blocks, 32, 0, stream>>>(static_cast<const Pack*>(x), pre, idx,
        static_cast<Pack*>(out), static_cast<Pack*>(dest), d/4);
}

// Each shared word holds the same channel of two consecutive tokens.
__device__ __forceinline__ Pack unpack(uint4 p, int sel) {
    uint2 q = {__byte_perm(p.x, p.y, sel), __byte_perm(p.z, p.w, sel)};
    Pack result;
    memcpy(&result, &q, sizeof(q));
    return result;
}

__device__ __forceinline__ void mma_tail(float4& c, uint2 a, unsigned b) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},"
        "{%4,%5},{%6},{%0,%1,%2,%3};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a.x), "r"(a.y), "r"(b));
#else
    asm volatile("trap;");
#endif
}

template<int D, bool SHARED=false>
__global__ __launch_bounds__(1024) void paired_project_rms(
        const uint4* weights, const unsigned* logits, const Pack* streams,
        const int64_t* idx, const float* rstd, const Pack* residual,
        const float* local, const float* pre, const Pack* dout, Pack* __restrict__ ds) {
    // Compute W @ dlogits.T for eight tokens, leaving each BF16 result
    // in shared memory. A second shared buffer stages the active streams.
    extern __shared__ uint4 storage[];
    auto grad = reinterpret_cast<unsigned*>(storage);
    constexpr int S = D * 4, T = D / 128;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int item = tid / 128, tok = blockIdx.x * 8 + item, ti = tid % 128;
    // Start the independent index loads before the MMA loop.
    int active[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) active[j] = int(idx[j]);
    // Share each token's gate coefficients across its four warps. Use
    // the existing MMA barrier to make the tiles visible. The longer
    // shared-gradient path needs only the local matrix staged here.
    constexpr bool stage_pre = !SHARED || D == 1024;
    __shared__ __align__(16) float pre_tile[128], local_tile[128];
    if constexpr (stage_pre) {
        if (tid < 128) pre_tile[tid] = pre[blockIdx.x * 128 + tid];
    }
    if constexpr (SHARED) {
        if (tid < 128) local_tile[tid] = local[blockIdx.x * 128 + tid];
    }
    uint2 b[2];
    const auto tail = logits[(blockIdx.x * 8 + lane / 4) * 32 + lane % 4 + 16];
    #pragma unroll
    for (int z = 0; z < 2; ++z) {
        auto ptr = logits + (blockIdx.x * 8 + lane / 4) * 32 + lane % 4 + z * 8;
        b[z] = {ptr[0], ptr[4]};
    }
    #pragma unroll 2
    for (int i = 0; i < T; ++i) {
        const int tile = warp + 32 * i;
        auto p = weights + tile * 72;
        float4 a = {};
        mma(a, p[lane], b[0]);
        mma(a, p[32 + lane], b[1]);
        const auto last = reinterpret_cast<const uint2*>(p + 64)[lane / 4 * 2 + lane % 2];
        // Only columns 32..35 are live. The other four inputs in this
        // fragment are zero in the padded dlogits used by the dW GEMM.
        mma_tail(a, last, tail);
        // Swizzle the token pair into the low channel bits so every
        // lane writes a different bank. Undo the XOR for vector reads.
        auto ptr = grad + (lane % 4) * S + lane / 4;
        ptr[tile * 16 ^ ((lane % 4) * 8)] = pack_pair(a.x, a.y);
        ptr[(tile * 16 + 8) ^ ((lane % 4) * 8)] = pack_pair(a.z, a.w);
    }
    __syncthreads();

    const auto dg = storage + (item / 2) * D + (ti ^ ((item / 2) * 2));
    const int sel = (item & 1) ? 0x7632 : 0x5410;
    auto x = reinterpret_cast<Pack*>(grad + S * 4) + item * D + ti;
    // Match the 512-channel stripes and four-warp reduction of
    // _paired_rms_bwd, including its per-lane left-to-right sum.
    float dot[4] = {};
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        const int i = t / 4, j = t % 4;
        const auto v = streams[(tok * 16 + active[j]) * (D / 4) + i * 128 + ti];
        x[t * 128] = v;
        const auto g = unpack(dg[j * (D / 4) + i * 128], sel);
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            dot[k] = __fmaf_rn(__bfloat162float(v.v[k]), __bfloat162float(g.v[k]), dot[k]);
    }
    // Overlap both read-gradient stripes and the first residual load
    // with the RMS reduction on the two-stripe dense path.
    constexpr bool early_pair = D == 1024 && !SHARED;
    const auto first_dy = dout[tok * (D / 4) + ti];
    Pack next_dy, first;
    if constexpr (early_pair) {
        next_dy = dout[tok * (D / 4) + ti + 128];
        first = residual[(tok * 16 + active[0]) * (D / 4) + ti];
    }

    float z = ((dot[0] + dot[1]) + dot[2]) + dot[3];
    #pragma unroll
    for (int i = 16; i > 0; i >>= 1) z += __shfl_xor_sync(0xffffffff, z, i);
    __shared__ float partials[32];
    if (!lane) partials[warp] = z;
    __syncthreads();
    auto sums = partials + item * 4;
    float scale = rstd[tok];
    float factor = ((sums[0] + sums[2]) + (sums[1] + sums[3])) * (1.0f / S) * scale * scale;

    // Keep the three direct gradient rounding boundaries before
    // accumulating the RMS contribution into the active channels.
    constexpr int stripes = D == 1536 ? 1 : 2;
    #pragma unroll stripes
    for (int i = 0; i < T / 4; ++i) {
        const int off = ti + i * 128;
        const auto dy = i == 0 ? first_dy : (early_pair ? next_dy : dout[tok * (D / 4) + off]);
        Pack r[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            r[j] = early_pair && i == 0 && j == 0
                ? first : residual[(SHARED ? tok : tok * 16 + active[j]) * (D / 4) + off];
        // Read adjacent columns of the local matrix together. Accumulate
        // each column in stream order, then round pairs of BF16 channels
        // at the same boundaries as the individual residual additions.
        #pragma unroll
        for (int h = 0; h < 4; h += 2) {
            float mix[2][4] = {};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                // paired_backward checks that local is at least 8-byte aligned.
                const float* row = SHARED ? local_tile + item * 16 : local + tok * 16;
                const auto w = *reinterpret_cast<const float2*>(row + u * 4 + h);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float value = __bfloat162float(r[u].v[k]);
                    mix[0][k] = __fmaf_rn(value, w.x, mix[0][k]);
                    mix[1][k] = __fmaf_rn(value, w.y, mix[1][k]);
                }
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int stream = h + j;
                const float weight = stage_pre ? pre_tile[item * 16 + active[stream]]
                                               : pre[tok * 16 + active[stream]];
                const auto v = x[(i * 4 + stream) * 128];
                const auto g = unpack(dg[stream * (D / 4) + i * 128], sel);
                Pack y;
                #pragma unroll
                for (int k = 0; k < 4; k += 2) {
                    const auto mixed = __floats2bfloat162_rn(mix[j][k], mix[j][k + 1]);
                    const auto direct = __floats2bfloat162_rn(
                        __bfloat162float(dy.v[k]) * weight, __bfloat162float(dy.v[k + 1]) * weight);
                    const auto norm = __floats2bfloat162_rn(
                        (__bfloat162float(g.v[k]) - factor * __bfloat162float(v.v[k])) * scale,
                        (__bfloat162float(g.v[k + 1]) - factor * __bfloat162float(v.v[k + 1])) * scale);
                    const auto sum = __hadd2(__hadd2(mixed, direct), norm);
                    y.v[k] = sum.x;
                    y.v[k + 1] = sum.y;
                }
                ds[(tok * 16 + active[stream]) * (D / 4) + off] = y;
            }
        }
    }
}

cudaError_t project_rms(const void* w, const void* dl, const void* x, const int64_t* idx,
                        const float* r, const void* dr, const float* local, const float* pre,
                        const void* dout, void* ds, void* packed, int d, int m, cudaStream_t stream,
                        bool shared) {
    auto kernel = d == 1536 ? paired_project_rms<1536> : paired_project_rms<1024>;
    if (shared) kernel = d == 1536 ? paired_project_rms<1536,true> : paired_project_rms<1024,true>;
    const int bytes = 8 * 4 * d * sizeof(bf) * 2;
    auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (status != cudaSuccess) return status;
    if (packed) {
        pack_mma<<<d / 8, 128, 0, stream>>>(static_cast<const unsigned*>(w), static_cast<uint4*>(packed));
        status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        w = packed;
    }
    kernel<<<m / 8, 1024, bytes, stream>>>(
        static_cast<const uint4*>(w), static_cast<const unsigned*>(dl),
        static_cast<const Pack*>(x), idx, r, static_cast<const Pack*>(dr), local, pre,
        static_cast<const Pack*>(dout), static_cast<Pack*>(ds));
    return cudaGetLastError();
}

namespace {
// The active RMS reduction in Triton 3.3 uses 4 channels per lane
// at width 1024, 8 at width 1536. The two empty warps of the latter
// participate only as zeros in the final butterfly.
template<int V>
struct alignas(2*V) Chunk { bf v[V]; };

template<int D, int V>
__global__ void gather_rms(const Chunk<V>* x, const int64_t* idx,
                           const float4* wp, const float4* wo, const float4* wl,
                           const float* f4, const float* f8, const float* f12,
                           uint2* weights, bf* packed, Chunk<V>* flat, float* rstd,
                           bool* distinct, int* narrow, float eps) {
    constexpr int threads = D / V, blocks = (4 * D * 16) / threads;
    const int tid = threadIdx.x;
    const int row = int(blockIdx.x) - blocks;
    if (row < 0) {
        // Pack each aligned 4-column group once, including padding.
        const int p = blockIdx.x * threads + tid, i = p / 16, j = p % 16;
        float4 v = {};
        if (j < 4) v = wp[4*i+j];
        else if (j == 4) v = wo[i];
        else if (j < 9) v = wl[4*i+j-5];
        weights[p] = {pack_pair(v.x, v.y), pack_pair(v.z, v.w)};
        if (!p) {
            bool ok = true, unique = true;
            #pragma unroll
            for (int a = 0; a < 4; ++a) {
                ok &= idx[a] >= 0 && idx[a] < 16;
                #pragma unroll
                for (int b = 0; b < a; ++b) unique &= idx[a] != idx[b];
            }
            // Check the original int64 indices inside their producer.
            // Repeated indices are valid for reads, but not for writes.
            CUDA_KERNEL_ASSERT_MSG(ok, "xHC active index out of range");
            *distinct = ok && unique;
            #pragma unroll
            for (int a = 0; a < 4; ++a) narrow[a] = ok && unique ? int(idx[a]) : 0;
        }
        if (packed && p < 24 * D) {
            const int tap = p / D, c = p % D;
            const float z = tap < 4 ? f4[c*4+tap] :
                            tap < 12 ? f8[c*8+tap-4] : f12[c*12+tap-12];
            packed[p] = __float2bfloat16_rn(z);
        }
        return;
    }

    Chunk<V> val[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        // No dependency on the packing CTAs. Invalid reads must never
        // access other rows before the full-width asynchronous check.
        const int s = int(idx[j] & 15);
        val[j] = x[(row*16+s)*threads+tid];
    }
    float sum = 0.f;
    #pragma unroll
    for (int c = 0; c < V; ++c) {
        float v = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float u = __bfloat162float(val[j].v[c]);
            v = __fmaf_rn(u, u, v);
        }
        sum = __fadd_rn(sum, v);
    }
    #pragma unroll
    for (int step = 16; step; step >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, step);
    __shared__ float warp[threads / 32];
    if (tid % 32 == 0) warp[tid / 32] = sum;
    __syncthreads();
    sum = tid % 8 < threads / 32 ? warp[tid % 8] : 0.f;
    #pragma unroll
    for (int step = 4; step; step >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, step);
    float mean, r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(mean) : "f"(sum), "f"(float(4*D)));
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(mean + eps));
    if (!tid) rstd[row] = r;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        Chunk<V> out;
        #pragma unroll
        for (int c = 0; c < V; ++c)
            out.v[c] = __float2bfloat16_rn(__bfloat162float(val[j].v[c]) * r);
        auto dst = flat + (row*4+j)*threads + tid;
#if __CUDA_ARCH__ >= 800
        // The projection immediately consumes these normalized rows.
        // Prioritize them over the wider gather input in L2.
        if constexpr (V == 8) {
            uint4 bits;
            memcpy(&bits, &out, sizeof(bits));
            unsigned long long cache;
            asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(cache));
            asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;"
                         :: "l"(dst), "r"(bits.x), "r"(bits.y), "r"(bits.z), "r"(bits.w),
                            "l"(cache) : "memory");
        } else
#endif
        {
            *dst = out;
        }
    }
}
} // namespace

void gather_launch(const void* x, const int64_t* idx, const float* wp, const float* wo, const float* wl,
                   const float* f4, const float* f8, const float* f12, void* weights, void* packed,
                   void* flat, float* rstd, bool* distinct, int* narrow,
                   float eps, int m, int d, cudaStream_t stream) {
    auto launch = [&](auto kernel, auto v) {
        using T = decltype(v);
        const int threads = d * sizeof(bf) / sizeof(T);
        kernel<<<m + 64*d/threads, threads, 0, stream>>>(
            static_cast<const T*>(x), idx, reinterpret_cast<const float4*>(wp),
            reinterpret_cast<const float4*>(wo), reinterpret_cast<const float4*>(wl),
            f4, f8, f12, static_cast<uint2*>(weights), static_cast<bf*>(packed),
            static_cast<T*>(flat), rstd, distinct, narrow, eps);
    };
    if (d == 1024) launch(gather_rms<1024,4>, Chunk<4>{});
    else launch(gather_rms<1536,8>, Chunk<8>{});
}

namespace {
// Match the unfused FP32 multiply/add and Triton's exponential and
// division instructions, including the order of the four-way sum.
__device__ __forceinline__ float gate_exp(float v) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(__fmul_rn(v, 0x1.715476p0f)));
    return y;
}

__device__ __forceinline__ float gate_div(float a, float b) {
    float y;
    asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
    return y;
}

__device__ __forceinline__ float sigmoid(bf z, float g, float b) {
    const float x = __fadd_rn(__fmul_rn(__bfloat162float(z), g), b);
    return gate_div(1.f, 1.f + gate_exp(-x));
}

struct alignas(16) Bias { float v[4]; };

__global__ void projection_gates(const Pack* logits, const float* gate,
                                 const Bias* bp, const float* bo, const Bias* bl,
                                 Bias* pre, float* post, Bias* local, int rows,
                                 const unsigned* weights, uint4* packed, Pack* live, int blocks) {
    if (blockIdx.x < blocks) {
        pack_tile(weights, packed);
        return;
    }
    // Four lanes cover a token. Each owns a full local softmax row.
    const int i = (blockIdx.x - blocks) * blockDim.x + threadIdx.x;
    const int row = i / 4, j = i % 4;
    if (row >= rows) return;
    const Pack p = logits[row*16+j], l = logits[row*16+5+j];
    const bf o = logits[row*16+4].v[j];
    if (live) {
        live[row*9+j] = p;
        live[row*9+4].v[j] = o;
        live[row*9+5+j] = l;
    }
    const Bias b = bp[j], a = bl[j];
    Bias out, z;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        out.v[c] = sigmoid(p.v[c], gate[0], b.v[c]);
        z.v[c] = __fadd_rn(__fmul_rn(__bfloat162float(l.v[c]), gate[2]), a.v[c]);
    }
    pre[i] = out;
    post[i] = 2.f * sigmoid(o, gate[1], bo[j]);
    const float peak = fmaxf(fmaxf(z.v[0], z.v[1]), fmaxf(z.v[2], z.v[3]));
    #pragma unroll
    for (int c = 0; c < 4; ++c) z.v[c] = gate_exp(z.v[c] - peak);
    const float sum = ((z.v[0] + z.v[1]) + z.v[2]) + z.v[3];
    #pragma unroll
    for (int c = 0; c < 4; ++c) z.v[c] = gate_div(z.v[c], sum);
    local[i] = z;
}

// One lane handles four pre coefficients, one post coefficient and one
// softmax row. Match the Triton reductions, including the contracted
// first multiply-add in each four-term dot and sigmoid bias gradient.
template<int FIRST, int LAST>
__device__ __forceinline__ float sum_lanes(float v) {
    #pragma unroll
    for (int step = FIRST; step >= LAST; step >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, step);
    return v;
}

__device__ __forceinline__ float sum_products(float a, float b) {
    return sum_lanes<8,4>(__fmaf_rn(a, b, __shfl_xor_sync(0xffffffff, __fmul_rn(a, b), 16)));
}

__device__ __forceinline__ float gate_dot(Bias a, Bias b) {
    float v = __fmul_rn(a.v[1], b.v[1]);
    v = __fmaf_rn(a.v[0], b.v[0], v);
    v = __fmaf_rn(a.v[2], b.v[2], v);
    return __fmaf_rn(a.v[3], b.v[3], v);
}

struct TemporalSums {
    const float4* taps;
    const float* mix;
    float *w4, *w8, *w12, *gate;
    int d;
    bool amp;
};

// These blocks use the same reduction order as the Triton [tiles,32]
// and [parts] tiles. The paired path supplies 17..64 temporal tiles.
__device__ __forceinline__ void reduce_temporal(TemporalSums t, int tiles, int block) {
    const int id = threadIdx.x, lane = id % 32, warp = id / 32;
    __shared__ __align__(16) float sums[4][32];
    if (block < 4) {
        const int parts = tiles * (t.d / 64);
        float acc = 0.f;
        for (int i = id; i < parts; i += 128)
            acc += t.mix[4*i + block];
        acc = sum_lanes<16,1>(acc);
        if (!lane) sums[warp][0] = acc;
        __syncthreads();
        if (!id) {
            float result = (sums[0][0] + sums[2][0]) + (sums[1][0] + sums[3][0]);
            t.gate[block] = t.amp ? __bfloat162float(__float2bfloat16_rn(result)) : result;
        }
        return;
    }
    const int col = (block - 4) * 32;
    const int tap = col / t.d, start = col % t.d;
    float4 acc = {};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int tile = id / 8 + i * 16;
        if (tile < tiles) {
            const float4 v = t.taps[(tile*24*t.d + col)/4 + id%8];
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
    }
    float4 row = {sum_lanes<16,8>(acc.x), sum_lanes<16,8>(acc.y),
                  sum_lanes<16,8>(acc.z), sum_lanes<16,8>(acc.w)};
    if (lane < 8) reinterpret_cast<float4*>(sums[warp])[lane] = row;
    __syncthreads();
    if (!warp) {
        const float total = (sums[0][lane] + sums[2][lane]) + (sums[1][lane] + sums[3][lane]);
        const float grad = __bfloat162float(__float2bfloat16_rn(total));
        const int c = start + lane;
        if (tap < 4) t.w4[c*4 + tap] = grad;
        else if (tap < 12) t.w8[c*8 + tap-4] = grad;
        else t.w12[c*12 + tap-12] = grad;
    }
}

template<bool TEMPORAL, bool TILED = false>
__global__ void gate_gradients(const Pack* logits, const float* gates, const Bias* pre,
                               const float* post, const Bias* local, const Bias* dp,
                               const float* dpost, const Bias* dlocal, Pack* dl, float* partial,
                               int groups, int stride, TemporalSums t) {
    if (TEMPORAL && blockIdx.x >= groups) {
        reduce_temporal(t, groups/4, blockIdx.x - groups);
        return;
    }
    __shared__ float sums[4][39];
    const int i = blockIdx.x * 128 + threadIdx.x;
    const int j = i % 4, lane = i % 32, row = i / 4;
    auto warp = sums[threadIdx.x / 32];
    const Bias p = pre[i], l = local[i], gl = dlocal[i];
    Bias gp = dp[i];
    if constexpr (TILED) {
        // One block covers 32 tokens with four float4 vectors each.
        // Combine stripes in channel order before the sigmoid VJP.
        const Bias mid = dp[i + groups*128], last = dp[i + groups*256];
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            gp.v[c] = (gp.v[c] + mid.v[c]) + last.v[c];
    }
    // Read saved logits at their own stride and write a padded gradient.
    const Pack* z = logits + row * stride;
    const Pack zp = z[j], zl = z[5 + j];
    const float o = post[i], go = dpost[i];
    const float zo = __bfloat162float(z[4].v[j]);
    const float dot = gate_dot(l, gl);
    Bias ap, al, xp, xl;
    Pack outp, outl;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float a = __fmul_rn(gp.v[c], p.v[c]), b = 1.f - p.v[c];
        ap.v[c] = __fmul_rn(a, b);
        al.v[c] = __fmaf_rn(-dot, l.v[c], __fmul_rn(gl.v[c], l.v[c]));
        xp.v[c] = __bfloat162float(zp.v[c]);
        xl.v[c] = __bfloat162float(zl.v[c]);
        outp.v[c] = __float2bfloat16_rn(ap.v[c] * gates[0]);
        outl.v[c] = __float2bfloat16_rn(al.v[c] * gates[2]);
        float bp = sum_products(a, b);
        float bl = sum_lanes<16,4>(al.v[c]);
        if (lane < 4) {
            warp[4*j+c] = bp;
            warp[20+4*j+c] = bl;
        }
    }
    const float a = __fmul_rn(go, o), b = __fmaf_rn(-0.5f, o, 1.f);
    const float ao = __fmul_rn(a, b);
    dl[row*16 + j] = outp;
    dl[row*16 + 4].v[j] = __float2bfloat16_rn(ao * gates[1]);
    dl[row*16 + 5 + j] = outl;
    // Zero all 28 padded columns read by the BF16 weight GEMM.
    dl[row*16 + 9 + j] = {};
    if (j < 3) dl[row*16 + 13 + j] = {};
    const float bo = sum_products(a, b);
    const float g0 = sum_lanes<16,1>(gate_dot(ap, xp));
    const float g2 = sum_lanes<16,1>(gate_dot(al, xl));
    const float g1 = sum_lanes<2,1>(sum_products(ao, zo));
    if (lane < 4) warp[16+j] = bo;
    if (!lane) {
        warp[36] = g0;
        warp[37] = g1;
        warp[38] = g2;
    }
    __syncthreads();
    const int c = threadIdx.x;
    if (c < 39)
        partial[blockIdx.x*39+c] = (sums[0][c] + sums[2][c]) + (sums[1][c] + sums[3][c]);
}
} // namespace

void launch_gate_gradients(const void* logits, const float* gates, const float* pre, const float* post,
                           const float* local, const float* dp, const float* dpost, const float* dlocal,
                           void* dl, float* partial, int groups, int stride, int d,
                           const float* taps, const float* mix,
                           float* w4, float* w8, float* w12, float* gate, bool amp, bool tiled,
                           cudaStream_t stream) {
    TemporalSums t{reinterpret_cast<const float4*>(taps), mix, w4, w8, w12, gate, d, amp};
    auto kernel = tiled ? gate_gradients<true, true>
                        : (taps ? gate_gradients<true> : gate_gradients<false>);
    const int blocks = groups + (taps ? 24*(d/32) + 4 : 0);
    kernel<<<blocks, 128, 0, stream>>>(
        static_cast<const Pack*>(logits), gates, reinterpret_cast<const Bias*>(pre), post,
        reinterpret_cast<const Bias*>(local), reinterpret_cast<const Bias*>(dp), dpost,
        reinterpret_cast<const Bias*>(dlocal), static_cast<Pack*>(dl), partial, groups, stride, t);
}

void launch_gates(const void* logits, const float* gates, const float* bp, const float* bo,
                  const float* bl, float* pre, float* post, float* local, int m,
                  const void* weights, void* packed, void* live, int d, cudaStream_t stream) {
    const int blocks = packed ? d / 8 : 0;
    projection_gates<<<blocks+(m+31)/32, 128, 0, stream>>>(
        static_cast<const Pack*>(logits), gates, reinterpret_cast<const Bias*>(bp), bo,
        reinterpret_cast<const Bias*>(bl), reinterpret_cast<Bias*>(pre), post,
        reinterpret_cast<Bias*>(local), m, static_cast<const unsigned*>(weights),
        static_cast<uint4*>(packed), static_cast<Pack*>(live), blocks);
}

using Pair = __nv_bfloat162;

__device__ __forceinline__ float2 madd(float2 a, float2 b, float2 c) {
    return {__fmaf_rn(a.x, b.x, c.x), __fmaf_rn(a.y, b.y, c.y)};
}

__device__ __forceinline__ float2 rounded(float2 a) {
    return __bfloat1622float2(__floats2bfloat162_rn(a.x, a.y));
}

// A warp consumes 64 channels over 128 steps. Eight lanes together
// copy a full row into a shared buffer, four rows per instruction.
constexpr int H = 16;
__device__ __forceinline__ void stage(Pair* slot, const Pair* x, const Pair* dy, int ld, int t) {
#if __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x;
    // Commit an empty final window so every iteration can wait for
    // the earlier of two groups. Keep even the zero-fill address valid.
    const int bytes = t < 128 ? 16 : 0;
    #pragma unroll
    for (int j = 0; j < H; j += 4) {
        const int i = j + lane / 8, c = 4 * (lane % 8);
        auto addr = static_cast<unsigned>(__cvta_generic_to_shared(slot + i * 32 + c));
        const int offset = ((t % 128) + i) * ld + c;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                     :: "r"(addr), "l"(x + offset), "r"(bytes) : "memory");
        if (dy) {
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                         :: "r"(addr + H * 128), "l"(dy + offset), "r"(bytes) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

// Keep eleven input samples in registers between shared-memory windows.
// One warp covers two channels per lane for a complete 128-sample tile.
__global__ void temporal_fwd(const Pair* __restrict__ x, const float* gates,
                             const Pair* __restrict__ w, Pair* __restrict__ out,
                             int steps, int ld, bool amp) {
#if __CUDA_ARCH__ >= 800
    const int tile = blockIdx.y, ch = blockIdx.x, lane = threadIdx.x;
    const int c = ch * 32 + lane;
    const int off = tile * 128 * ld + ch * 32;
    x += off;
    out += off;
    __shared__ __align__(16) Pair buf[2][H * 32];
    stage(buf[0], x, nullptr, ld, 0);

    float2 hist[12], taps[24];
    #pragma unroll
    for (int i = 0; i < 11; ++i)
        hist[i] = tile % steps == 0 ? float2{} : __bfloat1622float2(x[(i - 11) * ld + lane]);
    float gate[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        gate[k] = amp ? __bfloat162float(__float2bfloat16_rn(gates[k])) : gates[k];
    #pragma unroll
    for (int i = 0; i < 24; ++i) taps[i] = __bfloat1622float2(w[i * ld + c]);

    #pragma unroll 1
    for (int t = 0; t < 128; t += H) {
        const int now = (t / H) & 1;
        stage(buf[1 - now], x, nullptr, ld, t + H);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncwarp();
        #pragma unroll
        for (int q = 0; q < H; ++q) {
            const float2 raw = __bfloat1622float2(buf[now][q * 32 + lane]);
            hist[11] = raw;
            float2 y;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                float2 sum = {};
                #pragma unroll
                for (int r = 0; r < (i + 1) * 4; ++r) {
                    const int j = 2 * i * (i + 1) + r;
                    sum = madd(hist[8 - i * 4 + r], taps[j], sum);
                }
                const float2 v = rounded(sum);
                if (i == 0) {
                    // Match the two lanes of the Triton gate sum. The low
                    // lane rounds the direct product, the high lane the filter.
                    y.x = __fmaf_rn(v.x, gate[1], __fmul_rn(raw.x, gate[0]));
                    y.y = __fmaf_rn(raw.y, gate[0], __fmul_rn(v.y, gate[1]));
                } else {
                    y = madd(v, {gate[i+1], gate[i+1]}, y);
                }
            }
            out[(t + q) * ld + lane] = __floats2bfloat162_rn(y.x, y.y);
            #pragma unroll
            for (int k = 0; k < 11; ++k) hist[k] = hist[k + 1];
        }
        __syncwarp();
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#else
    asm volatile("trap;");
#endif
}

void launch_temporal_forward(const void* x, const float* gate, const void* w, void* out,
                             int tiles, int steps, int d, bool amp, cudaStream_t stream) {
    temporal_fwd<<<dim3(d / 64, tiles), 32, 0, stream>>>(
        static_cast<const Pair*>(x), gate, static_cast<const Pair*>(w), static_cast<Pair*>(out),
        steps, d / 2, amp);
}

// Each lane computes consecutive causal input gradients for one
// channel. Keep the BF16 rounding before every tap and final addition.
// Short tiles can look ahead across more than one tile boundary.
template<int D, int Samples>
__device__ __forceinline__ void dx_window(
        const bf* dy, const float* gate, const bf* weights, bf* dx,
        int steps, bool amp, int tile, int col, bf* staged = nullptr) {
#if __CUDA_ARCH__ >= 800
    const int off = tile * (Samples * D) + col;
    float gates[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        gates[i] = amp ? __bfloat162float(__float2bfloat16_rn(gate[i])) : gate[i];

    float v[Samples+11], acc[Samples] = {};
    #pragma unroll
    for (int j = 0; j < Samples+11; ++j) {
        // The complete eleven-sample halo fits in the next 32-sample
        // tile. Shorter windows can cross two tile boundaries.
        const bool live = j < Samples || (Samples >= 11
            ? tile % steps != steps - 1
            : (tile % steps) * Samples + j < steps * Samples);
        v[j] = live ? __bfloat162float(dy[off + j * D]) : 0.f;
    }

    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int taps = 4 * (i + 1);
        float g[Samples+11];
        #pragma unroll
        for (int j = 0; j < Samples + taps - 1; ++j) {
            const float product = __fmul_rn(gates[i+1], v[j]);
            asm("{ .reg .b16 y; cvt.rn.bf16.f32 y, %1; cvt.f32.bf16 %0, y; }"
                : "=f"(g[j]) : "f"(product));
        }
        #pragma unroll
        for (int r = 0; r < taps; ++r) {
            const float w = __bfloat162float(weights[(2*i*(i+1) + r) * D + col]);
            #pragma unroll
            for (int j = 0; j < Samples; ++j)
                acc[j] = __fmaf_rn(g[j + taps - 1 - r], w, acc[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < Samples; j += 2) {
        auto direct = __floats2bfloat162_rn(gates[0] * v[j], gates[0] * v[j+1]);
        auto result = __hadd2(__floats2bfloat162_rn(acc[j], acc[j+1]), direct);
        if (staged) {
            staged[j*512 + threadIdx.x] = result.x;
            staged[(j+1)*512 + threadIdx.x] = result.y;
        }
        dx[off + j * D] = result.x;
        dx[off + (j+1) * D] = result.y;
    }
#else
    asm volatile("trap;");
#endif
}

// One lane accumulates 32 consecutive input gradients for a channel.
// Reuse the rounded gated derivatives across taps, then pack adjacent
// times for the independently rounded direct path and the final add.
template<int D>
__global__ __launch_bounds__(64, 8) void temporal_dx(
        const bf* __restrict__ dy, const float* __restrict__ gate,
        const bf* __restrict__ weights, bf* __restrict__ dx, int steps, bool amp) {
    const int warp = blockIdx.x * 2 + threadIdx.x / 32;
    const int tile = warp / (D / 32);
    const int col = (warp % (D / 32)) * 32 + threadIdx.x % 32;
    dx_window<D,32>(dy, gate, weights, dx, steps, amp, tile, col);
}

void launch_temporal_dx(const void* dy, const float* gate, const void* w, void* dx,
                        int m, int t, int d, bool amp, cudaStream_t stream) {
    auto kernel = d == 1536 ? temporal_dx<1536> : temporal_dx<1024>;
    kernel<<<m * d / 2048, 64, 0, stream>>>(static_cast<const bf*>(dy), gate,
        static_cast<const bf*>(w), static_cast<bf*>(dx), t / 32, amp);
}

// Each block stages eight consecutive input gradients for a 512-channel
// stripe. Two warps consume each row, eight streams per warp. The dense
// gradient also feeds the later active-stream projection.
__global__ __launch_bounds__(512, 2) void temporal_read(
        const bf* __restrict__ dy, const float* __restrict__ gate, const bf* __restrict__ weights,
        bf* __restrict__ dx, int steps, bool amp, const Vec* x, const float* pre,
        Vec* __restrict__ ds, float* __restrict__ parts, const Vec* residual,
        const int64_t* idx, int rows) {
    constexpr int D = 1536, width = D / 8;
    const int tile = rows / 8 - 1 - blockIdx.x / 3;
    const int stripe = blockIdx.x % 3;
    __shared__ __align__(16) bf staged[8 * 512];
    dx_window<D,8>(dy, gate, weights, dx, steps, amp, tile, stripe*512 + threadIdx.x, staged);
    __syncthreads();

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int token = tile * 8 + warp / 2;
    const int col = stripe*64 + lane;
    const auto* window = reinterpret_cast<const Vec*>(staged) + (warp / 2)*64 + lane;
    Vec g[2] = {window[0], window[32]};
    constexpr int prefix = (16 << 20) / (4 * D * sizeof(bf));
    #pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        const int stream = (warp % 2)*8 + j;
        const int row = token * 16 + stream;
        bool active = false;
        #pragma unroll
        for (int k = 0; k < 4; ++k) active |= idx[k] == stream;
        Vec v[2], r[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int at = row * width + col + i * 32;
            v[i] = load_reused(x + at, active && token < prefix);
            if (!active) r[i] = residual[at];
        }
        // Keep the stream loop separate from the unrolled read_grad.
        // Here the two gradient vectors stay live across eight streams.
        float dot = __fmul_rn(__bfloat162float(g[0].v[1]), __bfloat162float(v[0].v[1]));
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (k != 1)
                dot = __fmaf_rn(__bfloat162float(g[k/8].v[k%8]), __bfloat162float(v[k/8].v[k%8]), dot);
        }
        #pragma unroll
        for (int i = 16; i > 0; i >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, i);
        if (!active) {
            const float weight = pre[row];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                Vec y;
                #pragma unroll
                for (int k = 0; k < 8; ++k)
                    y.v[k] = __hadd(r[i].v[k], __float2bfloat16_rn(weight * __bfloat162float(g[i].v[k])));
                store_streaming(ds + row * width + col + i * 32, y);
            }
        }
        if (!lane) parts[stripe * rows * 16 + row] = dot;
    }
}

void launch_temporal_read(const void* dy, const float* gate, const void* w, void* dx,
                          int t, bool amp, const void* x, const float* pre, void* ds, float* parts,
                          const void* residual, const int64_t* idx, int m, cudaStream_t stream) {
    // Full 128-step windows ensure there are no partial tiles.
    temporal_read<<<m / 8 * 3, 512, 0, stream>>>(
        static_cast<const bf*>(dy), gate, static_cast<const bf*>(w), static_cast<bf*>(dx), t / 8, amp,
        static_cast<const Vec*>(x), pre, static_cast<Vec*>(ds), parts, static_cast<const Vec*>(residual), idx, m);
}

__global__ void temporal_dw(const Pair* x, const float* gates, const Pair* w, const Pair* dy,
                            float2* dw, float* dg, int steps, int ld, bool amp) {
#if __CUDA_ARCH__ >= 800
    const int tile = blockIdx.x, ch = blockIdx.y, lane = threadIdx.x;
    const int off = tile * 128 * ld + ch * 32;
    x += off;
    dy += off;
    const int c = ch * 32 + lane;
    __shared__ __align__(16) Pair buf[2][2 * H * 32];
    stage(buf[0], x, dy, ld, 0);

    // Zero the causal halo only for the first tile of each sequence.
    float2 hist[12], taps[24], acc[24] = {}, gate_acc[4] = {};
    #pragma unroll
    for (int i = 0; i < 11; ++i)
        hist[i] = tile % steps == 0 ? float2{} : __bfloat1622float2(x[(i - 11) * ld + lane]);
    float gate[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k)
        gate[k] = amp ? __bfloat162float(__float2bfloat16_rn(gates[k + 1])) : gates[k + 1];
    #pragma unroll
    for (int i = 0; i < 24; ++i) taps[i] = __bfloat1622float2(w[i * ld + c]);

    #pragma unroll 1
    for (int t = 0; t < 128; t += H) {
        const int now = (t / H) & 1;
        stage(buf[1 - now], x, dy, ld, t + H);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncwarp();
        #pragma unroll 8
        for (int q = 0; q < H; ++q) {
            const float2 raw = __bfloat1622float2(buf[now][q * 32 + lane]);
            const float2 g = __bfloat1622float2(buf[now][(H + q) * 32 + lane]);
            hist[11] = raw;
            gate_acc[0] = madd(raw, g, gate_acc[0]);
            // Preserve the reference BF16 boundaries on both the
            // incoming filter gradient and the reconstructed branch.
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                const float2 grad = rounded({g.x * gate[i], g.y * gate[i]});
                float2 sum = {};
                #pragma unroll
                for (int r = 0; r < (i + 1) * 4; ++r) {
                    const int j = 2 * i * (i + 1) + r;
                    float2 src = hist[8 - i * 4 + r];
                    sum = madd(src, taps[j], sum);
                    acc[j] = madd(src, grad, acc[j]);
                }
                gate_acc[i + 1] = madd(rounded(sum), g, gate_acc[i + 1]);
            }
            #pragma unroll
            for (int k = 0; k < 11; ++k) hist[k] = hist[k + 1];
        }
        __syncwarp();
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    #pragma unroll
    for (int i = 0; i < 24; ++i)
        dw[(tile * 24 + i) * ld + c] = acc[i];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float z = gate_acc[k].x + gate_acc[k].y;
        #pragma unroll
        for (int i = 16; i > 0; i >>= 1) z += __shfl_xor_sync(0xffffffff, z, i);
        if (!lane) dg[(tile * (ld / 32) + ch) * 4 + k] = z;
    }
#else
    asm volatile("trap;");
#endif
}

void launch_temporal_dw(const void* x, const float* gate, const void* w, const void* dy,
                        float* dw, float* dg, int tiles, int steps, int d, bool amp, cudaStream_t stream) {
    temporal_dw<<<dim3(tiles, d / 64), 32, 0, stream>>>(
        static_cast<const Pair*>(x), gate, static_cast<const Pair*>(w),
        static_cast<const Pair*>(dy), reinterpret_cast<float2*>(dw), dg, steps, d / 2, amp);
}
"""


@lru_cache(maxsize=1)
def _native_xhc():
    """Build the PyTorch 2.8 SM90 sparse write, projection, and temporal kernels lazily."""
    if not torch.__version__.startswith("2.8."):
        return None
    import hashlib
    import warnings
    from torch.utils.cpp_extension import CUDA_HOME, load_inline

    if not CUDA_HOME:
        return None
    tag = hashlib.sha256((_XHC_CPP + _XHC_CUDA).encode()).hexdigest()[:12]
    try:
        return load_inline(
            name="fr_xhc_sm90_" + tag,
            cpp_sources=_XHC_CPP,
            cuda_sources=_XHC_CUDA,
            extra_cflags=["-O2"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90,code=sm_90"],
            no_implicit_headers=True,
        )
    except (ImportError, OSError, RuntimeError, TypeError) as exc:
        warnings.warn(f"Native xHC unavailable, using Triton: {exc}", RuntimeWarning)
        return None


_native_ops = _native_xhc

__all__ = [
    "_native_ops",
    "_native_write",
    "_native_xhc",
    "_restore_projection",
    "_try_native_eager_read",
    "_try_native_paired_write",
]

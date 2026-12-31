"""On-demand C++ pybind11 extension for low-overhead Triton argument binding and autograd checks."""

from __future__ import annotations

from functools import lru_cache

import torch

from flash_residuals.utils.precision import HAS_TRITON

if HAS_TRITON:
    import triton

    _CACHE_SUPPORTED = (
        triton.__version__.startswith("3.3.")
        and torch.__version__.startswith("2.8.")
        and torch.version.cuda is not None
    )
else:
    _CACHE_SUPPORTED = False


_BIND_CPP = r"""
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/autograd/graph_task.h>
#include <torch/csrc/autograd/python_cpp_function.h>
#include <torch/csrc/autograd/python_function.h>
#include <torch/csrc/autograd/function.h>
#include <torch/csrc/autograd/functions/accumulate_grad.h>

// Preserve tuple structure for optional and grouped Triton arguments.
// Defer tensor subclasses to the Python path.
template<bool Check>
static bool bind_args(const py::tuple& tensors, int device, py::tuple& layout, py::tuple& buffers) {
    if (layout.size() != tensors.size()) return false;
    for (size_t i = 0; i < tensors.size(); ++i) {
        py::handle t = PyTuple_GET_ITEM(tensors.ptr(), i);
        if (t.is_none()) {
            if constexpr (Check) {
                if (!layout[i].is_none()) return false;
            } else layout[i] = py::none();
            buffers[i] = py::none();
        } else if (THPVariable_CheckExact(t.ptr())) {
            const auto& tensor = THPVariable_Unpack(t.ptr());
            if (!tensor.is_cuda() || tensor.get_device() != device || tensor.is_neg()) return false;
            const auto ptr = reinterpret_cast<uintptr_t>(tensor.data_ptr());
            // The low four bits carry the byte offset modulo 16.
            const long code = 16 * static_cast<int>(tensor.scalar_type()) + (ptr & 15);
            if constexpr (Check) {
                py::handle saved = PyTuple_GET_ITEM(layout.ptr(), i);
                if (!PyLong_CheckExact(saved.ptr()) || PyLong_AsLong(saved.ptr()) != code) return false;
            } else layout[i] = py::int_(code);
            // The tuple is new and belongs solely to this invocation.
            PyTuple_SET_ITEM(buffers.ptr(), i, py::int_(ptr).release().ptr());
        } else if (PyTuple_CheckExact(t.ptr())) {
            auto group = py::reinterpret_borrow<py::tuple>(t);
            if (Check && !PyTuple_CheckExact(layout[i].ptr())) return false;
            auto key = Check ? py::reinterpret_borrow<py::tuple>(layout[i]) : py::tuple(group.size());
            py::tuple values(group.size());
            if (!bind_args<Check>(group, device, key, values)) return false;
            if (!Check) layout[i] = key;
            buffers[i] = values;
        } else {
            return false;
        }
    }
    return true;
}

// Inspect only the residual predecessor, without wrapping the scalar
// parameters or the other inputs in Python autograd objects.
static py::object residual_chain(const py::tuple& types, bool mix, bool update) {
    using namespace torch::autograd;
    const auto* info = get_current_graph_task_exec_info();
    if (!info || !info->empty() || get_current_graph_task_keep_graph()
            || at::GradMode::is_enabled() || types.size() != 4) return py::none();
    auto node = get_current_node();
    if (!node || node->next_edges().size() < (update ? 5 : 4)) return py::none();
    const auto stream = node->stream();
    auto clear = [&](const std::shared_ptr<Node>& p) {
        return p && p->post_hooks().empty() && p->pre_hooks().empty()
                 && p->tensor_pre_hooks().empty() && p->retains_grad_hooks().empty();
    };
    if (!clear(node)) return py::none();

    // A leaf keeps a weak reference to its accumulator. Its strong
    // owners must be exactly our local handle and the identified edges.
    auto eligible = [&](const std::shared_ptr<Node>& p) {
        return dynamic_cast<AccumulateGrad*>(p.get()) && clear(p);
    };
    auto x0 = mix ? node->next_edges()[1].function : nullptr;
    auto d = update ? node->next_edges()[4].function : nullptr;
    mix = eligible(x0) && x0.use_count() >= 3;
    update = eligible(d) && d.use_count() == 3;
    if (!mix && !update) return py::none();

    // Only combine coefficients when every contribution comes from
    // this same ordered segment, and autograd would add FP32 scalars.
    const auto a = node->next_edges()[2].function;
    const auto b = node->next_edges()[0].function;
    auto coefficient = [&](const std::shared_ptr<Node>& p) {
        if (!eligible(p)) return false;
        const auto& value = static_cast<AccumulateGrad*>(p.get())->variable;
        return value.is_cuda() && value.dim() == 0 && value.scalar_type() == at::kFloat;
    };
    bool pair = mix && a != b && coefficient(a) && coefficient(b);
    py::list sources;
    py::object add = py::none();
    node = node->next_edges()[3].function;
    while (node && (mix || update)) {
        if (node->stream() != stream || !clear(node)) break;
        auto owner = py::reinterpret_steal<py::object>(functionToPyObject(node));
        if (!owner) throw py::error_already_set();
        const auto type = reinterpret_cast<PyObject*>(Py_TYPE(owner.ptr()));
        const auto& edges = node->next_edges();
        if (type == types[0].ptr()) {
            // AddNorm(x, d) is the end of the update segment but the
            // other residual can still flow through x to an earlier mix.
            if (edges.size() < 2) break;
            if (update && edges[1].function == d) add = owner;
            update = false;
            node = edges[0].function;
        } else {
            if ((type != types[1].ptr() && type != types[2].ptr() && type != types[3].ptr())
                    || edges.size() < 4) break;
            // All mix nodes take x0 at input 1 and the residual at 3.
            if (mix && edges[1].function == x0) {
                if (type != types[3].ptr() && !owner.attr("shared").is_none()) return py::none();
                pair = pair && edges[2].function == a && edges[0].function == b;
                sources.append(owner);
            } else {
                mix = false;
            }
            node = edges[3].function;
        }
    }
    if (sources.empty() || x0.use_count() != static_cast<long>(sources.size()) + 2) {
        if (add.is_none()) return py::none();
        sources = py::list();
    }
    // Bound the number of live partials and Triton specializations.
    const auto owners = static_cast<long>(sources.size()) + 2;
    pair = pair && sources.size() <= 3 && a.use_count() == owners && b.use_count() == owners;
    return py::make_tuple(sources, add, get_current_graph_task_id(), pair);
}

// An AddNorm with a pending update has already passed the ordinary
// backward, task and stream checks in residual_chain. In addition, the
// input mix must have just this consumer and no observable gradient.
static py::object private_mix(py::handle type, py::handle live) {
    using namespace torch::autograd;
    auto node = get_current_node();
    if (!node || node->next_edges().size() != 2) return py::none();
    const auto& mix = node->next_edges()[0].function;
    if (!mix || mix->stream() != node->stream() || !mix->post_hooks().empty()
            || !mix->pre_hooks().empty() || !mix->tensor_pre_hooks().empty()
            || !mix->retains_grad_hooks().empty()) return py::none();
    // PyNode is weakly held by the Python context. Apart from this
    // edge, allow only the original output if it is still alive.
    const bool output = THPVariable_CheckExact(live.ptr())
                        && THPVariable_Unpack(live.ptr()).grad_fn() == mix;
    if (mix.use_count() != 1 + int(output)) return py::none();
    auto owner = py::reinterpret_steal<py::object>(functionToPyObject(mix));
    if (!owner) throw py::error_already_set();
    if (reinterpret_cast<PyObject*>(Py_TYPE(owner.ptr())) != type.ptr()) return py::none();
    const auto& saved = reinterpret_cast<THPFunction*>(owner.ptr())->saved_variables;
    if (saved.size() != 4) return py::none();
    for (const auto& input : saved) if (input.has_hooks()) return py::none();
    return owner;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // Unpacking a saved tensor can change both its strides and whether
    // values have to be negated before reading the underlying storage.
    m.def("dense_storage", [](const py::tuple& saved) {
        for (size_t i = 0; i < saved.size(); ++i) {
            auto* item = PyTuple_GET_ITEM(saved.ptr(), i);
            if (item == Py_None) continue;  // Optional saved tensors and output gradients
            if (!THPVariable_CheckExact(item)) return false;
            const auto& t = THPVariable_Unpack(item);
            if (!t.is_contiguous() || t.is_neg()) return false;
        }
        return true;
    });
    // A residual operation reads identically shaped contiguous BF16
    // activations. Only the norm kernels require wide aligned rows.
    m.def("base_ready", [](const py::tuple& inputs, int64_t limit) {
        const at::Tensor* first = nullptr;
        for (size_t i = 0; i < inputs.size(); ++i) {
            auto* item = PyTuple_GET_ITEM(inputs.ptr(), i);
            if (Py_TYPE(item) != reinterpret_cast<PyTypeObject*>(THPVariableClass)) return false;
            const auto& t = THPVariable_Unpack(item);
            if (!t.is_cuda() || t.scalar_type() != at::kBFloat16 || !t.is_contiguous()) return false;
            if (!first) {
                if (limit && (!t.dim() || t.size(-1) <= 128 || t.size(-1) > limit
                              || t.size(-1) % 4)) return false;
                first = &t;
            } else if (t.device() != first->device() || t.sizes() != first->sizes()) {
                return false;
            }
            if (limit && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16) return false;
        }
        return first != nullptr;
    });
    m.def("residual_chain", &residual_chain);
    m.def("private_mix", &private_mix);
    // The paired path needs both the public fused preconditions and
    // non-view, versioned streams. Leave conversions and errors to Python.
    m.def("read_ready", [](const at::Tensor& streams, py::handle indices, int64_t max_row,
                           const py::tuple& params, const py::object& filters, const py::object& gate) {
        if (streams.dim() != 4 || streams.scalar_type() != at::kBFloat16
                || !streams.is_cuda() || !streams.is_contiguous() || !streams.requires_grad()
                || streams.is_inference() || streams.is_view() || streams.is_neg() || !streams.numel()
                || !THPVariable_CheckExact(indices.ptr())) return false;
        const auto& idx = THPVariable_Unpack(indices.ptr());
        const auto n = streams.size(2), d = streams.size(3), k = idx.numel();
        if (k != 4 || idx.dim() != 1 || idx.device() != streams.device()
                || !idx.is_contiguous() || idx.is_inference()
                || (idx.scalar_type() != at::kInt && idx.scalar_type() != at::kLong)
                || (n != 8 && n != 16) || d < 64 || d % 4 || d > max_row / k) return false;
        auto matches = [&](py::handle obj, at::IntArrayRef shape, bool allow_bf16 = false) {
            if (!THPVariable_CheckExact(obj.ptr())) return false;
            const auto& t = THPVariable_Unpack(obj.ptr());
            return t.device() == streams.device() && t.sizes() == shape && t.is_contiguous() && !t.is_neg()
                && (t.scalar_type() == at::kFloat || (allow_bf16 && t.scalar_type() == at::kBFloat16));
        };
        if (params.size() != 7 || !matches(params[0], {k*d, n}, true)
                || !matches(params[1], {k*d, k}, true) || !matches(params[2], {k*d, k*k}, true)
                || !matches(params[3], {n}) || !matches(params[4], {k})
                || !matches(params[5], {k*k}) || !matches(params[6], {3})) return false;
        if (filters.is_none()) return true;
        if (!PyTuple_CheckExact(filters.ptr()) || !matches(gate, {4})) return false;
        auto w = py::reinterpret_borrow<py::tuple>(filters);
        return w.size() == 3 && matches(w[0], {d, 1, 4}, true)
            && matches(w[1], {d, 1, 8}, true) && matches(w[2], {d, 1, 12}, true);
    });
    // Check standalone sparse write eligibility and logical storage together.
    // Other layouts still use the public validator and conversion path.
    m.def("write_ready", [](const at::Tensor& streams, py::handle indices, int64_t max_row,
                            py::handle output, py::handle local, py::handle post) {
        if (streams.dim() != 4 || !streams.is_cuda() || streams.scalar_type() != at::kBFloat16 ||
            !streams.is_contiguous() || streams.is_neg() || !THPVariable_CheckExact(indices.ptr()))
            return false;
        const auto& idx = THPVariable_Unpack(indices.ptr());
        const auto b = streams.size(0), t = streams.size(1), n = streams.size(2), d = streams.size(3);
        const auto k = idx.numel();
        if (idx.dim() != 1 || idx.device() != streams.device() ||
            (idx.scalar_type() != at::kInt && idx.scalar_type() != at::kLong) ||
            (n != 4 && n != 8 && n != 16) || (k != 2 && k != 4 && k != 8) ||
            k > n || !b || !t || d < 64 || d % 4 || d > max_row / k) return false;
        auto matches = [&](py::handle obj, at::IntArrayRef shape, at::ScalarType dtype) {
            if (!THPVariable_CheckExact(obj.ptr())) return false;
            const auto& tensor = THPVariable_Unpack(obj.ptr());
            return tensor.device() == streams.device() && tensor.sizes() == shape
                && tensor.scalar_type() == dtype && tensor.is_contiguous() && !tensor.is_neg();
        };
        return matches(output, {b,t,d}, at::kBFloat16)
            && matches(local, {b,t,k,k}, at::kFloat) && matches(post, {b,t,k}, at::kFloat);
    });
    // Independent allocations retain the original lifetimes and version counters.
    m.def("norm_buffers", [](const at::Tensor& x, int64_t rows, bool save_input) {
        auto fp = x.options().dtype(at::kFloat);
        return py::make_tuple(save_input ? at::empty_like(x) : at::Tensor(),
                              at::empty_like(x), at::empty_like(x), at::empty({rows}, fp));
    });
    m.def("mix_grads", [](const at::Tensor& x, int64_t ctas, bool accumulate, bool fuse) {
        auto fp = x.options().dtype(at::kFloat);
        auto partials = at::empty({2, ctas}, fp);
        return py::make_tuple(at::empty_like(x), accumulate ? at::Tensor() : at::empty_like(x),
                              partials, fuse ? partials : at::empty({2, ctas, 512}, fp),
                              at::empty({2}, fp));
    });
    m.def("read_buffers", [](const at::Tensor& streams, int64_t k, int64_t stride) {
        auto b = streams.size(0), t = streams.size(1), n = streams.size(2), d = streams.size(3);
        auto opts = streams.options();
        auto fp = opts.dtype(at::kFloat);
        auto valid = opts.dtype(at::kBool);
        return py::make_tuple(
            at::empty({k*d, stride}, opts), at::empty({}, valid),
            py::make_tuple(at::empty({}, valid), at::empty({k}, opts.dtype(at::kInt))),
            at::empty({b*t, k*d}, opts), at::empty({b*t}, fp),
            at::empty({b,t,n}, fp), at::empty({b,t,k}, fp), at::empty({b,t,k,k}, fp),
            at::empty({b,t,d}, opts));
    });
    m.def("write_grads", [](const at::Tensor& out, const at::Tensor& local, const at::Tensor& post) {
        auto fp = out.options().dtype(at::kFloat);
        return py::make_tuple(at::empty_like(out), at::empty_like(local, fp), at::empty_like(post, fp));
    });
    m.def("read_grads", [](const at::Tensor& streams, const at::Tensor& pre,
                           const at::Tensor& logits, int64_t groups, int64_t cols) {
        // The GEMMs consume a padded VJP even for compact saved logits.
        const auto stride = (logits.size(1) + 31) / 32 * 32;
        return py::make_tuple(at::empty_like(streams), at::empty_like(pre),
                              at::empty({logits.size(0), stride}, logits.options()),
                              at::empty({groups, cols}, pre.options()));
    });
    m.def("temporal_grads", [](const at::Tensor& x, const at::Tensor& gate,
                               const at::Tensor& short_w, const at::Tensor& mid_w,
                               const at::Tensor& long_w, int64_t tiles, int64_t blocks) {
        auto fp = x.options().dtype(at::kFloat);
        return py::make_tuple(
            at::empty({tiles, 24, x.size(-1)}, fp), at::empty({tiles*blocks, 4}, fp),
            py::make_tuple(at::empty_like(short_w), at::empty_like(mid_w), at::empty_like(long_w)),
            at::empty_like(gate));
    });
    m.def("projection_grads", [](const at::Tensor& like, int64_t kd, int64_t n, int64_t k,
                               at::ScalarType wp, at::ScalarType wo, at::ScalarType wl) {
        auto opts = like.options();
        auto f = opts.dtype(at::kFloat);
        return py::make_tuple(
            at::empty({kd, n}, opts.dtype(wp)), at::empty({kd, k}, opts.dtype(wo)),
            at::empty({kd, k*k}, opts.dtype(wl)), at::empty({n}, f),
            at::empty({k}, f), at::empty({k*k}, f), at::empty({3}, f));
    });
    m.def("rebind", [](const py::tuple& tensors, int device, py::tuple layout,
                       const py::tuple& args, const py::tuple& previous) -> py::object {
        // Only the slow path populates previous, with exact scalar types.
        // Distinguish e.g. bool and int even when their values compare equal.
        if (args.size() != previous.size()) return py::none();
        for (size_t i = 0; i < args.size(); ++i)
            if (Py_TYPE(PyTuple_GET_ITEM(args.ptr(), i)) != Py_TYPE(PyTuple_GET_ITEM(previous.ptr(), i)))
                return py::none();
        if (!args.equal(previous)) return py::none();
        py::tuple buffers(tensors.size());
        if (!bind_args<true>(tensors, device, layout, buffers)) return py::none();
        return buffers;
    });
    m.def("bind", [](const py::tuple& tensors, int device) -> py::object {
        py::tuple layout(tensors.size()), buffers(tensors.size());
        if (!bind_args<false>(tensors, device, layout, buffers)) return py::none();
        return py::make_tuple(layout, buffers);
    });
}
"""


@lru_cache(maxsize=1)
def _native_ops():
    """Batch eager CUDA tensor allocation, PyTorch 2.8 autograd graph inspection, and pointer extraction."""
    if not torch.__version__.startswith("2.8."):
        return None
    import hashlib

    try:
        from torch.utils.cpp_extension import load_inline

        tag = hashlib.sha256(_BIND_CPP.encode()).hexdigest()[:12]
        return load_inline(
            name="fr_triton_args_" + tag,
            cpp_sources=_BIND_CPP,
            extra_cflags=["-O2"],
            no_implicit_headers=True,
        )
    except (ImportError, OSError, RuntimeError, TypeError):
        return None


def _eager_ops(tensor):
    """Return the native C++ binding helper module for plain eager CUDA tensors, or None."""
    if _CACHE_SUPPORTED and not torch.compiler.is_compiling() and type(tensor) is torch.Tensor:
        return _native_ops()
    return None


__all__ = ["_CACHE_SUPPORTED", "_eager_ops", "_native_ops"]

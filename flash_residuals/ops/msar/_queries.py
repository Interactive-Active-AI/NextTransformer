"""Deferred/compact MSAR query tensor subclasses and vectorized BF16->FP32 reduction kernels."""

from __future__ import annotations

import weakref

import torch

from flash_residuals.utils.precision import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    from ._standalone_read import _QueryGradSlots

    @triton.jit
    def _query_copy(X, Y, N, BROADCAST: tl.constexpr, BLOCK: tl.constexpr, Scale=None):
        col = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        if BROADCAST:
            x = tl.load(X)
        else:
            x = tl.load(X + col, col < N, 0.)
        if Scale is not None:
            x = x.to(tl.float32) * tl.load(Scale).to(tl.float32)
        tl.store(Y + col, x, col < N)

    @triton.jit
    def _query_widen_partial(X, Out, Part, STRIDE, BLOCK: tl.constexpr, UNROLL: tl.constexpr,
                             Gate=None):
        # The large contiguous FP32 reduction assigns 64 groups of
        # four elements to each lane. Do this part of the reduction as
        # we snapshot the BF16 data for the widened result.
        pid = tl.program_id(0)
        col = pid * BLOCK + tl.arange(0, BLOCK)
        acc = tl.full((BLOCK,), 0., tl.float32)
        for i in tl.range(0, 64, loop_unroll_factor=UNROLL):
            addr = i * STRIDE + col
            value = tl.load(X + addr)
            if Gate is not None:
                # Accumulate the same rounded BF16 product that we store.
                value = (value.to(tl.float32) * tl.load(Gate + addr).to(tl.float32)).to(tl.bfloat16)
            if Out is not None:
                tl.store(Out + addr, value)
            acc += value.to(tl.float32)
        a, b = tl.split(tl.reshape(acc, (BLOCK // 4, 2, 2)))
        a0, a2 = tl.split(a)
        a1, a3 = tl.split(b)
        tl.store(Part + pid * (BLOCK // 4) + tl.arange(0, BLOCK // 4), a0 + a1 + a2 + a3)

    @triton.jit
    def _query_reduce_block(part):
        # Combine the two halves of the block down to one warp, then
        # adjacent pairs within the warp, as in the native reduction.
        for i in tl.static_range(4):
            part = tl.sum(tl.reshape(part, (2, 256 >> i)), 0)
        for i in tl.static_range(4):
            part = tl.sum(tl.reshape(part, (16 >> i, 2)), 1)
        return tl.sum(part, 0)

    @triton.jit
    def _query_totals(Part, Out, N: tl.constexpr):
        col = tl.arange(0, 512)
        if N == 0:
            part = tl.load(Part + tl.program_id(0) * 512 + col)
        else:
            part = tl.full((512,), 0., tl.float32)
            for start in tl.static_range(0, N, 512):
                part += tl.load(Part + start + col, start + col < N, 0.)
        total = _query_reduce_block(part)
        tl.store(Out + tl.program_id(0), total)

    def _full_reduction(x):
        # A full FP32 reduction tile contains 512 threads, each with
        # 256 values. Use whole tiles only, with enough blocks to fill
        # the device and without splitting the output for 32-bit indexing.
        blocks, tail = divmod(x.numel(), 512 * 256)
        return (not tail and x.numel() < 2**29 and torch.version.cuda is not None
                and blocks >= 4 * torch.cuda.get_device_properties(x.device).multi_processor_count)

    def _widen_and_sum(x, gate=None, *, share=False):
        n = x.numel()
        blocks = n // (512 * 256)
        out = x if share else torch.empty_like(x)
        parts = out.new_empty(n // 256, dtype=torch.float32)
        sums = parts.new_empty(blocks)
        total = parts.new_empty(())
        _query_widen_partial[(blocks * 4,)](
            x, None if share else out, parts, n // 64, 512, 4, gate, num_warps=1, num_stages=1)
        _query_totals[(blocks,)](parts, sums, 0, num_warps=1)
        _query_totals[(1,)](sums, total, blocks, num_warps=1)
        return out, total

    def _gate_grad(grad, value):
        # Scalar expansions otherwise force a strided multiply over the
        # full activation. Load the scalar once and stream aligned vectors.
        if (not torch.is_grad_enabled() and type(grad) is torch.Tensor and not any(grad.stride())
                and type(value) is torch.Tensor and value.is_contiguous()
                and not grad.is_neg() and not value.is_neg() and value.device == grad.device
                and value.device.index == torch.cuda.current_device()):
            out = torch.empty_like(value)
            n = value.numel()
            _query_copy[(triton.cdiv(n, 2048),)](value, out, n, False, 2048, grad)
            return out
        return grad * value

    class _GateQueries(torch.autograd.Function):
        """Compute the FP32 reduction while the rounded gate product is live."""

        @staticmethod
        def forward(ctx, x, gate):
            ctx.save_for_backward(x if ctx.needs_input_grad[1] else None, gate)
            return _GatedQueries(*_widen_and_sum(x, gate))

        @staticmethod
        def backward(ctx, grad):
            x, gate = ctx.saved_tensors
            return _gate_grad(grad, gate), _gate_grad(grad, x) if x is not None else None

    class _WidenQueries(torch.autograd.Function):
        """Vectorized BF16 -> FP32 copy, preserving broadcast axes on return."""

        @staticmethod
        def forward(ctx, x, cached):
            if cached is not None or _full_reduction(x):
                out, total = cached if cached is not None else _widen_and_sum(x)
                return _CompactQueries(out, total)
            n = x.numel()
            out = torch.empty_like(x, dtype=torch.float32)
            _query_copy[(triton.cdiv(n, 2048),)](x, out, n, False, 2048)
            # Fresh, independent storage. Avoid an extra differentiable view
            # whose gradient hooks can be invalidated by in-place updates.
            return torch.Tensor._make_subclass(_FloatQueries, out)

        @staticmethod
        def backward(ctx, grad):
            # A reduction can deliver a single scalar for millions of elements.
            # Round only distinct elements before expanding the view.
            if not torch.is_grad_enabled() and 0 in grad.stride():
                index = tuple(slice(1) if stride == 0 else slice(None) for stride in grad.stride())
                return grad[index].bfloat16().expand(grad.shape), None
            return grad.bfloat16(), None

    class _QueryReduction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, total, mean):
            ctx.shape = x.shape
            ctx.divisor = x.numel() if mean else None
            if total is None:
                return torch.mean(x)
            # Even sum() must return a fresh tensor so modifying the
            # reduction result cannot affect another consumer of x.
            return total * (1. / x.numel()) if mean else total.clone()

        @staticmethod
        def backward(ctx, grad):
            if ctx.divisor is not None:
                grad = grad / ctx.divisor
            return grad.expand(ctx.shape), None, None

    class _FloatQueries(torch.Tensor):
        __torch_function__ = torch._C._disabled_torch_function_impl

        def _total(self):
            return getattr(self, "_msar_sum", None) if not self._version else None

        def mean(self, *args, **kwargs):
            if not args and not kwargs and self.requires_grad and torch.is_grad_enabled():
                return _QueryReduction.apply(self, self._total(), True)
            return super().mean(*args, **kwargs)

        def sum(self, *args, **kwargs):
            if not args and not kwargs and self.requires_grad and torch.is_grad_enabled():
                total = self._total()
                if total is not None:
                    return _QueryReduction.apply(self, total, False)
            return super().sum(*args, **kwargs)

    class _DeferredQueries:
        """Expose dense storage on general tensor operations or direct access."""

        def _materialize(self):
            # Reading a training tensor inside inference_mode must not turn
            # its persistent backing into an inference tensor. Only the
            # requested operation inherits the caller's inference mode.
            if torch.is_inference_mode_enabled():
                with torch.inference_mode(False), torch.no_grad():
                    return self._materialize_impl()
            return self._materialize_impl()

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            from torch.utils._pytree import tree_map_only
            kwargs = kwargs or {}
            tensors, options = tree_map_only(
                _DeferredQueries, lambda x: x._materialize(), (args, kwargs))
            result = func(*tensors, **options)
            if torch.Tag.inplace_view in func.tags:
                from torch.utils._python_dispatch import return_and_correct_aliasing
                if func.overloadpacket is torch.ops.aten.set_:
                    # Replay only the final binding. In particular, set_()
                    # would try to create empty storage on the meta device.
                    if not isinstance(args[0], _DeferredQueries):
                        return result
                    return return_and_correct_aliasing(
                        torch.ops.aten.set_.source_Tensor, (args[0], result), {}, result)
                return return_and_correct_aliasing(func, args, kwargs, result)
            return result

        @property
        def data(self):
            return self._materialize().data

        @data.setter
        def data(self, value):
            # Replacing Tensor.data bypasses __torch_dispatch__ and need
            # not bump the version. Follow the new storage even when the
            # replacement is itself BF16, or has different strides.
            if isinstance(value, _DeferredQueries):
                value = value._materialize()
            torch.Tensor.data.__set__(self, value)
            self._replace_storage(value.detach())

        def __deepcopy__(self, memo):
            if not self.is_leaf:
                return super().__deepcopy__(memo)
            dense = self._materialize().detach().requires_grad_(self.requires_grad)
            dense.grad = self.grad
            return dense.__deepcopy__(memo)

        def as_subclass(self, cls):
            view = torch.ops.aten.alias.default(self)
            return view if cls is torch.Tensor else view.as_subclass(cls)

        def data_ptr(self):
            return self._materialize().data_ptr()

        def untyped_storage(self):
            return self._materialize().untyped_storage()

        def numpy(self, *, force=False):
            return self.as_subclass(torch.Tensor).numpy(force=force)

        def tolist(self):
            return self._materialize().tolist()

        def __reduce_ex__(self, protocol):
            # Serialize ordinary dense storage without retaining private buffers.
            return self.as_subclass(torch.Tensor).__reduce_ex__(protocol)

    class _CompactQueries(_DeferredQueries, _FloatQueries):
        """Store an independent BF16 snapshot of a losslessly widened tensor.

        Global reductions can consume their FP32 partials immediately. Other
        consumers materialize a single FP32 allocation, shared by all views.
        """

        @staticmethod
        def __new__(cls, snapshot, total):
            out = torch.Tensor._make_wrapper_subclass(
                cls, snapshot.shape, strides=snapshot.stride(), dtype=torch.float32, device=snapshot.device)
            out._snapshot = snapshot
            out._msar_materialized = False
            out._msar_sum = total
            return out

        def _replace_storage(self, value):
            self._snapshot = value
            self._msar_materialized = True
            self._msar_sum = None
            self.__dict__.pop("_cast_kind", None)

        def _materialize_impl(self):
            if not self._msar_materialized:
                # Any later write through the storage or an alias can
                # invalidate the total, even without a version bump.
                self._replace_storage(self._snapshot.float())
            return self._snapshot

    class _QueryValues(torch.Tensor):
        __torch_function__ = torch._C._disabled_torch_function_impl

        def register_hook(self, hook):
            # A no_grad in-place update invalidates the view's grad_fn.
            # Refresh it before PyTorch attaches the hook dictionary.
            _ = self.grad_fn
            return super().register_hook(hook)

        def float(self, *, memory_format=torch.preserve_format):
            if (memory_format is torch.preserve_format and self.is_contiguous()
                    and self.dtype == torch.bfloat16 and self.is_cuda and not self.is_neg()
                    and self.device.index == torch.cuda.current_device() and self.numel() >= 65536
                    and self.requires_grad and torch.is_grad_enabled() and not torch.compiler.is_compiling()):
                if type(self) is _GatedQueries and self._msar_sum is not None:
                    self._shared = True
                    return _WidenQueries.apply(self, (self._product, self._msar_sum))
                return _WidenQueries.apply(self.as_subclass(torch.Tensor), None)
            return super().float(memory_format=memory_format)

    class _GatedQueries(_DeferredQueries, _QueryValues):
        """Keep one private BF16 product for the gate and its FP32 casts."""

        @staticmethod
        def __new__(cls, product, total):
            out = torch.Tensor._make_wrapper_subclass(
                cls, product.shape, strides=product.stride(), dtype=product.dtype, device=product.device)
            out._product = product
            out._msar_sum = total
            out._shared = False
            return out

        def _replace_storage(self, value):
            self._product = value
            self._msar_sum = None
            self._shared = False

        def _materialize_impl(self):
            # Casts hold an immutable snapshot. Split storage before a
            # BF16 alias can escape, even if it bypasses version tracking.
            if self._msar_sum is not None:
                self._replace_storage(self._product.clone() if self._shared else self._product)
            return self._product

    class _QueryGradBatch(_DeferredQueries, torch.Tensor):
        """Keep one BF16 element for each distinct broadcast gradient.

        The joint read kernels can take disjoint rows directly. A hook or
        another consumer gets a fresh contiguous stack on first access.
        """

        __torch_function__ = torch._C._disabled_torch_function_impl

        @staticmethod
        def __new__(cls, first, grads):
            out = torch.Tensor._make_wrapper_subclass(
                cls, (len(grads), *first.shape), dtype=first.dtype, device=first.device)
            # Four bits per query encode zero (dense) or a one-based
            # representative row. Completed reads have at most eight queries.
            reps = {}
            rows = []
            repeats = 0
            for i, g in enumerate(grads):
                if g is None or not any(g.stride()):
                    key = None if g is None else (g.data_ptr(), g.is_neg())
                    rep = reps.setdefault(key, i)
                    repeats |= (rep + 1) << (4 * i)
                    if rep != i:
                        row = rows[rep]
                    elif g is None:
                        row = first.new_zeros(())
                    else:
                        row = g.as_strided((), ()).clone()
                elif (getattr(g._base, "_msar_grad_batch", False)
                      and g.is_contiguous() and not g.is_neg()):
                    # A merge or depth backward has already supplied a
                    # fresh, contiguous gradient row on this graph.
                    row = g
                else:
                    row = g.clone(memory_format=torch.contiguous_format)
                rows.append(row)
            out._msar_rows = (repeats, tuple(rows))
            return out

        def _materialize_impl(self):
            if self._msar_rows is not None:
                _, rows = self._msar_rows
                self._replace_storage(torch.stack([g.expand(self.shape[1:]) for g in rows]))
            return self._batch

        def _replace_storage(self, value):
            self._batch = value
            self._msar_rows = None

    class _SplitQueries(torch.autograd.Function):
        @staticmethod
        def forward(ctx, values):
            ctx.set_materialize_grads(False)
            return values.unbind(0)

        @staticmethod
        def backward(ctx, *grads):
            first = next((g for g in grads if g is not None), None)
            if first is None:
                return None
            # Bulk copies of whole, contiguous query rows avoid a general
            # cat kernel. Don't allocate temporary zeros for unread queries.
            if torch.is_grad_enabled():
                return torch.stack([g if g is not None else torch.zeros_like(first) for g in grads])
            # Reuse the buffer only when every gradient is its exact slice.
            # Hooks, repeated indices and partial batches can break this layout.
            base = first._base
            if (getattr(base, "_msar_grad_batch", False) and base.is_contiguous()
                    and base.shape == (len(grads), *first.shape)
                    and all(g is not None and g._base is base and g.is_contiguous() and not g.is_neg()
                            and g.storage_offset() == base.storage_offset() + i * first.numel()
                            for i, g in enumerate(grads))):
                return base
            if (first.is_cuda and first.numel() >= 65536 and not torch.is_inference_mode_enabled()
                    and first.device.index == torch.cuda.current_device()
                    and all(g is None or (type(g) is torch.Tensor and g.layout == torch.strided
                                          and g.device == first.device and g.dtype == first.dtype)
                            for g in grads)
                    and any(g is None or not any(g.stride()) for g in grads)):
                return _QueryGradBatch(first, grads)
            out = first.new_empty((len(grads), *first.shape))
            for dst, src in zip(out.unbind(0), grads):
                if src is None:
                    dst.zero_()
                else:
                    dst.copy_(src)
            return out

    class _QueryRange(torch.autograd.Function):
        """Stack selected query views without copying their shared storage."""

        @staticmethod
        def forward(ctx, data, *views):
            return data

        @staticmethod
        def backward(ctx, grad):
            return None, *grad.unbind(0)

    class _QueryBatch(_QueryValues):
        """Share the gradient stack across query indices and slices.

        Each select backward otherwise zeroes a [Q,B,T,4,D] tensor and
        autograd adds all Q copies. One unbind joins the per-query gradients
        once, even if the caller consumes the views at different times.
        """

        @property
        def data(self):
            return torch.Tensor.data.__get__(self)

        @data.setter
        def data(self, value):
            if isinstance(value, _DeferredQueries):
                value = value._materialize()
            torch.Tensor.data.__set__(self, value)
            # Rebinding storage via .data leaves the version counter intact.
            # Existing views retain their storage, new indices must unbind
            # the replacement and reserve their own gradient slots.
            self._view_version = None
            self._query_views = self._slots = None

        def __getitem__(self, index):
            if type(index) in (int, slice) and self.requires_grad and torch.is_grad_enabled():
                if getattr(self, "_view_version", None) != self._version:
                    self._slots = _QueryGradSlots(len(self))
                    self._query_views = _SplitQueries.apply(self)
                    self._view_version = self._version
                views = self._query_views[index]
                if type(index) is int:
                    # Give repeated indices distinct views for gradient hooks.
                    view = views.view_as(views)
                    view._msar_slot = (self._slots, index % len(self._query_views))
                    return view
                if views:
                    # Split the slice gradient into the very same unbind node.
                    # Only the storage alias is detached, all views carry grad.
                    # A slice may return a scalar broadcast. Reserve batch
                    # storage only for direct merge and depth consumers.
                    return _QueryRange.apply(self.detach()[index], *views).as_subclass(_QueryValues)
            return super().__getitem__(index)

    class _ValueStorage:
        """Keep unexposed query values immutable once an FP32 cast shares them."""

        def __init__(self, data):
            self.data = data
            self.exposed = False
            self.shared = False

        def expose(self):
            if not self.exposed:
                if self.shared:
                    self.data = self.data.clone()
                self.exposed = True

    class _ValueView(_DeferredQueries):
        # All aliases resolve against the same allocation. Ordinary operations
        # and storage access invalidate sharing *before* returning a pointer.
        @staticmethod
        def __new__(cls, storage, view):
            out = torch.Tensor._make_wrapper_subclass(
                cls, view.shape, strides=view.stride(), storage_offset=view.storage_offset(),
                dtype=view.dtype, device=view.device)
            out._msar_values = storage
            if storage is None:
                out._dense = view
            return out

        def _replace_storage(self, value):
            self._msar_values = None
            self._dense = value
            self._view_version = None

        def _read(self):
            if self._msar_values is None:
                return self._dense
            return self._msar_values.data.as_strided(self.shape, self.stride(), self.storage_offset())

        def _materialize_impl(self):
            if self._msar_values is not None:
                self._msar_values.expose()
                # Keep the actual view: set_ can rebind this tensor alone.
                # Existing siblings retain their original backing storage.
                self._dense = self._read()
                self._msar_values = None
            return self._dense

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            # Preserve the aliases used by query indexing. Inputs to other
            # operators must be treated as potentially writable from now on.
            if (func in (torch.ops.aten.unbind.int, torch.ops.aten.view.default,
                         torch.ops.aten.detach.default, torch.ops.aten.slice.Tensor)
                    and not torch.is_inference_mode_enabled()):
                value = args[0]
                result = func(value._read(), *args[1:], **(kwargs or {}))
                if func is torch.ops.aten.unbind.int:
                    return tuple(_ValueRow(value._msar_values, item) for item in result)
                return _ValueRow(value._msar_values, result)
            return super().__torch_dispatch__(func, types, args, kwargs)

        def float(self, *, memory_format=torch.preserve_format):
            if (self._msar_values is not None and not self._msar_values.exposed
                    and memory_format is torch.preserve_format
                    and self.is_contiguous() and self.is_cuda and self.dtype == torch.bfloat16
                    and self.requires_grad and torch.is_grad_enabled() and not torch.compiler.is_compiling()
                    and self.device.index == torch.cuda.current_device() and _full_reduction(self)):
                self._msar_values.shared = True
                with torch.no_grad():
                    cached = _widen_and_sum(self._read(), share=True)
                return _WidenQueries.apply(self, cached)
            return super().float(memory_format=memory_format)

    class _ValueRow(_ValueView, _QueryValues):
        pass

    class _SelectValues(torch.autograd.Function):
        @staticmethod
        def forward(ctx, slots, data, *rows):
            # The selected edges own the shared views, never their base.
            ctx.slots = slots
            return data

        @staticmethod
        def backward(ctx, grad):
            if len(ctx.needs_input_grad) == 2:
                return None, grad
            return None, None, *grad.unbind(0)

    class _ValueBatch(_ValueView, _QueryValues):
        def __getitem__(self, index):
            if type(index) in (int, slice) and self.requires_grad and torch.is_grad_enabled():
                # A wrapper view holds its base alive even when the native
                # tensor would only keep its storage. Cache the group weakly.
                slots = self._group() if getattr(self, "_view_version", None) == self._version else None
                if slots is None:
                    slots = _QueryGradSlots(len(self))
                    slots.views = _SplitQueries.apply(self)
                    self._group = weakref.ref(slots)
                    self._view_version = self._version
                selected = slots.views[index]
                if type(index) is int:
                    result = _SelectValues.apply(slots, selected)
                    result._msar_slot = slots, index % len(self)
                    return result
                if selected:
                    return _SelectValues.apply(slots, self.detach()[index], *selected)
            return super().__getitem__(index)

    class _PrivateValues(torch.autograd.Function):
        @staticmethod
        def forward(ctx, values):
            data = values.detach()
            return _ValueBatch(_ValueStorage(data), data)

        @staticmethod
        def backward(ctx, grad):
            return grad

    class _MergedValues(_QueryValues):
        """Keep the vectorized cast available after one gate or residual add.

        For full, contiguous BF16 gates, prepare both representations.
        Broadcasting and mixed dtypes keep the ordinary PyTorch operation.
        """

        @staticmethod
        def _wrap(out):
            if (type(out) is torch.Tensor and out.dtype == torch.bfloat16
                    and out.requires_grad and out.is_contiguous() and not torch.compiler.is_compiling()):
                return out.as_subclass(_QueryValues)
            return out

        def __mul__(self, other):
            if (type(other) is torch.Tensor and self.requires_grad and torch.is_grad_enabled()
                    and not torch.compiler.is_compiling() and self.is_cuda
                    and self.dtype == other.dtype == torch.bfloat16 and self.device == other.device
                    and self.shape == other.shape and self.is_contiguous() and other.is_contiguous()
                    and not self.is_neg() and not other.is_neg()
                    and self.device.index == torch.cuda.current_device() and _full_reduction(self)):
                return _GateQueries.apply(self.as_subclass(torch.Tensor), other)
            return self._wrap(super().__mul__(other))

        def __add__(self, other):
            return self._wrap(super().__add__(other))

        __rmul__ = __mul__
        __radd__ = __add__


def _plain_streams(x: torch.Tensor) -> torch.Tensor:
    """Unwrap MSAR query tensor subclasses while preserving gradient slot edges."""
    if not HAS_TRITON:
        return x
    if type(x) is _ValueRow:
        dense = x.as_subclass(torch.Tensor)
        dense._msar_slot = getattr(x, "_msar_slot", None)
        return dense
    if type(x) in (_MergedValues, _QueryValues, _GatedQueries):
        return x.as_subclass(torch.Tensor)
    return x


def _prepare_merge_retrieved(retrieved: torch.Tensor) -> torch.Tensor:
    """Unwrap query subclasses except 4D `_ValueRow` (`D <= 4096`) consumed directly by row merge."""
    if not HAS_TRITON:
        return retrieved
    if type(retrieved) is not _ValueRow or retrieved.ndim != 4 or retrieved.size(-1) > 4096:
        return _plain_streams(retrieved)
    return retrieved


def _wrap_merged_values(out: torch.Tensor) -> torch.Tensor:
    """Attach `_MergedValues` dispatch for fused gate/cast widening on eligible BF16 outputs."""
    if (
        HAS_TRITON
        and type(out) is torch.Tensor
        and out.is_cuda
        and out.dtype == torch.bfloat16
        and out.requires_grad
        and out.numel() >= 65536
        and not torch.compiler.is_compiling()
    ):
        view = out.as_subclass(_MergedValues)
        view._msar_residual = out.__dict__.pop("_msar_residual", None)
        return view
    return out


def _wrap_completed_values(
    values: torch.Tensor,
    lse: torch.Tensor,
    num_sources: int,
) -> torch.Tensor:
    """Attach shared unbind gradient slots (`_PrivateValues` or `_QueryBatch`) to multi-query reads."""
    if HAS_TRITON and values.requires_grad and values.size(0) > 1 and not torch.compiler.is_compiling():
        blocks = values.numel() // (512 * 256)
        if (
            num_sources > 1
            and "_msar_prefix" not in lse.grad_fn.metadata
            and type(values) is torch.Tensor
            and values.is_contiguous()
            and blocks >= 4 * torch.cuda.get_device_properties(values.device).multi_processor_count
        ):
            return _PrivateValues.apply(values)
        return values.as_subclass(_QueryBatch)
    return values

"""Multi-Query Block AttnRes & Channel-Grouped Depth Attention.

Supports:
- `num_queries` (`Q = 1, 3, 4`, or arbitrary): shares ONE historical block load and RMSNorm
  across all queries in forward and merges gradients from all queries in backward.
- `num_groups` (`G >= 1`): `G = 1` gives full-width depth attention (Block AttnRes);
  `G > 1` partitions channels into `G` independent heads/groups (MHAR / M3Former).
- `normalize_values: bool`:
  - `False`: RMS-normalized keys for depth logits, raw values in the weighted sum.
  - `True`: RMS-normalized keys for depth logits AND RMS-normalized values in the weighted sum.
"""

from __future__ import annotations

import threading
import weakref
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch.utils.weak import TensorWeakRef

from flash_residuals.ops.attnres._mq_cuda import (
    _expand_grouped,
    _restore_grouped_weights,
    _try_grouped_backward,
    _try_grouped_forward,
    _try_norm_backward,
    _try_warp_forward,
)
from flash_residuals.ops.common._launch import current_raw_stream
from flash_residuals.utils.precision import HAS_TRITON, is_cuda_bf16

if HAS_TRITON:
    import triton

    from flash_residuals.ops.attnres._mq_triton import (
        _expand_factors,
        _grouped_bwd,
        _grouped_fwd,
        _grouped_shared_bwd,
        _mq_attnres_bwd_pass1_kernel,
        _mq_attnres_dq_kernel,
        _mq_attnres_dsrc_kernel,
        _mq_attnres_full_fwd_kernel,
        _mq_attnres_logits_fwd_kernel,
        _mq_attnres_mix_fwd_kernel,
        _mq_dlogits_kernel,
        _mq_norm_bwd,
        _source_args,
        _sum_source_grads,
    )


def _normalize_queries(queries: torch.Tensor, width: int, num_groups: int) -> tuple[torch.Tensor, bool]:
    """Normalize queries to `[Q, G, D_g]` and return `(q_3d, squeezed_q1)`."""
    if num_groups < 1 or width % num_groups != 0:
        raise ValueError(f"width {width} must be divisible by num_groups {num_groups}")
    d_g = width // num_groups
    if queries.ndim == 1:
        if num_groups != 1 or queries.shape[0] != width:
            raise ValueError(
                f"1D query shape {tuple(queries.shape)} incompatible with width={width}, num_groups={num_groups}"
            )
        return queries.view(1, 1, width), True
    if queries.ndim == 2:
        if num_groups == 1 and queries.shape[1] == width:
            return queries.view(queries.shape[0], 1, width), False
        if queries.shape == (num_groups, d_g):
            return queries.view(1, num_groups, d_g), True
        if queries.shape[1] == width:
            return queries.view(queries.shape[0], num_groups, d_g), False
        raise ValueError(
            f"2D query shape {tuple(queries.shape)} incompatible with width={width}, num_groups={num_groups}"
        )
    if queries.ndim == 3 and queries.shape[1:] == (num_groups, d_g):
        return queries, False
    raise ValueError(f"invalid query shape {tuple(queries.shape)} for width={width}, num_groups={num_groups}")


def multi_query_depth_attention_ref(
    queries: torch.Tensor,
    sources: Sequence[torch.Tensor],
    *,
    num_groups: int = 1,
    normalize_values: bool = False,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Pure-PyTorch reference for multi-query, channel-grouped depth attention.

    Returns `[Q, B, T, D]` if `queries` has an explicit query dimension, or `[B, T, D]` for a single 1D query.
    """
    if len(sources) == 0:
        raise ValueError("sources must be non-empty")
    b, t, d = sources[0].shape
    q_3d, squeezed = _normalize_queries(queries, d, num_groups)
    q_cnt, g_cnt, d_g = q_3d.shape

    v_stack = torch.stack([s.view(b, t, g_cnt, d_g) for s in sources], dim=0)  # [S, B, T, G, D_g]
    v_f32 = v_stack.float()
    rstd = torch.rsqrt(v_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    k_stack = (v_f32 * rstd).to(sources[0].dtype)  # [S, B, T, G, D_g]

    logits = torch.einsum("qgd,sbtgd->sbtqg", q_3d.float(), k_stack.float())
    weights = F.softmax(logits, dim=0)  # [S, B, T, Q, G]
    vals = k_stack if normalize_values else v_stack
    out = torch.einsum("sbtqg,sbtgd->qbtgd", weights.to(vals.dtype), vals).reshape(q_cnt, b, t, d)
    return out[0] if squeezed else out


def can_use_multi_query_attnres_triton(
    queries: torch.Tensor,
    sources: Sequence[torch.Tensor],
    *,
    num_groups: int = 1,
) -> bool:
    """Return True when `queries` and `sources` satisfy the fused CUDA/Triton preconditions."""
    if not (HAS_TRITON and len(sources) >= 1 and is_cuda_bf16(sources[0]) and sources[0].ndim == 3):
        return False
    b, t, d = sources[0].shape
    m = b * t
    if num_groups < 1 or d % num_groups != 0 or m == 0:
        return False
    d_g = d // num_groups
    if d_g < 16 or d_g % 4 != 0 or d_g > 4096:
        return False
    try:
        q_3d, _ = _normalize_queries(queries, d, num_groups)
    except ValueError:
        return False
    q_cnt = q_3d.shape[0]
    if q_cnt < 1 or q_cnt > 8:
        return False
    dev = sources[0].device
    if dev.index != torch.cuda.current_device():
        return False
    if queries.device != dev or queries.dtype not in (torch.float32, torch.bfloat16):
        return False
    return all(is_cuda_bf16(s) and s.device == dev and s.shape == (b, t, d) for s in sources)


# ---------------------------------------------------------------------------
# Cross-read autograd reduction state & private history edges
# ---------------------------------------------------------------------------

_graph_task = getattr(torch._C, "_current_graph_task_id", lambda: -1)

# Each private read has one BF16 upstream edge and optional FP32 factor
# edges. Keep each factor shape exact, including during anomaly detection.
_GROUP_WIDTHS = (192, 128, 256)


class _ReadReduction:
    """Communication between private identity edges, without owning tensors."""

    def __init__(self):
        self.count = 0
        self.edge_count = 0
        self.last = None
        self.parent = None
        # An aborted task must not retain its slots or gradient tensors.
        self.consumed = weakref.WeakValueDictionary()
        self.pending = None
        self.previous_norm = -1
        self.previous_groups = None
        self.grouped_pending = None


def _previous_grad(read):
    # The engine owns each returned gradient until the identity node runs.
    # Only borrow a completed prefix for the immediately preceding slot of
    # the same graph task. A missing, pruned or concurrent read can always
    # fall back to the normal identity reduction.
    if read is None or torch.is_grad_enabled():
        return ()
    reduction, slot = read
    last = reduction.last
    if last is None or last[:2] != (_graph_task(), slot + 1):
        return ()
    prev = tuple(ref() for ref in last[2])
    return prev if all(g is not None for g in prev) else ()


def _upstream_edge(grad):
    # Forward the read-only upstream tensor to private edges. A
    # distinct handle keeps the version guard private to this graph task.
    dy = grad[0].detach().contiguous()
    if dy.is_inference():
        # Inference tensors have no version counter. Keep a snapshot.
        return dy.clone()
    dy._mq_version = dy._version
    return dy


def _check_upstream(dy):
    version = getattr(dy, "_mq_version", None)
    if version is not None and dy._version != version:
        raise RuntimeError("An upstream attention gradient was modified in-place during backward")


def _norm_inputs(read, srcs):
    if read is None or torch.is_grad_enabled():
        return (), ()
    reduction, slot = read
    pending = reduction.pending
    if pending is not None and pending[:2] == (_graph_task(), slot + 1):
        prefix = _previous_grad((reduction, slot + 1))
        if prefix or slot + 2 == reduction.count:
            factors = tuple(ref() for ref in pending[2])
            if all(x is not None for x in factors) and pending[3] == tuple(x.data_ptr() for x in srcs):
                _check_upstream(factors[0])
                return prefix, factors
    return _previous_grad(read), ()


def _block_inputs(blocks, srcs):
    # An evolving history has one private reduction per source. The
    # previous read may have the same prefix and a different final block.
    first, slot = blocks[0]
    pending = first.pending
    if pending is not None and not torch.is_grad_enabled() and pending[:2] == (_graph_task(), slot + 1):
        refs, slots = pending[2:]
        n = len(slots)
        if len(blocks) in (n, n + 1) and all(
            r is ref() and i + 1 == k and x.data_ptr() == ptr
            for (r, i), x, (ref, k, ptr) in zip(blocks, srcs, slots)
        ):
            factors = tuple(ref() for ref in refs)
            if all(x is not None for x in factors):
                _check_upstream(factors[0])
                prior = tuple(_previous_grad((r, i + 1)) for r, i in blocks[:n])
                if all(prior):
                    return tuple(g[0] for g in prior), factors
                if all(i + 2 == r.count for r, i in blocks[:n]):
                    return (), factors
    grads = []
    for read in blocks:
        prev = _previous_grad(read)
        if not prev:
            break
        grads.append(prev[0])
    return (tuple(grads) if len(grads) >= len(blocks) - 1 else ()), ()


def _grouped_inputs(read, src):
    if read is None or torch.is_grad_enabled():
        return ()
    reduction, slot = read
    pending = reduction.grouped_pending
    if (
        pending is None
        or slot + 2 != reduction.count
        or pending[:2] != (_graph_task(), slot + 1)
        or pending[3] != tuple(x.data_ptr() for x in src)
    ):
        return ()
    factors = tuple(ref() for ref in pending[2])
    if all(x is not None for x in factors):
        _check_upstream(factors[0])
        return factors
    return ()


def _publish_grad(read, grads, prefix, merged: bool = False) -> None:
    if read is None or torch.is_grad_enabled():
        return
    reduction, slot = read
    task = _graph_task()
    if task < 0:
        return
    if merged:
        reduction.consumed[task, slot + 1] = grads[0]
    if prefix:
        reduction.consumed[task, slot + 1 + int(merged)] = prefix[0]
    # Only start from the newest edge to preserve right-to-left rounding.
    if slot and (prefix or slot + int(merged) == reduction.count - 1):
        reduction.last = (task, slot, tuple(TensorWeakRef(x) for x in grads))


def _reduce_reads(rows, n: int):
    if len(rows) <= 1:
        return rows[0] if rows else (None,) * n
    if (
        len(rows) == 2
        or torch.is_grad_enabled()
        or not all(x is not None and x.is_contiguous() for row in rows for x in row)
    ):
        outputs = []
        for column in zip(*rows):
            gs = [g for g in column if g is not None]
            outputs.append(sum(gs[1:], gs[0]) if gs else None)
        return tuple(outputs)
    out = tuple(torch.empty_like(x) for x in rows[0])
    _sum_source_grads[(out[0].numel() // 1024, n)](rows, out, n, len(rows), 1024, num_warps=4)
    return out


class _HistoryReads(torch.autograd.Function):
    """Identity views for multiple uses of one history, with a fused adjoint."""

    @staticmethod
    def forward(ctx, readers, reduction, *src):
        ctx.reduction = reduction
        ctx.count = len(src)
        ctx.readers = readers
        ctx.set_materialize_grads(False)
        views = tuple(x[...] for _ in range(readers + 1) for x in src)
        # Evolving histories have one source per node. They never
        # carry grouped adjoints, so only reserve their normalized pair.
        b, t, d = src[0].shape
        scalar = src[0].new_empty((), dtype=torch.float32)
        rows = b * t * len(src)
        sizes = [d + 3 * rows]
        if len(src) <= 8 and len(src) % 2 == 0:
            sizes.extend(8 * d + 11 * rows * (d // width) for width in _GROUP_WIDTHS)
        ctx.edge_count = reduction.edge_count = 1 + len(sizes)
        edges = tuple(
            x
            for _ in range(readers)
            for x in (src[0][...], *(scalar.expand(size) for size in sizes))
        )
        return (*views, *edges)

    @staticmethod
    def backward(ctx, *grads):
        n = ctx.count
        reduction = ctx.reduction
        task = _graph_task() if reduction is not None else None
        live = []
        cut = (ctx.readers + 1) * n
        for slot in range(ctx.readers, -1, -1):
            key = (task, slot)
            edge = cut + ctx.edge_count * slot
            k = slot * n
            if reduction.consumed.pop(key, None) is not None:
                continue
            if edge < len(grads) and grads[edge] is not None:
                dy, factors = grads[edge : edge + 2]
                _check_upstream(dy)
                sources = grads[k : k + n]
                if factors is None:
                    for i, width in enumerate(_GROUP_WIDTHS):
                        packed = grads[edge + 2 + i]
                        if packed is not None:
                            live.append(_expand_grouped(sources, dy, packed, dy.size(-1) // width))
                            break
                    continue
                out = tuple(torch.empty_like(x) for x in sources)
                b, t, d = dy.shape
                _expand_factors[(b * t, d // 256)](sources, dy, factors, out, n, d, 256, num_warps=2)
                live.append(out)
            elif any(x is not None for x in grads[k : k + n]):
                live.append(grads[k : k + n])
        result = _reduce_reads(tuple(live), n)
        if reduction.parent is not None and result[0] is not None:
            _publish_grad(reduction.parent, result, ())
        return (None, None, *result)


class _ReadGroup:
    """Private autograd view group tracking adjacent reads of shared source tensors."""

    def __init__(self, sources, stream: int, readers: int, parent=None, *, fixed: bool = False):
        self.src = tuple(sources)
        self.stream = stream
        self.versions = tuple(x._version for x in sources)
        n = len(sources)
        # The final edge carries all later reads into the accumulation
        # first, preserving the reverse order of the BF16 additions.
        self.fixed = fixed
        self.reduction = _ReadReduction()
        views = _HistoryReads.apply(readers, self.reduction, *(sources if parent is None else parent))
        cut = (readers + 1) * n
        views, self.edges = views[:cut], views[cut:]
        self.available = [views[i : i + n] for i in range(0, len(views), n)]

    def matches(self, sources, stream: int) -> bool:
        return (
            self.stream == stream
            and len(self.src) == len(sources)
            and all(
                x is y
                and x._version == v
                and x.shape == view.shape
                and x.data_ptr() == view.data_ptr()
                for x, y, v, view in zip(sources, self.src, self.versions, self.available[-1])
            )
        )

    def take(self):
        views = self.available.pop(0)
        # Hold unused branches only while an active read saves this
        # private view. No tensor is owned by the thread-local index.
        views[0]._pending_reads = self
        slot = (self.reduction, self.reduction.count)
        if self.fixed:
            views[0]._mq_read_slot = slot
        else:
            views[0]._mq_block_slot = slot
        self.reduction.count += 1
        return views


_reads = threading.local()


def _history_views(sources, pair_start: bool = False):
    """Give adjacent reads of unchanged history distinct autograd edges."""
    if (
        not torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or sources[0].numel() < 2**20
        or sources[0].numel() % 1024
        or len(sources) > 16
        or sources[0].numel() * len(sources) > 2**28
        or not all(x.requires_grad and x.is_contiguous() and not x.is_inference() for x in sources)
    ):
        return sources
    stream = current_raw_stream(sources[0].device)
    if all(x.is_leaf for x in sources):
        if len({id(x) for x in sources}) != len(sources):
            return sources
        # Fixed input histories can reduce all sources in one launch.
        ref = getattr(_reads, "last", None)
        group = ref() if ref is not None else None
        if group is None or not group.matches(sources, stream):
            group = _ReadGroup(sources, stream, 4, fixed=True)
            _reads.last = weakref.ref(group)
        elif len(group.available) == 1:
            group.reduction.count += 1
            group = _ReadGroup(sources, stream, 4, group.available.pop(), fixed=True)
            _reads.last = weakref.ref(group)
        return group.take()

    # Completed blocks are reused across sublayers as the partial block
    # changes. Track them independently so a new partial never waits for
    # a later gradient of an older block. Bound the pending gradient bytes.
    groups = getattr(_reads, "blocks", None)
    if groups is None:
        _reads.blocks = groups = weakref.WeakValueDictionary()
    readers = min(8, (1 << 30) // (len(sources) * sources[0].numel()))
    # Reverse the slots within a read so duplicate arguments accumulate
    # in input order during the reverse traversal.
    views = []
    for x in reversed(sources):
        group = groups.get(id(x))
        if group is None or not group.matches((x,), stream):
            groups[id(x)] = group = _ReadGroup((x,), stream, readers)
        elif len(group.available) == 1 or (pair_start and len(group.available) == 2):
            # Reserve adjacent slots for a multi-query read and a possible
            # single-query read of the same completed blocks.
            # The continuation reduces first. Its result can then be used
            # just like the gradient from the newest read of the old group.
            older = group.reduction
            groups[id(x)] = group = _ReadGroup((x,), stream, readers, group.available.pop(0))
            group.reduction.parent = (older, older.count)
            older.count += 1
        views.append(group.take()[0])
    views.reverse()
    return views


# ---------------------------------------------------------------------------
# Autograd functions & public dispatch
# ---------------------------------------------------------------------------


def _deterministic_backward(ctx):
    # Backward can run outside the mode in effect when the graph was recorded.
    return ctx.deterministic or torch.are_deterministic_algorithms_enabled()


class FastMultiQueryDepthAttention(torch.autograd.Function):
    """Fused multi-query, channel-grouped Block AttnRes without materializing normalized keys."""

    @staticmethod
    def forward(ctx, queries_3d, num_groups: int, normalize_values: bool, eps: float, *sources):
        q_c = queries_3d.float().contiguous()
        srcs = tuple(s if s.is_contiguous() else s.contiguous() for s in sources)
        s_cnt = len(srcs)
        b, t, d = srcs[0].shape
        m = b * t
        q_cnt, g_cnt, d_g = q_c.shape

        rstd = torch.empty((s_cnt, m, g_cnt), device=srcs[0].device, dtype=torch.float32)
        out = torch.empty((q_cnt, b, t, d), device=srcs[0].device, dtype=torch.bfloat16)
        saved_logits = None
        # Bound register pressure for the unrolled row and keep offsets in int32.
        if g_cnt == 1 and q_cnt <= 3 and s_cnt <= 10 and d <= 2048 and m * q_cnt * d < 2**31:
            weights = torch.empty((s_cnt, m, q_cnt, g_cnt), device=srcs[0].device, dtype=torch.float32)
            launched = False
            if normalize_values:
                launched, saved_logits = _try_warp_forward(srcs, q_c, weights, rstd, out, m, eps)
            if not launched:
                # Use wide channel tiles for short multi-query reads. For larger
                # live sets distribute the working set over twice as many lanes.
                tile = 512 if q_cnt > 1 and s_cnt * d <= 8192 else 256
                _mq_attnres_full_fwd_kernel[(m,)](
                    srcs,
                    q_c,
                    weights,
                    rstd,
                    out,
                    m,
                    float(eps),
                    S=s_cnt,
                    Q=q_cnt,
                    D=d,
                    BD=min(tile, triton.next_power_of_2(d)),
                    NORM_VAL=normalize_values,
                    num_warps=4 if tile == 256 and d >= 1024 else 2,
                )
        else:
            # Match backward's direct pointers so short histories also
            # avoid a pinned host allocation during CUDA graph capture.
            src_ptrs = _source_args(srcs)
            logits = torch.empty((s_cnt, m, q_cnt, g_cnt), device=srcs[0].device, dtype=torch.float32)

            rows = 4
            bd = 256 if d_g >= 256 else (128 if d_g >= 128 else triton.next_power_of_2(d_g))
            _mq_attnres_logits_fwd_kernel[(triton.cdiv(m, rows) * g_cnt, s_cnt)](
                src_ptrs,
                q_c,
                logits,
                rstd,
                m,
                float(eps),
                S=s_cnt,
                Q=q_cnt,
                G=g_cnt,
                DG=d_g,
                ROWS=rows,
                BD=bd,
                num_warps=4,
            )

            weights = F.softmax(logits, dim=0)  # [S, M, Q, G] in FP32
            tiles_per_g = triton.cdiv(d_g, bd)
            _mq_attnres_mix_fwd_kernel[(triton.cdiv(m, rows), g_cnt * tiles_per_g)](
                src_ptrs,
                weights,
                rstd,
                out,
                m,
                S=s_cnt,
                Q=q_cnt,
                G=g_cnt,
                DG=d_g,
                NORM_VAL=normalize_values,
                ROWS=rows,
                BD=bd,
                num_warps=4,
            )

        ctx.read = getattr(srcs[0], "_mq_read_slot", None)
        ctx.blocks = ()
        if saved_logits is not None and hasattr(srcs[0], "_mq_block_slot"):
            ctx.blocks = tuple(x._mq_block_slot for x in srcs)
        ctx.num_groups = g_cnt
        ctx.normalize_values = normalize_values
        ctx.deterministic = torch.are_deterministic_algorithms_enabled()
        ctx.q_dtype = queries_3d.dtype
        ctx.save_for_backward(q_c, weights, rstd, saved_logits, *srcs)
        return out

    @staticmethod
    def backward(ctx, g_out):
        return FastMultiQueryDepthAttention._backward(ctx, g_out, *ctx.saved_tensors)

    @staticmethod
    def _backward(ctx, g_out, q_c, weights, rstd, saved_logits, *srcs):
        s_cnt = len(srcs)
        b, t, d = srcs[0].shape
        m = b * t
        q_cnt, g_cnt, d_g = q_c.shape
        # Reducing over queries can give every query the same gradient and dW.
        shared_grad = q_cnt > 1 and g_out.stride(0) == 0
        g_c = (g_out[:1] if shared_grad else g_out).contiguous()

        src_ptrs = _source_args(srcs)
        if g_cnt == 1 and q_cnt <= 3 and s_cnt <= 10 and d <= 2048:
            if ctx.normalize_values and m * q_cnt * d < 2**31:
                d_srcs = tuple(torch.empty_like(s) for s in srcs)
                prefix, factors = (), ()
                if ctx.blocks:
                    prefix, factors = _block_inputs(ctx.blocks, srcs)
                elif saved_logits is not None:
                    prefix, factors = _norm_inputs(ctx.read, srcs)
                d_q = _try_norm_backward(
                    srcs,
                    g_c,
                    q_c,
                    weights,
                    rstd,
                    d_srcs,
                    m,
                    shared_grad,
                    saved_logits,
                    prefix,
                    factors=factors,
                )
                if d_q is not None:
                    if ctx.blocks:
                        merged = factors[1].shape[0] if factors else 0
                        for i, read in enumerate(ctx.blocks):
                            _publish_grad(read, (d_srcs[i],), prefix[i : i + 1], i < merged)
                    else:
                        _publish_grad(ctx.read, d_srcs, prefix, bool(factors))
                    return (d_q.to(ctx.q_dtype), None, None, None, *d_srcs)
                if not _deterministic_backward(ctx):
                    shards = min(m, 64)
                    partials = q_c.new_zeros((shards, q_cnt, 1, d))
                    width = triton.next_power_of_2(d)
                    _mq_norm_bwd[(m,)](
                        src_ptrs,
                        g_c,
                        q_c,
                        weights,
                        rstd,
                        d_srcs,
                        partials,
                        m,
                        s_cnt,
                        q_cnt,
                        d,
                        width,
                        shards,
                        shared_grad,
                        num_warps=max(1, width // 512),
                    )
                    d_q = partials.sum(0)
                    return (d_q.to(ctx.q_dtype), None, None, None, *d_srcs)
                # Fall through to private dQ tiles instead of atomic shard updates.
                del d_srcs

            d_logits = torch.empty_like(weights)
            _mq_dlogits_kernel[(m,)](
                src_ptrs,
                g_c,
                rstd,
                weights,
                d_logits,
                m,
                S=s_cnt,
                Q=q_cnt,
                D=d,
                NORM_VAL=ctx.normalize_values,
                SHARED_GRAD=shared_grad,
                BD=triton.next_power_of_2(d),
                num_warps=1 if q_cnt == 3 else 2,
            )
        else:
            grad_queries = 1 if shared_grad else q_cnt
            dw = weights.new_empty((s_cnt, m, grad_queries, g_cnt))
            rows = 4
            bd = 256 if d_g >= 256 else (128 if d_g >= 128 else triton.next_power_of_2(d_g))
            _mq_attnres_bwd_pass1_kernel[(triton.cdiv(m, rows) * g_cnt, s_cnt)](
                src_ptrs,
                g_c,
                rstd,
                dw,
                m,
                S=s_cnt,
                Q=grad_queries,
                G=g_cnt,
                DG=d_g,
                NORM_VAL=ctx.normalize_values,
                ROWS=rows,
                BD=bd,
                num_warps=4,
            )

            # Softmax backward in FP32 over S
            dot_w_dw = (weights * dw).sum(dim=0, keepdim=True)
            d_logits = (weights * (dw - dot_w_dw)).contiguous()

        d_srcs = tuple(torch.empty_like(s) for s in srcs)
        dsrc_ptrs = _source_args(d_srcs)
        width = triton.next_power_of_2(d_g)
        # Contiguous views can still have a nonzero, misaligned storage offset.
        aligned = d_g >= 256 and d_g % 8 == 0 and all(x.data_ptr() % 32 == 0 for x in (*srcs, *d_srcs))
        _mq_attnres_dsrc_kernel[(m * g_cnt, s_cnt)](
            src_ptrs,
            g_c,
            q_c,
            weights,
            d_logits,
            rstd,
            dsrc_ptrs,
            m,
            S=s_cnt,
            Q=q_cnt,
            G=g_cnt,
            DG=d_g,
            NORM_VAL=ctx.normalize_values,
            SHARED_GRAD=shared_grad,
            BD=width,
            ALIGNED=aligned,
            num_warps=max(1, width // 1024),
        )

        # The reduction axis for dQ is orthogonal to that for RMSNorm. Give
        # each tile a private result to avoid atomics into the same few KB.
        dq_rows = 64
        dq_bd = min(64, width)
        blocks = triton.cdiv(m, dq_rows)
        partials = q_c.new_empty((s_cnt * blocks, q_cnt, g_cnt, d_g))
        tiles = g_cnt * triton.cdiv(d_g, dq_bd)
        _mq_attnres_dq_kernel[(blocks * tiles, s_cnt)](
            src_ptrs,
            rstd,
            d_logits,
            partials,
            m,
            S=s_cnt,
            Q=q_cnt,
            G=g_cnt,
            DG=d_g,
            ROWS=dq_rows,
            BD=dq_bd,
            num_warps=1,
        )
        d_q = partials.sum(dim=0)
        return (d_q.to(ctx.q_dtype), None, None, None, *d_srcs)


class _SingleRead(torch.autograd.Function):
    """Pass a compact single-query adjoint to the private history reduction."""

    @staticmethod
    def forward(ctx, queries, eps, dy_edge, factor_edge, *sources):
        return FastMultiQueryDepthAttention.forward(ctx, queries, 1, True, eps, *sources)

    @staticmethod
    def backward(ctx, grad):
        q, weights, rstd, logits, *srcs = ctx.saved_tensors
        reduction, slot = ctx.read
        task = _graph_task()
        # If there are younger reads, only defer on top of a complete prefix.
        # Other traversal orders keep the usual dense result.
        if (
            logits is not None
            and not torch.is_grad_enabled()
            and task >= 0
            and (slot + 1 == reduction.count or _previous_grad(ctx.read))
        ):
            b, t, d = srcs[0].shape
            m = b * t
            factors = (_upstream_edge(grad), q.new_empty(d + 3 * m * len(srcs)))
            dq = _try_norm_backward(
                srcs,
                factors[0],
                q,
                weights,
                rstd,
                (),
                m,
                False,
                logits,
                (),
                emit=True,
                factors=factors,
            )
            if dq is not None:
                # The engine owns the factors and source references through
                # the private edges. The earlier read can borrow them, but
                # the reduction also works if that read never runs.
                reduction.pending = (
                    task,
                    slot,
                    tuple(TensorWeakRef(x) for x in factors),
                    tuple(x.data_ptr() for x in srcs),
                )
                return (dq.to(ctx.q_dtype), None, *factors, *(x.detach() for x in srcs))
        return FastMultiQueryDepthAttention.backward(ctx, grad)


class _BlockRead(torch.autograd.Function):
    """Defer just the completed blocks. The newest source may feed earlier reads."""

    @staticmethod
    def forward(ctx, queries, eps, *args):
        # One source plus two private edges per completed block, then
        # the changing block with no extra edges.
        ctx.completed = (len(args) - 1) // 3
        return FastMultiQueryDepthAttention.forward(ctx, queries, 1, True, eps, *args[: ctx.completed + 1])

    @staticmethod
    def backward(ctx, grad):
        n = ctx.completed
        q, weights, rstd, logits, *srcs = ctx.saved_tensors
        task = _graph_task()
        if ctx.blocks and not torch.is_grad_enabled() and task >= 0:
            b, t, d = srcs[0].shape
            m = b * t
            dy = _upstream_edge(grad)
            coeff = q.new_empty((n, d + 3 * m))
            tail = torch.empty_like(srcs[-1])
            dq = _try_norm_backward(
                srcs,
                dy,
                q,
                weights,
                rstd,
                (tail,),
                m,
                False,
                logits,
                (),
                emit=n,
                factors=(dy, coeff),
            )
            if dq is not None:
                first, slot = ctx.blocks[0]
                slots = tuple((weakref.ref(r), i, x.data_ptr()) for (r, i), x in zip(ctx.blocks[:n], srcs))
                first.pending = (task, slot, (TensorWeakRef(dy), TensorWeakRef(coeff)), slots)
                _publish_grad(ctx.blocks[-1], (tail,), ())
                # Each edge carries enough data for independent expansion
                # during pruned backwards. All blocks share the guarded dY.
                edges = tuple(x for row in coeff.unbind() for x in (dy, row))
                return (dq.to(ctx.q_dtype), None, *(x.detach() for x in srcs[:n]), tail, *edges)
        dq, _, _, _, *dx = FastMultiQueryDepthAttention.backward(ctx, grad)
        return (dq, None, *dx, *((None,) * (2 * n)))


class _GroupedRawAttention(torch.autograd.Function):
    """Raw values with FP32 inverse RMS and either weights or raw query projections."""

    @staticmethod
    def forward(ctx, queries, eps, *sources):
        q = queries.float().contiguous()
        src = tuple(s.contiguous() for s in sources)
        b, t, d = src[0].shape
        nq, ng, dg = q.shape
        n = b * t * ng
        rstd = q.new_empty((n, len(src)))
        out = src[0].new_empty((nq, b, t, d))
        # The wide read can merge an adjacent narrow gradient. Save the
        # raw FP32 projections for the RMS correction of each read so the
        # merged kernel never needs to reduce across the channel axis.
        ctx.read = getattr(src[0], "_mq_read_slot", None)
        raw_dots = None
        save_dots = (nq == 4 and dg in (256, 384, 512)) or hasattr(ctx, "factor_size")
        if ctx.read is not None and save_dots and len(src) <= 8 and len(src) % 2 == 0 and b * t >= 1024:
            raw_dots = q.new_empty((n, nq, len(src)) if nq == 8 else (n, len(src), nq))
        # A paired Q8 read already saves one raw projection per weight.
        # Replay the CUDA softmax from these projections during backward.
        replay = nq == 8 and raw_dots is not None and len(src) in (6, 8)
        weights = None if replay else q.new_empty((n, nq, len(src)))
        if not _try_grouped_forward(src, q, out, rstd, weights, eps, raw_dots):
            if weights is None:
                weights = q.new_empty((n, nq, len(src)))
            # Keep 16 warps resident on sm_90 for wide, unpadded tiles.
            # Leave room for longer histories when the FP32 vectors alone
            # would occupy more than 120 registers per lane.
            limit_regs = (
                torch.version.cuda
                and nq >= 4
                and 256 <= dg <= 384
                and dg % 128 == 0
                and (nq + len(src)) * dg <= 120 * 32
            )
            _grouped_fwd[(n,)](
                src,
                q,
                out,
                rstd,
                weights,
                raw_dots,
                n,
                float(eps),
                len(src),
                nq,
                ng,
                dg,
                triton.next_power_of_2(dg),
                num_warps=1,
                **({"maxnreg": 128} if limit_regs else {}),
            )
        ctx.deterministic = torch.are_deterministic_algorithms_enabled()
        ctx.normalize_values = False
        ctx.q_dtype = queries.dtype
        ctx.save_for_backward(q, rstd, weights, raw_dots, *src)
        return out

    @staticmethod
    def backward(ctx, grad):
        q, rstd, weights, raw_dots, *src = ctx.saved_tensors
        nq, ng, dg = q.shape
        n = rstd.shape[0]
        if weights is None:
            weights = _restore_grouped_weights(raw_dots, rstd, q, len(src))
        shared = grad.stride(0) == 0
        dy = (grad[0] if shared else grad).contiguous()
        dsrc = tuple(torch.empty_like(s) for s in src)
        tile = dg & -dg
        persistent = shared and n // ng >= 1024 and (dg <= 384 or nq == 4) and dg % 8 == 0
        if persistent:
            sms = torch.cuda.get_device_properties(q.device).multi_processor_count
            prefix = _previous_grad(ctx.read)
            factors = _grouped_inputs(ctx.read, src) if not prefix and nq == 4 else ()
            dq = _try_grouped_backward(
                src,
                q,
                dy,
                rstd,
                weights,
                dsrc,
                sms,
                prefix,
                factors=factors,
                raw_dots=raw_dots,
            )
            if dq is not None:
                _publish_grad(ctx.read, dsrc, prefix, bool(factors))
                return (dq.to(ctx.q_dtype), None, *dsrc)
        # The Triton implementation keeps up to three full power-of-two
        # tiles in registers. Larger groups need the row-wise fallback.
        if persistent and dg <= 384 and tile >= 32 and dg // tile <= 3:
            parallel = nq > 4 and dg <= 192
            shards = max(1, min(512, sms * (12 if parallel else 8) // ng))
            dq = q.new_empty((shards, nq, ng, dg))
            _grouped_shared_bwd[(shards * ng,)](
                tuple(src),
                q,
                dy,
                rstd,
                weights,
                dsrc,
                dq,
                n,
                len(src),
                nq,
                ng,
                dg,
                tile,
                parallel,
                num_warps=1,
            )
        elif _deterministic_backward(ctx):
            # Convert the saved coefficients to source-major layout for the
            # tiled dQ reduction. Keep the exact softmax from the fused forward.
            del dsrc
            inv = rstd.view(-1, ng, len(src)).permute(2, 0, 1).contiguous()
            w = weights.view(-1, ng, nq, len(src)).permute(3, 0, 2, 1).contiguous()
            dq, _, _, _, *dx = FastMultiQueryDepthAttention._backward(ctx, grad, q, w, inv, None, *src)
            return (dq, None, *dx)
        else:
            shards = min(64, n // ng)
            dq = q.new_zeros((shards, nq, ng, dg))
            _grouped_bwd[(n,)](
                tuple(src),
                q,
                dy,
                rstd,
                weights,
                dsrc,
                dq,
                n,
                len(src),
                nq,
                ng,
                dg,
                triton.next_power_of_2(dg),
                shared,
                shards,
                num_warps=2 if dg <= 256 else 4,
            )
        return (dq.sum(0).to(ctx.q_dtype), None, *dsrc)


class _GroupedRead(torch.autograd.Function):
    """Return the newest grouped adjoint through the private history edges."""

    @staticmethod
    def forward(ctx, queries, eps, dy_edge, factor_edge, *sources):
        ctx.factor_size = factor_edge.numel()
        return _GroupedRawAttention.forward(ctx, queries, eps, *sources)

    @staticmethod
    def backward(ctx, grad):
        reduction, slot = ctx.read
        task = _graph_task()
        if slot + 1 == reduction.count and grad.stride(0) == 0 and not torch.is_grad_enabled() and task >= 0:
            q, rstd, weights, raw_dots, *src = ctx.saved_tensors
            factors = (_upstream_edge(grad), q.new_empty(ctx.factor_size))
            sms = torch.cuda.get_device_properties(q.device).multi_processor_count
            dq = _try_grouped_backward(
                src,
                q,
                factors[0],
                rstd,
                weights,
                (),
                sms,
                (),
                emit=True,
                factors=factors,
                raw_dots=raw_dots,
            )
            if dq is not None:
                reduction.grouped_pending = (
                    task,
                    slot,
                    tuple(TensorWeakRef(x) for x in factors),
                    tuple(x.data_ptr() for x in src),
                )
                return (dq.to(ctx.q_dtype), None, *factors, *(x.detach() for x in src))
        dq, _, *dsrc = _GroupedRawAttention.backward(ctx, grad)
        return (dq, None, None, None, *dsrc)


def multi_query_depth_attention(
    queries: torch.Tensor,
    sources: Sequence[torch.Tensor],
    *,
    num_groups: int = 1,
    normalize_values: bool = False,
    eps: float = 1e-6,
    fused: bool | None = None,
) -> torch.Tensor:
    """Multi-query, channel-grouped depth attention (Block AttnRes / MHAR / M3Former)."""
    if len(sources) == 0:
        raise ValueError("sources must be non-empty")
    d = sources[0].shape[-1]
    q_3d, squeezed = _normalize_queries(queries, d, num_groups)
    ok = can_use_multi_query_attnres_triton(queries, sources, num_groups=num_groups)
    read = None
    if (fused is None or fused is True) and ok:
        pair_start = normalize_values and num_groups == 1 and q_3d.shape[0] == 3
        sources = _history_views(sources, pair_start)
        read = getattr(sources[0], "_mq_read_slot", None)
        # Split source and prefix copy groups allow up to ten sources.
        # Three FP32 coefficients per source must fit in one warp.
        if (
            read is not None
            and normalize_values
            and num_groups == 1
            and q_3d.shape[0] in (1, 3)
            and 1024 <= d <= 2048
            and d % 256 == 0
            and sources[0].numel() >= 1024 * d
            and len(sources) <= 10
        ):
            reduction, slot = read
            if slot and q_3d.shape[0] == 1 and reduction.previous_norm == slot - 1:
                edge = reduction.edge_count * slot
                edges = sources[0]._pending_reads.edges[edge : edge + 2]
                out = _SingleRead.apply(q_3d, eps, *edges, *sources)
                return out[0] if squeezed else out
            reduction.previous_norm = slot
        elif (
            normalize_values
            and num_groups == 1
            and len(sources) <= 10
            and hasattr(sources[0], "_mq_block_slot")
            and 1024 <= d <= 2048
            and d % 256 == 0
            and sources[0].numel() >= 1024 * d
            and sources[0].numel() % (4 * d) == 0
        ):
            if q_3d.shape[0] == 3:
                for x in sources:
                    reduction, slot = x._mq_block_slot
                    reduction.previous_norm = slot
            elif q_3d.shape[0] == 1 and len(sources) >= 2:
                slots = [x._mq_block_slot for x in sources]
                if (
                    all(i and r.previous_norm == i - 1 for r, i in slots[:-1])
                    and len({r for r, i in slots}) == len(slots)
                ):
                    edges = tuple(
                        e
                        for x, (_, i) in zip(sources, slots[:-1])
                        for e in x._pending_reads.edges[2 * i : 2 * i + 2]
                    )
                    out = _BlockRead.apply(q_3d, eps, *sources, *edges)
                    return out[0] if squeezed else out
    if (fused is None or fused is True) and ok and num_groups > 1 and not normalize_values:
        # Limit register pressure and keep all indexing within int32.
        if len(sources) <= 8 and q_3d.shape[-1] <= 512 and sources[0].numel() * q_3d.shape[0] < 2**31:
            # Two narrow groups partition a preceding wide one. Emit only
            # when both can use complete channel tiles and coalesced FP32
            # copies. Each of four eight-lane groups owns a source pair.
            if read is not None and len(sources) % 2 == 0 and sources[0].numel() >= 1024 * d:
                reduction, slot = read
                nq, ng, dg = q_3d.shape
                if nq == 4 and dg in (256, 384, 512):
                    reduction.previous_groups = (slot, 2 * ng)
                elif nq == 8 and reduction.previous_groups == (slot - 1, ng):
                    edges = sources[0]._pending_reads.edges
                    edge = reduction.edge_count * slot
                    factors = edges[edge + 2 + _GROUP_WIDTHS.index(dg)]
                    out = _GroupedRead.apply(q_3d, eps, edges[edge], factors, *sources)
                    return out[0] if squeezed else out
            out = _GroupedRawAttention.apply(q_3d, eps, *sources)
            return out[0] if squeezed else out
    if fused is True:
        if not ok:
            raise ValueError("fused multi_query_depth_attention preconditions not met")
        out = FastMultiQueryDepthAttention.apply(q_3d, num_groups, normalize_values, eps, *sources)
        return out[0] if squeezed else out
    if fused is None and ok:
        out = FastMultiQueryDepthAttention.apply(q_3d, num_groups, normalize_values, eps, *sources)
        return out[0] if squeezed else out
    return multi_query_depth_attention_ref(
        queries,
        sources,
        num_groups=num_groups,
        normalize_values=normalize_values,
        eps=eps,
    )


__all__ = [
    "FastMultiQueryDepthAttention",
    "can_use_multi_query_attnres_triton",
    "multi_query_depth_attention",
    "multi_query_depth_attention_ref",
]

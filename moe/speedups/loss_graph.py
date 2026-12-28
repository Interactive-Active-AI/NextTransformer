"""Wide-vocab target log-softmax, final four-stream RMSNorm, and live-weight CUDA Graph replay."""

from __future__ import annotations

import weakref

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flash_residuals.ops.common._primitives import _quad, _warp_tree
from moe.speedups._state import (
    _GradientDestinations,
    _capture_dw,
    _capture_single_document,
    _count,
)
from moe.speedups.norm import _initial_streams, _warp_sum32
from moe.speedups._embed_fast import PackedLookup, can_pack_rows


@triton.jit
def _target_logp_fwd(X, T, MAX, LOGSUM, PICKED, LABEL, V: tl.constexpr, PACKED: tl.constexpr):
    """FP32 log_softmax on BF16 logits, keeping only the target and two row statistics."""
    row = tl.program_id(0).to(tl.int64)
    base = X + row * V
    col = tl.arange(0, 4096)
    # Min/max select existing BF16 logits. Keep pairs packed in registers
    # until the final reduction, then do all softmax arithmetic in FP32.
    top = tl.full((4096,), -float("inf"), tl.bfloat16 if PACKED else tl.float32)
    for j in tl.static_range(V // 4096):
        tile = tl.load(base + j * 4096 + col)
        if PACKED:
            top = tl.inline_asm_elementwise(
                "max.bf16x2 $0, $1, $2;", constraints="=r,r,r", args=[top, tile],
                dtype=tl.bfloat16, is_pure=True, pack=2,
            )
        else:
            top = tl.maximum(top, tile.to(tl.float32))
    high = tl.max(top.to(tl.float32), 0)

    # Match the wide-row ATen softmax reduction. Each of 1024 lanes adds
    # four consecutive terms per round, followed by two shuffle trees.
    sums = tl.zeros((1, 1024), tl.float32)
    for j in tl.static_range(V // 4096):
        x = tl.load(base + j * 4096 + col).to(tl.float32)
        a, b, c, d = _quad(tl.reshape(libdevice.exp(x - high), (1, 4096)), 1024)
        sums = sums + a + b + c + d
    warps = _warp_tree(tl.reshape(sums, (1, 32, 32)))
    logsum = libdevice.log(tl.sum(_warp_tree(tl.reshape(warps, (1, 1, 32)))))
    target = tl.load(T + row)
    valid = (target >= 0) & (target < V)
    value = tl.load(base + target, valid, 0.).to(tl.float32)
    tl.store(MAX + row, high)
    tl.store(LOGSUM + row, logsum)
    tl.store(PICKED + row, value - high - logsum)
    # Keep ignore_index and any invalid labels for ATen's normal checks.
    tl.store(LABEL + row, tl.where(valid, 0, target))


@triton.jit
def _target_logp_bwd(X, T, MAX, LOGSUM, GRAD, DX, V: tl.constexpr, BLOCK: tl.constexpr,
                     CHUNKS: tl.constexpr, PACKED: tl.constexpr):
    # Assign adjacent blocks to contiguous vocabulary tiles. Processing
    # each tile in four parts limits live values in the subnormal path.
    pid = tl.program_id(0)
    row = (pid // (V // (BLOCK * CHUNKS))).to(tl.int64)
    lo = pid % (V // (BLOCK * CHUNKS)) * BLOCK * CHUNKS
    target = tl.load(T + row)
    total = tl.load(GRAD + row)
    high = tl.load(MAX + row)
    logs = tl.load(LOGSUM + row)
    # All chunks share the same two row statistics. Subtraction is
    # monotone, so the minimum log probability needs just one reduction
    # for this tile. Keep the original FP32 subtraction order.
    low = tl.full((BLOCK,), float("inf"), tl.bfloat16 if PACKED else tl.float32)
    for j in tl.static_range(CHUNKS):
        pos = row * V + lo + j * BLOCK + tl.arange(0, BLOCK)
        tile = tl.load(X + pos)
        if PACKED:
            low = tl.inline_asm_elementwise(
                "min.bf16x2 $0, $1, $2;", constraints="=r,r,r", args=[low, tile],
                dtype=tl.bfloat16, is_pure=True, pack=2,
            )
        else:
            low = tl.minimum(low, tile.to(tl.float32))
    tiny = tl.min(low.to(tl.float32), 0) - high - logs < -87.
    for step in tl.static_range(CHUNKS):
        cols = lo + step * BLOCK + tl.arange(0, BLOCK)
        offsets = row * V + cols
        x = tl.load(X + offsets).to(tl.float32)
        logp = x - high - logs
        # NLL supplies only one nonzero per row, or all zeros on ignored rows.
        dlogp = tl.where(cols == target, total, 0.)
        p = libdevice.exp(logp)
        # libdevice expf may flush subnormal probabilities. Keep the float32
        # rounding on that tail even with a large incoming loss gradient.
        if tiny:
            p = tl.where(logp < -87., libdevice.exp(logp.to(tl.float64)).to(tl.float32), p)
        # tl.fma emits fma.rn.f32 without flushing the product to zero.
        dx = tl.fma(-p, tl.broadcast_to(total, (BLOCK,)), dlogp)
        tl.store(DX + offsets, dx)


class _TargetLogP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets):
        rows, v = logits.shape
        high, logsum, picked = logits.new_empty((3, rows), dtype=torch.float32).unbind()
        labels = torch.empty_like(targets)
        # Keep the 1024 logical lanes and both explicit shuffle trees.
        # Shorter rows fit in four warps without spilling, reducing the
        # number of cross-warp barriers during the two reductions.
        warps = 4 if v <= 16384 else 8 if v <= 24576 else 16
        ctx.packed = logits.data_ptr() % 16 == 0 and torch.cuda.get_device_capability(logits.device) == (9, 0)
        _target_logp_fwd[(rows,)](
            logits, targets, high, logsum, picked, labels, v, ctx.packed, num_warps=warps, enable_fp_fusion=False,
        )
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(logits, targets, high, logsum)
        return picked[:, None], labels

    @staticmethod
    def backward(ctx, grad, _):
        logits, targets, high, logsum = ctx.saved_tensors
        rows, v = logits.shape
        dx = torch.empty_like(logits)
        block, chunks = 512, 4
        _target_logp_bwd[(rows * (v // (block * chunks)),)](
            logits, targets, high, logsum, grad.contiguous(), dx, v, block, chunks, ctx.packed, num_warps=2,
        )
        return dx, None


def _wide_vocab(v):
    # Smaller vocabularies take a different ATen reduction path. Bound the
    # number of statically unrolled rounds to keep register pressure low.
    return 3 * 4096 <= v <= 8 * 4096 and v % 4096 == 0


def _head_loss(logits, targets, reduction="mean"):
    x = logits.view(-1, logits.size(-1))
    y = targets.reshape(-1)
    if (x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous() and x.size(0) == y.numel()
            and x.size(0) > 0 and y.dtype == torch.long and y.device == x.device
            and _wide_vocab(x.size(1))):
        _count("head_loss")
        logp, labels = _TargetLogP.apply(x, y.contiguous())
        return torch.nn.functional.nll_loss(logp, labels, ignore_index=-1, reduction=reduction)
    return torch.nn.functional.cross_entropy(x.float(), y, ignore_index=-1, reduction=reduction)


@triton.jit
def _head_rms_stat(acc):
    # Each lane accumulates four separate columns across its rounds,
    # then combines them left-to-right before the shuffle reduction.
    a, b, c, d = _quad(tl.reshape(acc, (1, 128)), 32)
    sums = _warp_sum32(tl.reshape(a + b + c + d, (32,)))
    return tl.sum(tl.where(tl.arange(0, 32) == 0, sums, 0.), 0)


@triton.jit
def _head_rms_fwd(S, W, X, R, Y, eps, D: tl.constexpr):
    row = tl.program_id(0)
    off = tl.arange(0, 128)
    vals = ()
    sq = tl.full((128,), 0., tl.float32)
    for j in tl.static_range(D // 128):
        col = 128 * j + off
        p = S + row * (4 * D) + col
        x = (tl.load(p).to(tl.float32) + tl.load(p + D).to(tl.float32)
             + tl.load(p + 2 * D).to(tl.float32) + tl.load(p + 3 * D).to(tl.float32))
        tl.store(X + row * D + col, x)
        vals += (x,)
        sq += x * x
    r = libdevice.rsqrt(_head_rms_stat(sq) * (1. / D) + eps)
    tl.store(R + row, r)
    for j in tl.static_range(D // 128):
        col = 128 * j + off
        x = vals[j]
        w = tl.load(W + col).to(tl.float32)
        tl.store(Y + row * D + col, x * r * w)


@triton.jit
def _head_rms_bwd(X, W, R, DY, DS, DW, D: tl.constexpr):
    row = tl.program_id(0)
    off = tl.arange(0, 128)
    r = tl.load(R + row)
    dot = tl.full((128,), 0., tl.float32)
    for j in tl.static_range(D // 128):
        col = 128 * j + off
        x = tl.load(X + row * D + col)
        w = tl.load(W + col).to(tl.float32)
        dy = tl.load(DY + row * D + col)
        dot += (dy * w) * x
        tl.store(DW + row * D + col, dy * (x * r))
    gvar = -0.5 * _head_rms_stat(dot) * (r * r * r) * (1. / D)
    for j in tl.static_range(D // 128):
        col = 128 * j + off
        x = tl.load(X + row * D + col)
        w = tl.load(W + col).to(tl.float32)
        dy = tl.load(DY + row * D + col)
        dx = (dy * w) * r + (2. * x) * gvar
        for k in tl.static_range(4):
            tl.store(DS + (row * 4 + k) * D + col, dx)


class _HeadRMS(torch.autograd.Function):
    """FP32 autocast sum of four BF16 streams, followed by learned RMSNorm."""

    @staticmethod
    def forward(ctx, streams, w, eps):
        b, t, _, d = streams.shape
        x = streams.new_empty((b, t, d), dtype=torch.float32)
        y = torch.empty_like(x)
        r = x.new_empty(b * t)
        _head_rms_fwd[(b * t,)](streams, w, x, r, y, eps, d, num_warps=1, enable_fp_fusion=False)
        ctx.save_for_backward(x, w, r)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w, r = ctx.saved_tensors
        b, t, d = x.shape
        ds = x.new_empty((b, t, 4, d), dtype=torch.bfloat16)
        dw = torch.empty_like(x)
        _head_rms_bwd[(b * t,)](x, w, r, dy.contiguous(), ds, dw, d, num_warps=1, enable_fp_fusion=False)
        return ds, dw.sum((0, 1)).to(w.dtype), None


def _final_read(norm, streams):
    from moe.model import RMSNorm

    if (type(norm) is RMSNorm and streams.ndim == 4 and streams.size(2) == 4
            and streams.dtype == torch.bfloat16 and streams.is_contiguous()
            and streams.size(0) * streams.size(1) >= 16 and streams.numel() < 2**31
            and 128 < streams.size(3) <= 1024 and streams.size(3) % 128 == 0
            and norm.weight.shape == (streams.size(3),) and norm.weight.is_contiguous()
            and norm.weight.dtype == torch.bfloat16 and norm.weight.device == streams.device):
        _count("head_rms")
        return _HeadRMS.apply(streams, norm.weight, norm.eps)
    return norm(streams.sum(2))


def _graph_training_loss(self, idx, targets):
    """Graph-eligible MoE forward with a BF16 head and FP32 target log probabilities."""
    from moe.model import Masks, segments

    c = self.config
    t = idx.size(1)
    if t > self.cos.size(1):
        raise ValueError(f"input of {t} tokens exceeds the rotary table ({self.cos.size(1)})")
    masks = Masks(segments(idx, c.document_token), c)
    cos_sin = self.cos[:, :t], self.sin[:, :t]
    table = self.embed
    if (type(table) is torch.nn.Embedding and table.padding_idx is None and table.max_norm is None
            and not table.scale_grad_by_freq and not table.sparse and idx.numel() > 3072
            and can_pack_rows(table.weight, idx)):
        _count("packed_embedding")
        capture = _capture_dw.get()
        redirect = None
        if (capture is not None and type(self.head) is torch.nn.Linear
                and table.weight.data_ptr() != self.head.weight.data_ptr()):
            slot = capture.slots.get(table.weight.data_ptr())
            if slot is not None:
                _count("packed_embedding.direct_dw")
                redirect = capture, slot
        x = PackedLookup.apply(table.weight, idx, False, redirect)
    else:
        x = table(idx)
    x = self.embed_gated(self.embed_norm(x))
    # iHC and MoRE replicate and read streams within the blocks themselves.
    expand = c.method in ("mhc", "simplehc")
    if expand:
        x = _initial_streams(x, c.option("streams"))
    for block in self.blocks:
        x = block(x, cos_sin, masks)
    x = _final_read(self.final_norm, x) if expand else self.final_norm(x)
    # During hook-free graph capture the next operation casts the gate
    # product to BF16 for the linear head. Identify just this activation
    # so the final gate can write the cast result, retaining FP32 math.
    capture = _capture_dw.get()
    if (capture is not None and x.dtype == torch.float32
            and type(self.head) is torch.nn.Linear and self.head.weight.dtype == torch.bfloat16):
        from moe.model import GatedNorm
        if type(self.final_gated) is GatedNorm:
            capture.head_input = x
    gated = self.final_gated(x)
    if capture is not None:
        capture.head_input = None
    logits = self.head(gated)
    loss = _head_loss(logits, targets)
    aux = [m.last_aux for m in self.modules() if getattr(m, "last_aux", None) is not None]
    self.last_aux = sum(aux) if aux else None
    return loss


@triton.jit
def _copy_graph_grads(PLAN, DESTS, BLOCK: tl.constexpr):
    # The replay owns the source storage. Only the destination addresses
    # change between backwards. Copy full tiles with 128-bit transactions.
    tile = tl.program_id(0)
    addr = tl.load(PLAN + tile * 4)
    index = tl.load(PLAN + tile * 4 + 1).to(tl.int32)
    off = tl.load(PLAN + tile * 4 + 2).to(tl.int32)
    length = tl.load(PLAN + tile * 4 + 3).to(tl.int32)
    src = tl.multiple_of(addr.to(tl.pointer_type(tl.bfloat16)), 16)
    dst = tl.multiple_of(tl.load(DESTS + index).to(tl.pointer_type(tl.bfloat16)), 16)
    i = tl.arange(0, BLOCK)
    out = dst + tl.multiple_of(off, 16)
    if length == BLOCK:
        tl.store(out + i, tl.load(src + i))
    else:
        tl.store(out + i, tl.load(src + i, i < length, 0.), i < length)


_COPY_TILE = 8192


def _gradient_copy_plan(grads, direct=()):
    """Group aligned, dense BF16 gradients into a single grid for large replays."""
    if not grads or any(g is None or not g.is_cuda or g.dtype != torch.bfloat16 or not g.is_contiguous()
                        or g.data_ptr() % 16 or g.numel() >= 2**31 for g in grads):
        return None
    if sum(g.numel() for g in grads) < 16 * 1024**2:
        return None
    entries = []
    for j, g in enumerate(grads):
        if j in direct:
            continue
        addr = g.data_ptr()
        n = g.numel()
        entries.extend((addr + i * 2, j, i, min(n - i, _COPY_TILE)) for i in range(0, n, _COPY_TILE))
    return torch.tensor(entries, dtype=torch.int64, device=grads[0].device)


class _TrainingGraph:
    def __init__(self, model, idx, targets):
        self.idx = torch.empty_like(idx)
        self.targets = torch.empty_like(targets)
        self.fwd = torch.cuda.CUDAGraph()
        self.bwd = torch.cuda.CUDAGraph()
        self.pending = None
        stream = torch.cuda.Stream(device=idx.device)
        # The preceding normal training step warmed the kernels. No extra
        # warmup forwards here: the router statistics must advance only once.
        # Private autograd leaves share the actual weight storage. Existing
        # AccumulateGrad nodes can still belong to a different stream when
        # the user retains a prior loss (or changes microbatch shapes).
        leaves = {name: p.detach().requires_grad_() for name, p in model.named_parameters()}
        capture = _GradientDestinations(leaves.values(), idx.device)
        self.dests = capture.addresses
        dw_token = _capture_dw.set(capture)
        token = _capture_single_document.set(True)
        try:
            with torch.cuda.stream(stream), torch.cuda.graph(self.fwd, stream=stream):
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    loss = torch.func.functional_call(model, leaves, (self.idx, self.targets))
        finally:
            _capture_single_document.reset(token)
            _capture_dw.reset(dw_token)
        self.loss = loss.detach()
        self.dloss = torch.empty_like(loss)
        # Keep saved activations live through capture for repeated backwards
        # with retain_graph=True. They become reusable at the next forward.
        with torch.cuda.stream(stream), torch.cuda.graph(self.bwd, pool=self.fwd.pool(), stream=stream):
            with torch.autocast("cuda", enabled=False):
                self.grads = torch.autograd.grad(
                    loss, tuple(leaves.values()), self.dloss, retain_graph=True, allow_unused=True,
                )
        # Redirect only whole, untouched, single-writer outputs. Shared
        # weights or autograd accumulation keep the ordinary copy path.
        direct = {j for j, g in capture.writes if self.grads[j] is g and g._version == 0}
        self.copy_plan = _gradient_copy_plan(self.grads, direct) if len(direct) == len(capture.writes) else None
        if direct and self.copy_plan is not None:
            _count("graph.direct_dw")


class _ReplayLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, graph, idx, targets, *params):
        # A second outstanding forward cannot overwrite saved activations.
        # The marker's lifetime follows the tape, including retain_graph=True.
        marker = torch.empty(0, device="cpu")
        graph.pending = weakref.ref(marker)
        ctx.save_for_backward(marker, idx, targets, *params)
        ctx.graph = graph
        graph.idx.copy_(idx)
        graph.targets.copy_(targets)
        graph.fwd.replay()
        _count("graph.forward")
        return graph.loss.clone()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dloss):
        _ = ctx.saved_tensors  # Check versions before reading the live weights.
        graph = ctx.graph
        graph.dloss.copy_(dloss)
        _count("graph.backward")
        # The embedding, expert products and remaining copy grid use
        # the same table of fresh gradient destinations on each replay.
        plan = graph.copy_plan
        if plan is not None:
            fresh = tuple(torch.empty_like(g) for g in graph.grads)
            ptrs = [g.data_ptr() for g in fresh]
            if all(p % 16 == 0 for p in ptrs):
                addresses = torch.tensor(ptrs, device="cpu", dtype=torch.int64, pin_memory=True)
                graph.dests.copy_(addresses, non_blocking=True)
                graph.bwd.replay()
                if len(plan):
                    _copy_graph_grads[(len(plan),)](plan, graph.dests, _COPY_TILE, num_warps=4)
                _count("graph.copy")
                return (None, None, None, *fresh)
        # No redirect on the fallback path, even after a prior fast replay.
        graph.dests.zero_()
        graph.bwd.replay()
        if all(g is not None for g in graph.grads):
            fresh = tuple(torch.empty_like(g) for g in graph.grads)
            torch._foreach_copy_(fresh, graph.grads)
            return (None, None, None, *fresh)
        return None, None, None, *(g.clone() if g is not None else None for g in graph.grads)


def _graph_signature(model, idx, targets, reduction, classes):
    from torch.nn.modules import module as nn_module
    from moe import model as core

    c = model.config
    if (type(model) is not classes.get(c.method) or not model.training or not torch.is_grad_enabled()
            or targets is None or reduction != "mean" or torch.compiler.is_compiling()
            or not idx.is_cuda or idx.device != targets.device or idx.dtype != torch.long
            or targets.dtype != torch.long or idx.ndim != 2 or idx.shape != targets.shape
            or not idx.is_contiguous() or not targets.is_contiguous()
            or not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16
            or torch.distributed.is_initialized() or idx.device.index != torch.cuda.current_device()
            or torch.cuda.is_current_stream_capturing() or not core.GROUPED_MM or not core.FLEX
            or not 0 < idx.numel() <= 65536 or c.top_k != 2 or c.routed_experts > 32 or c.width > 4096
            or c.head_dim != 128 or c.rope_dims != 64 or idx.size(1) > c.sliding_window
            or nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks
            or nn_module._global_backward_hooks or nn_module._global_backward_pre_hooks):
        return None
    if any(type(block.block.attn) is not core.Attention or type(block.block.ffn) is not core.MoE
           or type(block.block.ffn.router) is not core.Router or type(block.block.ffn.experts) is not core.Experts
           for block in model.blocks):
        return None
    modules = tuple(model.modules())
    if any(not m.training or m._forward_hooks or m._forward_pre_hooks or m._backward_hooks
           or m._backward_pre_hooks or "forward" in vars(m) for m in modules):
        return None
    params = tuple(model.parameters())
    buffers = tuple(model.buffers())
    if (any(type(p) is not torch.nn.Parameter or p.dtype != torch.bfloat16 or not p.requires_grad
            or p._backward_hooks or p._post_accumulate_grad_hooks for p in params)
            or any(b.requires_grad for b in buffers)):
        return None
    tensors = params + buffers
    if any(t.device != idx.device or not t.is_contiguous() for t in tensors):
        return None
    # No assumptions about the batch contents. A document token outside
    # the embedding vocabulary cannot occur in a valid batch.
    if 0 <= c.document_token < c.vocab_size and (idx[:, 1:] == c.document_token).any().item():
        return None
    signature = (idx.shape, idx.device, torch.cuda.current_stream().cuda_stream, c,
                 tuple(map(id, modules)), tuple((id(t), t.data_ptr(), t.shape, t.dtype) for t in tensors))
    return signature, params

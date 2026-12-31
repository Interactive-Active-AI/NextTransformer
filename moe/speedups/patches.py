"""Pure-CPU-safe monkey-patch builders connecting MoE model/plugin methods to Triton kernels."""

from __future__ import annotations

import weakref

import torch

from moe.speedups._state import (
    FAST,
    _capture_single_document,
    _count,
    _has_triton,
    _log_fallback_once,
    _materialize_broadcast_streams,
    _originals,
)


def _can_fuse_stream_rms(streams, norm):
    from moe.model import RMSNorm

    # Only a validated, hook-free training graph can bypass the norm module.
    d = streams.size(-1)
    return (_capture_single_document.get() and type(norm) is RMSNorm
            and 128 <= d <= 1024 and d % 128 == 0 and norm.weight.shape == (d,)
            and norm.weight.is_contiguous() and norm.weight.device == streams.device
            and norm.weight.dtype == torch.bfloat16)


def _patch_low_rank_gate() -> None:
    from torch.nn.modules import module as nn_module
    from moe.model import GatedNorm

    low_rank_gate = None
    if _has_triton():
        from moe.speedups.norm import _LowRankGate as low_rank_gate

    original = _originals.setdefault("gated.forward", GatedNorm.forward)

    def forward(self, x):
        if (low_rank_gate is not None and self.training and torch.is_grad_enabled()
                and x.is_cuda and x.is_contiguous()
                and type(x) is torch.Tensor and x.dtype in (torch.float32, torch.bfloat16)
                and x.ndim >= 2 and x.size(-1) % 128 == 0
                and 0 < x.numel() < 2**31 and x.numel() // x.size(-1) % 64 == 0
                and x.device.index == torch.cuda.current_device()
                and torch.cuda.get_device_capability(x.device)[0] == 9
                and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
                and not torch.compiler.is_compiling()
                and not nn_module._global_forward_pre_hooks and not nn_module._global_forward_hooks
                and not nn_module._global_backward_pre_hooks and not nn_module._global_backward_hooks
                and all(type(m) is torch.nn.Linear and m.bias is None
                        and type(m.weight) in (torch.Tensor, torch.nn.Parameter) and m.weight.dtype == torch.bfloat16
                        and m.weight.shape == shape and m.weight.is_contiguous() and m.weight.device == x.device
                        and not (m._forward_hooks or m._forward_pre_hooks or m._backward_hooks
                                 or m._backward_pre_hooks or "forward" in vars(m))
                        for m, shape in ((self.down, (128, x.size(-1))), (self.up, (x.size(-1), 128))))):
            _count("low_rank_gate")
            return low_rank_gate.apply(x, self.down.weight, self.up.weight)
        return original(self, x)

    GatedNorm.forward = forward


def _patch_learned_norms() -> None:
    from moe.model import RMSNorm

    learned_rms = None
    if _has_triton():
        from moe.speedups.norm import _LearnedRMS as learned_rms

    orig_rms = _originals.setdefault("rms.forward", RMSNorm.forward)

    def eligible(x):
        return (x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
                and 0 < x.numel() < 2**31 and x.ndim >= 1 and x.size(-1) <= 2048)

    def rms_forward(self, x):
        if self.training and torch.is_grad_enabled():
            w = self.weight
            if (learned_rms is not None and eligible(x) and w.shape == (x.size(-1),) and w.is_contiguous()
                    and not w.is_neg() and w.device == x.device and w.dtype in (torch.bfloat16, torch.float32)):
                _count("learned_rms")
                return learned_rms.apply(x, w, self.eps)
            _log_fallback_once("learned_rms", f"dtype={x.dtype} device={x.device} shape={tuple(x.shape)}")
        return orig_rms(self, x)

    RMSNorm.forward = rms_forward


def _patch_hc(*, exact: bool) -> None:
    from flash_residuals.ops import hc as hc_ops
    from moe.plugins import module

    has_triton = _has_triton()
    mod = module("hc")
    cls = mod.HyperConnection
    blk_cls = mod.HyperConnectedBlock
    orig_read = _originals.setdefault("hc.read", cls.read)
    orig_write = _originals.setdefault("hc.write", cls.write)
    orig_blk_fwd = _originals.setdefault("hc.block.forward", blk_cls.forward)

    def fast_read(self, streams):
        if self.training and torch.is_grad_enabled():
            streams_in = _materialize_broadcast_streams(streams)
            if has_triton and hc_ops.can_use_hc_read_triton(streams_in, self.dynamic_alpha, self.dynamic_beta):
                _count("hc")
                return hc_ops.hc_read(
                    streams_in,
                    self.dynamic_alpha,
                    self.dynamic_beta,
                    self.static_alpha.view(self.streams, self.streams + 1),
                    self.static_beta,
                    self.scales[0],
                    self.scales[1],
                    fused=True,
                )
            _log_fallback_once("hc.read", f"dtype={streams.dtype} device={streams.device} shape={tuple(streams.shape)}")
        return orig_read(self, streams)

    def fast_write(residual, output, weights):
        if torch.is_grad_enabled() and has_triton and hc_ops.can_use_hc_write_triton(residual, output, weights):
            _count("hc")
            return hc_ops.hc_write(residual, output, weights, fused=True)
        if torch.is_grad_enabled():
            _log_fallback_once("hc.write", f"dtype={residual.dtype} device={residual.device} shape={tuple(residual.shape)}")
        return orig_write(residual, output, weights)

    cls.read = fast_read
    cls.write = staticmethod(fast_write)

    if not exact and hasattr(hc_ops, "can_use_hc_fast_triton"):
        def fast_block_forward(self, streams, cos_sin, masks):
            ac = self.attn_connection
            mc = self.mlp_connection
            if self.training and torch.is_grad_enabled():
                s0 = _materialize_broadcast_streams(streams)
                if has_triton and hc_ops.can_use_hc_fast_triton(s0, ac.dynamic_alpha, ac.dynamic_beta):
                    block = self.block
                    _count("hc_fast")
                    x, state, weights = hc_ops.hc_read_pre_fast(
                        s0, ac.dynamic_alpha, ac.dynamic_beta,
                        ac.static_alpha.view(ac.streams, ac.streams + 1),
                        ac.static_beta, ac.scales[0], ac.scales[1],
                    )
                    output = block.attn(block.attn_gated(block.attn_norm(x)), cos_sin, masks)
                    streams = hc_ops.hc_mix_write_fast(state, output, weights)
                    if hc_ops.can_use_hc_fast_triton(streams, mc.dynamic_alpha, mc.dynamic_beta):
                        x, state, weights = hc_ops.hc_read_pre_fast(
                            streams, mc.dynamic_alpha, mc.dynamic_beta,
                            mc.static_alpha.view(mc.streams, mc.streams + 1),
                            mc.static_beta, mc.scales[0], mc.scales[1],
                        )
                        ffn_out = block.ffn(block.mlp_gated(block.mlp_norm(x)))
                        return hc_ops.hc_mix_write_fast(state, ffn_out, weights)
                    x, residual, weights = mc.read(streams)
                    return mc.write(residual, block.ffn(block.mlp_gated(block.mlp_norm(x))), weights)
                _log_fallback_once("hc_fast.block", f"dtype={streams.dtype} device={streams.device} shape={tuple(streams.shape)}")
            return orig_blk_fwd(self, streams, cos_sin, masks)

        blk_cls.forward = fast_block_forward
    else:
        blk_cls.forward = orig_blk_fwd


def _patch_attention(names: frozenset[str]) -> None:
    from torch.nn.modules import module as nn_module
    from moe import model

    has_triton = _has_triton()
    head_projections = qk_norm_rope = xsa_gate = None
    if has_triton:
        from moe.speedups.attention import (
            _HeadProjections as head_projections,
            _QKNormRoPE as qk_norm_rope,
            _XSAGate as xsa_gate,
        )

    original = _originals.setdefault("attention.forward", model.Attention.forward)
    # Keep calls routed through model.attention, including for cost accounting.
    base_attention = _originals.setdefault("attention", model.attention)
    causal = object()

    def attention(q, k, v, mask):
        if mask is not causal:
            return base_attention(q, k, v, mask)
        _count("causal_sdpa")
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            is_causal=True, enable_gqa=q.size(2) != k.size(2),
        ).transpose(1, 2)

    model.attention = attention
    methods = {name.removesuffix("_fast") for name in names.intersection(FAST)}

    def direct_projection(linear):
        return (type(linear) is torch.nn.Linear and linear.bias is None
                and type(linear.weight) in (torch.nn.Parameter, torch.Tensor)
                and linear.weight.dtype == torch.bfloat16 and linear.weight.is_contiguous()
                and not linear._forward_pre_hooks and not linear._forward_hooks and not linear._backward_hooks
                and not linear._backward_pre_hooks and "forward" not in vars(linear))

    def attention_forward(self, x, cos_sin, masks):
        c = self.config
        if c.method not in methods or not self.training or not torch.is_grad_enabled():
            return original(self, x, cos_sin, masks)
        b, t, _ = x.shape
        if not (has_triton and x.is_cuda and x.dtype == torch.bfloat16 and torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") == torch.bfloat16
                and c.head_dim == 128 and c.rope_dims == 64 and 0 < b * t * c.heads * 128 < 2**31
                and x.device.index == torch.cuda.current_device()
                and all(table.device == x.device and table.dtype in (torch.float32, torch.bfloat16)
                        and not table.requires_grad and table.is_contiguous() and table.ndim == 4
                        and table.shape[0] == 1 and table.shape[1] >= t and table.shape[2:] == (1, 32)
                        for table in cos_sin)
                and (not self.long or (masks.starts.shape == (b, t) and masks.starts.is_contiguous()
                                       and masks.starts.device == x.device))):
            _log_fallback_once("attention", f"unsupported layout, head dimensions or autocast for {x.dtype}")
            return original(self, x, cos_sin, masks)

        _count("attention")
        layers = self.q, self.k, self.v, self.head_gate
        if (x.is_contiguous() and x.requires_grad and x.numel() < 2**31
                and b * t >= 1024 and c.heads <= 16
                and not torch.distributed.is_initialized() and all(map(direct_projection, layers))
                and self.head_gate.weight.shape == (c.heads, x.size(-1))
                and not nn_module._global_forward_pre_hooks and not nn_module._global_forward_hooks
                and not nn_module._global_backward_pre_hooks and not nn_module._global_backward_hooks):
            _count("attention.projections")
            q, k, v, gate = head_projections.apply(x, *(layer.weight for layer in layers))
        else:
            q, k, v = self.q(x), self.k(x), self.v(x)
            gate = None
        q = q.view(b, t, c.heads, 128)
        k = k.view(b, t, c.kv_heads, 128)
        v = v.view(b, t, c.kv_heads, 128)
        q = qk_norm_rope.apply(q, *cos_sin, None, c.qk_norm_eps, c.qk_mult)
        k = qk_norm_rope.apply(k, *cos_sin, masks.starts if self.long else None, c.qk_norm_eps, 1.)
        window = c.window(self.layer)
        if window >= t - 1:
            window = -1
        # Masks is scoped to one forward. Check document boundaries once
        # across the batch before using the native full causal kernel.
        if window == -1 and model.FLEX and type(masks) is model.Masks:
            if not hasattr(masks, "_single_document"):
                masks._single_document = (
                    _capture_single_document.get()
                    or (not torch.cuda.is_current_stream_capturing() and not masks.starts[:, 1:].any().item())
                )
            mask = causal if masks._single_document else masks.get(window)
        else:
            mask = masks.get(window)
        y = model.attention(q, k, v, mask)
        gate = self.head_gate(x) if gate is None else gate
        fuse = (gate.dtype == torch.bfloat16 and gate.numel() <= 65536
                and _capture_single_document.get() and torch.cuda.get_device_capability(x.device) == (9, 0))
        if fuse:
            _count("attention.xsa_sigmoid")
        else:
            gate = 2 * torch.sigmoid(gate)
        # Autocast converts the FP32 gated output to BF16 for the linear.
        # Fold that store into XSA only for an unmodified projection.
        linear = self.o
        plain = (type(linear) is torch.nn.Linear and linear.weight.dtype in (torch.float32, torch.bfloat16)
                 and not linear._forward_pre_hooks and not linear._forward_hooks and not linear._backward_hooks
                 and not linear._backward_pre_hooks and "forward" not in vars(linear)
                 and not nn_module._global_forward_pre_hooks and not nn_module._global_forward_hooks
                 and not nn_module._global_backward_pre_hooks and not nn_module._global_backward_hooks)
        y = xsa_gate.apply(y, v, gate, torch.bfloat16 if plain else torch.float32, fuse)
        return self.o(y.reshape(b, t, -1))

    model.Attention.forward = attention_forward


def _patch_routed_ffn(names: frozenset[str]) -> None:
    from moe.model import GROUPED_MM, Experts, MoE, Router

    if not GROUPED_MM:
        return
    routed_ffn = None
    if _has_triton():
        from moe.speedups.router_ffn import _routed_ffn as routed_ffn

    methods = {name.removesuffix("_fast") for name in names if name in FAST}
    original = _originals.setdefault("routed.ffn", MoE.forward)

    def forward(self, x):
        router, experts = self.router, self.experts
        if (type(router) is not Router or type(experts) is not Experts
                or router.config.method not in methods or router.config.top_k != 2
                or not self.training or not router.training or not torch.is_grad_enabled()):
            return original(self, x)
        b, t, d = x.shape
        # Keep the regular submodule calls for hooks, overrides and alternate autocast modes.
        if (routed_ffn is None or not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous()
                or x.device.index != torch.cuda.current_device()
                or (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != torch.bfloat16)
                or type(router.weight) not in (torch.Tensor, torch.nn.Parameter)
                or router.weight.shape != (router.config.routed_experts, d)
                or not 0 < b * t <= 65536 or d > 4096 or router.config.routed_experts > 32
                or any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks
                       or "forward" in vars(m) for m in (router, experts))):
            _log_fallback_once("routed.ffn", "unsupported shape, dtype, layout or submodule hooks")
            return original(self, x)
        _count("routed.ffn")
        router.tokens_per_row = t
        flat = x.view(-1, d)
        self.last_aux = None
        y = routed_ffn(router, experts, flat, self.shared)
        return y.view(b, t, d)

    MoE.forward = forward


def _patch_mhc(*, exact: bool) -> None:
    from flash_residuals.ops.mhc import (
        can_use_mhc_fast_triton,
        can_use_mhc_maps_triton,
        can_use_mhc_read_mix_triton,
        can_use_mhc_write_triton,
        can_use_sinkhorn_triton,
        mhc_maps,
        mhc_write,
        sinkhorn_knopp,
    )
    from moe.plugins import module

    has_triton = _has_triton()
    mod = module("mhc")
    cls = mod.ManifoldHyperConnection
    blk_cls = mod.ManifoldHyperConnectedBlock
    orig_sk = _originals.setdefault("mhc.sinkhorn_knopp", mod.sinkhorn_knopp)
    orig_maps = _originals.setdefault("mhc.maps", cls.maps)
    orig_read = _originals.setdefault("mhc.read", cls.read)
    orig_write = _originals.setdefault("mhc.write", cls.write)
    orig_blk_fwd = _originals.setdefault("mhc.block.forward", blk_cls.forward)

    def _f32(t: torch.Tensor) -> torch.Tensor:
        return t if t.dtype == torch.float32 else t.float()

    def fast_sk(logits, iterations):
        if torch.is_grad_enabled() and has_triton and can_use_sinkhorn_triton(logits, iterations):
            _count("mhc")
            return sinkhorn_knopp(logits, iterations, fused=True)
        return orig_sk(logits, iterations)

    def fast_maps(self, streams):
        if self.training and torch.is_grad_enabled():
            streams_in = _materialize_broadcast_streams(streams)
            bias_f = _f32(self.bias)
            gates_f = _f32(self.gates)
            if has_triton and can_use_mhc_maps_triton(streams_in, self.projection, bias_f, gates_f, self.iterations):
                _count("mhc")
                return mhc_maps(streams_in, self.projection, bias_f, gates_f, self.iterations, fused=True)
        return orig_maps(self, streams)

    def fast_read(self, streams):
        if not (has_triton and self.training and torch.is_grad_enabled()
                and streams.is_cuda and streams.dtype == torch.bfloat16 and streams.ndim == 4):
            if self.training and torch.is_grad_enabled():
                _log_fallback_once("mhc.read", f"dtype={streams.dtype} device={streams.device} shape={tuple(streams.shape)}")
            return orig_read(self, streams)
        pre, post, res = self.maps(streams)
        if can_use_mhc_read_mix_triton(streams, pre, res):
            from flash_residuals.ops.mhc import MhcReadMix
            _count("mhc")
            layer_input, mixed = MhcReadMix.apply(streams, pre, res)
            return layer_input, mixed, post
        layer_input = torch.einsum("btj,btjd->btd", pre.to(streams.dtype), streams)
        mixed = torch.einsum("btij,btjd->btid", res.to(streams.dtype), streams)
        return layer_input, mixed, post

    def fast_write(residual, output, weights):
        if torch.is_grad_enabled() and has_triton and can_use_mhc_write_triton(residual, output, weights):
            _count("mhc")
            return mhc_write(residual, output, weights, fused=True, exact=True)
        if torch.is_grad_enabled():
            _log_fallback_once("mhc.write", f"dtype={residual.dtype} device={residual.device} shape={tuple(residual.shape)}")
        return orig_write(residual, output, weights)

    mod.sinkhorn_knopp = fast_sk
    cls.maps = fast_maps
    cls.read = fast_read
    cls.write = staticmethod(fast_write)

    if not exact:
        mhc_read_rms = mhc_training_read = mhc_training_write = None
        if has_triton:
            from moe.speedups.residuals import _MhcReadRMS as mhc_read_rms
            from moe.speedups._mhc_fast import mhc_training_read, mhc_training_write

        def read(streams, layer, bias, gates, norm):
            args = streams, layer.projection, bias, gates, layer.iterations
            if (_can_fuse_stream_rms(streams, norm) and streams.size(2) == 4
                    and streams.size(-1) >= 512 and streams.size(0) * streams.size(1) >= 4096
                    and streams.is_contiguous() and streams.numel() < 2**31
                    and streams.data_ptr() % 16 == 0 and torch.cuda.get_device_capability(streams.device)[0] == 9):
                from flash_residuals.ops.mhc.fast import _DeferredState

                x, alias, res, post = mhc_read_rms.apply(*args, norm.weight, norm.eps)
                return x, _DeferredState(streams, res, alias), post
            x, state, post = mhc_training_read(*args, normalize=False)
            return norm(x), state, post

        def fast_block_forward(self, streams, cos_sin, masks):
            ac = self.attn_connection
            mc = self.mlp_connection
            if self.training and torch.is_grad_enabled():
                s0 = _materialize_broadcast_streams(streams)
                ac_bias, ac_gates = _f32(ac.bias), _f32(ac.gates)
                if has_triton and can_use_mhc_fast_triton(s0, ac.projection, ac_bias, ac_gates, ac.iterations):
                    block = self.block
                    _count("mhc_fast")
                    x, state, weights = read(s0, ac, ac_bias, ac_gates, block.attn_norm)
                    output = block.attn(block.attn_gated(x), cos_sin, masks)
                    streams = mhc_training_write(state, output, weights)
                    mc_bias, mc_gates = _f32(mc.bias), _f32(mc.gates)
                    if can_use_mhc_fast_triton(streams, mc.projection, mc_bias, mc_gates, mc.iterations):
                        x, state, weights = read(streams, mc, mc_bias, mc_gates, block.mlp_norm)
                        ffn_out = block.ffn(block.mlp_gated(x))
                        return mhc_training_write(state, ffn_out, weights)
                    x, residual, weights = mc.read(streams)
                    return mc.write(residual, block.ffn(block.mlp_gated(block.mlp_norm(x))), weights)
                _log_fallback_once("mhc_fast.block", f"dtype={streams.dtype} device={streams.device} shape={tuple(streams.shape)}")
            return orig_blk_fwd(self, streams, cos_sin, masks)

        blk_cls.forward = fast_block_forward
    else:
        blk_cls.forward = orig_blk_fwd


def _patch_simplehc() -> None:
    from flash_residuals.ops.simplehc import (
        can_use_simplehc_fast_triton,
        simplehc_group_prepare_raw,
        simplehc_group_write_fused,
    )
    from moe.plugins import module

    has_triton = _has_triton()
    simple_read = simple_correction = simple_write = None
    if has_triton:
        from moe.speedups.residuals import (
            _SimpleCorrection as simple_correction,
            _SimpleRead as simple_read,
            _SimpleWrite as simple_write,
        )

    mod = module("simplehc")
    blk_cls = mod.SimpleHCBlock
    orig_blk_fwd = _originals.setdefault("simplehc.block.forward", blk_cls.forward)

    def fast_block_forward(self, streams, cos_sin, masks):
        g = self.gates
        if self.training and torch.is_grad_enabled():
            streams_in = _materialize_broadcast_streams(streams)
            alpha_3d = g.alpha.view(2, g.size, 1)
            bias_3d = g.bias.view(2, g.size, g.streams)
            if has_triton and can_use_simplehc_fast_triton(streams_in, g.projection, alpha_3d, bias_3d, g.size):
                _count("simplehc")
                block = self.block
                gain = None
                if (streams_in.ndim == 4 and streams_in.shape[2] == 4 and g.size == 2
                        and 64 <= streams_in.shape[0] * streams_in.shape[1] <= 65536
                        and streams_in.shape[-1] <= 2048):
                    _count("simplehc.deferred")
                    norm = block.attn_norm
                    if (_can_fuse_stream_rms(streams_in, norm) and streams_in.is_contiguous()
                            and streams_in.shape[-1] >= 512 and torch.cuda.get_device_capability(streams_in.device) == (9, 0)):
                        _count("simplehc.read_rms")
                        gain = norm.weight
                    alias, post, dots, b0, b1 = simple_read.apply(
                        streams_in, g.projection, alpha_3d, bias_3d, gain, norm.eps if gain is not None else None,
                    )
                    state = ("triton", (alias, post, dots, 2, (b1,), None))
                else:
                    b0, b1, dots, state = simplehc_group_prepare_raw(
                        streams_in, g.projection, alpha_3d, bias_3d, g.size, fused=True
                    )
                h0 = b0 if gain is not None else block.attn_norm(b0)
                attention = block.attn(block.attn_gated(h0), cos_sin, masks)
                norm = block.mlp_norm
                # Only bypass a learned module in hook-free local graph training.
                if (_can_fuse_stream_rms(b1, norm) and g.size == 2 and b1.size(-1) > 128
                        and b1.shape == attention.shape and b1.dtype == attention.dtype == torch.bfloat16
                        and b1.is_contiguous() and attention.is_contiguous() and attention.data_ptr() % 16 == 0
                        and dots.is_contiguous() and dots.dtype == torch.float32 and dots.numel() >= 16 * 4):
                    _count("simplehc.correction")
                    h, attention = simple_correction.apply(b1, attention, dots, norm.weight, norm.eps)
                else:
                    _count("simplehc.correction_fallback")
                    mixed = b1 + dots[:, :, 1, 0].to(attention.dtype)[..., None] * attention
                    h = norm(mixed)
                ffn_out = block.ffn(block.mlp_gated(h))
                # The fused read guarantees four contiguous streams and two
                # outputs in a hook-free sm_90 training graph.
                if gain is not None and streams_in.size(-1) % 256 == 0:
                    _count("simplehc.write")
                    return simple_write.apply(alias, post, attention, ffn_out)
                return simplehc_group_write_fused(state, (attention, ffn_out))
            _log_fallback_once("simplehc.block", f"dtype={streams.dtype} device={streams.device} shape={tuple(streams.shape)}")
        return orig_blk_fwd(self, streams, cos_sin, masks)

    blk_cls.forward = fast_block_forward


def _has_negative_view(*tensors):
    # The specialized gate kernels directly consume storage, including the optional RMS gain.
    return any(t is not None and t.is_neg() for t in tensors)


def _stream_read(read):
    # Outside a patched block retain the public (hidden, post) interface.
    # Fallback reads have no identity output, so use the input as usual.
    def forward(self, streams, *, carry=False, norm=None):
        if carry and _can_fuse_stream_rms(streams, norm):
            result = read(self, streams, carry, norm.weight, norm.eps)
            if result is not None:
                return result
        result = read(self, streams, carry, None, None)
        if not carry:
            return result[:2]
        x, post = result[:2]
        return norm(x) if norm is not None else x, post, result[2] if len(result) == 3 else streams

    return forward


def _patch_stream_block(cls, key, write, read):
    """Pass the original streams through the read op without copying storage."""
    orig = _originals.setdefault(key, cls.forward)
    initial_streams = None
    if _has_triton():
        from moe.speedups.norm import _initial_streams as initial_streams

    def mapping(layer, streams, norm):
        from torch.nn.modules import module
        # A hook or custom mapping must still receive its normal pair of outputs.
        if (getattr(layer.forward, "__func__", None) is read and not layer._forward_hooks
                and not layer._forward_pre_hooks and not layer._backward_hooks and not layer._backward_pre_hooks
                and not module._global_forward_hooks and not module._global_forward_pre_hooks
                and not module._global_backward_hooks and not module._global_backward_pre_hooks):
            return layer(streams, carry=True, norm=norm)
        x, post = layer(streams)
        return norm(x), post, streams

    def forward(self, streams, cos_sin, masks):
        if (initial_streams is None or not (self.training and torch.is_grad_enabled()
                and streams.is_cuda and streams.dtype == torch.bfloat16)):
            return orig(self, streams, cos_sin, masks)
        if self.first:
            streams = initial_streams(streams, self.streams).contiguous()
        block = self.block
        x, post, streams = mapping(self.attn_mapping, streams, block.attn_norm)
        update = block.attn(block.attn_gated(x), cos_sin, masks)
        streams = write(streams, update, post)
        x, post, streams = mapping(self.ffn_mapping, streams, block.mlp_norm)
        streams = write(streams, block.ffn(block.mlp_gated(x)), post)
        return self.head_mapping(streams)[0] if self.head_mapping is not None else streams

    cls.forward = forward


def _patch_ihc() -> None:
    from flash_residuals.ops import ihc as ihc_ops
    from moe.plugins import module

    if not hasattr(ihc_ops, "can_use_ihc_triton"):
        _log_fallback_once("ihc.init", "fused iHC Triton kernel not available; keeping reference")
        return

    has_triton = _has_triton()
    scalar_read = scalar_write = None
    if has_triton:
        from moe.speedups.residuals import _ScalarRead as scalar_read, _ScalarWrite as scalar_write

    mod = module("ihc")
    cls = mod.StreamMapping
    orig_fwd = _originals.setdefault("ihc.forward", cls.forward)
    orig_write = _originals.setdefault("ihc.write", mod.write)

    @_stream_read
    def fast_forward(self, streams, carry, gain, rms_eps):
        if self.training and torch.is_grad_enabled():
            streams_in = _materialize_broadcast_streams(streams)
            if has_triton and ihc_ops.can_use_ihc_triton(
                streams_in, self.projection, self.scales, self.bias, read_only=(self.maps == 1)
            ):
                _count("ihc")
                if (streams_in.size(-2) == 4 and streams_in.is_contiguous()
                        and streams_in.size(0) * streams_in.size(1) >= 64
                        and streams_in.numel() < 2**31 and self.projection.is_contiguous()
                        and self.scales.is_contiguous() and self.bias.is_contiguous()
                        and not _has_negative_view(streams_in, self.projection, self.scales, self.bias, gain)):
                    _count("ihc.scalar_gates")
                    return scalar_read.apply(
                        streams_in, self.projection, self.scales, self.bias, self.gate_eps, self.norm_eps,
                        carry, gain, rms_eps,
                    )
                if gain is not None:
                    return None
                return ihc_ops.ihc_read(
                    streams_in,
                    self.projection,
                    self.scales,
                    self.bias,
                    gate_eps=self.gate_eps,
                    norm_eps=self.norm_eps,
                    read_only=(self.maps == 1),
                    fused=True,
                )
            if gain is not None:
                return None
            _log_fallback_once("ihc.read", f"dtype={streams.dtype} device={streams.device} shape={tuple(streams.shape)}")
        return orig_fwd(self, streams)

    def fast_write(streams, update, post):
        if torch.is_grad_enabled():
            streams_in = _materialize_broadcast_streams(streams)
            if has_triton and ihc_ops.can_use_ihc_write_triton(streams_in, update, post):
                _count("ihc")
                if (streams_in.shape[-2] == 4 and 512 <= streams_in.size(-1) <= 1024
                        and streams_in.size(-1) % 256 == 0 and post.dtype == torch.float32
                        and streams_in.is_contiguous() and update.is_contiguous() and post.is_contiguous()
                        and not _has_negative_view(streams_in, update, post)):
                    _count("ihc.scalar_write")
                    return scalar_write.apply(streams_in, update, post)
                return ihc_ops.ihc_write(streams_in, update, post, fused=True)
            _log_fallback_once("ihc.write", f"dtype={streams.dtype} device={streams.device} shape={tuple(streams.shape)}")
        return orig_write(streams, update, post)

    cls.forward = fast_forward
    mod.write = fast_write
    _patch_stream_block(mod.IdentityHyperConnectedBlock, "ihc.block.forward", fast_write, fast_forward)


def _patch_more() -> None:
    from flash_residuals.ops import ihc as ihc_ops
    from flash_residuals.ops import more as more_ops
    from moe.plugins import module

    if not hasattr(more_ops, "can_use_more_read_triton"):
        _log_fallback_once("more.init", "fused MoRE Triton kernel not available; keeping reference")
        return

    has_triton = _has_triton()
    group_gates = group_mix = use_group_tile = None
    if has_triton:
        from moe.speedups.residuals import (
            _GroupGates as group_gates,
            _GroupMix as group_mix,
            _use_group_tile as use_group_tile,
        )

    mod = module("more")
    s_cls = mod.StreamMapping
    g_cls = mod.GroupMapping
    orig_s_fwd = _originals.setdefault("more.stream.forward", s_cls.forward)
    orig_g_fwd = _originals.setdefault("more.group.forward", g_cls.forward)
    orig_ws = _originals.setdefault("more.write_scalar", mod.write_scalar)
    orig_wg = _originals.setdefault("more.write_groups", mod.write_groups)

    def fast_s_forward(self, streams):
        if self.training and torch.is_grad_enabled() and has_triton and hasattr(ihc_ops, "can_use_ihc_triton"):
            streams_in = _materialize_broadcast_streams(streams)
            if ihc_ops.can_use_ihc_triton(streams_in, self.projection, self.scales, self.bias, read_only=(self.maps == 1)):
                _count("more")
                return ihc_ops.ihc_read(
                    streams_in, self.projection, self.scales, self.bias,
                    gate_eps=self.gate_eps, norm_eps=self.norm_eps, read_only=(self.maps == 1), fused=True,
                )
        return orig_s_fwd(self, streams)

    @_stream_read
    def fast_g_forward(self, streams, carry, gain, rms_eps):
        c = self.correction
        read_only = self.maps == 1
        v_write = None if read_only else c.v_write
        if self.training and torch.is_grad_enabled():
            streams_in = _materialize_broadcast_streams(streams)
            if has_triton and more_ops.can_use_more_read_triton(
                streams_in, self.projection, self.scales, self.bias, c.u, c.v_read, c.alpha, c.bias_g,
                c.groups, c.rank, v_write=v_write, read_only=read_only,
            ):
                _count("more")
                if (streams_in.size(-2) == 4 and not c.norm_z and c.rank in (4, 8)
                        and streams_in.size(0) * streams_in.size(1) >= 64
                        and c.groups in (16, 32, 64) and streams_in.numel() < 2**30
                        and all(p.is_contiguous() for p in (self.scales, self.bias, c.v_read, c.alpha, c.bias_g))
                        and (read_only or (v_write.is_contiguous() and v_write.dtype == c.v_read.dtype))
                        and not _has_negative_view(streams_in, self.projection, c.u, self.scales, self.bias,
                                                   c.v_read, v_write, c.alpha, c.bias_g, gain)):
                    from flash_residuals.ops.more.fused import _FastMoreGroupMix
                    _count("more.group_gates")
                    # Whole 64-channel tiles intersect at most two gates.
                    # Standalone mappings and read-only heads keep separate VJPs.
                    d = streams_in.size(-1)
                    deferred = (carry and not read_only and d <= 1024 and d % 64 == 0
                                and d // c.groups in (32, 48, 64))
                    if gain is not None and not deferred:
                        return None
                    pre, post, state = group_gates.apply(
                        streams_in.contiguous(), self.projection, c.u, self.scales, self.bias,
                        c.v_read, v_write, c.alpha, c.bias_g, self.gate_eps, self.norm_eps, deferred, gain, rms_eps,
                    )
                    if deferred:
                        return pre, post, state
                    if use_group_tile(streams_in, pre):
                        out, skip = group_mix.apply(state, pre, None, carry)
                        return out, post, skip
                    out, skip = _FastMoreGroupMix.apply(state, pre)
                    return out, post, skip
                if gain is not None:
                    return None
                return more_ops.more_group_read(
                    streams_in, self.projection, self.scales, self.bias, c.u, c.v_read, c.alpha, c.bias_g,
                    c.groups, c.rank, v_write=v_write, gate_eps=self.gate_eps, norm_eps=self.norm_eps,
                    norm_z=c.norm_z, read_only=read_only, fused=True,
                )
            if gain is not None:
                return None
            _log_fallback_once("more.read", f"dtype={streams.dtype} device={streams.device} shape={tuple(streams.shape)}")
        return orig_g_fwd(self, streams)

    def fast_ws(streams, update, post):
        if torch.is_grad_enabled() and has_triton and hasattr(ihc_ops, "can_use_ihc_write_triton"):
            streams_in = _materialize_broadcast_streams(streams)
            if ihc_ops.can_use_ihc_write_triton(streams_in, update, post):
                _count("more")
                return ihc_ops.ihc_write(streams_in, update, post, fused=True)
        return orig_ws(streams, update, post)

    def fast_wg(streams, update, post):
        if torch.is_grad_enabled():
            streams_in = _materialize_broadcast_streams(streams)
            if has_triton and more_ops.can_use_more_write_triton(streams_in, update, post):
                _count("more")
                if (use_group_tile(streams_in, post) and update.is_contiguous()
                        and not _has_negative_view(streams_in, update, post)):
                    return group_mix.apply(streams_in, post, update, False)[0]
                return more_ops.more_group_write(streams_in, update, post, fused=True)
            _log_fallback_once("more.write", f"dtype={streams.dtype} device={streams.device} shape={tuple(streams.shape)}")
        return orig_wg(streams, update, post)

    s_cls.forward = fast_s_forward
    g_cls.forward = fast_g_forward
    mod.write_scalar = fast_ws
    mod.write_groups = fast_wg
    _patch_stream_block(mod.MultiChannelResidualBlock, "more.block.forward", fast_wg, fast_g_forward)


def _patch_training_graphs() -> None:
    from moe import model, plugins

    has_triton = _has_triton()
    replay_loss = training_graph = graph_signature = graph_training_loss = wide_vocab = None
    if has_triton:
        from moe.speedups.loss_graph import (
            _ReplayLoss as replay_loss,
            _TrainingGraph as training_graph,
            _graph_signature as graph_signature,
            _graph_training_loss as graph_training_loss,
            _wide_vocab as wide_vocab,
        )

    classes = {k: plugins.model_class(k) for k in ("ihc", "more", "mhc", "simplehc")}
    cache = weakref.WeakKeyDictionary()

    def wrap(original):
        if not has_triton:
            def train_fallback(self, idx, targets=None, reduction="mean"):
                _count("graph.fallback")
                return original(self, idx, targets, reduction)

            return train_fallback

        def train(self, idx, targets=None, reduction="mean"):
            forward = graph_training_loss if wide_vocab(self.config.vocab_size) else original
            if _capture_single_document.get():
                return forward(self, idx, targets)
            match = graph_signature(self, idx, targets, reduction, classes)
            if match is None:
                _count("graph.fallback")
                return original(self, idx, targets, reduction)
            key, params = match
            previous, graph = cache.get(self, (None, None))
            if previous != key:
                # Prime on a real step, and discard stale captures after
                # moves, state replacement, changes of shape or CUDA stream.
                cache.pop(self, None)
                loss = forward(self, idx, targets)

                # Postpone capture until the backward kernels are warm too.
                def warm(grad):
                    cache.setdefault(self, (key, None))
                    return grad

                if loss.requires_grad:
                    loss.register_hook(warm)
                return loss
            if graph is False:
                return original(self, idx, targets, reduction)
            if graph is None:
                try:
                    graph = training_graph(self, idx, targets)
                except RuntimeError as error:
                    cache[self] = key, False
                    _log_fallback_once("graph.capture", str(error))
                    return original(self, idx, targets, reduction)
                cache[self] = key, graph
            elif graph.pending is not None and graph.pending() is not None:
                _count("graph.busy")
                return original(self, idx, targets, reduction)
            self.last_aux = None
            for block in self.blocks:
                block.block.ffn.router.tokens_per_row = idx.size(1)
            return replay_loss.apply(graph, idx, targets, *params)

        return train

    # MoRE inherits the standard MoELM forward used by iHC.
    patched = _originals["graph.forwards"] = {}
    for cls in (model.MoELM, classes["mhc"], classes["simplehc"]):
        patched[cls] = cls.forward
        cls.forward = wrap(cls.forward)


def apply_patches(names: frozenset[str]) -> None:
    """Install the selected monkey-patches on MoE model and plugin classes."""
    if names.issuperset(FAST):
        _patch_learned_norms()
        _patch_low_rank_gate()
    if "hc_fast" in names:
        _patch_hc(exact=False)
    elif "hc" in names:
        _patch_hc(exact=True)
    if names.intersection(FAST):
        _patch_attention(names)
    if "mhc_fast" in names:
        _patch_mhc(exact=False)
    elif "mhc" in names:
        _patch_mhc(exact=True)
    if names.intersection(FAST):
        _patch_routed_ffn(names)
    if "simplehc" in names:
        _patch_simplehc()
    if "ihc" in names:
        _patch_ihc()
    if "more" in names:
        _patch_more()
    if names.issuperset(FAST):
        _patch_training_graphs()

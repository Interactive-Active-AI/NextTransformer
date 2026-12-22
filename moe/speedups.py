"""Opt-in Flash Residuals execution speedups for the MoE track.

Mirrors `nexttransformer/runtime/speedups/`: keeps `moe/{model,optim,plugins,compute,spec}.py`
and `moe/methods/*` untouched so all published cost proofs and fingerprints remain valid.
Speedups are off unless explicitly requested via `--speedups`.

Modes:
- `exact` (`hc`, `mhc`): bit-exact Triton kernels preserving rounding and 20 Sinkhorn iterations.
  Permitted under `--formal`.
- `fast` (`hc_fast`, `mhc_fast`, `simplehc`, `ihc`, `more`): high-throughput BF16 fused kernels.
  Research mode only; refused under `--formal`.

Unsupported devices, dtypes, shapes, or layouts gracefully fall back to the original PyTorch
reference implementation and log the reason once per fallback site.
"""

from __future__ import annotations

import logging
import torch

logger = logging.getLogger(__name__)

EXACT = ("hc", "mhc")
FAST = ("hc_fast", "mhc_fast", "simplehc", "ihc", "more")
ALL = EXACT + FAST

_installed: frozenset[str] | None = None
_originals: dict[str, object] = {}
_fallback_logged: set[str] = set()
COUNTS: dict[str, int] = {}


def _count(name: str) -> None:
    COUNTS[name] = COUNTS.get(name, 0) + 1


def _log_fallback_once(key: str, reason: str) -> None:
    if key not in _fallback_logged:
        _fallback_logged.add(key)
        logger.info("moe.speedups fallback [%s]: %s", key, reason)


def active(name: str) -> bool:
    return _installed is not None and name in _installed


def selection(spec: str) -> set[str]:
    """Expand a comma-separated MoE speedup specification into canonical patch names."""
    names = {name.strip() for name in spec.split(",") if name.strip()}
    if not names:
        raise ValueError("empty --speedups specification")
    if "exact" in names:
        names = (names - {"exact"}) | set(EXACT)
    if "fast" in names:
        names = (names - {"fast"}) | set(FAST)
    if "all" in names:
        names = (names - {"all"}) | set(ALL)
    unknown = names - set(ALL)
    if unknown:
        valid = ", ".join(("exact", "fast", "all", *ALL))
        raise ValueError(f"unknown MoE speedups: {sorted(unknown)}; valid: {valid}")
    return names


def formal(spec: str) -> bool:
    """Formal MoE runs permit only bit-exact selections inside `EXACT`."""
    try:
        return selection(spec) <= set(EXACT)
    except ValueError:
        return False


def _materialize_broadcast_streams(streams: torch.Tensor) -> torch.Tensor:
    """Materialize Block-0 expanded streams `[B, T, N, D]` (stride 0 on stream axis) when needed."""
    if streams.ndim == 4 and not streams.is_contiguous() and streams.stride(2) == 0 and streams.stride(3) == 1:
        return streams.contiguous()
    return streams


def _patch_hc(*, exact: bool) -> None:
    from flash_residuals.ops import hc as hc_ops
    from moe.plugins import module

    mod = module("hc")
    cls = mod.HyperConnection
    blk_cls = mod.HyperConnectedBlock
    orig_read = _originals.setdefault("hc.read", cls.read)
    orig_write = _originals.setdefault("hc.write", cls.write)
    orig_blk_fwd = _originals.setdefault("hc.block.forward", blk_cls.forward)

    def fast_read(self, streams):
        if self.training and torch.is_grad_enabled():
            streams_in = _materialize_broadcast_streams(streams)
            if hc_ops.can_use_hc_read_triton(streams_in, self.dynamic_alpha, self.dynamic_beta):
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
        if torch.is_grad_enabled() and hc_ops.can_use_hc_write_triton(residual, output, weights):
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
                if hc_ops.can_use_hc_fast_triton(s0, ac.dynamic_alpha, ac.dynamic_beta):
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


def _patch_mhc(*, exact: bool) -> None:
    from flash_residuals.ops.mhc import (
        can_use_mhc_fast_triton,
        can_use_mhc_maps_triton,
        can_use_mhc_read_mix_triton,
        can_use_mhc_write_fast_triton,
        can_use_mhc_write_triton,
        can_use_sinkhorn_triton,
        mhc_maps,
        mhc_mix_write,
        mhc_read,
        mhc_read_pre,
        mhc_write,
        sinkhorn_knopp,
    )
    from moe.plugins import module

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
        if torch.is_grad_enabled() and can_use_sinkhorn_triton(logits, iterations):
            _count("mhc")
            return sinkhorn_knopp(logits, iterations, fused=True)
        return orig_sk(logits, iterations)

    def fast_maps(self, streams):
        if self.training and torch.is_grad_enabled():
            streams_in = _materialize_broadcast_streams(streams)
            bias_f = _f32(self.bias)
            gates_f = _f32(self.gates)
            if can_use_mhc_maps_triton(streams_in, self.projection, bias_f, gates_f, self.iterations):
                _count("mhc")
                return mhc_maps(streams_in, self.projection, bias_f, gates_f, self.iterations, fused=True)
        return orig_maps(self, streams)

    def fast_read(self, streams):
        if not (self.training and torch.is_grad_enabled() and streams.is_cuda and streams.dtype == torch.bfloat16 and streams.ndim == 4):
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
        if torch.is_grad_enabled() and can_use_mhc_write_triton(residual, output, weights):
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
        # Fused deferred mix+write fast path (keeps learned MoE attn_norm/mlp_norm intact and 20 Sinkhorn iters).
        def fast_block_forward(self, streams, cos_sin, masks):
            ac = self.attn_connection
            mc = self.mlp_connection
            if self.training and torch.is_grad_enabled():
                s0 = _materialize_broadcast_streams(streams)
                ac_bias, ac_gates = _f32(ac.bias), _f32(ac.gates)
                if can_use_mhc_fast_triton(s0, ac.projection, ac_bias, ac_gates, ac.iterations):
                    block = self.block
                    _count("mhc_fast")
                    x, state, weights = mhc_read_pre(
                        s0, ac.projection, ac_bias, ac_gates, ac.iterations, fused=True
                    )
                    output = block.attn(block.attn_gated(block.attn_norm(x)), cos_sin, masks)
                    if can_use_mhc_write_fast_triton(state[0], output, weights, state[1]):
                        streams = mhc_mix_write(state, output, weights, fused=True)
                    else:
                        streams = mhc_mix_write(state, output, weights, fused=False)
                    mc_bias, mc_gates = _f32(mc.bias), _f32(mc.gates)
                    if can_use_mhc_fast_triton(streams, mc.projection, mc_bias, mc_gates, mc.iterations):
                        x, state, weights = mhc_read_pre(
                            streams, mc.projection, mc_bias, mc_gates, mc.iterations, fused=True
                        )
                        ffn_out = block.ffn(block.mlp_gated(block.mlp_norm(x)))
                        if can_use_mhc_write_fast_triton(state[0], ffn_out, weights, state[1]):
                            return mhc_mix_write(state, ffn_out, weights, fused=True)
                        return mhc_mix_write(state, ffn_out, weights, fused=False)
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

    mod = module("simplehc")
    blk_cls = mod.SimpleHCBlock
    orig_blk_fwd = _originals.setdefault("simplehc.block.forward", blk_cls.forward)

    def fast_block_forward(self, streams, cos_sin, masks):
        g = self.gates
        if self.training and torch.is_grad_enabled():
            streams_in = _materialize_broadcast_streams(streams)
            alpha_3d = g.alpha.view(2, g.size, 1)
            bias_3d = g.bias.view(2, g.size, g.streams)
            if can_use_simplehc_fast_triton(streams_in, g.projection, alpha_3d, bias_3d, g.size):
                _count("simplehc")
                block = self.block
                b0, b1, dots, state = simplehc_group_prepare_raw(
                    streams_in, g.projection, alpha_3d, bias_3d, g.size, fused=True
                )
                attention = block.attn(block.attn_gated(block.attn_norm(b0)), cos_sin, masks)
                # Eq. 4 scalar correction without double-normalizing (MoE applies learned mlp_norm next).
                mixed = b1 + dots[:, :, 1, 0].to(attention.dtype)[..., None] * attention
                ffn_out = block.ffn(block.mlp_gated(block.mlp_norm(mixed)))
                return simplehc_group_write_fused(state, (attention, ffn_out))
            _log_fallback_once("simplehc.block", f"dtype={streams.dtype} device={streams.device} shape={tuple(streams.shape)}")
        return orig_blk_fwd(self, streams, cos_sin, masks)

    blk_cls.forward = fast_block_forward


def _patch_ihc() -> None:
    from flash_residuals.ops import ihc as ihc_ops
    from moe.plugins import module

    if not hasattr(ihc_ops, "can_use_ihc_triton"):
        _log_fallback_once("ihc.init", "fused iHC Triton kernel not available; keeping reference")
        return

    mod = module("ihc")
    cls = mod.StreamMapping
    orig_fwd = _originals.setdefault("ihc.forward", cls.forward)
    orig_write = _originals.setdefault("ihc.write", mod.write)

    def fast_forward(self, streams):
        if self.training and torch.is_grad_enabled():
            streams_in = _materialize_broadcast_streams(streams)
            if ihc_ops.can_use_ihc_triton(streams_in, self.projection, self.scales, self.bias, read_only=(self.maps == 1)):
                _count("ihc")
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
            _log_fallback_once("ihc.read", f"dtype={streams.dtype} device={streams.device} shape={tuple(streams.shape)}")
        return orig_fwd(self, streams)

    def fast_write(streams, update, post):
        if torch.is_grad_enabled():
            streams_in = _materialize_broadcast_streams(streams)
            if ihc_ops.can_use_ihc_write_triton(streams_in, update, post):
                _count("ihc")
                return ihc_ops.ihc_write(streams_in, update, post, fused=True)
            _log_fallback_once("ihc.write", f"dtype={streams.dtype} device={streams.device} shape={tuple(streams.shape)}")
        return orig_write(streams, update, post)

    cls.forward = fast_forward
    mod.write = fast_write


def _patch_more() -> None:
    from flash_residuals.ops import ihc as ihc_ops
    from flash_residuals.ops import more as more_ops
    from moe.plugins import module

    if not hasattr(more_ops, "can_use_more_read_triton"):
        _log_fallback_once("more.init", "fused MoRE Triton kernel not available; keeping reference")
        return

    mod = module("more")
    s_cls = mod.StreamMapping
    g_cls = mod.GroupMapping
    orig_s_fwd = _originals.setdefault("more.stream.forward", s_cls.forward)
    orig_g_fwd = _originals.setdefault("more.group.forward", g_cls.forward)
    orig_ws = _originals.setdefault("more.write_scalar", mod.write_scalar)
    orig_wg = _originals.setdefault("more.write_groups", mod.write_groups)

    def fast_s_forward(self, streams):
        if self.training and torch.is_grad_enabled() and hasattr(ihc_ops, "can_use_ihc_triton"):
            streams_in = _materialize_broadcast_streams(streams)
            if ihc_ops.can_use_ihc_triton(streams_in, self.projection, self.scales, self.bias, read_only=(self.maps == 1)):
                _count("more")
                return ihc_ops.ihc_read(
                    streams_in, self.projection, self.scales, self.bias,
                    gate_eps=self.gate_eps, norm_eps=self.norm_eps, read_only=(self.maps == 1), fused=True,
                )
        return orig_s_fwd(self, streams)

    def fast_g_forward(self, streams):
        c = self.correction
        read_only = self.maps == 1
        v_write = None if read_only else c.v_write
        if self.training and torch.is_grad_enabled():
            streams_in = _materialize_broadcast_streams(streams)
            if more_ops.can_use_more_read_triton(
                streams_in, self.projection, self.scales, self.bias, c.u, c.v_read, c.alpha, c.bias_g,
                c.groups, c.rank, v_write=v_write, read_only=read_only,
            ):
                _count("more")
                return more_ops.more_group_read(
                    streams_in, self.projection, self.scales, self.bias, c.u, c.v_read, c.alpha, c.bias_g,
                    c.groups, c.rank, v_write=v_write, gate_eps=self.gate_eps, norm_eps=self.norm_eps,
                    norm_z=c.norm_z, read_only=read_only, fused=True,
                )
            _log_fallback_once("more.read", f"dtype={streams.dtype} device={streams.device} shape={tuple(streams.shape)}")
        return orig_g_fwd(self, streams)

    def fast_ws(streams, update, post):
        if torch.is_grad_enabled() and hasattr(ihc_ops, "can_use_ihc_write_triton"):
            streams_in = _materialize_broadcast_streams(streams)
            if ihc_ops.can_use_ihc_write_triton(streams_in, update, post):
                _count("more")
                return ihc_ops.ihc_write(streams_in, update, post, fused=True)
        return orig_ws(streams, update, post)

    def fast_wg(streams, update, post):
        if torch.is_grad_enabled():
            streams_in = _materialize_broadcast_streams(streams)
            if more_ops.can_use_more_write_triton(streams_in, update, post):
                _count("more")
                return more_ops.more_group_write(streams_in, update, post, fused=True)
            _log_fallback_once("more.write", f"dtype={streams.dtype} device={streams.device} shape={tuple(streams.shape)}")
        return orig_wg(streams, update, post)

    s_cls.forward = fast_s_forward
    g_cls.forward = fast_g_forward
    mod.write_scalar = fast_ws
    mod.write_groups = fast_wg


def install(spec: str = "exact") -> list[str]:
    """Activate the requested MoE Flash Residuals speedups."""
    global _installed
    names = frozenset(selection(spec))
    if not torch.cuda.is_available():
        raise RuntimeError("MoE speedups require CUDA")
    if names == _installed:
        return sorted(names)
    # A new selection replaces the entire previous one, including fast-only plugins.
    uninstall()
    try:
        if "hc_fast" in names:
            _patch_hc(exact=False)
        elif "hc" in names:
            _patch_hc(exact=True)
        if "mhc_fast" in names:
            _patch_mhc(exact=False)
        elif "mhc" in names:
            _patch_mhc(exact=True)
        if "simplehc" in names:
            _patch_simplehc()
        if "ihc" in names:
            _patch_ihc()
        if "more" in names:
            _patch_more()
    except Exception:
        uninstall()
        raise
    _installed = names
    return sorted(names)


def uninstall() -> None:
    """Restore original MoE plugin methods (for testing and alternating benchmarks)."""
    global _installed
    from moe.plugins import module
    if "hc.read" in _originals:
        mod = module("hc")
        mod.HyperConnection.read = _originals["hc.read"]
        mod.HyperConnection.write = staticmethod(_originals["hc.write"])
        if "hc.block.forward" in _originals:
            mod.HyperConnectedBlock.forward = _originals["hc.block.forward"]
    if "mhc.sinkhorn_knopp" in _originals:
        mod = module("mhc")
        mod.sinkhorn_knopp = _originals["mhc.sinkhorn_knopp"]
        mod.ManifoldHyperConnection.maps = _originals["mhc.maps"]
        mod.ManifoldHyperConnection.read = _originals["mhc.read"]
        mod.ManifoldHyperConnection.write = staticmethod(_originals["mhc.write"])
        mod.ManifoldHyperConnectedBlock.forward = _originals["mhc.block.forward"]
    if "simplehc.block.forward" in _originals:
        mod = module("simplehc")
        mod.SimpleHCBlock.forward = _originals["simplehc.block.forward"]
    if "ihc.forward" in _originals:
        mod = module("ihc")
        mod.StreamMapping.forward = _originals["ihc.forward"]
        mod.write = _originals["ihc.write"]
    if "more.stream.forward" in _originals:
        mod = module("more")
        mod.StreamMapping.forward = _originals["more.stream.forward"]
        mod.GroupMapping.forward = _originals["more.group.forward"]
        mod.write_scalar = _originals["more.write_scalar"]
        mod.write_groups = _originals["more.write_groups"]
    _originals.clear()
    _fallback_logged.clear()
    _installed = None

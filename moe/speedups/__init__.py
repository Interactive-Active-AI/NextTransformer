"""Opt-in Flash Residuals execution speedups for the MoE track.

Mirrors `nexttransformer/runtime/speedups/`: keeps `moe/{model,optim,plugins,compute,spec}.py`
and `moe/methods/*` untouched so all published cost proofs and fingerprints remain valid.
Speedups are off unless explicitly requested via `--speedups`.

Modes:
- `exact` (`hc`, `mhc`): bit-exact Triton kernels preserving rounding and 20 Sinkhorn iterations.
  Permitted under `--formal`.
- `fast` (`hc_fast`, `mhc_fast`, `simplehc`, `ihc`, `more`): high-throughput BF16 fused kernels.
  Research mode only; refused under `--formal`.

Unsupported devices, dtypes, shapes, layouts, or pure-CPU installs without Triton gracefully fall
back to the original PyTorch reference implementation and log the reason once per fallback site.
"""

from __future__ import annotations

import importlib
import logging

import torch

from flash_residuals.utils.precision import HAS_TRITON
from moe.speedups._state import (
    ALL,
    COUNTS,
    EXACT,
    FAST,
    _capture_dw,
    _capture_single_document,
    _count,
    _fallback_logged,
    _has_triton,
    _log_fallback_once,
    _originals,
)

logger = logging.getLogger("moe.speedups")

_installed: frozenset[str] | None = None


def active(name: str) -> bool:
    """Return True when the named MoE speedup patch is currently installed."""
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
        from moe.speedups import patches

        patches.apply_patches(names)
    except Exception:
        uninstall()
        raise
    _installed = names
    return sorted(names)


def uninstall() -> None:
    """Restore original MoE plugin methods (for testing and alternating benchmarks)."""
    global _installed
    if _originals:
        from moe.plugins import module

        if "hc.read" in _originals:
            mod = module("hc")
            mod.HyperConnection.read = _originals["hc.read"]
            mod.HyperConnection.write = staticmethod(_originals["hc.write"])
            if "hc.block.forward" in _originals:
                mod.HyperConnectedBlock.forward = _originals["hc.block.forward"]
        if "attention.forward" in _originals:
            from moe import model

            model.Attention.forward = _originals["attention.forward"]
            model.attention = _originals["attention"]
        if "mhc.sinkhorn_knopp" in _originals:
            mod = module("mhc")
            mod.sinkhorn_knopp = _originals["mhc.sinkhorn_knopp"]
            mod.ManifoldHyperConnection.maps = _originals["mhc.maps"]
            mod.ManifoldHyperConnection.read = _originals["mhc.read"]
            mod.ManifoldHyperConnection.write = staticmethod(_originals["mhc.write"])
            mod.ManifoldHyperConnectedBlock.forward = _originals["mhc.block.forward"]
        if "routed.ffn" in _originals:
            from moe.model import MoE

            MoE.forward = _originals["routed.ffn"]
        if "simplehc.block.forward" in _originals:
            mod = module("simplehc")
            mod.SimpleHCBlock.forward = _originals["simplehc.block.forward"]
        if "ihc.forward" in _originals:
            mod = module("ihc")
            mod.StreamMapping.forward = _originals["ihc.forward"]
            mod.write = _originals["ihc.write"]
            if "ihc.block.forward" in _originals:
                mod.IdentityHyperConnectedBlock.forward = _originals["ihc.block.forward"]
        if "more.stream.forward" in _originals:
            mod = module("more")
            mod.StreamMapping.forward = _originals["more.stream.forward"]
            mod.GroupMapping.forward = _originals["more.group.forward"]
            mod.write_scalar = _originals["more.write_scalar"]
            mod.write_groups = _originals["more.write_groups"]
            if "more.block.forward" in _originals:
                mod.MultiChannelResidualBlock.forward = _originals["more.block.forward"]
        if "gated.forward" in _originals:
            from moe.model import GatedNorm

            GatedNorm.forward = _originals["gated.forward"]
        if "rms.forward" in _originals:
            from moe.model import RMSNorm

            RMSNorm.forward = _originals["rms.forward"]
        for cls, forward in _originals.get("graph.forwards", {}).items():
            cls.forward = forward
    _originals.clear()
    _fallback_logged.clear()
    _installed = None


_PURE_SUBMODULES = ("_state", "patches")
_TRITON_SUBMODULES = ("_tma", "_embed_fast", "_mhc_fast", "norm", "attention", "router_ffn", "residuals", "loss_graph")


def __getattr__(name: str):
    """Lazily resolve submodules and internal kernel/patch symbols."""
    if name in _PURE_SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    if name in _TRITON_SUBMODULES:
        if _has_triton():
            return importlib.import_module(f"{__name__}.{name}")
        raise AttributeError(f"module {__name__!r} submodule {name!r} requires Triton")
    if name.startswith("__") and name.endswith("__"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    for sub in _PURE_SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{sub}")
        if name in vars(mod):
            return getattr(mod, name)
    if _has_triton():
        for sub in _TRITON_SUBMODULES:
            mod = importlib.import_module(f"{__name__}.{sub}")
            if name in vars(mod):
                return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ALL",
    "COUNTS",
    "EXACT",
    "FAST",
    "HAS_TRITON",
    "_capture_dw",
    "_capture_single_document",
    "_count",
    "_fallback_logged",
    "_log_fallback_once",
    "_originals",
    "active",
    "formal",
    "install",
    "logger",
    "selection",
    "uninstall",
]

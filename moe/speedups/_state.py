"""Shared pure-CPU-safe state, counters, logging, and capture context for `moe.speedups`."""

from __future__ import annotations

from contextvars import ContextVar
import logging
import sys

import torch

from flash_residuals.utils.precision import HAS_TRITON

logger = logging.getLogger("moe.speedups")

EXACT = ("hc", "mhc")
FAST = ("hc_fast", "mhc_fast", "simplehc", "ihc", "more")
ALL = EXACT + FAST

_originals: dict[str, object] = {}
_fallback_logged: set[str] = set()
COUNTS: dict[str, int] = {}

_capture_dw: ContextVar[_GradientDestinations | None] = ContextVar("moe_capture_dw", default=None)
_capture_single_document: ContextVar[bool] = ContextVar("moe_capture_single_document", default=False)


def _has_triton() -> bool:
    """Return True when Triton is installed and not disabled in `sys.modules`."""
    if not HAS_TRITON:
        return False
    if "triton" in sys.modules and sys.modules["triton"] is None:
        return False
    return True


def _count(name: str) -> None:
    COUNTS[name] = COUNTS.get(name, 0) + 1


def _log_fallback_once(key: str, reason: str) -> None:
    if key not in _fallback_logged:
        _fallback_logged.add(key)
        logger.info("moe.speedups fallback [%s]: %s", key, reason)


def _materialize_broadcast_streams(streams: torch.Tensor) -> torch.Tensor:
    """Materialize Block-0 expanded streams `[B, T, N, D]` (stride 0 on stream axis) when needed."""
    if streams.ndim == 4 and not streams.is_contiguous() and streams.stride(2) == 0 and streams.stride(3) == 1:
        return streams.contiguous()
    return streams


class _GradientDestinations:
    """Record candidate gradient writes for validation at the end of CUDA Graph capture."""

    def __init__(self, params, device):
        self.addresses = torch.empty(len(params), dtype=torch.int64, device=device)
        self.slots = {p.data_ptr(): j for j, p in enumerate(params)}
        self.writes = []
        self.head_input = None

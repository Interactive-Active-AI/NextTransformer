"""Multi-Stream Attention Residuals (MSAR) public operator dispatch."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from flash_residuals.utils.precision import HAS_TRITON, is_cuda_bf16
from ._queries import (
    _plain_streams,
    _prepare_merge_retrieved,
    _wrap_completed_values,
    _wrap_merged_values,
)
from .depth_read import msar_depth_read, msar_depth_read_ref
from .naive import (
    completed_read_ref,
    completed_values_ref,
    merge_partial,
    source_key,
    temporal_ref,
)

if HAS_TRITON:
    from ._standalone_fused import completed_values as _completed_values_fused
    from ._standalone_fused import temporal as _temporal_fused
    from ._standalone_read import (
        can_use_msar_fast_read_triton as _can_use_fast_read,
        completed_read_fused as _completed_read_fused,
        merge_partial_fused as _merge_partial_fused,
    )
else:
    _completed_values_fused = None
    _temporal_fused = None
    _completed_read_fused = None
    _merge_partial_fused = None

    def _can_use_fast_read(*args, **kwargs) -> bool:
        return False


def can_use_msar_triton(value: torch.Tensor) -> bool:
    """Return whether Triton MSAR kernels are available for `value`."""
    return HAS_TRITON and is_cuda_bf16(value)


def can_use_msar_fast_read_triton(queries: torch.Tensor, sources: Sequence[torch.Tensor]) -> bool:
    """Return whether the zero-key-stack fused MSAR completed read is eligible."""
    return _can_use_fast_read(queries, tuple(_plain_streams(x) for x in sources))


def temporal(raw: torch.Tensor, weights, *, fused: bool | None = None) -> torch.Tensor:
    """Causal K4/8/12 temporal augmentation returning `[B, T, 4, D]`."""
    ok = can_use_msar_triton(raw)
    if fused is True:
        if not ok:
            raise ValueError("fused MSAR temporal requires CUDA BF16 and Triton")
        return _temporal_fused(raw, weights)
    if fused is None and ok:
        return _temporal_fused(raw, weights)
    return temporal_ref(raw, weights)


def completed_values(weights: torch.Tensor, sources, *, fused: bool | None = None) -> torch.Tensor:
    """Weighted sum over completed MSAR depth sources returning `[Q, B, T, 4, D]`."""
    plain = tuple(_plain_streams(s) for s in sources)
    ok = can_use_msar_triton(plain[0]) and all(s.is_contiguous() for s in plain)
    if fused is True:
        if not ok:
            raise ValueError("fused MSAR completed_values requires contiguous CUDA BF16 sources and Triton")
        return _completed_values_fused(weights, plain)
    if fused is None and ok:
        return _completed_values_fused(weights, plain)
    return completed_values_ref(weights, plain)


def completed_read(
    queries: torch.Tensor,
    sources,
    keys,
    *,
    fused: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched multi-stream depth read over completed MSAR blocks."""
    plain = tuple(_plain_streams(s) for s in sources)
    stacked_keys = torch.stack(keys)
    with torch.autocast(device_type=stacked_keys.device.type, enabled=False):
        logits = torch.einsum("qnk,cbtnk->qcbtn", queries.to(stacked_keys.dtype), stacked_keys)
    maximum = logits.amax(1, keepdim=True).detach()
    exponents = (logits - maximum).exp()
    denominator = exponents.sum(1, keepdim=True)
    weights = (exponents / denominator).to(plain[0].dtype)
    lse = (maximum + denominator.log()).squeeze(1)
    return completed_values(weights, plain, fused=fused), lse


def completed_read_fused(
    queries: torch.Tensor,
    sources: Sequence[torch.Tensor],
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused completed-block read for all MSAR queries without stacking FP32 keys.

    In eager training, query indices and slices of a multi-query batch are
    unbind views. As with `torch.unbind`, use these views out of place.
    """
    if not HAS_TRITON:
        raise ValueError("fused MSAR completed_read requires CUDA BF16 and Triton")
    plain = tuple(_plain_streams(x) for x in sources)
    values, lse = _completed_read_fused(queries, plain, eps=eps)
    return _wrap_completed_values(values, lse, len(plain)), lse


def merge_partial_fused(
    retrieved: torch.Tensor,
    completed_lse: torch.Tensor,
    query: torch.Tensor,
    partial: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Merge a live partial residual into the four completed MSAR streams."""
    if not HAS_TRITON:
        raise ValueError("fused MSAR merge_partial requires CUDA BF16 and Triton")
    out = _merge_partial_fused(_prepare_merge_retrieved(retrieved), completed_lse, query, partial, eps=eps)
    return _wrap_merged_values(out)


__all__ = [
    "can_use_msar_fast_read_triton",
    "can_use_msar_triton",
    "completed_read",
    "completed_read_fused",
    "completed_read_ref",
    "completed_values",
    "completed_values_ref",
    "merge_partial",
    "merge_partial_fused",
    "msar_depth_read",
    "msar_depth_read_ref",
    "source_key",
    "temporal",
    "temporal_ref",
]

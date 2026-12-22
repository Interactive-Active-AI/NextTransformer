"""Multi-Stream Attention Residuals (MSAR) operators."""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import HAS_TRITON, is_cuda_bf16
from .naive import (
    completed_read_ref,
    completed_values_ref,
    merge_partial,
    source_key,
    temporal_ref,
)

if HAS_TRITON:
    from .fast_read import can_use_msar_fast_read_triton, completed_read_fused, merge_partial_fused
    from .fused import completed_values as _completed_values_fused
    from .fused import temporal as _temporal_fused
else:
    _completed_values_fused = None
    _temporal_fused = None
    completed_read_fused = merge_partial_fused = None
    def can_use_msar_fast_read_triton(*args, **kwargs) -> bool:
        return False


def can_use_msar_triton(value: torch.Tensor) -> bool:
    return HAS_TRITON and is_cuda_bf16(value)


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
    ok = can_use_msar_triton(sources[0]) and all(s.is_contiguous() for s in sources)
    if fused is True:
        if not ok:
            raise ValueError("fused MSAR completed_values requires contiguous CUDA BF16 sources and Triton")
        return _completed_values_fused(weights, sources)
    if fused is None and ok:
        return _completed_values_fused(weights, sources)
    return completed_values_ref(weights, sources)


def completed_read(
    queries: torch.Tensor,
    sources,
    keys,
    *,
    fused: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched multi-stream depth read over completed MSAR blocks."""
    stacked_keys = torch.stack(keys)
    with torch.autocast(device_type=stacked_keys.device.type, enabled=False):
        logits = torch.einsum("qnk,cbtnk->qcbtn", queries.to(stacked_keys.dtype), stacked_keys)
    maximum = logits.amax(1, keepdim=True).detach()
    exponents = (logits - maximum).exp()
    denominator = exponents.sum(1, keepdim=True)
    weights = (exponents / denominator).to(sources[0].dtype)
    lse = (maximum + denominator.log()).squeeze(1)
    return completed_values(weights, sources, fused=fused), lse


__all__ = [
    "can_use_msar_fast_read_triton",
    "completed_read_fused",
    "merge_partial_fused",
    "can_use_msar_triton",
    "completed_read",
    "completed_read_ref",
    "completed_values",
    "completed_values_ref",
    "merge_partial",
    "source_key",
    "temporal",
    "temporal_ref",
]

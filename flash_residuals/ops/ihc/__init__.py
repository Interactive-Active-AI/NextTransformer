"""Identity Hyper-Connections (iHC / Hy4) operators."""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import HAS_TRITON
from .naive import ihc_read_ref, ihc_write_ref

if HAS_TRITON:
    from .fused import (
        FastIhcRead,
        can_use_ihc_triton,
        can_use_ihc_write_triton,
        ihc_read_fused,
        ihc_write_fused,
    )
else:
    FastIhcRead = ihc_read_fused = ihc_write_fused = None

    def can_use_ihc_triton(*args, **kwargs) -> bool:
        return False

    def can_use_ihc_write_triton(*args, **kwargs) -> bool:
        return False


def ihc_read(
    streams: torch.Tensor,
    projection: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    *,
    gate_eps: float = 1e-4,
    norm_eps: float = 1e-6,
    read_only: bool = False,
    fused: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """iHC (Hy4) read returning `(x [..., D], post [..., n] or None)`."""
    ok = HAS_TRITON and can_use_ihc_triton(streams, projection, scales, bias, read_only=read_only)
    if fused is True:
        if not ok:
            raise ValueError("fused ihc_read preconditions not met")
        return ihc_read_fused(streams, projection, scales, bias, gate_eps=gate_eps, norm_eps=norm_eps, read_only=read_only)
    if fused is None and ok:
        return ihc_read_fused(streams, projection, scales, bias, gate_eps=gate_eps, norm_eps=norm_eps, read_only=read_only)
    return ihc_read_ref(streams, projection, scales, bias, gate_eps=gate_eps, norm_eps=norm_eps, read_only=read_only)


def ihc_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    post: torch.Tensor,
    *,
    fused: bool | None = None,
) -> torch.Tensor:
    """iHC (Hy4) write: `streams + post[..., None] * update[..., None, :]`."""
    ok = HAS_TRITON and can_use_ihc_write_triton(streams, update, post)
    if fused is True:
        if not ok:
            raise ValueError("fused ihc_write preconditions not met")
        return ihc_write_fused(streams, update, post)
    if fused is None and ok:
        return ihc_write_fused(streams, update, post)
    return ihc_write_ref(streams, update, post)


__all__ = [
    "FastIhcRead",
    "can_use_ihc_triton",
    "can_use_ihc_write_triton",
    "ihc_read",
    "ihc_read_fused",
    "ihc_read_ref",
    "ihc_write",
    "ihc_write_fused",
    "ihc_write_ref",
]

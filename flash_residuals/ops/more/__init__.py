"""Multi-channel Residual Enrichment (MoRE) operators."""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import HAS_TRITON
from .naive import more_group_offsets_ref, more_group_read_ref, more_group_write_ref

if HAS_TRITON:
    from .fused import (
        FastMoreGroupWrite,
        can_use_more_read_triton,
        can_use_more_write_triton,
        more_group_read_fused,
        more_group_write_fused,
    )
else:
    FastMoreGroupWrite = more_group_read_fused = more_group_write_fused = None

    def can_use_more_read_triton(*args, **kwargs) -> bool:
        return False

    def can_use_more_write_triton(*args, **kwargs) -> bool:
        return False


def more_group_offsets(
    z: torch.Tensor,
    v: torch.Tensor,
    streams: int,
    groups: int,
    *,
    norm_z: bool = True,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    return more_group_offsets_ref(z, v, streams, groups, norm_z=norm_z, norm_eps=norm_eps)


def more_group_read(
    streams: torch.Tensor,
    projection: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    u: torch.Tensor,
    v_read: torch.Tensor,
    alpha: torch.Tensor,
    bias_g: torch.Tensor,
    groups: int,
    rank: int,
    *,
    v_write: torch.Tensor | None = None,
    gate_eps: float = 1e-4,
    norm_eps: float = 1e-6,
    norm_z: bool = True,
    read_only: bool = False,
    fused: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """MoRE channel-grouped read returning `(x [..., D], post [..., n, G] or None)`."""
    ok = HAS_TRITON and can_use_more_read_triton(
        streams, projection, scales, bias, u, v_read, alpha, bias_g, groups, rank,
        v_write=v_write, read_only=read_only,
    )
    if fused is True:
        if not ok:
            raise ValueError("fused more_group_read preconditions not met")
        return more_group_read_fused(
            streams, projection, scales, bias, u, v_read, alpha, bias_g, groups, rank,
            v_write=v_write, gate_eps=gate_eps, norm_eps=norm_eps, norm_z=norm_z, read_only=read_only,
        )
    if fused is None and ok:
        return more_group_read_fused(
            streams, projection, scales, bias, u, v_read, alpha, bias_g, groups, rank,
            v_write=v_write, gate_eps=gate_eps, norm_eps=norm_eps, norm_z=norm_z, read_only=read_only,
        )
    return more_group_read_ref(
        streams, projection, scales, bias, u, v_read, alpha, bias_g, groups, rank,
        v_write=v_write, gate_eps=gate_eps, norm_eps=norm_eps, norm_z=norm_z, read_only=read_only,
    )


def more_group_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    post: torch.Tensor,
    *,
    fused: bool | None = None,
) -> torch.Tensor:
    """MoRE channel-grouped write."""
    ok = HAS_TRITON and can_use_more_write_triton(streams, update, post)
    if fused is True:
        if not ok:
            raise ValueError("fused more_group_write preconditions not met")
        return more_group_write_fused(streams, update, post)
    if fused is None and ok:
        return more_group_write_fused(streams, update, post)
    return more_group_write_ref(streams, update, post)


__all__ = [
    "FastMoreGroupWrite",
    "can_use_more_read_triton",
    "can_use_more_write_triton",
    "more_group_offsets",
    "more_group_offsets_ref",
    "more_group_read",
    "more_group_read_fused",
    "more_group_read_ref",
    "more_group_write",
    "more_group_write_fused",
    "more_group_write_ref",
]

"""Identity Hyper-Connections (iHC / Hy4) operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from flash_residuals.utils.precision import HAS_TRITON
from .naive import ihc_read_ref, ihc_write_ref

if HAS_TRITON:
    from .fast import (
        FastIhcReadPreNorm,
        FastIhcWriteAndReadPreNorm,
        FastIhcWriteSum,
        can_use_ihc_fast_triton,
        can_use_ihc_write_and_read_fast_triton,
        can_use_ihc_write_sum_fast_triton,
        ihc_read_pre_norm_fast,
        ihc_write_and_read_pre_norm_fast,
        ihc_write_sum_fast,
    )
    from .fused import (
        FastIhcRead,
        can_use_ihc_triton,
        can_use_ihc_write_triton,
        ihc_read_fused,
        ihc_write_fused,
    )
else:
    FastIhcRead = FastIhcReadPreNorm = FastIhcWriteAndReadPreNorm = FastIhcWriteSum = None
    ihc_read_fused = ihc_write_fused = None
    ihc_read_pre_norm_fast = ihc_write_and_read_pre_norm_fast = ihc_write_sum_fast = None

    def can_use_ihc_triton(*args, **kwargs) -> bool:
        return False

    def can_use_ihc_write_triton(*args, **kwargs) -> bool:
        return False

    def can_use_ihc_fast_triton(*args, **kwargs) -> bool:
        return False

    def can_use_ihc_write_and_read_fast_triton(*args, **kwargs) -> bool:
        return False

    def can_use_ihc_write_sum_fast_triton(*args, **kwargs) -> bool:
        return False


def _expand_if_3d(streams: torch.Tensor, n: int) -> torch.Tensor:
    if streams.ndim == 3:
        b, t, d = streams.shape
        return streams[:, :, None, :].expand(b, t, n, d)
    return streams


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


def ihc_read_pre_norm(
    streams: torch.Tensor,
    projection: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    *,
    gate_eps: float = 1e-4,
    norm_eps: float = 1e-6,
    read_only: bool = False,
    streams_n: int | None = None,
    fused: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused iHC read + parameterless RMSNorm(layer_input).

    Accepts 4D `[B, T, N, D]` streams or 3D `[B, T, D]` broadcast input (requiring
    `streams_n` or inferable from `projection.shape[0] // D`).
    Returns `(norm_input [B, T, D], post [B, T, N] or None)`.
    """
    n = streams.shape[-2] if streams.ndim == 4 else (
        streams_n if streams_n is not None else (projection.shape[0] // streams.shape[-1] if streams.ndim == 3 and streams.shape[-1] > 0 else None)
    )
    ok = HAS_TRITON and can_use_ihc_fast_triton(
        streams, projection, scales, bias, read_only=read_only, streams_n=n
    )
    if fused is True:
        if not ok:
            raise ValueError("fused ihc_read_pre_norm preconditions not met")
        return ihc_read_pre_norm_fast(
            streams, projection, scales, bias, gate_eps=gate_eps, norm_eps=norm_eps, read_only=read_only, streams_n=n
        )
    if fused is None and ok:
        return ihc_read_pre_norm_fast(
            streams, projection, scales, bias, gate_eps=gate_eps, norm_eps=norm_eps, read_only=read_only, streams_n=n
        )
    s4 = _expand_if_3d(streams, n)
    x, post = ihc_read_ref(s4, projection, scales, bias, gate_eps=gate_eps, norm_eps=norm_eps, read_only=read_only)
    return F.rms_norm(x, (x.shape[-1],)), post


def ihc_write_and_read_pre_norm(
    streams: torch.Tensor,
    update: torch.Tensor,
    post_prev: torch.Tensor,
    projection: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    *,
    gate_eps: float = 1e-4,
    norm_eps: float = 1e-6,
    read_only: bool = False,
    streams_n: int | None = None,
    fused: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Cross-sublayer fused iHC write + next-sublayer read + parameterless RMSNorm.

    Returns `(streams_next [B, T, N, D], norm_input_next [B, T, D], post_next [B, T, N] or None)`.
    """
    n = streams.shape[-2] if streams.ndim == 4 else (
        streams_n if streams_n is not None else (post_prev.shape[-1] if post_prev.ndim >= 1 else None)
    )
    ok = HAS_TRITON and can_use_ihc_write_and_read_fast_triton(
        streams, update, post_prev, projection, scales, bias, read_only=read_only, streams_n=n
    )
    if fused is True:
        if not ok:
            raise ValueError("fused ihc_write_and_read_pre_norm preconditions not met")
        return ihc_write_and_read_pre_norm_fast(
            streams, update, post_prev, projection, scales, bias,
            gate_eps=gate_eps, norm_eps=norm_eps, read_only=read_only, streams_n=n,
        )
    if fused is None and ok:
        return ihc_write_and_read_pre_norm_fast(
            streams, update, post_prev, projection, scales, bias,
            gate_eps=gate_eps, norm_eps=norm_eps, read_only=read_only, streams_n=n,
        )
    s4 = _expand_if_3d(streams, n)
    s_next = ihc_write_ref(s4, update, post_prev)
    x_next, post_next = ihc_read_ref(
        s_next, projection, scales, bias, gate_eps=gate_eps, norm_eps=norm_eps, read_only=read_only
    )
    return s_next, F.rms_norm(x_next, (x_next.shape[-1],)), post_next


def ihc_write_sum(
    streams: torch.Tensor,
    update: torch.Tensor,
    post: torch.Tensor,
    *,
    streams_n: int | None = None,
    fused: bool | None = None,
) -> torch.Tensor:
    """Final-sublayer fused iHC write + stream sum returning `[B, T, D]` in `streams.dtype`."""
    n = streams.shape[-2] if streams.ndim == 4 else (
        streams_n if streams_n is not None else (post.shape[-1] if post.ndim >= 1 else None)
    )
    ok = HAS_TRITON and can_use_ihc_write_sum_fast_triton(streams, update, post, streams_n=n)
    if fused is True:
        if not ok:
            raise ValueError("fused ihc_write_sum preconditions not met")
        return ihc_write_sum_fast(streams, update, post, streams_n=n)
    if fused is None and ok:
        return ihc_write_sum_fast(streams, update, post, streams_n=n)
    s4 = _expand_if_3d(streams, n)
    return ihc_write_ref(s4, update, post).sum(dim=-2).to(streams.dtype)


__all__ = [
    "FastIhcRead",
    "FastIhcReadPreNorm",
    "FastIhcWriteAndReadPreNorm",
    "FastIhcWriteSum",
    "can_use_ihc_fast_triton",
    "can_use_ihc_triton",
    "can_use_ihc_write_and_read_fast_triton",
    "can_use_ihc_write_sum_fast_triton",
    "can_use_ihc_write_triton",
    "ihc_read",
    "ihc_read_fused",
    "ihc_read_pre_norm",
    "ihc_read_pre_norm_fast",
    "ihc_read_ref",
    "ihc_write",
    "ihc_write_and_read_pre_norm",
    "ihc_write_and_read_pre_norm_fast",
    "ihc_write_fused",
    "ihc_write_ref",
    "ihc_write_sum",
    "ihc_write_sum_fast",
]

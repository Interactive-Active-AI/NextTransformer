"""SimpleHC (grouped identity Hyper-Connections) operators.

Provides both pure-PyTorch reference operators (`naive.py`) and high-performance
fused Triton operators (`fast.py`) with automatic CPU / non-BF16 fallback.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from flash_residuals.utils.precision import HAS_TRITON

from .naive import (
    simplehc_group_gates_ref,
    simplehc_group_read_base_ref,
    simplehc_group_sizes,
    simplehc_group_write_ref,
    simplehc_sublayer_input_ref,
)

if HAS_TRITON:
    from .fast import (
        FastSimpleHCCorrNorm,
        FastSimpleHCGroupWrite,
        FastSimpleHCGroupWriteSum,
        FastSimpleHCPrepare,
        can_use_simplehc_fast_triton,
        clear_simplehc_activation_cache,
        simplehc_corr_norm_fast,
        simplehc_group_prepare_fast,
        simplehc_group_prepare_raw_fast,
        simplehc_group_write_fast,
        simplehc_group_write_and_prepare_next_fast,
        simplehc_group_write_sum_fast,
    )
else:
    FastSimpleHCCorrNorm = FastSimpleHCGroupWrite = FastSimpleHCGroupWriteSum = None
    FastSimpleHCPrepare = None
    simplehc_corr_norm_fast = simplehc_group_prepare_fast = simplehc_group_prepare_raw_fast = None
    simplehc_group_write_fast = simplehc_group_write_sum_fast = None
    simplehc_group_write_and_prepare_next_fast = None

    def clear_simplehc_activation_cache():
        """No CUDA activation pools exist without Triton."""
        return None

    def can_use_simplehc_fast_triton(*args, **kwargs) -> bool:
        return False


simplehc_group_gates = simplehc_group_gates_ref
simplehc_group_read_base = simplehc_group_read_base_ref
simplehc_sublayer_input = simplehc_sublayer_input_ref
simplehc_group_write = simplehc_group_write_ref


def simplehc_group_prepare(
    streams: torch.Tensor,
    projection: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    size: int,
    *,
    fused: bool | None = None,
    linear: bool = False,
    _defer_bases: bool = False,
):
    """Prepare a SimpleHC group: returns `(norm_h0, state)` for pre-normed sublayer execution.

    Accepts either 4D `[B, T, n, d]` stream state (including stride-0 expanded Group-0 views)
    or 3D `[B, T, d]` unexpanded Group-0 input (zero-copy broadcast specialization).
    Dispatches to the fused Triton path when eligible; falls back to pure PyTorch otherwise.
    """
    if streams.ndim not in (3, 4) or streams.shape[-1] == 0 or projection.ndim != 2 or size < 1:
        raise ValueError("invalid SimpleHC streams, projection, or group size")
    d = streams.shape[-1]
    n = streams.shape[2] if streams.ndim == 4 else projection.shape[0] // d
    if (
        n == 0 or projection.shape != (n * d, 2 * size * n)
        or alpha.numel() != 2 * size or bias.numel() != 2 * size * n
    ):
        raise ValueError("SimpleHC parameters do not match the stream dimensions and group size")
    ok = HAS_TRITON and can_use_simplehc_fast_triton(streams, projection, alpha, bias, size)
    if fused is True and not ok:
        raise ValueError("fused simplehc_group_prepare preconditions not met")
    if ok and (fused is True or fused is None):
        nh0, state = simplehc_group_prepare_fast(
            streams, projection, alpha, bias, size, linear=linear, _defer_bases=_defer_bases
        )
        return nh0, ("triton", state)

    if streams.ndim == 3:
        b, t, d = streams.shape
        streams_4d = streams[:, :, None, :].expand(b, t, n, d)
    else:
        streams_4d = streams
    pre, post = simplehc_group_gates_ref(streams_4d, projection, alpha, bias, size)
    base = simplehc_group_read_base_ref(streams_4d, pre)
    nh0 = F.rms_norm(base[:, :, 0], (base.shape[-1],))
    return nh0, ("ref", (streams_4d, pre, post, base))


def simplehc_corr_norm(
    state,
    sublayer_index: int,
    outputs: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Fused Eq. 4 scalar correction + parameterless pre-RMSNorm for sublayer `sublayer_index >= 1`."""
    kind, inner = state
    if kind == "triton":
        return simplehc_corr_norm_fast(inner, sublayer_index, outputs)
    _streams_4d, pre, post, base = inner
    h = simplehc_sublayer_input_ref(
        base[:, :, sublayer_index],
        pre[:, :, sublayer_index],
        post[:, :, :sublayer_index],
        outputs,
    )
    return F.rms_norm(h, (h.shape[-1],))


def simplehc_group_write_fused(
    state,
    outputs: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Deferred Eq. 5 group write-back returning updated `[B, T, n, d]` stream state."""
    kind, inner = state
    if kind == "triton":
        return simplehc_group_write_fast(inner, outputs)
    streams_4d, _pre, post, _base = inner
    return simplehc_group_write_ref(streams_4d, outputs, post)


def simplehc_group_write_sum(
    state,
    outputs: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Final-group fused Eq. 5 write-back + stream sum returning `[B, T, d]` in input dtype."""
    kind, inner = state
    if kind == "triton":
        return simplehc_group_write_sum_fast(inner, outputs)
    streams_4d, _pre, post, _base = inner
    return simplehc_group_write_ref(streams_4d, outputs, post).sum(dim=2).to(streams_4d.dtype)



def simplehc_group_write_and_prepare_next(
    prev_state,
    prev_outputs: Sequence[torch.Tensor],
    next_projection: torch.Tensor,
    next_alpha: torch.Tensor,
    next_bias: torch.Tensor,
    next_size: int,
    *,
    fused: bool | None = None,
    linear: bool = False,
):
    """Cross-group fused boundary: write back previous group and prepare next group.

    Returns `(norm_h0_next, next_state)` using the fused Triton boundary kernel when
    eligible, with automatic fallback to `simplehc_group_write_fused` + `simplehc_group_prepare`.
    """
    kind, inner = prev_state
    if kind == "triton" and fused is not False and can_use_simplehc_fast_triton(
        inner[0], next_projection, next_alpha, next_bias, next_size
    ):
        nh0_next, next_inner = simplehc_group_write_and_prepare_next_fast(
            inner, prev_outputs, next_projection, next_alpha, next_bias, next_size, linear=linear
        )
        return nh0_next, ("triton", next_inner)
    streams = simplehc_group_write_fused(prev_state, prev_outputs)
    return simplehc_group_prepare(
        streams, next_projection, next_alpha, next_bias, next_size, fused=fused, linear=linear
    )



def simplehc_group_prepare_raw(
    streams: torch.Tensor,
    projection: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    size: int,
    *,
    fused: bool | None = None,
):
    """Return unnormalized `(b0, b1, ..., dots, state)` for learned-RMSNorm sublayers.

    During eager CUDA training the two-sublayer fast path may return a Tensor
    subclass for `dots`. It specializes the BF16 broadcast product in Eq. 4.
    Its values, layout and gradients are unchanged. Use
    `dots.as_subclass(torch.Tensor)` for ordinary multiplication dispatch.
    """
    if streams.ndim not in (3, 4) or streams.shape[-1] == 0 or projection.ndim != 2 or size < 1:
        raise ValueError("invalid SimpleHC streams, projection, or group size")
    # An explicitly requested fast prepare checks all preconditions itself.
    # Automatic dispatch also needs eligibility here to decide on fallback.
    if fused is True and not HAS_TRITON:
        raise ValueError("fused simplehc_group_prepare_raw preconditions not met")
    if fused is True or (
        fused is None and HAS_TRITON and can_use_simplehc_fast_triton(streams, projection, alpha, bias, size)
    ):
        bases, dots, state = simplehc_group_prepare_raw_fast(streams, projection, alpha, bias, size)
        return (*bases, dots, ("triton", state))
    if streams.ndim == 3:
        b, t, d = streams.shape
        n = projection.shape[0] // d
        streams_4d = streams[:, :, None, :].expand(b, t, n, d)
    else:
        streams_4d = streams
    pre, post = simplehc_group_gates_ref(streams_4d, projection, alpha, bias, size)
    base = simplehc_group_read_base_ref(streams_4d, pre)
    dots = torch.einsum("btin,btjn->btij", pre, post)
    bases = tuple(base[:, :, i] for i in range(size))
    return (*bases, dots, ("ref", (streams_4d, pre, post, base)))


__all__ = [
    "clear_simplehc_activation_cache",
    "simplehc_group_prepare_raw",
    "FastSimpleHCCorrNorm",
    "FastSimpleHCGroupWrite",
    "FastSimpleHCGroupWriteSum",
    "FastSimpleHCPrepare",
    "can_use_simplehc_fast_triton",
    "simplehc_corr_norm",
    "simplehc_corr_norm_fast",
    "simplehc_group_gates",
    "simplehc_group_gates_ref",
    "simplehc_group_prepare",
    "simplehc_group_prepare_fast",
    "simplehc_group_read_base",
    "simplehc_group_read_base_ref",
    "simplehc_group_sizes",
    "simplehc_group_write",
    "simplehc_group_write_fast",
    "simplehc_group_write_fused",
    "simplehc_group_write_ref",
    "simplehc_group_write_sum",
    "simplehc_group_write_sum_fast",
    "simplehc_group_write_and_prepare_next",
    "simplehc_group_write_and_prepare_next_fast",
    "simplehc_sublayer_input",
    "simplehc_sublayer_input_ref",
]

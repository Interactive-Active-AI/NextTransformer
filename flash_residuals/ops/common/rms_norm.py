"""Bit-exact SM90 CUDA and Triton RMSNorm kernels and pure-PyTorch reference."""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import HAS_TRITON, MAX_ROW, is_cuda_bf16, rms_norm_ref
from ._launch import is_sm90
from ._native_rms import _native_rms

_is_sm90 = is_sm90
_NATIVE_SUPPORTED = HAS_TRITON and torch.__version__.startswith("2.8.")

if HAS_TRITON:
    import triton
    from ._primitives import _launch_cached, _rms_bwd, _rms_fwd, _shape, _unpack_dense

    _EPS = torch.finfo(torch.float32).eps

    def _launch_rms(kernel, x: torch.Tensor, tensors: tuple, *args) -> None:
        n = x.shape[-1]
        m = x.numel() // n
        lanes, rounds = _shape(n)
        rows = 16 if n <= 128 else 2
        _launch_cached(
            kernel,
            (triton.cdiv(m, rows), 1, 1),
            tensors,
            (m, *args, n, lanes, rounds, rows),
            num_warps=4,
        )

    class RMSNorm(torch.autograd.Function):
        """Parameter-free BF16 RMSNorm reproducing ATen's vectorized FP32 reduction tree."""

        @staticmethod
        def forward(ctx, x: torch.Tensor) -> torch.Tensor:
            y = torch.empty_like(x)
            rstd = torch.empty(x.numel() // x.shape[-1], device=x.device, dtype=torch.float32)
            _launch_rms(_rms_fwd, x, (x, y, rstd), _EPS)
            ctx.save_for_backward(x, rstd)
            return y

        @staticmethod
        def backward(ctx, g: torch.Tensor) -> torch.Tensor:
            x, rstd, g = _unpack_dense(ctx, g)
            dx = torch.empty_like(x)
            _launch_rms(_rms_bwd, x, (g.contiguous(), x, rstd, dx))
            return dx

else:
    RMSNorm = None


def can_use_rms_norm_triton(x: torch.Tensor) -> bool:
    """Return True when `x` satisfies the alignment and row-width requirements of Triton `RMSNorm`."""
    n = x.shape[-1] if x.ndim >= 1 else 0
    return (
        HAS_TRITON
        and is_cuda_bf16(x)
        and n % 4 == 0
        and 0 < n <= MAX_ROW
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
    )


def rms_norm(x: torch.Tensor, *, fused: bool | None = None) -> torch.Tensor:
    """Parameter-free RMSNorm using the bit-exact fused path when eligible."""
    if fused is False:
        return rms_norm_ref(x)
    # The native entry checks layout and ATen reduction geometry together.
    # Leave unsupported rows to the Triton and reference paths.
    if _NATIVE_SUPPORTED and is_cuda_bf16(x) and is_sm90(x.get_device()):
        native = _native_rms()
        if native is not None:
            y = native(x)
            if y is not None:
                return y
    if not can_use_rms_norm_triton(x):
        if fused is True:
            raise ValueError(
                "fused RMSNorm requires contiguous 16-byte-aligned CUDA BF16 with N % 4 == 0 and N <= 8192"
            )
        return rms_norm_ref(x)
    return RMSNorm.apply(x)


__all__ = [
    "RMSNorm",
    "_is_sm90",
    "can_use_rms_norm_triton",
    "rms_norm",
    "rms_norm_ref",
]

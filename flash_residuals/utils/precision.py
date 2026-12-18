"""Precision helpers, Triton availability checks, and pure-PyTorch primitives."""

from __future__ import annotations

import torch
import torch.nn.functional as F

MAX_ROW = 8192
MAX_DEPTH_ROW = 8160  # ATen single-warp vectorized BF16 sum(-1) limit: div_up(D, 32) < 256

try:
    import triton  # noqa: F401
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


def is_triton_available() -> bool:
    """Return whether Triton is importable and CUDA is available."""
    return HAS_TRITON and torch.cuda.is_available()


def is_cuda_bf16(x: torch.Tensor) -> bool:
    """Return True when `x` is a CUDA BF16 tensor (excluding FakeTensor subclasses)."""
    return type(x) is torch.Tensor and x.is_cuda and x.dtype == torch.bfloat16


def coefficient_precision(x: torch.Tensor) -> torch.Tensor:
    """Residual coefficients use FP32 for BF16/FP32 activations; FP64 inputs stay FP64."""
    return x.to(torch.promote_types(x.dtype, torch.float32))


def rms_norm_ref(x: torch.Tensor, eps: float | None = None) -> torch.Tensor:
    """Parameter-free RMSNorm over the last dimension."""
    if eps is None:
        return F.rms_norm(x, (x.size(-1),))
    return F.rms_norm(x, (x.size(-1),), eps=eps)

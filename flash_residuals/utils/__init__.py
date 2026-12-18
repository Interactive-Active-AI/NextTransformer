"""Shared precision, capability, and fallback utilities for Flash Residuals."""

from .precision import (
    HAS_TRITON,
    MAX_DEPTH_ROW,
    MAX_ROW,
    coefficient_precision,
    is_cuda_bf16,
    is_triton_available,
    rms_norm_ref,
)

__all__ = [
    "HAS_TRITON",
    "MAX_DEPTH_ROW",
    "MAX_ROW",
    "coefficient_precision",
    "is_cuda_bf16",
    "is_triton_available",
    "rms_norm_ref",
]

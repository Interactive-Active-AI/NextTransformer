"""Common bit-exact primitives and RMSNorm shared across residual operators."""

from .rms_norm import RMSNorm, can_use_rms_norm_triton, rms_norm, rms_norm_ref

__all__ = [
    "RMSNorm",
    "can_use_rms_norm_triton",
    "rms_norm",
    "rms_norm_ref",
]

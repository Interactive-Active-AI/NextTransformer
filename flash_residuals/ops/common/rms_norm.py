"""Bit-exact fused RMSNorm Triton kernel and pure-PyTorch reference."""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import HAS_TRITON, MAX_ROW, is_cuda_bf16, rms_norm_ref

if HAS_TRITON:
    import triton
    from ._primitives import _rms_bwd, _rms_fwd, _shape

    class RMSNorm(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            n = x.shape[-1]; m = x.numel()//n
            lanes, rounds = _shape(n)
            rows = 16 if n <= 128 else 2
            y = torch.empty_like(x); rstd = torch.empty(m, device=x.device, dtype=torch.float32)
            _rms_fwd[(triton.cdiv(m, rows),)](x, y, rstd, m, torch.finfo(torch.float32).eps, N=n, L=lanes, ROUNDS=rounds,
                                              ROWS=rows, num_warps=4)
            ctx.save_for_backward(x, rstd)
            return y

        @staticmethod
        def backward(ctx, g):
            x, rstd = ctx.saved_tensors
            n = x.shape[-1]; m = x.numel()//n
            lanes, rounds = _shape(n)
            rows = 16 if n <= 128 else 2
            dx = torch.empty_like(x)
            _rms_bwd[(triton.cdiv(m, rows),)](g.contiguous(), x, rstd, dx, m, N=n, L=lanes, ROUNDS=rounds, ROWS=rows, num_warps=4)
            return dx


else:
    RMSNorm = None


def can_use_rms_norm_triton(x: torch.Tensor) -> bool:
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
    """Parameter-free RMSNorm over the last dimension, using the bit-exact Triton path when eligible."""
    if fused is True:
        if not can_use_rms_norm_triton(x):
            raise ValueError("fused RMSNorm requires contiguous 16-byte-aligned CUDA BF16 with N % 4 == 0 and N <= 8192")
        return RMSNorm.apply(x)
    if fused is None and can_use_rms_norm_triton(x):
        return RMSNorm.apply(x)
    return rms_norm_ref(x)

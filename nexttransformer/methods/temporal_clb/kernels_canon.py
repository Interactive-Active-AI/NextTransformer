"""Fused Triton causal depthwise convolution residual kernel for Temporal-CLB Canon layers.

Computes `y[b, t, c] = x[b, t, c] + sum_{j=0}^{K-1} w[c, 0, j] * x[b, t - (K - 1 - j), c]`
directly in `(B, T, C)` row-major layout with zero transposes and zero `F.pad` allocations.
Used only on CUDA eager/compiled training/eval when `CLB_TRITON != "0"`; CPU, FakeTensor,
and cost-audit graphs automatically use the standard `F.conv1d` reference path.
"""
from __future__ import annotations

import os

import torch
import torch._C as _C
from torch._subclasses.fake_tensor import FakeTensor

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False

_len_torch_dispatch_stack = _C._len_torch_dispatch_stack


def can_use_canon_triton(x: torch.Tensor, size: int) -> bool:
    return (
        HAS_TRITON
        and os.environ.get("CLB_TRITON", "1") != "0"
        and x.is_cuda
        and x.ndim == 3
        and 1 <= size <= 8
        and not isinstance(x, FakeTensor)
        and x.device.type != "meta"
        and _len_torch_dispatch_stack() == 0
    )


if HAS_TRITON:
    @triton.jit
    def _canon_fwd_kernel(
        X_ptr, W_ptr, Y_ptr,
        B, T, C,
        stride_xb, stride_xt, stride_xc,
        stride_yb, stride_yt, stride_yc,
        K: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_b = tl.program_id(2)

        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        mask_t = offs_t < T
        mask = mask_t[:, None] & mask_c[None, :]

        base_x = X_ptr + pid_b * stride_xb
        base_y = Y_ptr + pid_b * stride_yb

        x0 = tl.load(
            base_x + offs_t[:, None] * stride_xt + offs_c[None, :] * stride_xc,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        acc = x0

        for j in tl.static_range(K):
            shift = (K - 1) - j
            wj = tl.load(W_ptr + offs_c * K + j, mask=mask_c, other=0.0).to(tl.float32)
            if shift == 0:
                acc += x0 * wj[None, :]
            else:
                ts = offs_t - shift
                ms = (ts >= 0) & mask_t
                xs = tl.load(
                    base_x + ts[:, None] * stride_xt + offs_c[None, :] * stride_xc,
                    mask=ms[:, None] & mask_c[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc += xs * wj[None, :]

        tl.store(
            base_y + offs_t[:, None] * stride_yt + offs_c[None, :] * stride_yc,
            acc.to(Y_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _canon_bwd_kernel(
        X_ptr, W_ptr, DY_ptr, DX_ptr, DW_part_ptr,
        B, T, C,
        stride_xb, stride_xt, stride_xc,
        stride_dyb, stride_dyt, stride_dyc,
        stride_dxb, stride_dxt, stride_dxc,
        K: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_b = tl.program_id(2)
        num_t = tl.num_programs(1)

        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        mask_t = offs_t < T
        mask = mask_t[:, None] & mask_c[None, :]

        base_x = X_ptr + pid_b * stride_xb
        base_dy = DY_ptr + pid_b * stride_dyb
        base_dx = DX_ptr + pid_b * stride_dxb

        dy0 = tl.load(
            base_dy + offs_t[:, None] * stride_dyt + offs_c[None, :] * stride_dyc,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        dx = dy0

        for j in tl.static_range(K):
            shift = (K - 1) - j
            wj = tl.load(W_ptr + offs_c * K + j, mask=mask_c, other=0.0).to(tl.float32)
            if shift == 0:
                dx += dy0 * wj[None, :]
            else:
                ts = offs_t + shift
                ms = (ts < T) & mask_t
                dys = tl.load(
                    base_dy + ts[:, None] * stride_dyt + offs_c[None, :] * stride_dyc,
                    mask=ms[:, None] & mask_c[None, :],
                    other=0.0,
                ).to(tl.float32)
                dx += dys * wj[None, :]

        tl.store(
            base_dx + offs_t[:, None] * stride_dxt + offs_c[None, :] * stride_dxc,
            dx.to(DX_ptr.dtype.element_ty),
            mask=mask,
        )

        part_idx = pid_b * num_t + pid_t
        for j in tl.static_range(K):
            shift = (K - 1) - j
            ts = offs_t - shift
            ms = (ts >= 0) & mask_t
            xs = tl.load(
                base_x + ts[:, None] * stride_xt + offs_c[None, :] * stride_xc,
                mask=ms[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            dwj = tl.sum(dy0 * xs, axis=0)
            tl.store(DW_part_ptr + (part_idx * C + offs_c) * K + j, dwj, mask=mask_c)


class _TritonCanonFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        K = weight.shape[-1]
        x_c = x.contiguous()
        w_cast = weight.to(x.dtype).contiguous()
        y = torch.empty_like(x_c)
        BLOCK_T, BLOCK_C = 64, 64
        grid = (triton.cdiv(C, BLOCK_C), triton.cdiv(T, BLOCK_T), B)
        _canon_fwd_kernel[grid](
            x_c, w_cast, y, B, T, C,
            x_c.stride(0), x_c.stride(1), x_c.stride(2),
            y.stride(0), y.stride(1), y.stride(2),
            K=K, BLOCK_T=BLOCK_T, BLOCK_C=BLOCK_C, num_warps=4,
        )
        ctx.save_for_backward(x_c, w_cast)
        ctx.weight_dtype = weight.dtype
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, w_cast = ctx.saved_tensors
        B, T, C = x_c.shape
        K = w_cast.shape[-1]
        dy_c = dy.contiguous()
        dx = torch.empty_like(x_c)
        BLOCK_T, BLOCK_C = 64, 64
        num_t = triton.cdiv(T, BLOCK_T)
        dw_part = torch.empty((B * num_t, C, K), device=x_c.device, dtype=torch.float32)
        grid = (triton.cdiv(C, BLOCK_C), num_t, B)
        _canon_bwd_kernel[grid](
            x_c, w_cast, dy_c, dx, dw_part, B, T, C,
            x_c.stride(0), x_c.stride(1), x_c.stride(2),
            dy_c.stride(0), dy_c.stride(1), dy_c.stride(2),
            dx.stride(0), dx.stride(1), dx.stride(2),
            K=K, BLOCK_T=BLOCK_T, BLOCK_C=BLOCK_C, num_warps=4,
        )
        dw = dw_part.sum(dim=0).view(C, 1, K).to(ctx.weight_dtype)
        return dx, dw


def triton_canon_residual(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return _TritonCanonFn.apply(x, weight)

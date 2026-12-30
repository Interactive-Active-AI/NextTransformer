"""Triton primitives and autograd operators for four-stream MSAR.

Temporal expansion and weighted values also serve the training plugin.
The depth reader and HPre operators below work without the SM90 backend.
See fast_read.py for block scheduling, source gradients and dispatch.
"""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

from flash_residuals.ops.common._primitives import _bf, _block_tree, _dot_lanes, _ptr_tensor, _sq_lanes
from flash_residuals.utils.precision import HAS_TRITON

# Causal K4/K8/K12 expansion ------------------------------------------------------------------


# Training kernels adapted from xHC fused_xhc_v3.py, based on Sunan's implementation.
# The batch-major layout includes the raw stream.
# Copyright (c) 2019-2025, NVIDIA CORPORATION. All rights reserved.
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# Source SHA256: dcb2f90d9e90b64e760659206113098be8b81dcf4fe020f7f4fd2269b9bbf79d


@triton.jit
def v3_temporal_conv_k4812_fwd_kernel(
    x_ptr,      # [B, S, C]
    w0_ptr,     # [C, 1, 4]
    b0_ptr,     # [C] or dummy
    w1_ptr,     # [C, 1, 8]
    b1_ptr,
    w2_ptr,     # [C, 1, 12]
    b2_ptr,
    out_ptr,    # [B, S, 4, C]
    S: tl.constexpr,
    B: tl.constexpr,
    C: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_c = tl.program_id(2)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    t_mask = offs_t < S
    c_mask = offs_c < C

    acc0 = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)

    # Share each causal sample across the branches that use it.
    for r in tl.static_range(12):
        t_in = offs_t + r - 11
        x = tl.load(
            x_ptr + (pid_b * S + t_in[:, None]) * C + offs_c[None, :],
            mask=(t_in[:, None] >= 0) & t_mask[:, None] & c_mask[None, :], other=0.0,
        ).to(tl.float32)
        if r >= 8:
            w0 = tl.load(w0_ptr + offs_c * 4 + r - 8, mask=c_mask, other=0.0).to(tl.float32)
            acc0 += x * w0[None, :]
        if r >= 4:
            w1 = tl.load(w1_ptr + offs_c * 8 + r - 4, mask=c_mask, other=0.0).to(tl.float32)
            acc1 += x * w1[None, :]
        w2 = tl.load(w2_ptr + offs_c * 12 + r, mask=c_mask, other=0.0).to(tl.float32)
        acc2 += x * w2[None, :]

    if HAS_BIAS:
        acc0 += tl.load(b0_ptr + offs_c, mask=c_mask, other=0.0)[None, :]
        acc1 += tl.load(b1_ptr + offs_c, mask=c_mask, other=0.0)[None, :]
        acc2 += tl.load(b2_ptr + offs_c, mask=c_mask, other=0.0)[None, :]

    out_base = ((pid_b * S + offs_t[:, None]) * 4) * C + offs_c[None, :]
    mask = t_mask[:, None] & c_mask[None, :]
    tl.store(out_ptr + out_base, x, mask=mask)
    tl.store(out_ptr + out_base + C, acc0.to(tl.bfloat16), mask=mask)
    tl.store(out_ptr + out_base + 2 * C, acc1.to(tl.bfloat16), mask=mask)
    tl.store(out_ptr + out_base + 3 * C, acc2.to(tl.bfloat16), mask=mask)


@triton.jit
def v3_temporal_conv_k4812_dx_kernel(
    go_ptr,     # [B, S, 4, C]
    w0_ptr,     # [C, 1, 4]
    w1_ptr,     # [C, 1, 8]
    w2_ptr,     # [C, 1, 12]
    gx_ptr,     # [B, S, C]
    S: tl.constexpr,
    B: tl.constexpr,
    C: tl.constexpr,
    stride_go_s: tl.constexpr,
    stride_go_b: tl.constexpr,
    stride_go_k: tl.constexpr,
    stride_go_c: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_c = tl.program_id(2)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    t_mask = offs_t < S
    c_mask = offs_c < C
    acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)

    for r in tl.static_range(4):
        t_out = offs_t - r + 3
        g = tl.load(
            go_ptr + t_out[:, None] * stride_go_s + pid_b * stride_go_b + 1 * stride_go_k + offs_c[None, :] * stride_go_c,
            mask=(t_out[:, None] >= 0) & (t_out[:, None] < S) & t_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        w = tl.load(w0_ptr + offs_c * 4 + r, mask=c_mask, other=0.0).to(tl.float32)
        acc += g * w[None, :]

    for r in tl.static_range(8):
        t_out = offs_t - r + 7
        g = tl.load(
            go_ptr + t_out[:, None] * stride_go_s + pid_b * stride_go_b + 2 * stride_go_k + offs_c[None, :] * stride_go_c,
            mask=(t_out[:, None] >= 0) & (t_out[:, None] < S) & t_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        w = tl.load(w1_ptr + offs_c * 8 + r, mask=c_mask, other=0.0).to(tl.float32)
        acc += g * w[None, :]

    for r in tl.static_range(12):
        t_out = offs_t - r + 11
        g = tl.load(
            go_ptr + t_out[:, None] * stride_go_s + pid_b * stride_go_b + 3 * stride_go_k + offs_c[None, :] * stride_go_c,
            mask=(t_out[:, None] >= 0) & (t_out[:, None] < S) & t_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        w = tl.load(w2_ptr + offs_c * 12 + r, mask=c_mask, other=0.0).to(tl.float32)
        acc += g * w[None, :]

    mask = t_mask[:, None] & c_mask[None, :]
    direct = tl.load(go_ptr + offs_t[:, None] * stride_go_s + pid_b * stride_go_b
                     + offs_c[None, :] * stride_go_c, mask=mask, other=0.)
    dx = direct + acc.to(tl.bfloat16)
    tl.store(gx_ptr + (pid_b * S + offs_t[:, None]) * C + offs_c[None, :], dx, mask=mask)


@triton.jit
def v3_temporal_conv_wgrad_partial_kernel(
    x_ptr,      # [B, S, C]
    go_ptr,     # [B, S, 4, C]
    partial_w_ptr,  # [NUM_TILES * B, C, K] fp32
    partial_b_ptr,  # [NUM_TILES * B, C] fp32 or dummy
    S: tl.constexpr,
    B: tl.constexpr,
    C: tl.constexpr,
    stride_go_s: tl.constexpr,
    stride_go_b: tl.constexpr,
    stride_go_k: tl.constexpr,
    stride_go_c: tl.constexpr,
    BRANCH: tl.constexpr,
    K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_t = tl.program_id(1)
    pid_b = tl.program_id(2)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    c_mask = offs_c < C
    t_mask = offs_t < S

    bias_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc4 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc5 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc6 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc7 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc8 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc9 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc10 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc11 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    g = tl.load(
        go_ptr
        + offs_t[:, None] * stride_go_s
        + pid_b * stride_go_b
        + BRANCH * stride_go_k
        + offs_c[None, :] * stride_go_c,
        mask=t_mask[:, None] & c_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    bias_acc += tl.sum(g, axis=0)

    t_in0 = offs_t - (K - 1)
    x0 = tl.load(
        x_ptr + (pid_b * S + t_in0[:, None]) * C + offs_c[None, :],
        mask=(t_in0[:, None] >= 0) & t_mask[:, None] & c_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    acc0 += tl.sum(x0 * g, axis=0)

    t_in1 = offs_t + 1 - (K - 1)
    x1 = tl.load(
        x_ptr + (pid_b * S + t_in1[:, None]) * C + offs_c[None, :],
        mask=(t_in1[:, None] >= 0) & t_mask[:, None] & c_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    acc1 += tl.sum(x1 * g, axis=0)

    t_in2 = offs_t + 2 - (K - 1)
    x2 = tl.load(
        x_ptr + (pid_b * S + t_in2[:, None]) * C + offs_c[None, :],
        mask=(t_in2[:, None] >= 0) & t_mask[:, None] & c_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    acc2 += tl.sum(x2 * g, axis=0)

    t_in3 = offs_t + 3 - (K - 1)
    x3 = tl.load(
        x_ptr + (pid_b * S + t_in3[:, None]) * C + offs_c[None, :],
        mask=(t_in3[:, None] >= 0) & t_mask[:, None] & c_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    acc3 += tl.sum(x3 * g, axis=0)

    if K >= 8:
        t_in4 = offs_t + 4 - (K - 1)
        x4 = tl.load(
            x_ptr + (pid_b * S + t_in4[:, None]) * C + offs_c[None, :],
            mask=(t_in4[:, None] >= 0) & t_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc4 += tl.sum(x4 * g, axis=0)

        t_in5 = offs_t + 5 - (K - 1)
        x5 = tl.load(
            x_ptr + (pid_b * S + t_in5[:, None]) * C + offs_c[None, :],
            mask=(t_in5[:, None] >= 0) & t_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc5 += tl.sum(x5 * g, axis=0)

        t_in6 = offs_t + 6 - (K - 1)
        x6 = tl.load(
            x_ptr + (pid_b * S + t_in6[:, None]) * C + offs_c[None, :],
            mask=(t_in6[:, None] >= 0) & t_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc6 += tl.sum(x6 * g, axis=0)

        t_in7 = offs_t + 7 - (K - 1)
        x7 = tl.load(
            x_ptr + (pid_b * S + t_in7[:, None]) * C + offs_c[None, :],
            mask=(t_in7[:, None] >= 0) & t_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc7 += tl.sum(x7 * g, axis=0)

    if K >= 12:
        t_in8 = offs_t + 8 - (K - 1)
        x8 = tl.load(
            x_ptr + (pid_b * S + t_in8[:, None]) * C + offs_c[None, :],
            mask=(t_in8[:, None] >= 0) & t_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc8 += tl.sum(x8 * g, axis=0)

        t_in9 = offs_t + 9 - (K - 1)
        x9 = tl.load(
            x_ptr + (pid_b * S + t_in9[:, None]) * C + offs_c[None, :],
            mask=(t_in9[:, None] >= 0) & t_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc9 += tl.sum(x9 * g, axis=0)

        t_in10 = offs_t + 10 - (K - 1)
        x10 = tl.load(
            x_ptr + (pid_b * S + t_in10[:, None]) * C + offs_c[None, :],
            mask=(t_in10[:, None] >= 0) & t_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc10 += tl.sum(x10 * g, axis=0)

        t_in11 = offs_t + 11 - (K - 1)
        x11 = tl.load(
            x_ptr + (pid_b * S + t_in11[:, None]) * C + offs_c[None, :],
            mask=(t_in11[:, None] >= 0) & t_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc11 += tl.sum(x11 * g, axis=0)

    partial_idx = pid_t * B + pid_b
    base = (partial_idx * C + offs_c) * K
    tl.store(partial_w_ptr + base + 0, acc0, mask=c_mask)
    tl.store(partial_w_ptr + base + 1, acc1, mask=c_mask)
    tl.store(partial_w_ptr + base + 2, acc2, mask=c_mask)
    tl.store(partial_w_ptr + base + 3, acc3, mask=c_mask)
    if K >= 8:
        tl.store(partial_w_ptr + base + 4, acc4, mask=c_mask)
        tl.store(partial_w_ptr + base + 5, acc5, mask=c_mask)
        tl.store(partial_w_ptr + base + 6, acc6, mask=c_mask)
        tl.store(partial_w_ptr + base + 7, acc7, mask=c_mask)
    if K >= 12:
        tl.store(partial_w_ptr + base + 8, acc8, mask=c_mask)
        tl.store(partial_w_ptr + base + 9, acc9, mask=c_mask)
        tl.store(partial_w_ptr + base + 10, acc10, mask=c_mask)
        tl.store(partial_w_ptr + base + 11, acc11, mask=c_mask)
    if HAS_BIAS:
        tl.store(partial_b_ptr + partial_idx * C + offs_c, bias_acc, mask=c_mask)


@triton.jit
def v3_temporal_conv_wgrad_reduce_kernel(
    partial_w_ptr,  # [NUM_PARTIALS, C, K] fp32
    partial_b_ptr,  # [NUM_PARTIALS, C] fp32 or dummy
    gw_ptr,         # [C, 1, K]
    gb_ptr,         # [C] or dummy
    C: tl.constexpr,
    K: tl.constexpr,
    NUM_PARTIALS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = offs_c < C

    bacc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc4 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc5 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc6 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc7 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc8 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc9 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc10 = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc11 = tl.zeros((BLOCK_C,), dtype=tl.float32)

    for p in tl.static_range(NUM_PARTIALS):
        base = (p * C + offs_c) * K
        acc0 += tl.load(partial_w_ptr + base + 0, mask=c_mask, other=0.0)
        acc1 += tl.load(partial_w_ptr + base + 1, mask=c_mask, other=0.0)
        acc2 += tl.load(partial_w_ptr + base + 2, mask=c_mask, other=0.0)
        acc3 += tl.load(partial_w_ptr + base + 3, mask=c_mask, other=0.0)
        if K >= 8:
            acc4 += tl.load(partial_w_ptr + base + 4, mask=c_mask, other=0.0)
            acc5 += tl.load(partial_w_ptr + base + 5, mask=c_mask, other=0.0)
            acc6 += tl.load(partial_w_ptr + base + 6, mask=c_mask, other=0.0)
            acc7 += tl.load(partial_w_ptr + base + 7, mask=c_mask, other=0.0)
        if K >= 12:
            acc8 += tl.load(partial_w_ptr + base + 8, mask=c_mask, other=0.0)
            acc9 += tl.load(partial_w_ptr + base + 9, mask=c_mask, other=0.0)
            acc10 += tl.load(partial_w_ptr + base + 10, mask=c_mask, other=0.0)
            acc11 += tl.load(partial_w_ptr + base + 11, mask=c_mask, other=0.0)
        if HAS_BIAS:
            bacc += tl.load(partial_b_ptr + p * C + offs_c, mask=c_mask, other=0.0)

    tl.store(gw_ptr + offs_c * K + 0, acc0.to(tl.bfloat16), mask=c_mask)
    tl.store(gw_ptr + offs_c * K + 1, acc1.to(tl.bfloat16), mask=c_mask)
    tl.store(gw_ptr + offs_c * K + 2, acc2.to(tl.bfloat16), mask=c_mask)
    tl.store(gw_ptr + offs_c * K + 3, acc3.to(tl.bfloat16), mask=c_mask)
    if K >= 8:
        tl.store(gw_ptr + offs_c * K + 4, acc4.to(tl.bfloat16), mask=c_mask)
        tl.store(gw_ptr + offs_c * K + 5, acc5.to(tl.bfloat16), mask=c_mask)
        tl.store(gw_ptr + offs_c * K + 6, acc6.to(tl.bfloat16), mask=c_mask)
        tl.store(gw_ptr + offs_c * K + 7, acc7.to(tl.bfloat16), mask=c_mask)
    if K >= 12:
        tl.store(gw_ptr + offs_c * K + 8, acc8.to(tl.bfloat16), mask=c_mask)
        tl.store(gw_ptr + offs_c * K + 9, acc9.to(tl.bfloat16), mask=c_mask)
        tl.store(gw_ptr + offs_c * K + 10, acc10.to(tl.bfloat16), mask=c_mask)
        tl.store(gw_ptr + offs_c * K + 11, acc11.to(tl.bfloat16), mask=c_mask)
    if HAS_BIAS:
        tl.store(gb_ptr + offs_c, bacc.to(tl.bfloat16), mask=c_mask)


class _Temporal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w0, w1, w2):
        b, s, c = x.shape
        out = x.new_empty((b, s, 4, c))
        grid = (triton.cdiv(s, 8), b, triton.cdiv(c, 64))
        v3_temporal_conv_k4812_fwd_kernel[grid](
            x, w0, x, w1, x, w2, x, out, S=s, B=b, C=c,
            HAS_BIAS=False, BLOCK_T=8, BLOCK_C=64, num_warps=2)
        ctx.save_for_backward(x, w0, w1, w2)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, *weights = ctx.saved_tensors
        b, s, c = x.shape
        dx = torch.empty_like(x)
        strides = dict(zip(("stride_go_b", "stride_go_s", "stride_go_k", "stride_go_c"), grad.stride()))
        v3_temporal_conv_k4812_dx_kernel[(triton.cdiv(s, 8), b, triton.cdiv(c, 64))](
            grad, *weights, dx, S=s, B=b, C=c, **strides,
            BLOCK_T=8, BLOCK_C=64, num_warps=2)
        tiles = triton.cdiv(s, 1024)
        gradients = []
        for branch, weight in enumerate(weights):
            k = weight.shape[-1]
            partial = torch.empty((tiles*b, c, k), device=x.device, dtype=torch.float32)
            dw = torch.empty_like(weight)
            v3_temporal_conv_wgrad_partial_kernel[(triton.cdiv(c, 32), tiles, b)](
                x, grad, partial, dw, S=s, B=b, C=c, **strides, BRANCH=branch + 1,
                K=k, HAS_BIAS=False, BLOCK_T=1024, BLOCK_C=32, num_warps=8)
            v3_temporal_conv_wgrad_reduce_kernel[(triton.cdiv(c, 32),)](
                partial, dw, dw, dw, C=c, K=k, NUM_PARTIALS=tiles*b,
                HAS_BIAS=False, BLOCK_C=32, num_warps=1)
            gradients.append(dw)
        return dx, *gradients


def temporal(raw, weights):
    weights = tuple(weights)
    if (raw.ndim != 3 or not raw.numel() or raw.device.index != torch.cuda.current_device()
            or len(weights) != 3 or any(w.device != raw.device or w.shape != (raw.size(-1), 1, k)
                                        for w, k in zip(weights, (4, 8, 12)))):
        raise ValueError("expected [B, T, D] and K4/8/12 taps of shape [D, 1, K] on this CUDA device")
    return _Temporal.apply(raw.contiguous(), *(w.to(raw.dtype).contiguous() for w in weights))


# Weighted values and depth scores ------------------------------------------------------------


@triton.jit
def _values_fwd(Values, W, Out, M: tl.constexpr, D: tl.constexpr,
                C: tl.constexpr, Q: tl.constexpr, BLOCK: tl.constexpr):
    # Adapt xHC's pointer-tuple read to BTNC and the reference BF16 boundaries.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    q = tl.program_id(1)
    row = i // D
    acc = tl.full((BLOCK,), 0, tl.float32)
    for c in tl.static_range(C):
        v = tl.load(Values[c] + i, i < M*D, other=0).to(tl.float32)
        w = tl.load(W + (q*C+c)*M+row, row < M, other=0).to(tl.float32)
        product = (w*v).to(tl.bfloat16).to(tl.float32)
        acc = (acc+product).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + q*M*D+i, acc, i < M*D)


@triton.jit
def _values_dx(Grad, W, Outputs, M: tl.constexpr, D: tl.constexpr,
               C: tl.constexpr, Q: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    row = i // D
    for c in tl.static_range(C):
        acc = tl.full((BLOCK,), 0, tl.float32)
        for q in tl.static_range(Q):
            g = tl.load(Grad+q*M*D+i, i < M*D, other=0).to(tl.float32)
            w = tl.load(W+(q*C+c)*M+row, row < M, other=0).to(tl.float32)
            acc += (g*w).to(tl.bfloat16).to(tl.float32)
        tl.store(Outputs[c]+i, acc, i < M*D)


@triton.jit
def _values_dw(Values, Grad, Out, M: tl.constexpr, D: tl.constexpr,
               C: tl.constexpr, Q: tl.constexpr, BD: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0)*ROWS + tl.arange(0, ROWS)
    q = tl.program_id(1)
    d = tl.arange(0, BD)
    mask = (row[:, None] < M) & (d[None, :] < D)
    g = tl.load(Grad+(q*M+row[:, None])*D+d[None, :], mask, other=0).to(tl.float32)
    for c in tl.static_range(C):
        v = tl.load(Values[c]+row[:, None]*D+d[None, :], mask, other=0).to(tl.float32)
        product = (g*v).to(tl.bfloat16).to(tl.float32)
        tl.store(Out+(q*C+c)*M+row, tl.sum(product, 1), row < M)


class _CompletedValues(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weights, *sources):
        weights = weights.contiguous()
        q, c = weights.shape[:2]
        d = sources[0].shape[-1]
        m = sources[0].numel() // d
        out = sources[0].new_empty((q, *sources[0].shape))
        _values_fwd[(triton.cdiv(m*d, 1024), q)](
            sources, weights, out, m, d, c, q, 1024, num_warps=4, enable_fp_fusion=False)
        ctx.save_for_backward(weights, *sources)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        weights, *sources = ctx.saved_tensors
        sources = tuple(sources)
        grad = grad.contiguous()
        q, c = weights.shape[:2]
        d = sources[0].shape[-1]
        m = sources[0].numel() // d
        dw = torch.empty_like(weights)
        dx = tuple(torch.empty_like(source) for source in sources)
        _values_dx[(triton.cdiv(m*d, 1024),)](
            grad, weights, dx, m, d, c, q, 1024, num_warps=4, enable_fp_fusion=False)
        _values_dw[(triton.cdiv(m, 4), q)](
            sources, grad, dw, m, d, c, q, triton.next_power_of_2(d), 4,
            num_warps=4, enable_fp_fusion=False)
        return dw, *dx


def completed_values(weights, sources):
    return _CompletedValues.apply(weights, *sources)


@triton.jit
def _msar_logits_fwd_kernel(
    SRC_PTRS, Q_PTR, LOGITS, RSTD,
    M, EPS,
    C: tl.constexpr, Q: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fused MSAR depth scoring without stacking keys: reads each source[c, m, n, :] ONCE across all Q queries."""
    pid_mn = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    n = pid_mn % 4
    pid_m = pid_mn // 4
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    if isinstance(SRC_PTRS, tl.tuple):
        src_ptr = SRC_PTRS[0]
        for j in tl.static_range(1, C):
            src_ptr = tl.where(j == c, SRC_PTRS[j], src_ptr)
        src_ptr = tl.multiple_of(src_ptr, 8)
    else:
        src_ptr = tl.load(SRC_PTRS + c).to(tl.pointer_type(tl.bfloat16))
    ss = tl.zeros((ROWS,), dtype=tl.float32)
    d0 = tl.zeros((ROWS,), dtype=tl.float32); d1 = tl.zeros((ROWS,), dtype=tl.float32)
    d2 = tl.zeros((ROWS,), dtype=tl.float32); d3 = tl.zeros((ROWS,), dtype=tl.float32)
    d4 = tl.zeros((ROWS,), dtype=tl.float32); d5 = tl.zeros((ROWS,), dtype=tl.float32)
    d6 = tl.zeros((ROWS,), dtype=tl.float32); d7 = tl.zeros((ROWS,), dtype=tl.float32)

    for col0 in range(0, D, BD):
        cols = col0 + tl.arange(0, BD)
        cmask = cols < D
        mask = live[:, None] & cmask[None, :]
        v = tl.load(src_ptr + (rows[:, None] * 4 + n) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        ss += tl.sum(v * v, axis=1)
        if Q >= 1:
            d0 += tl.sum(v * tl.load(Q_PTR + (0 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :], axis=1)
        if Q >= 2:
            d1 += tl.sum(v * tl.load(Q_PTR + (1 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :], axis=1)
        if Q >= 3:
            d2 += tl.sum(v * tl.load(Q_PTR + (2 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :], axis=1)
        if Q >= 4:
            d3 += tl.sum(v * tl.load(Q_PTR + (3 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :], axis=1)
        if Q >= 5:
            d4 += tl.sum(v * tl.load(Q_PTR + (4 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :], axis=1)
        if Q >= 6:
            d5 += tl.sum(v * tl.load(Q_PTR + (5 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :], axis=1)
        if Q >= 7:
            d6 += tl.sum(v * tl.load(Q_PTR + (6 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :], axis=1)
        if Q >= 8:
            d7 += tl.sum(v * tl.load(Q_PTR + (7 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :], axis=1)

    rstd = tl.rsqrt(ss * (1.0 / D) + EPS)
    # RSTD: [C, M, 4]; LOGITS: [Q, C, M, 4]
    tl.store(RSTD + (c * M + rows) * 4 + n, rstd, mask=live)
    stride_q = C * M * 4
    base_cm = (c * M + rows) * 4 + n
    if Q >= 1: tl.store(LOGITS + 0 * stride_q + base_cm, d0 * rstd, mask=live)
    if Q >= 2: tl.store(LOGITS + 1 * stride_q + base_cm, d1 * rstd, mask=live)
    if Q >= 3: tl.store(LOGITS + 2 * stride_q + base_cm, d2 * rstd, mask=live)
    if Q >= 4: tl.store(LOGITS + 3 * stride_q + base_cm, d3 * rstd, mask=live)
    if Q >= 5: tl.store(LOGITS + 4 * stride_q + base_cm, d4 * rstd, mask=live)
    if Q >= 6: tl.store(LOGITS + 5 * stride_q + base_cm, d5 * rstd, mask=live)
    if Q >= 7: tl.store(LOGITS + 6 * stride_q + base_cm, d6 * rstd, mask=live)
    if Q >= 8: tl.store(LOGITS + 7 * stride_q + base_cm, d7 * rstd, mask=live)


@triton.jit
def _msar_key_bwd_kernel(
    SRC_PTRS, Q_PTR, DLOGITS, RSTD, DSRC_PTRS, DQ_PTR,
    M, C: tl.constexpr, Q: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fused key/query RMSNorm backward adding key grad directly into DSRC[c] without saving stacked FP32 keys."""
    pid_mn = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    n = pid_mn % 4
    pid_m = pid_mn // 4
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M

    src_ptr = tl.load(SRC_PTRS + c).to(tl.pointer_type(tl.bfloat16))
    dsrc_ptr = tl.load(DSRC_PTRS + c).to(tl.pointer_type(tl.bfloat16))
    rstd = tl.load(RSTD + (c * M + rows) * 4 + n, mask=live, other=0.0)[:, None]
    stride_q = C * M * 4
    base_cm = (c * M + rows) * 4 + n

    dl0 = tl.load(DLOGITS + 0 * stride_q + base_cm, mask=live, other=0.0)[:, None] if Q >= 1 else 0.0
    dl1 = tl.load(DLOGITS + 1 * stride_q + base_cm, mask=live, other=0.0)[:, None] if Q >= 2 else 0.0
    dl2 = tl.load(DLOGITS + 2 * stride_q + base_cm, mask=live, other=0.0)[:, None] if Q >= 3 else 0.0
    dl3 = tl.load(DLOGITS + 3 * stride_q + base_cm, mask=live, other=0.0)[:, None] if Q >= 4 else 0.0
    dl4 = tl.load(DLOGITS + 4 * stride_q + base_cm, mask=live, other=0.0)[:, None] if Q >= 5 else 0.0
    dl5 = tl.load(DLOGITS + 5 * stride_q + base_cm, mask=live, other=0.0)[:, None] if Q >= 6 else 0.0
    dl6 = tl.load(DLOGITS + 6 * stride_q + base_cm, mask=live, other=0.0)[:, None] if Q >= 7 else 0.0
    dl7 = tl.load(DLOGITS + 7 * stride_q + base_cm, mask=live, other=0.0)[:, None] if Q >= 8 else 0.0

    dot_dk_k = tl.zeros((ROWS,), dtype=tl.float32)
    for col0 in range(0, D, BD):
        cols = col0 + tl.arange(0, BD)
        cmask = cols < D
        mask = live[:, None] & cmask[None, :]
        v = tl.load(src_ptr + (rows[:, None] * 4 + n) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        k = v * rstd
        dk = tl.zeros((ROWS, BD), dtype=tl.float32)
        if Q >= 1:
            dk += dl0 * tl.load(Q_PTR + (0 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            tl.atomic_add(DQ_PTR + (0 * 4 + n) * D + cols, tl.sum(dl0 * k, axis=0), mask=cmask)
        if Q >= 2:
            dk += dl1 * tl.load(Q_PTR + (1 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            tl.atomic_add(DQ_PTR + (1 * 4 + n) * D + cols, tl.sum(dl1 * k, axis=0), mask=cmask)
        if Q >= 3:
            dk += dl2 * tl.load(Q_PTR + (2 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            tl.atomic_add(DQ_PTR + (2 * 4 + n) * D + cols, tl.sum(dl2 * k, axis=0), mask=cmask)
        if Q >= 4:
            dk += dl3 * tl.load(Q_PTR + (3 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            tl.atomic_add(DQ_PTR + (3 * 4 + n) * D + cols, tl.sum(dl3 * k, axis=0), mask=cmask)
        if Q >= 5:
            dk += dl4 * tl.load(Q_PTR + (4 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            tl.atomic_add(DQ_PTR + (4 * 4 + n) * D + cols, tl.sum(dl4 * k, axis=0), mask=cmask)
        if Q >= 6:
            dk += dl5 * tl.load(Q_PTR + (5 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            tl.atomic_add(DQ_PTR + (5 * 4 + n) * D + cols, tl.sum(dl5 * k, axis=0), mask=cmask)
        if Q >= 7:
            dk += dl6 * tl.load(Q_PTR + (6 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            tl.atomic_add(DQ_PTR + (6 * 4 + n) * D + cols, tl.sum(dl6 * k, axis=0), mask=cmask)
        if Q >= 8:
            dk += dl7 * tl.load(Q_PTR + (7 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            tl.atomic_add(DQ_PTR + (7 * 4 + n) * D + cols, tl.sum(dl7 * k, axis=0), mask=cmask)
        dot_dk_k += tl.sum(dk * k, axis=1)

    mean_dk_k = (dot_dk_k * (1.0 / D))[:, None]
    for col0 in range(0, D, BD):
        cols = col0 + tl.arange(0, BD)
        cmask = cols < D
        mask = live[:, None] & cmask[None, :]
        off = (rows[:, None] * 4 + n) * D + cols[None, :]
        v = tl.load(src_ptr + off, mask=mask, other=0.0).to(tl.float32)
        k = v * rstd
        dk = tl.zeros((ROWS, BD), dtype=tl.float32)
        if Q >= 1: dk += dl0 * tl.load(Q_PTR + (0 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
        if Q >= 2: dk += dl1 * tl.load(Q_PTR + (1 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
        if Q >= 3: dk += dl2 * tl.load(Q_PTR + (2 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
        if Q >= 4: dk += dl3 * tl.load(Q_PTR + (3 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
        if Q >= 5: dk += dl4 * tl.load(Q_PTR + (4 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
        if Q >= 6: dk += dl5 * tl.load(Q_PTR + (5 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
        if Q >= 7: dk += dl6 * tl.load(Q_PTR + (6 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
        if Q >= 8: dk += dl7 * tl.load(Q_PTR + (7 * 4 + n) * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
        dv_k = rstd * (dk - k * mean_dk_k)
        prev = tl.load(dsrc_ptr + off, mask=mask, other=0.0).to(tl.float32)
        tl.store(dsrc_ptr + off, (prev + dv_k).to(tl.bfloat16), mask=mask)


class _FastMsarScores(torch.autograd.Function):
    """Fused MSAR depth scores `(weights, lse)` directly from BF16 sources (zero stacked FP32 keys!)."""

    @staticmethod
    def forward(ctx, queries, eps: float, *sources):
        q_c = queries.float().contiguous()
        srcs = tuple(s if s.is_contiguous() else s.contiguous() for s in sources)
        c_cnt = len(srcs)
        b, t, _, d = srcs[0].shape
        m = b * t
        q_cnt = q_c.shape[0]

        src_ptrs = _ptr_tensor(srcs, srcs[0].device)
        logits = torch.empty((q_cnt, c_cnt, m, 4), device=srcs[0].device, dtype=torch.float32)
        rstd = torch.empty((c_cnt, m, 4), device=srcs[0].device, dtype=torch.float32)
        rows, bd = 4, (256 if d >= 256 else 128)
        _msar_logits_fwd_kernel[(triton.cdiv(m, rows) * 4, c_cnt)](
            src_ptrs, q_c, logits, rstd, m, float(eps),
            C=c_cnt, Q=q_cnt, D=d, ROWS=rows, BD=bd, num_warps=4,
        )
        maximum = logits.amax(1, keepdim=True)
        exps = (logits - maximum).exp()
        denom = exps.sum(1, keepdim=True)
        weights = (exps / denom).view(q_cnt, c_cnt, b, t, 4)
        lse = (maximum + denom.log()).squeeze(1).view(q_cnt, b, t, 4)

        ctx.q_dtype = queries.dtype
        ctx.save_for_backward(q_c, weights, rstd, *srcs)
        return weights.to(srcs[0].dtype), lse

    @staticmethod
    def backward(ctx, g_weights, g_lse):
        q_c, weights, rstd, *srcs = ctx.saved_tensors
        c_cnt = len(srcs)
        b, t, _, d = srcs[0].shape
        m = b * t
        q_cnt = q_c.shape[0]

        w_f = weights.view(q_cnt, c_cnt, m, 4)
        if g_weights is not None:
            gw = g_weights.float().reshape(q_cnt, c_cnt, m, 4)
            dl = w_f * (gw - (w_f * gw).sum(dim=1, keepdim=True))
        else:
            dl = torch.zeros_like(w_f)
        if g_lse is not None:
            dl = dl + w_f * g_lse.float().reshape(q_cnt, 1, m, 4)
        dl = dl.contiguous()

        src_ptrs = _ptr_tensor(srcs, srcs[0].device)
        d_srcs = tuple(torch.zeros_like(s) for s in srcs)
        dsrc_ptrs = _ptr_tensor(d_srcs, srcs[0].device)
        d_q = torch.zeros_like(q_c)
        rows, bd = 4, (256 if d >= 256 else 128)
        _msar_key_bwd_kernel[(triton.cdiv(m, rows) * 4, c_cnt)](
            src_ptrs, q_c, dl, rstd, dsrc_ptrs, d_q, m,
            C=c_cnt, Q=q_cnt, D=d, ROWS=rows, BD=bd, num_warps=4,
        )
        return (d_q.to(ctx.q_dtype), None, *d_srcs)


@triton.jit
def _normalize(S, W, P, LSE, M, C: tl.constexpr, BC: tl.constexpr, BLOCK: tl.constexpr):
    q = tl.program_id(1)
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BC)
    off = (q * C + col[:, None]) * M + row[None, :]
    mask = (row[None, :] < M) & (col[:, None] < C)
    z = tl.load(S + off, mask, -float('inf'))
    maximum = tl.max(z, 0)
    num = tl.exp(z - maximum[None, :])
    denom = tl.sum(num, 0)
    p = num / denom[None, :]
    tl.store(P + off, p, mask)
    tl.store(W + off, p, mask)
    tl.store(LSE + q * M + row, maximum + tl.log(denom), row < M)


@triton.jit
def _mix_values(V, W, Y, M, D: tl.constexpr, C: tl.constexpr, Q: tl.constexpr,
                BQ: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BD + tl.arange(0, BD)
    q = tl.program_id(2) * BQ + tl.arange(0, BQ)
    off = row * D + cols
    acc = tl.zeros((BQ, BD), tl.float32)
    for c in tl.static_range(C):
        v = tl.load(V[c] + off, cols < D, 0.).to(tl.float32)
        w = tl.load(W + (q * C + c) * M + row, q < Q, 0.).to(tl.float32)
        acc = _bf(acc + _bf(v[None, :] * w[:, None]))
    tl.store(Y + q[:, None] * M * D + off[None, :], acc,
             (q[:, None] < Q) & (cols[None, :] < D))


@triton.jit
def _dweights(V, G, DW, M, D: tl.constexpr, C: tl.constexpr, Q: tl.constexpr,
              BQ: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BD)
    q = tl.program_id(1) * BQ + tl.arange(0, BQ)
    off = row * D + cols
    g = tl.load(G + q[:, None] * M * D + off[None, :], (q[:, None] < Q) & (cols[None, :] < D), 0.)
    for c in tl.static_range(C):
        v = tl.load(V[c] + off, cols < D, 0.)
        dw = tl.sum(_bf(v[None, :].to(tl.float32) * g.to(tl.float32)), 1)
        tl.store(DW + (q * C + c) * M + row, dw, q < Q)


@triton.jit
def _score_grad(P, DW, GLSE, DL, M, C: tl.constexpr, BC: tl.constexpr, BLOCK: tl.constexpr):
    q = tl.program_id(1)
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, BC)
    off = (q * C + col[:, None]) * M + row[None, :]
    mask = (row[None, :] < M) & (col[:, None] < C)
    p = tl.load(P + off, mask, 0.)
    dw = tl.load(DW + off, mask, 0.).to(tl.float32)
    gl = tl.load(GLSE + q * M + row, row < M, 0.)
    dl = p * (dw - tl.sum(p * dw, 0)[None, :] + gl[None, :])
    tl.store(DL + off, dl, mask)


@triton.jit
def _sources(V, W, R, S, G, DL, QRY, DV, M, D: tl.constexpr, C: tl.constexpr,
             Q: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BD + tl.arange(0, BD)
    off = row * D + cols
    for c in tl.static_range(C):
        r = tl.load(R + c * M + row)
        dv = tl.zeros((BD,), tl.float32)
        dk = tl.zeros((BD,), tl.float32)
        dot = tl.full((), 0., tl.float32)
        for q in tl.static_range(Q):
            idx = (q * C + c) * M + row
            g = tl.load(G + q * M * D + off, cols < D, 0.).to(tl.float32)
            qry = tl.load(QRY + (q * 4 + row % 4) * D + cols, cols < D, 0.)
            w = 1. if C == 1 else tl.load(W + idx).to(tl.float32)
            ds = tl.load(DL + idx)
            dv += _bf(w * g)
            dk += ds * qry
            dot += ds * tl.load(S + idx)
        v = tl.load(V[c] + off, cols < D, 0.).to(tl.float32)
        dx = r * (dk - (dot / D) * r * v)
        tl.store(DV[c] + off, _bf(dv) + _bf(dx), cols < D)


@triton.jit
def _queries(V, DL, R, DQ, M, D: tl.constexpr, C: tl.constexpr, Q: tl.constexpr,
             BM: tl.constexpr, BD: tl.constexpr, GROUP: tl.constexpr):
    # One partial per (source, stream, token chunk). Split the coefficients
    # into two BF16 components before the tensor-core reduction.
    c = tl.program_id(2) // 4
    n = tl.program_id(2) % 4
    p = V[0]
    for i in tl.static_range(1, C):
        p = tl.where(c == i, V[i], p)
    p = tl.multiple_of(p, 8)
    cols = tl.program_id(0) * BD + tl.arange(0, BD)
    chunk = tl.program_id(1)
    q = tl.arange(0, 16)
    acc = tl.zeros((16, BD), tl.float32)
    for i in range(GROUP):
        row = ((chunk * GROUP + i) * BM + tl.arange(0, BM)) * 4 + n
        idx = c * M + row
        r = tl.load(R + idx, row < M, 0.)
        ds = tl.load(DL + q[:, None] * C * M + idx[None, :],
                     (q[:, None] < Q) & (row[None, :] < M), 0.) * r[None, :]
        v = tl.load(p + row[:, None] * D + cols[None, :], (row[:, None] < M) & (cols[None, :] < D), 0.)
        hi = ds.to(tl.bfloat16)
        lo = (ds - hi.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(lo, v, acc=acc)
        acc = tl.dot(hi, v, acc=acc)
    o = (((chunk * C + c) * Q + q) * 4 + n) * D
    tl.store(DQ + o[:, None] + cols[None, :], acc, (q[:, None] < Q) & (cols[None, :] < D))


def _rebuild_value(weights, sources):
    """Rebuild exactly one query with the forward kernel and the same BF16 weights."""
    d = sources[0].size(-1)
    m = sources[0].numel() // d
    out = torch.empty_like(sources[0])
    _mix_values[(m, triton.cdiv(d, 512), 1)](
        tuple(sources), weights, out, m, d, len(sources), 1, 1, 512, num_warps=4)
    return out


class _BatchRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, eps, return_weights, *v):
        q, _, d = query.shape
        b, t = v[0].shape[:2]
        m = 4*b*t
        c = len(v)
        x = query.float().contiguous()
        s = x.new_empty((q, c, m))
        r = x.new_empty((c, m))
        _msar_logits_fwd_kernel[(triton.cdiv(b*t, 4)*4, c)](
            v, x, s, r, b*t, eps, c, q, d, 4, 256, num_warps=4)
        # The embedding is the only completed source in the first group.
        # All queries retrieve exactly that value. Each unbound slice stays
        # contiguous and the score is the log normalizer.
        if c == 1:
            # The custom backward owns the expanded read's gradient.
            # Drop the view history before returning it so graph replay
            # can refill the input after backward. Saving v still checks
            # for mutations between forward and backward.
            out = v[0].unsqueeze(0).expand(q, -1, -1, -1, -1).detach()
            ctx.save_for_backward(x, r, s, None, None, *v)
            return out, s.view(q, b, t, 4)
        p = torch.empty_like(s)
        w = torch.empty_like(s, dtype=torch.bfloat16)
        lse = x.new_empty((q, b, t, 4))
        _normalize[(triton.cdiv(m, 128), q)](s, w, p, lse, m, c, triton.next_power_of_2(c), 128)
        out = v[0].new_empty((q, b, t, 4, d))
        _mix_values[(m, triton.cdiv(d, 256), triton.cdiv(q, 4))](
            v, w, out, m, d, c, q, 4, 256, num_warps=4)
        ctx.save_for_backward(x, r, s, p, w, *v)
        if return_weights:
            # HPre can rebuild a single retrieved row from the rounded weights.
            # Gradients still flow through out and lse only.
            ctx.mark_non_differentiable(w)
            ctx.set_materialize_grads(False)
            return out, lse, w
        return out, lse

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, dlse, _unused=None):
        x, r, s, p, w, *values = ctx.saved_tensors
        v = tuple(values)
        q, c, m = s.shape
        d = x.size(-1)
        if dy is None:
            dy = v[0].new_zeros((q, *v[0].shape))
        if dlse is None:
            dlse = s.new_zeros((q, m))
        dy = dy.contiguous()
        dv = tuple(torch.empty_like(t) for t in v)
        if c == 1:
            dl = dlse.contiguous().view(q, 1, m)
        else:
            dw = torch.empty_like(w)
            dl = torch.empty_like(s)
            _dweights[(m, triton.cdiv(q, 2))](v, dy, dw, m, d, c, q, 2, triton.next_power_of_2(d), num_warps=4)
            _score_grad[(triton.cdiv(m, 128), q)](p, dw, dlse.contiguous(), dl, m, c, triton.next_power_of_2(c), 128)
        _sources[(m, triton.cdiv(d, 512))](v, w, r, s, dy, dl, x, dv, m, d, c, q, 512, num_warps=4)
        chunks = triton.cdiv(m // 4, 512)
        dq = x.new_empty((chunks*c, q, 4, d))
        _queries[(triton.cdiv(d, 64), chunks, c*4)](v, dl, r, dq, m, d, c, q, 64, 64, 8, num_warps=4)
        return dq.sum(0), None, None, *dv


# Partial merge and HPre ----------------------------------------------------------------------


if HAS_TRITON:
    @triton.jit
    def _msar_merge_score_fwd_kernel(
        P_PTR, Q_PTR, LSE_PTR, WP_PTR, RSTD_PTR, SCORE_PTR,
        M, EPS, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        live = rows < M
        ss = tl.zeros((ROWS,), dtype=tl.float32)
        dot0 = tl.zeros((ROWS,), dtype=tl.float32)
        dot1 = tl.zeros((ROWS,), dtype=tl.float32)
        dot2 = tl.zeros((ROWS,), dtype=tl.float32)
        dot3 = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            cmask = cols < D
            mask = live[:, None] & cmask[None, :]
            p = tl.load(P_PTR + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            ss += tl.sum(p * p, axis=1)
            q0 = tl.load(Q_PTR + 0 * D + cols, mask=cmask, other=0.0).to(tl.float32)
            q1 = tl.load(Q_PTR + 1 * D + cols, mask=cmask, other=0.0).to(tl.float32)
            q2 = tl.load(Q_PTR + 2 * D + cols, mask=cmask, other=0.0).to(tl.float32)
            q3 = tl.load(Q_PTR + 3 * D + cols, mask=cmask, other=0.0).to(tl.float32)
            dot0 += tl.sum(p * q0[None, :], axis=1)
            dot1 += tl.sum(p * q1[None, :], axis=1)
            dot2 += tl.sum(p * q2[None, :], axis=1)
            dot3 += tl.sum(p * q3[None, :], axis=1)
        rstd = tl.rsqrt(ss * (1.0 / D) + EPS)
        tl.store(RSTD_PTR + rows, rstd, mask=live)
        lse0 = tl.load(LSE_PTR + rows * 4 + 0, mask=live, other=0.0)
        lse1 = tl.load(LSE_PTR + rows * 4 + 1, mask=live, other=0.0)
        lse2 = tl.load(LSE_PTR + rows * 4 + 2, mask=live, other=0.0)
        lse3 = tl.load(LSE_PTR + rows * 4 + 3, mask=live, other=0.0)
        tl.store(WP_PTR + rows * 4 + 0, tl.sigmoid(dot0 * rstd - lse0), mask=live)
        tl.store(SCORE_PTR + rows * 4 + 0, dot0 * rstd, mask=live)
        tl.store(WP_PTR + rows * 4 + 1, tl.sigmoid(dot1 * rstd - lse1), mask=live)
        tl.store(SCORE_PTR + rows * 4 + 1, dot1 * rstd, mask=live)
        tl.store(WP_PTR + rows * 4 + 2, tl.sigmoid(dot2 * rstd - lse2), mask=live)
        tl.store(SCORE_PTR + rows * 4 + 2, dot2 * rstd, mask=live)
        tl.store(WP_PTR + rows * 4 + 3, tl.sigmoid(dot3 * rstd - lse3), mask=live)
        tl.store(SCORE_PTR + rows * 4 + 3, dot3 * rstd, mask=live)

    @triton.jit
    def _msar_merge_blend_fwd_kernel(
        RET_PTR, P_PTR, WP_PTR, OUT_PTR,
        M, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        cols = pid_d * BD + tl.arange(0, BD)
        live = rows < M
        mask = live[:, None] & (cols < D)[None, :]
        p = tl.load(P_PTR + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        for n in tl.static_range(4):
            wp = tl.load(WP_PTR + rows * 4 + n, mask=live, other=0.0)[:, None]
            off = (rows[:, None] * 4 + n) * D + cols[None, :]
            ret = tl.load(RET_PTR + off, mask=mask, other=0.0).to(tl.float32)
            out = _bf(_bf(1.0 - wp) * ret) + _bf(_bf(wp) * p)
            tl.store(OUT_PTR + off, out.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _msar_merge_bwd_reduce_kernel(
        GO_PTR, RET_PTR, P_PTR, WP_PTR, DPL_PTR, DLSE_PTR,
        M, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        n = tl.program_id(1)
        live = rows < M
        j = rows * 4 + n
        wp = tl.load(WP_PTR + j, mask=live, other=0.)
        dw_p = tl.zeros((ROWS,), tl.float32)
        dw_c = tl.zeros((ROWS,), tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            off = j[:, None] * D + cols[None, :]
            p = tl.load(P_PTR + rows[:, None] * D + cols[None, :], mask, 0.).to(tl.float32)
            ret = tl.load(RET_PTR + off, mask, 0.).to(tl.float32)
            g = tl.load(GO_PTR + off, mask, 0.).to(tl.float32)
            dw_p += tl.sum(_bf(g * p), 1)
            dw_c += tl.sum(_bf(g * ret), 1)
        # The oracle rounds each gradient before softmax backward.
        ds = (_bf(dw_p) - _bf(dw_c)) * wp * (1. - wp)
        tl.store(DPL_PTR + j, ds, live)
        tl.store(DLSE_PTR + j, -ds, live)

    @triton.jit
    def _merge_dquery(P, DS, R, DQ, M, D: tl.constexpr, BM: tl.constexpr,
                      BD: tl.constexpr, GROUP: tl.constexpr):
        chunk = tl.program_id(1)
        cols = tl.program_id(0) * BD + tl.arange(0, BD)
        n = tl.arange(0, 16)
        acc = tl.zeros((16, BD), tl.float32)
        for i in range(GROUP):
            row = (chunk * GROUP + i) * BM + tl.arange(0, BM)
            r = tl.load(R + row, row < M, 0.)
            ds = tl.load(DS + n[:, None] + row[None, :] * 4,
                         (n[:, None] < 4) & (row[None, :] < M), 0.) * r[None, :]
            v = tl.load(P + row[:, None] * D + cols[None, :],
                        (row[:, None] < M) & (cols[None, :] < D), 0.)
            hi = ds.to(tl.bfloat16)
            acc = tl.dot((ds - hi.to(tl.float32)).to(tl.bfloat16), v, acc=acc)
            acc = tl.dot(hi, v, acc=acc)
        tl.store(DQ + (chunk * 4 + n[:, None]) * D + cols[None, :], acc,
                 (n[:, None] < 4) & (cols[None, :] < D))

    @triton.jit
    def _msar_merge_bwd_scatter_kernel(
        GO_PTR, P_PTR, Q_PTR, WP_PTR, RSTD_PTR, DPL_PTR, SCORE_PTR,
        DRET_PTR, DP_PTR,
        M, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        cols = pid_d * BD + tl.arange(0, BD)
        live = rows < M
        cmask = cols < D
        mask = live[:, None] & cmask[None, :]

        p = tl.load(P_PTR + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD_PTR + rows, mask=live, other=0.0)[:, None]
        k = p * rstd

        dp = tl.zeros((ROWS, BD), dtype=tl.float32)
        for n in tl.static_range(4):
            wp = tl.load(WP_PTR + rows * 4 + n, mask=live, other=0.0)[:, None]
            dpl = tl.load(DPL_PTR + rows * 4 + n, mask=live, other=0.0)[:, None]
            qn = tl.load(Q_PTR + n * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            off = (rows[:, None] * 4 + n) * D + cols[None, :]
            g = tl.load(GO_PTR + off, mask=mask, other=0.0).to(tl.float32)
            tl.store(DRET_PTR + off, _bf(1.0 - wp) * g, mask=mask)
            # dot(dkey, key) = dscore * score per stream. Round each
            # stream's contribution before summing the expanded partial.
            score = tl.load(SCORE_PTR + rows * 4 + n, live, 0.)[:, None]
            dx = rstd * (dpl * qn - k * (dpl * score / D))
            dp += _bf(_bf(_bf(wp) * g) + _bf(dx))
        tl.store(DP_PTR + rows[:, None] * D + cols[None, :], dp.to(tl.bfloat16), mask=mask)


def _merge_inputs(retrieved, completed_lse, query, partial, eps):
    ret_c = retrieved if retrieved.is_contiguous() else retrieved.contiguous()
    p_c = partial if partial.is_contiguous() else partial.contiguous()
    lse_c = completed_lse.float().contiguous()
    q_c = query.float().contiguous()
    b, t, _, d = ret_c.shape
    m = b * t

    wp = torch.empty((m, 4), device=p_c.device, dtype=torch.float32)
    rstd = torch.empty(m, device=p_c.device, dtype=torch.float32)
    rows, bd = 4, (256 if d >= 256 else 128)
    scores = torch.empty_like(wp)
    _msar_merge_score_fwd_kernel[(triton.cdiv(m, rows),)](
        p_c, q_c, lse_c, wp, rstd, scores, m, float(eps),
        D=d, ROWS=rows, BD=bd, num_warps=4,
    )
    return ret_c, p_c, q_c, wp, rstd, scores


def _blend(ret_c, p_c, wp):
    d = p_c.size(-1)
    m = p_c.numel() // d
    rows, bd = 4, (256 if d >= 256 else 128)
    out = torch.empty_like(ret_c)
    _msar_merge_blend_fwd_kernel[(triton.cdiv(m, rows), triton.cdiv(d, bd))](
        ret_c, p_c, wp, out, m, D=d, ROWS=rows, BD=bd, num_warps=4,
    )
    return out


def _merge_backward(g_out, ret_c, p_c, q_c, wp, rstd, scores):
    go_c = g_out if g_out.is_contiguous() else g_out.contiguous()
    b, t, _, d = ret_c.shape
    m = b * t

    dpl = torch.empty((m, 4), device=p_c.device, dtype=torch.float32)
    dlse = torch.empty((m, 4), device=p_c.device, dtype=torch.float32)
    chunks = triton.cdiv(m, 256)
    partial_dq = q_c.new_empty((chunks, 4, d))
    dret = torch.empty_like(ret_c)
    dp = torch.empty_like(p_c)

    rows, bd = 4, (256 if d >= 256 else 128)
    _msar_merge_bwd_reduce_kernel[(triton.cdiv(m, rows), 4)](
        go_c, ret_c, p_c, wp, dpl, dlse, m,
        D=d, ROWS=rows, BD=bd, num_warps=4,
    )
    _merge_dquery[(triton.cdiv(d, 64), chunks)](
        p_c, dpl, rstd, partial_dq, m, d, 64, 64, 4, num_warps=4)
    dq = partial_dq.sum(0)
    _msar_merge_bwd_scatter_kernel[(triton.cdiv(m, rows), triton.cdiv(d, bd))](
        go_c, p_c, q_c, wp, rstd, dpl, scores, dret, dp, m,
        D=d, ROWS=rows, BD=bd, num_warps=4,
    )
    return dret, dlse.view(b, t, 4), dq, dp


class _FastMsarMergePartial(torch.autograd.Function):
    @staticmethod
    def forward(ctx, retrieved, completed_lse, query, partial, eps: float):
        state = _merge_inputs(retrieved, completed_lse, query, partial, eps)
        ctx.save_for_backward(*state)
        return _blend(state[0], state[1], state[3])

    @staticmethod
    @once_differentiable
    def backward(ctx, g_out):
        return (*_merge_backward(g_out, *ctx.saved_tensors), None)


@triton.jit
def _mix(X, A, B, RAW, R, G, Y, INV, H, D: tl.constexpr, BD: tl.constexpr,
         FINAL: tl.constexpr, EPS: tl.constexpr):
    m = tl.program_id(0)
    cols = tl.arange(0, BD)
    a = _bf(tl.load(A))
    # Compute the four-stream RMS from the values already needed to mix.
    streams = ()
    ss = tl.zeros((BD,), tl.float32)
    for i in tl.static_range(4):
        v = tl.load(X + (m * 4 + i) * D + cols, cols < D, 0.).to(tl.float32)
        ss += v * v
        streams += (v,)
    ms = tl.sum(ss, 0) / (4 * D)
    r = tl.rsqrt(tl.where(ms > 0., ms, 1.))
    tl.store(R + m, r)
    h = tl.full((BD,), 0., tl.float32)
    for i in tl.static_range(4):
        j = m * 4 + i
        proj = tl.load(RAW + j).to(tl.float32)
        gate = tl.sigmoid(proj * r * a + _bf(tl.load(B + i)))
        tl.store(G + j, gate)
        h += gate * streams[i]
    inv = tl.rsqrt(tl.sum(h * h, 0) / D + EPS)
    tl.store(INV + m, inv)
    tl.store(Y + m * D + cols, h * inv, cols < D)
    if FINAL:
        tl.store(H + m * D + cols, h, cols < D)


@triton.jit
def _backward_mix(X, A, RAW, R, G, INV, DY, DH, DX, GPROJ, COEFF, DAB,
                  D: tl.constexpr, BD: tl.constexpr, FINAL: tl.constexpr):
    m = tl.program_id(0)
    cols = tl.arange(0, BD)
    idx = m * D + cols
    # Rebuild the FP32 prenorm output from the same four streams used
    # for gate gradients. Only the row statistics have to survive forward.
    streams = ()
    h = tl.zeros((BD,), tl.float32)
    for i in tl.static_range(4):
        j = m * 4 + i
        x = tl.load(X + j * D + cols, cols < D, 0.).to(tl.float32)
        streams += (x,)
        h += tl.load(G + j) * x
    inv = tl.load(INV + m)
    y = h * inv
    dy = tl.load(DY + idx, cols < D, 0.)
    dh = (dy - y * (tl.sum(y * dy, 0) / D)) * inv
    if FINAL:
        dh += tl.load(DH + idx, cols < D, 0.)
    a = _bf(tl.load(A))
    r = tl.load(R + m)
    da = tl.full((), 0., tl.float32)
    for i in tl.static_range(4):
        j = m * 4 + i
        gate = tl.load(G + j)
        dz = tl.sum(streams[i] * dh, 0) * gate * (1. - gate)
        da += dz * tl.load(RAW + j).to(tl.float32) * r
        tl.store(DAB + 5 * m + i, dz)
        tl.store(GPROJ + j, dz * a * r)
        tl.store(DX + j * D + cols, dh * gate, cols < D)
    tl.store(DAB + 5 * m + 4, da)
    tl.store(COEFF + m, da * a * r * r / (4 * D))


@triton.jit
def _backward_projection(X, W, G, COEFF, DX, DW, M, K: tl.constexpr,
                         BM: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr):
    cols = tl.program_id(0) * BK + tl.arange(0, BK)
    chunk = tl.program_id(1)
    rc = tl.arange(0, 16)
    mask = (cols[:, None] < K) & (rc[None, :] < 4)
    off = cols[:, None] * 4 + rc[None, :]
    w = tl.load(W + off, mask, 0.).to(tl.bfloat16)
    dw = tl.full((BK, 16), 0., tl.float32)
    for i in range(GROUP):
        rows = (chunk * GROUP + i) * BM + tl.arange(0, BM)
        valid = (rows[:, None] < M) & (cols[None, :] < K)
        pos = rows[:, None] * K + cols[None, :]
        dg = tl.load(G + rows[:, None] * 4 + rc[None, :],
                     (rows[:, None] < M) & (rc[None, :] < 4), 0.)
        x = tl.load(X + pos, valid, 0.)
        dw = tl.dot(tl.trans(x), dg, acc=dw)
        dx = tl.dot(dg, tl.trans(w))
        coeff = tl.load(COEFF + rows, rows < M, 0.)
        direct = tl.load(DX + pos, valid, 0.).to(tl.float32)
        adj = _bf(dx) - _bf(x.to(tl.float32) * coeff[:, None])
        tl.store(DX + pos, _bf(direct + _bf(adj)), valid)
    tl.store(DW + chunk * K * 4 + off, dw, mask)


class _HPre(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, alpha, bias, final, lse, q, partial, recipe):
        # Keep the inputs and scalar interpolation data only. The same
        # rounded blend is cheap to reconstruct during backward.
        if partial is None:
            state = (x,)
        else:
            state = _merge_inputs(x, lse, q, partial, 1e-6)
            x = _blend(state[0], state[1], state[3])
        b, t, _, d = x.shape
        m = b * t
        # Match the oracle's cuBLAS reduction and BF16 rounding. A different
        # split-K schedule can amplify errors in the scalar gate gradient.
        proj = x.view(m, 4 * d) @ w.bfloat16()
        r = x.new_empty(m, dtype=torch.float32)
        gates = torch.empty_like(proj, dtype=torch.float32)
        y = gates.new_empty((b, t, d))
        inv = torch.empty_like(r)
        raw = torch.empty_like(y) if final else None
        _mix[(m,)](x, alpha, bias, proj, r, gates, y, inv, raw, d, triton.next_power_of_2(d),
                    final, torch.finfo(torch.float32).eps, num_warps=4)
        # Never retain a query view into the full [Q,B,T,4,D] output in
        # recompute mode. The input storage and weights are shared with the
        # depth read. Saving them here also preserves autograd version checks.
        ctx.recipe_size = 0 if recipe is None else len(recipe)
        if recipe is not None:
            state = (*recipe, *state[1:])
        ctx.save_for_backward(w, alpha, proj, r, gates, inv, *state)
        return y, raw

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, dh):
        w, alpha, proj, r, gates, inv, *state = ctx.saved_tensors
        if ctx.recipe_size:
            cv = _rebuild_value(state[0], state[1:ctx.recipe_size])
            state = [cv, *state[ctx.recipe_size:]]
        x = state[0] if len(state) == 1 else _blend(state[0], state[1], state[3])
        m, d = r.numel(), x.size(-1)
        dx = torch.empty_like(x)
        g = torch.empty_like(proj, dtype=torch.bfloat16)
        coeff = torch.empty_like(r)
        dab = gates.new_empty((m, 5))
        _backward_mix[(m,)](x, alpha, proj, r, gates, inv, dy.contiguous(),
                             dh.contiguous() if dh is not None else None, dx, g, coeff, dab,
                             d, triton.next_power_of_2(d), dh is not None, num_warps=4)
        chunks = triton.cdiv(m, 128)
        partials = gates.new_empty((chunks, 4*d, 4))
        _backward_projection[(triton.cdiv(4*d, 64), chunks)](
            x, w, g, coeff, dx, partials, m, 4*d, 32, 64, 4, num_warps=4)
        ab = dab.sum(0).bfloat16()
        dlse = dq = dp = None
        if len(state) > 1:
            dx, dlse, dq, dp = _merge_backward(dx, *state)
        return dx, partials.sum(0).bfloat16(), ab[4:], ab[:4], None, dlse, dq, dp, None


def hpre_norm(layer, x, final=False, *, lse=None, partial=None, _recipe=None):
    """Read four streams and return FP32 prenorm output under BF16 autocast.

    Use with FP32 DepthRead parameters and BF16 streams. The optional raw
    output is needed only for the final residual addition.
    """
    if (x.ndim != 4 or x.size(2) != 4 or not x.is_cuda or x.dtype != torch.bfloat16
            or x.device.index != torch.cuda.current_device() or x.numel() >= (1 << 31)
            or not x.is_contiguous() or not x.numel() or x.size(-1) > 8192):
        raise ValueError("expected contiguous BF16 CUDA [B, T, 4, D] input")
    if partial is not None and (partial.shape != (*x.shape[:2], x.size(-1))
                                or partial.device != x.device or partial.dtype != x.dtype
                                or lse is None or lse.shape != x.shape[:-1] or lse.device != x.device):
        raise ValueError("expected a shared partial and one log normalizer per stream")
    if (layer.proj_pre.shape != (4 * x.size(-1), 4) or layer.bias_pre.shape != (4,)
            or layer.alpha_pre.shape != (1,) or layer.query.shape != (4, x.size(-1))
            or any(p.device != x.device or p.dtype != torch.float32 or not p.is_contiguous() for p in layer.parameters())):
        raise ValueError("expected matching contiguous FP32 DepthRead parameters")
    if _recipe is not None:
        weights, *sources = _recipe
        if (not 2 <= len(sources) <= 8 or weights.shape != (len(sources), x.numel() // x.size(-1))
                or any(s.shape != x.shape for s in sources)
                or any(s.dtype != x.dtype or s.device != x.device or not s.is_contiguous() for s in _recipe)):
            raise ValueError("expected matching MSAR sources and BF16 weights for one query")
    return _HPre.apply(x, layer.proj_pre, layer.alpha_pre, layer.bias_pre, final, lse, layer.query, partial, _recipe)


# Ordered reductions and temporal filter layouts ----------------------------------------------


@triton.jit
def _row_reduce(acc, BR: tl.constexpr):
    # Each warp owns 32 four-element vectors. Match the contiguous sum
    # reduction by merging vector elements in order, then adjacent lanes.
    even, odd = tl.split(tl.reshape(acc, (BR, 32, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    x = ((a + b) + c) + d
    for j in tl.static_range(5):
        x0, x1 = tl.split(tl.reshape(x, (BR, 16 >> j, 2)))
        x = x0 + x1
    return tl.reshape(x, (BR,))


@triton.jit
def _row_dot(X, Y, OUT, M, D: tl.constexpr, BR: tl.constexpr, MODE: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    acc = tl.full((BR, 128), 0.0, tl.float32)
    for j in range((D + 127) // 128):
        col = j * 128 + tl.arange(0, 128)
        index = rows[:, None] * D + col[None, :]
        x = tl.load(X + index, (rows < M)[:, None] & (col < D)[None, :], 0.0).to(tl.float32)
        if MODE != 1:
            acc += x * x
        else:
            g = tl.load(
                Y + (rows[:, None] // 4) * D + col[None, :], (rows < M)[:, None] & (col < D)[None, :], 0.0
            )
            acc += g * x
    val = _row_reduce(acc, BR)
    if MODE != 1:
        val *= 1.0 / D
        if MODE == 2:
            val = tl.rsqrt(val + 1e-6)
    tl.store(OUT + rows, val, rows < M)


def _dot(x, y=None, mode=0):
    # Modes select the mean square, gate derivative, or inverse RMS.
    d = x.size(-1)
    m = x.numel() // d
    out = x.new_empty(x.shape[:-1], dtype=torch.float32)
    _row_dot[(triton.cdiv(m, 4),)](x, y, out, m, d, 4, mode, num_warps=4, enable_fp_fusion=False)
    return out


@triton.jit
def _scale(P, R, Key, D: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BD + tl.arange(0, BD)
    off = row * D + col
    p = tl.load(P + off, col < D, 0.0).to(tl.float32)
    tl.store(Key + off, p * tl.load(R + row), col < D)


@triton.jit
def _halves(x, LOG: tl.constexpr, BD: tl.constexpr):
    for i in tl.static_range(LOG):
        a, b = tl.split(tl.permute(tl.reshape(x, (2, 1 << (LOG - 1 - i), BD)), (1, 2, 0)))
        x = a + b
    return tl.reshape(x, (BD,))


@triton.jit
def _round_taps(W4, W8, W12, O4, O8, O12, Transposed, Vectors, D: tl.constexpr):
    off = tl.program_id(0) * 512 + tl.arange(0, 512)
    for i in tl.static_range(3):
        mask = off < (4 + 4 * i) * D
        w = tl.load((W4, W8, W12)[i] + off, mask, 0.0)
        tl.store((O4, O8, O12)[i] + off, w, mask)
        if Transposed is not None:
            width = (i + 1) * 4
            k = 2 * i * (i + 1) + off % width
            col = off // width
            tl.store(Transposed + k * D + col, w, mask)
            if Vectors is not None:
                index = ((k // 4) * (D // 2) + col // 2) * 8 + (k % 4) * 2 + col % 2
                tl.store(Vectors + index, w, mask)


def _tap_weights(x, taps, transposed=None, vectors=None):
    # One launch for all branches. Each rounded weight serves many time
    # tiles in forward and in the ordered input gradient.
    taps = tuple(taps)
    if len(taps) != 3 or any(
        w.device != x.device or w.shape != (x.shape[-1], 1, k) or not w.is_contiguous()
        for k, w in zip((4, 8, 12), taps)
    ):
        return tuple(w.bfloat16().contiguous() for w in taps)
    if all(w.dtype == torch.bfloat16 for w in taps):
        return taps
    weights = tuple(torch.empty_like(w, dtype=torch.bfloat16) for w in taps)
    _round_taps[(triton.cdiv(x.shape[-1] * 12, 512),)](
        *taps, *weights, transposed, vectors, x.shape[-1], num_warps=4
    )
    return weights


# Shared history replay -----------------------------------------------------------------------


@triton.jit
def _packed_madd(x, y, z):
    return tl.inline_asm_elementwise(
        "{ .reg .b32 prod; mul.rn.bf16x2 prod, $1, $2; add.rn.bf16x2 $0, prod, $3; }",
        "=r,r,r,r",
        [x, y, z],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _hist_mix(V, W, Out, M, C: tl.constexpr, Q: tl.constexpr, BD: tl.constexpr):
    # Each word stores two neighboring BF16 channels. Visit the sources
    # in order and reuse each word across all queries in this block.
    row = tl.program_id(0) // (768 // BD)
    off = tl.program_id(0) * BD + tl.arange(0, BD)
    acc = ()
    for j in tl.static_range(Q):
        acc += (tl.full((BD,), 0, tl.int32),)
    for i in tl.static_range(C):
        v = tl.load(V[i] + off)
        nxt = ()
        for j in tl.static_range(Q):
            w = tl.load(W + (j * C + i) * M + row).to(tl.uint16, bitcast=True).to(tl.int32)
            pair = w | (w << 16)
            nxt += (_packed_madd(v, pair, acc[j]),)
        acc = nxt
    for j in tl.static_range(Q):
        tl.store(Out + j * M * 768 + off, acc[j])


def _paired_values(sources, weights):
    q, c = weights.shape[:2]
    rows = sources[0].numel() // 1536
    out = weights.new_empty((q, *sources[0].shape))
    _hist_mix[(rows * 6,)](
        tuple(x.view(torch.int32) for x in sources),
        weights,
        out.view(torch.int32),
        rows,
        c,
        q,
        128,
        num_warps=1,
    )
    return out


class _BlockReplay:
    """A single group's reconstruction inputs. The cache is empty in forward."""

    def __init__(self, tensors, index, cache):
        self.tensors = tensors
        self.index = index
        self.cache = cache


def _history_inputs(ctx, history):
    if isinstance(history, _BlockReplay):
        ctx.replay_slot = (history.cache, history.index)
        return history.tensors
    ctx.replay_slot = None
    return history


def _restore_history(ctx, weights, sources):
    if ctx.replay_slot is None:
        return _rebuild_value(weights, sources)
    if len(sources) == 1:
        return sources[0]
    # A retained graph can be differentiated multiple times, even concurrently.
    # Scope the temporary to this backward pass and its consuming CUDA stream.
    cache, index = ctx.replay_slot
    key = (torch._C._current_graph_task_id(), torch.cuda.current_stream(weights.device).cuda_stream)
    if key not in cache:
        values = _paired_values(sources, weights)
        cache[key] = dict(enumerate(values.unbind(0)))
        # A partial backward can skip some readers. Release their unused
        # entries on graph completion as well.
        torch.autograd.Variable._execution_engine.queue_callback(lambda: cache.pop(key, None))
    value = cache[key].pop(index)
    if not cache[key]:
        del cache[key]
    return value


# Live four-stream reads with explicit BF16 rounding ------------------------------------------


def _key(p, r):
    y = torch.empty_like(p, dtype=torch.float32)
    d = p.size(-1)
    _scale[(r.numel(), triton.cdiv(d, 512))](p, r, y, d, 512, num_warps=4)
    return y


@triton.jit
def _ordered_sum(x, LOG: tl.constexpr, BR: tl.constexpr):
    parts = (x,)
    for j in tl.static_range(LOG):
        nxt = ()
        for i in tl.static_range(1 << j):
            lo, hi = tl.split(tl.permute(tl.reshape(parts[i], (BR, 2, 1 << (LOG - 1 - j))), (0, 2, 1)))
            nxt += (lo, hi)
        parts = nxt
    acc = tl.full((BR, 1), 0.0, tl.float32)
    for i in tl.static_range(1 << LOG):
        acc += parts[i]
    return tl.reshape(acc, (BR,))


@triton.jit
def _live_score(P, Q, R, LSE, A, M, T, SB, ST, SN, BR: tl.constexpr):
    # For a 1536-wide stream the reference GEMV uses three 512-element
    # partials. Preserve all 16 serial FMA chains and their final order.
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    stream = tl.program_id(1)
    pos = row * 4 + stream
    r = tl.load(R + pos, row < M, 0.0)
    out = tl.full((BR, 16), 0.0, tl.float32)
    lane = tl.arange(0, 16)
    for j in tl.static_range(3):
        acc = tl.full((BR, 16), 0.0, tl.float32)
        for i in tl.static_range(32):
            col = j * 512 + i * 16 + lane
            v = tl.load(P + pos[:, None] * 1536 + col[None, :], (row < M)[:, None], 0.0).to(tl.float32)
            q = tl.load(Q + stream * 1536 + col)
            acc = tl.fma(v * r[:, None], q[None, :], acc)
        out += acc
    score = _ordered_sum(out, 4, BR)
    lse = tl.load(LSE + (row // T) * SB + (row % T) * ST + stream * SN, row < M, 0.0)
    mx = tl.maximum(score, lse)
    e0 = libdevice.exp(lse - mx)
    e1 = libdevice.exp(score - mx)
    den = e0 + e1
    tl.store(A + pos, tl.div_rn(e0, den), row < M)
    tl.store(A + M * 4 + pos, tl.div_rn(e1, den), row < M)


def _partial_attention(p, q, r, lse):
    b, t, n, d = p.shape
    if d != 1536 or b * t not in (2048, 4096, 8192, 12288, 16384) or not q.is_contiguous():
        score = torch.einsum("nk,btnk->btn", q, _key(p, r))
        return torch.stack((lse, score)).softmax(0)
    attn = q.new_empty((2, b, t, n))
    _live_score[(triton.cdiv(b * t, 8), 4)](
        p, q, r, lse, attn, b * t, t, *lse.stride(), 8, num_warps=1, enable_fp_fusion=False
    )
    return attn


@triton.jit
def _live_dq_parts(
    P, R, DS, Tmp, M: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, U: tl.constexpr,
    STRIDE_EIGHT: tl.constexpr,
):
    n = tl.program_id(1)
    j = tl.program_id(2)
    col = tl.program_id(0) * BD + tl.arange(0, BD)
    a = tl.full((BD,), 0.0, tl.float32)
    for i in range(M // (8 * U)):
        for u in tl.static_range(U):
            if STRIDE_EIGHT:
                row = (i * U + u) * 8 + j
            else:
                row = (i // (64 // U)) * 512 + j * 64 + (i % (64 // U)) * U + u
            pos = row * 4 + n
            x = tl.load(P + pos * D + col).to(tl.float32)
            r = tl.load(R + pos)
            ds = tl.load(DS + pos)
            a = tl.fma(ds, x * r, a)
    tl.store(Tmp + (j * 4 + n) * D + col, a)


@triton.jit
def _live_dq_finish(Tmp, DQ, D: tl.constexpr, BD: tl.constexpr):
    j = tl.arange(0, 8)
    col = tl.program_id(0) * BD + tl.arange(0, BD)
    t = tl.load(Tmp + j[:, None] * 4 * D + col[None, :])
    tl.store(DQ + col, _halves(t, 3, BD))


def _live_dq(p, r, ds):
    bd, u = 32, 16
    b, t, n, d = p.shape
    m = b * t
    if d != 1536 or m not in (2048, 4096, 8192, 12288, 16384) or not ds.is_contiguous():
        return torch.einsum("btn,btnk->nk", ds, _key(p, r))
    # SM80 assigns consecutive rows to eight lanes at every supported length.
    # SM90 only does so at 4096 tokens, otherwise it interleaves 64-row runs.
    stride_eight = m == 4096 or torch.cuda.get_device_capability(p.device) == (8, 0)
    part = ds.new_empty((8, n, d))
    dq = ds.new_empty((n, d))
    _live_dq_parts[(d // bd, n, 8)](
        p, r, ds, part, m, d, bd, u, stride_eight, num_warps=1, enable_fp_fusion=False
    )
    _live_dq_finish[(n * d // 64,)](part, dq, d, 64, num_warps=2, enable_fp_fusion=False)
    return dq


@triton.jit
def _live_blend(V, P, A, Z, M, D: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BD + tl.arange(0, BD)
    off = row * D + col
    v = tl.load(V + off, col < D, 0.0).to(tl.float32)
    p = tl.load(P + off, col < D, 0.0).to(tl.float32)
    wc = _bf(tl.load(A + row))
    wp = _bf(tl.load(A + M + row))
    tl.store(Z + off, _bf(wc * v) + _bf(wp * p), col < D)


def _live_mix(v, p, a):
    if p is None:
        return v
    z = torch.empty_like(v)
    d = v.size(-1)
    m = v.numel() // d
    _live_blend[(m, triton.cdiv(d, 512))](v, p, a, z, m, d, 512, num_warps=4, enable_fp_fusion=False)
    return z


@triton.jit
def _agg_pre(Z, MS, RAW, Alpha, Bias, Inv, G, Y, R, D: tl.constexpr):
    # F.rms_norm uses the FP32 input epsilon before the BF16 sublayer.
    # Preserve the four-stream sum and the exact 128-lane reduction tree.
    row = tl.program_id(0) + tl.arange(0, 1)
    ms = tl.load(MS + row)
    inv = tl.rsqrt(tl.where(ms > 0.0, ms, 1.0))
    tl.store(Inv + row, inv)
    alpha = _bf(tl.load(Alpha))
    gates = ()
    for k in tl.static_range(4):
        offset = row * 4 + k
        raw = tl.load(RAW + offset).to(tl.float32)
        bias = _bf(tl.load(Bias + k))
        gate = tl.div_rn(tl.full((1,), 1.0, tl.float32), 1.0 + libdevice.exp(-(raw * inv * alpha + bias)))
        tl.store(G + offset, gate)
        gates += (gate,)
    acc = tl.full((1, 128), 0.0, tl.float32)
    parts = ()
    for j in tl.static_range(D // 512):
        col = j * 512 + tl.arange(0, 512)
        h = tl.full((1, 512), 0.0, tl.float32)
        for k in tl.static_range(4):
            pos = row * 4 + k
            z = tl.load(Z + pos[:, None] * D + col[None, :]).to(tl.float32)
            h += gates[k][:, None] * z
        parts += (h,)
        acc = _sq_lanes(h, acc, 128)
    r = libdevice.rsqrt(tl.div_rn(_block_tree(acc, 128), D * 1.0) + 1.1920928955078125e-7)
    tl.store(R + row, r)
    for j in tl.static_range(D // 512):
        col = j * 512 + tl.arange(0, 512)
        tl.store(Y + row[:, None] * D + col[None, :], parts[j] * r[:, None])


def _aggregate_norm(z, ms, raw, alpha, bias):
    g = ms.new_empty(raw.shape)
    inv = torch.empty_like(ms)
    b, t, n, d = z.shape
    vr = g.new_empty((b * t,))
    y = z.new_empty((b, t, d))
    _agg_pre[(b * t,)](z, ms, raw, alpha, bias, inv, g, y, vr, d, num_warps=4, enable_fp_fusion=False)
    return y, vr, inv, g


@triton.jit
def _agg(Z, G, H, D: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BD + tl.arange(0, BD)
    h = tl.zeros((BD,), tl.float32)
    for i in tl.static_range(4):
        x = tl.load(Z + (row * 4 + i) * D + col, col < D, 0.0).to(tl.float32)
        h += tl.load(G + row * 4 + i) * x
    tl.store(H + row * D + col, h, col < D)


@triton.jit
def _grad_z(Z, G, DH, PROJ, DM, DZ, D: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BD + tl.arange(0, BD)
    off = row * D + col
    z = tl.load(Z + off, col < D, 0.0).to(tl.float32)
    dh = tl.load(DH + (row // 4) * D + col, col < D, 0.0)
    proj = tl.load(PROJ + off, col < D, 0.0).to(tl.float32)
    direct = _bf(dh * tl.load(G + row))
    adj = _bf(proj + _bf((z * 2.0) * tl.load(DM + row // 4)))
    tl.store(DZ + off, direct + adj, col < D)


@triton.jit
def _grad_streams(P, Q, R, DS, DM, A, DZ, DV, DP, M, D: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BD + tl.arange(0, BD)
    off = row * D + col
    p = tl.load(P + off, col < D, 0.0).to(tl.float32)
    q = tl.load(Q + (row % 4) * D + col, col < D, 0.0)
    dz = tl.load(DZ + off, col < D, 0.0).to(tl.float32)
    dx = (q * tl.load(DS + row)) * tl.load(R + row) + (2.0 * p) * tl.load(DM + row)
    tl.store(DV + off, dz * _bf(tl.load(A + row)), col < D)
    tl.store(DP + off, _bf(dx) + _bf(dz * _bf(tl.load(A + M + row))), col < D)


@triton.jit
def _partial_rms_grad(P, Q, DS, DR, M, D: tl.constexpr, BR: tl.constexpr):
    # The einsum adjoint is [stream, feature, token] in memory. Its sum
    # accumulates four partials per lane at stride 32, then combines lanes.
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    ds = tl.load(DS + rows, rows < M, 0.0)
    acc = tl.full((BR, 128), 0.0, tl.float32)
    for j in range((D + 127) // 128):
        col = j * 128 + tl.arange(0, 128)
        valid = (rows < M)[:, None] & (col < D)[None, :]
        p = tl.load(P + rows[:, None] * D + col[None, :], valid, 0.0).to(tl.float32)
        q = tl.load(Q + (rows[:, None] % 4) * D + col[None, :], valid, 0.0)
        acc += (ds[:, None] * q) * p
    lanes = tl.permute(tl.reshape(acc, (BR, 4, 32)), (0, 2, 1))
    dr = _row_reduce(tl.reshape(lanes, (BR, 128)), BR)
    tl.store(DR + rows, dr, rows < M)


def _partial_dr(p, q, ds):
    d = p.size(-1)
    if d < 32 or d >= 8192 or p.shape[0] * p.shape[1] == 1:
        dk = (ds.reshape(-1, 4).T[:, None, :] * q[:, :, None]).permute(2, 0, 1).view_as(p)
        return (dk * p).sum(-1)
    result = torch.empty_like(ds, memory_format=torch.contiguous_format)
    rows = ds.numel()
    _partial_rms_grad[(triton.cdiv(rows, 4),)](
        p, q, ds, result, rows, d, 4, num_warps=4, enable_fp_fusion=False
    )
    return result


@triton.jit
def _blend_rms(V, P, A, Z, MS, M, D: tl.constexpr, BR: tl.constexpr):
    batch = tl.program_id(0) * BR + tl.arange(0, BR)
    acc = tl.full((BR, 128), 0.0, tl.float32)
    for stream in tl.static_range(4):
        row = batch * 4 + stream
        wc = _bf(tl.load(A + row, batch < M, 0.0))
        wp = _bf(tl.load(A + 4 * M + row, batch < M, 0.0))
        for tile in range(D // 128):
            col = tile * 128 + tl.arange(0, 128)
            off = row[:, None] * D + col[None, :]
            valid = (batch < M)[:, None]
            v = tl.load(V + off, valid, 0.0).to(tl.float32)
            p = tl.load(P + off, valid, 0.0).to(tl.float32)
            z = _bf(_bf(wc[:, None] * v) + _bf(wp[:, None] * p))
            tl.store(Z + off, z, valid)
            acc += z * z
    tl.store(MS + batch, _row_reduce(acc, BR) * (1.0 / (4 * D)), batch < M)


@triton.jit
def _wide_blend_rms(V, P, A, Z, MS, M, D: tl.constexpr):
    # Wide rows use sixteen groups of 32 lanes. Reduce the groups before
    # the adjacent-lane tree, matching the order of ATen's vectorized mean.
    row = tl.program_id(0)
    acc = tl.full((2048,), 0.0, tl.float32)
    for j in range(D // 512):
        col = j * 2048 + tl.arange(0, 2048)
        off = row * (4 * D) + col
        v = tl.load(V + off).to(tl.float32)
        if P is not None:
            stream = row * 4 + col // D
            wc = _bf(tl.load(A + stream))
            wp = _bf(tl.load(A + 4 * M + stream))
            p = tl.load(P + off).to(tl.float32)
            z = _bf(_bf(wc * v) + _bf(wp * p))
            tl.store(Z + off, z)
        else:
            z = v
        acc += z * z
    even, odd = tl.split(tl.reshape(acc, (16, 32, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    y = ((a + b) + c) + d
    for i in tl.static_range(4):
        hi, lo = tl.split(tl.permute(tl.reshape(y, (2, 8 >> i, 32)), (1, 2, 0)))
        y = hi + lo
    for i in tl.static_range(5):
        left, right = tl.split(tl.reshape(y, (16 >> i, 2)))
        y = left + right
    # Keep the one-element block intact on Triton versions without rank-zero blocks.
    tl.store(MS + row + tl.arange(0, 1), y * (1.0 / (4 * D)))


def _merge_and_rms(v, p, attn):
    """Accumulate the HPre mean square while writing the merged BF16 streams."""
    d = v.shape[-1]
    rows = v.shape[0] * v.shape[1]
    if 2048 <= d <= 4096 and d % 512 == 0 and rows >= 16:
        out = v if p is None else torch.empty_like(v)
        ms = v.new_empty((rows, 1), dtype=torch.float32)
        _wide_blend_rms[(rows,)](v, p, attn, out, ms, rows, d, num_warps=8, enable_fp_fusion=False)
        return out, ms
    if d >= 2048 or rows < 16:
        z = _live_mix(v, p, attn)
        return z, z.view(-1, 4 * d).float().square().mean(-1, keepdim=True)
    if p is None or d % 128:
        z = _live_mix(v, p, attn)
        return z, _dot(z.view(-1, 4 * d)).view(-1, 1)
    out = torch.empty_like(v)
    ms = attn.new_empty((rows, 1))
    _blend_rms[(triton.cdiv(rows, 4),)](
        v, p, attn, out, ms, rows, d, 4, num_warps=4, enable_fp_fusion=False
    )
    return out, ms


@triton.jit
def _blend_gate_grad(V, P, A, DH, Z, DG, M, D: tl.constexpr, BR: tl.constexpr):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    acc = tl.full((BR, 128), 0.0, tl.float32)
    wc = _bf(tl.load(A + row, row < M, 0.0))
    wp = _bf(tl.load(A + M + row, row < M, 0.0))
    for j in range((D + 127) // 128):
        col = j * 128 + tl.arange(0, 128)
        off = row[:, None] * D + col[None, :]
        mask = (row < M)[:, None] & (col < D)[None, :]
        v = tl.load(V + off, mask, 0.0).to(tl.float32)
        p = tl.load(P + off, mask, 0.0).to(tl.float32)
        z = _bf(_bf(wc[:, None] * v) + _bf(wp[:, None] * p))
        tl.store(Z + off, z, mask)
        dh = tl.load(DH + (row[:, None] // 4) * D + col[None, :], mask, 0.0)
        acc += dh * z
    tl.store(DG + row, _row_reduce(acc, BR), row < M)


@triton.jit
def _grad_z_weights(Z, G, DH, PROJ, DM, DZ, V, P, DW, M, D: tl.constexpr, BR: tl.constexpr):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    av = tl.full((BR, 128), 0.0, tl.float32)
    ap = tl.full((BR, 128), 0.0, tl.float32)
    g = tl.load(G + row, row < M, 0.0)
    dm = tl.load(DM + row // 4, row < M, 0.0)
    for j in range((D + 127) // 128):
        col = j * 128 + tl.arange(0, 128)
        off = row[:, None] * D + col[None, :]
        mask = (row < M)[:, None] & (col < D)[None, :]
        z = tl.load(Z + off, mask, 0.0).to(tl.float32)
        dh = tl.load(DH + (row[:, None] // 4) * D + col[None, :], mask, 0.0)
        proj = tl.load(PROJ + off, mask, 0.0).to(tl.float32)
        direct = _bf(dh * g[:, None])
        adj = _bf(proj + _bf((z * 2.0) * dm[:, None]))
        dz = _bf(direct + adj)
        tl.store(DZ + off, dz, mask)
        v = tl.load(V + off, mask, 0.0).to(tl.float32)
        p = tl.load(P + off, mask, 0.0).to(tl.float32)
        av += _bf(v * dz)
        ap += _bf(p * dz)
    tl.store(DW + row, _bf(_row_reduce(av, BR)), row < M)
    tl.store(DW + M + row, _bf(_row_reduce(ap, BR)), row < M)


def _mix_gate(v, p, attn, dh):
    br = 2
    m = v.numel() // v.shape[-1]
    d = v.shape[-1]
    if p is None:
        return v, _dot(v, dh, 1).view(-1, 4)
    z = torch.empty_like(v)
    dg = dh.new_empty((m // 4, 4))
    _blend_gate_grad[(triton.cdiv(m, br),)](
        v, p, attn, dh, z, dg, m, d, br, num_warps=br, enable_fp_fusion=False
    )
    return z, dg


def _dz_weight(z, g, dh, dx, dm, dz, v, p):
    br = 2
    m = v.numel() // v.shape[-1]
    d = v.shape[-1]
    dw = g.new_empty((2, *v.shape[:-1]))
    _grad_z_weights[(triton.cdiv(m, br),)](
        z, g, dh, dx, dm, dz, v, p, dw, m, d, br, num_warps=br, enable_fp_fusion=False
    )
    return dw


@triton.jit
def _projection_pair(W, base, b0, b1):
    # Each lane loads four packed BF16 pairs for the A fragment. The
    # sparse B fragment selects independent groups of four features.
    # The first and third accumulator registers contain the two useful
    # outputs. A serial sequence of scalar FMAs changes BF16 rounding.
    lane = tl.arange(0, 32)
    a0 = tl.load(W + base + lane)
    a1 = tl.load(W + base + 32 + lane)
    a2 = tl.load(W + base + 64 + lane)
    a3 = tl.load(W + base + 96 + lane)
    x, y = tl.inline_asm_elementwise(
        """
    {
      .reg .f32 dummy1,dummy3,zero;
      mov.f32 zero, 0f00000000;
      mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
          {$0,dummy1,$1,dummy3}, {$2,$3,$4,$5}, {$6,$7}, {zero,zero,zero,zero};
    }
    """,
        constraints="=f,=f,r,r,r,r,r,r",
        args=[a0, a1, a2, a3, b0, b1],
        dtype=(tl.float32, tl.float32),
        is_pure=True,
        pack=1,
    )
    return x, y


@triton.jit
def _projection_rhs(G, token):
    lane = tl.arange(0, 32)
    # Columns 0, 2, 4 and 6 each hold the four coefficients in a disjoint
    # quarter of K=16. The odd columns are zero.
    group = lane // 4
    pos = lane % 4
    value = tl.load(G + token * 2 + pos % 2)
    b0 = tl.where(group == pos // 2 * 2, value, 0)
    b1 = tl.where(group == pos // 2 * 2 + 4, value, 0)
    return b0, b1


@triton.jit
def _project(W, base, b0, b1):
    a, b = _projection_pair(W, base, b0, b1)
    c, d = _projection_pair(W, base + 128, b0, b1)
    return tl.reshape(tl.join(tl.join(a, c), tl.join(b, d)), (1, 128))


@triton.jit
def _packed_index(j):
    g = (j // 8) % 8
    return (
        g * 64 + ((j // 128) % 2) * 32 + ((j // 4) % 2) * 16 + (j // 256) * 8 + ((j // 64) % 2) * 4 + j % 4
    )


@triton.jit
def _pack_projection_weights(W, Full, Packed):
    tile = tl.program_id(0)
    j = tl.arange(0, 512)
    # Each tile contains 128 features with four coefficients each. This
    # matches view(-1,8,2,2,2,2,2,2).permute(0,4,2,5,1,3,6,7).
    # Also produce the plain BF16 matrix consumed by the forward GEMM.
    i = _packed_index(j)
    w = tl.load(W + tile * 512 + i).to(tl.bfloat16)
    tl.store(Full + tile * 512 + i, w)
    tl.store(Packed + tile * 512 + j, w)


def _projection_weights(w):
    w = w.contiguous()
    full = torch.empty_like(w, dtype=torch.bfloat16)
    packed = torch.empty_like(full)
    _pack_projection_weights[(w.numel() // 512,)](w, full, packed, num_warps=2)
    return full, packed.view(torch.int32)


@triton.jit
def _parameter_tiles(Params, i):
    # Trailing CTAs convert the small parameter gradients concurrently
    # with the stream adjoint. No communication across CTAs is required.
    dw, da, db, gw, ga, gb = Params
    col = i * 256 + tl.arange(0, 256)
    tl.store(gw + col, tl.load(dw + col).to(tl.float32))
    if i == 0:
        tl.store(ga, _bf(tl.load(da)))
        j = tl.arange(0, 4)
        tl.store(gb + j, _bf(tl.load(db + j)))


@triton.jit
def _history_only_adjoint(Z, G, DH, PROJ, W, DM, DZ, Params, M, D: tl.constexpr):
    row = tl.program_id(0)
    if row >= M:
        _parameter_tiles(Params, row - M)
        return
    b0, b1 = _projection_rhs(PROJ, row // 4)
    g = tl.load(G + row)
    dm = tl.load(DM + row // 4)
    for tile in tl.static_range(12):
        col = tile * 128 + tl.arange(0, 128)
        pos = row * D + col
        proj = _bf(_project(W, ((row % 4) * D + tile * 128) * 2, b0, b1))
        z = tl.load(Z + pos).to(tl.float32)
        dh = tl.load(DH + (row // 4) * D + col)
        direct = _bf(dh * g)
        adj = _bf(proj + _bf((z[None, :] * 2.0) * dm))
        tl.store(DZ + pos[None, :], direct[None, :] + adj)


@triton.jit
def _live_adj(G, DH, PROJ, W, DM, V, P, A, Q, R, DV, DP, DS, Params, M, D: tl.constexpr, BR: tl.constexpr):
    """One warp keeps the stream and its adjoint until both RMS and softmax gradients are ready."""
    if tl.program_id(0) >= M:
        _parameter_tiles(Params, tl.program_id(0) - M)
        return
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    valid = row < M
    av = tl.full((BR, 128), 0.0, tl.float32)
    ap = tl.full((BR, 128), 0.0, tl.float32)
    g = tl.load(G + row, valid, 0.0)
    dm = tl.load(DM + row // 4, valid, 0.0)
    a0 = tl.load(A + row, valid, 0.0)
    a1 = tl.load(A + M + row, valid, 0.0)
    r = tl.load(R + row, valid, 0.0)
    b0, b1 = _projection_rhs(PROJ, tl.program_id(0) // 4)
    ps = ()
    dzs = ()
    for j in tl.static_range(D // 128):
        col = j * 128 + tl.arange(0, 128)
        off = row[:, None] * D + col[None, :]
        v = tl.load(V + off, valid[:, None], 0.0).to(tl.float32)
        p = tl.load(P + off, valid[:, None], 0.0)
        # Both operands are needed below for the score gradients. Rebuild
        # their weighted sum here to avoid a separate merged-stream read.
        z = _bf(_bf(v * _bf(a0[:, None])) + _bf(p.to(tl.float32) * _bf(a1[:, None])))
        dh = tl.load(DH + (row[:, None] // 4) * D + col[None, :], valid[:, None], 0.0)
        base = ((tl.program_id(0) % 4) * D + j * 128) * 2
        proj = _bf(_project(W, base, b0, b1))
        direct = _bf(dh * g[:, None])
        adj = _bf(proj + _bf((z * 2.0) * dm[:, None]))
        dz = _bf(direct + adj)
        av += _bf(v * dz)
        ap += _bf(p.to(tl.float32) * dz)
        ps += (p,)
        tl.store(DV + off, dz * _bf(a0[:, None]), valid[:, None])
        dzs += ((dz * _bf(a1[:, None])).to(tl.bfloat16),)
    gv = _bf(_row_reduce(av, BR)) * a0
    gp = _bf(_row_reduce(ap, BR)) * a1
    total = gv + gp
    dlse = tl.fma(-a0, total, gv)
    ds = tl.fma(-a1, total, gp)
    tl.store(DS + row, dlse, valid)
    tl.store(DS + row + M, ds, valid)
    acc = tl.full((BR, 128), 0.0, tl.float32)
    for j in tl.static_range(D // 128):
        col = j * 128 + tl.arange(0, 128)
        q = tl.load(Q + (row[:, None] % 4) * D + col[None, :])
        acc += (ds[:, None] * q) * ps[j].to(tl.float32)
    lanes = tl.permute(tl.reshape(acc, (BR, 4, 32)), (0, 2, 1))
    dr = _row_reduce(tl.reshape(lanes, (BR, 128)), BR)
    dms = (-0.5 * dr * ((r * r) * r)) / D
    for j in tl.static_range(D // 128):
        col = j * 128 + tl.arange(0, 128)
        q = tl.load(Q + (row[:, None] % 4) * D + col[None, :])
        dx = (q * ds[:, None]) * r[:, None] + (2.0 * ps[j].to(tl.float32)) * dms[:, None]
        tl.store(DP + row[:, None] * D + col[None, :], _bf(dx) + dzs[j].to(tl.float32), valid[:, None])


def _combined_grad(g, dh, dproj, dm, v, p, a, q, r, w, params):
    br, nw = 1, 1
    d = v.size(-1)
    m = v.numel() // d
    dv, dp, ds = torch.empty_like(v), torch.empty_like(p), torch.empty_like(a)
    _live_adj[(triton.cdiv(m, br) + 4 * d * 4 // 256,)](
        g,
        dh,
        dproj.view(torch.int32),
        w,
        dm,
        v,
        p,
        a,
        q,
        r,
        dv,
        dp,
        ds,
        params,
        m,
        d,
        br,
        num_warps=nw,
        enable_fp_fusion=False,
    )
    dlse, ds = ds.unbind(0)
    return dv, dp, dlse, ds


@triton.jit
def _gate_fwd(MS, RAW, Alpha, Bias, Inv, Gate, M, BR: tl.constexpr):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 4)
    off = row[:, None] * 4 + col[None, :]
    ms = tl.load(MS + row, row < M, 0.0)
    inv = tl.rsqrt(tl.where(ms > 0.0, ms, 1.0))
    raw = tl.load(RAW + off, (row < M)[:, None], 0.0).to(tl.float32)
    a = _bf(tl.load(Alpha))
    b = _bf(tl.load(Bias + col))
    logits = raw * inv[:, None] * a + b[None, :]
    g = tl.div_rn(tl.full((BR, 4), 1.0, tl.float32), 1.0 + libdevice.exp(-logits))
    tl.store(Inv + row, inv, row < M)
    tl.store(Gate + off, g, (row < M)[:, None])


@triton.jit
def _gate_bwd(DG, G, Raw, Inv, A, DL, DA, DM, DProj, M, D: tl.constexpr, BR: tl.constexpr):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    off = row[:, None] * 4 + tl.arange(0, 4)[None, :]
    live = (row < M)[:, None]
    dg = tl.load(DG + off, live, 0.0)
    g = tl.load(G + off, live, 0.0)
    raw = tl.load(Raw + off, live, 0.0).to(tl.float32)
    inv = tl.load(Inv + row, row < M, 0.0)
    dl = dg * (1.0 - g) * g
    scaled = dl * _bf(tl.load(A))
    left, right = tl.split(tl.reshape(scaled * raw, (BR, 2, 2)))
    lo, hi = tl.split(left + right)
    dm = (-0.5 * (lo + hi) * ((inv * inv) * inv)) / (4 * D)
    tl.store(DL + off, dl, live)
    tl.store(DA + off, dl * (raw * inv[:, None]), live)
    tl.store(DM + row, dm, row < M)
    tl.store(DProj + off, scaled * inv[:, None], live)


def _gates(ms, raw, a, b):
    m = raw.shape[0]
    inv = torch.empty_like(ms)
    g = ms.new_empty((m, 4))
    _gate_fwd[(triton.cdiv(m, 128),)](ms, raw, a, b, inv, g, m, 128, num_warps=4, enable_fp_fusion=False)
    return inv, g


def _gate_grad(dg, g, raw, inv, a, d):
    m = dg.shape[0]
    dl, da = torch.empty_like(g), torch.empty_like(g)
    dm, proj = torch.empty_like(inv), torch.empty_like(raw)
    _gate_bwd[(triton.cdiv(m, 128),)](
        dg, g, raw, inv, a, dl, da, dm, proj, m, d, 128, num_warps=4, enable_fp_fusion=False
    )
    return dl.sum(0), da.sum().view(1), dm, proj


@triton.jit
def _recover_pre(V, P, A, G, DY, R, Z, DH, M, D: tl.constexpr):
    # Recreate the three FP32 tiles from the same rounded streams used for
    # HPre. Keep the sum on chip through RMSNorm backward. Only the inverse
    # RMS needs to survive the forward pass.
    row = tl.program_id(0) + tl.arange(0, 1)
    r = tl.load(R + row)
    acc = tl.full((1, 128), 0.0, tl.float32)
    hs = ()
    dys = ()
    for j in tl.static_range(3):
        col = j * 512 + tl.arange(0, 512)
        h = tl.full((1, 512), 0.0, tl.float32)
        for k in tl.static_range(4):
            pos = row * 4 + k
            off = pos[:, None] * D + col[None, :]
            v = tl.load(V + off)
            if P is not None:
                p = tl.load(P + off)
                wc = _bf(tl.load(A + pos))
                wp = _bf(tl.load(A + pos + M * 4))
                z = (_bf(v.to(tl.float32) * wc[:, None]) + _bf(p.to(tl.float32) * wp[:, None])).to(
                    tl.bfloat16
                )
                tl.store(Z + off, z)
            else:
                z = v
            h += tl.load(G + pos)[:, None] * z.to(tl.float32)
        dy = tl.load(DY + row[:, None] * D + col[None, :])
        hs += (h,)
        dys += (dy,)
        acc = _dot_lanes(dy.to(tl.float32), h, tl.broadcast_to(r[:, None], (1, 128)), acc, 128)
    total = _block_tree(acc, 128)
    mult = tl.div_rn(1.0, D * 1.0) * r
    for j in tl.static_range(3):
        col = j * 512 + tl.arange(0, 512)
        sub = hs[j] * r[:, None] * total[:, None]
        f = tl.fma(tl.full((1, 512), D * 1.0, tl.float32), dys[j].to(tl.float32), -sub)
        dh = f * mult[:, None]
        tl.store(DH + row[:, None] * D + col[None, :], dh)


def _pre_and_mix(v, p, attn, g, dy, r):
    b, t, n, d = v.shape
    z = torch.empty_like(v) if p is not None else v
    dh = g.new_empty((b, t, d))
    _recover_pre[(b * t,)](v, p, attn, g, dy, r, z, dh, b * t, d, num_warps=4, enable_fp_fusion=False)
    dg = _dot(z, dh, 1).view(-1, 4)
    return z, dg, dh


class _Live(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, lse, p, q, w, a, b, recipe, prenorm):
        m, t, _, d = v.shape
        r = attn = None
        with torch.autocast("cuda", enabled=False):
            if p is not None:
                r = _dot(p, mode=2)
                attn = _partial_attention(p, q, r, lse)
            z, ms = _merge_and_rms(v, p, attn)
            flat = z.view(-1, 4 * d)
            if (
                d == 1536
                and m * t >= 2048
                and torch.version.hip is None
                and torch.cuda.get_device_capability(v.device)[0] >= 8
            ):
                weight, packed = _projection_weights(w)
            else:
                weight, packed = w.bfloat16(), None
            raw = flat @ weight
            norm_r = None
            if prenorm:
                h, norm_r, inv, g = _aggregate_norm(z, ms, raw, a, b)
            else:
                inv, g = _gates(ms, raw, a, b)
                h = q.new_empty((m, t, d))
                _agg[(m * t, triton.cdiv(d, 512))](z, g, h, d, 512, num_warps=4, enable_fp_fusion=False)
        ctx.n_history = 0
        extra = ()
        if recipe is not None:
            # Keep the inputs that reconstruct these two values. The tensor
            # gradients still flow to v and p through their original edges.
            history, prefix = recipe
            history = _history_inputs(ctx, history)
            ctx.n_history = len(history)
            extra = (*history, *prefix)
            v = None
            if prefix:
                p = None
        ctx.save_for_backward(v, p, q, w, a, r, attn, inv, raw, g, norm_r, packed, *extra)
        return h

    @staticmethod
    @once_differentiable
    def backward(ctx, dh):
        v, p, q, w, a, r, attn, inv, raw, g, norm_r, packed, *extra = ctx.saved_tensors
        if ctx.n_history:
            n = ctx.n_history
            v = _restore_history(ctx, extra[0], extra[1:n])
            if len(extra) > n:
                p = temporal(extra[n], _tap_weights(extra[n], extra[n + 1 :]))
        dh = dh.contiguous()
        if norm_r is not None:
            z, dg, dh = _pre_and_mix(v, p, attn, g, dh, norm_r)
        else:
            z, dg = _mix_gate(v, p, attn, dh)
        b, t, _, d = z.shape
        n = b * t * 4
        db, da, dm, dproj = _gate_grad(dg, g, raw, inv, a, d)
        dw = z.view(-1, 4 * d).T @ dproj
        fuse_proj = packed is not None
        dx = None if fuse_proj else dproj @ w.bfloat16().T
        if fuse_proj:
            gw = torch.empty_like(dw, dtype=torch.float32)
            ga = torch.empty_like(da)
            gb = torch.empty_like(db)
            params = (dw, da, db, gw, ga, gb)
            dw, da, db = gw, ga, gb
        else:
            da, db = da.bfloat16(), db.bfloat16()
        grid = (n, triton.cdiv(d, 512))
        if p is None:
            dz = torch.empty_like(z)
            if fuse_proj:
                _history_only_adjoint[(n + 4 * d * 4 // 256,)](
                    z,
                    g,
                    dh,
                    dproj.view(torch.int32),
                    packed,
                    dm,
                    dz,
                    params,
                    n,
                    d,
                    num_warps=1,
                    enable_fp_fusion=False,
                )
            else:
                _grad_z[grid](z, g, dh, dx, dm, dz, d, 512, num_warps=4, enable_fp_fusion=False)
            return dz, None, None, None, dw, da, db, None, None
        if fuse_proj:
            dv, dp, dlse, ds = _combined_grad(g, dh, dproj, dm, v, p, attn, q, r, packed, params)
        else:
            dz = torch.empty_like(z)
            dweight = _dz_weight(z, g, dh, dx, dm, dz, v, p)
            dlse, ds = torch.ops.aten._softmax_backward_data(dweight, attn, 0, torch.float32).unbind(0)
            dr = _partial_dr(p, q, ds)
            dm = (-0.5 * dr * r.pow(3)) / d
            dv, dp = torch.empty_like(v), torch.empty_like(p)
            _grad_streams[grid](
                p, q, r, ds, dm, attn, dz, dv, dp, n, d, 512, num_warps=4, enable_fp_fusion=False
            )
        with torch.autocast("cuda", enabled=False):
            dq = _live_dq(p, r, ds)
        return dv, dlse, dp, dq, dw, da, db, None, None


def live(layer, cv, cl, partial, *, history=None, raw=None, taps=None, prenorm=False):
    """Merge four writer streams with completed values and apply HPre."""
    if prenorm and cv.size(-1) != 1536:
        raise ValueError("fused HPre normalization requires width 1536")
    recipe = None if history is None else (history, () if taps is None else (raw, *taps))
    # The kernels address each stream and gate by flat offsets. Keep coefficients
    # in FP32 for the score GEMM and the explicit BF16 rounding instructions.
    return _Live.apply(
        cv.contiguous(),
        cl,
        None if partial is None else partial.contiguous(),
        layer.query.float().contiguous(),
        layer.proj_pre,
        layer.alpha_pre.float(),
        layer.bias_pre.float().contiguous(),
        recipe,
        prenorm,
    )

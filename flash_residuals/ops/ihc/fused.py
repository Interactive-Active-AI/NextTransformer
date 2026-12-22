"""Fused Triton kernels for Identity Hyper-Connections (iHC / Hy4)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flash_residuals.ops.mhc.fast import (
    _mhc_bwd_k3_dx_add_dproj_kernel,
    _norm_proj_fwd_1pass_kernel,
    _rstd_only_kernel,
)
from flash_residuals.utils.precision import MAX_ROW, is_cuda_bf16


def can_use_ihc_triton(
    streams: torch.Tensor,
    projection: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    *,
    read_only: bool = False,
) -> bool:
    if not (is_cuda_bf16(streams) and streams.ndim == 4):
        return False
    b, t, n, d = streams.shape
    m = b * t
    maps = 1 if read_only else 2
    c = maps * n
    if n not in (2, 4, 8) or d < 64 or d % 4 != 0 or n * d > MAX_ROW or m == 0:
        return False
    if streams.device.index != torch.cuda.current_device():
        return False
    return (
        projection.device == scales.device == bias.device == streams.device
        and projection.shape == (n * d, c)
        and scales.numel() == maps
        and bias.numel() == c
        and projection.dtype in (torch.float32, torch.bfloat16)
        and scales.dtype in (torch.float32, torch.bfloat16)
        and bias.dtype in (torch.float32, torch.bfloat16)
    )


def can_use_ihc_write_triton(
    streams: torch.Tensor,
    update: torch.Tensor,
    post: torch.Tensor,
) -> bool:
    if not (is_cuda_bf16(streams) and is_cuda_bf16(update) and streams.ndim == 4 and update.ndim == 3):
        return False
    b, t, n, d = streams.shape
    return (
        n in (2, 4, 8)
        and d > 0
        and d % 4 == 0
        and b * t > 0
        and streams.device.index == torch.cuda.current_device()
        and update.device == post.device == streams.device
        and update.shape == (b, t, d)
        and post.shape == (b, t, n)
        and post.dtype in (torch.float32, torch.bfloat16)
    )


@triton.jit
def _ihc_read_mix_fwd_kernel(
    STREAMS, PRE, OUT,
    M, N: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]
    acc = tl.zeros((ROWS, BD), dtype=tl.float32)
    for s in tl.static_range(N):
        w = tl.load(PRE + rows * N + s, mask=live, other=0.0).to(tl.float32)[:, None]
        v = tl.load(STREAMS + (rows[:, None] * N + s) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        acc += w * v
    tl.store(OUT + rows[:, None] * D + cols[None, :], acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _ihc_read_mix_bwd_kernel(
    STREAMS, PRE, G_OUT, D_STREAMS, D_PRE,
    M, N: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M
    if N == 4:
        p0 = tl.load(PRE + rows * 4 + 0, mask=live, other=0.0).to(tl.float32)[:, None]
        p1 = tl.load(PRE + rows * 4 + 1, mask=live, other=0.0).to(tl.float32)[:, None]
        p2 = tl.load(PRE + rows * 4 + 2, mask=live, other=0.0).to(tl.float32)[:, None]
        p3 = tl.load(PRE + rows * 4 + 3, mask=live, other=0.0).to(tl.float32)[:, None]
        dp0 = tl.zeros((ROWS,), dtype=tl.float32); dp1 = tl.zeros((ROWS,), dtype=tl.float32)
        dp2 = tl.zeros((ROWS,), dtype=tl.float32); dp3 = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            g = tl.load(G_OUT + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            dp0 += tl.sum(g * s0, axis=1); dp1 += tl.sum(g * s1, axis=1)
            dp2 += tl.sum(g * s2, axis=1); dp3 += tl.sum(g * s3, axis=1)
            tl.store(D_STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], (p0 * g).to(tl.bfloat16), mask=mask)
            tl.store(D_STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], (p1 * g).to(tl.bfloat16), mask=mask)
            tl.store(D_STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], (p2 * g).to(tl.bfloat16), mask=mask)
            tl.store(D_STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], (p3 * g).to(tl.bfloat16), mask=mask)
        tl.store(D_PRE + rows * 4 + 0, dp0, mask=live); tl.store(D_PRE + rows * 4 + 1, dp1, mask=live)
        tl.store(D_PRE + rows * 4 + 2, dp2, mask=live); tl.store(D_PRE + rows * 4 + 3, dp3, mask=live)
    else:
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            g = tl.load(G_OUT + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            for s in tl.static_range(N):
                ps = tl.load(PRE + rows * N + s, mask=live, other=0.0).to(tl.float32)[:, None]
                vs = tl.load(STREAMS + (rows[:, None] * N + s) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                tl.atomic_add(D_PRE + rows * N + s, tl.sum(g * vs, axis=1), mask=live)
                tl.store(D_STREAMS + (rows[:, None] * N + s) * D + cols[None, :], (ps * g).to(tl.bfloat16), mask=mask)


class FastIhcRead(torch.autograd.Function):
    """Fused iHC (Hy4) read: 1-pass RMSNorm+proj + scalar gating + stream reduction."""

    @staticmethod
    def forward(ctx, streams, projection, scales, bias, gate_eps: float, norm_eps: float, read_only: bool):
        s_c = streams if streams.is_contiguous() else streams.contiguous()
        p_c = projection if projection.is_contiguous() else projection.contiguous()
        b, t, n, d = s_c.shape
        m = b * t
        k_tot = n * d
        maps = 1 if read_only else 2
        c = maps * n
        x2d = s_c.view(m, k_tot)

        rstd = torch.empty(m, device=s_c.device, dtype=torch.float32)
        if m >= 64 and n <= 4:
            raw = torch.empty((m, c), device=s_c.device, dtype=torch.float32)
            _norm_proj_fwd_1pass_kernel[(triton.cdiv(m, 64), 1)](
                x2d, p_c, raw, rstd, m, float(norm_eps),
                K=k_tot, C=c, BM=64, BK=128, BC=max(16, triton.next_power_of_2(c)),
                num_warps=8, num_stages=3,
            )
        else:
            bk = 2048 if k_tot >= 2048 else (1024 if k_tot >= 1024 else 256)
            _rstd_only_kernel[(triton.cdiv(m, 4),)](x2d, rstd, m, float(norm_eps), K=k_tot, ROWS=4, BK=bk)
            p_bf = p_c if p_c.dtype == torch.bfloat16 else p_c.to(torch.bfloat16)
            raw = torch.mm(x2d, p_bf).float()

        normed_logits = (raw * rstd[:, None]).view(m, maps, n)
        sc_f = scales.float().view(maps, 1)
        bi_f = bias.float().view(maps, n)
        sig = torch.sigmoid(normed_logits * sc_f[None, :, :] + bi_f[None, :, :])
        pre = (sig[:, 0, :] + gate_eps).contiguous()
        post = (2.0 * sig[:, 1, :] + gate_eps).view(b, t, n).contiguous() if maps == 2 else None

        out = torch.empty((b, t, d), device=s_c.device, dtype=torch.bfloat16)
        rows, bd = 4, (256 if d >= 256 else 128)
        _ihc_read_mix_fwd_kernel[(triton.cdiv(m, rows), triton.cdiv(d, bd))](
            s_c, pre, out, m, N=n, D=d, ROWS=rows, BD=bd, num_warps=4,
        )

        ctx.read_only = read_only
        ctx.proj_dtype = projection.dtype
        ctx.scales_dtype = scales.dtype
        ctx.scales_shape = scales.shape
        ctx.bias_dtype = bias.dtype
        ctx.bias_shape = bias.shape
        ctx.save_for_backward(s_c, p_c, sc_f, raw, rstd, sig, pre)
        return out, post

    @staticmethod
    def backward(ctx, g_out, g_post):
        s_c, p_c, sc_f, raw, rstd, sig, pre = ctx.saved_tensors
        b, t, n, d = s_c.shape
        m = b * t
        k_tot = n * d
        maps = 1 if ctx.read_only else 2
        c = maps * n

        g_out_c = g_out if (g_out is not None and g_out.is_contiguous()) else (g_out.contiguous() if g_out is not None else torch.zeros((b, t, d), device=s_c.device, dtype=torch.bfloat16))
        d_streams = torch.empty_like(s_c)
        d_pre = torch.empty((m, n), device=s_c.device, dtype=torch.float32) if n == 4 else torch.zeros((m, n), device=s_c.device, dtype=torch.float32)
        rows, bd = 4, (256 if d >= 256 else 128)
        _ihc_read_mix_bwd_kernel[(triton.cdiv(m, rows),)](
            s_c, pre, g_out_c, d_streams, d_pre, m, N=n, D=d, ROWS=rows, BD=bd, num_warps=4,
        )

        # Gating backward in FP32 on tiny [M, maps, n]
        if maps == 1:
            d_act = d_pre.unsqueeze(1)
        else:
            d_post = g_post.float().reshape(m, n) * 2.0 if g_post is not None else torch.zeros((m, n), device=s_c.device, dtype=torch.float32)
            d_act = torch.stack((d_pre, d_post), dim=1)
        d_lin = d_act * sig * (1.0 - sig)  # [M, maps, n]
        d_bias = d_lin.sum(dim=0).view(ctx.bias_shape)
        normed_logits = (raw * rstd[:, None]).view(m, maps, n)
        d_scales = (d_lin * normed_logits).sum(dim=(0, 2)).view(ctx.scales_shape)

        # g_logits = d_lin * scales -> g_scaled = rstd * g_logits; coeff = -rstd^2 / K * sum(g_logits * normed_logits)
        g_logits = (d_lin * sc_f[None, :, :]).view(m, c)
        g_scaled = (g_logits * rstd[:, None]).to(torch.bfloat16).contiguous()
        dot_gl = (g_logits * (raw * rstd[:, None])).sum(dim=-1)
        coeff = (-rstd * rstd * (1.0 / k_tot) * dot_gl).contiguous()

        d_proj_f32 = torch.zeros((k_tot, c), device=s_c.device, dtype=torch.float32)
        bc = max(16, triton.next_power_of_2(c))
        bm, bk, chunk_m = 64, 128, (24 if m >= 4096 else 4)
        _mhc_bwd_k3_dx_add_dproj_kernel[(triton.cdiv(k_tot, bk), triton.cdiv(m, bm * chunk_m))](
            s_c.view(m, k_tot), g_scaled, p_c, coeff, d_streams.view(m, k_tot), d_proj_f32, m,
            K=k_tot, C=c, BM=bm, BK=bk, BC=bc, CHUNK_M=chunk_m, num_warps=4, num_stages=3,
        )
        return (
            d_streams,
            d_proj_f32.to(ctx.proj_dtype),
            d_scales.to(ctx.scales_dtype),
            d_bias.to(ctx.bias_dtype),
            None, None, None,
        )


def ihc_read_fused(
    streams: torch.Tensor,
    projection: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
    *,
    gate_eps: float = 1e-4,
    norm_eps: float = 1e-6,
    read_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    return FastIhcRead.apply(streams, projection, scales, bias, gate_eps, norm_eps, read_only)


def ihc_write_fused(
    streams: torch.Tensor,
    update: torch.Tensor,
    post: torch.Tensor,
) -> torch.Tensor:
    from flash_residuals.ops.gated.fused import FastGatedWrite
    return FastGatedWrite.apply(streams, update, post)

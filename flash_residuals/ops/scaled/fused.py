"""Fused Triton kernels for ReZero (scalar) and LayerScale (per-channel) scaled residual add (+ optional RMSNorm)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flash_residuals.utils.precision import MAX_ROW, is_cuda_bf16


def can_use_scaled_triton(x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor) -> bool:
    if not (is_cuda_bf16(x) and is_cuda_bf16(y) and x.shape == y.shape and x.ndim >= 2):
        return False
    d = x.shape[-1]
    if d < 16 or d > MAX_ROW or x.numel() == 0 or x.device != y.device or x.device != scale.device:
        return False
    if x.device.index != torch.cuda.current_device():
        return False
    if scale.dtype not in (torch.float32, torch.bfloat16):
        return False
    return (scale.numel() == 1 and scale.ndim <= x.ndim) or (scale.ndim == 1 and scale.shape[0] == d)


@triton.jit
def _scaled_add_fwd_kernel(
    X, Y, SCALE, OUT,
    M, D: tl.constexpr, IS_VEC: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    cmask = cols < D
    mask = live[:, None] & cmask[None, :]
    off = rows[:, None] * D + cols[None, :]
    x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(Y + off, mask=mask, other=0.0).to(tl.float32)
    if IS_VEC:
        s = tl.load(SCALE + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
    else:
        s = tl.load(SCALE).to(tl.float32)
    tl.store(OUT + off, (x + s * y).to(tl.bfloat16), mask=mask)


@triton.jit
def _scaled_add_bwd_kernel(
    Y, SCALE, G_OUT, D_Y, D_SCALE,
    M, D: tl.constexpr, IS_VEC: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    cmask = cols < D
    mask = live[:, None] & cmask[None, :]
    off = rows[:, None] * D + cols[None, :]
    y = tl.load(Y + off, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G_OUT + off, mask=mask, other=0.0).to(tl.float32)
    if IS_VEC:
        s = tl.load(SCALE + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
        tl.store(D_Y + off, (g * s).to(tl.bfloat16), mask=mask)
        ds = tl.sum(tl.where(mask, g * y, 0.0), axis=0)
        tl.atomic_add(D_SCALE + cols, ds, mask=cmask)
    else:
        s = tl.load(SCALE).to(tl.float32)
        tl.store(D_Y + off, (g * s).to(tl.bfloat16), mask=mask)
        ds = tl.sum(tl.where(mask, g * y, 0.0))
        tl.atomic_add(D_SCALE, ds)


@triton.jit
def _scaled_add_norm_fwd_kernel(
    X, Y, SCALE, S_OUT, N_OUT, RSTD,
    M, EPS, D: tl.constexpr, IS_VEC: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M
    ss = tl.zeros((ROWS,), dtype=tl.float32)
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        cmask = cols < D
        mask = live[:, None] & cmask[None, :]
        off = rows[:, None] * D + cols[None, :]
        x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(Y + off, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(SCALE + cols, mask=cmask, other=0.0).to(tl.float32)[None, :] if IS_VEC else tl.load(SCALE).to(tl.float32)
        sv = (x + s * y).to(tl.bfloat16)
        tl.store(S_OUT + off, sv, mask=mask)
        svf = sv.to(tl.float32)
        ss += tl.sum(svf * svf, axis=1)
    rstd = tl.rsqrt(ss * (1.0 / D) + EPS)
    tl.store(RSTD + rows, rstd, mask=live)
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        cmask = cols < D
        mask = live[:, None] & cmask[None, :]
        off = rows[:, None] * D + cols[None, :]
        sv = tl.load(S_OUT + off, mask=mask, other=0.0).to(tl.float32)
        tl.store(N_OUT + off, (sv * rstd[:, None]).to(tl.bfloat16), mask=mask)


@triton.jit
def _scaled_add_norm_bwd_kernel(
    S_OUT, Y, SCALE, RSTD, G_S, G_N,
    D_X, D_Y, D_SCALE,
    M, D: tl.constexpr, IS_VEC: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M
    rstd = tl.load(RSTD + rows, mask=live, other=0.0)[:, None]

    dot = tl.zeros((ROWS,), dtype=tl.float32)
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        off = rows[:, None] * D + cols[None, :]
        sv = tl.load(S_OUT + off, mask=mask, other=0.0).to(tl.float32)
        gn = tl.load(G_N + off, mask=mask, other=0.0).to(tl.float32)
        dot += tl.sum(gn * (sv * rstd), axis=1)
    mean_dot = (dot * (1.0 / D))[:, None]

    ds_scalar = 0.0
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        cmask = cols < D
        mask = live[:, None] & cmask[None, :]
        off = rows[:, None] * D + cols[None, :]
        sv = tl.load(S_OUT + off, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(Y + off, mask=mask, other=0.0).to(tl.float32)
        gn = tl.load(G_N + off, mask=mask, other=0.0).to(tl.float32)
        gs = tl.load(G_S + off, mask=mask, other=0.0).to(tl.float32)
        g_tot = gs + rstd * (gn - (sv * rstd) * mean_dot)
        tl.store(D_X + off, g_tot.to(tl.bfloat16), mask=mask)
        if IS_VEC:
            sc = tl.load(SCALE + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            tl.store(D_Y + off, (g_tot * sc).to(tl.bfloat16), mask=mask)
            tl.atomic_add(D_SCALE + cols, tl.sum(tl.where(mask, g_tot * y, 0.0), axis=0), mask=cmask)
        else:
            sc = tl.load(SCALE).to(tl.float32)
            tl.store(D_Y + off, (g_tot * sc).to(tl.bfloat16), mask=mask)
            ds_scalar += tl.sum(tl.where(mask, g_tot * y, 0.0))
    if not IS_VEC:
        tl.atomic_add(D_SCALE, ds_scalar)


class FastScaledResidualAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, scale):
        x_c = x if x.is_contiguous() else x.contiguous()
        y_c = y if y.is_contiguous() else y.contiguous()
        s_c = scale if scale.is_contiguous() else scale.contiguous()
        d = x_c.shape[-1]
        m = x_c.numel() // d
        is_vec = s_c.numel() > 1
        out = torch.empty_like(x_c)
        rows, bd = 8, (256 if d >= 256 else 128)
        _scaled_add_fwd_kernel[(triton.cdiv(m, rows), triton.cdiv(d, bd))](
            x_c, y_c, s_c, out, m, D=d, IS_VEC=is_vec, ROWS=rows, BD=bd, num_warps=4,
        )
        ctx.is_vec = is_vec
        ctx.scale_dtype = scale.dtype
        ctx.scale_shape = scale.shape
        ctx.save_for_backward(y_c, s_c)
        return out

    @staticmethod
    def backward(ctx, g_out):
        y_c, s_c = ctx.saved_tensors
        g_c = g_out if g_out.is_contiguous() else g_out.contiguous()
        d = g_c.shape[-1]
        m = g_c.numel() // d
        d_y = torch.empty_like(y_c)
        d_scale = torch.zeros(d if ctx.is_vec else 1, device=g_c.device, dtype=torch.float32)
        rows, bd = 8, (256 if d >= 256 else 128)
        _scaled_add_bwd_kernel[(triton.cdiv(m, rows), triton.cdiv(d, bd))](
            y_c, s_c, g_c, d_y, d_scale, m, D=d, IS_VEC=ctx.is_vec, ROWS=rows, BD=bd, num_warps=4,
        )
        return g_out, d_y, d_scale.view(ctx.scale_shape).to(ctx.scale_dtype)


class FastScaledResidualAddNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, scale, eps: float):
        x_c = x if x.is_contiguous() else x.contiguous()
        y_c = y if y.is_contiguous() else y.contiguous()
        s_c = scale if scale.is_contiguous() else scale.contiguous()
        d = x_c.shape[-1]
        m = x_c.numel() // d
        is_vec = s_c.numel() > 1
        s_out = torch.empty_like(x_c)
        n_out = torch.empty_like(x_c)
        rstd = torch.empty(m, device=x_c.device, dtype=torch.float32)
        rows, bd = 4, (256 if d >= 256 else 128)
        _scaled_add_norm_fwd_kernel[(triton.cdiv(m, rows),)](
            x_c, y_c, s_c, s_out, n_out, rstd, m, float(eps),
            D=d, IS_VEC=is_vec, ROWS=rows, BD=bd, num_warps=4,
        )
        ctx.is_vec = is_vec
        ctx.scale_dtype = scale.dtype
        ctx.scale_shape = scale.shape
        ctx.save_for_backward(s_out, y_c, s_c, rstd)
        return s_out, n_out

    @staticmethod
    def backward(ctx, g_s, g_n):
        s_out, y_c, s_c, rstd = ctx.saved_tensors
        d = s_out.shape[-1]
        m = s_out.numel() // d
        gs_c = g_s.contiguous() if g_s is not None else torch.zeros_like(s_out)
        gn_c = g_n.contiguous() if g_n is not None else torch.zeros_like(s_out)
        d_x = torch.empty_like(s_out)
        d_y = torch.empty_like(y_c)
        d_scale = torch.zeros(d if ctx.is_vec else 1, device=s_out.device, dtype=torch.float32)
        rows, bd = 4, (256 if d >= 256 else 128)
        _scaled_add_norm_bwd_kernel[(triton.cdiv(m, rows),)](
            s_out, y_c, s_c, rstd, gs_c, gn_c, d_x, d_y, d_scale,
            m, D=d, IS_VEC=ctx.is_vec, ROWS=rows, BD=bd, num_warps=4,
        )
        return d_x, d_y, d_scale.view(ctx.scale_shape).to(ctx.scale_dtype), None


def scaled_residual_add_fused(x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return FastScaledResidualAdd.apply(x, y, scale)


def scaled_residual_add_norm_fused(
    x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor, *, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    return FastScaledResidualAddNorm.apply(x, y, scale, eps)

"""Fused SM90 CUDA and Triton kernels for ReZero (scalar) and LayerScale (per-channel) scaled residual add (+ RMSNorm)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flash_residuals.ops.common._launch import is_sm90
from flash_residuals.ops.common._primitives import _bf, _launch_cached, _unpack_dense
from flash_residuals.utils.precision import MAX_ROW, is_cuda_bf16
from ._native import _native_gate


def can_use_scaled_triton(x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor) -> bool:
    """Return True when `(x, y, scale)` satisfy the preconditions of fused scaled residual ops."""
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
    Y, SCALE, G_OUT, D_Y, D_SCALE, G_Y,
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
    else:
        s = tl.load(SCALE).to(tl.float32)
    dy = g * s
    if G_Y is not None:
        # The standalone backward rounds to BF16 before gradient accumulation.
        dy = _bf(dy) + tl.load(G_Y + off, mask=mask, other=0.0).to(tl.float32)
    tl.store(D_Y + off, dy.to(tl.bfloat16), mask=mask)
    if IS_VEC:
        tl.atomic_add(D_SCALE + cols, tl.sum(g * y, axis=0), mask=cmask)
    else:
        tl.atomic_add(D_SCALE, tl.sum(g * y))


@triton.jit
def _scaled_add_norm_fwd_kernel(
    X, Y, SCALE, S_OUT, N_OUT, RSTD,
    EPS, D: tl.constexpr, IS_VEC: tl.constexpr, BD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BD)
    live = cols < D
    off = row * D + cols
    x = tl.load(X + off, mask=live, other=0.0).to(tl.float32)
    y = tl.load(Y + off, mask=live, other=0.0).to(tl.float32)
    if IS_VEC:
        scale = tl.load(SCALE + cols, mask=live, other=0.0).to(tl.float32)
    else:
        scale = tl.load(SCALE).to(tl.float32)

    # Normalize the rounded residual, keeping the entire row in registers.
    sv = (x + scale * y).to(tl.bfloat16)
    tl.store(S_OUT + off, sv, mask=live)
    sf = sv.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(sf * sf, axis=0) * (1.0 / D) + EPS)
    tl.store(RSTD + row, rstd)
    tl.store(N_OUT + off, (sf * rstd).to(tl.bfloat16), mask=live)


@triton.jit
def _scaled_add_norm_bwd_kernel(
    S_OUT, Y, SCALE, RSTD, G_S, G_N,
    D_X, D_Y, PARTIAL,
    M, D: tl.constexpr, IS_VEC: tl.constexpr, SAME_GRAD: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BD)
    live = cols < D
    if IS_VEC:
        scale = tl.load(SCALE + cols, mask=live, other=0.0).to(tl.float32)
    else:
        scale = tl.load(SCALE).to(tl.float32)

    # Accumulate independent channel gradients across rows before reducing
    # across programs. This avoids contended atomics on a single scale vector.
    ds = tl.zeros((BD,), dtype=tl.float32)
    # Prefetch two more rows while computing the current dot product.
    # Limit shared memory for wider rows and skip setup on short loops.
    stages: tl.constexpr = 3 if BD <= 2048 and ROWS >= 4 else 1
    for row in tl.range(pid * ROWS, tl.minimum((pid + 1) * ROWS, M), num_stages=stages):
        off = row * D + cols
        rstd = tl.load(RSTD + row)
        sv = tl.load(S_OUT + off, mask=live, other=0.0).to(tl.float32)
        gn = tl.load(G_N + off, mask=live, other=0.0).to(tl.float32)
        if SAME_GRAD:
            gs = gn
        else:
            gs = tl.load(G_S + off, mask=live, other=0.0).to(tl.float32)
        y = tl.load(Y + off, mask=live, other=0.0).to(tl.float32)
        norm = sv * rstd
        mean_dot = tl.sum(gn * norm, axis=0) * (1.0 / D)
        g = gs + rstd * (gn - norm * mean_dot)
        tl.store(D_X + off, g.to(tl.bfloat16), mask=live)
        tl.store(D_Y + off, (g * scale).to(tl.bfloat16), mask=live)
        ds += g * y

    if IS_VEC:
        tl.store(PARTIAL + pid * D + cols, ds, mask=live)
    else:
        tl.store(PARTIAL + pid, tl.sum(ds, axis=0))


class FastScaledResidualAdd(torch.autograd.Function):
    """Fused Triton autograd node for `x + scale * y` (scalar ReZero or vector LayerScale)."""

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
        _launch_cached(
            _scaled_add_fwd_kernel,
            (triton.cdiv(m, rows), triton.cdiv(d, bd), 1),
            (x_c, y_c, s_c, out),
            (m, d, is_vec, rows, bd),
            num_warps=4,
        )
        ctx.is_vec = is_vec
        ctx.scale_dtype = scale.dtype
        ctx.scale_shape = scale.shape
        ctx.save_for_backward(y_c, s_c)
        return out

    @staticmethod
    def backward(ctx, g_out, g_y=None):
        if g_out is None:
            return None, g_y, None
        y_c, s_c, g_c, g_y = _unpack_dense(ctx, g_out, g_y)
        if g_y is not None:
            g_y = g_y.contiguous()
        g_c = g_c.contiguous()
        d = g_c.shape[-1]
        m = g_c.numel() // d
        d_y = torch.empty_like(y_c)
        d_scale = torch.zeros(d if ctx.is_vec else 1, device=g_c.device, dtype=torch.float32)
        rows, bd = 8, min(512, triton.next_power_of_2(d))
        _launch_cached(
            _scaled_add_bwd_kernel,
            (triton.cdiv(m, rows), triton.cdiv(d, bd), 1),
            (y_c, s_c, g_c, d_y, d_scale, g_y),
            (m, d, ctx.is_vec, rows, bd),
            num_warps=8 if bd == 512 else 4,
        )
        return g_out, d_y, d_scale.view(ctx.scale_shape).to(ctx.scale_dtype)


class _ScaledAddWithUpdate(FastScaledResidualAdd):
    """Carry an identity edge for a subsequent add using the same update."""

    @staticmethod
    def forward(ctx, x, y, scale):
        ctx.set_materialize_grads(False)
        return FastScaledResidualAdd.forward(ctx, x, y, scale), y.view_as(y)


def _shared_update(x, y):
    if torch.compiler.is_compiling():
        return y
    update = getattr(x, "_scaled_update", None)
    if (
        isinstance(update, torch.Tensor)
        and update._base is y
        and update.grad_fn is not None
        and update.grad_fn is x.grad_fn
    ):
        return update
    return y


class FastScaledResidualAddNorm(torch.autograd.Function):
    """Fused Triton autograd node for `(s = x + scale * y, rms_norm(s))`."""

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
        bd = triton.next_power_of_2(d)
        _launch_cached(
            _scaled_add_norm_fwd_kernel,
            (m, 1, 1),
            (x_c, y_c, s_c, s_out, n_out, rstd),
            (float(eps), d, is_vec, bd),
            num_warps=min(16, max(1, bd // 256)),
        )
        ctx.is_vec = is_vec
        ctx.scale_dtype = scale.dtype
        ctx.scale_shape = scale.shape
        ctx.save_for_backward(s_out, y_c, s_c, rstd)
        return s_out, n_out

    @staticmethod
    def backward(ctx, g_s, g_n):
        s_out, y_c, s_c, rstd, g_s, g_n = _unpack_dense(ctx, g_s, g_n)
        d = s_out.shape[-1]
        m = s_out.numel() // d
        gs_c = g_s.contiguous() if g_s is not None else torch.zeros_like(s_out)
        gn_c = g_n.contiguous() if g_n is not None else torch.zeros_like(s_out)
        d_x = torch.empty_like(s_out)
        d_y = torch.empty_like(y_c)
        bd = triton.next_power_of_2(d)
        rows = min(16, triton.cdiv(m, 1024))
        blocks = triton.cdiv(m, rows)
        partial = torch.empty((blocks, d if ctx.is_vec else 1), device=s_out.device, dtype=torch.float32)
        _launch_cached(
            _scaled_add_norm_bwd_kernel,
            (blocks, 1, 1),
            (s_out, y_c, s_c, rstd, gs_c, gn_c, d_x, d_y, partial),
            (m, d, ctx.is_vec, gs_c is gn_c, rows, bd),
            num_warps=min(16, max(1, bd // 256)),
        )
        d_scale = partial.sum(dim=0)
        return d_x, d_y, d_scale.view(ctx.scale_shape).to(ctx.scale_dtype), None


def scaled_residual_add_fused(x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Compute `x + scale * y` using the SM90 native scalar gate or Triton kernel."""
    y = _shared_update(x, y)
    if not torch.compiler.is_compiling() and torch.is_grad_enabled() and y.requires_grad and y._base is None:
        add = _ScaledAddWithUpdate.apply
        if (
            scale.numel() == 1
            and scale.dtype == torch.float32
            and x.is_contiguous()
            and y.is_contiguous()
            and x.numel() % 8 == 0
            and 0 < x.numel() < 2**31
            and x.data_ptr() % 16 == y.data_ptr() % 16 == 0
            and is_sm90(x.get_device())
        ):
            native = _native_gate()
            if native is not None:
                add = native.add
        out, update = add(x, y, scale)
        out._scaled_update = update
        return out
    return FastScaledResidualAdd.apply(x, y, scale)


def scaled_residual_add_norm_fused(
    x: torch.Tensor, y: torch.Tensor, scale: torch.Tensor, *, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(x + scale * y, rms_norm(x + scale * y))` using the SM90 native channel gate or Triton kernel."""
    y = _shared_update(x, y)
    d = x.shape[-1]
    if (
        not torch.compiler.is_compiling()
        and isinstance(eps, (float, int))
        and scale.dtype == torch.float32
        and scale.ndim == 1
        and scale.numel() == d
        and 512 <= d <= 2048
        and d % 256 == 0
        and 0 < x.numel() < 2**31
        and x.is_contiguous()
        and y.is_contiguous()
        and scale.is_contiguous()
        and x.data_ptr() % 16 == y.data_ptr() % 16 == scale.data_ptr() % 16 == 0
        and is_sm90(x.get_device())
    ):
        native = _native_gate()
        if native is not None:
            return native.norm(x, y, scale, float(eps))
    return FastScaledResidualAddNorm.apply(x, y, scale, eps)


__all__ = [
    "FastScaledResidualAdd",
    "FastScaledResidualAddNorm",
    "can_use_scaled_triton",
    "scaled_residual_add_fused",
    "scaled_residual_add_norm_fused",
]

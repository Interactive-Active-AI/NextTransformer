"""Bit-exact fused Triton kernels for Hyper-Connections (PR #113)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from flash_residuals.utils.precision import MAX_DEPTH_ROW, MAX_ROW, is_cuda_bf16
from ._hyper import HcReadMix, HyperWrite, NormDualProj, _bits_equal, _cached_probe, _probe_hc_read
from .fast import _launch


def hc_residual_layout_ok(residual: torch.Tensor, b: int, t: int, n: int, d: int) -> bool:
    """Contiguous, HC-sliced `[B, T, n, D]`, or mHC stream-transposed `[B, T, n, D]` layout."""
    if residual.ndim != 4 or residual.shape != (b, t, n, d):
        return False
    s0, s1, s2, s3 = residual.stride()
    return s0 == t * s1 and ((s2 == d and s3 == 1 and s1 >= n * d) or (s2 == 1 and s3 == n and s1 == n * d))


def can_use_hc_write_triton(
    residual: torch.Tensor,
    output: torch.Tensor,
    weights: torch.Tensor,
) -> bool:
    if not (
        torch.is_grad_enabled()
        and is_cuda_bf16(residual)
        and is_cuda_bf16(output)
        and weights.is_cuda
        and weights.dtype in (torch.float32, torch.bfloat16)
        and residual.ndim == 4
        and output.ndim == 3
        and weights.ndim == 3
    ):
        return False
    b, t, n, d = residual.shape
    m = b * t
    return (
        n in (2, 4, 8)
        and 128 < d <= MAX_DEPTH_ROW
        and d % 4 == 0
        and m >= 16
        and output.shape == (b, t, d)
        and weights.shape == (b, t, n)
        and residual.device == output.device == weights.device
        and hc_residual_layout_ok(residual, b, t, n, d)
        and output.is_contiguous()
        and output.data_ptr() % 16 == 0
        and weights.is_contiguous()
        and m * n * d < (1 << 30)
    )


def can_use_hc_read_triton(
    streams: torch.Tensor,
    dynamic_alpha: torch.Tensor,
    dynamic_beta: torch.Tensor,
) -> bool:
    if not (
        torch.is_grad_enabled()
        and is_cuda_bf16(streams)
        and streams.ndim == 4
        and streams.is_contiguous()
        and streams.data_ptr() % 16 == 0
    ):
        return False
    b, t, n, d = streams.shape
    return (
        n in (2, 4, 8)
        and d % 4 == 0
        and d <= MAX_ROW
        and b * t >= 16
        and dynamic_alpha.is_cuda
        and dynamic_beta.is_cuda
        and dynamic_alpha.dtype in (torch.float32, torch.bfloat16)
        and dynamic_beta.dtype in (torch.float32, torch.bfloat16)
    )


@triton.jit
def _gate_tanh(x):
    # libdevice flushes subnormal inputs to zero. ATen preserves them
    # because tanh(x) rounds back to x throughout this range.
    tiny = (x.to(tl.uint32, bitcast=True) & 0x7fffffff) < 0x00800000
    return tl.where(tiny, x, libdevice.tanh(x))


@triton.jit
def _hc_exact_gate_fwd(A, B, SA, SB, AS, BS, TA, TB, ALPHA, BETA, M, BLOCK: tl.constexpr):
    """Compute both FP32 affine gates, rounding the product before the sum."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    j = tl.program_id(0) * (BLOCK // 4) + tl.arange(0, BLOCK // 4)
    a = _gate_tanh(tl.load(A + i, i < 5 * M, 0.))
    b = _gate_tanh(tl.load(B + j, j < M, 0.))
    tl.store(TA + i, a, i < 5 * M)
    tl.store(TB + j, b, j < M)
    tl.store(ALPHA + i, tl.load(AS) * a + tl.load(SA + i % 20), i < 5 * M)
    tl.store(BETA + j, tl.load(BS) * b + tl.load(SB + j % 4), j < M)


@triton.jit
def _hc_exact_gate_bwd(TA, TB, AS, BS, DA, DB, DX, DY, DSA, DSB, DA_FP32, M,
                       TRANSPOSED: tl.constexpr, BLOCK: tl.constexpr):
    """Preserve the layout of the upstream gradients for ATen's two scale reductions."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    j = tl.program_id(0) * (BLOCK // 4) + tl.arange(0, BLOCK // 4)
    ai = i // 20 * 20 + i % 5 * 4 + i // 5 % 4 if TRANSPOSED else i
    a = tl.load(TA + i, i < 5 * M, 0.)
    b = tl.load(TB + j, j < M, 0.)
    da = tl.load(DA + ai, i < 5 * M, 0.).to(tl.float32)
    db = tl.load(DB + j, j < M, 0.)
    tl.store(DA_FP32 + ai, da, i < 5 * M)
    tl.store(DSA + ai, da * a, i < 5 * M)
    tl.store(DSB + j, db * b, j < M)
    tl.store(DX + i, (da * tl.load(AS)) * (1. - a * a), i < 5 * M)
    tl.store(DY + j, (db * tl.load(BS)) * (1. - b * b), j < M)


_GATES_OK = {}


def _probe_gates(device):
    """Check the CUDA math library and ATen derivative for all finite BF16 logits."""
    def run():
        bits = torch.arange(-32768, 32768, device=device, dtype=torch.int32).short()
        b = bits.view(torch.bfloat16).float().nan_to_num()
        a = b.repeat(5)
        one = b.new_ones(1)
        bias = b.new_zeros(20)
        ta, tb = torch.empty_like(a), torch.empty_like(b)
        da, db = torch.empty_like(a, dtype=torch.bfloat16), torch.empty_like(b)
        grid = (triton.cdiv(a.numel(), 512),)
        _hc_exact_gate_fwd[grid](a, b, bias, bias, one, one, ta, tb, da, db, b.numel(), 512,
                                 num_warps=4, enable_fp_fusion=False)
        t = torch.tanh(b)
        if not _bits_equal(tb, t):
            return False
        up = torch.ones_like(b)
        _hc_exact_gate_bwd[grid](ta, tb, one, one, da, up, torch.empty_like(a), db,
                                 a, b, torch.empty_like(a), b.numel(), False, 512,
                                 num_warps=4, enable_fp_fusion=True)
        return _bits_equal(db, torch.ops.aten.tanh_backward(up, t))
    return _cached_probe(_GATES_OK, device, run)


class _ExactGates(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, sa, sb, scale_a, scale_b):
        ta, tb = torch.empty_like(a), torch.empty_like(b)
        # HcReadMix consumes alpha only after its BF16 cast. The public
        # beta output retains full coefficient precision.
        alpha, beta = torch.empty_like(a, dtype=torch.bfloat16), torch.empty_like(b)
        _launch(
            _hc_exact_gate_fwd, (triton.cdiv(a.numel(), 512),),
            (a, b, sa, sb, scale_a, scale_b, ta, tb, alpha, beta), (b.numel(), 512),
            num_warps=4, enable_fp_fusion=False,
        )
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(ta, tb, scale_a, scale_b)
        return alpha, beta.squeeze(-1)

    @staticmethod
    def backward(ctx, da, db):
        ta, tb, scale_a, scale_b = ctx.saved_tensors
        return _ExactGates._backward(ta, tb, scale_a, scale_b, da, db)

    @staticmethod
    def _backward(ta, tb, scale_a, scale_b, da, db):
        # An unused gate has no static or scale gradient. Preserve None
        # so that optimizers can skip updating those parameters.
        if da is None:
            t = tb.squeeze(-1)
            dy = torch.ops.aten.tanh_backward(db * scale_b, t)
            return None, dy.unsqueeze(-1), None, db, None, db * t
        if db is None:
            da = da.float()
            dx = torch.ops.aten.tanh_backward(da * scale_a, ta)
            return dx, None, da, None, da * ta, None

        transposed = da.transpose(-1, -2).is_contiguous()
        if not transposed:
            da = da.contiguous()
        db = db.contiguous()
        dx, dy = torch.empty_like(ta), torch.empty_like(tb)
        da_fp32 = torch.empty_like(da, dtype=torch.float32)
        sa, sb = torch.empty_like(da_fp32), torch.empty_like(db)
        # ATen contracts 1 - tanh(x) * tanh(x) to a single FP32 FMA.
        _launch(
            _hc_exact_gate_bwd, (triton.cdiv(ta.numel(), 512),),
            (ta, tb, scale_a, scale_b, da, db, dx, dy, sa, sb, da_fp32), (tb.numel(), transposed, 512),
            num_warps=4, enable_fp_fusion=True,
        )
        # Autograd sums broadcast gradients in the same order as for
        # the original elementwise additions and multiplications.
        return dx, dy, da_fp32, db, sa, sb


class _ExactRead(torch.autograd.Function):
    """One forward kernel, with the same backward operations as the three separate nodes."""

    @staticmethod
    def forward(ctx, x, wa, wb, sa, sb, scale_a, scale_b, read):
        b, t, _, d = x.shape
        m = b * t
        wa_bf, wb_bf = wa.bfloat16(), wb.bfloat16()
        h, residual, beta, ta, tb, alpha, rstd = read(x, wa_bf, wb_bf, sa, sb, scale_a, scale_b)
        ctx.composite = not hasattr(torch.ops.aten, '_fused_rms_norm')
        NormDualProj._prepare_backward(ctx, x, wa, wb, dual=True, projected=ctx.composite, with_mix=True)
        HcReadMix._prepare_backward(ctx, m, 4, d, x.device, True, alpha.dtype)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, rstd, wa_bf, wb_bf, ta, tb, scale_a, scale_b, alpha)
        return h, residual, beta

    @staticmethod
    def backward(ctx, gh, gm, db):
        x, rstd, wa, wb, ta, tb, scale_a, scale_b, alpha = ctx.saved_tensors
        # Only a used mixing node materializes zeros for its unused output.
        # Leave static and scale gradients of a wholly unused gate undefined.
        if gh is None and gm is None:
            dm, da = None, None
        else:
            if gh is None:
                gh = x.new_zeros((*x.shape[:2], x.shape[-1]))
            if gm is None:
                gm = torch.zeros_like(x)
            dm, da = HcReadMix._backward(ctx, x, alpha, gh, gm)
        ga, gb, dsa, dsb, dscale_a, dscale_b = _ExactGates._backward(ta, tb, scale_a, scale_b, da, db)
        # Preserve ATen's sum-to-size order for the four broadcast parameters.
        # Reduce immediately while their per-token gradients are still in L2.
        if dsa is not None:
            dsa = dsa.sum_to_size(4, 5)
            dscale_a = dscale_a.sum_to_size(1)
        if dsb is not None:
            dsb = dsb.sum_to_size(4)
            dscale_b = dscale_b.sum_to_size(1)
        # A gate may be entirely unused. Passing None lets the projection
        # skip that weight gradient, as in eager autograd.
        dx, dwa, dwb = NormDualProj._backward(ctx, x, rstd, wa, wb, ga, gb, dm)
        return dx, dwa, dwb, dsa, dsb, dscale_a, dscale_b, None


def hc_read_fused(
    streams: torch.Tensor,
    dynamic_alpha: torch.Tensor,
    dynamic_beta: torch.Tensor,
    static_alpha: torch.Tensor,
    static_beta: torch.Tensor,
    alpha_scale: torch.Tensor,
    beta_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact fused Hyper-Connection read."""
    n = streams.shape[-2]
    s_alpha = static_alpha.view(n, n + 1) if static_alpha.ndim == 1 else static_alpha
    # Pass the stream view through the projection node so that its two gradient
    # contributions can be combined before writing the RMSNorm gradient to memory.
    use_composite = not hasattr(torch.ops.aten, "_fused_rms_norm")
    b, t, _, d = streams.shape
    if (
        n == 4 and 0 < d <= 1536 and d % 256 == 0
        and b * t >= 1024 and (b * t) % 16 == 0 and b * t * 5 * d < (1 << 31)
        and streams.dtype == torch.bfloat16 and streams.is_contiguous() and streams.data_ptr() % 16 == 0
        and dynamic_alpha.shape == (d, 5) and dynamic_beta.shape == (d, 1)
        and s_alpha.shape == (4, 5) and static_beta.shape == (4,)
        and isinstance(alpha_scale, torch.Tensor) and isinstance(beta_scale, torch.Tensor)
        and alpha_scale.shape == beta_scale.shape == (1,)
        and streams.requires_grad
        and all(p.requires_grad and p.device == streams.device and p.is_contiguous() and p.dtype == torch.float32
                for p in (dynamic_alpha, dynamic_beta, s_alpha, static_beta, alpha_scale, beta_scale))
        and streams.device.index == torch.cuda.current_device()
        and torch.cuda.get_device_capability(streams.device)[0] == 9 and _probe_gates(streams.device)
    ):
        read = _probe_hc_read(b * t, d, streams.device)
        if read is not None:
            return _ExactRead.apply(
                streams, dynamic_alpha, dynamic_beta, s_alpha, static_beta, alpha_scale, beta_scale, read,
            )
    vectorized = 128 < streams.size(-1) <= 2048 and streams.numel() < (1 << 31)
    if use_composite and not vectorized:
        # For layouts outside the single-warp reduction, keep ATen's own
        # normalization and gradient order on pre-fusion PyTorch versions.
        normed = torch.nn.functional.rms_norm(streams, (streams.size(-1),))
        a_log = (normed @ dynamic_alpha.to(normed.dtype)).float()
        b_log = (normed @ dynamic_beta.to(normed.dtype)).float()
    elif streams.requires_grad and (use_composite or (
        n == 4 and 128 < d <= 1536 and d % 128 == 0 and b * t >= 1024 and (b * t) % 16 == 0
        and streams.dtype == torch.bfloat16 and streams.is_contiguous() and streams.data_ptr() % 16 == 0
        and torch.cuda.get_device_capability(streams.device)[0] == 9
    )):
        a_log, b_log, streams = NormDualProj.apply(streams, dynamic_alpha, dynamic_beta, True)
    else:
        a_log, b_log = NormDualProj.apply(streams, dynamic_alpha, dynamic_beta)
    if (
        n == 4 and a_log.numel() < (1 << 31) and a_log.size(-1) == 5 and b_log.size(-1) == 1
        and s_alpha.shape == (4, 5) and static_beta.shape == (4,)
        and isinstance(alpha_scale, torch.Tensor) and isinstance(beta_scale, torch.Tensor)
        and alpha_scale.shape == beta_scale.shape == (1,)
        and all(x.is_contiguous() and x.device == streams.device and x.dtype == torch.float32
                for x in (a_log, b_log, s_alpha, static_beta, alpha_scale, beta_scale))
        and (a_log.requires_grad or s_alpha.requires_grad or alpha_scale.requires_grad)
        and (b_log.requires_grad or static_beta.requires_grad or beta_scale.requires_grad)
        and _probe_gates(streams.device)
    ):
        alpha, beta = _ExactGates.apply(a_log, b_log, s_alpha, static_beta, alpha_scale, beta_scale)
    else:
        alpha = alpha_scale * torch.tanh(a_log) + s_alpha
        beta = beta_scale * torch.tanh(b_log.squeeze(-1)) + static_beta
    layer_input, mixed = HcReadMix.apply(streams, alpha)
    return layer_input, mixed, beta


def hc_write_fused(
    residual: torch.Tensor,
    output: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Bit-exact fused Hyper-Connection write."""
    return HyperWrite.apply(residual, output, weights)


__all__ = [
    "HcReadMix",
    "HyperWrite",
    "NormDualProj",
    "can_use_hc_read_triton",
    "can_use_hc_write_triton",
    "hc_read_fused",
    "hc_residual_layout_ok",
    "hc_write_fused",
]

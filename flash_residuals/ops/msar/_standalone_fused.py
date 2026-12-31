"""First-order CUDA adapters for the auditable MSAR reference operators."""

from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from flash_residuals.utils.precision import HAS_TRITON
from ._standalone_read import _flat_input, _flat_saved, _launch_rows

if HAS_TRITON:
    import triton
    import triton.language as tl

    from ._temporal_kernels import (
        _temporal_dw_partial,
        _temporal_dw_reduce,
        _temporal_dx,
        _temporal_fwd,
        _temporal_pack,
        _temporal_pipeline,
    )

    class _Temporal(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, *weights):
            b, t, c = x.shape
            taps = x.new_empty((24, c))
            _launch_rows(_temporal_pack, (triton.cdiv(c, 64), 24), *weights, taps, c, 64, num_warps=2)
            ctx._msar_read = None
            ctx.weight_dtypes = tuple(w.dtype for w in weights)
            out = x.new_empty((b, t, 4, c))
            grid = (triton.cdiv(c, 128), triton.cdiv(t, 16), b)
            # Two adjacent BF16 channels per lane on whole tiles.
            warps = 2 if c % 128 == 0 and t % 16 == 0 else 4
            _launch_rows(_temporal_fwd, grid, x, taps, out, t, c, 16, 128, num_warps=warps)
            ctx.save_for_backward(x, taps)
            return out

        @staticmethod
        @once_differentiable
        def backward(ctx, grad):
            x, taps = map(_flat_saved, ctx.saved_tensors)
            b, t, c = x.shape
            grad = _flat_input(grad)
            dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
            dw = (None, None, None)
            need_dw = any(ctx.needs_input_grad[1:])
            joint = dx is not None and need_dw and t % 128 == 0 and c % 64 == 0
            if dx is not None and not joint:
                grid = (triton.cdiv(c, 64), triton.cdiv(t, 8), b)
                _temporal_dx[grid](grad, taps, dx, t, c, 8, 64, num_warps=2)
            if need_dw:
                tiles = triton.cdiv(t, 128)
                n = b * tiles
                partial = torch.empty((n, 24, c), device=x.device, dtype=torch.float32)
                dw = tuple(torch.empty((c, 1, k), device=x.device, dtype=dtype)
                           for k, dtype in zip((4, 8, 12), ctx.weight_dtypes))
                if joint:
                    # Give small grids a second warp to cover memory latency.
                    warps = 1 if n * (c // 64) >= 1024 else 2
                    _launch_rows(
                        _temporal_pipeline, (c // 64, tiles, b),
                        x, grad, taps, dx, partial, t, c, 128, 64, 8,
                        warps == 1 and torch.version.cuda is not None, num_warps=warps)
                else:
                    _temporal_dw_partial[(triton.cdiv(c, 128), tiles, b)](
                        x, grad, partial, t, c, 128, 128, 8, num_warps=4)
                _launch_rows(
                    _temporal_dw_reduce, (triton.cdiv(c, 64), 24),
                    partial, *dw, n, c, triton.next_power_of_2(n), 64, num_warps=4)
            return dx, *dw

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

    @triton.jit
    def _values_shared(Values, W, Out, M: tl.constexpr, D: tl.constexpr,
                       C: tl.constexpr, Q: tl.constexpr, BLOCK: tl.constexpr,
                       SC: tl.constexpr, SR: tl.constexpr):
        # One tile stays within a row. Reuse its sources across all queries,
        # keeping both product and running sum rounded to BF16 at each step.
        pid = tl.program_id(0)
        row = pid // (D // BLOCK)
        offsets = pid * BLOCK + tl.arange(0, BLOCK)
        sources = ()
        for c in tl.static_range(C):
            sources += (tl.load(Values[c] + offsets),)
        for q in tl.static_range(Q):
            coeff = W + q * C * M + row * SR
            acc = sources[0] * tl.load(coeff)
            for c in tl.static_range(1, C):
                acc += sources[c] * tl.load(coeff + c * SC)
            tl.store(Out + q * M * D + offsets, acc)

    def _values_forward(weights, sources):
        q, c = weights.shape[:2]
        d = sources[0].shape[-1]
        m = sources[0].numel() // d
        out = sources[0].new_empty((q, *sources[0].shape))
        if weights.dtype == torch.bfloat16 and d % 256 == 0 and q <= 8 and c <= 8:
            block = 512 if d % 512 == 0 else 256
            _launch_rows(
                _values_shared, (m * d // block,),
                sources, weights, out, m, d, c, q, block, weights.stride(1), weights.stride(-1),
                num_warps=2, enable_fp_fusion=False)
        else:
            _values_fwd[(triton.cdiv(m*d, 1024), q)](
                sources, weights.contiguous(), out, m, d, c, q, 1024, num_warps=4, enable_fp_fusion=False)
        return out

    class _CompletedValues(torch.autograd.Function):
        @staticmethod
        def forward(ctx, weights, *sources):
            weights = _flat_input(weights)
            sources = tuple(map(_flat_input, sources))
            out = _values_forward(weights, sources)
            ctx.save_for_backward(weights, *sources)
            return out

        @staticmethod
        @once_differentiable
        def backward(ctx, grad):
            weights, *sources = map(_flat_saved, ctx.saved_tensors)
            sources = tuple(sources)
            grad = _flat_input(grad)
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


def temporal(raw, weights):
    """Fused Triton causal K4/8/12 temporal augmentation."""
    if not HAS_TRITON:
        raise ValueError("fused MSAR temporal requires CUDA BF16 and Triton")
    # Store channels consecutively for coalesced loads across each tap.
    weights = tuple(weights)
    if len(weights) != 3 or any(w.shape != (raw.size(-1), 1, k) or w.device != raw.device
                                for w, k in zip(weights, (4, 8, 12))):
        raise ValueError("MSAR temporal requires K4/8/12 depthwise weights on the input device")
    return _Temporal.apply(_flat_input(raw), *map(_flat_input, weights))


def completed_values(weights, sources):
    """Fused Triton weighted sum over completed MSAR depth sources."""
    if not HAS_TRITON:
        raise ValueError("fused MSAR completed_values requires contiguous CUDA BF16 sources and Triton")
    return _CompletedValues.apply(weights, *sources)

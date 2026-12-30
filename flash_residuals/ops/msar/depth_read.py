"""Fused MSAR scalar-per-stream HPre depth read and adjacent AMP block kernels."""

from __future__ import annotations

import functools
import threading
import weakref

import torch
from torch import nn

from flash_residuals.utils.precision import HAS_TRITON, is_cuda_bf16
from ._queries import _plain_streams

if HAS_TRITON:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    from ._queries import _CompactQueries, _DeferredQueries, _query_copy
    from ._standalone_read import _flat_input, _flat_saved, _launch_rows, _query_grad, _reserve_query_grad


def msar_depth_read_ref(
    streams: torch.Tensor,
    proj_pre: torch.Tensor,
    alpha_pre: torch.Tensor,
    bias_pre: torch.Tensor,
) -> torch.Tensor:
    """Reference scalar-per-stream HPre reduction over `[..., 4, D]` MSAR streams."""
    streams = _plain_streams(streams)
    flat = streams.flatten(-2)
    mean_square = flat.square().mean(-1, keepdim=True)
    safe_square = torch.where(mean_square > 0, mean_square, torch.ones_like(mean_square))
    logits = (flat @ proj_pre.to(flat.dtype)) * safe_square.rsqrt()
    gates = torch.sigmoid(logits * alpha_pre.to(flat.dtype) + bias_pre.to(flat.dtype))
    return (gates.unsqueeze(-1) * streams).sum(-2)


def _can_use_depth_read_triton(
    streams: torch.Tensor,
    proj_pre: torch.Tensor,
    alpha_pre: torch.Tensor,
    bias_pre: torch.Tensor,
) -> bool:
    if not (
        HAS_TRITON
        and is_cuda_bf16(streams)
        and streams.is_contiguous()
        and streams.ndim >= 2
        and streams.size(-2) == 4
        and streams.numel() > 0
        and streams.size(-1) <= 2048
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    ):
        return False
    d = streams.size(-1)
    return (
        proj_pre.shape == (4 * d, 4)
        and alpha_pre.shape == (1,)
        and bias_pre.shape == (4,)
        and all(p.device == streams.device for p in (proj_pre, alpha_pre, bias_pre))
    )


def msar_depth_read(
    streams: torch.Tensor,
    proj_pre: torch.Tensor,
    alpha_pre: torch.Tensor,
    bias_pre: torch.Tensor,
    *,
    fused: bool | None = None,
) -> torch.Tensor:
    """Scalar-per-stream HPre reduction over `[..., 4, D]` MSAR streams."""
    if fused is False:
        return msar_depth_read_ref(streams, proj_pre, alpha_pre, bias_pre)
    merged = streams
    plain = _plain_streams(streams)
    ok = _can_use_depth_read_triton(plain, proj_pre, alpha_pre, bias_pre)
    if fused is True and not ok:
        raise ValueError(
            "fused MSAR depth read requires contiguous CUDA BF16 [..., 4, D] streams "
            "(D <= 2048) under CUDA BF16 autocast with Triton"
        )
    if ok:
        d = plain.size(-1)
        wrap = (
            torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and d > 128
            and d % 128 == 0
            and plain.numel() >= 64 * d
        )
        params = (proj_pre, alpha_pre, bias_pre)
        if not (
            d % 32 == 0
            and plain.device.index == torch.cuda.current_device()
            and all(
                p.dtype == torch.float32
                and p.device == plain.device
                and p.is_contiguous()
                and not p.is_neg()
                for p in params
            )
        ):
            params = tuple(p.to(plain.dtype).resolve_neg().contiguous() for p in params)
        return _propagate_residual(merged, _DepthRead.apply(plain, *params, wrap))
    return msar_depth_read_ref(plain, proj_pre, alpha_pre, bias_pre)


if HAS_TRITON:
    @triton.jit
    def _depth_pack(Proj, Alpha, Bias, Wt, A, B, N: tl.constexpr, BLOCK: tl.constexpr):
        # Fold the three autocast copies into the projection transpose.
        # Each lane reads a contiguous float4 and emits one channel per gate.
        row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        gates = tl.arange(0, 4)
        w = tl.load(Proj + row[:, None] * 4 + gates[None, :])
        even, odd = tl.split(tl.reshape(w, (BLOCK, 2, 2)))
        w0, w2 = tl.split(even)
        w1, w3 = tl.split(odd)
        weights = (w0, w1, w2, w3)
        for i in tl.static_range(4):
            tl.store(Wt + i * N + row, weights[i])
        if tl.program_id(0) == 0:
            tl.store(A, tl.load(Alpha))
            tl.store(B + gates, tl.load(Bias + gates))


    @triton.jit
    def _depth_add(s0, a0, b0, c0, d0, s1, a1, b1, c1, d1):
        return s0 + s1, a0 + a1, b0 + b1, c0 + c1, d0 + d1


    @triton.jit
    def _depth_fwd(X, Wt, Alpha, Bias, Z, Gates, Inv, Out,
                   D: tl.constexpr, BD: tl.constexpr, CHUNKS: tl.constexpr, Amp=None, Scale=None):
        # Reuse each channel tile for the RMS and all four projections.
        # A single reduction combines five FP32 sums across the CTA.
        row = tl.program_id(0)
        col = tl.arange(0, BD)
        xs = ()
        ss = tl.full((BD,), 0., tl.float32)
        dots = ()
        for n in tl.static_range(4):
            dots += (tl.full((BD,), 0., tl.float32),)
        for i in tl.static_range(4):
            for k in tl.static_range(CHUNKS):
                d = k * BD + col
                x = tl.load(X + (row * 4 + i) * D + d, d < D, 0.).to(tl.float32)
                xs += (x,)
                ss += x * x
                updated = ()
                for n in tl.static_range(4):
                    w = tl.load(Wt + (n * 4 + i) * D + d, d < D, 0.).to(tl.float32)
                    updated += (dots[n] + x * w,)
                dots = updated
        totals = tl.reduce((ss,) + dots, 0, _depth_add)
        ms = totals[0] * (1. / (4 * D))
        inv = tl.rsqrt(tl.where(ms > 0., ms, 1.))
        tl.store(Inv + row, tl.where(ms > 0., inv, -1.))

        a = tl.load(Alpha).to(tl.bfloat16).to(tl.float32)
        gates = ()
        for i in tl.static_range(4):
            z = totals[i + 1].to(tl.bfloat16)
            tl.store(Z + row * 4 + i, z)
            bias = tl.load(Bias + i).to(tl.bfloat16).to(tl.float32)
            gate = tl.sigmoid(z.to(tl.float32) * inv * a + bias)
            gates += (gate,)
            tl.store(Gates + row * 4 + i, gate)
        ys = ()
        for k in tl.static_range(CHUNKS):
            d = k * BD + col
            out = tl.full((BD,), 0., tl.float32)
            for i in tl.static_range(4):
                out += xs[i * CHUNKS + k] * gates[i]
            tl.store(Out + row * D + d, out, d < D)
            ys += (out,)
        if Amp is not None:
            # Each CTA owns an entire row. After publishing the projection,
            # reload it in 128-channel tiles while it is still in L2. This
            # preserves the standalone RMSNorm sum order without exchanging
            # each of the projection tiles separately in shared memory.
            tl.static_assert(D == BD * CHUNKS and D % 128 == 0)
            tl.debug_barrier()
            acc = tl.full((128,), 0., tl.float32)
            for start in tl.static_range(0, D, 128):
                off = row * D + start + tl.arange(0, 128)
                x = tl.load(Out + off, cache_modifier=".cg")
                acc += libdevice.mul_rn(x, x)
            dot = _depth_row_sum(acc)
            scale = tl.rsqrt(libdevice.mul_rn(dot, 1. / D) + 2. ** -23)
            tl.store(Scale + row, scale)
            for k in tl.static_range(CHUNKS):
                tl.store(Amp + row * D + k * BD + col, ys[k] * scale)


    @triton.jit
    def _sum_gates(a0, a1, a2, a3, b0, b1, b2, b3):
        return a0 + b0, a1 + b1, a2 + b2, a3 + b3


    @triton.jit
    def _depth_row_sum(values):
        # ATen's contiguous FP32 reduction assigns a float4 per lane.
        a, b = tl.split(tl.reshape(values, (32, 2, 2)))
        v0, v2 = tl.split(a)
        v1, v3 = tl.split(b)
        s = v0 + v1 + v2 + v3
        for i in tl.static_range(4):
            s = tl.sum(tl.reshape(s, (16 >> i, 2)), 1)
        return tl.sum(s, 0)


    @triton.jit
    def _norm_gradient_row(X, Grad, Scale, row, D: tl.constexpr, BD: tl.constexpr):
        # Match the 128-channel RMSNorm reduction before switching to the
        # wider, two-warp stream layout. Round the products separately here
        # while keeping fused multiply-adds in the projection derivative.
        tl.static_assert(BD == 2048 and D % 128 == 0)
        acc = tl.full((128,), 0., tl.float32)
        xs = ()
        gs = ()
        for i in tl.static_range(D // 128):
            off = row * D + i * 128 + tl.arange(0, 128)
            x = tl.load(X + off)
            g = tl.load(Grad + off).to(tl.float32)
            acc += libdevice.mul_rn(x, g)
            xs += (x,)
            gs += (g,)
        scale = tl.load(Scale + row)
        coeff = (_depth_row_sum(acc) * (-0.5 * (scale * scale * scale))) * (1. / D)

        # Assemble one padded row in registers, avoiding a full FP32
        # intermediate store and reload between the two backward passes.
        parts = ()
        for i in tl.static_range(BD // 128):
            if i < D // 128:
                dh = libdevice.mul_rn(gs[i], scale) + libdevice.mul_rn(2. * xs[i], coeff)
            else:
                dh = tl.full((128,), 0., tl.float32)
            parts += (dh,)
        for level in tl.static_range(4):
            joined = ()
            for i in tl.static_range(8 >> level):
                pair = tl.join(parts[2 * i], parts[2 * i + 1])
                joined += (tl.reshape(tl.trans(pair), (256 << level,)),)
            parts = joined
        return parts[0]


    @triton.jit
    def _depth_bwd(X, Z, Wt, Alpha, Gates, Inv, Grad, DX, DZ, DA, DB,
                   D: tl.constexpr, BD: tl.constexpr, Norm=None, Scale=None):
        row = tl.program_id(0)
        col = tl.arange(0, BD)
        live = col < D
        if Norm is None:
            dh = tl.load(Grad + row * D + col, live, 0.).to(tl.float32)
        else:
            dh = _norm_gradient_row(Norm, Grad, Scale, row, D, BD)
        a = tl.load(Alpha).to(tl.float32)
        saved_inv = tl.load(Inv + row).to(tl.float32)
        inv = tl.where(saved_inv >= 0., saved_inv, 1.)
        dinv = 0.
        gates = ()
        xs = ()
        dzs = ()
        for i in tl.static_range(4):
            x = tl.load(X + (row * 4 + i) * D + col, live, 0.).to(tl.float32)
            xs += (x,)
        # Reduce all four gate gradients together. A single cross-warp
        # exchange suffices and the four FP32 sums remain independent.
        dgs = tl.reduce((dh * xs[0], dh * xs[1], dh * xs[2], dh * xs[3]), 0, _sum_gates)
        for i in tl.static_range(4):
            z = tl.load(Z + row * 4 + i).to(tl.float32)
            gate = tl.load(Gates + row * 4 + i).to(tl.float32)
            gates += (gate,)
            dg = dgs[i]
            db = dg * (1. - gate) * gate
            tl.store(DB + row * 4 + i, db)
            tl.store(DA + row * 4 + i, db * (z * inv))
            dl = db * a
            dinv += dl * z
            dz = (dl * inv).to(tl.bfloat16).to(tl.float32)
            dzs += (dz,)
            tl.store(DZ + row * 4 + i, dz)

        # The zero mean-square branch is constant and has zero derivative.
        dms = -0.5 * dinv * inv * inv * inv
        dsq = tl.where(saved_inv >= 0., dms * (1. / (4 * D)), 0.)
        # Consume the most recently loaded stream first to shorten live ranges.
        for i in tl.static_range(3, -1, -1):
            linear = tl.full((BD,), 0., tl.float32)
            for j in tl.static_range(4):
                w = tl.load(Wt + (j * 4 + i) * D + col, live, 0.).to(tl.float32)
                linear += dzs[j] * w
            direct = (dh * gates[i]).to(tl.bfloat16)
            norm = (2. * xs[i] * dsq).to(tl.bfloat16)
            dx = direct + (linear.to(tl.bfloat16) + norm)
            tl.store(DX + (row * 4 + i) * D + col, dx, live)


    @triton.jit
    def _dproj_partial(X, DZ, Part, DA, DB, PA, PB, M, N: tl.constexpr,
                       BLOCK: tl.constexpr, BD: tl.constexpr, STAGES: tl.constexpr):
        # Load eight rows of four BF16 coefficients in one warp. Broadcast
        # pairs in registers and accumulate the 128 outer products in
        # their original order in FP32.
        tile = tl.program_id(1)
        col = tl.program_id(0) * BD + tl.arange(0, BD)
        acc = ()
        for n in tl.static_range(4):
            acc += (tl.full((BD,), 0., tl.float32),)
        for base in tl.range(0, BLOCK, 8, num_stages=STAGES):
            start = tile * BLOCK + base
            pairs = start * 2 + tl.arange(0, 16)
            packed = tl.load(DZ.to(tl.pointer_type(tl.uint32)) + pairs, pairs < M * 2, 0)
            xs = ()
            for i in tl.static_range(8):
                xs += (tl.load(X + (start + i) * N + col, start + i < M, 0.),)
            for i in tl.static_range(8):
                x = xs[i].to(tl.float32)
                updated = ()
                for j in tl.static_range(2):
                    z = tl.gather(packed, tl.full((1,), i * 2 + j, tl.int32), axis=0)
                    lo = (z << 16).to(tl.float32, bitcast=True)
                    hi = (z & 0xffff0000).to(tl.float32, bitcast=True)
                    updated += (acc[2 * j] + lo * x, acc[2 * j + 1] + hi * x)
                acc = updated
        for n in tl.static_range(4):
            tl.store(Part + (tile * 4 + n) * N + col, acc[n])

        # The first channel block also reduces the alpha and bias gradients
        # of this token tile. Only alpha is shared across the four streams.
        if tl.program_id(0) == 0:
            rows = tile * BLOCK + tl.arange(0, BLOCK)
            streams = tl.arange(0, 4)
            idx = rows[:, None] * 4 + streams[None, :]
            a = tl.load(DA + idx, rows[:, None] < M, 0.)
            b = tl.load(DB + idx, rows[:, None] < M, 0.)
            tl.store(PA + tile, tl.sum(a))
            tl.store(PB + tile * 4 + streams, tl.sum(b, 0))


    @triton.jit
    def _dproj_reduce(Part, DW, PA, PB, Aout, Bout, TILES, N: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr):
        col = tl.program_id(0) * BD + tl.arange(0, BD)
        n = tl.program_id(1)
        tiles = tl.arange(0, BT)
        p = tl.load(Part + (tiles[:, None] * 4 + n) * N + col[None, :], tiles[:, None] < TILES, 0.)
        # The original cast's backward widens the already rounded BF16
        # gradient. Keep that rounding even for a direct FP32 destination.
        tl.store(DW + col * 4 + n, tl.sum(p, 0).to(tl.bfloat16))
        if (tl.program_id(0) == 0) & (n == 0):
            streams = tl.arange(0, 4)
            a = tl.load(PA + tiles, tiles < TILES, 0.)
            b = tl.load(PB + tiles[:, None] * 4 + streams[None, :], tiles[:, None] < TILES, 0.)
            tl.store(Aout, tl.sum(a, 0).to(tl.bfloat16))
            tl.store(Bout + streams, tl.sum(b, 0).to(tl.bfloat16))


    def _parameter_grads(streams, dz, da, db, dtype):
        m = dz.shape[0]
        x = streams.view(m, -1)
        n = x.shape[1]
        block = 128
        tiles = triton.cdiv(m, block)
        # Require enough parallel channel tiles to saturate the device.
        # Bound the reduction width and scratch space on long sequences.
        if n % 128 or tiles * n // 128 < 2048 or tiles > 256:
            grads = x.t() @ dz, da.sum().view(1).to(x.dtype), db.sum(0).to(x.dtype)
            return tuple(g.to(dtype) for g in grads)
        bd = 256 if n % 256 == 0 else 128
        stages = 3 if tiles * n // bd < 2048 else 2
        parts = x.new_empty((tiles, 4, n), dtype=torch.float32)
        pa = da.new_empty((tiles,))
        pb = db.new_empty((tiles, 4))
        dw = x.new_empty((n, 4), dtype=dtype)
        dalpha = x.new_empty((1,), dtype=dtype)
        dbias = x.new_empty((4,), dtype=dtype)
        _launch_rows(
            _dproj_partial, (n // bd, tiles),
            x, dz, parts, da, db, pa, pb, m, n, block, bd, stages, num_warps=1, num_stages=stages)
        _launch_rows(
            _dproj_reduce, (n // 32, 4),
            parts, dw, pa, pb, dalpha, dbias, tiles, n,
            triton.next_power_of_2(tiles), 32, num_warps=1)
        return dw, dalpha, dbias


    @triton.jit
    def _depth_norm_kernel(X, G, Scale, Out, D: tl.constexpr, Amp=None, OWNED: tl.constexpr = False):
        row = tl.program_id(0)
        base = row.to(tl.int64) * D + tl.arange(0, 128)
        # A warp transfers eight BF16 values per lane, then uses two
        # successive groups of four for the same FP32 reduction order.
        PAIR: tl.constexpr = (Amp is not None or OWNED) and (D >= 1024 and D % 256 == 0)
        if PAIR:
            wide = row.to(tl.int64) * D + tl.arange(0, 256)
        # Separate FP32 products and adds preserve the rounding used by
        # the unweighted, last-axis torch.nn.functional.rms_norm.
        acc = tl.full((128,), 0., tl.float32)
        xs = ()
        gs = ()
        for start in tl.static_range(0, D, 128):
            x = tl.load(X + base + start)
            xs += (x,)
            if G is None:
                acc += x * x
            else:
                if PAIR:
                    if start % 256 == 0:
                        raw = tl.load(G + wide + start)
                        if Amp is not None and not OWNED:
                            tl.store(Amp + wide + start, raw)
                        first, second = tl.split(tl.trans(tl.reshape(raw, (2, 128))))
                        g = first.to(tl.float32)
                    else:
                        g = second.to(tl.float32)
                else:
                    g = tl.load(G + base + start).to(tl.float32)
                    if Amp is not None and not OWNED:
                        tl.store(Amp + base + start, g)
                gs += (g,)
                acc += x * g
        dot = _depth_row_sum(acc)
        if G is None:
            # RMSNorm uses the FP32 machine epsilon by default.
            scale = tl.rsqrt(dot * (1. / D) + 2. ** -23)
            tl.store(Scale + row, scale)
        else:
            scale = tl.load(Scale + row)
            coeff = (dot * (-0.5 * (scale * scale * scale))) * (1. / D)
        for i in tl.static_range(D // 128):
            if G is None:
                y = xs[i] * scale
            else:
                y = gs[i] * scale + coeff * (2. * xs[i])
            if Out is not None:
                tl.store(Out + base + i * 128, y)
            # With a private gradient, Amp can instead receive the BF16
            # derivative needed on the other side of a residual addition.
            if Amp is not None and (G is None or OWNED):
                if PAIR:
                    if i % 2 == 0:
                        lo = y.to(tl.bfloat16)
                        if G is None:
                            hi = (xs[i + 1] * scale).to(tl.bfloat16)
                        else:
                            hi = (gs[i + 1] * scale + coeff * (2. * xs[i + 1])).to(tl.bfloat16)
                        pair = tl.reshape(tl.trans(tl.join(lo, hi)), (256,))
                        tl.store(Amp + wide + i * 128, pair)
                else:
                    tl.store(Amp + base + i * 128, y)


    class _NormGradient(_DeferredQueries, torch.Tensor):
        """Keep private RMSNorm operands until DepthRead consumes its gradient."""

        __torch_function__ = torch._C._disabled_torch_function_impl

        @staticmethod
        def __new__(cls, x, grad, scale):
            out = torch.Tensor._make_wrapper_subclass(
                cls, x.shape, strides=x.stride(), dtype=x.dtype, device=x.device)
            # The FP32 input and BF16 cast gradient own private snapshots.
            # The short scale vector may also be exposed by saved-tensor hooks.
            out._operands = x, grad, scale.clone()
            return out

        def _replace_storage(self, value):
            self._operands = None
            self._dense = value

        def _materialize_impl(self, residual=None):
            if self._operands is not None:
                x, grad, scale = self._operands
                with torch.cuda.device(x.device):
                    dx = torch.empty_like(x)
                    _depth_norm_kernel[(scale.numel(),)](
                        x, grad, scale, dx, x.size(-1), residual, OWNED=True, num_warps=1, enable_fp_fusion=False)
                self._replace_storage(dx)
            return self._dense


    # cuBLASLt and cuDNN both take cudaStream_t. Fetch the current
    # stream on every launch, including graph capture and backward, without
    # constructing a Python Stream object for each projection.
    _stream_handle = getattr(torch._C, "_cuda_getCurrentRawStream", None)
    if _stream_handle is None:
        def _stream_handle(index):
            return torch.cuda.current_stream(index).cuda_stream


    def _stream_key(device):
        return device, _stream_handle(device.index)


    # Pure tags. No saved activation has to survive on the cast edge.
    _NORM_CAST = object()
    _SQUARE_CAST = object()


    class _DepthNorm(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, cache):
            # The freshly projected FP32 input is also saved for backward.
            # Keep that input private so the FP32 output can use it on demand.
            deferred = cache and type(x) is _DepthValue and x._private
            raw = x._snapshot if deferred else x
            d = raw.size(-1)
            rows = raw.numel() // d
            # Transfer ownership once. A second call needs independent
            # buffers because a saved-tensor hook may expose the first pair.
            prepared = x.__dict__.pop("_depth_rms", None) if deferred else None
            y = None if deferred else torch.empty_like(raw)
            if prepared is not None and not x._version and prepared[0] == _stream_key(raw.device):
                _, scale, amp = prepared
            else:
                scale = raw.new_empty((rows,))
                amp = torch.empty_like(raw, dtype=torch.bfloat16) if cache else None
                _launch_rows(_depth_norm_kernel, (rows,), raw, None, scale, y, d, amp, False,
                             num_warps=1, enable_fp_fusion=False)
            ctx.save_for_backward(x, scale)
            if cache:
                if deferred:
                    x._shared = True
                # The dense fallback must invalidate its AMP copy on aliases too.
                y = _DepthValue(raw if deferred else y, amp, deferred=deferred)
                # Do not unpack saved-tensor hooks when only the cast needs a derivative.
                ctx._depth_inputs = _NORM_CAST
            return y

        @staticmethod
        def backward(ctx, grad):
            x, scale = ctx.saved_tensors
            private = type(x) is _DepthValue and x._private and not torch.is_grad_enabled()
            shared = private and x._shared
            if private:
                x = x._snapshot
            if x.shape != grad.shape or x.numel() != scale.numel() * grad.size(-1):
                raise RuntimeError("RMSNorm input or scale changed shape after the forward pass")
            d = x.size(-1)
            if torch.is_grad_enabled():
                inv = torch.rsqrt(x.square().mean(-1, keepdim=True) + torch.finfo(x.dtype).eps)
                return grad * inv - x * inv.pow(3) * (grad * x).mean(-1, keepdim=True), None
            # Read the unexposed cast operand directly. An alias or an
            # in-place hook invalidates the snapshot before storage escapes.
            compact = False
            if type(grad) is _CompactQueries:
                if (not grad._msar_materialized and grad._version == 0
                        and getattr(grad, "_cast_kind", None) is _NORM_CAST):
                    grad = grad._snapshot
                    compact = True
                    if (shared and 1024 < d <= 1536 and d % 128 == 0
                            and type(scale) is torch.Tensor and scale.dtype == torch.float32
                            and scale.is_contiguous() and not scale.is_neg()
                            and scale.device == grad.device == x.device
                            and not torch.is_inference_mode_enabled() and torch.version.cuda is not None
                            and torch.cuda.get_device_capability(x.device)[0] == 9):
                        return _NormGradient(x, grad, scale), None
                else:
                    grad = grad._materialize()
            x = _flat_saved(x)
            scale = _flat_saved(scale)
            dx = torch.empty_like(x)
            _depth_norm_kernel[(scale.numel(),)](
                x, grad.resolve_neg().contiguous(), scale, dx, d, OWNED=compact, num_warps=1, enable_fp_fusion=False)
            return dx, None


    class _DepthCast(torch.autograd.Function):
        """Vectorized cast gradient for linear inputs and projection weights."""

        @staticmethod
        def forward(ctx, x, amp, inputs):
            ctx.inputs = inputs
            return x.bfloat16() if amp is None else amp

        @staticmethod
        def backward(ctx, grad):
            if (torch.is_grad_enabled() or type(grad) is not torch.Tensor
                    or not grad.is_contiguous() or grad.is_neg()
                    or grad.device.index != torch.cuda.current_device()):
                return grad.float(), None, None
            if ctx.inputs is not None and not torch.is_inference_mode_enabled():
                result = _cast_snapshot(grad, ctx.inputs, owned=False)
                if result is not None:
                    return result, None, None
            out = torch.empty_like(grad, dtype=torch.float32)
            _launch_rows(_query_copy, (triton.cdiv(out.numel(), 2048),), grad, out, out.numel(), False, 2048, None)
            return out, None, None


    def _cast_snapshot(grad, inputs, owned):
        # An explicit projection backward owns its freshly allocated matmul
        # result. A gradient from another consumer needs a separate copy.
        if grad.dtype != torch.bfloat16:
            return None
        out = _CompactQueries(grad if owned else grad.clone(), None)
        out._cast_kind = inputs
        return out


    class _ProjectionPlan:
        """cuBLASLt BF16 GEMM with FP32 accumulation and no split-K.

        The default heuristic often picks a 192x192 tile for wide projections.
        Smaller tiles improve the last wave and overlap loads with computation.
        Descriptors belong to a host thread and device. Only layout metadata
        is retained, never tensor pointers, streams or workspace allocations.
        """

        def __init__(self, m, n, k, transpose, transpose_lhs=False):
            import ctypes as ct

            # CUDA 12 cuBLASLt ABI. Validate the config with AlgoCheck before
            # using it, including the per-call workspace size.
            class Result(ct.Structure):
                _fields_ = [("algo", ct.c_uint64 * 8), ("workspace", ct.c_size_t),
                            ("state", ct.c_int), ("waves", ct.c_float), ("reserved", ct.c_int * 4)]

            lt = ct.CDLL("libcublasLt.so.12")
            ptr, ref, size = ct.c_void_p, ct.byref, ct.c_size_t
            self.matmul = lt.cublasLtMatmul
            self.matmul.argtypes = [ptr] * 14 + [size, ptr]

            def check(status):
                if status:
                    raise RuntimeError(f"cuBLASLt projection plan failed ({status})")

            def create(make, destroy, *args):
                handle = ptr()
                check(make(ref(handle), *args))
                weakref.finalize(self, destroy, handle)
                return handle

            # Column-major views compute Y^T = op(W)^T @ op(X)^T.
            bf16, fp32, compute32 = 14, 0, 68  # CUDA_R_16BF, CUDA_R_32F, CUBLAS_COMPUTE_32F

            def layout(rows, cols):
                return create(lt.cublasLtMatrixLayoutCreate, lt.cublasLtMatrixLayoutDestroy,
                              bf16, size(rows), size(cols), size(rows))

            self.handle = create(lt.cublasLtCreate, lt.cublasLtDestroy)
            self.desc = create(lt.cublasLtMatmulDescCreate, lt.cublasLtMatmulDescDestroy, compute32, fp32)
            if transpose:
                # CUBLASLT_MATMUL_DESC_TRANSA = CUBLAS_OP_T
                check(lt.cublasLtMatmulDescSetAttribute(self.desc, 3, ref(ct.c_int(1)), size(4)))
            self.a = layout(k, n) if transpose else layout(n, k)
            # For dW = dY^T @ X, transpose dY via the descriptor. The
            # result uses the original row-major layout of the weights.
            self.transpose_lhs = transpose_lhs
            if transpose_lhs:
                # CUBLASLT_MATMUL_DESC_TRANSB = CUBLAS_OP_T
                check(lt.cublasLtMatmulDescSetAttribute(self.desc, 4, ref(ct.c_int(1)), size(4)))
            self.b = layout(m, k) if transpose_lhs else layout(k, m)
            self.c = layout(n, m)
            self.n = n

            # For forward and dX, favor a full final wave with at most
            # 1% padding. Weight gradients have a separate tile geometry.
            rows = (m + 159) // 160
            cols = (n + 175) // 176
            if transpose and n >= 16384:
                # A wide output has many waves even with a 176-column
                # tile. The larger tile reduces activation traffic.
                tile, option, cluster = 201, 2, 5  # 176x128, 1x2
            elif transpose_lhs and m >= 16384 and m >= 8 * n:
                tile, option, cluster = 24, 7, 5  # 256x128, 1x2
            elif transpose_lhs:
                tile, option, cluster = 413, 5, 3  # 128x216, 2x1
            elif rows * 160 <= 1.01 * m and rows * (n // 128) % 132 == 0:
                tile, option, cluster = 29, 1, 3  # 128x160, 2x1
            elif cols * 176 <= 1.01 * n and cols * (m // 128) % 132 >= 120:
                tile, option, cluster = 201, 2, 5  # 176x128, 1x2
            elif transpose and n == 3 * k and m % 256 == 0:
                # For packed QKV, use the longer token tile when the last
                # wave is within 36 blocks of full. Otherwise pair
                # token blocks to reuse the same projection weights.
                tokens = (m + 151) // 152
                tail = tokens * (n // 128) % 132
                if n % 256 == 0 and tokens * 152 <= 1.01 * m and (tail == 0 or tail >= 96):
                    tile, option, cluster = 407, 1, 3  # 128x152, 2x1
                else:
                    tile, option, cluster = 20, 2, 5  # 128x128, 1x2
            else:
                tile, option, cluster = 20, 2, 2  # 128x128, 1x1

            # Algorithm 66 on sm_90, tile ID, custom option, 64xAUTO
            # stages and CTA cluster shape. Keep the default single K split.
            algo = (ct.c_uint64 * 8)()
            check(lt.cublasLtMatmulAlgoInit(self.handle, compute32, fp32, bf16, bf16, bf16, bf16, 66, ref(algo)))
            for key, value in ((1, tile), (5, option), (6, 35), (8, cluster)):
                attr = ct.c_uint16(value) if key == 8 else ct.c_uint32(value)
                check(lt.cublasLtMatmulAlgoConfigSetAttribute(ref(algo), key, ref(attr), size(ct.sizeof(attr))))
            result = Result()
            check(lt.cublasLtMatmulAlgoCheck(self.handle, self.desc, self.a, self.b, self.c, self.c,
                                            ref(algo), ref(result)))
            check(result.state)
            if result.workspace > 4096:
                raise RuntimeError("Unsupported projection workspace")
            self.workspace = result.workspace
            self.algo = ref(algo)
            self.one, self.zero = ref(ct.c_float(1)), ref(ct.c_float(0))

        def run(self, x, weight):
            shape = (x.size(1), self.n) if self.transpose_lhs else (*x.shape[:-1], self.n)
            y = x.new_empty(shape)
            workspace = x.new_empty((self.workspace,), dtype=torch.uint8) if self.workspace else None
            out = y.data_ptr()
            status = self.matmul(self.handle, self.desc, self.one, weight.data_ptr(), self.a, x.data_ptr(), self.b,
                                 self.zero, out, self.c, out, self.c, self.algo,
                                 workspace.data_ptr() if workspace is not None else None,
                                 self.workspace, _stream_handle(x.get_device()))
            if status == 15:  # CUBLAS_STATUS_NOT_SUPPORTED
                return None
            if status:
                raise RuntimeError(f"cuBLASLt projection failed ({status})")
            return y


    @functools.lru_cache(maxsize=32)
    def _projection_plan(thread, device, shape, weight_shape, transpose, transpose_lhs):
        # Eligibility and tile geometry depend on the shapes only. Cache
        # negative results as well, especially for contracting projections.
        n, k = weight_shape if transpose else weight_shape[::-1]
        if transpose_lhs:
            if len(shape) != 2 or shape[0] != k or k % 128 or not 4096 <= k <= 32768:
                return None
            m = shape[1]
            # The packed projection uses exactly two waves of 128x216 tiles.
            vocab = 1024 <= n <= 8192 and 16384 <= m <= 65536 and m >= 8 * n and m % 128 == 0
            if n % 256 or (not vocab and (n // 128) * triton.cdiv(m, 216) != 264):
                return None
        else:
            if (shape[-1] != k or k % 128 or n % 128
                    or not 1024 <= k <= 8192
                    or not (1024 <= n <= 8192 or (transpose and 16384 <= n <= 65536 and n >= 8 * k))):
                return None
            m = shape.numel() // k
            if not 4096 <= m <= 32768 or m % 128:
                return None
            # Keep native contracting GEMMs unless 128x160 fills the GPU.
            if n < k and ((m + 159) // 160 * (n // 128)) % 132:
                return None
        props = torch.cuda.get_device_properties(device)
        if (props.major, props.minor, props.multi_processor_count) != (9, 0, 132):
            return None
        try:
            return _ProjectionPlan(m, n, k, transpose, transpose_lhs)
        except (AttributeError, OSError, RuntimeError):
            return None


    def _projection_mm(x, weight, transpose, *, transpose_lhs=False):
        # Hooks can change the layout, dtype, device or alignment without
        # changing the shape. Recheck all of them before passing pointers.
        if (not torch.is_grad_enabled() and type(x) is torch.Tensor and type(weight) is torch.Tensor
                and x.is_cuda and not x.is_nested and not weight.is_nested and x.ndim >= 2 and weight.ndim == 2
                and (device := x.get_device()) == torch.cuda.current_device()):
            plan = _projection_plan(threading.current_thread(), device, x.shape, weight.shape, transpose, transpose_lhs)
            if (plan is not None and weight.is_cuda and weight.get_device() == device
                    and x.dtype == weight.dtype == torch.bfloat16 and x.layout == weight.layout == torch.strided
                    and x.is_contiguous() and weight.is_contiguous() and not x.is_neg() and not weight.is_neg()
                    and (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") == torch.bfloat16)
                    and x.data_ptr() % 256 == weight.data_ptr() % 256 == 0):
                out = plan.run(x, weight)
                if out is not None:
                    return out
        if transpose_lhs:
            return x.t() @ weight
        return torch.nn.functional.linear(x, weight) if transpose else x @ weight


    class _DepthLinear(torch.autograd.Function):
        """Bias-free AMP linear with a private input gradient."""

        @staticmethod
        def forward(ctx, x, amp, weight, inputs):
            ctx.inputs = inputs
            ctx.set_materialize_grads(False)
            # Save a distinct view and return it as an auxiliary output.
            # Its grad_fn connects the weight gradient to the FP32 input
            # for higher derivatives without allocating another cast.
            amp = amp.view_as(amp)
            ctx.save_for_backward(weight, amp)
            out = _projection_mm(amp, weight, True)
            # Keep a fresh expansion private until its first consumer. Packed
            # QKV typically goes straight to chunk(), which exposes aliases.
            if (inputs is _NORM_CAST and type(out) is torch.Tensor
                    and torch.version.cuda is not None and out.is_cuda
                    and out.dtype == torch.bfloat16 and out.is_contiguous() and not out.is_neg()
                    and 3 * amp.size(-1) < out.size(-1) < 8 * amp.size(-1) and out.numel() >= 65536):
                out = _PrivateProjection(out)
            return out, amp

        @staticmethod
        def backward(ctx, grad, grad_amp):
            if grad is None:
                return (None if grad_amp is None else grad_amp.float()), None, None, None
            # Restore the original row-major operands before choosing
            # the projection plan, including the native dW fallback.
            weight, amp = map(_flat_saved, ctx.saved_tensors)
            dy = grad.reshape(-1, weight.size(0))
            dx = _projection_mm(dy, weight, False).view(amp.shape)
            x = amp.reshape(-1, amp.size(-1))
            if dy.size(1) == 3 * x.size(1) or dy.size(1) >= 8 * x.size(1):
                dw = _projection_mm(dy, x, False, transpose_lhs=True)
            else:
                dw = dy.t() @ x
            if grad_amp is not None:
                dx = dx + grad_amp
            if (not torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
                    and type(dx) is torch.Tensor and dx.dtype == torch.bfloat16
                    and dx.is_contiguous() and not dx.is_neg()
                    and dx.device.index == torch.cuda.current_device()):
                saved = _cast_snapshot(dx, ctx.inputs, owned=True)
                if saved is not None:
                    return saved, None, dw, None
            return dx.float(), None, dw, None


    @triton.jit
    def _depth_activation(X, G, Out, Square, N, BLOCK: tl.constexpr, Cast=None,
                          UNIFORM: tl.constexpr = False):
        # A private preactivation needs only the AMP square. In backward
        # the final threshold also masks the inactive products of raw x.
        offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < N
        x = tl.load(X + offsets, mask, 0.).to(tl.float32)
        if G is None:
            y = tl.where(x <= 0., 0., x)
            if Cast is not None:
                tl.store(Cast + offsets, y * y, mask)
            else:
                # Keep the FP32 round trip when only ReLU is requested:
                # folding it to a BF16 select would preserve NaN payloads.
                y = tl.inline_asm_elementwise("mov.b32 $0, $1;", constraints="=f,f",
                                              args=[y], dtype=tl.float32, is_pure=True, pack=1)
        else:
            if UNIFORM:
                g = tl.load(G).to(tl.float32)
            else:
                g = tl.load(G + offsets, mask, 0.).to(tl.float32)
            if Cast is not None:
                tl.store(Cast + offsets, g, mask)
            z = g * (2. * x)
            y = tl.where(x <= 0., 0., z)
            if Square is not None:
                tl.store(Square + offsets, z, mask)
        if Out is not None:
            tl.store(Out + offsets, y, mask)


    def _relu_operand(x, raw):
        # Use the same threshold and BF16 conversion even for signed zeros
        # and NaNs when a consumer requests the actual ReLU result.
        if not raw:
            return x
        with torch.cuda.device(x.device):
            y = torch.empty_like(x)
            _launch_rows(
                _depth_activation, (triton.cdiv(x.numel(), 512),),
                x, None, y, None, x.numel(), 512, None, False, num_warps=2)
            return y


    class _SquareGradient(_DeferredQueries, torch.Tensor):
        """Retain the operands of the intermediate gradient for hooks.

        Both operands are private BF16 snapshots. Recompute before
        exposing storage, preserving signed zeros and nonfinite products
        even at inactive ReLU positions.
        """

        __torch_function__ = torch._C._disabled_torch_function_impl

        @staticmethod
        def __new__(cls, y, grad, raw=False):
            out = torch.Tensor._make_wrapper_subclass(
                cls, y.shape, strides=y.stride(), dtype=y.dtype, device=y.device)
            out._operands = y, grad, raw
            return out

        def _replace_storage(self, value):
            self._operands = None
            self._dense = value

        def _materialize_impl(self):
            if self._operands is not None:
                y, g, raw = self._operands
                y = _relu_operand(y, raw)
                self._replace_storage((g.float() * (2. * y.float())).bfloat16())
            return self._dense


    def _activation_grad(y, grad, *, threshold):
        # A private BF16 pair can compute the final derivative directly.
        # General cotangents must expose the true intermediate gradient
        # since a hook can change its storage without a version bump.
        out = torch.empty_like(y)
        n = y.numel()
        block = 512 if threshold else 256
        _launch_rows(
            _depth_activation, (triton.cdiv(n, block),),
            y, grad, out if threshold else None, None if threshold else out,
            n, block, None, not any(grad.stride()), num_warps=block // 256)
        return out


    class _DepthRelu(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            raw = type(x) is _PrivateProjection
            if raw:
                x._shared = True
                x = x._snapshot
            out = None if raw else torch.empty_like(x)
            amp = torch.empty_like(x)
            n = x.numel()
            # A single output can use twice as many elements per block.
            block = 1024 if raw else 512
            _launch_rows(
                _depth_activation, (triton.cdiv(n, block),),
                x, None, out, None, n, block, amp, False, num_warps=block // 256)
            out = _DepthActivation(_ActivationBuffer(x if raw else out, raw))
            ctx.save_for_backward(out)
            out._depth_square = amp
            return out

        @staticmethod
        def backward(ctx, grad):
            y, = ctx.saved_tensors
            if type(y) is _DepthActivation and not torch.is_grad_enabled():
                y = y._buffer.value if y._buffer is not None else y._dense
                # Reuse the saved operand only when both backward nodes
                # received the same private tensor. Exposed gradients
                # already have dense storage and must use threshold_backward.
                if (type(grad) is _SquareGradient and grad._operands is not None
                        and grad._version == 0 and grad._operands[0] is y
                        and y.device.index == torch.cuda.current_device()):
                    return _activation_grad(y, grad._operands[1], threshold=True)
            return torch.ops.aten.threshold_backward.default(grad, y, 0.)


    class _DepthSquare(torch.autograd.Function):
        @staticmethod
        def forward(ctx, y, amp):
            # AMP square saves a separate widened operand. Share its private
            # BF16 storage until the ReLU or the saved operand exposes an
            # alias. Neither can write through to the other. Returning the
            # operand keeps the identity edge for higher derivatives.
            src = y._buffer
            saved = _ActivationBuffer(src.value, src.raw)
            saved.shared = src.shared = True
            operand = _DepthActivation(saved)
            ctx.set_materialize_grads(False)
            ctx.save_for_backward(operand)
            ctx._depth_inputs = _SQUARE_CAST
            return _DepthSquared(src.value, amp, src.raw), operand

        @staticmethod
        def backward(ctx, grad, grad_operand):
            if grad is None:
                return grad_operand, None
            y, = ctx.saved_tensors
            if grad_operand is not None:
                return (grad * (2 * y.float())).to(y.dtype) + grad_operand, None
            if type(grad) is _CompactQueries:
                if (not torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
                        and not grad._msar_materialized and grad._version == 0
                        and getattr(grad, "_cast_kind", None) is _SQUARE_CAST
                        and type(y) is _DepthActivation and y._buffer is not None
                        and not y._buffer.exposed and y._version == 0):
                    snapshot = grad._snapshot
                    value = y._buffer.value
                    if (snapshot.shape == value.shape and snapshot.device == value.device
                            and snapshot.is_contiguous() and not snapshot.is_neg()):
                        y._buffer.shared = True
                        return _SquareGradient(value, snapshot, y._buffer.raw), None
                grad = grad._materialize()
            if type(y) is _DepthActivation and not torch.is_grad_enabled():
                y = y._read()
            if (torch.is_grad_enabled() or type(grad) is not torch.Tensor
                    or grad.layout != torch.strided or (not grad.is_contiguous() and any(grad.stride()))
                    or grad.is_neg() or grad.is_inference()
                    or type(y) is not torch.Tensor or not y.is_contiguous() or y.is_neg() or y.is_inference()
                    or y.device != grad.device or grad.dtype != torch.float32 or y.shape != grad.shape
                    or not y.is_cuda or y.dtype != torch.bfloat16
                    or y.device.index != torch.cuda.current_device()):
                return (grad * (2 * y.float())).to(y.dtype), None
            return _activation_grad(y, grad, threshold=False), None


    def _propagate_residual(x, y):
        # Carry the identity edge only along the direct DepthRead MLP path.
        residual = getattr(x, "_msar_residual", None)
        if residual is not None and y.requires_grad:
            y._msar_residual = residual
        return y


    class _ActivationBuffer:
        """Shared by the ReLU and its detached aliases, including saved tensors."""

        def __init__(self, value, raw=False):
            self.value = value
            self.raw = raw
            self.shared = False
            self.exposed = False

        def expose(self):
            # A square already using the operand must retain its own version,
            # even for writes through .data or storage without a version bump.
            if self.raw:
                self.value = _relu_operand(self.value, True)
                self.raw = self.shared = False
            elif self.shared:
                self.value = self.value.clone()
                self.shared = False
            self.exposed = True
            return self.value.detach()


    class _DepthActivation(_DeferredQueries, torch.Tensor):
        __torch_function__ = torch._C._disabled_torch_function_impl

        @staticmethod
        def __new__(cls, buffer):
            y = buffer.value
            out = torch.Tensor._make_wrapper_subclass(
                cls, y.shape, strides=y.stride(), dtype=y.dtype, device=y.device)
            out._buffer = buffer
            return out

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            # Saving the ReLU output detaches it. Keep that alias linked
            # without exposing either operand or retaining the AMP copy.
            if (func is torch.ops.aten.detach.default and args[0]._buffer is not None
                    and not torch.is_inference_mode_enabled()):
                return cls(args[0]._buffer)
            return super().__torch_dispatch__(func, types, args, kwargs)

        def _replace_storage(self, value):
            self._buffer = None
            self._dense = value
            self.__dict__.pop("_depth_square", None)

        def _materialize_impl(self):
            if self._buffer is not None:
                self._replace_storage(self._buffer.expose())
            return self._dense

        def _read(self):
            if self._buffer is None:
                return self._dense
            return _relu_operand(self._buffer.value, self._buffer.raw)

        def square(self):
            saved = self.__dict__.pop("_depth_square", None)
            if (saved is not None and self.requires_grad and torch.is_grad_enabled()
                    and self._version == 0 and not self._buffer.exposed
                    and torch.is_autocast_enabled("cuda") and saved._version == 0):
                return _propagate_residual(self, _DepthSquare.apply(self, saved)[0])
            return super().square()


    @triton.jit
    def _depth_add_residual(X, R, Y, N, BLOCK: tl.constexpr):
        offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + offset, offset < N, 0.)
        r = tl.load(R + offset, offset < N, 0.)
        tl.store(Y + offset, x + r.to(tl.float32), offset < N)


    class _DepthResidual(torch.autograd.Function):
        """Add a BF16 residual in FP32 and preserve the RMSNorm fast path."""

        @staticmethod
        def forward(ctx, x, residual):
            # Reading a private projection here does not expose a writable alias.
            if type(x) is _DepthValue:
                x = x._snapshot
            out = torch.empty_like(x)
            n = out.numel()
            _depth_add_residual[(triton.cdiv(n, 2048),)](x, residual, out, n, 2048)
            y = _DepthValue(out)
            y._depth_residual = True
            return y

        @staticmethod
        def backward(ctx, grad):
            if not ctx.needs_input_grad[1]:
                return grad, None
            if (type(grad) is _NormGradient and grad._operands is not None and grad._version == 0
                    and not torch.is_grad_enabled() and not torch.is_inference_mode_enabled()):
                dr = torch.empty_like(grad._operands[1])
                grad._materialize_impl(dr)
                return grad, dr
            if (torch.is_grad_enabled() or type(grad) is not torch.Tensor
                    or not grad.is_contiguous() or grad.is_neg()
                    or grad.device.index != torch.cuda.current_device()):
                return grad, grad.bfloat16()
            dr = torch.empty_like(grad, dtype=torch.bfloat16)
            n = dr.numel()
            _launch_rows(_query_copy, (triton.cdiv(n, 2048),), grad, dr, n, False, 2048, None)
            return grad, dr


    @triton.jit
    def _depth_loss_bwd(LogP, Target, Weight, Grad, DX,
                        V: tl.constexpr, IGNORE, BLOCK: tl.constexpr):
        # The NLL cotangent has at most one nonzero entry in each row.
        # Its row sum is that same entry. Match the BF16 cast between
        # NLL and log-softmax, then evaluate the derivative in FP32.
        pid = tl.program_id(0)
        row = pid // (V // BLOCK)
        col = (pid % (V // BLOCK)) * BLOCK + tl.arange(0, BLOCK)
        offset = pid * BLOCK + tl.arange(0, BLOCK)
        lp = tl.load(LogP + offset).to(tl.float32)
        target = tl.load(Target + row)
        g = -tl.div_rn(tl.load(Grad), tl.load(Weight))
        g = tl.where(target == IGNORE, 0., g).to(tl.bfloat16).to(tl.float32)
        dlogp = tl.where(col == target, g, 0.)
        tl.store(DX + offset, dlogp - libdevice.exp(lp) * g)


    class _DepthLoss(torch.autograd.Function):
        """AMP cross entropy on a flattened DepthRead projection."""

        @staticmethod
        def forward(ctx, x, target, ignore):
            logp = torch.log_softmax(x, dim=-1, dtype=x.dtype)
            # Only the selected log probabilities participate in NLL.
            # Gather before the AMP cast and retain the native reduction,
            # including the handling of an entirely ignored minibatch.
            skip = target == ignore
            index = target.masked_fill(skip, 0)
            selected = logp.gather(1, index[:, None]).float()
            labels = -skip.long()
            loss, weight = torch.ops.aten.nll_loss_forward(selected, labels, None, 1, -1)
            ctx.ignore = ignore
            ctx.set_materialize_grads(False)
            ctx.save_for_backward(logp, target, weight)
            # Returning the intermediate keeps its edge for double backward.
            return loss, logp

        @staticmethod
        def backward(ctx, grad, dlogp):
            logp, target, weight = ctx.saved_tensors
            if (dlogp is None and grad is not None and not torch.is_grad_enabled()
                    and logp.device.index == torch.cuda.current_device()
                    and all(type(t) is torch.Tensor and t.layout == torch.strided
                            and t.device == logp.device and t.is_contiguous() and not t.is_neg()
                            for t in (grad, logp, target, weight))):
                dx = torch.empty_like(logp, dtype=torch.bfloat16)
                # Sixteen values per lane overlap the FP32 exponentials
                # and keep both BF16 memory operations vectorized.
                _depth_loss_bwd[(dx.numel() // 1024,)](
                    logp, target, weight, grad, dx, dx.size(1), ctx.ignore, 1024, num_warps=2)
                return dx, None, None
            if grad is not None:
                nll = torch.ops.aten.nll_loss_backward(
                    grad, logp.float(), target, None, 1, ctx.ignore, weight).bfloat16()
                dlogp = nll if dlogp is None else dlogp + nll
            dx = torch.ops.aten._log_softmax_backward_data(dlogp, logp, -1, logp.dtype)
            return dx.bfloat16(), None, None


    # Some AMP configurations promote the whole cross entropy to FP32.
    # Only specialize the split policy (BF16 log-softmax, FP32 NLL).
    _split_loss_amp = (torch.version.cuda is not None
                       and not torch._C._dispatch_has_kernel_for_dispatch_key("aten::cross_entropy_loss", "AutocastCUDA")
                       and torch._C._dispatch_has_kernel_for_dispatch_key("aten::nll_loss", "AutocastCUDA"))


    class _DepthLogits(torch.Tensor):
        """Preserve the depth projection through views that flatten tokens."""

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if not all(issubclass(cls, t) for t in types):
                return NotImplemented
            kwargs = kwargs or {}
            with torch._C.DisableTorchFunctionSubclass():
                if func in (torch.Tensor.view, torch.Tensor.reshape, torch.reshape, torch.Tensor.flatten, torch.flatten):
                    out = func(*args, **kwargs)
                    if out.ndim == 2 and out.requires_grad and out.dtype == torch.bfloat16:
                        return out.as_subclass(cls)
                    return out
                if (func is torch.nn.functional.cross_entropy and len(args) == 2
                        and type(args[0]) is cls and type(args[1]) is torch.Tensor
                        and kwargs.get("weight") is None and kwargs.get("size_average") is None
                        and kwargs.get("reduce") is None and kwargs.get("reduction", "mean") == "mean"
                        and type(kwargs.get("ignore_index", -100)) is int and kwargs.get("label_smoothing", 0.) == 0.
                        and torch.is_grad_enabled() and torch.is_autocast_enabled("cuda")
                        and not torch.compiler.is_compiling() and _split_loss_amp):
                    x, target = args
                    if (x.requires_grad and x.is_cuda and x.device == target.device
                            and x.device.index == torch.cuda.current_device() and x.ndim == 2
                            and x.dtype == torch.bfloat16 and x.is_contiguous() and not x.is_neg()
                            and target.dtype == torch.long and target.shape == (x.size(0),)
                            and target.is_contiguous() and not target.is_neg()
                            and x.size(1) % 1024 == 0 and 65536 <= x.numel() < 2**31):
                        return _DepthLoss.apply(x.as_subclass(torch.Tensor), target, kwargs.get("ignore_index", -100))[0]
                return func(*args, **kwargs)


    class _DepthOutput(torch.Tensor):
        """Share the BF16 autocast copy with RMSNorm or the squared activation.

        Preserve the full FP32 result for general consumers and gradient
        hooks. Only a direct AMP linear on an unmodified output
        can use the additional copy.
        """

        def __radd__(self, other):
            residual = getattr(self, "_msar_residual", None)
            if residual is not None and other is residual[0] and torch.is_grad_enabled():
                partial, version, identity = residual
                # Only substitute the unmodified original input. Views,
                # other skip paths and in-place updates use native autograd.
                if (self.requires_grad and partial._version == version and partial.grad_fn is not None
                        and identity.grad_fn is not None and self._version == 0
                        and partial.shape == self.shape and partial.dtype == self.dtype
                        and partial.data_ptr() == identity.data_ptr()
                        and (partial.grad_fn, partial.output_nr) == identity.grad_fn.next_functions[3]):
                    return identity + self.as_subclass(torch.Tensor)
            return super().__radd__(other)

        def __add__(self, other):
            if (type(self) in (_DepthOutput, _DepthValue) and type(other) in (torch.Tensor, _DepthOutput)
                    and torch.is_grad_enabled() and self.requires_grad and not torch.compiler.is_compiling()
                    and self.is_cuda and self.device == other.device and self.shape == other.shape
                    and self.dtype == torch.float32 and other.dtype == torch.bfloat16
                    and self.is_contiguous() and other.is_contiguous() and not self.is_neg()
                    and not other.is_neg() and self.numel() >= 65536
                    and self.device.index == torch.cuda.current_device()):
                if type(other) is _DepthOutput:
                    other = other.as_subclass(torch.Tensor)
                private = type(self) is _DepthValue and self._private
                return _DepthResidual.apply(self if private else self.as_subclass(torch.Tensor), other)
            return super().__add__(other)

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            # Projections and private normalized values may be siblings.
            # Let ordinary operations between them dispatch on dense storage.
            if not all(issubclass(cls, t) or issubclass(t, _DepthOutput) for t in types):
                return NotImplemented
            kwargs = kwargs or {}
            with torch._C.DisableTorchFunctionSubclass():
                if (func is torch.nn.functional.linear and args and type(args[0]) is cls
                        and torch.is_autocast_enabled("cuda")
                        and torch.get_autocast_dtype("cuda") == torch.bfloat16):
                    x = args[0]
                    amp = getattr(x, "_depth_amp", None)
                    if (amp is not None and x._version == 0 and amp._version == 0
                            and x.shape == amp.shape and x.device == amp.device and x.is_cuda
                            and x.is_contiguous() and x.dtype == torch.float32):
                        inputs = getattr(x.grad_fn, "_depth_inputs", None)
                        value = x if isinstance(x, _DeferredQueries) else x.as_subclass(torch.Tensor)
                        residual = getattr(x, "_depth_residual", False)
                        weight = args[1] if len(args) > 1 else None
                        joint = False
                        if (type(weight) in (torch.Tensor, nn.Parameter)
                                and weight.dtype == torch.float32 and weight.device == x.device
                                and weight.ndim == 2 and weight.numel() >= 65536
                                and weight.is_contiguous() and not weight.is_neg()
                                and weight.requires_grad and torch.is_grad_enabled()
                                and weight.device.index == torch.cuda.current_device()):
                            joint = (inputs is not None and x.requires_grad and x.ndim >= 2
                                     and x.size(-1) == weight.size(1) and not torch.compiler.is_compiling()
                                     and len(args) <= 3 and (len(args) < 3 or args[2] is None)
                                     and (not kwargs or (len(args) == 2 and kwargs == {"bias": None})))
                            if residual:
                                # Unary einsum requests AMP's ordinary cached cast
                                # as a view. A tied vocabulary projection then shares
                                # the same BF16 gradient edge as native linear.
                                joint = (joint and 16384 <= weight.size(0) <= 65536
                                         and weight.size(0) >= 8 * weight.size(1))
                                if joint:
                                    w = torch.einsum("ij->ij", weight)
                                    joint = w.dtype == torch.bfloat16
                            else:
                                # Vectorize BF16 -> FP32 gradient copies on the
                                # internal projections, one FP32 edge per use.
                                w = _DepthCast.apply(weight, None, None)
                                args = (x, w, *args[2:])
                        if joint:
                            projected, _ = _DepthLinear.apply(value, amp, w, inputs)
                        else:
                            cast = _DepthCast.apply(value, amp, inputs)
                            projected = func(cast, *args[1:], **kwargs)
                        if residual:
                            if (_split_loss_amp and type(projected) is torch.Tensor and projected.dtype == torch.bfloat16
                                    and projected.requires_grad and not torch.compiler.is_compiling()):
                                return projected.as_subclass(_DepthLogits)
                            return projected
                        if type(projected) is _PrivateProjection:
                            return _propagate_residual(x, projected)
                        if inputs is _SQUARE_CAST:
                            if (getattr(x, "_msar_residual", None) is not None
                                    and type(projected) is torch.Tensor and projected.requires_grad
                                    and torch.is_grad_enabled()):
                                return _propagate_residual(x, projected.as_subclass(_DepthOutput))
                            return projected
                        if (type(projected) is torch.Tensor and projected.is_cuda
                                and projected.dtype == torch.bfloat16 and projected.requires_grad
                                and torch.is_grad_enabled() and not torch.compiler.is_compiling()):
                            return _propagate_residual(x, projected.as_subclass(_DepthProjection))
                        return projected
                if (func is torch.nn.functional.rms_norm and len(args) == 2
                        and kwargs.get("weight") is None and kwargs.get("eps") is None):
                    x, shape = args
                    if (type(x) is cls and x.ndim and isinstance(shape, (tuple, list))
                            and tuple(shape) == (x.size(-1),) and x.is_contiguous()
                            and x.dtype == torch.float32 and x.is_cuda
                            and x.device.index == torch.cuda.current_device()
                            and 128 < x.size(-1) <= 2048 and x.size(-1) % 128 == 0
                            and x.numel() >= 16 * x.size(-1) and not x.is_neg()):
                        cache = (torch.is_grad_enabled() and x.requires_grad
                                 and torch.is_autocast_enabled("cuda")
                                 and torch.get_autocast_dtype("cuda") == torch.bfloat16)
                        private = cache and type(x) is _DepthValue and x._private
                        normalized = _DepthNorm.apply(x if private else x.as_subclass(torch.Tensor), cache)
                        if cache and getattr(x, "_depth_residual", False):
                            normalized._depth_residual = True
                        return _propagate_residual(x, normalized)
                return func(*args, **kwargs)


    class _DepthValue(_DeferredQueries, _DepthOutput):
        """Share a private FP32 projection with its RMSNorm result.

        A direct AMP linear can use the rounded normalized value. Other
        operations get their own dense tensor on first access.
        """

        @staticmethod
        def __new__(cls, raw, amp=None, *, deferred=False):
            out = torch.Tensor._make_wrapper_subclass(
                cls, raw.shape, strides=raw.stride(), dtype=raw.dtype, device=raw.device)
            out._snapshot = raw
            out._depth_amp = amp
            # Only an unexposed *dense* snapshot is itself a valid RMSNorm input.
            out._private = not deferred
            out._shared = False
            return out

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            result = super().__torch_dispatch__(func, types, args, kwargs)
            if (func is torch.ops.aten.detach.default and type(result) is torch.Tensor
                    and not torch.is_inference_mode_enabled()):
                # Nested checkpoint recomputation can receive a detached
                # alias. Keep the original RMSNorm or ReLU dispatch but
                # invalidate all private caches when exposing storage.
                return cls(result, deferred=True)
            return result

        def _replace_storage(self, value):
            self._snapshot = value
            self._private = self._shared = False
            self._depth_amp = None
            self.__dict__.pop("_depth_rms", None)

        def _materialize_impl(self):
            raw = self._snapshot
            if not self._private and self._depth_amp is not None:
                # Recompute with the identical FP32 reduction. Never rely
                # on a scale that a saved-tensor hook could have modified.
                d = raw.size(-1)
                rows = raw.numel() // d
                with torch.cuda.device(raw.device):
                    scale = raw.new_empty((rows,))
                    y = torch.empty_like(raw)
                    _depth_norm_kernel[(rows,)](raw, None, scale, y, d, num_warps=1, enable_fp_fusion=False)
                self._replace_storage(y)
            elif self._private:
                # Views, raw pointers and .data must not modify earlier norms.
                self._replace_storage(raw.clone() if self._shared else raw)
            return self._snapshot


    class _DepthSquared(_DeferredQueries, _DepthOutput):
        """Keep the original BF16 operand for the FP32 square.

        A following AMP linear consumes the separately rounded product.
        Any ordinary consumer or storage access materializes the original
        FP32 square once and invalidates the AMP copy before exposing aliases.
        """

        @staticmethod
        def __new__(cls, snapshot, amp, raw=False):
            out = torch.Tensor._make_wrapper_subclass(
                cls, snapshot.shape, strides=snapshot.stride(), dtype=torch.float32, device=snapshot.device)
            out._snapshot = snapshot
            out._raw = raw
            out._depth_amp = amp
            return out

        def _replace_storage(self, value):
            self._snapshot = value
            self._depth_amp = None

        def _materialize_impl(self):
            if self._depth_amp is not None:
                self._replace_storage(_relu_operand(self._snapshot, self._raw).float().square())
            return self._snapshot


    class _AttentionPlan:
        """cuDNN SDPA backward with interleaved destinations for a linear projection.

        Plans and handles are local to a host thread and CUDA device. Only
        layout metadata is cached. The tensors and workspace are per call.
        """

        def __init__(self, cudnn, shape):
            b, h, t, d = shape
            self.cudnn = cudnn
            self.handle = cudnn.create_handle()
            weakref.finalize(self, cudnn.destroy_handle, self.handle)
            dt = cudnn.data_type
            graph = cudnn.pygraph(handle=self.handle, io_data_type=dt.BFLOAT16,
                                  compute_data_type=dt.FLOAT, intermediate_data_type=dt.FLOAT)
            packed = (t * 3 * h * d, d, 3 * h * d, 1)
            single = (t * h * d, d, h * d, 1)
            inputs = [graph.tensor(dim=shape, stride=s) for s in (packed, packed, packed, single, single)]
            inputs.append(graph.tensor(dim=(b, h, t, 1), stride=(h * t, t, 1, 1), data_type=dt.FLOAT))
            outputs = graph.sdpa_backward(*inputs, attn_scale=d ** -0.5, diagonal_band_right_bound=0)
            for tensor in outputs:
                tensor.set_output(True).set_dim(shape).set_stride(packed)
            graph.build([cudnn.heur_mode.A])
            self.graph = graph
            self.uids = tuple(t.get_uid() for t in (*inputs, *outputs))
            self.workspace = graph.get_workspace_size()

        def run(self, q, k, v, out, grad, stats):
            b, h, t, d = q.shape
            packed = q.new_empty((b, t, 3 * h * d))
            packed._msar_packed_grad = True
            views = packed.view(b, t, 3, h, d).transpose(1, 3).unbind(2)
            workspace = torch.empty(self.workspace, device=q.device, dtype=torch.uint8)
            self.cudnn.set_stream(self.handle, _stream_handle(q.get_device()))
            self.graph.execute(dict(zip(self.uids, (q, k, v, out, grad, stats, *views))),
                               workspace, handle=self.handle)
            return views


    @functools.lru_cache(maxsize=16)
    def _attention_plan(thread, device, shape):
        # The cuDNN Python frontend is optional. Unsupported layouts and
        # installations use ATen's normal individual gradient allocations.
        try:
            import cudnn
            return _AttentionPlan(cudnn, shape)
        except (ImportError, OSError, AttributeError, TypeError, RuntimeError):
            return None


    def _packed_attention_grads(q, k, v, out, grad, stats):
        # Saved-tensor hooks can change layouts or even devices. Require
        # every descriptor to match the plan before passing raw pointers.
        if (torch.is_grad_enabled() or q.ndim != 4 or not q.is_cuda
                or q.device.index != torch.cuda.current_device()):
            return None
        b, h, t, d = q.shape
        packed = (t * 3 * h * d, d, 3 * h * d, 1)
        single = (t * h * d, d, h * d, 1)
        if (not all(type(a) is torch.Tensor and a.device == q.device and a.layout == torch.strided
                    and not a.is_neg() and a.data_ptr() % 16 == 0 for a in (q, k, v, out, grad, stats))
                or stats.shape != (b, h, t) or not stats.is_contiguous() or stats.dtype != torch.float32
                or not all(a.dtype == torch.bfloat16 and a.shape == q.shape and a.stride() == s
                           for a, s in zip((q, k, v, out, grad), (packed, packed, packed, single, single)))):
            return None
        plan = _attention_plan(threading.current_thread(), q.device, q.shape)
        if plan is not None:
            return plan.run(q, k, v, out, grad, stats)
        return None


    class _DepthAttention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v):
            out, stats, cq, ck, mq, mk, seed, offset, _ = torch.ops.aten._scaled_dot_product_cudnn_attention(
                q, k, v, None, True, 0., True)
            ctx.save_for_backward(q, k, v, out, stats, seed, offset, cq, ck)
            ctx.lengths = mq, mk
            return out

        @staticmethod
        def backward(ctx, grad):
            q, k, v, out, stats, seed, offset, cq, ck = ctx.saved_tensors
            grads = _packed_attention_grads(q, k, v, out, grad, stats)
            if grads is not None:
                return grads
            return torch.ops.aten._scaled_dot_product_cudnn_attention_backward(
                grad, q, k, v, out, stats, seed, offset, None, cq, ck, *ctx.lengths, 0., True)


    class _DepthHeads(torch.Tensor):
        """Track direct views of DepthRead QKV and the attention output."""

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if types != (cls,) and not all(issubclass(cls, t) for t in types):
                return NotImplemented
            kwargs = kwargs or {}
            with torch._C.DisableTorchFunctionSubclass():
                if func in (torch.Tensor.view, torch.Tensor.transpose, torch.Tensor.contiguous):
                    out = func(*args, **kwargs) if kwargs else func(*args)
                    if type(out) is torch.Tensor and out.requires_grad and out.dtype == torch.bfloat16:
                        out = out.as_subclass(cls)
                        if (residual := getattr(args[0], "_msar_residual", None)) is not None:
                            out._msar_residual = residual
                    return out
                if (func is torch.nn.functional.scaled_dot_product_attention and len(args) == 3
                        and len(kwargs) == 1 and kwargs.get("is_causal") is True
                        and torch.is_grad_enabled() and not torch.compiler.is_compiling()
                        and torch.backends.cuda.cudnn_sdp_enabled()
                        and (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") == torch.bfloat16)
                        and all(type(x) is cls and x.ndim == 4 and x.requires_grad and x.is_cuda
                                and x.dtype == torch.bfloat16 and x.shape == args[0].shape
                                and x.device == args[0].device and not x.is_neg() for x in args)):
                    q, k, v = (a.as_subclass(torch.Tensor) for a in args)
                    if (q.size(3) in (64, 128) and q.size(2) >= 128 and q.size(2) % 64 == 0
                            and q.device.index == torch.cuda.current_device()
                            and torch._fused_sdp_choice(q, k, v, is_causal=True)
                            == torch.backends.cuda.SDPBackend.CUDNN_ATTENTION.value):
                        out = _DepthAttention.apply(q, k, v)
                        if getattr(args[0], "_msar_residual", None) is not None:
                            return _propagate_residual(args[0], out.as_subclass(cls))
                        return out
                if (func is torch.nn.functional.linear and args and type(args[0]) is cls
                        and getattr(args[0], "_msar_residual", None) is not None):
                    out = func(*args, **kwargs)
                    if type(out) is torch.Tensor and out.requires_grad and out.dtype == torch.bfloat16:
                        return _propagate_residual(args[0], out.as_subclass(_DepthOutput))
                    return out
                return func(*args, **kwargs)


    @triton.jit
    def _join_projection(Q, K, V, Out, D: tl.constexpr, BLOCK: tl.constexpr):
        # Share the address calculation across all three gradient tiles.
        pid = tl.program_id(0)
        col = pid * BLOCK + tl.arange(0, BLOCK)
        row = pid // (D // BLOCK)
        dst = col + row * (2 * D)
        q = tl.load(Q + col)
        k = tl.load(K + col)
        v = tl.load(V + col)
        tl.store(Out + dst, q)
        tl.store(Out + dst + D, k)
        tl.store(Out + dst + 2 * D, v)


    class _ProjectionChunks(torch.autograd.Function):
        """Keep native QKV views and join their gradients in coalesced tiles."""

        @staticmethod
        def forward(ctx, x):
            # Return the three aliases directly from the shared autograd node.
            # Tensor.chunk bypasses the projection's Python chunk method.
            parts = torch.Tensor.chunk(x, 3, dim=-1)
            if (x.ndim == 3 and hasattr(torch.backends.cuda, "cudnn_sdp_enabled")
                    and torch.backends.cuda.cudnn_sdp_enabled() and hasattr(torch, "_fused_sdp_choice")
                    and torch.cuda.get_device_capability(x.device)[0] == 9):
                residual = getattr(x, "_msar_residual", None)
                heads = tuple(part.as_subclass(_DepthHeads) for part in parts)
                if residual is not None:
                    for head in heads:
                        head._msar_residual = residual
                return heads
            return parts

        @staticmethod
        def backward(ctx, q, k, v):
            # Reuse only complete, correctly ordered slices of our own fresh
            # buffer. Hooks or extra consumers may replace any subset.
            if not torch.is_grad_enabled() and type(q) is torch.Tensor:
                buf = q._base
                if (getattr(buf, "_msar_packed_grad", False) and q.ndim == 3
                        and buf.shape == (*q.shape[:2], 3 * q.size(2)) and buf.is_contiguous()
                        and all(type(g) is torch.Tensor and g._base is buf and not g.is_neg()
                                and g.dtype == buf.dtype and g.device == buf.device
                                and g.shape == q.shape and g.stride() == buf.stride()
                                and g.data_ptr() == buf.data_ptr() + i * q.size(2) * buf.element_size()
                                for i, g in enumerate((q, k, v)))):
                    return buf
            # Missing outputs are materialized as zeros by autograd.
            # Preserve arbitrary strides, hooks and higher-order derivatives.
            if (torch.is_grad_enabled()
                    or not all(type(g) is torch.Tensor and g.layout == torch.strided
                               and g.is_contiguous() and not g.is_neg() for g in (q, k, v))
                    or q.device.index != torch.cuda.current_device()):
                return torch.cat((q, k, v), dim=-1)
            d = q.size(-1)
            grad = q.new_empty((*q.shape[:-1], 3 * d))
            _join_projection[(q.numel() // 256,)](q, k, v, grad, d, 256, num_warps=1)
            return grad


    class _DepthProjection(_DepthOutput):
        """Optimize the squared ReLU and split QKV paths after an AMP projection."""

        def chunk(self, chunks, dim=0):
            # Inspect the projection once without dispatching every shape and
            # dtype query through __torch_function__. Private activations and
            # other subclasses still need their normal storage handling.
            if (type(self) is _DepthProjection and type(chunks) is int and chunks == 3
                    and type(dim) is int and not torch.compiler.is_compiling() and torch.is_grad_enabled()):
                with torch._C.DisableTorchFunctionSubclass():
                    if (self.ndim and dim in (-1, self.ndim - 1) and self.requires_grad
                            and self.is_cuda and self.dtype == torch.bfloat16 and self.is_contiguous()
                            and self.size(-1) % (3 * 256) == 0 and 65536 <= self.numel() < 2**31):
                        return _ProjectionChunks.apply(self)
            return super().chunk(chunks, dim)

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if not all(issubclass(cls, t) for t in types):
                return NotImplemented
            kwargs = kwargs or {}
            with torch._C.DisableTorchFunctionSubclass():
                if (func is torch.nn.functional.relu and len(args) == 1
                        and type(args[0]) is cls and not kwargs.get("inplace")
                        and torch.is_grad_enabled() and torch.is_autocast_enabled("cuda")
                        and not torch.compiler.is_compiling()):
                    x = args[0]
                    if (x.requires_grad and x.is_cuda and x.dtype == torch.bfloat16
                            and x.device.index == torch.cuda.current_device()
                            and x.is_contiguous() and not x.is_neg() and x.numel() >= 65536):
                        private = type(x) is _PrivateProjection and x._private
                        return _propagate_residual(x, _DepthRelu.apply(x if private else x.as_subclass(torch.Tensor)))
                return func(*args, **kwargs)


    class _PrivateProjection(_DepthProjection, _DepthValue):
        """An AMP projection with the same private storage rules as a depth value."""


    class _DepthRead(torch.autograd.Function):
        @staticmethod
        def forward(ctx, streams, proj, alpha, bias, wrap):
            ctx.slot = _reserve_query_grad(streams)
            streams = streams.resolve_neg()
            d = streams.shape[-1]
            rows = streams.numel() // (4 * d)
            z = streams.new_empty((rows, 4))
            ctx.param_dtype = proj.dtype
            if proj.dtype == torch.float32:
                wt = streams.new_empty((4, 4 * d))
                a = streams.new_empty((1,))
                b = streams.new_empty((4,))
                _launch_rows(_depth_pack, (4 * d // 128,), proj, alpha, bias, wt, a, b, 4 * d, 128, num_warps=1)
                alpha, bias = a, b
            else:
                wt = proj.t().resolve_neg().contiguous()
                alpha = _flat_input(alpha)
                bias = _flat_input(bias)
            # Use three whole tiles when power-of-two padding would
            # leave the last quarter of each stream empty.
            bd = triton.next_power_of_2(d)
            if 4 * d == 3 * bd:
                bd //= 4
            gates = torch.empty_like(z, dtype=torch.float32)
            inv = gates.new_empty((rows,))
            out = gates.new_empty((*streams.shape[:-2], d))
            private = wrap and any(ctx.needs_input_grad)
            amp = scale = None
            if (private and rows >= 1024 and 768 <= d <= 2048 and d % bd == 0
                    and torch.version.cuda is not None and torch.cuda.get_device_capability(streams.device)[0] == 9):
                amp = streams.new_empty(out.shape)
                scale = torch.empty_like(inv)
            _launch_rows(
                _depth_fwd, (rows,),
                streams, wt, alpha, bias, z, gates, inv, out, d, bd, triton.cdiv(d, bd),
                amp, scale, num_warps=4)
            ctx.save_for_backward(streams, z, wt, alpha, gates, inv)
            if private:
                out = _DepthValue(out)
                if amp is not None:
                    out._depth_rms = _stream_key(streams.device), scale, amp
            return out

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad):
            streams, z, wt, alpha, gates, inv = map(_flat_saved, ctx.saved_tensors)
            d = streams.shape[-1]
            dx = _query_grad(ctx.slot, streams)
            dz = torch.empty_like(z)
            da = torch.empty_like(gates)
            db = torch.empty_like(gates)
            norm = scale = None
            options = {}
            if type(grad) is _NormGradient:
                # Exposing a gradient to an ordinary tensor operation or
                # replacing its storage has already cleared the operands.
                if grad._operands is not None and grad._version == 0:
                    norm, grad, scale = grad._operands
                    # Sustain sixteen resident warps through the two reductions.
                    options["maxnreg"] = 128
                else:
                    grad = grad._materialize()
            _launch_rows(
                _depth_bwd, (z.size(0),),
                streams, z, wt, alpha, gates, inv, _flat_input(grad),
                dx, dz, da, db, d, triton.next_power_of_2(d), norm, scale,
                num_warps=2, **options)
            return dx, *_parameter_grads(streams, dz, da, db, ctx.param_dtype), None


__all__ = [
    "msar_depth_read",
    "msar_depth_read_ref",
]

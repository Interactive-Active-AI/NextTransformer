"""Shared bit-exact ATen-order Triton primitives and cached kernel launcher.

All reductions mirror ATen's vectorized BF16/FP32 reduction trees without `tl.dot`,
preserving exact eager rounding boundaries across forward and backward passes.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ._native_bind import _CACHE_SUPPORTED as _cache_supported, _eager_ops, _native_ops

# Callers pass positional tensor slots followed by scalars and constexprs.
# Cache compiled launchers only; each invocation binds live data pointers and
# launches on the active CUDA stream.
_MAX_CACHED_LAUNCHERS = 256
_launchers: dict = {}
_last_launch: dict = {}
_scalar_types = frozenset((int, float, bool, type(None)))


def _unpack_dense(ctx, *grads):
    """Restore logical values for backward kernels that index raw, dense storage."""
    saved = ctx.saved_tensors
    tensors = saved + grads
    if _cache_supported and not torch.compiler.is_compiling():
        ops = _native_ops()
        if ops is not None and ops.dense_storage(tensors):
            return tensors
    # A saved-tensor hook may return a view. A contiguous view can still
    # carry a negative bit that is invisible to a load from its pointer.
    # Preserve gradient strides so callers can still select the ATen
    # reduction order for transposed products.
    return (
        tuple(None if t is None else t.resolve_neg().contiguous() for t in saved)
        + tuple(None if g is None else g.resolve_neg() for g in grads)
    )


def _pointer_layout(t):
    if t is None:
        return None
    if isinstance(t, tuple):
        return tuple(map(_pointer_layout, t))
    return t.dtype, t.data_ptr() % 16


def _logical_args(tensors):
    # Raw pointers do not encode the lazy negative bit. Outputs are
    # allocated by the kernels' callers with ordinary dense storage.
    return tuple(
        _logical_args(t)
        if isinstance(t, tuple)
        else (t.resolve_neg() if isinstance(t, torch.Tensor) and t.is_neg() else t)
        for t in tensors
    )


def _launch_cached(kernel, grid, tensors, args, *, _slot=None, **options):
    """Reuse a Triton launcher for an identical eager specialization."""
    if torch.compiler.is_compiling():
        kernel[grid](*_logical_args(tensors), *args, **options)
        return
    device = tensors[0].get_device()
    if torch.cuda.current_device() != device:
        with torch.cuda.device(device):
            kernel[grid](*_logical_args(tensors), *args, **options)
        return

    if not _cache_supported or getattr(kernel, "pre_run_hooks", None):
        kernel[grid](*_logical_args(tensors), *args, **options)
        return

    # A repeated launch can validate directly against the last specialization
    # without recreating nested layout tuples. Never retain live pointers.
    # Alternating specializations of one kernel can each keep a last binding;
    # entries contain metadata only and recheck arguments, layout, and device.
    site = kernel if _slot is None else (kernel, _slot)
    last = _last_launch.get(site)
    if last is not None:
        dev, shape, opts, previous, layout, rebind, cached = last
        if device == dev and grid == shape and options == opts:
            buffers = rebind(tensors, device, layout, args, previous)
            if buffers is not None:
                _run_cached(cached, device, grid, tensors, buffers, args)
                return

    types = tuple(map(type, args))
    if not _scalar_types.issuperset(types):
        kernel[grid](*_logical_args(tensors), *args, **options)
        return

    # All tensors are passed by pointer; strides and dimensions used by a
    # kernel are explicit scalar arguments, and None denotes an absent pointer.
    # Only this call owns these addresses; keep tensors live until launch.
    ops = _native_ops()
    bound = ops.bind(tensors, device) if ops is not None else None
    if bound is not None:
        layout, buffers = bound
    else:
        tensors = _logical_args(tensors)
        layout = []
        buffers = []
        for t in tensors:
            if (type(t) is torch.Tensor or type(t) is torch.nn.Parameter) and t.is_cuda and t.get_device() == device:
                ptr = t.data_ptr()
                layout.append((t.dtype, ptr % 16))
                buffers.append(ptr)
            else:
                layout.append(_pointer_layout(t))
                buffers.append(t)
    key = (kernel, device, grid, tuple(layout), args, types, tuple(options.items()))
    cached = _launchers.get(key)
    if cached is not None:
        _run_cached(cached, device, grid, tensors, buffers, args)
    else:
        compiled = kernel[grid](*tensors, *args, **options)
        if compiled is not None:
            if len(_launchers) >= _MAX_CACHED_LAUNCHERS:
                _launchers.clear()
                _last_launch.clear()
            # Pre-bind the invariant arguments of Triton 3.3's NVIDIA
            # launcher. Leave scratch allocation to the standard runner.
            run = compiled.run
            prefix = (compiled.function, compiled.packed_metadata, None, None, None)
            if (
                getattr(run, "global_scratch_size", None) == 0
                and hasattr(run, "launch_cooperative_grid")
                and hasattr(run, "launch")
            ):
                prefix = (compiled.function, run.launch_cooperative_grid, None, *prefix[1:])
                run = run.launch
            cached = (compiled, run, triton.runtime.driver.active.get_current_stream, prefix)
            _launchers[key] = cached
    if bound is not None and cached is not None:
        if len(_last_launch) >= _MAX_CACHED_LAUNCHERS:
            _last_launch.clear()
        _last_launch[site] = (device, grid, options, args, layout, ops.rebind, cached)


def _run_cached(cached, device, grid, tensors, buffers, args):
    compiled, run, get_stream, prefix = cached
    cls = type(compiled)
    if cls.launch_enter_hook is not None or cls.launch_exit_hook is not None:
        # Instrumented runs need Triton's per-call launch metadata.
        compiled[grid](*tensors, *args)
    else:
        # Query the current stream on every call, including inside CUDA Graph capture.
        run(*grid, get_stream(device), *prefix, *buffers, *args)


@triton.jit
def _bf(x):
    """Round FP32 to nearest-even BF16, matching the boundary of every eager BF16 op.

    Inline PTX prevents the compiler from folding a plain truncate/extend pair away.
    """
    return tl.inline_asm_elementwise(
        "{ .reg .b16 lo, hi; mov.b16 lo, 0; cvt.rn.bf16.f32 hi, $1; mov.b32 $0, {lo, hi}; }",
        "=f,f",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _quad(v, L: tl.constexpr):
    """Split `[R, 4L]` whose element `4l + k` belongs to lane `l` into four `[R, L]` parts (`k = 0..3`)."""
    R: tl.constexpr = v.shape[0]
    a, b = tl.split(tl.reshape(v, (R, L, 2, 2)))
    k0, k2 = tl.split(a)
    k1, k3 = tl.split(b)
    return k0, k1, k2, k3


@triton.jit
def _sq_lanes(v, s, L: tl.constexpr):
    """`s[l] += v[4l]^2 + ... + v[4l+3]^2` in order with FMAs, matching ATen's per-thread loop."""
    k0, k1, k2, k3 = _quad(v, L)
    s = libdevice.fma(k0, k0, s)
    s = libdevice.fma(k1, k1, s)
    s = libdevice.fma(k2, k2, s)
    return libdevice.fma(k3, k3, s)


@triton.jit
def _dot_lanes(g, y, rstd, s, L: tl.constexpr):
    """`s[l] += g * y * rstd` over four elements in order, matching ATen's backward statistic."""
    g0, g1, g2, g3 = _quad(g, L)
    y0, y1, y2, y3 = _quad(y, L)
    s = libdevice.fma(g0 * y0, rstd, s)
    s = libdevice.fma(g1 * y1, rstd, s)
    s = libdevice.fma(g2 * y2, rstd, s)
    return libdevice.fma(g3 * y3, rstd, s)


@triton.jit
def _half(s, W: tl.constexpr):
    """One shuffle-down level: `lane i + lane (i + W/2)` over the last axis of `[R, G, W]`."""
    R: tl.constexpr = s.shape[0]
    G: tl.constexpr = s.shape[1]
    return tl.sum(tl.reshape(s, (R, G, 2, W // 2)), axis=2)


@triton.jit
def _warp_tree(s):
    """`[R, G, 32] -> [R, G]`: offsets 16, 8, 4, 2, 1 of a warp shuffle-down reduction."""
    R: tl.constexpr = s.shape[0]
    G: tl.constexpr = s.shape[1]
    s = _half(s, 32)
    s = _half(s, 16)
    s = _half(s, 8)
    s = _half(s, 4)
    s = _half(s, 2)
    return tl.reshape(s, (R, G))


@triton.jit
def _block_tree(s, L: tl.constexpr):
    """`[R, L]` lanes -> `[R]`; `L` is 32 (one active warp) or 128 (four warps, `(w0+w2)+(w1+w3)`)."""
    R: tl.constexpr = s.shape[0]
    if L == 32:
        return tl.reshape(_warp_tree(tl.reshape(s, (R, 1, 32))), (R,))
    else:
        w = _warp_tree(tl.reshape(s, (R, 4, 32)))
        w = tl.sum(tl.reshape(w, (R, 2, 2)), axis=1)
        return tl.sum(w, axis=1)


@triton.jit
def _read_prenorm(
    STREAMS, PRE, H, NORMALIZED, RSTD, EPS,
    N: tl.constexpr, D: tl.constexpr, L: tl.constexpr, IS_BCAST: tl.constexpr,
):
    """Mix the streams and normalize the rounded read, preserving h for backward."""
    row = tl.program_id(0).to(tl.int64)
    W: tl.constexpr = L * 4
    stat = tl.zeros((1, L), tl.float32)
    reads = ()
    for j in tl.static_range((D + W - 1) // W):
        cols = j * W + tl.arange(0, W)[None, :]
        mixed = tl.zeros((1, W), tl.float32)
        for s in tl.static_range(N):
            gate = _bf(tl.load(PRE + row * N + s).to(tl.float32))
            base = row * D if IS_BCAST else (row * N + s) * D
            value = tl.load(STREAMS + base + cols, cols < D, 0.).to(tl.float32)
            mixed += gate * value
        h = _bf(mixed)
        tl.store(H + row * D + cols, h, cols < D)
        stat = _sq_lanes(h, stat, L)
        reads += (h,)
    inv = libdevice.rsqrt(tl.div_rn(_block_tree(stat, L), D * 1.) + EPS)
    tl.store(RSTD + row + tl.arange(0, 1), inv)
    for j in tl.static_range((D + W - 1) // W):
        cols = j * W + tl.arange(0, W)[None, :]
        tl.store(NORMALIZED + row * D + cols, reads[j] * inv[:, None], cols < D)


@triton.jit
def _rms_fwd(X, Y, RSTD, M, eps, N: tl.constexpr, L: tl.constexpr, ROUNDS: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    s = tl.zeros((ROWS, L), tl.float32)
    for c in tl.static_range(ROUNDS):
        cols = c * 4 * L + tl.arange(0, 4 * L)
        mask = live[:, None] & (cols < N)[None, :]
        x = tl.load(X + rows[:, None].to(tl.int64) * N + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        s = _sq_lanes(x, s, L)
    var = tl.div_rn(_block_tree(s, L), N * 1.0)
    rstd = libdevice.rsqrt(var + eps)
    tl.store(RSTD + rows, rstd, mask=live)
    for c in tl.static_range(ROUNDS):
        cols = c * 4 * L + tl.arange(0, 4 * L)
        mask = live[:, None] & (cols < N)[None, :]
        offset = rows[:, None].to(tl.int64) * N + cols[None, :]
        x = tl.load(X + offset, mask=mask, other=0.0).to(tl.float32)
        tl.store(Y + offset, (rstd[:, None] * x).to(tl.bfloat16), mask=mask)


@triton.jit
def _rms_bwd(G, X, RSTD, DX, M, N: tl.constexpr, L: tl.constexpr, ROUNDS: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    rstd = tl.load(RSTD + rows, mask=live, other=0.0)
    s = tl.zeros((ROWS, L), tl.float32)
    r = tl.broadcast_to(rstd[:, None], (ROWS, L))
    for c in tl.static_range(ROUNDS):
        cols = c * 4 * L + tl.arange(0, 4 * L)
        mask = live[:, None] & (cols < N)[None, :]
        offset = rows[:, None].to(tl.int64) * N + cols[None, :]
        g = tl.load(G + offset, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X + offset, mask=mask, other=0.0).to(tl.float32)
        s = _dot_lanes(g, x, r, s, L)
    stat = _block_tree(s, L)
    fh: tl.constexpr = N * 1.0
    term = tl.div_rn(1.0, fh) * rstd
    for c in tl.static_range(ROUNDS):
        cols = c * 4 * L + tl.arange(0, 4 * L)
        mask = live[:, None] & (cols < N)[None, :]
        offset = rows[:, None].to(tl.int64) * N + cols[None, :]
        g = tl.load(G + offset, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X + offset, mask=mask, other=0.0).to(tl.float32)
        f = fh * g - libdevice.mul_rn(x * rstd[:, None], tl.broadcast_to(stat[:, None], (ROWS, 4 * L)))
        tl.store(DX + offset, (f * term[:, None]).to(tl.bfloat16), mask=mask)


def _shape(n: int) -> tuple[int, int]:
    """Return `(lanes, rounds)` for ATen-order vectorized row reductions over width `n`."""
    lanes = 32 if n <= 128 else 128
    return lanes, -(-n // (4 * lanes))


def _ptr_tensor(tensors, device) -> torch.Tensor:
    """Copy a sequence of tensor device pointers asynchronously from a fresh pinned host buffer."""
    host = torch.tensor([t.data_ptr() for t in tensors], dtype=torch.int64, device="cpu", pin_memory=True)
    return host.to(device, non_blocking=True)


@triton.jit
def _mul_rz(a, b):
    """FP32 round-toward-zero multiply matching TensorCore `mma.sync` subnormal truncation."""
    return tl.inline_asm_elementwise(
        "mul.rz.f32 $0, $1, $2;",
        "=f,f,f",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


__all__ = [
    "_bf",
    "_block_tree",
    "_dot_lanes",
    "_eager_ops",
    "_half",
    "_launch_cached",
    "_mul_rz",
    "_native_ops",
    "_ptr_tensor",
    "_quad",
    "_read_prenorm",
    "_rms_bwd",
    "_rms_fwd",
    "_shape",
    "_sq_lanes",
    "_unpack_dense",
    "_warp_tree",
]

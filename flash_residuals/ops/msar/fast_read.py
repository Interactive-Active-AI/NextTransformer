"""MSAR reads, ordered block autograd and SM90 kernel dispatch.

Standalone reads enter through completed_read_fused and merge_partial_fused.
For grouped training, KeyBank publishes one source at each block boundary.
ordered_read retrieves the history for the entire block. online_read merges
each live prefix with its retrieval. temporal_ordered handles fallback writers.

The source and key edges pass contributions from later blocks directly to
the corresponding reductions. All mutable state belongs to one autograd graph.
"""

import ctypes
import sys
import threading
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint
from triton.language.extra import libdevice

from flash_residuals.ops.common._primitives import _bf
from flash_residuals.utils.precision import HAS_TRITON, is_cuda_bf16

from .fused import (
    _BatchRead,
    _BlockReplay,
    _dot,
    _FastMsarMergePartial,
    _FastMsarScores,
    _halves,
    _history_inputs,
    _mix_values,
    _ordered_sum,
    _packed_index,
    _paired_values,
    _restore_history,
    _row_reduce,
    _scale,
    _tap_weights,
    completed_values,
    temporal,
)

# Standalone depth reads ----------------------------------------------------------------------


def can_use_msar_fast_read_triton(queries: torch.Tensor, sources: Sequence[torch.Tensor]) -> bool:
    if not (HAS_TRITON and len(sources) >= 1 and is_cuda_bf16(sources[0]) and sources[0].ndim == 4):
        return False
    b, t, n, d = sources[0].shape
    if n != 4 or d < 64 or d % 4 != 0 or b * t == 0 or queries.ndim != 3:
        return False
    q, qn, qd = queries.shape
    if q < 1 or q > 8 or qn != 4 or qd != d or queries.dtype not in (torch.float32, torch.bfloat16):
        return False
    dev = sources[0].device
    if dev.index != torch.cuda.current_device() or queries.device != dev:
        return False
    return all(is_cuda_bf16(s) and s.device == dev and s.shape == (b, t, 4, d) for s in sources)


def completed_read_fused(
    queries: torch.Tensor,
    sources: Sequence[torch.Tensor],
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return completed values and log normalizers without an FP32 key stack.

    Treat the returned values as read-only. With a single source, multiple
    queries can share its storage via an expanded view.
    """
    values, lse, _ = _read_for_hpre(queries, sources, eps=eps)
    return values, lse


def _read_for_hpre(queries, sources, *, eps=1e-6, recompute=False):
    """Return an optional reconstruction recipe per query for the grouped training path."""
    if not can_use_msar_fast_read_triton(queries, sources):
        raise ValueError("fused MSAR completed read requires matching CUDA BF16 [B, T, 4, D] sources and Q=1..8")
    # Both scores and values use flat pointers, including when sources are expanded views.
    sources = tuple(s.contiguous() for s in sources)
    if (len(sources) <= 8 and queries.shape[2] <= 4096
            and queries.size(0) * sources[0].numel() < (1 << 31)
            and all(s.data_ptr() % 16 == 0 for s in sources)):
        if recompute and len(sources) > 1:
            values, lse, weights = _BatchRead.apply(queries, eps, True, *sources)
            return values, lse, [(w, *sources) for w in weights.unbind(0)]
        values, lse = _BatchRead.apply(queries, eps, False, *sources)
        return values, lse, None
    weights, lse = _FastMsarScores.apply(queries, eps, *sources)
    values = completed_values(weights, sources)
    return values, lse, None


def merge_partial_fused(
    retrieved: torch.Tensor,
    completed_lse: torch.Tensor,
    query: torch.Tensor,
    partial: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused incremental merge of completed MSAR read + live partial sum (zero FP32 [B,T,4,D] copies!)."""
    if (
        HAS_TRITON
        and is_cuda_bf16(retrieved)
        and is_cuda_bf16(partial)
        and retrieved.ndim == 4
        and retrieved.shape[2] == 4
        and retrieved.numel() > 0
        and retrieved.device.index == torch.cuda.current_device()
        and retrieved.device == partial.device == query.device == completed_lse.device
        and completed_lse.shape == retrieved.shape[:-1]
        and partial.shape == (retrieved.shape[0], retrieved.shape[1], retrieved.shape[3])
        and query.shape == (4, retrieved.shape[3])
    ):
        return _FastMsarMergePartial.apply(retrieved, completed_lse, query, partial, float(eps))
    pf = partial.float()
    rstd = torch.rsqrt(pf.pow(2).mean(dim=-1, keepdim=True) + eps)
    p_logit = torch.einsum("nd,btd->btn", query.float(), pf * rstd)
    w_c, w_p = torch.stack((completed_lse.float(), p_logit)).softmax(0).to(partial.dtype)
    return w_c.unsqueeze(-1) * retrieved + w_p.unsqueeze(-1) * partial.unsqueeze(-2)


__all__ = [
    "can_use_msar_fast_read_triton",
    "completed_read_fused",
    "merge_partial_fused",
]


# SM90 dispatch and tensor map launches -------------------------------------------------------


_SPLIT = {2048: 8, 4096: 8, 8192: 4, 12288: 4, 16384: 2}


def supported(x, reader):
    """Restrict the reduction schedules to the tested BF16/cuBLAS configuration."""
    return _supported_shape(x) and all(
        w.dtype == torch.float32 and w.is_contiguous() for w in reader.parameters()
    )


def _supported_shape(x):
    return (
        x.size(-1) == 1536
        and x.size(0) <= 8
        and x.size(1) in (1024, 2048)
        and x.size(0) * x.size(1) in _SPLIT
        and x.dtype == torch.bfloat16
        and x.device.index == torch.cuda.current_device()
        and torch.version.cuda == "12.8"
        and torch.__version__.split("+")[0] == "2.9.1"
        and hasattr(torch.cuda, "_compile_kernel")
        and torch.cuda.get_device_capability(x.device) == (9, 0)
        and torch.cuda.get_device_properties(x.device).multi_processor_count == 132
        and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    )


_worker = threading.local()


def _bind_context():
    # A fresh autograd worker can report the default device without having
    # a current driver context. Bind the runtime's selected device before
    # the first cuModuleLoadData or cached cuLaunchKernel on this thread.
    if not getattr(_worker, "bound", False):
        torch.cuda.set_device(torch.cuda.current_device())
        _worker.bound = True


class _Launch:
    """Keep the driver handle and pack our pointer and int32 arguments in one array.

    Each invocation owns its arguments. The CUDA stream is chosen at launch,
    including during graph capture. All schedules use little-endian 64-bit
    hosts and pass only CUDA tensors and 32-bit integer values.
    """

    def __init__(self, kernel, index):
        self.index = index
        self.kernel = kernel
        self.launch = torch.cuda._utils._get_cuda_library().cuLaunchKernel

    def __call__(self, grid, block, args, shared_mem=0):
        _bind_context()
        n = len(args)
        # The first n entries point at the last n entries. For int parameters
        # cuLaunchKernel copies just the low four bytes of the corresponding slot.
        packed = (ctypes.c_uint64 * (2 * n))()
        base = ctypes.addressof(packed) + n * 8
        for i, x in enumerate(args):
            packed[i] = base + i * 8
            if isinstance(x, int):
                packed[n + i] = x
            elif x.is_cuda:
                packed[n + i] = x.data_ptr()
            else:
                raise ValueError("MSAR expects CUDA tensors")
        stream = ctypes.c_void_p(torch._C._cuda_getCurrentRawStream(self.index))
        torch.cuda._utils._check_cuda(
            self.launch(self.kernel.func, *grid, *block, shared_mem, stream, packed, None)
        )


@lru_cache(None)
def _cuda_source():
    return Path(__file__).with_name("kernels.cu").read_text(encoding="utf-8")


def _compile(device, family, name, flags):
    """Compile just the selected family, keeping the original FP32 reduction order."""
    options = ["--std=c++17", "--fmad=false", f"-DMSAR_{family}=1"]
    options.extend(f"-D{k}={v}" for k, v in flags.items())
    with torch.cuda.device(device):
        _bind_context()
        kernel = torch.cuda._compile_kernel(_cuda_source(), name, nvcc_options=options)
        if (
            ctypes.sizeof(ctypes.c_void_p) == 8
            and sys.byteorder == "little"
            and hasattr(torch._C, "_cuda_getCurrentRawStream")
        ):
            return _Launch(kernel, device.index)
        return kernel


_BF16 = 9
_SWIZZLE_32B = 1
_SWIZZLE_64B = 2
_SWIZZLE_128B = 3
_PROMOTE_256B = 3
_MAX_DYNAMIC_SHARED_BYTES = 8
_COOPERATIVE_LAUNCH = 95


def _layout(shape, pitch, tile, swizzle=0):
    """Immutable map arguments. Strides are in bytes, fastest-varying axis first."""
    rank = len(shape)
    dims = ctypes.c_uint64 * rank
    box = ctypes.c_uint32 * rank
    return (dims(*shape), dims(*pitch), box(*tile), box(*([1] * rank)), 0, swizzle, _PROMOTE_256B, 0)


class _LaunchConfig(ctypes.Structure):
    """CUDA 12.8 CUlaunchConfig on the 64-bit driver path."""

    _fields_ = [
        ("grid", ctypes.c_uint32 * 3),
        ("block", ctypes.c_uint32 * 3),
        ("shared", ctypes.c_uint32),
        ("stream", ctypes.c_void_p),
        ("attrs", ctypes.c_void_p),
        ("count", ctypes.c_uint32),
    ]


# CUlaunchAttribute contains an eight-byte identifier slot and a
# 64-byte union. Enable CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION.
_PROGRAMMATIC = (ctypes.c_uint64 * 9)(6, 1)


def _opt_in(func, shared):
    """Enable dynamic shared memory above the default block limit."""
    if shared >= 48 * 1024:
        driver = torch.cuda._utils._get_cuda_library()
        torch.cuda._utils._check_cuda(driver.cuFuncSetAttribute(func, _MAX_DYNAMIC_SHARED_BYTES, shared))


class _MappedKernel:
    """Pass TMA descriptors by value, followed by pointers and int32 arguments."""

    def __init__(self, fn, encode, layouts, grid, threads, shared):
        self.fn = fn
        self.encode = encode
        self.layouts = layouts
        self.grid = grid
        self.threads = threads
        self.shared = shared
        driver = torch.cuda._utils._get_cuda_library()
        self.launch_ex = getattr(driver, "cuLaunchKernelEx", None)
        self.cooperative = None
        _opt_in(fn.kernel.func, shared)

    def __call__(self, *inputs, overlap=False):
        _bind_context()
        # Descriptors require 128-byte alignment. Only cache the layouts.
        # Addresses and arguments belong to this call, including graph capture.
        count = len(self.layouts)
        buf = ctypes.create_string_buffer(128 * (count + 1))
        base = (ctypes.addressof(buf) + 127) & ~127
        args = (ctypes.c_uint64 * len(inputs))()
        for i, layout in enumerate(self.layouts):
            args[i] = base + i * 128
            torch.cuda._utils._check_cuda(
                self.encode(
                    ctypes.c_void_p(args[i]),
                    _BF16,
                    len(layout[0]),
                    ctypes.c_void_p(inputs[i].data_ptr()),
                    *layout,
                )
            )
        values = (ctypes.c_uint64 * (len(inputs) - count))()
        for j, x in enumerate(inputs[count:]):
            values[j] = x if isinstance(x, int) else x.data_ptr()
            args[count + j] = ctypes.addressof(values) + 8 * j
        stream = ctypes.c_void_p(torch._C._cuda_getCurrentRawStream(self.fn.index))
        if self.cooperative is not None:
            # The last argument is this invocation's private int32 counters.
            # Reset on the launch stream so graph replay starts a fresh grid.
            launch, reset = self.cooperative
            torch.cuda._utils._check_cuda(
                reset(ctypes.c_void_p(values[-1]), 0, ctypes.c_size_t(inputs[-1].numel()), stream)
            )
            torch.cuda._utils._check_cuda(
                launch(self.fn.kernel.func, *self.grid, self.threads, 1, 1, self.shared, stream, args)
            )
            return
        if overlap and self.launch_ex is not None:
            config = _LaunchConfig(
                self.grid, (self.threads, 1, 1), self.shared, stream, ctypes.addressof(_PROGRAMMATIC), 1
            )
            torch.cuda._utils._check_cuda(
                self.launch_ex(ctypes.byref(config), self.fn.kernel.func, args, None)
            )
            return
        torch.cuda._utils._check_cuda(
            self.fn.launch(
                self.fn.kernel.func, *self.grid, self.threads, 1, 1, self.shared, stream, args, None
            )
        )


def _mapped(device, family, name, flags, *schedule):
    encode = getattr(torch.cuda._utils._get_cuda_library(), "cuTensorMapEncodeTiled", None)
    if encode is None:
        return None
    fn = _compile(device, family, name, flags)
    return _MappedKernel(fn, encode, *schedule) if isinstance(fn, _Launch) else None


@lru_cache(None)
def contraction(device, rows):
    # Two 144 x 32 BF16 inputs, packed coefficients and padding per stage.
    # Align the two-stage buffer on a 1024-byte boundary.
    shared = 2 * (2 * 144 * 32 * 2 + 3072) + 1024
    layout = _layout((6144, rows), (12288,), (32, 144), _SWIZZLE_64B)
    return _mapped(
        device,
        "CONTRACT",
        "cross_grad",
        {"ROWS": rows},
        (layout, layout),
        (192, 1, 1),
        352 if rows == 4096 else 160,
        shared,
    )


@lru_cache(None)
def joint_contraction(device, rows):
    """Run the live adjoint and cross-token reductions in one resident grid."""
    if rows not in (8192, 12288, 16384):
        return None
    return _resident_grid(device, rows, history=False)


@lru_cache(None)
def history_contraction(device, rows):
    """Reuse completed retrievals for the projection gradient of a history-only read."""
    if rows not in (2048, 4096, 8192, 12288, 16384):
        return None
    return _resident_grid(device, rows, history=True)


_GROUP_TILE = 64
_GROUP_ROWS = 512


@lru_cache(None)
def group_contraction(device, rows):
    """Rebuild the two-source first read in a private circular buffer."""
    if rows not in (2048, 4096, 8192, 12288, 16384):
        return None
    return _resident_grid(device, rows, history=True, group=True)


def _resident_grid(device, rows, *, history, group=False):
    _bind_context()
    driver = torch.cuda._utils._get_cuda_library()
    launch = getattr(driver, "cuLaunchCooperativeKernel", None)
    occupancy = getattr(driver, "cuOccupancyMaxActiveBlocksPerMultiprocessor", None)
    reset = getattr(driver, "cuMemsetD32Async", None)
    if launch is None or occupancy is None or reset is None:
        return None
    enabled = ctypes.c_int()
    torch.cuda._utils._check_cuda(
        driver.cuDeviceGetAttribute(ctypes.byref(enabled), _COOPERATIVE_LAUNCH, device.index)
    )
    if not enabled.value:
        return None
    threads, consumers = 128, 192
    if group:
        # The producer keeps both source rows after its HPre tile. Each
        # consumer uses two stages of 192 columns in 32-column planes.
        threads, consumers = 256, 32
        shared = max(18480 + 2 * 12288, 2 * (_GROUP_TILE * 192 + 512) * 2 + 1024)
        blocks, name = 3, "history_group"
        layouts = (_layout((6144, _GROUP_ROWS), (12288,), (32, _GROUP_TILE), _SWIZZLE_64B),)
        flags = {"PIPE": 1, "HISTORY": 1, "ROWS": rows, "CS": 2}
    elif history:
        # Two stages of a 128 x 32 BF16 input and four projection columns.
        # The allocation also accommodates the producer's 18,480-byte tile.
        shared = max(18480, 2 * 128 * (32 + 4) * 2 + 1024)
        blocks, name = 8, "history_joint"
        layouts = (_layout((6144, rows), (12288,), (32, 128), _SWIZZLE_64B),)
        flags = {"PIPE": 1, "HISTORY": 1, "ROWS": rows}
    else:
        # Reuse the producer tile for three stages of two BF16 64 x 32
        # inputs and 1536 bytes of metadata per stage.
        shared = max(30848, 3 * (2 * 64 * 32 * 2 + 1536) + 1024)
        blocks, name = 5, "joint_adjoint"
        layout = _layout((6144, rows), (12288,), (32, 64), _SWIZZLE_64B)
        layouts = (layout, layout)
        flags = {"PIPE": 1, "CONTRACT": 1, "REPLAY": 0, "ROWS": rows}
    grid = (blocks * torch.cuda.get_device_properties(device).multi_processor_count, 1, 1)
    if grid[0] <= consumers or (group and grid[0] - consumers > _GROUP_ROWS):
        return None
    op = _mapped(device, "CONTRACT", name, flags, layouts, grid, threads, shared)
    if op is None:
        return None
    active = ctypes.c_int()
    torch.cuda._utils._check_cuda(
        occupancy(ctypes.byref(active), op.fn.kernel.func, op.threads, ctypes.c_size_t(shared))
    )
    # Consumer CTAs wait on producers in the same grid. Never launch
    # this kernel via the ordinary driver path or in multiple waves.
    if active.value < blocks:
        return None
    op.cooperative = launch, reset
    return op


@lru_cache(None)
def replay_contraction(device, rows, time):
    """Rebuild two prefix streams per tile of the weight and query reduction."""
    # Three paired V and P stages, plus five raw windows with two extra
    # prefetch slots. Each raw window covers the two overlapping halos.
    shared = 3 * (2 * 144 * 32 * 2 + 5120) + 5 * 160 * 16 * 2 + 1024
    values = _layout((6144, rows), (12288,), (16, 144), _SWIZZLE_32B)
    raw = _layout((1536, rows), (3072,), (16, 160))
    return _mapped(
        device,
        "CONTRACT",
        "replay_cross_grad",
        {"ROWS": rows, "TIME": time, "RAW_PREFIX": 1},
        (values, raw),
        (192, 1, 1),
        480 if rows == 4096 else 288,
        shared,
    )


@lru_cache(None)
def writer_tiles(device, batch, time, stride, overlap=False, *, initial=False):
    # Keep shared storage available for the concurrent parameter reduction.
    # In the largest standalone case, spend one SM on each wider tile.
    wide = not overlap and batch == 8 and time == 2048
    channels, span, stages = (32, 128, 4) if wide else (16, 64, 3)
    if time % span:
        return None
    # A separate batch axis makes negative and out-of-range time coordinates
    # zero, including when X addresses stream zero of the four-stream prefix.
    x = _layout((1536, time, batch), (stride * 2, stride * time * 2), (channels, span + 11, 1))
    grad = _layout(
        (1536, time, 4, batch), (12288, 3072, 12288 * time), (channels, span + 11, 4 - int(initial), 1)
    )
    carry = _layout((1536, time, batch), (3072, 3072 * time), (channels, span, 1))
    # Size for both uses. The three-stage tile is smaller than the
    # FP32 reduction scratch for 24 taps and 32 time lanes.
    shared = max(6 * (span + 12) * channels * 2 * stages, 24 * 32 * channels * 4)
    flags = {"BD": channels, "SPAN": span, "ST": stages, "INITIAL": int(initial)}
    return _mapped(
        device,
        "WINDOW",
        "window_grad",
        flags,
        (x, grad, carry),
        (1536 // channels, batch, 1),
        16 * channels,
        shared,
    )


@lru_cache(None)
def serial_scores(device, rows, n):
    """Tile all queries of a completed source in one visit to each row."""
    # The eight-group schedule has at most 40 serial queries. Cover
    # short suffixes with fewer columns and keep a warp per query tile.
    if n <= 12 or 16 < n <= 24:
        aq = 6
    elif n <= 32:
        aq = 8
    else:
        aq = 10
    ar = 2 if n <= 6 else 4
    width = ((n + aq - 1) // aq) * aq
    shared = 1024 + 3 * ((128 + 2 * width + 15) // 16) * 1024
    values = _layout((6144, rows), (12288,), (32, 128), _SWIZZLE_64B)
    # Q is contiguous FP32. Each entry spans two 16-bit map elements.
    query = _layout((12288, n), (24576,), (64, width), _SWIZZLE_128B)
    return _mapped(
        device,
        "SERIAL",
        "score_serial",
        {"BQ": width, "AR": ar, "AQ": aq},
        (values, query),
        (rows // 128, 4, 1),
        128 * width // (ar * aq) + 32,
        shared,
    )


# Score a new source against its future readers -----------------------------------------------


@triton.jit
def _serial(P, R, Q, Out, M, N, BR: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    n = tl.program_id(1)
    j = tl.program_id(2) * BQ + tl.arange(0, BQ)
    r = tl.load(R + row * 4 + n)
    acc = tl.full((BR, BQ), 0.0, tl.float32)
    for k in range(1536 // BK):
        col = k * BK + tl.arange(0, BK)
        p = tl.load(P + (row[:, None] * 4 + n) * 1536 + col[None, :]).to(tl.float32)
        q = tl.load(Q + (j[:, None] * 4 + n) * 1536 + col[None, :], (j < N)[:, None], 0.0)
        acc = tl.dot(p * r[:, None], tl.trans(q), acc, input_precision="ieee")
    tl.store(Out + (n * N + j[:, None]) * M + row[None, :], tl.trans(acc), (j < N)[:, None])


@triton.jit
def _seg(P, R, Q, Out, M, N, BR: tl.constexpr, BQ: tl.constexpr):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    n = tl.program_id(1)
    j = tl.program_id(2) * BQ + tl.arange(0, BQ)
    r = tl.load(R + row * 4 + n)
    acc = tl.full((BR, BQ, 16), 0.0, tl.float32)
    for k in range(6):
        part = tl.full((BR, BQ, 16), 0.0, tl.float32)
        for h in tl.static_range(16):
            col = k * 256 + h * 16 + tl.arange(0, 16)
            p = tl.load(P + (row[:, None] * 4 + n) * 1536 + col[None, :]).to(tl.float32)
            q = tl.load(Q + (j[:, None] * 4 + n) * 1536 + col[None, :], (j < N)[:, None], 0.0)
            part = tl.fma((p * r[:, None])[:, None, :], q[None, :, :], part)
        acc += part
    from_order = tl.reshape(acc, (BR * BQ, 16))
    val = tl.reshape(_ordered_sum(from_order, 4, BR * BQ), (BR, BQ))
    tl.store(Out + (n * N + j[:, None]) * M + row[None, :], tl.trans(val), (j < N)[:, None])


@lru_cache(None)
def _score_kernel(device, rows, columns, packed=False):
    return _compile(device, "SCORES", "score_seg", {"BR": rows, "BQ": columns, "PACKED": int(packed)})


@triton.jit
def _pack_scores(Q, P, Widths, Count: tl.constexpr):
    n = tl.program_id(1)
    col = tl.program_id(0) * 128 + tl.arange(0, 128)
    b = tl.program_id(2) * 4
    for j in tl.static_range(4):
        row = b + j
        val = tl.full((128,), 0.0, tl.float32)
        offset = 0
        for i in tl.static_range(Count):
            if (row >= offset) & (row < offset + Widths[i]):
                val = tl.load(Q[i] + ((row - offset) * 4 + n) * 1536 + col)
            offset += Widths[i]
        tl.store(P + ((n * 16 + b) * 1536 + col * 4 + j), val)


def _pack_queries(queries):
    packed = queries[0].new_empty((4, 4, 1536, 4))
    widths = tuple(len(q) for q in queries)
    _pack_scores[(12, 4, 4)](queries, packed, widths, len(queries), num_warps=2)
    return packed


def _packed_scores(p, r, queries, out, m):
    n = out.size(1)
    if not (
        8 < n <= 16
        and _supported_shape(p[:, :, 0])
        and p.shape[-2:] == (4, 1536)
        and p.is_contiguous()
        and r.is_contiguous()
        and r.dtype == torch.float32
        and all(
            q.dtype == torch.float32 and q.is_contiguous() and q.shape[-2:] == (4, 1536) for q in queries
        )
    ):
        return False
    # Interleave four FP32 queries per channel directly from the groups.
    # A single warp can now cover eight tokens and all sixteen queries.
    packed = _pack_queries(queries)
    kernel = _score_kernel(p.device, 8, 16, True)
    kernel(grid=(m // 8, 4, 1), block=(32, 1, 1), args=[p, r, packed, out, m, n])
    return True


def _tile_scores(p, r, q, out, m):
    if not (
        _supported_shape(p[:, :, 0])
        and p.is_contiguous()
        and q.is_contiguous()
        and r.is_contiguous()
        and r.dtype == q.dtype == torch.float32
    ):
        return False
    br, bq = (32, 4) if len(q) <= 4 else ((16, 8) if len(q) <= 8 else (16, 16))
    kernel = _score_kernel(p.device, br, bq)
    kernel(grid=(m // br, 4, triton.cdiv(len(q), bq)), block=(64, 1, 1), args=[p, r, q, out, m, len(q)])
    return True


def _serial_scores(p, r, q, out, m):
    if not (
        _supported_shape(p[:, :, 0])
        and p.shape[-2:] == q.shape[-2:] == (4, 1536)
        and 1 <= len(q) <= 40
        and m % 128 == 0
        and p.is_contiguous()
        and q.is_contiguous()
        and r.is_contiguous()
        and r.dtype == q.dtype == torch.float32
        and p.data_ptr() % 16 == 0
        and q.data_ptr() % 16 == 0
    ):
        return False
    kernel = serial_scores(p.device, m, len(q))
    if kernel is None:
        return False
    kernel(p, q, r, out, m, len(q))
    return True


def _segmented(index, rows):
    size = (index + 1) * rows
    return size <= 12288 or size >= 98304


def boundary_queries(queries, first, rows):
    """Only the segmented reductions can reuse the in-flight writer tile."""
    if rows not in (12288, 16384):
        return ()
    selected = tuple(q for j, q in enumerate(queries[first:], first) if _segmented(j, rows))
    count = sum(map(len, selected))
    if count == 4 and len(selected) == 1:
        return (selected[0], count)
    if 8 < count <= 16:
        return (_pack_queries(selected), count)
    return ()


def future_scores(p, r, queries, first, ready=None):
    b, t, n, d = p.shape
    m = b * t
    result = [None] * len(queries)
    # The original GEMM switches between a serial FMA chain and six
    # 256-element slices. Each slice has sixteen lanes. Select by the
    # original prefix length even though all queries see one source here.
    for segmented in (False, True):
        ids = [i for i in range(len(queries)) if _segmented(first + i, m) == segmented]
        if not ids:
            continue
        selected = tuple(queries[i] for i in ids)
        widths = [len(q) for q in selected]
        out = ready if segmented else None
        if out is not None:
            if out.shape != (4, sum(widths), b, t):
                raise ValueError("inconsistent precomputed MSAR score shape")
        else:
            out = selected[0].new_empty(4, sum(widths), b, t)
        if not segmented or (ready is None and not _packed_scores(p, r, selected, out, m)):
            q = torch.cat(selected) if len(selected) > 1 else selected[0]
            if segmented and not _tile_scores(p, r, q, out, m):
                # Sixteen columns cover the late three groups in a single
                # visit to each source at the largest batch.
                bq = 16 if len(q) > 8 else 8
                _seg[(m // 16, 4, triton.cdiv(len(q), bq))](
                    p, r, q, out, m, len(q), 16, bq, num_warps=bq // 2, enable_fp_fusion=False
                )
            elif not segmented and not _serial_scores(p, r, q, out, m):
                bq = 16 if len(q) <= 16 else 32
                br = 128 if m % 128 == 0 else 64
                _serial[(m // br, 4, triton.cdiv(len(q), bq))](
                    p, r, q, out, m, len(q), br, bq, 16, num_warps=bq // 16, enable_fp_fusion=False
                )
        for i, part in zip(ids, out.split(widths, dim=1), strict=True):
            result[i] = part.permute(1, 2, 3, 0)
    return tuple(result)


# Source and query gradients ------------------------------------------------------------------


@triton.jit
def _source_grad(
    P,
    DK,
    R,
    DM,
    DP,
    SB,
    ST,
    SN,
    SD,
    BT,
    T: tl.constexpr,
    D: tl.constexpr,
    BR: tl.constexpr,
    BD: tl.constexpr,
):
    stream = tl.program_id(2)
    pos = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.program_id(1) * BD + tl.arange(0, BD)
    row = pos * 4 + stream
    valid = (pos < BT)[:, None] & (col < D)[None, :]
    idx = row[:, None] * D + col[None, :]
    p = tl.load(P + idx, valid, 0.0).to(tl.float32)
    k0 = (pos // T) * SB + (pos % T) * ST + stream * SN
    dk = tl.load(DK + k0[:, None] + col[None, :] * SD, valid, 0.0)
    r = tl.load(R + row, pos < BT, 0.0)
    dm = tl.load(DM + row, pos < BT, 0.0)
    dp = dk * r[:, None] + (2.0 * p) * dm[:, None]
    tl.store(DP + idx, dp, valid)


@triton.jit
def _source_rms_grad(P, DK, Out, SB, ST, SN, SD, BT, T: tl.constexpr, D: tl.constexpr, BR: tl.constexpr):
    n = tl.program_id(1)
    pos = tl.program_id(0) * BR + tl.arange(0, BR)
    row = pos * 4 + n
    k0 = (pos // T) * SB + (pos % T) * ST + n * SN
    acc = tl.full((BR, 128), 0.0, tl.float32)
    for j in range(D // 128):
        col = j * 128 + tl.arange(0, 128)
        p = tl.load(P + row[:, None] * D + col[None, :], (pos < BT)[:, None], 0.0).to(tl.float32)
        dk = tl.load(DK + k0[None, :] + col[:, None] * SD, (pos < BT)[None, :], 0.0)
        acc += tl.trans(dk) * p
    lanes = tl.permute(tl.reshape(acc, (BR, 4, 32)), (0, 2, 1))
    dr = _row_reduce(tl.reshape(lanes, (BR, 128)), BR)
    tl.store(Out + row, dr, pos < BT)


def _source_dr(p, dk):
    br, nw = 32, 4
    b, t, n, d = p.shape
    if d != 1536 or b * t < 2048 or dk.stride(-1) == 1:
        return (dk * p).sum(-1)
    dr = dk.new_empty((b, t, n))
    _source_rms_grad[(triton.cdiv(b * t, br), 4)](
        p, dk, dr, *dk.stride(), b * t, t, d, br, num_warps=nw, enable_fp_fusion=False
    )
    return dr


@triton.jit
def _source_adjoint(P, R, Q, DS, VGrad, OUT, M, Counts, Blocks, D: tl.constexpr, BR: tl.constexpr):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    n = tl.program_id(1)
    pos = row * 4 + n
    # A warp holds one full dKey row in twelve tiles. Preserve the serial
    # GEMM chain inside a group, then accumulate groups in reverse order.
    # Keep the outer loop dynamic to bound compilation cost for long prefixes.
    keys = ()
    for k in tl.static_range(12):
        keys += (tl.full((BR, 128), 0.0, tl.float32),)
    for i in tl.range(0, Blocks, num_stages=1):
        query = Q[0]
        scores = DS[0]
        for u in tl.static_range(1, 8):
            query = tl.where(i == u, Q[u], query)
            scores = tl.where(i == u, DS[u], scores)
        query = tl.multiple_of(query, 8)
        scores = tl.multiple_of(scores, 8)
        count = (Counts >> (4 * i)) & 15
        block = ()
        for k in tl.static_range(12):
            block += (tl.full((BR, 128), 0.0, tl.float32),)
        for j in tl.static_range(6):
            update = ()
            weight = tl.load(scores + (n * count + j) * M + row, j < count, 0.0)
            for k in tl.static_range(12):
                col = k * 128 + tl.arange(0, 128)
                q = tl.load(query + (j * 4 + n) * D + col, j < count, 0.0)
                update += (tl.fma(weight[:, None], q[None, :], block[k]),)
            block = update
        nxt = ()
        for k in tl.static_range(12):
            nxt += (keys[k] + block[k],)
        keys = nxt
    ps = ()
    # Issue the value-path reads before the RMS reduction. Retain both
    # inputs in registers so the last store also completes the BF16 add.
    values = ()
    acc = tl.full((BR, 128), 0.0, tl.float32)
    for tile in tl.static_range(12):
        col = tile * 128 + tl.arange(0, 128)
        p = tl.load(P + pos[:, None] * D + col[None, :])
        ps += (p,)
        if VGrad is not None:
            values += (tl.load(VGrad + pos[:, None] * D + col[None, :]),)
        acc += keys[tile] * p.to(tl.float32)
    lanes = tl.permute(tl.reshape(acc, (BR, 4, 32)), (0, 2, 1))
    dr = _row_reduce(tl.reshape(lanes, (BR, 128)), BR)
    r = tl.load(R + pos)
    dm = (-0.5 * dr * ((r * r) * r)) / D
    for tile in tl.static_range(12):
        col = tile * 128 + tl.arange(0, 128)
        out = keys[tile] * r[:, None] + (2.0 * ps[tile].to(tl.float32)) * dm[:, None]
        if VGrad is not None:
            gv = values[tile].to(tl.float32)
            out = _bf(out) + gv
        tl.store(OUT + pos[:, None] * D + col[None, :], out)


@lru_cache(None)
def _source_kernel(device, groups, counts):
    return _compile(device, "SOURCE", "source_grad", {"NG": groups, "COUNTS": counts})


@lru_cache(None)
def _joint_source_kernel(device, groups, counts, nq):
    # One warp covers 8 channels per lane. The number of lanes across
    # channels, queries per lane and time tile depend on the suffix width.
    rn, aq, bk = {
        4: (16, 2, 16),
        10: (16, 5, 16),
        16: (8, 4, 16),
        22: (8, 6, 16),
        28: (8, 7, 8),
        34: (8, 9, 8),
        40: (8, 5, 8),
        45: (8, 6, 8),
    }[nq]
    flags = {"NG": groups, "COUNTS": counts, "NQ": nq, "RN": rn, "AQ": aq, "BK": bk}
    query_ctas = (1536 // (rn * 8 * 4)) * triton.cdiv(nq, (32 // rn) * aq)
    return _compile(device, "SOURCE", "source_grad", flags), 64 + query_ctas


def _source_adjoint_grad(p, r, qs, ds, value_grad=None):
    return _source_products(p, r, qs, ds, value_grad, 0)[0]


def _source_products(p, r, qs, ds, value_grad, ntiles):
    """Join source and query tiles when the whole reverse schedule is present."""
    br, nw = 4, 4
    b, t, n, d = p.shape
    pairs = [(q, g) for q, g in zip(qs, ds, strict=True) if g is not None][::-1]
    if not pairs:
        return value_grad, None
    inputs = tuple(q if q.data_ptr() % 32 == 0 else q.clone() for q, g in pairs)
    scores = tuple(g.permute(3, 0, 1, 2).contiguous() for q, g in pairs)
    # Four bits per query count. The pointer tuples have a fixed length,
    # and only the first len(inputs) entries are read.
    counts = sum(len(q) << (4 * i) for i, q in enumerate(inputs))
    out = torch.empty_like(p)
    query_ptrs = inputs + (inputs[0],) * (8 - len(inputs))
    score_ptrs = scores + (scores[0],) * (8 - len(scores))
    if value_grad is not None:
        # Only the complete reverse schedule uses static group sizes. Partial
        # graphs and unaligned views retain the dynamic reduction below.
        value_grad = value_grad.contiguous()
        groups = len(inputs)
        if (
            _supported_shape(p)
            and n == 4
            and p.is_contiguous()
            and p.data_ptr() % 8 == 0
            and r.is_contiguous()
            and r.dtype == torch.float32
            and value_grad.dtype == p.dtype
            and value_grad.data_ptr() % 8 == 0
            and tuple(map(len, inputs)) == (4, 6, 6, 6, 6, 6, 6, 5)[:groups]
            and all(s.data_ptr() % 16 == 0 and s.dtype == torch.float32 for s in scores)
            and all(q.is_contiguous() and q.dtype == torch.float32 for q in inputs)
        ):
            pointers = [v for pair in zip(query_ptrs, score_ptrs, strict=True) for v in pair]
            m = b * t
            args = [p, r, *pointers, value_grad, out, m]
            if ntiles == groups == len(qs) and p.data_ptr() % 16 == 0:
                widths = [len(q) for q in qs]
                nq = sum(widths)
                part = r.new_empty((m // 256, 4, nq, 1536))
                op, blocks = _joint_source_kernel(p.device, groups, counts, nq)
                op(grid=(blocks, m // 256, 4), block=(128, 1, 1), args=[*args, part])
                return out, part.split(widths, dim=2)
            op = _source_kernel(p.device, groups, counts)
            op(grid=(m // 4, n, 1), block=(128, 1, 1), args=args)
            return out, None
    _source_adjoint[(b * t // br, n)](
        p,
        r,
        query_ptrs,
        score_ptrs,
        value_grad,
        out,
        b * t,
        counts,
        len(inputs),
        d,
        br,
        num_warps=nw,
        enable_fp_fusion=False,
    )
    return out, None


@triton.jit
def _key_fwd(P, Key, R, D: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.full((1, 128), 0.0, tl.float32)
    ps = ()
    for j in tl.static_range(12):
        col = j * 128 + tl.arange(0, 128)
        raw = tl.load(P + row * D + col)
        x = raw.to(tl.float32)
        acc += x[None, :] * x[None, :]
        ps += (raw,)
    r = tl.rsqrt(_row_reduce(acc, 1) * (1.0 / D) + 1e-6)
    tl.store(R + row + tl.arange(0, 1), r)
    for j in tl.static_range(12):
        col = j * 128 + tl.arange(0, 128)
        tl.store(Key + row * D + col[None, :], ps[j][None, :].to(tl.float32) * r[:, None])


@triton.jit
def _source_query_parts(
    P, R, DS, Part, M, Q: tl.constexpr, BQ: tl.constexpr, BD: tl.constexpr, BK: tl.constexpr
):
    pid = tl.program_id(0)
    ix = pid // tl.cdiv(Q, BQ)
    y = pid % tl.cdiv(Q, BQ)
    stream = tl.program_id(1)
    tile = tl.program_id(2)
    col = ix * BD + tl.arange(0, BD)
    q = y * BQ + tl.arange(0, BQ)
    acc = tl.full((BQ, BD), 0.0, tl.float32)
    for s in range(256 // BK):
        row = tile * 256 + s * BK + tl.arange(0, BK)
        pos = row * 4 + stream
        x = tl.load(P + pos[:, None] * 1536 + col[None, :]).to(tl.float32)
        r = tl.load(R + pos)
        a = tl.load(DS + (stream * Q + q[:, None]) * M + row[None, :], q[:, None] < Q, 0.0)
        acc = tl.dot(a, x * r[:, None], acc, input_precision="ieee")
    tl.store(Part + ((tile * 4 + stream) * Q + q[:, None]) * 1536 + col[None, :], acc, q[:, None] < Q)


def _source_queries(p, r, qs, grads):
    # Each source has the score adjoints of all subsequent groups at
    # this point. Assemble the small score rows, keeping values in place.
    if not any(g is not None for g in grads):
        return (None,) * len(qs)
    m = p.shape[0] * p.shape[1]
    parts = [
        x.permute(3, 0, 1, 2).reshape(4, len(q), m) if x is not None else r.new_zeros((4, len(q), m))
        for q, x in zip(qs, grads, strict=True)
    ]
    ds = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0].contiguous()
    nq = ds.size(1)
    out = ds.new_empty((m // 256, 4, nq, 1536))
    # Each output is the original 256-token serial chain of FP32 FMAs.
    bq = 32 if 16 < nq <= 32 else 16
    _source_query_parts[(24 * triton.cdiv(nq, bq), 4, m // 256)](
        p, r, ds, out, m, nq, bq, 64, 16, num_warps=1, num_stages=1, enable_fp_fusion=False
    )
    return tuple(
        part if g is not None else None
        for part, g in zip(out.split([len(q) for q in qs], dim=2), grads, strict=True)
    )


@triton.jit
def _source_query_finish(Part, Stride, Out, Tiles, Q: tl.constexpr, C: tl.constexpr, BD: tl.constexpr):
    # Visit the source-major partials in two equally long sums. When
    # the source count is odd their boundary bisects the middle source.
    idx = tl.program_id(0) * BD + tl.arange(0, BD)
    n = tl.program_id(0) // (Q * 1536 // BD)
    k = idx - n * Q * 1536
    left = tl.full((BD,), 0.0, tl.float32)
    right = tl.full((BD,), 0.0, tl.float32)
    for i in tl.static_range(C):
        base = Part[i] + n * Stride[i] + k
        if i * 2 < C:
            end = Tiles
            if i * 2 + 1 == C:
                end = Tiles // 2
            for j in range(end):
                left += tl.load(base + j * 4 * Stride[i])
        if i * 2 + 1 >= C:
            start = 0
            if i * 2 + 1 == C:
                start = Tiles // 2
            for j in range(start, Tiles):
                right += tl.load(base + j * 4 * Stride[i])
    tl.store(Out + idx, left + right)


class _QueryTiles(torch.autograd.Function):
    """Broadcast queries to each source and its 256-token tiles.

    Backward joins the source-wise products without concatenating the
    FP32 partials. Views with a wider query stride share storage.
    """

    @staticmethod
    def forward(ctx, q, c, m):
        ctx.set_materialize_grads(False)
        v = q.detach().transpose(0, 1).unsqueeze(0).expand(m // 256, -1, -1, -1)
        return tuple(v.detach() for _ in range(c))

    @staticmethod
    @once_differentiable
    def backward(ctx, *parts):
        ref = next((x for x in parts if x is not None), None)
        if ref is None:
            return None, None, None
        tiles, n, q, d = ref.shape
        values = tuple(
            x if x is not None else torch.zeros_like(ref, memory_format=torch.contiguous_format)
            for x in parts
        )
        strides = tuple(v.stride(1) for v in values)
        out = ref.new_empty(n, q, d)
        _source_query_finish[(out.numel() // 64,)](
            values, strides, out, tiles, q, len(parts), 64, num_warps=1, enable_fp_fusion=False
        )
        return out.transpose(0, 1), None, None


class _SourceKey(torch.autograd.Function):
    """Keep BF16 source values and their scalar RMS instead of FP32 copies."""

    @staticmethod
    def forward(ctx, p, bank, scale, ready, *tiles):
        ctx.online = bank is not None and bank.online
        if ctx.online:
            r = _dot(p, mode=2) if scale is None else scale.detach()
            queries = bank.queries[len(bank.keys) :]
            ctx.ntiles = len(tiles)
            if tiles:
                queries = queries[: -len(tiles)] + tuple(x[0].transpose(0, 1) for x in tiles)
            ctx.save_for_backward(p, r, *queries)
            ctx.mark_non_differentiable(r)
            ctx.set_materialize_grads(False)
            # Pass an identity edge into the chain of grouped value reads.
            # Its gradient arrives with the score gradients, after the last
            # consumer of this source. No additional source storage is needed.
            return r, *future_scores(p, r, queries, len(bank.keys), ready), p.detach()
        out = torch.empty_like(p, dtype=torch.float32) if bank is None else bank.storage[len(bank.keys)]
        d = p.size(-1)
        if d == 1536:
            r = out.new_empty(p.shape[:-1])
            _key_fwd[(r.numel(),)](p, out, r, d, num_warps=1, enable_fp_fusion=False)
        else:
            r = _dot(p, mode=2)
            _scale[(r.numel(), triton.cdiv(d, 512))](p, r, out, d, 512, num_warps=4)
        queries = () if bank is None else bank.queries[len(bank.keys) :]
        ctx.save_for_backward(p, r, *queries)
        ctx.mark_non_differentiable(r)
        ctx.set_materialize_grads(False)
        if queries:
            # These zero-stride views carry dScores for all future readers.
            # The normalized key is already in the append-only forward bank.
            token = r.new_zeros(())
            return r, *(token.expand(len(q), *r.shape) for q in queries)
        return r, out

    @staticmethod
    @once_differentiable
    def backward(ctx, _, *grads):
        p, r, *qs = ctx.saved_tensors
        if ctx.online:
            dp, dq = _source_products(p, r, qs, grads[:-1], grads[-1], ctx.ntiles)
            if ctx.ntiles:
                if dq is None:
                    dq = _source_queries(p, r, qs[-ctx.ntiles :], grads[-ctx.ntiles - 1 : -1])
                return dp, None, None, None, *dq
            return dp, None, None, None
        if qs:
            return _source_adjoint_grad(p, r, qs, grads), None, None, None
        dk = grads[0]
        if dk is None:
            return None, None, None, None
        b, t, _, d = p.shape
        dr = _source_dr(p, dk)
        dm = (-0.5 * dr * r.pow(3)) / d
        dp = torch.empty_like(p)
        _source_grad[(triton.cdiv(b * t, 32), triton.cdiv(d, 64), 4)](
            p,
            dk,
            r,
            dm.contiguous(),
            dp,
            *dk.stride(),
            b * t,
            t,
            d,
            32,
            64,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return dp, None, None, None


def ordered_key(value):
    return _SourceKey.apply(value.contiguous(), None, None, None)[1]


# Grouped values and their backward edges -----------------------------------------------------


@triton.jit
def _pair_product(x, y):
    # Round two BF16 products together, then reduce them in the original FP32 order.
    return tl.inline_asm_elementwise(
        "mul.rn.bf16x2 $0, $1, $2;", "=r,r,r", [x, y], dtype=tl.bfloat16, is_pure=True, pack=2
    ).to(tl.float32)


@triton.jit
def _value_grad(
    V,
    W,
    G,
    DW,
    DV,
    FUTURE,
    M,
    D: tl.constexpr,
    C: tl.constexpr,
    Q: tl.constexpr,
    BR: tl.constexpr,
    PACKED: tl.constexpr,
):
    # One warp reuses its source across all queries and forms dW and dV.
    pid = tl.program_id(0)
    row = pid // C * BR + tl.arange(0, BR)
    c = pid % C
    p = V[0]
    dst = DV[0]
    for j in tl.static_range(1, C):
        p = tl.where(c == j, V[j], p)
        dst = tl.where(c == j, DV[j], dst)
    if FUTURE is not None:
        prev = FUTURE[0]
        for j in tl.static_range(1, C):
            prev = tl.where(c == j, FUTURE[j], prev)
        prev = tl.multiple_of(prev, 8)
    p = tl.multiple_of(p, 8)
    dst = tl.multiple_of(dst, 8)
    acc = ()
    ws = ()
    for i in tl.static_range(Q):
        acc += (tl.full((BR, 128), 0.0, tl.float32),)
        ws += (tl.load(W + ((i * C + c) * M) + row, row < M, 0.0),)
    for j in range((D + 127) // 128):
        col = j * 128 + tl.arange(0, 128)
        off = row[:, None] * D + col[None, :]
        mask = (row < M)[:, None] & (col < D)[None, :]
        v = tl.load(p + off, mask, 0.0)
        nxt = ()
        vz = ()
        for i in tl.static_range(Q):
            g = tl.load(G[i] + off, mask, 0.0)
            if PACKED:
                nxt += (acc[i] + _pair_product(g, v),)
                vz += (_pair_product(g, tl.broadcast_to(ws[i][:, None], BR, 128)),)
            else:
                gf = g.to(tl.float32)
                nxt += (acc[i] + _bf(gf * v.to(tl.float32)),)
                vz += (_bf(gf * ws[i][:, None].to(tl.float32)),)
        acc = nxt
        z = tl.full((BR, 128), 0.0, tl.float32)
        for i in tl.static_range(4):
            if i < Q:
                u = vz[i]
                if i + 4 < Q:
                    u += vz[i + 4]
                z += u
        if FUTURE is not None:
            z = _bf(z) + tl.load(prev + off, mask, 0.0).to(tl.float32)
        tl.store(dst + off, z, mask)
    for i in tl.static_range(Q):
        tl.store(DW + ((i * C + c) * M) + row, _row_reduce(acc[i], BR), row < M)


class _Values(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weights, split, packed, head, *sources):
        ctx.packed = packed
        ctx.split = split
        ctx.set_materialize_grads(False)
        q, c = weights.shape[:2]
        d = sources[0].shape[-1]
        m = sources[0].numel() // d
        w = weights.contiguous()
        ctx.save_for_backward(w, *sources)
        if packed and split and head is not None:
            return (*head.mix(sources, w), *(v.detach() for v in sources))
        if c == 1:
            # A captured graph can be replayed after its input buffer changes.
            # Do not expose multiple views of that buffer as graph outputs.
            source = sources[0].detach()
            if split and torch.cuda.is_current_stream_capturing():
                source = source.clone()
            out = source.unsqueeze(0).expand(q, -1, -1, -1, -1)
        else:
            if packed:
                out = _paired_values(sources, w)
            else:
                out = weights.new_empty((q, *sources[0].shape))
                bq = 8 if q > 4 else 4
                _mix_values[(m, triton.cdiv(d, 256), triton.cdiv(q, bq))](
                    sources, w, out, m, d, c, q, bq, 256, num_warps=4
                )
        return (*out.unbind(0), *(v.detach() for v in sources)) if split else out

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        w, *sources = ctx.saved_tensors
        dw, ds = _values_backward(w, sources, grads, ctx.split, ctx.packed)
        return dw, None, None, None, *ds


def _values_backward(w, sources, grads, split, packed):
    q, c, b, t, n = w.shape
    # Each sublayer already returns one gradient. Read those allocations
    # directly to avoid assembling the entire block on the backward path.
    future = None
    if split:
        grads, chain = grads[:q], grads[q:]
        if all(x is not None for x in chain):
            future = tuple(x.contiguous() for x in chain)
        elif any(x is not None for x in chain):
            future = tuple(x.contiguous() if x is not None else torch.zeros_like(sources[0]) for x in chain)
    else:
        grads = grads[0].unbind(0)
    grad = tuple(g.contiguous() if g is not None else torch.zeros_like(sources[0]) for g in grads)
    d = grad[0].size(-1)
    m = b * t * n
    # The select backward in the oracle returns a contiguous weight gradient.
    # Its layout also determines the reduction order in softmax backward.
    dw = torch.empty_like(w)
    ds = tuple(torch.empty_like(v) for v in sources)
    br = 2 if packed and c >= 3 else 1
    _value_grad[(m * c // br,)](
        tuple(sources),
        w,
        grad,
        dw,
        ds,
        future,
        m,
        d,
        c,
        q,
        br,
        packed,
        num_warps=br,
        enable_fp_fusion=False,
    )
    return dw, ds


@lru_cache(None)
def _tail_kernel(device, count):
    flags = {"LAST": int(count % 2 == 0), "MIDDLE": int(count <= 6)}
    return _compile(device, "TAIL", "tail_value_grad", flags)


class _TailValues(torch.autograd.Function):
    """Pair the fifth and sixth reads, and the seventh and eighth reads.

    The earlier read of each pair exposes private edges for the later
    weights and six or four cotangents. Only the newest source receives
    its gradient at the later read. The fifth and sixth reads also pass
    through gradients from the last pair, preserving the BF16 add order.
    """

    @staticmethod
    def forward(ctx, weights, head, *inputs):
        c = weights.size(1)
        sources = tuple(v if v.data_ptr() % 8 == 0 else v.clone() for v in inputs[:c])
        w = weights.contiguous()
        ctx.save_for_backward(w, *sources)
        ctx.set_materialize_grads(False)
        values = head.mix(sources, w) if head is not None else _paired_values(sources, w).unbind(0)
        if c <= 6:
            values += tuple(v.detach() for v in sources)
        if c % 2 == 0:
            return values
        count = 6 if c == 5 else 4
        edge = w.detach().view(-1)[:1].expand(count, c + 1, *w.shape[2:])
        return *values, edge, *(sources[i % c].detach() for i in range(count))

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        w, *sources = ctx.saved_tensors
        q, c = w.shape[:2]

        def aligned(g):
            if g is None:
                return torch.zeros_like(sources[0])
            g = g.contiguous()
            return g if g.data_ptr() % 16 == 0 else g.clone()

        grad = tuple(aligned(x) for x in grads[:q])
        chain = grads[q : q + c] if c <= 6 else ()
        dw = torch.empty_like(w)
        m = sources[0].numel() // 1536
        args = [w, dw, *sources[:7], *grad]
        if c % 2 == 0:
            dv = torch.empty_like(sources[-1])
            args.extend([aligned(chain[-1]) if chain else sources[-1], dv])
            nt = 288 if c == 6 else 384
            _tail_kernel(w.device, c)(grid=(m, 1, 1), block=(nt, 1, 1), args=args)
            prev = chain[:-1] if chain else (None,) * 7
            return dw, None, *prev, dv, w, *grad
        next_w, *later = grads[q + len(chain) :]
        ds = tuple(torch.empty_like(x) for x in sources)
        if next_w is None:
            # A loss at an earlier exit may not visit the second read.
            _value_grad[(m * c // 2,)](
                tuple(sources),
                w,
                grad,
                dw,
                ds,
                None,
                m,
                1536,
                c,
                q,
                2,
                True,
                num_warps=2,
                enable_fp_fusion=False,
            )
        else:
            args.extend([next_w, *later, *(aligned(x) for x in chain), *ds])
            nt = 160 if c == 5 else 224
            _tail_kernel(w.device, c)(grid=(m, 1, 1), block=(nt, 1, 1), args=args)
        return dw, None, *ds


# Key bank and grouped history retrieval ------------------------------------------------------


class KeyBank:
    """Store FP32 keys or small per-reader scores for one model forward.

    Each normalization writes a fresh, disjoint slot. Published prefixes
    remain immutable. Only fallback shapes need a prefix during backward.
    """

    def __init__(self, capacity, queries=(), *, online=False, pair_tail=False, group_queries=False):
        if queries and (
            len(queries) != capacity
            or capacity > 8
            or any(
                q.ndim != 3
                or q.shape[1:] != (4, 1536)
                or not 1 <= len(q) <= 8
                or not q.is_contiguous()
                or q.dtype != torch.float32
                for q in queries
            )
        ):
            raise ValueError("invalid query schedule for deferred key gradients")
        # The training reader has at most six queries. Retain the ordinary
        # key chain for standalone schedules with seven or eight queries.
        self.queries = tuple(q.detach() for q in queries) if all(len(q) <= 6 for q in queries) else ()
        self.capacity = capacity
        # The score schedule is validated for the eight benchmark groups.
        self.online = online and tuple(map(len, self.queries)) == (5, 6, 6, 6, 6, 6, 6, 4)
        self.pending_queries = queries if group_queries and self.online else ()
        self.tiles = ()
        self.pair_tail = pair_tail and self.online
        self.tail_edges = ()
        self.storage = None
        self.keys = []
        self.scales = []
        self.values = []

    def complete(self, x, taps, previous=None):
        """Publish one expanded source and score its segmented readers on chip."""
        segments = ()
        if self.online and _supported_shape(x) and self.queries[0].device == x.device:
            segments = boundary_queries(self.queries, len(self.keys), x.shape[0] * x.shape[1])
        y, r, ready = _completed_source(x, taps, previous, segments)
        self.append(y, r, ready=ready)
        return y

    def append(self, value, scale=None, *, ready=None):
        if len(self.keys) >= self.capacity:
            raise ValueError("completed key capacity exceeded")
        if self.queries and (
            value.shape[-2:] != (4, 1536)
            or value.shape[0] * value.shape[1] % 64
            or self.queries[0].device != value.device
        ):
            raise ValueError("invalid source shape for deferred key gradients")
        if scale is not None and (
            not self.online
            or scale.device != value.device
            or scale.shape != value.shape[:-1]
            or scale.dtype != torch.float32
            or not scale.is_contiguous()
        ):
            raise ValueError("invalid completed source scale")
        value = value.contiguous()
        if self.online:
            if self.values and (
                self.values[0].shape != value.shape or self.values[0].device != value.device
            ):
                raise ValueError("all keys must have the same shape and device")
        elif self.storage is None:
            self.storage = value.new_empty((self.capacity, *value.shape), dtype=torch.float32)
        if not self.online and (
            value.shape != self.storage.shape[1:] or value.device != self.storage.device
        ):
            raise ValueError("all keys must have the same shape and device")
        if self.pending_queries:
            m = value.shape[0] * value.shape[1]
            self.tiles = tuple(
                _QueryTiles.apply(q, i + 1, m)
                if m <= 16384 and m % 512 == 0 and _can_split_queries(q, [value] * (i + 1))
                else ()
                for i, q in enumerate(self.pending_queries)
            )
            self.pending_queries = ()
        index = len(self.keys)
        tiles = tuple(group[index] for group in self.tiles[index:] if group)
        scale, *edges = _SourceKey.apply(value, self, scale, ready, *tiles)
        if self.online:
            value = edges.pop()
        key = edges if self.queries else edges[0]
        self.values.append(value)
        self.keys.append(key)
        self.scales.append(scale)

    def prefix(self):
        return self.storage[: len(self.keys)]


def _score(q, *keys, prefix=None):
    k = torch.stack(keys) if prefix is None else prefix
    with torch.autocast(device_type=k.device.type, enabled=False):
        return torch.einsum("qnk,cbtnk->qcbtn", q.to(k.dtype), k)


@triton.jit
def _query_parts(
    DS, K, R, Part, M, BT, D: tl.constexpr, Q: tl.constexpr, BD: tl.constexpr, UNROLL: tl.constexpr,
    CHAIN: tl.constexpr,
):
    j = tl.program_id(2)
    n = tl.program_id(1)
    col = tl.program_id(0) * BD + tl.arange(0, BD)
    # Each FMA chain belongs to exactly one completed source.
    c = j * CHAIN // BT
    source = K[0]
    inv = R[0]
    for i in tl.static_range(1, len(K)):
        source = tl.where(i == c, K[i], source)
        inv = tl.where(i == c, R[i], inv)
    source = tl.multiple_of(source, 8)
    acc = ()
    for k in tl.static_range(Q):
        acc += (tl.full((BD,), 0.0, tl.float32),)
    for i in range(CHAIN // UNROLL):
        for u in tl.static_range(UNROLL):
            row = j * CHAIN + i * UNROLL + u
            pos = (row - c * BT) * 4 + n
            key = tl.load(source + pos * D + col).to(tl.float32) * tl.load(inv + pos)
            nxt = ()
            for k in tl.static_range(Q):
                a = tl.load(DS + (n * Q + k) * M + row)
                nxt += (tl.fma(key, a, acc[k]),)
            acc = nxt
    for k in tl.static_range(Q):
        tl.store(Part + ((j * 4 + n) * Q + k) * D + col, acc[k])


@triton.jit
def _query_finish(Part, DQ, M: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, GROUPS: tl.constexpr):
    col = tl.program_id(0) * BD + tl.arange(0, BD)
    y = tl.full((BD,), 0.0, tl.float32)
    for i in tl.static_range(GROUPS):
        p = tl.full((BD,), 0.0, tl.float32)
        for j in range(M // 512):
            p += tl.load(Part + (i * (M // 512) + j) * D + col)
        y += p
    tl.store(DQ + col, y)


def _can_split_queries(q, sources):
    b, t, n, d = sources[0].shape
    m = b * t * len(sources)
    return d == 1536 and 6144 <= m <= 131072 and m % 512 == 0 and (b * t) % 256 == 0 and len(q) in (4, 5, 6)


def _query_grad(ds, sources, scales):
    """Form each normalized key in registers as the query gradient consumes it."""
    n, q, m = ds.shape
    d = sources[0].shape[-1]
    ds = ds.contiguous()
    # Match the reference FP32 batched GEMM. SM80 reduces four groups of
    # 128-token FMA chains, while SM90 uses two groups of 256-token chains.
    chain = 128 if torch.cuda.get_device_capability(ds.device) == (8, 0) else 256
    part = ds.new_empty((m // chain, n, q, d))
    dq = ds.new_empty((n, q, d))
    _query_parts[(d // 64, 4, m // chain)](
        ds,
        tuple(sources),
        tuple(scales),
        part,
        m,
        m // len(sources),
        d,
        q,
        64,
        8,
        chain,
        num_warps=1,
        enable_fp_fusion=False,
    )
    _query_finish[(n * q * d // 32,)](
        part, dq, m, n * q * d, 32, 512 // chain, num_warps=1, enable_fp_fusion=False
    )
    return dq.transpose(0, 1)


@triton.jit
def _accumulate_key(
    QS,
    DS,
    Prev,
    Out,
    M,
    S0,
    S1,
    S2,
    PN,
    PD,
    Q: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
):
    # Round the full query contraction before adding later blocks.
    n = tl.program_id(2)
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BD + tl.arange(0, BD)
    a = tl.full((BD, BM), 0.0, tl.float32)
    for j in tl.static_range(Q):
        q = tl.load(QS + (j * 4 + n) * D + col)
        g = tl.load(DS + n * S0 + j * S1 + row * S2)
        a = tl.fma(q[:, None], g[None, :], a)
    off = (n * D + col[:, None]) * M + row[None, :]
    a += tl.load(Prev + n * PN + col[:, None] * PD + row[None, :])
    tl.store(Out + off, a)


def _key_update(q, part, prev, b, t):
    n, d = q.shape[1:]
    m = b * t
    if (
        prev is not None
        and d == 1536
        and m % 128 == 0
        and q.is_contiguous()
        and prev.stride(1) == 1
        and prev.stride(0) == t
    ):
        out = q.new_empty((n, d, m))
        _accumulate_key[(m // 128, d // 16, 4)](
            q,
            part,
            prev,
            out,
            m,
            *part.stride(),
            prev.stride(2),
            prev.stride(3),
            len(q),
            d,
            128,
            16,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return out.view(n, d, b, t).permute(2, 3, 0, 1)
    out = torch.bmm(q.permute(1, 2, 0), part).view(n, d, b, t).permute(2, 3, 0, 1)
    return out if prev is None else prev + out


class _ReplayScores(torch.autograd.Function):
    """Save BF16 sources and one inverse RMS per stream for the query gradient."""

    @staticmethod
    def forward(ctx, q, sources, bank, recompute, *keys):
        online = bank is not None and bank.online
        prefix = bank.prefix() if bank is not None and not online else None
        scales = bank.scales if bank is not None and _can_split_queries(q, sources) else ()
        ctx.count = len(sources)
        ctx.grouped = online and bool(bank.tiles and bank.tiles[ctx.count - 1])
        ctx.recompute = recompute
        if not ctx.grouped:
            ctx.save_for_backward(q, None if scales or recompute else prefix, *sources, *scales)
        ctx.set_materialize_grads(False)
        if online:
            logits = torch.stack([k.permute(3, 0, 1, 2) for k in keys], dim=2).permute(1, 2, 3, 4, 0)
        else:
            logits = _score(q, *keys, prefix=prefix)
        ctx.deferred = bank is not None and bool(bank.queries)
        if ctx.deferred:
            return (logits,)
        # Thread immutable keys through successive read nodes. Their gradients
        # arrive in reverse block order, ready for the current dK epilogue.
        return (logits, *(k.detach() for k in keys))

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, *future):
        if grad is None:
            if ctx.deferred:
                return (None,) * (4 + ctx.count)
            return None, None, None, None, *future
        if ctx.grouped:
            return None, None, None, None, *grad.unbind(1)
        q, prefix, *saved = ctx.saved_tensors
        c = ctx.count
        sources, scales = saved[:c], saved[c:]
        b, t, n, d = sources[0].shape
        ds = grad.permute(4, 0, 1, 2, 3).reshape(n, len(q), -1)
        with torch.autocast("cuda", enabled=False):
            if scales:
                dq = _query_grad(ds, sources, scales)
            else:
                if prefix is None:
                    prefix = q.new_empty((c, b, t, n, d), dtype=torch.float32)
                    for i, v in enumerate(sources):
                        r = _dot(v, mode=2)
                        _scale[(r.numel(), triton.cdiv(d, 512))](v, r, prefix[i], d, 512, num_warps=4)
                dq = torch.bmm(ds, prefix.view(-1, n, d).transpose(0, 1)).transpose(0, 1)
                del prefix
            if ctx.deferred:
                return dq, None, None, None, *grad.unbind(1)
            if ctx.recompute or any(v is not None for v in future):
                dk = [
                    _key_update(q, part, v, b, t)
                    for part, v in zip(ds.split(b * t, dim=-1), future, strict=True)
                ]
            else:
                dk = torch.bmm(q.permute(1, 2, 0), ds).view(n, d, c, b, t).permute(2, 3, 4, 0, 1).unbind(0)
        return dq, None, None, None, *dk


@triton.jit
def _score_sum(parts, C: tl.constexpr):
    # ATen reduces the source axis of the transposed GEMM output with a
    # power-of-two lane tree. Its backward reduction has contiguous input
    # and uses a different (four-way interleaved) order.
    if C == 1:
        return parts[0]
    elif C == 2:
        return parts[0] + parts[1]
    elif C == 3:
        return (parts[0] + parts[2]) + parts[1]
    elif C == 8:
        return ((parts[0] + parts[1]) + (parts[2] + parts[3])) + (
            (parts[4] + parts[5]) + (parts[6] + parts[7])
        )
    else:
        a, b, c, d = parts[0], parts[1], parts[2], parts[3]
        if C >= 5:
            a += parts[4]
        if C >= 6:
            b += parts[5]
        if C >= 7:
            c += parts[6]
        return (a + b) + (c + d)


@triton.jit
def _normal_scores(X, Pitch, W, LSE, EX, Den, BT, QS, C: tl.constexpr, K: tl.constexpr):
    # Eight tokens of four streams share one warp. Each stream load
    # occupies a 32-byte sector and the output is a contiguous vector.
    offset = tl.program_id(0) * K + tl.arange(0, K)
    q = tl.program_id(1)
    j, n = offset // 4, offset % 4
    x0 = q * QS + j
    dest = q * BT * 4 + offset
    s = ()
    maximum = tl.full((K,), -float("inf"), tl.float32)
    for i in tl.static_range(C):
        u = tl.load(X[i] + x0 + n * Pitch[i], j < BT, 0.0)
        maximum = tl.maximum(maximum, u)
        s += (u,)
    ex = ()
    for i in tl.static_range(C):
        ex += (libdevice.exp(s[i] - maximum),)
    den = _score_sum(ex, C)
    tl.store(LSE + dest, maximum + libdevice.log(den), j < BT)
    tl.store(Den + dest, den, j < BT)
    for i in tl.static_range(C):
        index = dest + (q * (C - 1) + i) * BT * 4
        tl.store(W + index, tl.div_rn(ex[i], den), j < BT)
        tl.store(EX + index, ex[i], j < BT)


@triton.jit
def _score_adj(DW, DL, EX, Den, Out, M, Q: tl.constexpr, C: tl.constexpr, K: tl.constexpr):
    j = tl.program_id(0) * K + tl.arange(0, K)
    q = tl.program_id(1)
    den = tl.load(Den + q * M + j, j < M, 1.0)
    grad = tl.full((K,), 0.0, tl.float32)
    if DL is not None:
        grad = tl.load(DL + q * M + j, j < M, 0.0)
    ds = ()
    ex = ()
    tmp = ()
    for i in tl.static_range(C):
        idx = (q * C + i) * M + j
        e = tl.load(EX + idx, j < M, 0.0)
        g = tl.full((K,), 0.0, tl.float32)
        if DW is not None:
            g = tl.load(DW + idx, j < M, 0.0).to(tl.float32)
        tmp += (-g * tl.div_rn(tl.div_rn(e, den), den),)
        ex += (e,)
        ds += (tl.div_rn(g, den),)
    total = tl.full((K,), 0.0, tl.float32)
    for i in tl.static_range(4):
        if i < C:
            v = tmp[i]
            if i + 4 < C:
                v += tmp[i + 4]
            total += v
    total += tl.div_rn(grad, den)
    for i in tl.static_range(C):
        tl.store(Out + ((i * 4 + j % 4) * Q + q) * (M // 4) + j // 4, ex[i] * (ds[i] + total), j < M)


class _ScoreNorm(torch.autograd.Function):
    """Normalize the source scores and produce the BF16 weights and FP32 LSE.

    Keep the FP32 numerator and denominator for exact division gradients.
    Write dScores in [source, stream, query, token] order so the per-source
    adjoint can consume each slice directly without a copy.
    """

    @staticmethod
    def forward(ctx, x, *more):
        # The online bank holds one view per source. Its stream pitch
        # depends on how many other readers shared each score tile.
        ctx.separate = x.ndim == 4
        inputs = (x, *more) if ctx.separate else x.unbind(1)
        q, b, t, n = inputs[0].shape
        c = len(inputs)
        w = torch.empty((q, c, b, t, n), device=x.device, dtype=torch.bfloat16)
        ex = torch.empty_like(w, dtype=torch.float32)
        lse = x.new_empty((q, b, t, n))
        den = torch.empty_like(lse)
        pitches = tuple(part.stride(-1) for part in inputs)
        _normal_scores[(triton.cdiv(b * t * n, 256), q)](
            inputs,
            pitches,
            w,
            lse,
            ex,
            den,
            b * t,
            inputs[0].stride(0),
            c,
            256,
            num_warps=4,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(ex, den)
        ctx.set_materialize_grads(False)
        return w, lse

    @staticmethod
    @once_differentiable
    def backward(ctx, dw, dl):
        ex, den = ctx.saved_tensors
        q, c, b, t, n = ex.shape
        if dw is not None:
            dw = dw.contiguous()
        if dl is not None:
            dl = dl.contiguous()
        out = ex.new_empty((c, 4, q, b, t))
        _score_adj[(triton.cdiv(b * t * n, 256), q)](
            dw, dl, ex, den, out, b * t * n, q, c, 256, num_warps=4, enable_fp_fusion=False
        )
        grad = out.permute(2, 0, 3, 4, 1)
        return grad.unbind(1) if ctx.separate else grad


def _read_weights(q, sources, keys, bank, recompute):
    if (
        bank is not None
        and bank.online
        and bank.tiles
        and bank.tiles[len(sources) - 1]
        and sources[0].dtype == torch.bfloat16
    ):
        # The source adjoints own the grouped query gradients. Their
        # score edges can feed normalization without a stack or copy.
        return _ScoreNorm.apply(*keys)
    if recompute or bank is not None:
        s, *updated = _ReplayScores.apply(q, tuple(sources), bank, recompute, *keys)
        if bank is not None and not bank.queries:
            bank.keys = updated
    else:
        s = checkpoint(_score, q, *keys, use_reentrant=False, preserve_rng_state=False)
    qn, cn, b, t, n = s.shape
    m = b * t
    if (
        bank is not None
        and bank.queries
        and cn <= 8
        and sources[0].dtype == torch.bfloat16
        and s.stride() == (cn * m, m, t, 1, qn * cn * m)
    ):
        return _ScoreNorm.apply(s)
    maximum = s.amax(1, keepdim=True).detach()
    exponents = (s - maximum).exp()
    denominator = exponents.sum(1, keepdim=True)
    w = (exponents / denominator).to(sources[0].dtype)
    lse = (maximum + denominator.log()).squeeze(1)
    return w.contiguous(), lse


def ordered_read(q, sources, keys, *, recompute=False, split=False, first_reader=None):
    """Score a block against source_key(s) for every s in sources.

    The replay path assumes the reference RMS epsilon of 1e-6. Both paths
    preserve the forward batched GEMM and avoid stacking BF16 values.
    With split=True, each returned retrieval can feed a separate sublayer
    and supply its own gradient buffer. A KeyBank carries the identity
    edges needed to fuse contributions from subsequent blocks.
    With first_reader, element zero is the projected, normalized sublayer
    input. The other elements are the regular four-stream retrievals.
    """
    if not 1 <= len(q) <= 8 or len(q) * sources[0].numel() >= 2**31:
        raise ValueError("grouped MSAR expects 1..8 queries and 32-bit value offsets")
    bank = keys if isinstance(keys, KeyBank) else None
    if bank is not None:
        if len(bank.keys) != len(sources):
            raise ValueError("expected one cached key per completed source")
        if bank.queries:
            index = len(sources) - 1
            scheduled = bank.queries[index]
            if q.data_ptr() != scheduled.data_ptr() or q.shape != scheduled.shape or not q.is_contiguous():
                raise ValueError("read must use its scheduled block query")
            keys = [edges[index - i] for i, edges in enumerate(bank.keys)]
        else:
            keys = bank.keys
    # The value kernels and replay recipes both address flattened streams.
    # Match the FP32 keys in the backward GEMMs even with BF16 parameters.
    sources = tuple(v.contiguous() for v in sources)
    q = q.float().contiguous()
    w, lse = _read_weights(q, sources, keys, bank, recompute)
    qn, cn = w.shape[:2]
    recipes = None
    packed = False
    if split and bank is not None:
        packed = (
            bank.online
            and w.dtype == torch.bfloat16
            and all(x.dtype == w.dtype and x.storage_offset() % 2 == 0 for x in bank.values)
        )
    # Retain the short final group. Replaying these four values would
    # require rereading the entire bank at the start of backward.
    retain_tail = recompute and packed and first_reader is not None and cn == 8 and qn == 4
    fused_head = (
        first_reader is not None
        and packed
        and 2 <= cn <= 4
        and qn == 6
        and all(s.data_ptr() % 16 == 0 for s in bank.values)
    )
    if recompute:
        if retain_tail:
            recipes = [None] * qn
        elif packed:
            cache = {}
            # The two-source head rebuilds its own first input. Only the
            # other five readers need a slot in the shared replay cache.
            skip = int(fused_head and cn == 2)
            tensors = (w[1:] if skip else w, *bank.values)
            recipes = [None] * skip + [_BlockReplay(tensors, i, cache) for i in range(qn - skip)]
        else:
            recipes = [(wi, *sources) for wi in w.unbind(0)]
    head = None
    if first_reader is not None:
        if not packed or cn < 2:
            raise ValueError("a fused first reader requires a packed group")
        if fused_head:
            block = _HeadValues.apply(
                w,
                first_reader.proj_pre,
                first_reader.alpha_pre,
                first_reader.bias_pre,
                recipes[0] if recompute else None,
                *bank.values,
            )
            bank.values = list(block[qn:])
            return block[:qn], lse, recipes
        head = GroupHead(first_reader, replay=recompute and not retain_tail)
    if split and bank is not None:
        if packed and bank.pair_tail and cn >= 5:
            block = _TailValues.apply(w, head, *bank.values, *bank.tail_edges)
            end = len(q)
            if cn <= 6:
                bank.values = list(block[end : end + cn])
                end += cn
            bank.tail_edges = block[end:]
        else:
            block = _Values.apply(w, True, packed, head, *bank.values)
            bank.values = list(block[len(q) :])
        result = block[: len(q)]
        if head is not None:
            h = head.read(result[0], recipes[0] if recompute else None)
            result = (h, *result[1:])
        return result, lse, recipes
    values = _Values.apply(w, False, False, None, *sources)
    return values.unbind(0) if split else values, lse, recipes


# Temporal gradients and completed sources ----------------------------------------------------


@triton.jit
def _input_adjoint(
    G,
    W4,
    W8,
    W12,
    DX,
    Carry,
    FUSE: tl.constexpr,
    SG0,
    SG1,
    SG2,
    SG3,
    T: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    """Accumulate each causal branch separately in reverse autograd order."""
    row = tl.program_id(0) * BT + tl.arange(0, BT)
    batch = tl.program_id(1)
    col = tl.program_id(2) * BD + tl.arange(0, BD)
    valid = (row[:, None] < T) & (col[None, :] < D)
    banks = (W4, W8, W12)
    total = tl.full((BT, BD), 0.0, tl.float32)
    for j in tl.static_range(3):
        acc = tl.full((BT, BD), 0.0, tl.float32)
        for k in tl.static_range((3 - j) * 4):
            next_row = row + (3 - j) * 4 - 1 - k
            off = batch * SG0 + next_row[:, None] * SG1 + (3 - j) * SG2 + col[None, :] * SG3
            g = tl.load(G + off, valid & (next_row < T)[:, None], 0.0).to(tl.float32)
            w = tl.load(banks[2 - j] + col * (3 - j) * 4 + k, col < D, 0.0).to(tl.float32)
            acc += g * w[None, :]
        total = _bf(total + _bf(acc))
    idx = (batch * T + row[:, None]) * D + col[None, :]
    if FUSE:
        direct = tl.load(G + batch * SG0 + row[:, None] * SG1 + col[None, :] * SG3, valid, 0.0).to(
            tl.float32
        )
        if Carry is not None:
            direct = _bf(direct + tl.load(Carry + idx, valid, 0.0).to(tl.float32))
        total = direct + total
    tl.store(DX + idx, total, valid)


@triton.jit
def _pack_filter_grad(
    X,
    G,
    X4,
    X8,
    X12,
    DY,
    SG0,
    SG1,
    SG2,
    SG3,
    T: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    row = tl.program_id(0) * BT + tl.arange(0, BT)
    col = tl.program_id(1) * BD + tl.arange(0, BD)
    b = tl.program_id(2)
    mask = (row[:, None] < T) & (col[None, :] < D)
    x = tl.load(X + (b * T + row[:, None]) * D + col[None, :], mask, 0.0)
    targets = (X4, X8, X12)
    for i in tl.static_range(3):
        pad = 4 * i + 3
        prefix = (b * D + col[None, :]) * (T + pad)
        tl.store(targets[i] + prefix + row[:, None] + pad, x, mask)
        if tl.program_id(0) == 0:
            # The largest prefix is eleven time steps.
            tl.store(targets[i] + prefix + row[:, None], 0.0, (row[:, None] < pad) & (col[None, :] < D))
        y = tl.load(G + b * SG0 + row[:, None] * SG1 + (i + 1) * SG2 + col[None, :] * SG3, mask, 0.0)
        tl.store(DY + ((i * tl.num_programs(2) + b) * D + col[None, :]) * T + row[:, None], y, mask)


def _packed_grad(x, grad, weights):
    """Pad and transpose the three inputs and three output gradients in one launch."""
    b, t, d = x.shape
    inputs = [x.new_empty(b, d, t + k - 1) for k in (4, 8, 12)]
    dys = x.new_empty(3, b, d, t)
    _pack_filter_grad[(triton.cdiv(t, 64), triton.cdiv(d, 32), b)](
        x, grad, *inputs, dys, *grad.stride(), t, d, 64, 32, num_warps=4
    )
    return [
        torch.nn.grad.conv1d_weight(xp, w.shape, dy, groups=d)
        for xp, w, dy in zip(inputs, weights, dys.unbind(), strict=True)
    ]


@triton.jit
def _taps_grad(
    X, G, Out, SX, SG0, SG1, SG2, SG3, T: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, NK: tl.constexpr
):
    pid = tl.program_id(0)
    b = tl.program_id(2)
    tap = pid * NK
    stream = tl.where(tap < 4, 1, tl.where(tap < 12, 2, 3))
    lag = tl.where(tap < 4, 3, tl.where(tap < 12, 11, 23)) - tap
    col = tl.program_id(1) * BD + tl.arange(0, BD)
    row = tl.arange(0, 32)
    acc = ()
    for k in tl.static_range(NK):
        acc += (tl.full((32, BD), 0.0, tl.float32),)
    for i in range(T // 32):
        pos = i * 32 + row
        g = tl.load(G + b * SG0 + pos[:, None] * SG1 + stream * SG2 + col[None, :] * SG3).to(tl.float32)
        nxt = ()
        for k in tl.static_range(NK):
            r = pos - lag + k
            x = tl.load(X + (b * T + r[:, None]) * SX + col[None, :], (r >= 0)[:, None], 0.0).to(tl.float32)
            nxt += (acc[k] + g * x,)
        acc = nxt
    for k in tl.static_range(NK):
        tl.store(Out + ((b * 24 + tap + k) * D + col), _halves(acc[k], 5, BD))


@triton.jit
def _finish_taps(Parts, W4, W8, W12, B: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
    i = tl.program_id(0)
    col = tl.program_id(1) * BD + tl.arange(0, BD)
    b = tl.arange(0, 8)
    parts = tl.load(
        Parts + (b[:, None] * 24 + i) * D + col[None, :], (b < B)[:, None] & (col < D)[None, :], 0.0
    )
    # Retain the BF16 gradient boundary when storing into FP32 parameters.
    dw = _bf(_halves(parts, 3, BD))
    if i < 4:
        tl.store(W4 + col * 4 + i, dw, col < D)
    elif i < 12:
        tl.store(W8 + col * 8 + i - 4, dw, col < D)
    else:
        tl.store(W12 + col * 12 + i - 12, dw, col < D)


def _filter_grad(x, grad, weights):
    """Reduce 32 time lanes per image, then combine the eight warp totals."""
    b, t, d = x.shape
    if b > 8 or t % 32 or d % 32:
        return _packed_grad(x, grad, weights)
    bd, nk, nw = 32, 4, 4
    parts = x.new_empty((b, 24, d), dtype=torch.float32)
    dw = [torch.empty_like(w) for w in weights]
    _taps_grad[(24 // nk, d // bd, b)](
        x, grad, parts, x.stride(1), *grad.stride(), t, d, bd, nk, num_warps=nw
    )
    _finish_taps[(24, triton.cdiv(d, 128))](parts, *dw, b, d, 128, num_warps=4)
    return dw


@lru_cache(None)
def _boundary_kernel(device, add):
    return _compile(device, "BOUNDARY", "boundary_writer", {"ADD": int(add)})


_SCORE_SHARED = 8 * 4 * 1536 * 2


@lru_cache(None)
def _boundary_score_kernel(device, add, packed):
    flags = {"ADD": int(add), "SCORES": 1, "PACKED": int(packed)}
    op = _compile(device, "BOUNDARY", "boundary_score", flags)
    fn = op.kernel if isinstance(op, _Launch) else op
    _opt_in(fn.func, _SCORE_SHARED)
    return op


class _Boundary(torch.autograd.Function):
    """Produce the completed source and the same inverse RMS as _dot.

    The initial source has an independent direct edge back to the embedding.
    All later sources consume both inputs of the raw prefix addition.
    """

    @staticmethod
    def forward(ctx, direct, x, prev, segments, *weights):
        b, t, d = x.shape
        transposed = x.new_empty((24, d))
        vectors = x.new_empty((6, d // 2, 4, 2)) if segments else None
        rounded = _tap_weights(x, weights, transposed, vectors)
        y = x.new_empty((b, t, 4, d))
        r = x.new_empty((b, t, 4), dtype=torch.float32)
        ctx.initial = direct is not None
        previous = x if prev is None else prev
        args = [x, previous, vectors if segments else transposed, t, previous.stride(1), y, r]
        ready = None
        if segments:
            query, count = segments
            ready = r.new_empty((4, count, b, t))
            kernel = _boundary_score_kernel(x.device, not ctx.initial, count > 4)
            kernel(
                grid=(b * t // 8, 1, 1),
                block=(256, 1, 1),
                args=[*args, query, ready, count],
                shared_mem=_SCORE_SHARED,
            )
            # _SourceKey provides the query and source adjoints for both
            # schedules, independent of which kernel computed the scores.
            ctx.mark_non_differentiable(r, ready)
        else:
            _boundary_kernel(x.device, not ctx.initial)(
                grid=(b * t // 4, 1, 1), block=(192, 1, 1), args=args
            )
            ctx.mark_non_differentiable(r)
        ctx.save_for_backward(y[:, :, 0].detach(), transposed, *weights, *rounded)
        ctx.set_materialize_grads(False)
        return y, r, ready

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, _scale, _scores):
        x, transposed, *saved = ctx.saved_tensors
        if grad.is_contiguous() and grad.data_ptr() % 16 == 0:
            # At the embedding boundary the direct stream has its own
            # gradient edge. The kernel combines only the three filters.
            dx, dw = _writer_backward(x, grad, saved[:3], transposed, None, initial=ctx.initial)
        else:
            dx, dw = _expand_grad(x, grad, saved[:3], saved[3:], None, not ctx.initial)
        if ctx.initial:
            return grad[:, :, 0], dx, None, None, *dw
        return None, dx, dx, None, *dw


def completed_source(x, taps, previous=None):
    """Use only for the online bank with FP32 K4/K8/K12 writer weights."""
    return _completed_source(x, taps, previous, ())[:2]


def _completed_source(x, taps, previous, segments):
    if not all(
        w.dtype == torch.float32 and w.is_contiguous() and w.shape == (1536, 1, k)
        for w, k in zip(taps, (4, 8, 12), strict=True)
    ):
        y = temporal_ordered(
            x if previous is None else previous + x,
            taps,
            keep_output=True,
            return_carry=previous is not None,
        )
        if previous is not None:
            y = y[0]
        return y, _dot(y.detach(), mode=2), None
    if previous is not None and (
        previous.stride(-1) != 1
        or previous.stride(0) != x.size(1) * previous.stride(1)
        or previous.data_ptr() % 4
    ):
        previous = previous.contiguous()
        if previous.data_ptr() % 4:
            previous = previous.clone()
    raw = x.contiguous()
    if raw.data_ptr() % 4:
        raw = raw.clone()
    return _Boundary.apply(x if previous is None else None, raw, previous, segments, *taps)


class _Expand(torch.autograd.Function):
    @staticmethod
    def forward(ctx, direct, x, keep_output, *weights):
        transposed = None
        if (
            direct is None
            and len(weights) == 3
            and all(
                w.dtype == torch.float32 and w.shape == (1536, 1, k) and w.is_contiguous()
                for w, k in zip(weights, (4, 8, 12))
            )
        ):
            if _supported_shape(x):
                transposed = x.new_empty((24, 1536))
        rounded = _tap_weights(x, weights, transposed)
        y = temporal(x, rounded)
        # When the next reader already saves the four streams, the direct
        # branch provides a zero-copy view of the exact filter input.
        ctx.save_for_backward(y[:, :, 0].detach() if keep_output else x, transposed, *weights, *rounded)
        ctx.carry = direct is None
        ctx.set_materialize_grads(False)
        return (y, x.detach()) if ctx.carry else y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, carry=None):
        if grad is None:
            return None, carry, None, None, None, None
        x, transposed, *saved = ctx.saved_tensors
        if transposed is not None and grad.is_contiguous() and grad.data_ptr() % 16 == 0:
            dx, dw = _writer_backward(x, grad, saved[:3], transposed, carry)
        else:
            dx, dw = _expand_grad(x, grad, saved[:3], saved[3:], carry, ctx.carry)
        return None if ctx.carry else grad[:, :, 0], dx, None, *dw


def _expand_grad(x, grad, weights, rounded, carry, route):
    if carry is not None:
        carry = carry.contiguous()
    b, t, d = x.shape
    dx = torch.empty_like(x, memory_format=torch.contiguous_format)
    _input_adjoint[(triton.cdiv(t, 8), b, triton.cdiv(d, 64))](
        grad, *rounded, dx, carry, route, *grad.stride(), t, d, 8, 64, num_warps=2
    )
    # Keep the reference time-lane and batch reductions.
    dw = _filter_grad(x, grad, weights)
    return dx, dw


def temporal_ordered(raw, taps, *, keep_output=False, return_carry=False):
    """Expand the raw prefix and optionally route its next use through the writer.

    Use the returned carry for the next raw sum. Backward then has all three
    terms and can round (future + direct) before adding the convolution.
    Standalone callers retain separate autograd edges for the two branches.
    """
    if raw.dtype != torch.bfloat16 or not raw.is_cuda:
        raise ValueError("ordered temporal expansion requires CUDA BF16 input")
    b, t, d = raw.shape
    reuse = keep_output and b <= 8 and t % 32 == 0 and d % 32 == 0
    return _Expand.apply(
        None if return_carry else raw, raw.contiguous(), reuse, *(w.contiguous() for w in taps)
    )


# Live projections and cross-token reductions -------------------------------------------------


_LIVE_SHARED = 4 * (6144 + 8) * 2


@lru_cache(None)
def _kernel(device, rows, save, add=False, terminal=False):
    tile = 4
    flags = {
        "ROWS": tile,
        "SPLIT": _SPLIT[rows],
        "ROUND": int(rows != 2048),
        "SAVE": int(save),
        "ADD": int(add),
        "TERMINAL": int(terminal),
    }
    kernel = _compile(device, "ONLINE", "online_msar", flags)
    fn = kernel.kernel if isinstance(kernel, _Launch) else kernel
    _opt_in(fn.func, _LIVE_SHARED)
    return kernel, tile


@triton.jit
def _pack_online(W, Full, Packed, Taps, Transpose, Vectors):
    tile = tl.program_id(0)
    j = tl.arange(0, 512)
    if tile < 48:
        i = _packed_index(j)
        w = tl.load(W + tile * 512 + i).to(tl.bfloat16)
        # [K/16,gate,quad,half,pair] matches the four B columns consumed by each MMA.
        pos = (i // 64) * 64 + (i % 4) * 16 + ((i // 8) % 4) * 4 + ((i // 32) % 2) * 2 + ((i // 4) % 2)
        # Each forward vector holds two successive K tiles for one lane.
        fwd = (pos // 128) * 128 + ((pos // 4) % 16) * 8 + ((pos // 64) % 2) * 4 + pos % 4
        # Make the four register pairs of a backward MMA contiguous.
        bwd = (j // 256) * 256 + ((j // 2) % 32) * 8 + ((j // 64) % 4) * 2 + j % 2
        tl.store(Full + tile * 512 + fwd, w)
        tl.store(Packed + tile * 512 + bwd, w)
    elif Taps is not None:
        idx = (tile - 48) * 512 + j
        for s in tl.static_range(3):
            k = 4 * (s + 1)
            mask = idx < 1536 * k
            wt = tl.load(Taps[s] + idx, mask, 0.0).to(tl.bfloat16)
            tap = s * (s + 1) * 2 + idx % k
            col = idx // k
            tl.store(Transpose + tap * 1536 + col, wt, mask)
            if Vectors is not None:
                # Four adjacent coefficients for a pair of features.
                pos = ((tap // 4) * 768 + col // 2) * 8 + (tap % 4) * 2 + col % 2
                tl.store(Vectors + pos, wt, mask)


def _pack(w, taps, vectors=None):
    full = torch.empty_like(w, dtype=torch.bfloat16)
    packed = torch.empty_like(full)
    transposed = None if taps is None else full.new_empty((24, 1536))
    _pack_online[(48 if taps is None else 48 + 36,)](
        w, full, packed, taps, transposed, vectors, num_warps=2
    )
    return full, packed.view(torch.int32), transposed


@lru_cache(None)
def _backward_kernel(device, replay, terminal=False, contract=False, raw_prefix=False):
    return _compile(
        device,
        "ADJOINT",
        "online_adjoint",
        {
            "REPLAY": int(replay),
            "TERMINAL": int(terminal),
            "CONTRACT": int(contract),
            "RAW_PREFIX": int(raw_prefix),
        },
    )


@triton.jit
def _contract_tile(V, P, A, Y, M: tl.constexpr, k, stop, n, col, q, mask: tl.constexpr):
    # Reconstruct the two rounded products locally. Only P has a second reader.
    off = k[:, None] * 6144 + col[None, :]
    if mask:
        v = tl.load(V + off, (k < stop)[:, None], 0.0)
        p = tl.load(P + off, (k < stop)[:, None], 0.0)
        a0 = tl.load(A + k * 4 + n, k < stop, 0.0).to(tl.bfloat16)
        a1 = tl.load(A + 4 * M + k * 4 + n, k < stop, 0.0).to(tl.bfloat16)
        y = tl.load(Y + k[:, None] * 4 + q[None, :] % 4, (k < stop)[:, None], 0.0)
    else:
        v = tl.load(V + off, eviction_policy="evict_first")
        p = tl.load(P + off, eviction_policy="evict_last")
        a0 = tl.load(A + k * 4 + n).to(tl.bfloat16)
        a1 = tl.load(A + 4 * M + k * 4 + n).to(tl.bfloat16)
        y = tl.load(Y + k[:, None] * 4 + q[None, :] % 4)
    z = (v * a0[:, None] + p * a1[:, None]).to(tl.bfloat16)
    return z, y


@triton.jit
def _fused_weight_query(
    V,
    P,
    A,
    Y,
    R,
    DS,
    Dw,
    Dq,
    M: tl.constexpr,
    S: tl.constexpr,
    SPAN: tl.constexpr,
    BD: tl.constexpr,
    BK: tl.constexpr,
    U: tl.constexpr,
):
    # Adjacent programs cover the same channels. The two reductions need
    # different token orders, so assign separate CTAs to each split.
    pid = tl.program_id(0)
    j = pid % (8 + S)
    idx = pid // (8 + S)
    col = idx * BD + tl.arange(0, BD)
    n = idx // (1536 // BD)
    if j >= S:
        # Mirror the ordered eight-way reduction used by _live_dq_parts.
        lane = j - S
        a = tl.full((BD,), 0.0, tl.float32)
        for i in range(M // (8 * U)):
            for u in tl.static_range(U):
                if M == 4096:
                    row = (i * U + u) * 8 + lane
                else:
                    row = (i // (64 // U)) * 512 + lane * 64 + (i % (64 // U)) * U + u
                x = tl.load(P + row * 6144 + col, eviction_policy="evict_last").to(tl.float32)
                r = tl.load(R + row * 4 + n)
                ds = tl.load(DS + row * 4 + n)
                a = tl.fma(ds, x * r, a)
        tl.store(Dq + lane * 6144 + col, a)
    else:
        # MMA requires at least 16 output columns. Only four are distinct.
        q = tl.arange(0, 16)
        end = tl.minimum((j + 1) * SPAN, M)
        acc = tl.full((BD, 16), 0.0, tl.float32)
        start = j * SPAN
        # The reference GEMM handles the partial 32-token tile FIRST.
        # Moving these zeros to the end changes rounding of the partial sum.
        pad = (end - start) % 32
        if pad != 0:
            k = start + tl.arange(0, 32)
            z, y = _contract_tile(V, P, A, Y, M, k, start + pad, n, col, q, True)
            acc = tl.dot(tl.trans(z), y, acc)
        for i in range(start + pad, end, BK):
            k = i + tl.arange(0, BK)
            z, y = _contract_tile(V, P, A, Y, M, k, end, n, col, q, False)
            acc = tl.dot(tl.trans(z), y, acc)
        tl.store(Dw + j * 6144 * 4 + col[:, None] * 4 + q[None, :], acc, q[None, :] < 4)


@triton.jit
def _gate_parts(DA, DB, Parts, M: tl.constexpr, pid, BD: tl.constexpr):
    # Both reference sums start with 512 independent float4 accumulators.
    # Preserve the FP32 additions in token order before the two trees diverge.
    off = pid * BD + tl.arange(0, BD)
    x = tl.full((BD,), 0.0, tl.float32)
    y = tl.full((BD,), 0.0, tl.float32)
    for i in tl.static_range(M // 512):
        x += tl.load(DA + i * 2048 + off)
        y += tl.load(DB + i * 2048 + off)
    tl.store(Parts + off, x)
    tl.store(Parts + 2048 + off, y)


@triton.jit
def _finish_gate(Parts, GA, GB, pid):
    if pid == 0:
        # A flat sum adds the four columns in sequence, folds shared
        # memory from 256 down to 32, and ends with a shuffle-down tree.
        i = tl.arange(0, 512) * 4
        x = tl.load(Parts + i)
        for k in tl.static_range(1, 4):
            x += tl.load(Parts + i + k)
        t = _halves(tl.reshape(x, (16, 32)), 4, 32)
        for k in tl.static_range(5):
            left, right = tl.split(tl.reshape(t, (16 >> k, 2)))
            t = left + right
        tl.store(GA + tl.arange(0, 1), _bf(t))
    elif pid == 1:
        # A dim-0 sum folds four 128-row buffers before halving rows.
        i = tl.arange(0, 512)
        x = tl.load(Parts + 2048 + i)
        for k in tl.static_range(1, 4):
            x += tl.load(Parts + 2048 + i + k * 512)
        tl.store(GB + tl.arange(0, 4), _bf(_halves(tl.reshape(x, (128, 4)), 7, 4)))


@triton.jit
def _finish_writer(
    Parts, W4, W8, W12, Gate, GA, GB, Dw, Dq, W, Q, B: tl.constexpr, S: tl.constexpr, BD: tl.constexpr
):
    # The first 25 rows finish taps and gates. Eight more rows cover
    # 96 blocks of projection and query gradients, 64 channels each.
    i = tl.program_id(0)
    if i < 24:
        _finish_taps(Parts, W4, W8, W12, B, 1536, 128)
        return
    if i == 24:
        _finish_gate(Gate, GA, GB, tl.program_id(1))
        return
    pid = (i - 25) * 12 + tl.program_id(1)
    col = pid * BD + tl.arange(0, BD)
    y = tl.full((BD * 4,), 0.0, tl.float32)
    i = pid * BD * 4 + tl.arange(0, BD * 4)
    for j in tl.static_range(S):
        y += tl.load(Dw + j * 6144 * 4 + i).to(tl.float32)
    tl.store(W + i, _bf(y))
    a = tl.load(Dq + tl.arange(0, 8)[:, None] * 6144 + col[None, :])
    tl.store(Q + col, _halves(a, 3, BD))


# Live read and writer backward ---------------------------------------------------------------


def _adjoint(
    dy,
    v,
    p,
    q,
    w,
    a,
    r,
    attn,
    inv,
    raw,
    g,
    norm,
    packed,
    x,
    transposed,
    vectors,
    taps,
    carry,
    skip=None,
    cooperative=True,
):
    m = g.shape[0]
    replay = p is None
    joint = contract = None
    if replay and x.is_contiguous() and x.data_ptr() % 16 == 0 and v.data_ptr() % 16 == 0:
        contract = replay_contraction(v.device, m, x.size(1))
    raw_prefix = contract is not None
    if raw_prefix:
        # Neither kernel writes P. Use the original residual as the input
        # to both and avoid allocating a four-stream temporary.
        p = x
    else:
        if replay:
            p = torch.empty_like(v)
        if v.data_ptr() % 16 == 0 and p.data_ptr() % 16 == 0:
            if cooperative and not replay and skip is None and x.size(1) == 2048 and m >= 8192:
                joint = joint_contraction(v.device, m)
            contract = joint or contraction(v.device, m)
    dv, dp = torch.empty_like(v), torch.empty_like(v)
    dl, da = torch.empty_like(g), torch.empty_like(g)
    if contract is None:
        proj, ds = torch.empty_like(raw), torch.empty_like(attn)
    else:
        # A and dProj are grouped in pairs of tokens with eight rows of
        # left padding. Each query row also needs R and its score gradient.
        # The private suffix holds a row ticket and separate publication
        # and progress counters for each cooperative tile.
        size = 12 * (m + 8) + 16 * m
        extra = 2 * (2 * (m // 64) + 1) if joint else 0
        proj = v.new_empty(size + extra)
        ds = torch.empty_like(attn[0])
    args = [
        v,
        p,
        x,
        vectors if raw_prefix else transposed if replay else x,
        x.size(1),
        attn,
        g,
        dy.contiguous(),
        norm,
        raw,
        inv,
        a,
        packed,
        q,
        r,
        dl,
        da,
        proj,
        dv,
        dp,
        ds,
    ]
    if skip is not None:
        args.append(skip.contiguous())
    if joint is None:
        kernel = _backward_kernel(v.device, replay, skip is not None, contract is not None, raw_prefix)
        kernel(grid=(m, 1, 1), block=(128, 1, 1), args=args)
    parts = a.new_empty((2, 512, 4))
    dlse = ds if contract else ds[0]
    dq = torch.empty_like(q)
    gw, ga, gb = torch.empty_like(w), a.new_empty(1), a.new_empty(4)
    # cuBLAS splits K into eight-aligned ranges on this stack. At 4096
    # tokens the partials stay in FP32. All other supported sizes round
    # each partial to BF16 before the final ordered FP32 sum.
    splits = 11 if m > 8192 else 5
    span = 8 * triton.cdiv(m, 8 * splits)
    partw = v.new_empty((splits, 6144, 4), dtype=torch.float32 if m == 4096 else torch.bfloat16)
    partq = q.new_empty((8, 6144))
    writer = None
    if joint is not None:
        counts = proj[size:].view(torch.int32)
        joint(v, p, *args, partw, partq, parts, counts)
    elif contract is not None:
        operands = (v, p, proj, partw, partq)
        if raw_prefix:
            operands += (transposed,)
        operands += (da, dl, parts)
        if x.shape[0] >= 4 and m >= 8192:
            writer = _writer_partials(x, dp, taps, transposed, carry, (contract, operands))
        else:
            contract(*operands)
    else:
        _fused_weight_query[(96 * (splits + 8),)](
            v,
            p,
            attn,
            proj,
            r,
            ds[1],
            partw,
            partq,
            m,
            splits,
            span,
            64,
            16,
            16,
            num_warps=1,
            num_stages=2,
            enable_fp_fusion=False,
        )
        _history_gate_parts[(32,)](da, dl, parts, m, num_warps=2)
    if writer is None:
        writer = _writer_partials(x, dp, taps, transposed, carry)
    dx, dtaps, tap_parts = writer
    _finish_writer[(33, 12)](
        tap_parts,
        *dtaps,
        parts,
        ga,
        gb,
        partw,
        partq,
        gw,
        dq,
        x.shape[0],
        splits,
        64,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return dv, dlse, dx, dq, gw, ga, gb, dtaps


@lru_cache(None)
def _writer_kernel(device, channels, initial=False):
    return _compile(device, "WRITER", "writer_grad", {"BD": channels, "INITIAL": int(initial)})


def _writer_partials(x, dp, taps, transposed, carry, reduction=None, *, initial=False):
    """Consume the active streams once to produce dX and per-example tap sums."""
    b, t, d = x.shape
    # The asynchronous loads issue full 16-byte vectors. Preserve the
    # strided input view when its start already meets the alignment.
    if x.data_ptr() % 16:
        x = x.clone(memory_format=torch.contiguous_format)
    if carry is not None:
        carry = carry.contiguous()
        if carry.data_ptr() % 16:
            carry = carry.clone()
    dx = torch.empty_like(x, memory_format=torch.contiguous_format)
    parts = x.new_empty((b, 24, d), dtype=torch.float32)
    dw = tuple(torch.empty_like(w) for w in taps)
    window = None
    if (
        b >= 4
        and t in (1024, 2048)
        and d == 1536
        and x.stride(1) in (1536, 6144)
        and x.stride(0) == t * x.stride(1)
        and dp.is_contiguous()
        and dp.data_ptr() % 16 == 0
    ):
        window = writer_tiles(x.device, b, t, x.stride(1), overlap=reduction is not None, initial=initial)
    # Finish allocations and any alignment copies before issuing the pair.
    # Window gradients only depend on the preceding live adjoint. Both
    # reductions finish on this stream before their partials are consumed.
    if reduction is not None:
        fn, operands = reduction
        fn(*operands)
    if window is not None:
        window(
            x,
            dp,
            dx if carry is None else carry,
            transposed,
            dx,
            parts,
            t,
            int(carry is not None),
            overlap=reduction is not None,
        )
    else:
        args = [
            x,
            dp,
            transposed,
            dx if carry is None else carry,
            dx,
            parts,
            t,
            x.stride(1),
            int(carry is not None),
        ]
        # Narrow tiles leave enough independent blocks at small batch sizes.
        channels = 8 if b <= 2 else 16
        _writer_kernel(x.device, channels, initial)(
            grid=(d // channels, b, 1), block=(channels * 16, 1, 1), args=args
        )
    return dx, dw, parts


def _writer_backward(x, dp, taps, transposed, carry, *, initial=False):
    dx, dw, parts = _writer_partials(x, dp, taps, transposed, carry, initial=initial)
    _finish_taps[(24, 12)](parts, *dw, x.size(0), x.size(2), 128, num_warps=4)
    return dx, dw


# History-only read at the start of a block ---------------------------------------------------


@lru_cache(None)
def _history_kernel(device, rows, count=0, omit_head=False):
    # Match the projection reduction used by the same-size live reader.
    tile = 1 if rows == 16384 else 2
    flags = {"HISTORY": 1, "SPLIT": _SPLIT[rows], "ROUND": int(rows != 2048), "ROWS": tile}
    if count:
        tile = 1 if rows >= 8192 else 2
        flags.update(ROWS=tile, CS=count, OMIT_HEAD=int(omit_head))
    return _compile(device, "ONLINE", "history_msar", flags), tile


@lru_cache(None)
def _history_backward_kernel(device):
    return _compile(device, "ADJOINT", "history_adjoint", {"HISTORY": 1})


@triton.jit
def _history_gate_parts(DA, DB, Parts, M: tl.constexpr):
    _gate_parts(DA, DB, Parts, M, tl.program_id(0), 64)


@triton.jit
def _convert_history_params(DW, GW, Parts, GA, GB, S: tl.constexpr = 1):
    pid = tl.program_id(0)
    if pid >= 96:
        _finish_gate(Parts, GA, GB, pid - 96)
    else:
        col = pid * 256 + tl.arange(0, 256)
        if S == 1:
            tl.store(GW + col, tl.load(DW + col).to(tl.float32))
        else:
            total = tl.full((256,), 0.0, tl.float32)
            for i in tl.static_range(S):
                total += tl.load(DW + i * 6144 * 4 + col).to(tl.float32)
            tl.store(GW + col, _bf(total))


class GroupHead:
    """Pass the first projection from a grouped mix to its autograd edge.

    This object is private to a single group in one forward. The value
    read and projection still have independent gradient inputs and retain
    the ordinary backward order.
    """

    def __init__(self, reader, replay=False):
        self.reader = reader
        self.replay = replay
        self.prepared = None

    def mix(self, sources, weights):
        count = len(sources)
        if (
            not 2 <= count <= 8
            or len(weights) != (4 if count == 8 else 6)
            or any(s.data_ptr() % 16 for s in sources)
        ):
            return _paired_values(sources, weights).unbind(0)
        reader = self.reader
        out = weights.new_empty((len(weights) - int(self.replay), *sources[0].shape))
        self.prepared = _project_history(
            out, reader.proj_pre, reader.alpha_pre, reader.bias_pre, sources, weights, self.replay
        )
        values = out.unbind(0)
        # A zero-stride placeholder receives the first value gradient.
        # The private projection consumes no data from this edge.
        if self.replay:
            edge = sources[0].detach().view(-1)[:1].expand_as(sources[0])
            return (edge, *values)
        return values

    def read(self, v, history):
        if self.replay and self.prepared is not None and history is None:
            raise ValueError("the on-chip first read needs the backward recipe")
        prepared, self.prepared = self.prepared, None
        r = self.reader
        return _History.apply(v, r.proj_pre, r.alpha_pre, r.bias_pre, history, prepared)


def _project_history(v, w, a, b, sources=(), weights=None, omit_head=False):
    x = v[0] if sources else v
    rows = x.shape[0] * x.shape[1]
    full, packed, _ = _pack(w, None)
    raw = x.new_empty((rows, 4))
    inv = w.new_empty((rows, 1))
    g = w.new_empty((rows, 4))
    norm = w.new_empty((rows,))
    h = x.new_empty((*x.shape[:2], 1536))
    kernel, tile = _history_kernel(v.device, rows, len(sources), omit_head)
    inputs = [v]
    if sources:
        inputs = [*sources, *([sources[0]] * (8 - len(sources))), weights, v]
    kernel(
        grid=(rows // tile, 1, 1),
        block=(128 * tile, 1, 1),
        args=[*inputs, full, a, b, raw, inv, g, norm, h],
    )
    return inv, raw, g, norm, packed, h


class _History(torch.autograd.Function):
    """HPre with a completed-source input and no live prefix."""

    @staticmethod
    def forward(ctx, v, w, a, b, history, prepared):
        history = _history_inputs(ctx, history)
        if v.data_ptr() % 16:
            v = v.clone()
        if prepared is None:
            prepared = _project_history(v, w, a, b)
        inv, raw, g, norm, packed, h = prepared
        ctx.save_for_backward(
            v if history is None else None, w, a, inv, raw, g, norm, packed, *(history or ())
        )
        return h

    @staticmethod
    @once_differentiable
    def backward(ctx, dh):
        v, w, a, inv, raw, g, norm, packed, *history = ctx.saved_tensors
        if history:
            v = _restore_history(ctx, history[0], history[1:])
        value, *params = _history_grad(v, w, a, inv, raw, g, norm, packed, dh)
        return value, *params, None, None


@lru_cache(None)
def _history_values_kernel(device, count):
    return _compile(device, "ADJOINT", "history_values", {"HISTORY": 1, "CS": count})


def _history_grad(v, w, a, inv, raw, g, norm, packed, dh, group=None):
    m = g.size(0)
    dl, da, proj = torch.empty_like(g), torch.empty_like(g), torch.empty_like(raw)
    dh = dh.contiguous()
    if dh.data_ptr() % 8:
        dh = dh.clone()
    rebuild = v is None
    joint = group_contraction(raw.device, m) if rebuild else None
    if rebuild and joint is None:
        weights, sources, _ = group
        v = _paired_values(sources, weights[:1])[0]
        rebuild = False
    if rebuild:
        v = raw.new_empty((_GROUP_ROWS, 6144))
    args = [v, g, dh, norm, raw, inv, a, packed, dl, da, proj]
    parts = a.new_empty((2, 512, 4))
    splits, tile = 1, 128
    if group is None:
        value = torch.empty_like(v)
        if v.is_contiguous() and v.data_ptr() % 16 == 0:
            joint = history_contraction(v.device, m)
        if joint is None:
            _history_backward_kernel(v.device)(grid=(m, 1, 1), block=(128, 1, 1), args=[*args, value])
        else:
            args.append(value)
    else:
        weights, sources, incoming = group
        count = len(sources)
        dweights = torch.empty_like(weights)
        ds = tuple(torch.empty_like(s) for s in sources)
        if rebuild:
            tile = _GROUP_TILE
            args.extend((*sources, *incoming[5:], *incoming[:5], weights, dweights, *ds))
        else:

            def pad(seq):
                return (*seq, *([v] * (4 - count)))

            args.extend((*pad(sources), *pad(incoming[5:]), *incoming[:5], weights, dweights, *pad(ds)))
            _history_values_kernel(v.device, count)(grid=(m, 1, 1), block=(256, 1, 1), args=args)
        value = (dweights, ds)
    if joint is not None:
        # Match the live path's split-K order and rounding. One row ticket
        # separates the publication and consumption counters.
        splits = 11 if m > 8192 else 5
        dtype = torch.float32 if m == 4096 else torch.bfloat16
        dw = v.new_empty((splits, 6144, 4), dtype=dtype)
        counts = v.new_empty(2 * (m // tile) + 1, dtype=torch.int32)
        joint(v, *args, dw, parts, counts)
    else:
        _history_gate_parts[(32,)](da, dl, parts, m, num_warps=2)
        dw = v.view(m, 6144).T @ proj
    gw, ga, gb = torch.empty_like(w), a.new_empty(1), a.new_empty(4)
    _convert_history_params[(98,)](dw, gw, parts, ga, gb, splits, num_warps=2)
    return value, gw, ga, gb


class _HeadValues(torch.autograd.Function):
    """Fuse the first read's adjoint with the six-reader value reduction.

    The first output is already projected. Its four-stream gradient never
    needs a global allocation on the full backward path.
    """

    @staticmethod
    def forward(ctx, weights, w, a, b, history, *sources):
        ctx.set_materialize_grads(False)
        ctx.rebuild = (
            history is None
            and len(sources) == 2
            and all(s.data_ptr() % 16 == 0 and s.is_contiguous() for s in sources)
            and group_contraction(w.device, weights.size(2) * weights.size(3)) is not None
        )
        replay = history is not None or ctx.rebuild
        if history is not None:
            _history_inputs(ctx, history)
        weights = weights.contiguous()
        values = weights.new_empty((6 - int(replay), *sources[0].shape))
        inv, raw, g, norm, packed, h = _project_history(values, w, a, b, sources, weights, replay)
        ctx.save_for_backward(
            None if replay else values[0], w, a, inv, raw, g, norm, packed, weights, *sources
        )
        return h, *values[-5:].unbind(0), *(s.detach() for s in sources)

    @staticmethod
    @once_differentiable
    def backward(ctx, dh, *incoming):
        v, w, a, inv, raw, g, norm, packed, weights, *sources = ctx.saved_tensors
        params = (None, None, None)
        dv = None
        if dh is not None:
            complete = all(x is not None and x.is_contiguous() and x.data_ptr() % 4 == 0 for x in incoming)
            if ctx.rebuild:
                if not complete:
                    # Partial differentiation still needs the first HPre input.
                    v = _paired_values(sources, weights[:1])[0]
            elif v is None:
                v = _restore_history(ctx, weights, sources)
            if complete:
                group = (weights, sources, incoming)
                (dw, ds), *params = _history_grad(v, w, a, inv, raw, g, norm, packed, dh, group)
                return dw, *params, None, *ds
            dv, *params = _history_grad(v, w, a, inv, raw, g, norm, packed, dh)
        # Partial exits may omit the first reader or entire later groups.
        dw, ds = _values_backward(weights, sources, (dv, *incoming), True, True)
        return dw, *params, None, *ds


def history_read(reader, v, history):
    return _History.apply(v.contiguous(), reader.proj_pre, reader.alpha_pre, reader.bias_pre, history, None)


# Online four-stream merge --------------------------------------------------------------------


class _Online(torch.autograd.Function):
    """Route the raw carry through the writer to preserve ordered BF16 addition."""

    @staticmethod
    def forward(ctx, v, lse, x, q, w, a, b, history, previous, terminal, cooperative, *taps):
        batch, time, d = x.shape
        rows = batch * time
        history = _history_inputs(ctx, history)
        save = history is None
        ctx.add = previous is not None
        ctx.cooperative = cooperative
        kernel, tile = _kernel(x.device, rows, save, ctx.add, terminal)
        vectors = x.new_empty((6, 768, 4, 2))
        full, packed, transposed = _pack(w, taps, vectors)
        r = q.new_empty((batch, time, 4))
        attn = q.new_empty((2, batch, time, 4))
        raw = x.new_empty((rows, 4))
        inv = q.new_empty((rows, 1))
        g = q.new_empty((rows, 4))
        norm = q.new_empty((rows,))
        h = torch.empty_like(x)
        p = torch.empty_like(v) if save else None
        prev = x if previous is None else previous
        prefix = torch.empty_like(x) if ctx.add and not save else x
        args = [
            v,
            x,
            q,
            lse,
            r,
            attn,
            full,
            a,
            b,
            raw,
            inv,
            g,
            norm,
            h,
            prefix if p is None else p,
            vectors,
            time,
            *lse.stride(),
            prev,
            prev.stride(1),
        ]
        if terminal:
            skip = x.new_empty(x.shape, dtype=torch.float32)
            args.append(skip)
        kernel(grid=(rows // tile, 1, 1), block=(256, 1, 1), args=args, shared_mem=_LIVE_SHARED)
        keep = prefix if p is None else p[:, :, 0].detach()
        ctx.save_for_backward(
            v if history is None else None,
            p,
            q,
            w,
            a,
            r,
            attn,
            inv,
            raw,
            g,
            norm,
            packed,
            keep,
            transposed,
            vectors if history is not None else None,
            *taps,
            *(history or ()),
        )
        ctx.set_materialize_grads(False)
        carry = (keep if ctx.add else x).detach()
        return (h, carry, skip) if terminal else (h, carry)

    @staticmethod
    @once_differentiable
    def backward(ctx, dh, carry, skip=None):
        if dh is None and skip is None:
            return (
                None,
                None,
                carry,
                *([None] * 5),
                carry if ctx.add else None,
                None,
                None,
                None,
                None,
                None,
            )
        v, p, q, w, a, r, attn, inv, raw, g, norm, packed, x, transposed, vectors, *rest = ctx.saved_tensors
        taps, history = rest[:3], rest[3:]
        if history:
            v = _restore_history(ctx, history[0], history[1:])
        if dh is None:
            dh = torch.zeros_like(x, memory_format=torch.contiguous_format)
        dv, dlse, dx, dq, dw, da, db, dtaps = _adjoint(
            dh,
            v,
            p,
            q,
            w,
            a,
            r,
            attn,
            inv,
            raw,
            g,
            norm,
            packed,
            x,
            transposed,
            vectors,
            taps,
            carry,
            skip,
            ctx.cooperative,
        )
        return dv, dlse, dx, dq, dw, da, db, None, dx if ctx.add else None, None, None, *dtaps


def online_read(reader, v, lse, raw, taps, history, previous=None, *, terminal=False, cooperative=True):
    if previous is not None:
        if previous.shape != raw.shape or previous.device != raw.device or previous.dtype != raw.dtype:
            raise ValueError("incompatible writer prefix")
        if previous.stride(-1) != 1 or previous.stride(0) != raw.shape[1] * previous.stride(1):
            previous = previous.contiguous()
    return _Online.apply(
        v.contiguous(),
        lse,
        raw.contiguous(),
        reader.query,
        reader.proj_pre,
        reader.alpha_pre,
        reader.bias_pre,
        history,
        previous,
        terminal,
        cooperative,
        *taps,
    )

"""Shared low-overhead CUDA stream, Triton 3.3, and CuPy driver launch utilities.

Centralizes device-capability queries, compiled Triton launcher caching, and direct
CUDA driver kernel launches across `flash_residuals` operator families. Pure-CPU
safe at import time (Triton and CuPy are imported lazily only when invoked).
"""

from __future__ import annotations

import os
import struct
from array import array
from functools import lru_cache

import torch

from flash_residuals.utils.precision import HAS_TRITON

device_properties = lru_cache(maxsize=16)(torch.cuda.get_device_properties)


@lru_cache(maxsize=16)
def is_sm90(device: torch.device | int) -> bool:
    """Return True when `device` is an SM90 (`compute capability 9.0`) CUDA device."""
    return torch.version.cuda is not None and torch.cuda.get_device_capability(device) == (9, 0)


_get_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def current_raw_stream(device: torch.device | int) -> int:
    """Return the raw `cudaStream_t` pointer for `device`, including under CUDA Graph capture."""
    idx = device if isinstance(device, int) else device.index
    if _get_raw_stream is not None and idx is not None:
        return _get_raw_stream(idx)
    return torch.cuda.current_stream(device).cuda_stream


if HAS_TRITON:
    import triton

    _DIRECT_TRITON_LAUNCH = (
        triton.__version__.startswith("3.3.")
        and torch.version.cuda is not None
        and _get_raw_stream is not None
    )
else:
    triton = None
    _DIRECT_TRITON_LAUNCH = False

_triton_launchers: dict = {}
_SCALAR_TYPES = frozenset((bool, int, float, str))
_MAX_CACHED_LAUNCHERS = 256


def launch_triton(kernel, grid: tuple[int, ...], tensors: tuple, scalars: tuple = (), **options):
    """Launch a Triton kernel, caching compiled metadata keyed by scalar values and pointer alignment."""
    if (
        not _DIRECT_TRITON_LAUNCH
        or torch.compiler.is_compiling()
        or getattr(kernel, "pre_run_hooks", True)
        or triton.compiler.CompiledKernel.launch_enter_hook is not None
        or triton.compiler.CompiledKernel.launch_exit_hook is not None
        or os.environ.get("TRITON_DEBUG") == "1"
    ):
        return kernel[grid](*tensors, *scalars, **options)

    types = tuple(map(type, scalars))
    if not _SCALAR_TYPES.issuperset(types):
        return kernel[grid](*tensors, *scalars, **options)

    device = tensors[0].get_device()
    signature = []
    values = []
    for tensor in tensors:
        if tensor is None:
            signature.append(None)
            values.append(None)
        else:
            if not tensor.is_cuda or tensor.get_device() != device:
                return kernel[grid](*tensors, *scalars, **options)
            ptr = tensor.data_ptr()
            signature.append((tensor.dtype, ptr % 16))
            values.append(ptr)

    key = (kernel, device, grid, tuple(signature), scalars, types, tuple(options.items()))
    cached = _triton_launchers.get(key)
    if cached is None:
        compiled = kernel[grid](*tensors, *scalars, **options)
        if compiled is not None:
            if len(_triton_launchers) >= _MAX_CACHED_LAUNCHERS:
                _triton_launchers.clear()
            _triton_launchers[key] = (
                compiled.run,
                grid + (1,) * (3 - len(grid)),
                compiled.function,
                compiled.packed_metadata,
            )
    else:
        run, dims, fn, metadata = cached
        run(*dims, _get_raw_stream(device), fn, metadata, None, None, None, *values, *scalars)


def compiled_triton_runner(compiled, grid: tuple[int, int, int], device_index: int):
    """Bind compiled Triton launch metadata once for a fixed `(grid, device_index)` specialization."""
    runner = compiled[grid]
    if not (HAS_TRITON and triton.__version__.startswith("3.3.")):
        return runner
    cls = type(compiled)
    get_stream = triton.runtime.driver.active.get_current_stream
    run, function, metadata = compiled.run, compiled.function, compiled.packed_metadata

    def launch(*args):
        if cls.launch_enter_hook is not None or cls.launch_exit_hook is not None:
            return runner(*args)
        run(*grid, get_stream(device_index), function, metadata, None, None, None, *args)

    return launch


_driver_arg_pool: dict[str, tuple] = {}


def _make_driver_args(signature: str) -> tuple:
    """Build reusable 8-byte-aligned host parameter slots (`Q` = ptr, `f` = f32, `i` = i32)."""
    layout = struct.Struct("=" + "".join({"Q": "Q", "f": "f4x", "i": "i4x"}[t] for t in signature))
    values = array("Q", [0]) * len(signature)
    addr, count = values.buffer_info()
    offsets = array("Q", range(addr, addr + count * 8, 8))
    return layout.pack_into, values, offsets, offsets.buffer_info()[0]


def launch_cupy_typed(
    kernel,
    device: torch.device,
    grid: tuple[int, int],
    threads: int,
    signature: str,
    args: tuple,
    shared: int = 0,
) -> None:
    """Launch a compiled CuPy `RawKernel` directly on PyTorch's active CUDA stream."""
    import cupy

    fn = getattr(kernel, "kernel", None)
    driver = getattr(cupy.cuda, "driver", None)
    if hasattr(fn, "ptr") and hasattr(driver, "launchKernel"):
        buf = _driver_arg_pool.pop(signature, None)
        if buf is None:
            buf = _make_driver_args(signature)
        pack, values, offsets, ptr = buf
        pack(values, 0, *args)
        stream = current_raw_stream(device)
        driver.launchKernel(fn.ptr, grid[0], grid[1], 1, threads, 1, 1, shared, stream, ptr, 0)
        _driver_arg_pool[signature] = buf
    else:
        import numpy as np

        types = {"Q": np.uint64, "f": np.float32, "i": np.int32}
        typed = tuple(types[t](v) for t, v in zip(signature, args))
        stream = cupy.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream)
        kernel(grid, (threads,), typed, stream=stream, shared_mem=shared)


def launch_cupy_words(
    cp,
    kernel,
    blocks: int,
    threads: int,
    args: tuple,
    stream: int,
    shared: int = 0,
    *,
    grid_y: int = 1,
) -> None:
    """Launch a CuPy `RawKernel` whose arguments are pre-packed as 64-bit integer slots."""
    values = array("Q", args)
    base, count = values.buffer_info()
    params = array("Q", range(base, base + count * 8, 8))
    cp.cuda.driver.launchKernel(
        kernel.kernel.ptr, blocks, grid_y, 1, threads, 1, 1, shared, stream, params.buffer_info()[0], 0
    )

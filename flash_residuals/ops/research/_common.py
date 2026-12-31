"""Shared compiled Triton launch bindings for research residual operators.

Wraps `compiled_triton_runner` from `flash_residuals.ops.common._launch` into a
stateless-pointer `_HistoryLaunch` descriptor so shape/device specializations can
be cached across steps without retaining live tensor references or stale addresses.
"""

from __future__ import annotations

from functools import reduce
from operator import or_

import torch

from flash_residuals.ops.common._launch import compiled_triton_runner


class _HistoryLaunch:
    """Device-specific kernel configuration; resolves fresh tensor addresses on every launch."""

    def __init__(self, kernel, size: int, args: tuple, warps: int = 1, *, blocks: int = 1, **options):
        self.kernel = kernel
        self.grid = (size, blocks, 1)
        self.args = args
        self.warps = warps
        self.options = options
        self.runner = None

    def compile_and_launch(self, aligned: bool, *args) -> None:
        compiled = self.kernel[self.grid](*args, *self.args, num_warps=self.warps, **self.options)
        if aligned and compiled is not None:
            # Dual streams pass their first history as a tuple of tensors.
            first = args[0][0] if isinstance(args[0], tuple) else args[0]
            self.runner = compiled_triton_runner(compiled, self.grid, first.device.index)

    def launch_read(
        self,
        q: torch.Tensor,
        sources: tuple[torch.Tensor, ...],
        out: torch.Tensor,
        stats: torch.Tensor,
        eps: float,
    ) -> None:
        # Only the query and histories can be views. Both outputs are fresh.
        qptr = q.data_ptr()
        src = tuple(map(torch.Tensor.data_ptr, sources))
        aligned = (reduce(or_, src, qptr) & 15) == 0
        if aligned and self.runner is not None:
            self.runner(qptr, src, out.data_ptr(), stats.data_ptr(), eps, *self.args)
        else:
            self.compile_and_launch(aligned, q, sources, out, stats, eps)

    def launch_backward(
        self,
        q: torch.Tensor,
        sources: tuple[torch.Tensor, ...],
        stats: torch.Tensor,
        dy: torch.Tensor,
        partial: torch.Tensor,
        dx: torch.Tensor,
    ) -> None:
        # Saved-tensor hooks can replace any input. Resolve their current
        # addresses, including the upstream gradient, before launching.
        qp, sp, gp = q.data_ptr(), stats.data_ptr(), dy.data_ptr()
        src = tuple(map(torch.Tensor.data_ptr, sources))
        aligned = (reduce(or_, src, qp | sp | gp) & 15) == 0
        if aligned and self.runner is not None:
            self.runner(qp, src, sp, gp, partial.data_ptr(), dx.data_ptr(), *self.args)
        else:
            self.compile_and_launch(aligned, q, sources, stats, dy, partial, dx)

    def launch_sum(self, partial: torch.Tensor, out: torch.Tensor) -> None:
        # Both buffers are freshly allocated on the query device.
        if self.runner is None:
            self.compile_and_launch(True, partial, out)
        else:
            self.runner(partial.data_ptr(), out.data_ptr(), *self.args)


__all__ = ["_HistoryLaunch", "compiled_triton_runner"]

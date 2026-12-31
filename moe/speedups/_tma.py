"""Shared sm_90 TMA 2D descriptor and BF16x2 inline-PTX packing primitives for MoE speedups."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

try:
    from triton.tools.experimental_descriptor import create_2d_tma_descriptor as _tensor_map
except ImportError:
    _tensor_map = None


def _can_map_tiles(*tensors: torch.Tensor) -> bool:
    """TMA reads share a contiguous, 16-byte-aligned BF16 layout on sm_90."""
    return (
        _tensor_map is not None
        and hasattr(tl, "_experimental_descriptor_load")
        and torch.cuda.get_device_capability(tensors[0].device) == (9, 0)
        and all(
            t.device == tensors[0].device
            and t.dtype == torch.bfloat16
            and t.is_contiguous()
            and t.data_ptr() % 16 == 0
            for t in tensors
        )
    )


def _tile_map(t: torch.Tensor, rows: int, cols: int):
    """Create a 2D TMA descriptor by collapsing leading dimensions into rows."""
    width = t.size(-1)
    return _tensor_map(t.data_ptr(), t.numel() // width, width, rows, cols, t.element_size())


@triton.jit
def _projection_tile(G, W, row, col, K: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr, BK: tl.constexpr):
    acc = tl.zeros((BM, BD), tl.float32)
    for i in range(0, K, BK):
        g = tl._experimental_descriptor_load(G, [row, i], [BM, BK], tl.bfloat16)
        w = tl._experimental_descriptor_load(W, [i, col], [BK, BD], tl.bfloat16)
        acc = tl.dot(g, w, acc)
    return acc


@triton.jit
def _bf16x2(x):
    return tl.inline_asm_elementwise(
        "cvt.rn.bf16x2.f32 $0, $2, $1;",
        constraints="=r,f,f",
        args=[x],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=2,
    )


@triton.jit
def _add_bf16x2(total, proj):
    """Round `proj` to BF16 before adding to `total`, packing pairs for subsequent GEMMs."""
    return tl.inline_asm_elementwise(
        "{ .reg .b32 p; cvt.rn.bf16x2.f32 p, $3, $2; add.rn.bf16x2 $0, $1, p; }",
        constraints="=r,r,f,f",
        args=[total, proj],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=2,
    )

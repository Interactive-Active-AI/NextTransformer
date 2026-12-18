"""SimpleHC operators (reference PyTorch implementation; fused Triton kernels planned in Phase II)."""

from .naive import (
    simplehc_group_gates_ref,
    simplehc_group_read_base_ref,
    simplehc_group_sizes,
    simplehc_group_write_ref,
    simplehc_sublayer_input_ref,
)

simplehc_group_gates = simplehc_group_gates_ref
simplehc_group_read_base = simplehc_group_read_base_ref
simplehc_sublayer_input = simplehc_sublayer_input_ref
simplehc_group_write = simplehc_group_write_ref

__all__ = [
    "simplehc_group_gates",
    "simplehc_group_gates_ref",
    "simplehc_group_read_base",
    "simplehc_group_read_base_ref",
    "simplehc_group_sizes",
    "simplehc_group_write",
    "simplehc_group_write_ref",
    "simplehc_sublayer_input",
    "simplehc_sublayer_input_ref",
]

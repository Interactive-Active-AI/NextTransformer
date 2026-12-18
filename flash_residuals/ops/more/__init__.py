"""Multi-channel Residual Enrichment (MoRE) operators (reference PyTorch; fused kernels planned in Phase II)."""

from .naive import more_group_offsets_ref, more_group_read_ref, more_group_write_ref

more_group_offsets = more_group_offsets_ref
more_group_read = more_group_read_ref
more_group_write = more_group_write_ref

__all__ = [
    "more_group_offsets",
    "more_group_offsets_ref",
    "more_group_read",
    "more_group_read_ref",
    "more_group_write",
    "more_group_write_ref",
]

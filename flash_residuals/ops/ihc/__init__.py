"""Identity Hyper-Connections (iHC / Hy4) operators (reference PyTorch; fused kernels planned in Phase II)."""

from .naive import ihc_read_ref, ihc_write_ref

ihc_read = ihc_read_ref
ihc_write = ihc_write_ref

__all__ = [
    "ihc_read",
    "ihc_read_ref",
    "ihc_write",
    "ihc_write_ref",
]

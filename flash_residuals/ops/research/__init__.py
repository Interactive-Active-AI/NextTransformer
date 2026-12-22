"""Six research residual operators with reference implementations and shared-kernel reuse."""

from .dar import dual_attnres_read, dual_attnres_read_ref, dual_attnres_write
from .delta_attnres import can_use_delta_attnres_triton, delta_attnres, delta_attnres_ref
from .m3former import m3former_read, m3former_read_ref
from .mhar import mhar_read, mhar_read_ref
from .mhc_lite import mhc_lite_maps_ref, mhc_lite_step, permutation_matrices_4
from .tphc import tphc_sharded_step

__all__ = [
    "can_use_delta_attnres_triton",
    "delta_attnres",
    "delta_attnres_ref",
    "dual_attnres_read",
    "dual_attnres_read_ref",
    "dual_attnres_write",
    "m3former_read",
    "m3former_read_ref",
    "mhar_read",
    "mhar_read_ref",
    "mhc_lite_maps_ref",
    "mhc_lite_step",
    "permutation_matrices_4",
    "tphc_sharded_step",
]

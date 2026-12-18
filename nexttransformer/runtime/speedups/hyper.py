"""Compatibility shim; canonical HC/mHC Triton kernels live in `flash_residuals.ops.hc._hyper`."""
import sys

from flash_residuals.ops.hc import _hyper

sys.modules[__name__] = _hyper

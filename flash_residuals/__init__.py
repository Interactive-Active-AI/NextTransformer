"""Flash Residuals: efficient, memory-aware kernels and references for modern residual connections."""

from . import modules, ops, utils
from .modules import (
    AttentionResidualRead,
    GatedResidual,
    MultiQueryAttentionResidualRead,
    SinglePassMHC,
    ButterflyReadout,
    ButterflySublayer,
    DepthRead,
    HyperConnection,
    IdentityHyperConnection,
    ManifoldHyperConnection,
    MultiChannelResidualMapping,
    SimpleHCGroupGates,
    TemporalAugmentation,
)

__version__ = "0.1.0"

__all__ = [
    "AttentionResidualRead",
    "GatedResidual",
    "MultiQueryAttentionResidualRead",
    "SinglePassMHC",
    "ButterflyReadout",
    "ButterflySublayer",
    "DepthRead",
    "HyperConnection",
    "IdentityHyperConnection",
    "ManifoldHyperConnection",
    "MultiChannelResidualMapping",
    "SimpleHCGroupGates",
    "TemporalAugmentation",
    "__version__",
    "modules",
    "ops",
    "utils",
]

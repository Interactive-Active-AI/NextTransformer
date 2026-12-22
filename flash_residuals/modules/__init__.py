"""Standalone PyTorch residual-connection modules."""

from .attnres import AttentionResidualRead, MultiQueryAttentionResidualRead
from .butterfly_res import ButterflyReadout, ButterflySublayer
from .gated import GatedResidual
from .hc import HyperConnection
from .ihc import IdentityHyperConnection
from .mhc import ManifoldHyperConnection, SinglePassMHC
from .more import MultiChannelResidualMapping
from .msar import DepthRead, TemporalAugmentation
from .simplehc import SimpleHCGroupGates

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
]

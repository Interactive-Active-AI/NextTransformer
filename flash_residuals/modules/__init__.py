"""Standalone PyTorch residual-connection modules."""

from .attnres import AttentionResidualRead
from .butterfly_res import ButterflyReadout, ButterflySublayer
from .hc import HyperConnection
from .ihc import IdentityHyperConnection
from .mhc import ManifoldHyperConnection
from .more import MultiChannelResidualMapping
from .msar import DepthRead, TemporalAugmentation
from .simplehc import SimpleHCGroupGates

__all__ = [
    "AttentionResidualRead",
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

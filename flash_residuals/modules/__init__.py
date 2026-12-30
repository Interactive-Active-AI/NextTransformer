"""Standalone PyTorch residual-connection modules."""

from .attnres import AttentionResidualRead, MultiQueryAttentionResidualRead
from .butterfly_res import ButterflyReadout, ButterflySublayer
from .gated import GatedResidual
from .hc import HyperConnection
from .ihc import IdentityHyperConnection, apply_ihc_prenormed
from .mhc import ManifoldHyperConnection, SinglePassMHC
from .more import MultiChannelResidualMapping
from .msar import DepthRead, TemporalAugmentation
from .layerscale import LayerScale
from .research import (
    DeltaAttentionResidual,
    DualAttentionResidual,
    M3FormerResidual,
    MHCLite,
    MultiHeadAttentionResidual,
    TensorParallelHyperConnection,
)
from .rezero import ReZero
from .simplehc import SimpleHCGroupGates
from .xhc import XHyperConnection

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
    "apply_ihc_prenormed",
    "ManifoldHyperConnection",
    "MultiChannelResidualMapping",
    "SimpleHCGroupGates",
    "LayerScale",
    "DeltaAttentionResidual",
    "DualAttentionResidual",
    "M3FormerResidual",
    "MHCLite",
    "MultiHeadAttentionResidual",
    "ReZero",
    "TensorParallelHyperConnection",
    "TemporalAugmentation",
    "XHyperConnection",
]

"""Build registered Dense and MoE architectures locally, without downloading weights."""

from nexttransformer.library.config import (
    LibraryConfig,
    config_from_dict,
    create_config,
    list_models,
    reference_config,
    reference_tracks,
)
from nexttransformer.library.hub import hub_catalog

__all__ = [
    "LibraryConfig", "config_from_dict", "create_config", "create_model",
    "hub_catalog", "list_models", "reference_config", "reference_tracks",
]


def create_model(name: str | LibraryConfig, *, device="cpu", **kwargs):
    """Initialize a model from a qualified name or an already resolved configuration.

    Named models start at tiny size. Use device="meta" to inspect a full reference
    architecture without allocating its parameters. The native forward API is retained.
    """
    import torch

    if isinstance(name, LibraryConfig):
        if kwargs:
            raise TypeError("pass overrides to create_config, not to a resolved configuration")
        config = name
    else:
        config = create_config(name, **kwargs)

    # The native Dense builder sets the global seed. Restore the caller's RNG
    # after initialization without opening CUDA contexts in a CPU-only process.
    device = str(torch.device(device))
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    with torch.random.fork_rng(devices=devices):
        if config.name.startswith("dense/"):
            from nexttransformer.models import build_model
            model = build_model(config.model, device, seed=config.seed)
        else:
            from moe.model import build_model
            torch.manual_seed(config.seed)
            model = build_model(config.model, device)
    model.library_config = config
    return model

"""Resolve library presets without mutating either experiment registry."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

from moe import plugins, spec
from nexttransformer import __version__
from nexttransformer.models.config import LOOPED, ModelConfig, debug_config
from nexttransformer.models.registry import METHODS
from nexttransformer.protocol import spec as dense_spec

if TYPE_CHECKING:
    from moe.model import MoEConfig


def list_models(family: str | None = None, *, source: str = "local") -> list[str]:
    """List installed methods or explicitly query the latest published Hub catalog."""
    if family is not None and family not in ("dense", "moe"):
        raise ValueError("family must be 'dense' or 'moe'")
    if source == "hub":
        from nexttransformer.library.hub import hub_catalog

        return sorted(name for name in hub_catalog()["methods"]
                      if family is None or name.startswith(family + "/"))
    if source != "local":
        raise ValueError("source must be 'local' or 'hub'")
    registries = {"dense": METHODS, "moe": plugins.methods()}
    return [f"{kind}/{name}" for kind, names in registries.items()
            if family is None or family == kind for name in sorted(names)]


def _split(name):
    if name not in list_models():
        raise ValueError(f"unknown model {name!r}, use a qualified name from list_models()")
    return name.split("/")


def reference_tracks(name: str) -> tuple[str, ...]:
    """Return the MoE budgets with a checked-in configuration for this method."""
    kind, method = _split(name)
    if kind != "moe":
        raise ValueError("only MoE models use tracks")
    return tuple(t for t in spec.TRACKS if spec.config_path(method, t).is_file())


@dataclass(frozen=True)
class _WithoutVE(ModelConfig):
    # The native builder reads this before materialization and before plugins
    # add their own memory tables. A dataclass field also makes it part of both
    # asdict() and the inherited serialized() / fingerprint, unlike a property.
    value_embeddings: bool = field(default=False, init=False)


@dataclass(frozen=True)
class LibraryConfig:
    """Resolved initialization recipe. Keep the native config available as .model."""

    name: str
    size: str
    seed: int
    model: ModelConfig | MoEConfig

    def __post_init__(self):
        if type(self.seed) is not int or not -(2**63) <= self.seed < 2**64:
            raise ValueError("seed must be a valid integer torch seed")
        kind = "dense" if isinstance(self.model, ModelConfig) else "moe"
        if self.name != f"{kind}/{self.model.method}":
            raise ValueError("model name and configuration do not match")
        if (self.size, self.model.scale) not in {("tiny", "debug"), ("reference", "formal")}:
            raise ValueError("model size and configuration do not match")

    def to_dict(self) -> dict:
        """Include the exact resolved shape, plugin options, VE policy and seed."""
        return {
            "library": "nexttransformer",
            "version": __version__,
            "name": self.name,
            "size": self.size,
            "seed": self.seed,
            "model": self.model.serialized(),
        }

    @property
    def fingerprint(self) -> str:
        """Library identity, separate from any formal experiment's model hash."""
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()


def reference_config(name: str, *, track: str | None = None, seed: int = 42) -> LibraryConfig:
    """Read a validated reference architecture. This never loads model weights."""
    kind, method = _split(name)
    if kind == "dense":
        if track is not None:
            raise ValueError("only MoE models use tracks")
        # The wheel places configs/ under library/ to avoid a top-level data directory.
        here = Path(__file__).resolve().parent
        root = here if (here / "configs").is_dir() else dense_spec.REPO
        path = dense_spec.config_path(method, root)
        if not path.is_file():
            raise ValueError(f"no reference configuration for {name}")
        model = dense_spec.load_config(path)
    else:
        tracks = reference_tracks(name)
        if track not in tracks:
            raise ValueError(f"choose a track for {name} from {tracks}")
        model, _ = spec.load_config(spec.config_path(method, track))
        if model.track != track:
            raise ValueError("reference track mismatch")
    if model.method != method:
        raise ValueError("reference method mismatch")
    return LibraryConfig(name, "reference", seed, model)


def _customize(model, overrides):
    if not overrides:
        return model
    allowed = {f.name for f in fields(model) if f.init} - {"scale", "method", "track"}
    unknown = overrides.keys() - allowed
    if unknown:
        raise ValueError(f"unknown or reserved fields: {sorted(unknown)}")
    if "options" in overrides:
        if not isinstance(overrides["options"], Mapping):
            raise ValueError("options must be a mapping of plugin parameters")
        options = dict(model.options)
        extra = overrides["options"].keys() - options.keys()
        if extra:
            raise ValueError(f"unknown plugin options: {sorted(extra)}")
        overrides["options"] = {**options, **overrides["options"]}
    for key in ("width", "layers", "heads", "kv_heads", "sequence_len", "vocab_size"):
        if key in overrides and (type(overrides[key]) is not int or overrides[key] <= 0):
            raise ValueError(f"{key} must be a positive integer")
    if isinstance(model, ModelConfig) and "width" in overrides:
        overrides.setdefault("mlp_width", 4 * overrides["width"])
    return replace(model, **overrides)


def create_config(name: str, *, size: str = "tiny", seed: int = 42,
                  value_embeddings: bool | str | None = None, track: str | None = None,
                  **overrides) -> LibraryConfig:
    """Create a tiny or customized recipe, or select an exact reference with size="reference".

    Dense models omit standard VE by default. Pass value_embeddings="native"
    to use each method's original policy. MoE has no such option.
    """
    if size == "reference":
        if overrides or value_embeddings is not None:
            raise ValueError("reference configurations cannot be overridden")
        return reference_config(name, track=track, seed=seed)
    if size != "tiny":
        raise ValueError("size must be 'tiny' or 'reference'")
    kind, method = _split(name)
    if kind == "dense":
        if track is not None:
            raise ValueError("only MoE models use tracks")
        model = debug_config(method)
        if method in LOOPED and "layers" in overrides:
            raise ValueError("use pre_layers, core_layers and post_layers for looped models")
        model = _customize(model, overrides)
        if value_embeddings is None or value_embeddings is False:
            model = _WithoutVE(**vars(model))
        elif value_embeddings is not True and value_embeddings != "native":
            raise ValueError("value_embeddings must be False, True or 'native'")
    else:
        if value_embeddings is not None:
            raise ValueError("value_embeddings only applies to Dense models")
        if track is not None:
            raise ValueError("select a MoE track with reference_config")
        model = plugins.config_for(method, "d768-240tpp", debug=True)
        # Preserve the logical depth used by the repository's looped MoE tests.
        if method in ("looped_moe", "loopmoe_full", "mor"):
            model = replace(model, layers=8)
        model = _customize(model, overrides)
        check = plugins.hooks_for(method).check
        if check and overrides:
            check(model)
    return LibraryConfig(name, size, seed, model)


def config_from_dict(data: dict) -> LibraryConfig:
    """Restore a library recipe, refusing silently changed presets or derived layouts."""
    if data.get("library") != "nexttransformer" or data.get("version") != __version__:
        raise ValueError("expected a NextTransformer library recipe for this package version")
    name, size, seed = data["name"], data["size"], data["seed"]
    raw = dict(data["model"])
    if size == "reference":
        config = reference_config(name, track=raw.get("track"), seed=seed)
    else:
        for key in ("method", "scale", "track", "layer_mixers"):
            raw.pop(key, None)
        if name.startswith("dense/"):
            raw.setdefault("value_embeddings", "native")
            if data["model"]["method"] in LOOPED:
                raw.pop("layers", None)
        config = create_config(name, size=size, seed=seed, **raw)
    if config.to_dict() != data:
        raise ValueError("library configuration differs from its resolved version or architecture")
    return config

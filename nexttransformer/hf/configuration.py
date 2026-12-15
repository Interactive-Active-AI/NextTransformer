"""A Transformers config keeps the complete, versioned NextTransformer recipe."""

from transformers import PreTrainedConfig

from nexttransformer import library as nt


class NextTransformerConfig(PreTrainedConfig):
    """Use from_method for custom shapes, native VE or a reference track."""

    model_type = "nexttransformer"
    method: str | None = None
    recipe: dict | None = None
    use_cache: bool = False
    tie_word_embeddings: bool = False
    pad_token_id: int | None = None

    def __post_init__(self, **kwargs):
        if self.recipe is None:
            resolved = nt.create_config(self.method if self.method is not None else "dense/dense_full")
            self.recipe = resolved.to_dict()
        else:
            resolved = nt.config_from_dict(self.recipe)
        if self.method is not None and self.method != resolved.name:
            raise ValueError("method must agree with the saved recipe")
        self.method = resolved.name
        reserved = set(resolved.model.__dataclass_fields__) | {"value_embeddings", "size", "seed", "track"}
        unknown = (reserved - {"vocab_size"}) & kwargs.keys()
        if unknown:
            raise ValueError(f"pass native options to from_method instead: {sorted(unknown)}")
        super().__post_init__(**kwargs)
        for key, value in self._dimensions(resolved.model).items():
            if getattr(self, key, value) != value:
                raise ValueError(f"{key} conflicts with the recipe. Use from_method to customize it.")
            setattr(self, key, value)

    @staticmethod
    def _dimensions(model):
        return {
            "vocab_size": model.vocab_size,
            "hidden_size": model.width,
            "num_hidden_layers": getattr(model, "n_layer", model.layers),
            "num_attention_heads": model.heads,
            "max_position_embeddings": model.sequence_len,
        }

    @classmethod
    def from_method(cls, name: str, **options):
        """Resolve the same arguments as nexttransformer.library.create_config."""
        return cls(recipe=nt.create_config(name, **options).to_dict())

    def to_library_config(self) -> nt.LibraryConfig:
        """Validate again at construction so edits to HF fields cannot silently change a preset."""
        resolved = nt.config_from_dict(self.recipe)
        if self.method != resolved.name or any(
            getattr(self, key) != value for key, value in self._dimensions(resolved.model).items()
        ):
            raise ValueError("method or model dimensions differ from the saved recipe")
        if self.use_cache or self.tie_word_embeddings or self.is_encoder_decoder:
            raise ValueError("NextTransformer requires untied decoder weights and use_cache=False")
        return resolved

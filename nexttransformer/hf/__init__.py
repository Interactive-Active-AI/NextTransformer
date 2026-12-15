"""Opt in to local AutoClass mappings by importing nexttransformer.hf."""

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from .configuration import NextTransformerConfig
from .modeling import NextTransformerForCausalLM, NextTransformerModel
from .training import NextTransformerCallback

AutoConfig.register(NextTransformerConfig.model_type, NextTransformerConfig)
AutoModel.register(NextTransformerConfig, NextTransformerModel)
AutoModelForCausalLM.register(NextTransformerConfig, NextTransformerForCausalLM)

__all__ = [
    "NextTransformerCallback",
    "NextTransformerConfig",
    "NextTransformerForCausalLM",
    "NextTransformerModel",
]

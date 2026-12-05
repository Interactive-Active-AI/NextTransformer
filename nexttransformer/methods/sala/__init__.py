"""SALA (Sparse Attention and Linear Attention, MiniCPM-SALA, arXiv:2602.11761).

SALA interleaves the two plugins above in the paper's 1:3 ratio: three Lightning Attention layers
for every one InfLLM-v2 sparse layer. It is composed from the two plugins through the repository's
plugin mechanism (the ``mixer`` hook dispatches per layer), not by copying their code.

Following the MiniCPM-SALA report, the hybrid also applies the report's HyPE and output-gate choices:

- QK normalization is used on every layer (both plugins normalize their Q/K).
- HyPE (Hybrid Positional Encoding): RoPE stays on the linear-attention layers; it is removed from
  the sparse-attention layers (``use_rope=False``) so the sparse KV cache is position-free.
- An output gate follows every attention block: Lightning Attention already carries its SiLU output
  gate; the sparse layers add one (``output_gate=True``).

The sparse layer sits at the last position of each repeating unit of four (0-based layers 3, 7, 11,
...), so the final layer is sparse; the first layer is linear. The paper's HALO layer selection keeps
the first and last layers unconverted; this registered repeating unit reproduces the 3:1 ratio and the
final-sparse property, an adaptation noted in the source notes.
"""
from nexttransformer.methods.lightning import LightningMixer, check as lightning_check
from nexttransformer.methods.infllm_v2 import InfLLMV2Mixer, check as infllm_check


def sala_sparse_layer(layer):
    """One sparse (InfLLM-v2) layer per repeating unit of four, at the last position of the unit."""
    return layer % 4 == 3


def mixer(config, layer):
    if sala_sparse_layer(layer):
        return InfLLMV2Mixer(config, layer, use_rope=False, output_gate=True)
    return LightningMixer(config, layer)


def check(config):
    if config.layers % 4:
        raise ValueError("sala needs a layer count that is a multiple of 4 (three lightning, one sparse)")
    lightning_check(config)
    infllm_check(config)

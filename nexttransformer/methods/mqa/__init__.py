"""Native attention with fewer key/value heads and no value embeddings (`gqa` and `mqa`).

GQA (arXiv 2305.13245) gives each key/value head to a group of query heads; MQA (arXiv 1911.02150) gives its
single key/value head to every query head. The shell's attention already takes fewer key/value heads: RoPE and the
QK RMSNorm with gain 1.2 act once on each shared key, and the fused attention kernel broadcasts each key/value
head over its group of query heads, so the shared projections receive the sum of their group's query-head
gradients. Nothing else changes: `c_q` keeps one head per query head and `c_proj` maps every query head back to
the residual stream.

The model drops the shell's value embeddings, as the code that trained the published runs did, because their
width follows the key/value heads. The two methods share this package unchanged and differ only in `kv_heads`.
"""
from types import SimpleNamespace

from torch import nn

from nexttransformer.models.backbone import CausalSelfAttention
from nexttransformer.models.lm import ReferenceLM


class GroupedAttention(CausalSelfAttention):
    """The native attention with `kv_heads` key/value heads, one per equal group of query heads."""

    def __init__(self, config, layer_idx):
        dims = SimpleNamespace(n_embd=config.width, n_head=config.heads, n_kv_head=config.option("kv_heads"),
                               n_layer=config.n_layer)
        super().__init__(dims, layer_idx)
        self.ve_gate = None  # this family has no value embeddings

    def forward(self, x, ve, cos_sin, window_size, kv_cache):
        if ve is not None:
            raise ValueError("MQA and GQA have no Value Embedding interface")
        return super().forward(x, None, cos_sin, window_size, kv_cache)


def _drawn_by_init_weights():
    """Stands in for nn.Embedding.reset_parameters; init_weights draws the token embedding."""


class GroupedAttentionLM(ReferenceLM):
    """The shell without value embeddings, whose width would follow the shared key/value heads."""

    def __init__(self, config):
        super().__init__(config)
        self.value_embeds = nn.ModuleDict()
        # Without a reset here, the initial weights draw the same random numbers as the code that trained the runs.
        self.transformer.wte.reset_parameters = _drawn_by_init_weights


model = GroupedAttentionLM


def mixer(config, layer):
    return GroupedAttention(config, layer)


def check(config):
    kv_heads = config.option("kv_heads")
    if not isinstance(kv_heads, int) or isinstance(kv_heads, bool):
        raise ValueError("the number of key/value heads must be an integer")
    if kv_heads <= 0 or config.heads % kv_heads:
        raise ValueError("key/value heads must be positive and must divide the query heads")
    if config.method == "mqa" and kv_heads != 1:
        raise ValueError("MQA has exactly one key/value head")
    if config.method == "gqa" and kv_heads >= config.heads:
        raise ValueError("GQA has fewer key/value heads than query heads")
    if config.window_pattern != "L":
        raise ValueError("MQA and GQA use full causal attention in every layer (window_pattern L)")

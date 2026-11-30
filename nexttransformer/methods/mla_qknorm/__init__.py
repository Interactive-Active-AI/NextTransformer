"""Multi-head latent attention with per-head QK normalization (`mla_qknorm` and `mla_nope_qknorm`).

The attention is DeepSeek-V2's MLA (arXiv 2405.04434v5 §2.1.2-2.1.3) as built in `nexttransformer/models/others.py`:
queries and keys/values pass through low-rank latents, and training reconstructs every head's key and value
explicitly. `mla_qknorm` keeps DeepSeek-V2's decoupled RoPE, a rotary query part per head and one rotary key shared
by all heads. `mla_nope_qknorm` has no rotary part, so positions enter only through the causal mask.

After RoPE, the shell's per-head QK RMSNorm and its 1.2 gain act on every reconstructed query and key. This bounds
each attention logit by 1.44 * sqrt(nope + rope), as in the shell's own attention. Without it, the first formal
attempts of both MLA variants grew their attention logits under Muon and diverged. DeepSeek-V2 has no such norm, and
the norm stops the key up-projection from being absorbed into the query; value absorption and the latent are unchanged.

The model drops the shell's value embeddings, because MLA has no value-embedding interface. When there is a rotary
part, the model computes its RoPE tables for the rotary dimension rather than the head dimension. The two methods
share this package unchanged and differ only in their options.
"""
from types import SimpleNamespace

import torch
from torch import nn

from nanochat.flash_attention import flash_attn
from nexttransformer.models.backbone import apply_rotary_emb, norm
from nexttransformer.models.lm import ReferenceLM
from nexttransformer.models.others import MLAAttention

DIMENSIONS = ("q_rank", "kv_rank", "qk_nope_dim", "qk_rope_dim", "v_head_dim")


class QKNormMLA(MLAAttention):
    """`MLAAttention` whose reconstructed queries and keys pass the shell's QK RMSNorm with gain 1.2."""

    def __init__(self, config, layer_idx):
        dims = SimpleNamespace(width=config.width, heads=config.heads,
                               **{name: config.option(name) for name in DIMENSIONS})
        super().__init__(dims, layer_idx)

    def forward(self, x, ve, cos_sin, window_size, kv_cache):
        if ve is not None:
            raise ValueError("MLA has no Value Embedding interface")
        if kv_cache is not None:
            raise NotImplementedError("the latent KV cache is not part of the training reference")
        b, t, _ = x.shape
        h = self.heads
        q = self.q_up(norm(self.c_q(x))).view(b, t, h, self.nope + self.rope)
        compressed = self.c_k(x)
        latent = compressed[..., :self.kv_rank]
        k_nope, v = self.c_v(norm(latent)).view(b, t, h, self.nope + self.v_dim).split((self.nope, self.v_dim), -1)
        if self.rope:
            cos, sin = cos_sin
            q = torch.cat((q[..., :self.nope], apply_rotary_emb(q[..., self.nope:], cos, sin)), -1)
            k_rope = apply_rotary_emb(compressed[..., self.kv_rank:].view(b, t, 1, self.rope), cos, sin)
            k = torch.cat((k_nope, k_rope.expand(b, t, h, self.rope)), -1)
        else:
            k = k_nope
        q, k = norm(q) * 1.2, norm(k) * 1.2
        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)
        return self.c_proj(y.contiguous().view(b, t, h * self.v_dim))


def _drawn_by_init_weights():
    """Stands in for nn.Embedding.reset_parameters; init_weights draws the token embedding."""


class LatentAttentionLM(ReferenceLM):
    """The shell without value embeddings, with RoPE tables of the MLA rotary dimension."""

    def __init__(self, config):
        super().__init__(config)
        self.value_embeds = nn.ModuleDict()
        # Without a reset here, the initial weights draw the same random numbers as the code that trained the runs.
        self.transformer.wte.reset_parameters = _drawn_by_init_weights

    @torch.no_grad()
    def init_weights(self):
        super().init_weights()
        rope = self.config.option("qk_rope_dim")
        if rope:
            self.cos, self.sin = self._precompute_rotary_embeddings(self.rotary_seq_len, rope)


model = LatentAttentionLM


def mixer(config, layer):
    return QKNormMLA(config, layer)


def check(config):
    dims = {name: config.option(name) for name in DIMENSIONS}
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in dims.values()):
        raise ValueError("MLA ranks and head dimensions must be integers")
    if min(dims["q_rank"], dims["kv_rank"], dims["qk_nope_dim"], dims["v_head_dim"]) <= 0:
        raise ValueError("MLA ranks and head dimensions must be positive")
    if dims["qk_rope_dim"] < 0 or dims["qk_rope_dim"] % 2:
        raise ValueError("the MLA RoPE dimension must be even and nonnegative")
    if (config.method == "mla_nope_qknorm") != (dims["qk_rope_dim"] == 0):
        raise ValueError("MLA has decoupled RoPE dimensions; MLA-NoPE has none")
    if config.window_pattern != "L":
        raise ValueError("MLA uses full causal attention in every layer (window_pattern L)")

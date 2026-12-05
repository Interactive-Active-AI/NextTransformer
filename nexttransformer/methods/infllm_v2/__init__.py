"""InfLLM-v2 (arXiv:2509.24663) in the shared Dense shell.

InfLLM-v2 reuses the dense attention parameters (``c_q``, ``c_k``, ``c_v``, ``c_proj`` and the value
embedding gate) with no added weights, so short inputs can stay dense and long inputs switch to the
sparse block selection. The sparse attention restricts each query token to init + local + top-k
blocks (Eq. 2-3) chosen from a parameter-free compression of the keys (Eq. 4-7).

Mapping onto the shell (mixer signature ``(x, ve, cos_sin, window, kv_cache)``):

- ``c_q``, ``c_k``, ``c_v``, ``c_proj`` stay the shell's linear layers; Q, K, V are projected, RoPE'd
  and QK-normalized with the shell's gain 1.2, exactly as the Dense baseline does, so that when the
  selection covers the whole context the sparse attention equals the shell's dense attention.
- The paper's shared-KV design maps onto the shell's MHA (the paper uses GQA with group size 16; the
  shell is MHA, so each head selects its own blocks, group size 1).
- Value embeddings enter V through the shell's gated VE path, an explicit native adaptation.

The selection hyperparameters are the paper's block size ``B = 64`` with the block budget scaled to
the repository's 2,048-token context: the paper's ``|I| = 96`` blocks (``n_init = 1``, ``n_local = 32``,
``n_topk = 63``) is tuned for 32k contexts and would cover the whole 2,048-token context, so the
registered configuration uses a smaller budget (``n_init = 1``, ``n_local = 4``, ``n_topk = 4``).
This is a context-length adaptation, not a change to the selection mechanism.

The compression is a single-stage non-overlapping mean-pool (``window == stride == block_size``)
instead of the paper's three-stage coarse-to-fine ``l_C1 = B/2``, ``s_C1 = B/4`` compression followed
by a ``5 x 4`` max-pool; the block-selection structure is unchanged. See the source notes.
"""
import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.models.backbone import Linear, apply_rotary_emb, has_ve, norm
from nexttransformer.methods.infllm_v2.reference import infllm_v2_attention


class InfLLMV2Mixer(nn.Module):
    """Dense-sparse switchable attention mixer; the sparse path reuses the dense projections."""

    def __init__(self, config, layer, use_rope=True, output_gate=False):
        super().__init__()
        self.config = config
        self.layer_idx = layer
        d, h = config.width, config.heads
        self.c_q = Linear(d, d, bias=False)
        self.c_k = Linear(d, d, bias=False)
        self.c_v = Linear(d, d, bias=False)
        self.c_proj = Linear(d, d, bias=False)
        self.ve_gate = Linear(12, h, bias=False) if has_ve(layer, config.n_layer) else None
        self.use_rope = use_rope
        # The SALA hybrid adds an output gate; the standalone InfLLM-v2 method does not.
        self.output_gate = Linear(d, d, bias=False) if output_gate else None
        self.block_size = config.option("block_size")
        self.n_init = config.option("n_init")
        self.n_local = config.option("n_local")
        self.n_topk = config.option("n_topk")
        self.scale = config.head_dim ** -0.5
        self.last_aux = None
        self.last_stats = {}

    def forward(self, x, ve, cos_sin, window_size, kv_cache):
        if kv_cache is not None:
            raise NotImplementedError("infllm-v2 reference uses full-sequence train/eval, not a native KV cache")
        c = self.config
        b, t, d = x.shape
        q = self.c_q(x).view(b, t, c.heads, c.head_dim)
        k = self.c_k(x).view(b, t, c.heads, c.head_dim)
        v = self.c_v(x).view(b, t, c.heads, c.head_dim)
        if ve is not None:
            gate = 3 * torch.sigmoid(self.ve_gate(x[..., :12]))
            v = v + gate.unsqueeze(-1) * ve.view_as(v)
        if self.use_rope:
            cos, sin = cos_sin
            q = apply_rotary_emb(q, cos, sin)
            k = apply_rotary_emb(k, cos, sin)
        q = norm(q) * 1.2
        k = norm(k) * 1.2
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))            # [B, H, T, D]
        y = infllm_v2_attention(q, k, v, self.block_size, self.n_init, self.n_local, self.n_topk, self.scale)
        y = y.transpose(1, 2).reshape(b, t, d)                      # [B, T, D]
        if self.output_gate is not None:
            y = y * F.silu(self.output_gate(x))
        self.last_aux = x.new_zeros(())
        self.last_stats = {"sequence_length": t, "block_size": self.block_size}
        return self.c_proj(y)


def mixer(config, layer):
    return InfLLMV2Mixer(config, layer)


def check(config):
    for name in ("block_size", "n_init", "n_local", "n_topk"):
        value = config.option(name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if config.option("n_init") > 0 and config.option("block_size") < 1:
        raise ValueError("block_size must be at least 1")

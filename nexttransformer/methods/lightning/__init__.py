"""Lightning Attention (MiniMax-01, arXiv:2501.08313) in the shared Dense shell.

The paper's softmax-free linear attention, divided exactly as the paper divides it: a within-block
left product and a between-block right product over a running ``KV`` state (Algorithm 1). The
attention is the TransNormer NormAttention ``O = Norm((Q K^T) V)`` linearized to ``O = Norm(Q (K^T V))``:
Q and K are RMS-normalized per head and Q is scaled by ``1/sqrt(head_dim)``, and the paper's
"SiLU activation and gating" is the SiLU output gate applied to the readout.

Mapping onto the shell (mixer signature ``(x, ve, cos_sin, window, kv_cache)``):

- ``c_q``, ``c_k``, ``c_v``, ``c_proj`` stay the shell's linear layers; they project the input to Q,
  K, V and the readout back to the residual stream (zero-initialized ``c_proj``).
- RoPE is applied to Q and K with the shell's ``cos_sin`` tables (the paper applies RoPE to half the
  head dimension; here the shell's full-dimension RoPE is used, an explicit adaptation).
- NormAttention is the native parameter-free RMSNorm on Q and K; there is no softmax, so no QK-norm
  gain of 1.2 (the paper does not scale Q/K the way softmax attention does).
- The attention output is RMS-normalized over the full width before the output gate, the released
  model's ``output = self.norm(output)`` (here parameter-free, like the shell's other norms).
- Each head carries the released model's decay rate (``slope_rate``), scaled per layer as
  ``slope * (1 - layer / (n_layer - 1) + 1e-5)``; the tiled attention accumulates its KV state in
  FP32, as the released code does.
- Value embeddings enter V through the shell's gated VE path, an explicit native adaptation the
  paper does not have (the paper's model has no VE).
- The running ``KV`` state is local to a packed row and resets at each row boundary, never at
  internal BOS tokens, matching the other linear methods.

What the paper has that the shell does not: the MiniMax-01 model interleaves one softmax-attention
block every eight transnormer blocks (its "hybrid-lightning" ratio) and routes the FFN through a
Mixture of Experts. This plugin is the pure Lightning Attention channel mixer; the hybrid ratio is
not reproduced here (the repository's hybrid composition is left to the SALA plugin), and the FFN
is the shell's ReLU^2 dense MLP.
"""
import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.models.backbone import Linear, apply_rotary_emb, has_ve, norm
from nexttransformer.methods.lightning.reference import decay_slopes, lightning_attention


class LightningMixer(nn.Module):
    """Lightning Attention mixer inside the common native outer block."""

    def __init__(self, config, layer):
        super().__init__()
        self.config = config
        self.layer_idx = layer
        d, h = config.width, config.heads
        self.c_q = Linear(d, d, bias=False)
        self.c_k = Linear(d, d, bias=False)
        self.c_v = Linear(d, d, bias=False)
        self.c_proj = Linear(d, d, bias=False)
        self.ve_gate = Linear(12, h, bias=False) if has_ve(layer, config.n_layer) else None
        # The paper's "SiLU activation and gating": a bias-free output gate on the readout.
        self.output_gate = Linear(d, d, bias=False)
        self.block_size = config.option("block_size")
        self.scale = config.head_dim ** -0.5
        self.register_buffer("slope_rate", self._slopes(), persistent=False)
        self.last_aux = None
        self.last_stats = {}

    def _slopes(self):
        layer_scale = 1 - self.layer_idx / max(self.config.n_layer - 1, 1) + 1e-5
        return decay_slopes(self.config.heads) * layer_scale

    def reset_parameters(self):
        # Meta construction plus to_empty leaves the buffer unset; the schedule is fixed.
        self.slope_rate.copy_(self._slopes())

    def forward(self, x, ve, cos_sin, window_size, kv_cache):
        if kv_cache is not None:
            raise NotImplementedError("lightning attention uses its own KV state, not the native KV cache")
        c = self.config
        b, t, d = x.shape
        q = self.c_q(x).view(b, t, c.heads, c.head_dim)
        k = self.c_k(x).view(b, t, c.heads, c.head_dim)
        v = self.c_v(x).view(b, t, c.heads, c.head_dim)
        if ve is not None:
            gate = 3 * torch.sigmoid(self.ve_gate(x[..., :12]))
            v = v + gate.unsqueeze(-1) * ve.view_as(v)
        cos, sin = cos_sin
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)
        q = norm(q) * self.scale
        k = norm(k)
        y = lightning_attention(q, k, v, self.block_size, self.slope_rate)  # [B, T, H, D]
        y = norm(y.reshape(b, t, d))
        y = y * F.silu(self.output_gate(x))
        self.last_aux = x.new_zeros(())
        self.last_stats = {"sequence_length": t, "block_size": self.block_size}
        return self.c_proj(y)


def mixer(config, layer):
    return LightningMixer(config, layer)


def check(config):
    if type(config.option("block_size")) is not int or config.option("block_size") <= 0:
        raise ValueError("block_size must be a positive integer")

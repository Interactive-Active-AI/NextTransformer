"""Eight logical layers: two outer layers at either end and a twice-used two-layer MLA/MoE core."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from moe import model as reference
from moe.model import Masks, MoELM, RMSNorm, SwiGLU, half_rope, segments
from .conditions import Modulation


class MLA(nn.Module):
    """Low-rank queries, shared per-token KV latent, and a decoupled RoPE key."""
    def __init__(self, c):
        super().__init__()
        self.config = c
        d, heads, hd, rope = c.width, c.heads, c.head_dim, c.rope_dims
        qrank, kvrank = c.option("query_rank"), c.option("kv_rank")
        self.q_down = nn.Linear(d, qrank, bias=False)
        self.q_norm = RMSNorm(qrank, c.norm_eps)
        self.q_up = nn.Linear(qrank, heads * hd, bias=False)
        self.kv_down = nn.Linear(d, kvrank + rope, bias=False)
        self.kv_norm = RMSNorm(kvrank, c.norm_eps)
        self.kv_up = nn.Linear(kvrank, heads * (2 * hd - rope), bias=False)
        self.out = nn.Linear(heads * hd, d, bias=False)

    def forward(self, x, cos_sin, masks, layer):
        c = self.config
        b, t, _ = x.shape
        q = self.q_up(self.q_norm(self.q_down(x))).view(b, t, c.heads, c.head_dim)
        q = half_rope(q, cos_sin, c.rope_dims)
        latent, pos = self.kv_down(x).split([c.option("kv_rank"), c.rope_dims], dim=-1)
        content, value = self.kv_up(self.kv_norm(latent)).view(b, t, c.heads, -1).split(
            [c.head_dim - c.rope_dims, c.head_dim], dim=-1)
        pos = half_rope(pos.unsqueeze(2), cos_sin, c.rope_dims).expand(-1, -1, c.heads, -1)
        key = torch.cat((pos, content), dim=-1)
        y = reference.attention(q, key, value, masks.get(c.window(layer)))
        return self.out(y.reshape(b, t, -1))


class SandwichLayer(nn.Module):
    def __init__(self, base, c, layer):
        super().__init__()
        self.attn = MLA(c)
        self.ffn = (SwiGLU(c.width, c.option("dense_width")) if layer == 0 else base.ffn)
        self.core = layer in (2, 3)
        self.attn_post = RMSNorm(c.width, c.norm_eps)
        self.ffn_post = RMSNorm(c.width, c.norm_eps)
        if self.core:
            r = c.option("condition_width")
            self.attn_norm = nn.RMSNorm(c.width, eps=c.norm_eps, elementwise_affine=False)
            self.ffn_norm = nn.RMSNorm(c.width, eps=c.norm_eps, elementwise_affine=False)
            self.time = nn.Sequential(nn.Linear(r, r, bias=False), nn.SiLU(), nn.Linear(r, r, bias=False))
            self.attn_mod, self.moe_mod = Modulation(c.width, r, 3), Modulation(c.width, r, 2)
            self.register_buffer("codes", torch.empty(2, r), persistent=False)
        else:
            self.attn_norm, self.ffn_norm = base.attn_norm, base.mlp_norm

    def forward(self, x, cos_sin, masks, logical, iteration):
        y = self.attn_norm(x)
        if self.core:
            time = self.time(self.codes[iteration:iteration + 1])
            scale, shift, gate = self.attn_mod(x, time)
            y = (1 + scale) * y + shift
        update = self.attn_post(self.attn(y, cos_sin, masks, logical))
        x = x + (gate * update if self.core else update)
        y = self.ffn_norm(x)
        if self.core:
            scale, shift = self.moe_mod(x, time)
            y = (1 + scale) * y + shift
        return x + self.ffn_post(self.ffn(y))


class LoopMoE(MoELM):
    execution = (0, 1, 2, 3, 2, 3, 4, 5)

    def __init__(self, c):
        if c.layers != 8:
            raise ValueError("This sandwich recipe requires eight logical layers")
        super().__init__(c)
        self.blocks = nn.ModuleList([self.blocks[i] for i in (0, 1, 2, 3, 6, 7)])

    def forward(self, idx, targets=None, reduction="mean"):
        t = idx.size(1)
        if t > self.cos.size(1):
            raise ValueError("Input exceeds the rotary table")
        masks = Masks(segments(idx, self.config.document_token), self.config)
        cs = self.cos[:, :t], self.sin[:, :t]
        x = self.embed_gated(self.embed_norm(self.embed(idx)))
        for logical, physical in enumerate(self.execution):
            x = self.blocks[physical](x, cs, masks, logical, int(logical in (4, 5)))
        logits = self.head(self.final_gated(self.final_norm(x))).float()
        if targets is None:
            return logits
        return F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1), ignore_index=-1, reduction=reduction)

    @torch.no_grad()
    def reset_buffers(self):
        super().reset_buffers()
        for b in self.blocks[2:4]:
            r = b.codes.shape[1]
            freq = torch.exp(-math.log(10000) * torch.arange(r // 2, device=b.codes.device) / (r // 2))
            phase = torch.arange(2, device=freq.device)[:, None] * freq
            b.codes.copy_(torch.cat([phase.cos(), phase.sin()], dim=-1))
        return self


def init(lm):
    for b in lm.blocks[2:4]:
        nn.init.zeros_(b.attn_mod.gain)
        nn.init.zeros_(b.moe_mod.gain)


block = SandwichLayer
model = LoopMoE

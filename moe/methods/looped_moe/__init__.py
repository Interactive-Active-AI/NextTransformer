"""Two passes over shared MoE blocks, optionally with token- and pass-conditioned pre-norms."""
from copy import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from moe.model import Masks, MoELM, segments


class Modulation(nn.Module):
    def __init__(self, width, rank, outputs):
        super().__init__()
        self.token = nn.Linear(width, rank, bias=False)
        self.output = nn.Linear(rank, outputs * width, bias=False)
        # MuonH preserves matrix norms. A zero vector gain (Adam) provides a
        # zero initial output while leaving the projection matrix trainable.
        self.gain = nn.Parameter(torch.zeros(outputs * width))

    def forward(self, state, time):
        projected = self.output(F.silu(self.token(state) + time))
        return (projected * self.gain.to(projected.dtype)).split(state.shape[-1], dim=-1)


class RecurrentBlock(nn.Module):
    def __init__(self, base, config, layer):
        super().__init__()
        self.attn, self.ffn = base.attn, base.ffn
        self.attn_gated, self.mlp_gated = base.attn_gated, base.mlp_gated
        self.attn_norm, self.mlp_norm = base.attn_norm, base.mlp_norm
        self.layer = layer
        self.modulated = config.method == "looped_iteradaln"
        if self.modulated:
            rank = config.option("condition_width")
            self.time = nn.Sequential(nn.Linear(rank, rank, bias=False), nn.SiLU(),
                                      nn.Linear(rank, rank, bias=False))
            self.attn_mod = Modulation(config.width, rank, 3)
            self.moe_mod = Modulation(config.width, rank, 2)
            # The modulator supplies the affine transform at both pre-norms.
            self.attn_norm = nn.RMSNorm(config.width, eps=config.norm_eps, elementwise_affine=False)
            self.mlp_norm = nn.RMSNorm(config.width, eps=config.norm_eps, elementwise_affine=False)
            self.register_buffer("pass_codes", torch.empty(2, rank), persistent=False)

    def forward(self, x, cos_sin, masks, iteration):
        layer = self.layer + iteration * (self.attn.config.layers // 2)
        a = self.attn_norm(x)
        if self.modulated:
            time = self.time(self.pass_codes[iteration:iteration + 1])
            scale, shift, gate = self.attn_mod(x, time)
            a = a * (1 + scale) + shift
        attn = self.attn
        # Small/debug shapes may change window type at the same physical block.
        # A shallow invocation-local view shares every parameter and leaves the
        # registered module untouched. d768's two passes have identical windows.
        if attn.config.window(layer) != attn.config.window(attn.layer):
            attn = copy(attn)
            attn.layer = layer
            attn.long = layer in attn.config.long_layers
        a = attn(self.attn_gated(a), cos_sin, masks)
        x = x + (gate * a if self.modulated else a)
        m = self.mlp_norm(x)
        if self.modulated:
            scale, shift = self.moe_mod(x, time)
            m = m * (1 + scale) + shift
        return x + self.ffn(self.mlp_gated(m))


class TwoPassMoE(MoELM):
    def __init__(self, config):
        super().__init__(config)
        if config.layers % 2:
            raise ValueError("Two full passes require an even logical depth")
        self.blocks = self.blocks[:config.layers // 2]

    def forward(self, idx, targets=None, reduction="mean"):
        length = idx.size(1)
        if length > self.cos.size(1):
            raise ValueError("Input exceeds the rotary table")
        masks = Masks(segments(idx, self.config.document_token), self.config)
        x = self.embed_gated(self.embed_norm(self.embed(idx)))
        cos_sin = (self.cos[:, :length], self.sin[:, :length])
        for iteration in range(2):
            for block in self.blocks:
                x = block(x, cos_sin, masks, iteration)
        logits = self.head(self.final_gated(self.final_norm(x))).float()
        if targets is None:
            return logits
        # The track's native quantile-balancing router has no auxiliary loss.
        return F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1), ignore_index=-1,
                               reduction=reduction)

    @torch.no_grad()
    def reset_buffers(self):
        super().reset_buffers()
        for b in self.blocks:
            if b.modulated:
                rank = b.pass_codes.shape[1]
                frequencies = torch.exp(-math.log(10000) * torch.arange(
                    rank // 2, device=b.pass_codes.device, dtype=torch.float32) / (rank // 2))
                phase = torch.arange(2, device=frequencies.device)[:, None] * frequencies
                b.pass_codes.copy_(torch.cat([phase.cos(), phase.sin()], dim=-1))
        return self


block = RecurrentBlock


def init(lm):
    for b in lm.blocks:
        if b.modulated:
            nn.init.zeros_(b.attn_mod.gain)
            nn.init.zeros_(b.moe_mod.gain)


model = TwoPassMoE

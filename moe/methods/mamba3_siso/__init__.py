"""Mamba-3 SISO mixer using the state-spaces/mamba kernel and independent packed documents."""
import math

import torch
from torch import nn
import torch.nn.functional as F

from moe.model import Attention


class MambaMixer(nn.Module):
    def __init__(self, config):
        super().__init__()
        opts = dict(config.options)
        self.inner = opts["expand"] * config.width
        self.state = opts["state_size"]
        self.head_dim = opts["head_size"]
        self.heads = self.inner // self.head_dim
        self.angles = self.state // 4
        self.sizes = (self.inner, self.inner, self.state, self.state,
                      self.heads, self.heads, self.heads, self.angles)
        self.in_proj = nn.Linear(config.width, sum(self.sizes), bias=False)
        self.out_proj = nn.Linear(self.inner, config.width, bias=False)
        self.B_norm = nn.RMSNorm(self.state, eps=1e-5)
        self.C_norm = nn.RMSNorm(self.state, eps=1e-5)
        # Store head/channel biases as vectors so the MoE optimizer uses Adam for biases.
        self.B_bias = nn.Parameter(torch.ones(self.heads * self.state))
        self.C_bias = nn.Parameter(torch.ones(self.heads * self.state))
        self.D = nn.Parameter(torch.ones(self.heads))
        self.dt_bias = nn.Parameter(torch.empty(self.heads))
        self.reset_dt()

    @torch.no_grad()
    def reset_dt(self):
        dt = torch.empty_like(self.dt_bias).uniform_(math.log(0.001), math.log(0.1)).exp_()
        self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def operands(self, flat):
        z, v, k, q, dt, a, trap, angle = self.in_proj(flat).split(self.sizes, dim=-1)
        v, z = (t.unflatten(-1, (self.heads, self.head_dim)) for t in (v, z))
        dt = F.softplus(dt.float() + self.dt_bias.float())
        a = a.float()
        rate = (a.clamp_min(0) + (1 - a.clamp_max(0)).reciprocal()).clamp_min(1e-4)
        return dict(Q=self.C_norm(q.float()).to(v.dtype).unsqueeze(2),
                    K=self.B_norm(k.float()).to(v.dtype).unsqueeze(2), V=v,
                    ADT=(-rate * dt).transpose(1, 2), DT=dt.transpose(1, 2),
                    Trap=trap.transpose(1, 2), Q_bias=self.C_bias.float().view(self.heads, self.state),
                    K_bias=self.B_bias.float().view(self.heads, self.state),
                    Angles=angle.float().unsqueeze(2).expand(-1, -1, self.heads, -1),
                    D=self.D.float(), Z=z)

    def forward(self, x, cos_sin, masks):
        if x.is_cuda:
            from mamba_ssm.ops.triton.mamba3.mamba3_siso_combined import mamba3_siso_combined as scan
        else:
            from .cpu_reference import chunk_siso as scan

        if not hasattr(masks, "_mamba3_offsets"):
            starts = masks.starts.flatten()
            offsets = starts.nonzero().flatten().to(torch.int32)
            masks._mamba3_offsets = torch.cat((offsets, offsets.new_tensor([starts.numel()])))
        args = self.operands(x.reshape(1, -1, x.shape[-1]))
        y = scan(**args, cu_seqlens=masks._mamba3_offsets, chunk_size=64)
        return self.out_proj(y.flatten(-2)).reshape_as(x)


def mixer(config, layer):
    return Attention(config, layer) if layer in config.long_layers else MambaMixer(config)


def init(model):
    for module in model.modules():
        if isinstance(module, MambaMixer):
            module.reset_dt()

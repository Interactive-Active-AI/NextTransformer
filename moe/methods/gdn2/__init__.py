"""Gated delta mixers for the 4K MoE comparison; full-attention layers use the project baseline."""
import math

import torch
import torch.nn.functional as F
from torch import nn

from moe.model import Attention


def packed_offsets(masks):
    """FLA needs one flat stream, with a reset at every physical row and document start."""
    if not hasattr(masks, "_delta_offsets"):
        starts = masks.starts.flatten()
        offsets = starts.nonzero().flatten()
        masks._delta_offsets = torch.cat((offsets, offsets.new_tensor([starts.numel()])))
    return masks._delta_offsets


def reference_conv(x, weight, offsets):
    """Causal depthwise convolution with separate left padding for each document."""
    output = []
    boundaries = offsets.tolist()
    for start, end in zip(boundaries, boundaries[1:]):
        doc = x[0, start:end].T
        windows = F.pad(doc, (weight.shape[-1] - 1, 0)).unfold(1, weight.shape[-1], 1)
        # One independent four-tap product per channel, including in backward accounting.
        y = torch.bmm(windows, weight.unsqueeze(-1))
        output.append(F.silu(y.squeeze(-1).T))
    return torch.cat(output).unsqueeze(0)


def reference_scan(q, k, v, log_decay, erase, write, offsets):
    """FP32 reference. Scalar gates broadcast on the last axis for ordinary GDN."""
    dtype = v.dtype
    q, k, v, log_decay, erase, write = (t.squeeze(0).float() for t in (q, k, v, log_decay, erase, write))
    q = q * (q.size(-1) ** -0.5)
    outputs = []
    boundaries = offsets.tolist()
    for start, end in zip(boundaries, boundaries[1:]):
        state = q.new_zeros(q.size(1), k.size(-1), v.size(-1))
        for i in range(start, end):
            old = log_decay[i].exp().unsqueeze(-1) * state
            read = (erase[i] * k[i]).unsqueeze(-2) @ old
            residual = write[i] * v[i] - read.squeeze(-2)
            state = old + k[i].unsqueeze(-1) @ residual.unsqueeze(-2)
            outputs.append((q[i].unsqueeze(-2) @ state).squeeze(-2))
    return torch.stack(outputs).unsqueeze(0).to(dtype)


def chunk_scan(q, k, v, log_decay, erase, write, offsets, channelwise):
    if channelwise:
        from fla.ops.gdn2 import chunk_gdn2
        y, _ = chunk_gdn2(q=q, k=k, v=v, g=log_decay, b=erase, w=write, cu_seqlens=offsets)
    else:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        y, _ = chunk_gated_delta_rule(q=q, k=k, v=v, g=log_decay.squeeze(-1),
                                      beta=erase.squeeze(-1), cu_seqlens=offsets)
    return y


def symmetric_keys(key, log_decay, erase, residual):
    symmetric_key = key.float() * erase.float().clamp_min(torch.finfo(torch.float32).tiny).sqrt()
    if not residual:
        return symmetric_key, symmetric_key
    energy = -torch.expm1(2 * log_decay.float())
    regulation = energy.clamp_min(torch.finfo(torch.float32).tiny).sqrt()
    return symmetric_key, symmetric_key + regulation * (key.float() - symmetric_key)


def dplr_inputs(q, u, injection, value, log_decay):
    # FLA reads the previous state before decay: a = -D u, b = u.
    return dict(q=q, k=injection.to(q.dtype), v=value.to(q.dtype),
                a=(-log_decay.exp() * u).to(q.dtype), b=u.to(q.dtype), gk=log_decay)


def symmetric_scan(q, k, v, log_decay, erase, write, offsets, residual):
    u, injection = symmetric_keys(k, log_decay, erase, residual)
    value = write.float() * v.float()
    if q.is_cuda:
        from fla.ops.generalized_delta_rule.dplr import chunk_dplr_delta_rule
        inputs = dplr_inputs(q, u, injection, value, log_decay)
        out, _ = chunk_dplr_delta_rule(**inputs, scale=q.shape[-1] ** -0.5, cu_seqlens=offsets)
        return out

    outputs = []
    boundaries = offsets.tolist()
    for start, stop in zip(boundaries, boundaries[1:]):
        state = u.new_zeros(q.size(2), k.size(-1), v.size(-1))
        for i in range(start, stop):
            old = log_decay[0, i].exp().unsqueeze(-1) * state
            erase_key = u[0, i].unsqueeze(-1)
            state = old - erase_key @ (erase_key.transpose(-1, -2) @ old)
            state = state + injection[0, i].unsqueeze(-1) @ value[0, i].unsqueeze(-2)
            outputs.append((q[0, i].float().unsqueeze(-2) @ state).squeeze(-2))
    return (torch.stack(outputs).unsqueeze(0) * q.shape[-1] ** -0.5).to(v.dtype)


class DeltaMixer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.method = config.method
        self.channelwise = self.method in ("gdn2", "kda_plus_sym", "kda_plus")
        self.heads = config.heads
        self.head_dim = config.head_dim
        self.eps = config.norm_eps
        width = config.width
        inner = self.heads * self.head_dim
        gates = inner if self.channelwise else self.heads
        self.q = nn.Linear(width, inner, bias=False)
        self.k = nn.Linear(width, inner, bias=False)
        self.v = nn.Linear(width, inner, bias=False)
        self.conv_weight = nn.Parameter(torch.empty(3 * inner, 4))
        self.decay = (nn.Sequential(nn.Linear(width, self.head_dim, bias=False),
                                    nn.Linear(self.head_dim, gates, bias=False))
                      if self.channelwise else nn.Linear(width, gates, bias=False))
        self.log_rate = nn.Parameter(torch.empty(self.heads))
        self.dt_bias = nn.Parameter(torch.empty(gates))
        self.erase = nn.Linear(width, gates, bias=False)
        self.write = nn.Linear(width, inner, bias=False) if self.channelwise else None
        self.output_gate = nn.Sequential(nn.Linear(width, self.head_dim, bias=False),
                                         nn.Linear(self.head_dim, inner, bias=False))
        self.gain = nn.Parameter(torch.empty(self.head_dim))
        self.out = nn.Linear(inner, width, bias=False)

    @torch.no_grad()
    def init_dynamics(self):
        # Called after the track initializes all matrices and fills 1-D weights with ones.
        self.log_rate.uniform_(1, 16).log_()
        dt = torch.empty_like(self.dt_bias).uniform_(math.log(0.001), math.log(0.1)).exp_()
        self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, x, cos_sin, masks):
        shape = x.shape
        flat = x.reshape(1, -1, shape[-1])
        offsets = packed_offsets(masks)
        qkv = torch.cat((self.q(flat), self.k(flat), self.v(flat)), dim=-1)
        if x.is_cuda:
            from fla.modules.causal_conv1d import causal_conv1d
            qkv, _ = causal_conv1d(qkv, weight=self.conv_weight, activation="silu", cu_seqlens=offsets)
        else:
            qkv = reference_conv(qkv, self.conv_weight, offsets)
        q, k, v = (t.reshape(1, -1, self.heads, self.head_dim).contiguous() for t in qkv.chunk(3, dim=-1))
        q = F.normalize(q.float(), dim=-1, eps=1e-6).to(v.dtype)
        k = F.normalize(k.float(), dim=-1, eps=1e-6).to(v.dtype)
        dt = F.softplus(self.decay(flat).float() + self.dt_bias.float())
        log_decay = -self.log_rate.float().exp()[:, None] * dt.unflatten(-1, (self.heads, -1))
        erase = self.erase(flat).sigmoid().unflatten(-1, (self.heads, -1))
        write = self.write(flat).sigmoid().reshape_as(v) if self.channelwise else erase
        if self.method in ("kda_plus_sym", "kda_plus"):
            y = symmetric_scan(q, k, v, log_decay, erase, write, offsets, self.method == "kda_plus")
        elif x.is_cuda:
            y = chunk_scan(q, k, v, log_decay, erase, write, offsets, self.channelwise)
        else:
            y = reference_scan(q, k, v, log_decay, erase, write, offsets)
        y = F.rms_norm(y.float(), (self.head_dim,), self.gain.float(), self.eps)
        y = y.flatten(-2).to(v.dtype) * self.output_gate(flat).sigmoid()
        return self.out(y).reshape(shape)


def mixer(config, layer):
    if layer in config.long_layers:
        return Attention(config, layer)
    return DeltaMixer(config)


def init(model):
    for module in model.modules():
        if isinstance(module, DeltaMixer):
            module.init_dynamics()

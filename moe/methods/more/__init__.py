"""Multi-channel Residual Enrichment (MoRE).

MoRE enriches multi-stream identity hyper-connections by partitioning the width C into G contiguous
channel groups (equivalent to a grouped 1x1 convolution across the S residual streams per sublayer).
Each attention and MoE FFN sublayer adds a zero-initialized, group-mean-centered static bias and a
shared low-rank dynamic offset (rank r) on top of the scalar iHC read and write logits, preserving
exact iHC initialization at step 0 while allowing distinct channel subspaces to route across streams.
"""

import math
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F

from moe.model import MoELM, initialize_parameters


class StreamMapping(nn.Module):
    """Scalar stream-level read and write projection shared with Identity Hyper-Connections."""

    def __init__(self, config, *, read_only=False):
        super().__init__()
        self.streams = config.option("streams")
        self.maps = 1 if read_only else 2
        self.norm_eps = config.norm_eps
        self.gate_eps = config.option("gate_eps")
        self.init_std = config.option("init_std")
        self.gate_init = config.option("gate_init")
        self.projection = nn.Parameter(torch.empty(self.streams * config.width, self.maps * self.streams))
        self.scales = nn.Parameter(torch.empty(self.maps))
        self.bias = nn.Parameter(torch.empty(self.maps * self.streams))

    @torch.no_grad()
    def reset_parameters(self):
        nn.init.normal_(self.projection, std=self.init_std)
        self.scales.fill_(self.gate_init)
        self.bias.zero_()
        self.bias[:self.streams].fill_(-math.log(self.streams - 1))

    def forward(self, streams):
        flat = streams.flatten(-2)
        normed = F.rms_norm(flat, (flat.size(-1),), eps=self.norm_eps)
        logits = normed @ self.projection.to(normed.dtype)
        logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
        logits = logits.unflatten(-1, (self.maps, self.streams))
        gates = torch.sigmoid(logits * self.scales[:, None] + self.bias.view(self.maps, self.streams))
        pre = gates[..., 0, :] + self.gate_eps
        x = torch.einsum("...s,...sd->...d", pre.to(streams.dtype), streams)
        post = 2 * gates[..., 1, :] + self.gate_eps if self.maps == 2 else None
        return x, post


def write_scalar(streams, update, post):
    return torch.addcmul(streams, post.to(update.dtype).unsqueeze(-1), update.unsqueeze(-2))


class IdentityHyperConnectedBlock(nn.Module):
    """G=1 scalar-gate fallback block equivalent to iHC."""

    def __init__(self, block, config, layer):
        super().__init__()
        self.block = block
        self.streams = config.option("streams")
        self.first = layer == 0
        self.attn_mapping = StreamMapping(config)
        self.ffn_mapping = StreamMapping(config)
        self.head_mapping = StreamMapping(config, read_only=True) if layer == config.layers - 1 else None

    def forward(self, streams, cos_sin, masks):
        if self.first:
            streams = streams.unsqueeze(-2).expand(-1, -1, self.streams, -1)
        block = self.block
        x, post = self.attn_mapping(streams)
        streams = write_scalar(streams, block.attn(block.attn_gated(block.attn_norm(x)), cos_sin, masks), post)
        x, post = self.ffn_mapping(streams)
        streams = write_scalar(streams, block.ffn(block.mlp_gated(block.mlp_norm(x))), post)
        if self.head_mapping is not None:
            x, _ = self.head_mapping(streams)
            return x
        return streams


class GroupCorrection(nn.Module):
    """Low-rank dynamic offset and centered static bias over G channel groups."""

    def __init__(self, config, *, read_only=False):
        super().__init__()
        self.groups = config.option("groups")
        self.rank = config.option("rank")
        self.streams = config.option("streams")
        self.u_adam = bool(config.option("u_adam"))
        self.norm_z = bool(config.option("norm_z"))
        self.u_init_std = float(config.option("u_init_std"))
        self.group_gate_init = float(config.option("group_gate_init"))
        self.norm_eps = config.norm_eps
        self.maps = 1 if read_only else 2
        self.in_dim = self.streams * config.width
        self.u_cols = self.maps * self.rank

        # Storing u as 1-D routes the shared low-rank encoder to Adam in moe/optim.py.
        u_shape = (self.in_dim * self.u_cols,) if self.u_adam else (self.in_dim, self.u_cols)
        self.u = nn.Parameter(torch.empty(u_shape))
        size = self.rank * self.streams * self.groups
        self.v_read = nn.Parameter(torch.empty(size))
        if not read_only:
            self.v_write = nn.Parameter(torch.empty(size))
        self.alpha = nn.Parameter(torch.empty(self.maps))
        self.bias_g = nn.Parameter(torch.empty(self.maps * self.streams * self.groups))

    @torch.no_grad()
    def reset_parameters(self, generator):
        self.u.normal_(std=self.u_init_std, generator=generator)
        self.v_read.zero_()
        if self.maps == 2:
            self.v_write.zero_()
        self.alpha.fill_(self.group_gate_init)
        self.bias_g.zero_()

    def project_latent(self, normed):
        u = self.u.view(self.in_dim, self.u_cols)
        return normed @ u.to(normed.dtype)

    def offsets(self, z, v):
        if self.norm_z:
            z = F.rms_norm(z, (self.rank,), eps=self.norm_eps)
        v = v.to(z.dtype).view(self.rank, self.streams, self.groups)
        centered = v - v.mean(dim=-1, keepdim=True)
        return (z @ centered.flatten(1)).unflatten(-1, (self.streams, self.groups))

    def centered_bias(self, dtype):
        bg = self.bias_g.to(dtype).view(self.maps, self.streams, self.groups)
        return bg - bg.mean(dim=-1, keepdim=True)


class GroupMapping(StreamMapping):
    """Channel-grouped read and write gates combining the scalar stream path with GroupCorrection."""

    def __init__(self, config, *, read_only=False):
        super().__init__(config, read_only=read_only)
        self.correction = GroupCorrection(config, read_only=read_only)

    def forward(self, streams):
        flat = streams.flatten(-2)
        normed = F.rms_norm(flat, (flat.size(-1),), eps=self.norm_eps)
        common = normed @ self.projection.to(normed.dtype)
        latent = self.correction.project_latent(normed)
        dtype = torch.promote_types(common.dtype, torch.float32)
        with torch.autocast(device_type=streams.device.type, enabled=False):
            common = common.to(dtype).unflatten(-1, (self.maps, self.streams))
            bias = self.bias.view(self.maps, self.streams, 1)
            bg = self.correction.centered_bias(dtype)
            alpha = self.correction.alpha.to(dtype)
            latent_fp32 = latent.to(dtype)
            if self.maps == 1:
                read_logits = (
                    common[..., 0, :, None] * self.scales[0]
                    + alpha[0] * self.correction.offsets(latent_fp32, self.correction.v_read)
                    + bias[0]
                    + bg[0]
                )
                pre = torch.sigmoid(read_logits) + self.gate_eps
                post = None
            else:
                z_read, z_write = latent_fp32.chunk(2, dim=-1)
                read_logits = (
                    common[..., 0, :, None] * self.scales[0]
                    + alpha[0] * self.correction.offsets(z_read, self.correction.v_read)
                    + bias[0]
                    + bg[0]
                )
                write_logits = (
                    common[..., 1, :, None] * self.scales[1]
                    + alpha[1] * self.correction.offsets(z_write, self.correction.v_write)
                    + bias[1]
                    + bg[1]
                )
                pre = torch.sigmoid(read_logits) + self.gate_eps
                post = 2 * torch.sigmoid(write_logits) + self.gate_eps
        groups = self.correction.groups
        grouped = streams.unflatten(-1, (groups, -1))
        x = torch.einsum("...sg,...sgd->...gd", pre.to(streams.dtype), grouped)
        return x.flatten(-2), post


def write_groups(streams, update, post):
    groups = post.size(-1)
    state = streams.unflatten(-1, (groups, -1))
    value = update.unflatten(-1, (groups, -1)).unsqueeze(-3)
    return torch.addcmul(state, post.to(update.dtype).unsqueeze(-1), value).flatten(-2)


class MultiChannelResidualBlock(IdentityHyperConnectedBlock):
    """Wrap attention and MoE FFN with channel-grouped multi-stream read and write mappings."""

    def __init__(self, block, config, layer):
        super().__init__(block, config, layer)
        self.attn_mapping = GroupMapping(config)
        self.ffn_mapping = GroupMapping(config)
        if self.head_mapping is not None and bool(config.option("group_head")):
            self.head_mapping = GroupMapping(config, read_only=True)

    def forward(self, streams, cos_sin, masks):
        if self.first:
            streams = streams.unsqueeze(-2).expand(-1, -1, self.streams, -1)
        block = self.block
        x, post = self.attn_mapping(streams)
        streams = write_groups(streams, block.attn(block.attn_gated(block.attn_norm(x)), cos_sin, masks), post)
        x, post = self.ffn_mapping(streams)
        streams = write_groups(streams, block.ffn(block.mlp_gated(block.mlp_norm(x))), post)
        return self.head_mapping(streams)[0] if self.head_mapping is not None else streams


def block(inner, config, layer):
    if config.option("groups") == 1:
        return IdentityHyperConnectedBlock(inner, config, layer)
    return MultiChannelResidualBlock(inner, config, layer)


def init(lm):
    for mapping in lm.modules():
        if isinstance(mapping, StreamMapping):
            mapping.reset_parameters()


class MultiChannelResidualLM(MoELM):
    @torch.no_grad()
    def initialize(self):
        if self.config.option("groups") == 1:
            return super().initialize()
        self.reset_buffers()
        common = SimpleNamespace(named_parameters=lambda: (
            (name, p) for name, p in self.named_parameters() if ".correction." not in name
        ))
        initialize_parameters(common, self.config)
        init(self)
        for i, correction in enumerate(m for m in self.modules() if isinstance(m, GroupCorrection)):
            generator = torch.Generator(device=correction.u.device).manual_seed(1729 + i)
            correction.reset_parameters(generator)
        return self


model = MultiChannelResidualLM


def check(config):
    streams = config.option("streams")
    if type(streams) is not int or streams < 2:
        raise ValueError("streams must be an integer of at least two")
    for name in ("gate_eps", "init_std", "gate_init"):
        value = config.option(name)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    groups, rank = config.option("groups"), config.option("rank")
    if type(groups) is not int or groups <= 0 or config.width % groups:
        raise ValueError("groups must be a positive divisor of the model width")
    if type(rank) is not int or rank <= 0:
        raise ValueError("rank must be a positive integer")
    for name in ("u_init_std", "group_gate_init"):
        value = config.option(name)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    for name in ("u_adam", "norm_z", "group_head"):
        value = config.option(name)
        if type(value) is not int or value not in (0, 1):
            raise ValueError(f"{name} must be 0 or 1")

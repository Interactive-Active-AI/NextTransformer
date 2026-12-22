"""Experimental MoE 4K Gated Residual (Qwen4 GR) plugin."""
from torch import nn

from flash_residuals.modules.gated import GatedResidual
from moe.model import MoELM


class MoEGatedResidualBlock(nn.Module):
    def __init__(self, block, config, layer):
        super().__init__()
        self.block = block
        self.streams = config.option("streams")
        self.first = layer == 0
        rank = config.option("rank")
        fr = bool(config.option("fuse_read"))
        fw = bool(config.option("fuse_write"))
        sr = bool(config.option("save_read_gate"))
        self.attn_gr = GatedResidual(config.width, streams=self.streams, rank=rank, fuse_read=fr, fuse_write=fw, save_read_gate=sr)
        self.ffn_gr = GatedResidual(config.width, streams=self.streams, rank=rank, fuse_read=fr, fuse_write=fw, save_read_gate=sr)
        self.head_gr = (
            GatedResidual(config.width, streams=self.streams, rank=rank, read_only=True, fuse_read=fr, save_read_gate=sr)
            if layer == config.layers - 1 else None
        )

    def forward(self, streams, cos_sin, masks):
        if self.first:
            streams = streams.unsqueeze(-2).expand(-1, -1, self.streams, -1).contiguous()
        b = self.block
        x, gw = self.attn_gr.read(streams)
        out = b.attn(b.attn_gated(b.attn_norm(x)), cos_sin, masks)
        streams = self.attn_gr.write(streams, out, gw)
        x, gw = self.ffn_gr.read(streams)
        out = b.ffn(b.mlp_gated(b.mlp_norm(x)))
        streams = self.ffn_gr.write(streams, out, gw)
        if self.head_gr is not None:
            x, _ = self.head_gr.read(streams)
            return x
        return streams


block = MoEGatedResidualBlock
model = MoELM


def init(lm):
    for m in lm.modules():
        if isinstance(m, GatedResidual):
            m.reset_parameters()

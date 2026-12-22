"""Experimental Dense 2K Gated Residual (Qwen4 GR) plugin (not on published leaderboard)."""
import torch
from torch import nn

from flash_residuals.modules.gated import GatedResidual
from nexttransformer.models.lm import ReferenceLM


class DenseGatedResidualLM(ReferenceLM):
    def __init__(self, config):
        super().__init__(config)
        streams = config.option("streams")
        rank = config.option("rank")
        fr = bool(config.option("fuse_read"))
        fw = bool(config.option("fuse_write"))
        sr = bool(config.option("save_read_gate"))
        self.residual_maps = nn.ModuleList(
            GatedResidual(config.width, streams=streams, rank=rank, fuse_read=fr, fuse_write=fw, save_read_gate=sr)
            for _ in range(2 * config.n_layer)
        )
        self.head_gate = GatedResidual(
            config.width, streams=streams, rank=rank, read_only=True, fuse_read=fr, save_read_gate=sr
        )

    def _attn_prenormed(self, h, idx, physical):
        c = self.config
        t = idx.shape[1]
        ve = self.value_embeds[str(physical)](idx).to(h.dtype) if str(physical) in self.value_embeds else None
        window = self._window(physical, c.n_layer)
        out = self.transformer.h[physical].attn(h, ve, (self.cos[:, :t], self.sin[:, :t]), window, None)
        self._record("block", physical=physical, virtual=physical, window=window[0], tokens=idx.numel(),
                     sequence_len=t, ve=ve is not None, mixer="softmax", residual=c.method)
        return out

    def _ordinary_hidden(self, idx):
        c = self.config
        x = self._embed_reference(idx)
        streams = x[:, :, None].expand(-1, -1, c.option("streams"), -1).contiguous()
        for k, gr in enumerate(self.residual_maps):
            h, gw = gr.read(streams)
            out = self._attn_prenormed(h, idx, k // 2) if k % 2 == 0 else self.transformer.h[k // 2].mlp(h)
            streams = gr.write(streams, out, gw)
        hidden, _ = self.head_gate.read(streams)
        return hidden, None


model = DenseGatedResidualLM
frozen = ("resid_lambdas", "x0_lambdas", "backout_lambda")


def init(lm):
    for m in lm.residual_maps:
        m.reset_parameters()
    lm.head_gate.reset_parameters()

"""Hyperloop: hyper-connections around a looped middle block (Zeitoun et al., arXiv 2604.21254).

A begin stack runs once and its output is replicated into `streams` residual streams; a shared middle
stack then recurs `loops` times. Each loop reads one branch input from the streams, runs the whole
middle block (ordinary internal skip connections), adds a learned per-loop position embedding, and
writes back through a hyper-connection with sigmoid read weights, 2*sigmoid write weights and a
diagonal sigmoid residual gate (the paper's `diagonal_gate` mixing, not mHC's Sinkhorn projection).
After the last loop the streams are averaged and an end stack runs once. Adapted from the official
Apache-2.0 implementation (azeitoun/hyperloop-transformer, litgpt_model.py) onto the shared reference
shell; see docs/methods/sources for the retained mechanism and every local adaptation.

Window alignment: a physical middle layer keeps the same window type on every loop only when the
middle depth is a multiple of len(window_pattern); check() warns otherwise (debug layouts excepted).
"""
import warnings

import torch
from torch import nn

from nexttransformer.models.backbone import norm
from nexttransformer.models.lm import ReferenceLM
from nexttransformer.models.residual import HyperConnection, coefficient_precision


class LoopHyperConnection(nn.Module):
    """One loop's hyper-connection: sigmoid read, 2*sigmoid write, diagonal sigmoid residual gate."""

    def __init__(self, width, streams, init_std, alpha_init):
        super().__init__()
        self.streams, self.init_std, self.alpha_init = streams, init_std, alpha_init
        self.projection = nn.Parameter(torch.empty(streams * width, 3 * streams))
        self.bias = nn.Parameter(torch.empty(3 * streams))
        self.gates = nn.Parameter(torch.empty(3))
        self.position = nn.Parameter(torch.empty(width))

    @torch.no_grad()
    def reset_parameters(self):
        n = self.streams
        nn.init.normal_(self.projection, std=self.init_std)
        self.bias[:n].fill_(1.0 / n)   # upstream PreMapping read bias
        self.bias[n:2 * n].zero_()      # upstream PostMapping write bias
        self.bias[2 * n:].fill_(1.)     # upstream DiagonalGateResMapping bias
        self.gates.fill_(self.alpha_init)
        nn.init.normal_(self.position, std=self.init_std)

    def maps(self, streams):
        """(H_pre [B,T,n], H_post [B,T,n], H_res [B,T,n]) in coefficient precision."""
        b, t, n, d = streams.shape
        flat = norm(streams.reshape(b, t, n * d))
        logits = coefficient_precision(flat @ self.projection.to(flat.dtype))
        pre, post, res = logits.split((n, n, n), -1)
        bias_pre, bias_post, bias_res = self.bias.split((n, n, n))
        pre = torch.sigmoid(self.gates[0] * pre + bias_pre)
        post = 2 * torch.sigmoid(self.gates[1] * post + bias_post)
        res = torch.sigmoid(self.gates[2] * res + bias_res)
        return pre, post, res


class Hyperloop(ReferenceLM):
    def __init__(self, config):
        super().__init__(config)
        self.residual_maps = nn.ModuleList(
            LoopHyperConnection(config.width, config.option("streams"),
                                config.option("init_std"), config.option("alpha_init"))
            for _ in range(config.option("loops")))

    def _ordinary_hidden(self, idx):
        c = self.config
        begin, end = c.option("begin_layers"), c.option("end_layers")
        middle = c.n_layer - begin - end
        loops, n = c.option("loops"), c.option("streams")
        total = begin + loops * middle + end
        x = self._embed_reference(idx)
        x0 = x
        virtual = 0
        for layer in range(begin):
            x = self._block(x, x0, idx, layer, virtual, total)
            virtual += 1
        streams = x[:, :, None].expand(-1, -1, n, -1)
        for loop, hc in enumerate(self.residual_maps):
            pre, post, res = hc.maps(streams)
            h = torch.einsum("btn,btnd->btd", pre.to(streams.dtype), streams)
            for j in range(middle):
                h = self._block(h, x0, idx, begin + j, virtual, total)
                virtual += 1
            h = h + hc.position.to(h.dtype)
            streams = HyperConnection.write(res.to(streams.dtype)[..., None] * streams, h, post)
            self._record("residual_map", loop=loop, streams=n, tokens=idx.numel())
        x = streams.mean(2)
        for j in range(end):
            x = self._block(x, x0, idx, begin + middle + j, virtual, total)
            virtual += 1
        return x, None


model = Hyperloop
# The looped trunk keeps the shell's residual/x0 scalars; without a cached midpoint the backout is unused.
frozen = ("backout_lambda",)


def check(config):
    for name in ("loops", "streams"):
        value = config.option(name)
        if not (isinstance(value, int) and not isinstance(value, bool) and value >= 1):
            raise ValueError(f"{name} must be a positive integer")
    for name in ("begin_layers", "end_layers"):
        value = config.option(name)
        if not (isinstance(value, int) and not isinstance(value, bool) and value >= 0):
            raise ValueError(f"{name} must be a non-negative integer")
    begin, end = config.option("begin_layers"), config.option("end_layers")
    if begin + end >= config.layers:
        raise ValueError(f"begin_layers ({begin}) + end_layers ({end}) must leave at least one middle layer below layers ({config.layers})")
    middle, period = config.layers - begin - end, len(config.window_pattern)
    if config.scale != "debug" and middle % period:
        warnings.warn(f"hyperloop: middle depth ({middle}) is not a multiple of the window_pattern length "
                      f"({period}); a physical middle layer sees different window types on different loops",
                      stacklevel=2)
    for name in ("init_std", "alpha_init"):
        value = config.option(name)
        if not (isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0):
            raise ValueError(f"{name} must be positive")
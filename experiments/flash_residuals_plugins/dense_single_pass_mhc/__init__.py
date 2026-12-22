"""Experimental Dense 2K DeepSeek V4.1 Single-Pass mHC plugin."""
from flash_residuals.modules.mhc import SinglePassMHC
from nexttransformer.models.lm import ReferenceLM


class DenseSinglePassMHCLM(ReferenceLM):
    def __init__(self, config):
        super().__init__(config)
        self.sp_mhc = SinglePassMHC(
            config.width,
            2 * config.n_layer,
            streams=config.option("streams"),
            gate_init=config.option("gate_init"),
            iterations=config.option("sinkhorn_iterations"),
            pre_norm=True,
            mode=config.option("mode"),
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
        u, st, w_curr, w_next = self.sp_mhc.init_sublayer(streams)
        n_sub = 2 * c.n_layer
        for k in range(n_sub - 1):
            y = self._attn_prenormed(u, idx, k // 2) if k % 2 == 0 else self.transformer.h[k // 2].mlp(u)
            st, u, w_next2 = self.sp_mhc.step_sublayer(k, st, y, w_curr, w_next)
            w_curr, w_next = w_next, w_next2
        y_last = self.transformer.h[c.n_layer - 1].mlp(u)
        return self.sp_mhc.final_readout(st, y_last, w_curr), None


model = DenseSinglePassMHCLM
frozen = ("resid_lambdas", "x0_lambdas", "backout_lambda")


def init(lm):
    for p in lm.sp_mhc.predictors:
        p.reset_parameters()

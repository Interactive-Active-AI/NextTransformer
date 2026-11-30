# Multi-head Latent Attention with QK-norm

This plugin implements the multi-head latent attention (MLA) of
[DeepSeek-V2](https://arxiv.org/abs/2405.04434) (arXiv 2405.04434v5, §2.1.2–2.1.3) with per-head QK normalization.
It reuses `MLAAttention` from `nexttransformer/models/others.py` and adds one step: after RoPE, the shell's
RMSNorm with gain 1.2 acts on every reconstructed query and key.

| | Formal size |
|---|---|
| Query latent | rank 768 |
| Key/value latent | rank 256, plus one 64-dimension RoPE key shared by all heads |
| Heads | 12; query/key content 64 + RoPE 64, value 128, reconstructed explicitly |
| Shell | 26 layers, FFN 6144, full causal attention in every layer, no value embeddings |
| Parameters | 742,195,278 |

The options hold the latent ranks and head dimensions. `mla_nope_qknorm` uses this same package with no rotary part.

## QK normalization

Normalizing each query and key to RMS 1.2 bounds every attention logit by 1.44 · √(64 + 64) ≈ 16.3, the same
bound as the shell's multi-head attention. Without it, the first formal attempts of both MLA variants grew their
attention logits under Muon and diverged. DeepSeek-V2 has no such norm. The norm also stops the key up-projection from
being absorbed into the query; value absorption and the latent are unchanged.

## Adaptations to the shell

- The shell's value-embedding tables are removed, because MLA has no value-embedding interface.
- RoPE tables are computed for the 64-dimension rotary part (base 100,000, the shell's rotate-half convention),
  rather than for the 128-dimension head.
- The token embedding is drawn only in `init_weights`, so a seed gives the same initial weights as the code that
  trained the published run.
- The latent KV cache is not implemented; a call with a KV cache raises.

## Provenance

The published run ([record](../../../results/runs/mla_qknorm.json),
[audit](../../../evidence/audits/mla_qknorm.json)) was trained before plugins existed, from a frozen revision of the
Others code. This plugin ports that code. Against the frozen code, on CPU in float32:

- at the formal size, the seed-42 initial values of all 189 tensors, and the logits, loss and every gradient of a
  2 × 256-token batch, are identical bit for bit;
- the final checkpoint (update 46,875) loads strictly, and its logits on a 2,048-token sequence are identical bit
  for bit.

`tests/test_mla_qknorm.py` checks the attention against an explicit per-head reconstruction, the logit bound, the
formal structure and the debug model's loss under the frozen code.

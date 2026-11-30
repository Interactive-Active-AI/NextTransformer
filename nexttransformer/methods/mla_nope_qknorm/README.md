# MLA-NoPE with QK-norm

This plugin is the control for the decoupled RoPE of [DeepSeek-V2](https://arxiv.org/abs/2405.04434)'s multi-head
latent attention. It has the latent ranks, heads and value width of `mla_qknorm`, but no rotary part and no shared
RoPE key, so positions enter only through the causal mask. Its package is the same as `mla_qknorm`'s; only the
options differ.

| | Formal size |
|---|---|
| Query latent | rank 768 |
| Key/value latent | rank 256, no RoPE key |
| Heads | 12; query/key content 128, value 128, reconstructed explicitly |
| Shell | 26 layers, FFN 6144, full causal attention in every layer, no value embeddings |
| Parameters | 744,751,182 |

After the reconstruction, the shell's RMSNorm with gain 1.2 acts on every query and key, which bounds each attention
logit by 1.44 · √128 ≈ 16.3. DeepSeek-V2 has no such norm. The shell's value-embedding tables are removed, and the
latent KV cache is not implemented. The [mla_qknorm README](../mla_qknorm/README.md) explains both choices.

## Provenance

The published run ([record](../../../results/runs/mla_nope_qknorm.json),
[audit](../../../evidence/audits/mla_nope_qknorm.json)) was trained before plugins existed, from a frozen revision of
the Others code. This plugin ports that code. Against the frozen code, on CPU in float32:

- at the formal size, the seed-42 initial values of all 189 tensors, and the logits, loss and every gradient of a
  2 × 256-token batch, are identical bit for bit;
- the final checkpoint (update 46,875) loads strictly, and its logits on a 2,048-token sequence are identical bit
  for bit.

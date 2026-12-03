# Grouped-Query Attention

This plugin implements grouped-query attention ([GQA](https://arxiv.org/abs/2305.13245)) as the shell's native
attention with fewer key/value heads. It adds no module of its own: `nexttransformer/models/others.py` already notes
that the native attention takes fewer key/value heads, applies its RoPE and QK normalization to the shared keys, and
lets the fused attention kernel broadcast each key/value head over its group of query heads.

| | Formal size |
|---|---|
| Query heads | 12, dimension 128 |
| Key/value heads | 3, dimension 128; four query heads share each one |
| Shell | 26 layers, FFN 6144, full causal attention in every layer, no value embeddings |
| Parameters | 744,751,182 |

The option `kv_heads` holds the number of key/value heads. `mqa` uses this same package with one key/value head.

## Adaptations to the shell

- The attention is the native module. `c_q` keeps one head per query head, `c_k` and `c_v` hold one head per
  key/value head, and `c_proj` maps every query head back to the residual stream. RoPE and the parameter-free QK
  RMSNorm with gain 1.2 act once on each shared key, and the shared projections receive the sum of their group's
  query-head gradients.
- The shell's value-embedding tables and their gates are removed, as in the code that trained the published run,
  because their width follows the key/value heads.
- The token embedding is drawn only in `init_weights`.

## Provenance

The published run ([record](../../../results/runs/gqa.json), [audit](../../../evidence/audits/gqa.json)) was trained
before plugins existed, from a frozen revision of the Others code (`8cba0a3b…` in the run record). That source is not
available, so this plugin could not be compared with it bit for bit. It stands on:

- the parameter count, 744,751,182, equal to the model card;
- the training cost, 4,686,943,043.25 FLOPs per input token, equal to the run record to every recorded digit;
- `tests/test_gqa_mqa.py`, which checks the attention against an explicit per-group reference (values and
  gradients), the shell without value embeddings and the option checks.

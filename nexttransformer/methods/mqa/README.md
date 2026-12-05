# Multi-Query Attention

This plugin implements multi-query attention ([MQA](https://arxiv.org/abs/1911.02150)) as the shell's native
attention with one key/value head. Every query head reads that head. Its package is the same as `gqa`'s; only the
option `kv_heads` differs.

| | Formal size |
|---|---|
| Query heads | 12, dimension 128 |
| Key/value heads | 1, dimension 128, shared by every query head |
| Shell | 27 layers, FFN 6016, full causal attention in every layer, no value embeddings |
| Parameters | 737,673,296 |

The attention is the native module: `c_k` and `c_v` hold the single shared head, RoPE and the parameter-free QK
RMSNorm with gain 1.2 act once on the shared key, and the fused attention kernel broadcasts it to every query head,
so the shared projections receive the sum of all query heads' gradients. The shell's value-embedding tables and
their gates are removed. The [gqa README](../gqa/README.md) explains both choices.

## Provenance

The published run ([record](../../../results/runs/mqa.json), [audit](../../../evidence/audits/mqa.json)) was trained
before plugins existed, from a frozen revision of the Others code (`8cba0a3b…` in the run record). That source is not
available, so this plugin could not be compared with it bit for bit. It stands on:

- the parameter count, 737,673,296, equal to the model card;
- the training cost, 4,663,761,516.57 FLOPs per input token, equal to the run record to every recorded digit;
- `tests/test_gqa_mqa.py`, which checks the attention against an explicit per-group reference (values and
  gradients), the shell without value embeddings and the option checks.

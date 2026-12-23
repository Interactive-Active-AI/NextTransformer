---
title: Contribute to the T3 and T4 sweeps
description: Review a planned cell, verify its implementation and cost, and record the result.
---

Pick a tier (`T3` or `T4`), family and depth in the [scaling observatory](../../../#scaling) and download its design manifest ([T3](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/configs/scaling/t3.json) or [T4](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/configs/scaling/t4.json)). For example, `dense-T4-L28` has 28 layers, width 1,792 and 14 heads, with a planned budget of 27,216 updates (28.54B tokens) at `2.30 × 10²⁰` FLOPs.

## Model reference code

The [Contribute tab](../../../#contribute) lists T4 cells with their training configurations, cost proofs and coordination issues. Check for an existing claim before opening an issue. Published cells leave the list.

| Family | Start in the repository | Current T3 & T4 status |
| --- | --- | --- |
| Vanilla Dense | [Full-attention backbone](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/models/backbone.py) · [T4 configs (`t4_dense_l*.json`)](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/configs/scaling) | All four T3 cells published. **T4 open** (`dense-T4-L20`, `L28`, `L36`) on the verified `nexttransformer.scaling.train` trainer. |
| Vanilla MoE | [T4 L20 config](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/configs/scaling/t4_moe_l20.json) · [`train_moe`](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/scaling/train_moe.py) · [Megatron-Core](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/moe_layer.py) · [T4 cost proofs](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/evidence/costs/scaling-t4-experts-20261208) | All four T3 results were published in [PR #116](https://github.com/Interactive-Active-AI/NextTransformer/pull/116). **T4 is open for claims** at `moe-T4-L20`, `moe-T4-L28` and `moe-T4-L36`. |
| Hybrid, as KDA–DSA | [`KdaDsaGroup`](../../../#contribute?cell=kda-dsa-T4-L20) · [T4 configs (`t4_kda_dsa_l*.json`)](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/configs/scaling) · [T4 cost proofs](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/evidence/costs/scaling-t4-experts-20261208) | All four T3 cells ([#86](https://github.com/Interactive-Active-AI/NextTransformer/issues/86)) and all three T4 cells (`kda-dsa-T4-L20`, `L28`, `L36`, [#120](https://github.com/Interactive-Active-AI/NextTransformer/issues/120)) are published on `nexttransformer.scaling.expert_train`. |
| Looped | [T4 R4 configs](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/configs/scaling/looped_r4_t4) · [T4 launcher](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/launch/scaling/looped_r4_t4.sh) · [EP trainer](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/scaling/train_moe.py) | All four primary T3 R4 cells and two controls published ([#99](https://github.com/Interactive-Active-AI/NextTransformer/issues/99)). All three primary T4 R4 cells (`looped-T4-L20` via `l20-shell`, `L28`, `L36`) and the `l32` interior point are published; optional shell controls remain available. |

### Try the references on CPU

From the checkout with the [project dependencies](../../getting-started/installation/) installed:

```sh
NANOCHAT_DTYPE=float32 OMP_NUM_THREADS=1 python -m nexttransformer.scaling.reference_blocks
```

The command runs a forward and backward pass on synthetic inputs for the existing Dense and fixed recursive benchmark models and for the three expert families. MoE uses eight small experts and selects two; Looped and Hybrid place the same routed block above their own structure, keeping one dense layer at the bottom of the stack. KDA–DSA exercises both sides of the burn-in boundary. A formal run still requires the matching trainer, verified cost proof and measured throughput.

## Coordinate a contribution

1. Open a [scaling coordination issue](https://github.com/Interactive-Active-AI/NextTransformer/issues/new?template=scaling_cell.yml) with the cell ID (e.g. `dense-T4-L28`, `kda-dsa-T4-L20`, `looped-T4-L36`), intended contribution and availability. Confirm the implementation and cost proof with the maintainers before booking compute.
2. For implementation work, match the [2K protocol](../protocol/), check the kernels, data stream, memory, resume behavior and FLOPs for each training phase. Publish estimated and measured throughput separately.
3. For a formal run, pin the approved implementation, configuration, cost proof and data hashes. Preserve seed 42 and report every scheduled evaluation. Keep the final validation BPB, full CORE-22, actual tokens and cumulative training FLOPs together with checkpoint and provenance links.
4. Name the coordination issue in the pull request with `Closes #N`, so the claim closes when the record merges. If the issue also claims cells the pull request does not deliver, write `Part of #N` and leave it open for the rest.

Analysis of the fits, audits and evaluations of released checkpoints are also welcome. T5 and C200 open once T3 and T4 endpoints are collected and forecasts are preregistered.

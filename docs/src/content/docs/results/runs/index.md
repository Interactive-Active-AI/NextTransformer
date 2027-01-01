---
title: Run notes
description: What each published run is, how it was audited, and the limitations a reader should know.
sidebar:
  label: Overview
  order: 0
---

Each published run has a record in `results/runs/` and, when audited, an audit in `evidence/audits/`. These notes
summarize what the records cannot say in numbers. New results add a page here next to their record.

## Dense Baseline (`dense_full`)

Full causal attention in every layer, 23 layers, FFN 6144, 1.356B parameters. One segment; cumulative compute
**+0.048%** versus the SSSL anchor, equal to its proof on every update, no budget anomaly. Independent final BPB
0.6645 (validation) and 0.6666 (training). The preregistered pilot was skipped by the maintainers' decision; the formal
run started from random initialization and is the only `dense_full` run. Accepted as the Dense baseline: every Δ on the
leaderboard is measured against it.

## Residual family (`residual_standard`, `attnres`)

Both share the Dense shell and were trained as independent single-segment runs: cumulative compute **+0.041%**
(Standard Residual) and **+0.160%** (Block AttnRes). Read-only audits of both run directories found no problems. Read
AttnRes as a paired difference from Standard Residual. [mHC](./mhc/) completed in four segments and reached 35.3278 CORE ×100. Its run notes include the registered switch to log-space Sinkhorn and the paired comparison. [HC](./hc/) completed in four segments with unchanged source and reached 35.0943 CORE ×100, second on CORE; its run notes compare the whole Residual family.

- [Clean-CLB](./clean_clb/) (`clean_clb`) completed one uninterrupted segment with a clean read-only audit: periodic validation BPB **0.654836** (**0.652031** independent final), CORE ×100 **36.6814**, cumulative compute **+0.8355%** versus the SSSL anchor.
- [Clean-CLB S=4](./clean_clb_s4/) uses four Clean-CLB streams. Final CORE ×100 was **37.4881** and independent final BPB was **0.653832**.
- [Temporal-CLB](./temporal_clb/) adds four-tap causal convolutions to Clean-CLB. Periodic validation BPB was **0.653781**, independent final BPB was **0.650941**, and final CORE ×100 was **36.7368**.
- [Loomformer](./loomformer_v2/) gives each token 48 independently normalized memory slots. Final CORE ×100 was **39.1070**, periodic validation BPB was **0.652779**, and independent final BPB was **0.649912**.

## Linear attention

- [GSA + QK-norm](./gsa_qknorm/) reached 28.1720 CORE ×100 with 64 slots and per-head QK normalization.

- **KDA** is the restarted second version; its first attempt, aborted at update 2,340, is not part of this run. Three
  segments (0–21,681, 21,681–32,000, 32,000–46,875) with matching provenance; cumulative **+0.429%**.
- **ELU-Norm** (`elu_qknorm`) applies q/k normalization to the ELU+1 feature map. Its formal run used two segments on 16 ranks, with cumulative compute **−0.431%**.
- **Gated DeltaNet** ran in one segment on 32 ranks; cumulative **+0.317%**.
- **RetNet** resumed once, at update 25,736; cumulative **−0.906%**.
- [Lightning Attention](./lightning/) completed in one segment with eight sequences per GPU per microbatch.
  Periodic validation BPB was **0.674953** and CORE ×100 was **29.8092**. Cumulative compute was **0.519%** below the SSSL anchor.
- [RWKV-7](./rwkv7_adamw/) (`rwkv7_adamw`) ran in one segment on eight ranks with auxiliary AdamW for its low-rank gates, plugin-local auxiliary gradient clipping, and frozen/replaced x0 scalars; cumulative **+0.04781%**, reaching **0.670973** periodic validation BPB (**0.668420** independent final) and **32.7636** CORE ×100.

Resumed segments are consistent to rounding, not bitwise; a guarantee is never claimed beyond what was tested.

## DeltaNet and GLA (frozen replay accounting)

Both completed the full protocol (independent final BPB 0.6760 and 0.6663; CORE 28.34 and 31.11) from a frozen source
revision whose public file hashes are listed in `evidence/audits/deltanet-gla-source-manifest.json`. Their compute uses the
operator-level ledger with backward replay against a theoretical anchor of 4.71661506444785 GFLOPs per token, so their
compute values carry mark ² and are not compared with other rows; their BPB and CORE use the standard rankings.

## Others (MQA, GQA, MLA + QK-norm, MLA-NoPE + QK-norm)

Trained from a frozen source revision of the Others implementation, which is not yet ported to the current code. Each
run has a read-only cumulative audit; per-task CORE scores, centering and aggregates are reproduced, and the MLA runs
record deterministic mode. MQA resumed at updates 5,000 and 35,000, GQA at update 5,000; the MLA runs ran in one segment each.

## Hybrids (DeltaNet + MHA, GDN + MHA 3:1, GDN + MHA 1:1, KDA + MLA-NoPE, MoBA + MHA)

[GDN-CLB](./gdn_clean_clb/) uses four Clean-CLB streams. Final CORE ×100 was **35.4426** and independent final BPB was **0.654304**.

Trained from a frozen source revision; the [DeltaNet + MHA](./deltanet_hybrid/), GDN + MHA 1:1, [KDA + MLA-NoPE](./kda_hybrid/) and [MoBA + MHA](./moba_hybrid/) runs added a launch-environment
patch whose source diff was not archived. Read-only audits pass: cumulative **+0.063%** (DeltaNet + MHA, 29.9012 CORE ×100 in one segment), **+0.672%** (GDN + MHA 3:1), **−0.542%**
(GDN + MHA 1:1), **+0.426%** (KDA + MLA-NoPE, 31.5418 CORE ×100 in one segment without value embeddings) and **−0.266%** (MoBA + MHA, 32.7422 CORE ×100 in one segment). DeltaNet + MHA, KDA + MLA-NoPE and MoBA + MHA
include eight-rank 12-update smoke and fresh-process resume acceptance; a separate 512-update pilot for these runs was
not supplied, so final acceptance remains pending. GDN + MHA 1:1 is registered as GDN + SWA with a 2,048-key window; at
the 2,048-token context that window covers every causal key, so it is a 1:1 GDN/full-attention hybrid.

## Looped and sparse

[Hyperloop-CLB](./hyperloop_clean_clb/) uses four Clean-CLB streams. Final CORE ×100 was **35.2489** and independent final BPB was **0.662718**.

[Hyperloop](./hyperloop/) resumed from the step 44,000 checkpoint after a disk quota interruption at step 44,250
and completed all 46,875 updates. Periodic validation BPB was **0.676524** and CORE ×100 was **32.1385**.
Cumulative compute was **0.138%** below the SSSL anchor.

- [Parcae](./parcae/) (`parcae`) completed one segment with a clean read-only audit: periodic validation BPB **0.681856**, CORE ×100 **31.1908**, cumulative compute **−0.8485%** versus the SSSL anchor.

UT-ACT, Fixed Recursive, Huginn, Ouro, DeepLoop, DSA, QSA, NSA, Seer and MoBA report complete training and every
scheduled evaluation, with the trainer's cumulative compute audit. Their records keep `complete: false` until
independent read-only audits of the original run directories are done. Sparse methods trained with the kernel backend;
CORE always uses the reference path.

## Historical native track (SSSL, MoR, LoopFormer, Circle Loop)

The first runs of the project, trained with the original native implementations and reported with the historical
matrix-FLOPs estimate (mark ¹) from maintainer-verified final training logs. They are kept for reference; entering them
into the strict matched comparison would require independent full-cost evidence.

## Hybrid GDN + QSA (`qsa_hybrid`)

[H05](./qsa_hybrid/) completed 46,875 updates with 189 validation events and six full CORE-22 evaluations. Final periodic validation BPB is **0.66650463**, CORE ×100 is **33.002036**, and cumulative compute is **+0.411750%** against the SSSL anchor. The audit and run notes document the frozen source, resume history, CORE execution wrapper and checkpoint verification.

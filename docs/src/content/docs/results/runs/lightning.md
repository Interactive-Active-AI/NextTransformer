---
title: Lightning Attention
description: Single-segment formal run with micro-batch 8, stopped startup attempts and result context.
---

Lightning Attention completed 46,875 updates and 49.152B input tokens at seed 42 in one segment from random
initialization. Final periodic validation BPB was **0.67495267**, the independent final BPB was **0.67436912**
(training) and **0.67217829** (validation), and **CORE ×100 was 29.809242**. The cumulative charge was
**4.648152850 GFLOPs per input token**, **−0.518909%** against the SSSL cost anchor. The read-only cumulative audit
passed with 189 validation events, six complete CORE-22 events and zero recorded budget anomalies.

[Run record](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/lightning.json) · [Cumulative audit](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/evidence/audits/lightning.json)

## Configuration and identity

The model is the pure Lightning Attention mixer in every layer (window pattern `L`): 23 layers, width 1536, 12 heads,
FFN width 6144, block size 64 and 1,410,074,376 parameters, at the protocol's 2048-token context. Training used
bfloat16 on PyTorch 2.9.1+cu128 with the reference tiled implementation (no custom kernel); the MiniMax hybrid ratio
and MoE FFN are not reproduced. Formal admission reported no findings.

The training implementation is the `lightning` plugin at revision
[`c9a9687248dcdfcac28e56259d4318681209ac9e`](https://github.com/limezc/NextTransformer/tree/c9a9687248dcdfcac28e56259d4318681209ac9e),
the head of the pull-request branch that adds the plugin; the archived configuration, cost proof and model hash are
those of the admitted `configs/linear/lightning.json`.

## Batch layout and stopped attempts

Two earlier startup attempts with micro-batch 4 were stopped by the operator before meaningful progress: the first at
update 10, the second at update 150 (about 10.3 s/step including warmup). Neither recorded an OOM, NaN or training
error; both ended on a delivered SIGTERM. Their logs and partial run directories are retained by the contributor and
are not part of this result.

The published run used 8 ranks, micro-batch 8 and accumulation 8: 8 × 8 × 8 × 2048 = 1,048,576 tokens per update,
the protocol's global batch unchanged. Halving the micro-steps per update roughly halved the step time to about
5.5–5.6 s/step (about 188,000–192,000 tokens/s) in steady state (an early post-warmup window averaged 5.47 s/step and 191,600 tokens/s), and micro-batch 8 fit in device memory with peak device usage about
70 GiB per GPU (torch allocator peak 66.05 GiB). Evaluation batch 4 kept evaluation memory identical to the micro-batch-4 plan. Training took about
75.3 hours plus about 7.5 hours of scheduled evaluation. There were no resumes: one provenance segment covers all
46,875 updates.

## Result context

CORE ×100 progressed 19.11 → 20.65 → 22.83 → 25.19 → 29.00 → 29.81 at updates 8,000 / 16,000 / 24,000 / 32,000 /
40,000 / 46,875. The result sits in the normal linear-family range but below the strongest linear entries (KDA
31.06, GLA 31.11, GDN 30.55 CORE ×100); DeltaNet at 28.34 is below it. It is a single-seed 2K-context result and
does not establish statistical superiority. CORE used full prompts with no truncation (`coreContext.truncation:
none`, longest evaluated input 5,835 tokens). The main leaderboard ranks the final periodic validation BPB; the
independently sampled final BPB uses 20,971,520 tokens per split and remains a separate field.
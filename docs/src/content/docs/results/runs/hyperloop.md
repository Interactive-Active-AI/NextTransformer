---
title: Hyperloop
description: A looped middle block wrapped in hyper-connections, completed in two segments after a hardware-level NCCL abort, with the comparison inside the Looped family.
---

At 46,875 updates (49.152B tokens), Hyperloop (`hyperloop`) reached **0.676524 periodic validation BPB**, **0.673829 independent final validation BPB** (0.675730 on the training split) and **32.1385 CORE ×100** at seed 42. The layout is compute-matched to the SSSL anchor: 6 begin blocks run once, a shared 4-block middle stack recurs three times with per-loop hyper-connections (sigmoid read, 2·sigmoid write, diagonal sigmoid residual gate) and per-loop position embeddings, and 6 end blocks run once after a mean merge over four streams — 24 block executions at width 1536 and FFN 6144, **956,528,359 parameters**. The cumulative training charge is **4.665965 GFLOPs per token** (−0.138% versus the SSSL anchor), equal to the cost proof at every logged update with zero budget anomalies.

| Updates retained | Segment | Training source |
|---|---|---|
| 1–44,000 | 2026-12-13 09:21:54 → 2026-12-15 03:54:23 (UTC+8) | `0b72a1b` |
| 44,001–46,875 | 2026-12-15 08:08:25 → 11:00:47 (UTC+8), resume | `0b72a1b` |

The first segment ran with `--resume never` and logged update 44,250 (94.4% of the schedule) before the NCCL watchdog aborted every rank with `CUDA error: Invalid access of peer GPU memory over nvlink or a hardware error`; rank 4 received SIGABRT and the trainer exited with code 1. This is a hardware/interconnect-level failure, not a model or numerics cause: loss and gradient norms were finite and smooth up to the abort (maximum gradient norm after update 500: 0.685). The original log was preserved. The continuation restarted from `checkpoint_00044000` with `--resume auto` after verifying the checkpoint's SHA-256 manifest (all nine files), retrained updates 44,001–46,875 without recurrence, and exited with code 0. Updates 44,001–44,250 of the first segment were superseded and are excluded from the published ledger; the retained curve is strictly increasing. Combined wall time: 45h24m51s.

Both segments used the same commit, configuration and fingerprints: one node with eight data-parallel ranks, microbatch four and sixteen accumulation steps (1,048,576 tokens per update), bfloat16, SDPA attention, PyTorch 2.9.1+cu128, CUDA 12.8, NCCL 2.27.5. Peak memory was 27.87 GiB per GPU. Resumed segments are consistent to rounding, not bitwise; no guarantee is claimed beyond what was tested.

Within the Looped family, Hyperloop improves on the published LoopFormer-Fixed2 (periodic BPB 0.679224, CORE 32.0341) by 0.00270 BPB and 0.10 CORE points, but LoopFormer is a historical native-track run under the matrix-FLOPs estimate, so its compute is not comparable. Fixed Recursive reports a higher CORE (32.4469) at a slightly worse BPB (0.678398); its independent read-only audit is still pending. Against the full-attention Dense Baseline, Hyperloop is +0.00935 BPB and −0.96 CORE points. All runs are single-seed; orderings are observations, not statistical results.

The read-only audit covers all 189 scheduled validations, six full CORE-22 evaluations with reproduced centering and aggregates, the independent final BPB, and identical provenance across both segments (formal mode, registered batch layout). CORE-22 used full prompts with no truncation (longest evaluated input 5,835 tokens against the 2,048-token training context).

[Run record](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/hyperloop.json) · [Cumulative audit](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/evidence/audits/hyperloop.json) · [Cost proof](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/evidence/costs/hyperloop-20261211/hyperloop.json)
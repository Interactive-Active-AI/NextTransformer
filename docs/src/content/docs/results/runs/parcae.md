---
title: Parcae (spectral-constrained diagonal injection)
description: A single-segment formal run, its stability audit, and an honest comparison placing Parcae below the published looped methods and the Dense Baseline.
---

At 46,875 updates (49.152B input tokens, seed 42), Parcae reached **0.681032 independent final training BPB**,
**0.679147 independent final validation BPB** and **31.1908 CORE ×100** (0.311908). The periodic validation BPB at the
final update was 0.681856. The run was one segment on eight ranks, microbatch four and sixteen accumulation steps; it
finished with exit code 0, no restarts and no human interventions. All 189 validation events and all six full CORE-22
evaluations are present, and the read-only cumulative audit reproduces every aggregate with no problems.

## Honest comparison (negative result)

Parcae does **not** beat the published methods. Its final CORE is below the Dense Baseline and both published looped
controls, and its validation BPB is worse than all three. The contribution is a looping mechanism that is contractive
by construction and trains cleanly and reproducibly — not a score improvement. No superiority is claimed.

| Method | Final periodic val BPB ↓ | Final CORE ×100 ↑ |
|---|---:|---:|
| Dense Baseline (`dense_full`) | 0.667172 | 33.0952 |
| Fixed Recursive | 0.678398 | 32.4469 |
| Hyperloop | 0.676524 | 32.1385 |
| **Parcae** | **0.681856** | **31.1908** |

All rows use seed 42, the 2,048-token context and the same 49.152B-token protocol; lower BPB and higher CORE are better.
The independent final validation BPB gives the same ordering: `dense_full` 0.664460, Hyperloop 0.673829, Fixed Recursive
0.675701, Parcae 0.679147. Against the Dense Baseline, Parcae's final CORE is 1.90 points lower and its periodic
validation BPB is 0.01468 higher.

CORE trajectory (full CORE-22 aggregate at each scheduled event):

| Updates | 8,000 | 16,000 | 24,000 | 32,000 | 40,000 | 46,875 |
|---|---:|---:|---:|---:|---:|---:|
| CORE | 0.200388 | 0.225396 | 0.235164 | 0.266953 | 0.303131 | 0.311908 |

## Protocol and stability audit

The run followed the frozen Dense protocol exactly: 2,048-token context, 1,048,576 tokens per update, 46,875 updates,
Muon + AdamW schedule, 189 validation events and six full CORE-22 events. CORE used the reference evaluation path with
no truncation (full prompts; the longest input actually scored was 5,835 tokens).

The stability audit is clean. The run-wide maximum gradient norm was **7.124 at update 20** (warmup); no gradient norm
exceeded 10 after warmup (the maximum after update 500 was 6.752). There were no NaN, out-of-memory or NCCL faults and
no restarts. Cumulative charged compute was **−0.8485%** versus the SSSL anchor, within the 2% tolerance and equal to
the admitted proof on every update, with zero budget anomalies. Peak memory was 32.2 GiB and the run used 578.6
GPU-hours.

## Provenance

Trained from the frozen fork revision `9c88ce4d` (branch `limezc/feat-parcae-plugin`), plus a local verification-only
cost re-audit `322bc974` under the formal CUDA torch build (2.9.1+cu128). Admission initially failed on the CPU-vs-CUDA
torch identity (2.9.1 vs 2.9.1+cu128); the re-audit reproduced **bit-identical** FLOPs per token
(4.632754509602244 GFLOPs), parameter count (1,011,355,834) and model hash, changing only the recorded torch identity
and audit timing — no code, configuration structure or numerics changed. The read-only audit and export were committed
locally as `f91e330`. The published cost proof under `evidence/costs/parcae-20261215/` is unchanged.

## Limitations

- Single seed 42; 2,048-token context; no multi-seed variance estimate.
- A common-backbone reference adaptation, not a reproduction of the official model: the loop count is 3 rather than the
  paper's 8 under the fixed FLOP anchor; the trunk always executes the full `(loops−backprop)+backprop` grid and charges
  masked inactive rows (the official data-dependent `max(n_i)/max(k_i)` saving cannot be certified); per-row depths use
  a row-keyed Python Knuth Poisson; parameter-free RMSNorm replaces learned norms; the shell's value embeddings, smear,
  ReLU² MLP, untied head, RoPE base 100000 and 15·tanh softcap are retained.
- Reference implementation with no optimized kernel; the per-step compute is exactly auditable but not speed-optimized.
- The upper Poisson clamp lowers the mean effective depth to ≈2.38 versus ≈3.05 for the official sampler.
- Final scores do not beat the published looped methods or the Dense Baseline; this is a stability/mechanism result.

[Run record](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/parcae.json) ·
[Cumulative audit](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/evidence/audits/parcae.json) ·
[Source notes](../../methods/sources/) ·
[Plugin](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/methods/parcae/__init__.py)
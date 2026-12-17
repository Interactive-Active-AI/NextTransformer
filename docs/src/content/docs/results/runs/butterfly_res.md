---
title: ButterflyRes
description: Token-wise 8-stream SO(8) butterfly orthogonal residual working memory and its formal NextTransformer benchmark result.
---

[ButterflyRes](https://github.com/yanghu819/butterflyres) (`butterfly_res`) replaces the single residual stream with
eight parallel token-wise streams (`G = 24` groups of `Dh = 64` channels), coupled through an uncaged adaLN-Zero read
router (separate Q/K/V mixes for attention and one for MLP) and a match-routed 3-stage 12-angle hypercube
Butterfly-Givens `SO(8)` orthogonal rotation plus per-stream `(1 + g)` gate. It uses no temporal convolutions, no
n-gram lookup tables, and no edits to the shared attention, MLP, or core code.

## Benchmark result

At update 46,875 (49.152B input tokens) and seed 42, ButterflyRes reached **0.655432 periodic validation BPB**,
**0.652595 independent final validation BPB** (0.654860 on the training split), and **36.7570 CORE ×100**. The
calibrated model has 23 layers, hidden width 1,536, FFN width 6,016, and **1,354,727,688 parameters**.

Both periodic validation BPB (**0.655432**) and independent final validation BPB (**0.652595**) are the lowest among
all published runs across all families, improving over the Dense Baseline by **−0.01174** periodic / **−0.01187** final
BPB and over Hydra by **−0.00231** periodic / **−0.00240** final BPB. On CORE ×100, ButterflyRes is highest in the
Residual family (**36.7570**, +3.66 over Dense Baseline, +1.43 over mHC, +0.76 over AttnRes-Canon, +0.01 over MSAR)
and second overall behind Hydra (37.0390, −0.28). Across the six scheduled CORE evaluations (8k to 46,875 updates),
its mean CORE ×100 is **30.45** (versus 30.10 for Hydra and 28.90 for MSAR).

Δ is the CORE ×100 / periodic validation BPB difference from the Dense Baseline:

| Run | Family | FFN | CORE ×100 | Periodic val BPB | Final val BPB | Δ vs Dense |
|---|---|---:|---:|---:|---:|---:|
| Dense Baseline (`dense_full`) | Baseline | 6144 | 33.0952 | 0.667172 | 0.664460 | — |
| Block AttnRes (`attnres`) | Residual | 6144 | 33.9971 | 0.662963 | 0.660217 | +0.90 / −0.00421 |
| mHC (`mhc`) | Residual | 6016 | 35.3278 | 0.661665 | 0.658908 | +2.23 / −0.00551 |
| AttnRes-Canon (`attnres_full_canon_abcd`) | Residual | 6144 | 35.9921 | 0.660520 | 0.657754 | +2.90 / −0.00665 |
| MSAR (`msar`) | Residual | 6144 | 36.7452 | 0.661044 | 0.658278 | +3.65 / −0.00613 |
| **ButterflyRes (`butterfly_res`)** | **Residual** | **6016** | **36.7570** | **0.655432** | **0.652595** | **+3.66 / −0.01174** |
| Hydra (`hydra`) | Others | 4608 | 37.0390 | 0.657746 | 0.654993 | +3.94 / −0.00943 |

Compared with mHC (the previous highest strictly token-wise residual architecture at the same 23-layer depth and FFN
width 6,016), ButterflyRes improves or matches 17 of the 22 CORE tasks (+1.43 points overall, +1.54 points across the
21 non-BoolQ tasks), led by BIG-bench Repeat Copy Logic (+9.38), BIG-bench Operators (+9.05), and CommonsenseQA
(+5.84), with losses concentrated on BIG-bench Dyck Languages (−8.00) and SQuAD (−1.08). Compared with MSAR, it
improves or matches 14 of 22 tasks (+0.01 overall, +0.38 without BoolQ) while reducing final validation BPB by 0.00568.
Compared with Hydra (which adds 335.5M hashed n-gram table parameters and 162 Canon convolutions), ButterflyRes wins 10
of 22 tasks (−0.28 overall, +0.08 across the 21 non-BoolQ tasks), leading on BIG-bench Repeat Copy Logic (+15.62) and
BIG-bench Operators (+3.81) and trailing on BIG-bench Dyck Languages (−8.20), BoolQ (−7.97), and SQuAD (−3.84). All
comparisons are single-seed (seed 42) and are not a statistical ranking.

## Protocol, audit, and execution

CORE-22 was evaluated using full prompts without truncation (`coreContext`: `truncation: "none"`, `maxTokens: null`,
`maxEvaluatedTokens: 5835`), which is the current trainer default. Historical runs that used the 2,048-token left crop
differ only on tasks with prompts longer than 2,048 tokens.

The cumulative read-only audit reports `ok: true` with `problems: []` and `final_status: "matched"`, verifying all 189
scheduled validation events, all six complete 22-task CORE evaluations, the independent final BPB evaluation, and the
final checkpoint (`checkpoint_00046875/model.pt`, SHA-256
`e7f2592418d5f9524d95b51a944cf4ca3e01821242ab997c98f38547f92a06ca`). The compute charge is
**4.713379609 GFLOPs per input token** (**+0.877093%** relative to the SSSL compute anchor), totaling
**2.316720345237398e20 training FLOPs**, with zero budget anomalies.

The formal run completed in a single uninterrupted segment on 8 ranks (1 node × 8 GPUs), micro-batch 8, gradient
accumulation 8, BF16, SDPA attention, `--speedups exact`, and `PyTorch 2.9.1+cu128` (`CUDA 12.8`, `NCCL 2.27.5`), using
the fused single-warp Triton butterfly/write/read-statistics kernels (verified against pure PyTorch on CUDA in
`tests/test_butterfly_res_cuda.py`). Training took 185,563 s (~3.96 s/update including scheduled checkpoints and
validations; steady-state 3.68 s/update, 285k tok/s) and evaluation took 12,653 s. Gradient norms stayed finite
throughout (`max = 13.76` after update 500). No formal launches failed or were aborted; the training checkout
(`f1a4963`) matches fork snapshot [`5dcdbe9`](https://github.com/yanghu819/NextTransformer/tree/5dcdbe9823cb50d06324a9fcb923aa2f7686f1d4)
bit-for-bit across all four plugin and configuration files.

Public checkpoints (12 resumable snapshots from update 8,000 through `checkpoint_00046875/model.pt` plus all eight
rank states) and complete run metadata (`metrics.jsonl`, `provenance.json`, `run_status.json`, 189 validation files,
six CORE files, and raw training logs) are hosted without authentication on ModelScope under
`runs/butterfly_res_49b_formal/` (`checkpoint_00046875/` and `meta/`, commit `58ef70b7…`), with step-by-step
verification commands in [`REPRODUCE.md`](https://github.com/yanghu819/butterflyres/blob/main/REPRODUCE.md).

[Run record](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/butterfly_res.json) · [Cumulative audit](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/evidence/audits/butterfly_res.json) · [Research repository & REPRODUCE.md](https://github.com/yanghu819/butterflyres) · [Public checkpoints & training logs (ModelScope)](https://modelscope.cn/models/torushy/butterflyres/files)

---
title: LoomFormer
description: Dual-stream Loom Attention (per-token matrix memory + dynamically rewired circuits) and its formal 49.152B NextTransformer result.
---

[LoomFormer](https://github.com/Caiyun-AI/LoomFormer) (`loomformer`, [arXiv:2611.30634](https://arxiv.org/abs/2611.30634))
separates **control** (vector residual stream $x_t \in \mathbb{R}^D$) from **content** (per-token matrix memory
$M_t \in \mathbb{R}^{d_k \times d}$), allowing each attention head to dynamically rewire its vertical composition over
earlier heads at every token. Each layer applies `MShift` and `MNorm` to $M$, performs 4-arm `MRead` (`q, k, v, o`)
through a shared low-rank bottleneck ($d_r = 256$), applies rotary embeddings with `rope_overwrite = true` (96 content +
32 RoPE dims, aligned to native Hopper FA3 `HEADDIM = 128`), executes strictly causal horizontal attention ($s < t$,
$t = 0 \to 0$) plus the local vertical bypass $o_m$, and writes back into $M$ from both attention and a memory FFN
(`ffn_m = 2,304`) with per-head WriteVNorm (`m_emb_norm = true`, `m_ffn_norm = true`, fused into the Triton `MWrite`
forward and backward kernels).

## Benchmark result

At update 46,875 (49.152B input tokens, seed 42, single uninterrupted segment on 8x H100), LoomFormer reached:

- **Periodic validation BPB**: **0.657413** (minimum at update 46,875)
- **Independent final validation BPB**: **0.654567** (**0.656705** on the training split)
- **Final CORE-22**: **36.8754** CORE x100 (6-checkpoint trajectory: `23.33 -> 24.44 -> 27.90 -> 30.83 -> 35.31 -> 36.88`)

The calibrated model has 24 layers, hidden width 1,536, 12 heads (`head_dim = 128`, `d_k = 32`, `d_r = 256`,
`rope_dim = 32`), `ffn_x = 4,608`, `ffn_m = 2,304`, and **1,342,127,918 parameters** (`4.655132 GFLOPs/token`,
`-0.3695%` versus the SSSL compute anchor). Training completed in **80,967 s (~22.49 h)** at **~1.72 s/update**
(~605k tokens/s, ~35.3% theoretical MFU) with `--speedups exact` and zero NaNs or stability incidents
(`grad_norm_max_after_500 = 0.5339`).

Relative to Standard Residual (`residual_standard`), LoomFormer improves periodic validation BPB by **-0.0166** and
final CORE-22 by **+4.94** points. Relative to the Dense Baseline (`dense`), LoomFormer improves final CORE-22 by
**+3.78** points.

## Audit and artifacts

- **Cumulative audit**: `evidence/audits/loomformer.json` (`ok: true`, `problems: []`, `final_status: "matched"`, `budget_anomalies: 0`).
- **Model & cost proof**: `configs/residual/loomformer.json`, `evidence/costs/loomformer-2026-12-25/`.
- **Plugin & tests**: `nexttransformer/methods/loomformer/` (`__init__.py`, `kernels.py`, `method.json`) and `tests/test_loomformer.py`.

## Scope and limitations

All results are single-seed (seed 42) and are not a statistical significance ranking. CORE-22 was evaluated with
uncropped prompts (`truncation: "none"`, `maxEvaluatedTokens: 5835`). To adapt LoomFormer cleanly to NextTransformer's
shared backbone and Muon+AdamW optimizer schedule, all four static read keys (`q_bar_{q,k,v,o}`) are initialized from
$\mathcal{N}(0, d_k^{-1/2})$ (with `q_bar_o` and `W_r2_o` cloned from arm `v`), and the shared shell's alternating value
embeddings (`use_ve = true`) and control-stream residual scalars (`resid_lambdas`, `x0_lambdas`, `backout_lambda`) are
retained on the vector stream $x$ while keeping the matrix memory stream $M$ strictly untouched.

---
title: Clean-CLB
description: Zero-x0, pure-rational closed-loop SO(8) butterfly residual working memory and its formal NextTransformer benchmark result.
---

[Clean-CLB](https://github.com/yanghu819/butterflyres) (`clean_clb`) is the strictly Markovian, zero-`x0`, pure-rational
successor to `butterfly_res`. It removes cross-depth `x0` skips, per-channel write tensors (`W_c`), slot-key tables
(`K`), and all transcendental functions (`sin/cos/exp/log/tanh`) from the residual state transition and geometric
invariants, replacing them with a posterior closed-loop controller `f(X_l, Y_l)` driving a 3-stage 12-angle rational
Cayley `SO(8)` rotation, an asymmetric zero-curvature rational carry `gamma(u) in (0.32, 1.12)`, and exact analytical
reversible inversion (`anchor_every = 2`).

## Benchmark result

At update 46,875 (49.152B input tokens, seed 42, single uninterrupted segment), Clean-CLB reached **0.654836 periodic
validation BPB**, **0.652031 independent final validation BPB** (0.654197 on the training split), and **36.6814
CORE x100** (6-checkpoint mean CORE x100: **29.72**). The calibrated model has 23 layers, hidden width 1,536, FFN width
5,888, and **1,354,114,632 parameters** (`4.711437 GFLOPs/token`, `+0.8355%` vs the SSSL compute anchor).

Relative to the Dense Baseline, Clean-CLB improves periodic validation BPB by **-0.01234**, independent final
validation BPB by **-0.01243**, and final CORE x100 by **+3.59**. Relative to our earlier `butterfly_res` submission
(PR #128), Clean-CLB improves both periodic (**-0.00060**) and final (**-0.00056**) validation BPB while cutting peak
gradient norm after step 500 by **28x** (`0.4961` vs `13.7637`), running faster with lower activation memory via
analytical reversibility, and eliminating all `x0` skip dependencies.

## Audit and public artifacts

- **Cumulative audit**: `evidence/audits/clean_clb.json` (`ok: true`, `problems: []`, `final_status: "matched"`, `budget_anomalies: 0`).
- **Model & cost proof**: `configs/residual/clean_clb.json`, `evidence/costs/clean_clb-2026-12-24/`.
- **Public checkpoints & logs**: Hosted without login on [ModelScope (`torushy/butterflyres`)](https://modelscope.cn/models/torushy/butterflyres/files) under `runs/clean_clb_formal_49b/` (`checkpoint_00046875/model.pt` SHA-256 `08bcf1ba9f468cc2741fd34ba70dd30e65e7e78ea0940abff0319fa5245d5386`, commit `2abb8815`; full reproduction guide in [`REPRODUCE.md`](https://github.com/yanghu819/butterflyres/blob/main/REPRODUCE.md)).

## Scope and limitations

All results are single-seed (seed 42) and are not a statistical significance ranking. CORE-22 was evaluated with
uncropped prompts (`truncation: "none"`, `maxEvaluatedTokens: 5835`). Clean-CLB is strictly token-wise across depth
(zero temporal convolutions or hashed n-gram tables).

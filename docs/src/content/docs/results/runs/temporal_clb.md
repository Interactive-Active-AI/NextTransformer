---
title: Temporal-CLB
description: Training, audit and evaluation for Temporal-CLB on the 49.152B-token benchmark.
---

[Temporal-CLB](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/methods/temporal_clb/__init__.py) (`temporal_clb`) has 1,346,589,768 parameters across 23 full-attention blocks with FFN width 5,760. Each token carries eight streams through a strictly Markovian, zero-`x0`, pure-rational closed-loop Cayley `SO(8)` residual (`G=24`, `Dh=64`, `rank_h=64`, asymmetric rational carry `gamma(u) in (0.32, 1.12)`, exact analytical reversible inversion with `anchor_every=2`, and 3-role Q/K/V attention readout). Inside each sublayer, zero-initialized 4-tap strictly causal depthwise convolutions at all four Canon sites (Canon-A on attention readouts, Canon-B on projected Q/K/V before value embeddings and RoPE, Canon-C on MLP readouts, and Canon-D on MLP hidden pre-activations) provide local temporal mixing while leaving the outer reversible `SO(8)` state transition intact.

## Training and evaluation

The formal run used seed 42, a training context of 2,048 tokens and 1,048,576 tokens per update (`micro_batch=8`, `accumulation=8`, 8 ranks, `--speedups exact`). It completed all 46,875 updates in 1 uninterrupted segment with zero resumes. Cumulative compute was **-0.1161%** relative to the SSSL anchor (`4.6670 GFLOPs/token`), with step-0 control-flow parity `relative_diff = 0.0` and `0` budget anomalies. Peak gradient norm after step 500 was `0.5050`.

The run includes 189 periodic validations and six full 22-task CORE evaluations. The last periodic validation measured **0.653781** BPB (`-0.013391` vs Dense Baseline, `-0.001055` vs `clean_clb`). Independent final validation on 20,971,520 tokens measured **0.650941** BPB (training split: **0.653312** BPB). Final CORE ×100 was **36.7368** (6-checkpoint mean CORE ×100: **30.6337**). CORE used full prompts without truncation or a token limit; the longest evaluated input contained 5,835 tokens.

## Evidence and limitations

The cumulative read-only audit in `evidence/audits/temporal_clb.json` (`ok: true`, `problems: []`, `final_status: "matched"`) matches the complete run record in `results/runs/temporal_clb.json`, the model card in `results/methods/temporal_clb.json`, and the calibrated cost proof in `evidence/costs/temporal_clb-2026-12-26/`. Results come from a single random seed (seed 42) and do not measure variance across seeds.

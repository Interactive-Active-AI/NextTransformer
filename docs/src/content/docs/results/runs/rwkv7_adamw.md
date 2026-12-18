---
title: RWKV-7 · official AdamW recipe
description: The rwkv7_adamw re-admission variant and its formal NextTransformer benchmark result.
---

`rwkv7_adamw` is a re-admission variant of [RWKV-7 "Goose"](https://arxiv.org/abs/2503.14456). The WKV7
time mixing and ReLU² channel mixing are identical to the published [`rwkv7`](../rwkv7/) plugin — the same
per-head N×N state, chunked DPLR recurrence and FLA fused kernel; a test maps weights between the two
plugins and checks the forward is bitwise unchanged. What changes is the optimizer treatment of the
method's own low-rank and vector parameters, following the official RWKV-7 recipe instead of the shell's
default Muon-on-every-matrix rule. This page reports its evaluation under the NextTransformer protocol.

## Benchmark result

At update 46,875, after 49.152B input tokens, `rwkv7_adamw` reached **0.670973 periodic validation BPB**,
**0.668420 independent final validation BPB** (0.670190 on the training split), and **32.7636 CORE ×100**,
at seed 42. The model has 23 layers, hidden width 1,536, FFN width 6,272, and 792,858,719 parameters.

Validation BPB lands near the published Dense baseline (`dense_full`: 0.667172 periodic validation BPB,
0.664460 independent final BPB, 33.0952 CORE ×100): +0.0038 on periodic validation BPB. CORE stays below
the baseline (−0.33 ×100) but above every published looped method — the best are Fixed Recursive
(32.4469 ×100) and LoopFormer-Fixed2 (32.0341 ×100) — and above the [Hyperloop result](https://github.com/limezc/NextTransformer/blob/limezc/research-looped-transformer-feats/results/runs/hyperloop.json)
on the fork's looped-features branch (32.1385 ×100). Against the published `rwkv7` run under the old recipe
(0.816696 periodic validation BPB, 13.6613 CORE ×100), the recipe change recovers 19.10 CORE ×100 and
0.1457 validation BPB. All comparisons are single-seed observations, not statistical results.

## Why the old instability did not recur

The published `rwkv7` formal run was diagnosed with an optimizer-recipe mismatch (item #54, 2026-12-13):
every 2D parameter — including the sensitive low-rank decay/iclr/value/gate matrices and the bonus tensor —
trained under Muon at lr ≈ 0.0283, the shell's x0 blending scalars trained at AdamW lr ≈ 0.707, and the
protocol applies no gradient clipping. That run showed chronic gradient explosion (gradient norm peaked at
1.43×10¹³) and the x0 blending scalars drifted to roughly [−150, 331]. Official RWKV-7 trains these
auxiliary parameters with AdamW at small learning rates and clips gradients at 1.0. This variant makes
three changes, all plugin-local:

1. **Auxiliary AdamW instead of Muon.** The decay/iclr/value/gate matrices and the bonus tensor train under
   the shell's sanctioned auxiliary AdamW group at `adamw_lr · √2 ≈ 8.485×10⁻⁴` (betas (0.9, 0.95),
   eps 1e-10, zero weight decay) — about 33× smaller than the Muon lr the published run applied to them.
2. **Plugin-local gradient clipping.** The protocol fixes the trainer's global `grad_clip` at 0, so the
   method clips its own auxiliary gradients at `aux_grad_clip = 1.0` (the official value) via per-parameter,
   per-microbatch autograd hooks. This is weaker than the official global-norm clip: the effective
   accumulated bound is approximately accumulation × 1.0 per parameter, and shell gradients are unclipped.
3. **Frozen x0 blending scalars.** The native `x0_lambdas` are frozen at their initialization and replaced
   by a method-owned copy (`transformer.branch_gate.x0_lambdas`) trained in the auxiliary AdamW group,
   following the DeepLoop precedent. The forward computation is unchanged.

The official per-parameter lr multipliers cannot be expressed inside the single shared auxiliary group, so
every auxiliary parameter shares the protocol's auxiliary lr — a documented adaptation, not an exact
reproduction of the official schedule.

In this run none of the old disturbances recurred (see below). The three changes target exactly the
parameters that exploded in the published run, but the run does not isolate which change was decisive.

## Compute audit

The cumulative audit verifies all 189 scheduled validation events and six complete CORE-22 evaluations and
reports `matched`, with no findings and zero budget anomalies. The charge is **4.674632 GFLOPs per input
token**, **+0.04781%** versus the SSSL compute anchor, equal to the cost proof on every update, totaling
**2.2976752734661425e20 training FLOPs**. The cost proof was re-audited in the formal run's target
environment (torch 2.9.1+cu128) as a verification-only recalibration with the admitted structure locked;
FLOPs per token are bit-identical to the admission proof. CORE used full prompts: truncation `none`, no
token limit, longest evaluated input 5,835 tokens.

## Run identity and hardware

One formal segment from random initialization, no resumes. A first launch attempt at commit `790deae`
of the `feat/rwkv7-official-recipe` branch was rejected by the fail-closed admission torch-version gate
before any training step (exit code 1, zero updates). The successful formal run was trained at
`a8ab314` — `790deae` plus the verification-only cost re-audit in the target environment (model and
training code unchanged, FLOPs per token bit-identical) — which is also the export's recorded source
head. PyTorch 2.9.1+cu128, CUDA 12.8, NCCL 2.27.5, BF16, SDPA shell attention. The recurrence runs
through FLA's fused chunk DPLR Triton kernel at `chunk_size` 16; the plain-torch chunk form is the
equivalence reference and the path the CPU cost audit counts.

The run used **eight 80 GB Hopper-generation GPUs on one node**, with micro-batch 4 and 16 accumulation
steps (8 × 4 × 16 × 2,048 = 1,048,576 tokens per update). Training took 280,802 s (~78.0 h) at a median
~5.69 s/update (~184,300 tokens/s, ~0.109 theoretical MFU, 624.0 GPU-hours); the scheduled evaluations
added 19,703 s. The run started 2026-12-14 and completed 2026-12-18 with exit code 0.

## Training stability

The run was smooth, and the published curve keeps every logged event. No intervention, resume or
hyperparameter change was made.

- Across all 4,689 logged training events the gradient norm never exceeded **5.91** (peaking at update
  42,790); zero events above 100 and zero non-finite losses or gradient norms. The largest logged training
  loss was the step-1 value 10.40; the final loss was 2.2036.
- The old run's anomaly zones are all clean: near update 2,700 the gradient norm peaked at 1.19; in
  3,900–4,400 at 1.22 (peak at update 4,310); near 16,700 at 1.71; near 18,250 at 1.85; near 40,900
  at 5.12.
- The frozen native `x0_lambdas` stayed at their initialization range [0.05, 0.20] (the old run's trained
  scalars reached roughly [−150, 331]); the trained replacement finished bounded in [−1.11, 4.61].
  Per-parameter norms stayed bounded (largest transformer-block weight-matrix L2 norm ≈ 319, MLP
  c_fc; embeddings excluded).
- Periodic validation BPB declined from 3.1687 at initialization to 0.6710 at the final update, with only
  small fluctuations and no spike; it decreased at every CORE checkpoint (0.7808, 0.7659, 0.7400, 0.7134,
  0.6878, 0.6710).

## Limitations

Single seed 42, 2,048-token training context. CORE stays below the Dense baseline. The implementation is a
reference plugin: the recurrence uses FLA's fused chunk DPLR kernel, not an official optimized RWKV-7
kernel, and the plain-torch chunk form is the equivalence reference (tests cover outputs and gradients).
The auxiliary recipe is a documented adaptation (one shared auxiliary lr; plugin-local per-parameter
clipping weaker than the official global-norm clip). RWKV-7 has no Value Embedding interface, so the
shell's value embeddings are dropped (restoring them is a separate follow-up), and the parameter-free
RMSNorm replaces the paper's LayerNorm pre-norms and ln_out.

[Run record](https://github.com/limezc/NextTransformer/blob/feat/rwkv7-official-recipe/results/runs/rwkv7_adamw.json) ·
[Cumulative audit](https://github.com/limezc/NextTransformer/blob/feat/rwkv7-official-recipe/evidence/audits/rwkv7_adamw.json)
---
title: RWKV-7
description: The RWKV-7 Goose plugin and its formal NextTransformer benchmark result.
---

[RWKV-7 "Goose"](https://arxiv.org/abs/2503.14456), by Bo Peng et al., evolves a per-head state with a
vector-gated delta rule: channel-wise decay, a removal key, a replacement key, a vector-valued in-context
learning rate, a value residual against the first layer's value, and a bonus term. This page reports its
evaluation under the NextTransformer protocol.

## Benchmark result

At update 46,875, after 49.152B input tokens, RWKV-7 reached **0.816696 periodic validation BPB**,
**0.813890 independent final validation BPB** (0.815952 on the training split), and **13.6613 CORE ×100**,
at seed 42. The model has 23 layers, hidden width 1,536, FFN width 6,272, and 792,858,696 parameters.

The result **trails the published Dense baseline** (`dense_full`: 0.667172 periodic validation BPB,
0.664460 independent final BPB, 33.0952 CORE ×100) on every metric. It is reported as measured.

The plugin replaces the shell's attention with WKV7 time mixing and keeps the ReLU-squared FFN, smear and
training recipe. RWKV-7 has no value-embedding interface, so the shell's value embeddings are dropped, and
the parameter-free RMSNorm replaces the paper's LayerNorm pre-norms and output norm.

## Compute audit

The cumulative audit verifies all 189 scheduled validation events and six complete CORE-22 evaluations and
reports `matched`, with no findings and zero budget anomalies. The charge is **4.674717 GFLOPs per input
token**, **+0.04962%** versus the SSSL compute anchor, equal to the cost proof on every update, totaling
**2.2977167633319127e20 training FLOPs**. CORE used full prompts: truncation `none`, no token limit, longest
evaluated input 5,835 tokens.

## Run identity and hardware

One formal segment from random initialization, no resumes, source commit `b796d6e` of the RWKV-7 plugin
branch (`feat/rwkv7-plugin`), PyTorch 2.9.1+cu128, BF16, SDPA shell attention. The recurrence runs through
FLA's fused chunk DPLR Triton kernel at `chunk_size` 16; the plain-torch chunk form is the equivalence
reference and the path the CPU cost audit counts.

The run used **eight 80 GB Hopper-generation GPUs on one node — not the eight 80 GB Ampere-generation GPUs
named in the pre-registration** — with micro-batch 4 and 16 accumulation steps
(8 × 4 × 16 × 2,048 = 1,048,576 tokens per update). Training took 270,581 s (~75.2 h) at ~5.47 s/update
(~191,600 tokens/s, ~0.113 theoretical MFU, 601.3 GPU-hours); the scheduled evaluations added 19,645 s.
The pre-flight on the pre-registered Ampere machine measured 9.86 s/update at the same batch layout and
projected ~5.35 days.

## Training stability

The run was not smooth, and the published curve keeps every disturbance. The protocol applies no gradient
clipping, and no intervention, resume or hyperparameter change was made.

- Early instability near updates 3,930–4,300: training loss reached 7.53 with gradient norms of order 10⁶,
  and periodic validation BPB rose to 2.00 at update 4,000 before recovering. Smaller bumps appear near
  updates 2,750, 8,500 and 11,500–11,750.
- The largest spike began near update **16,450** (training loss 9.37); the gradient norm peaked at
  1.43×10¹³ at update 16,700. Validation BPB reached 2.2270 at 16,500 and a second peak of **2.2790 at
  18,250**, then recovered gradually: below 1.0 by update 24,500 and below the pre-spike best (0.8841 at
  16,000) by update 33,000. The CORE event at 24,000 dipped to 6.7633 ×100, consistent with the disturbance.
- The final metrics above come from this same uninterrupted segment. After update 33,000 validation BPB
  resumed its decline; a lone gradient-norm spike of 5.2×10¹¹ at update 40,900 left the loss and
  validation curves undisturbed.

## Configuration and pilot timeline

Configuration selection was cost-only (matching the Dense anchor within 1%); the recorded history shows no
pilot, validation or CORE score changing a configuration value.

- **2026-12-05**: the plugin was added with the per-token scan; the first calibration chose 21 layers /
  FFN 6,272 (732.65M parameters, −0.27%). The chunked recurrence (`chunk_size` 64) moved it to 23 layers /
  FFN 6,016 (+0.515%), and the memory-efficient matmul form to FFN 6,144 (783.81M, +0.446%). The pull
  request opened the same day with two single-GPU T4 research pilots (256 width / 8 layers / 256 context,
  real ClimbMix data): 7.86M tokens with the per-token scan, validation BPB 1.767 vs 1.827 for dense;
  20.97M tokens chunked (`chunk_size` 64), 1.823 vs 1.870. These were small-scale trend comparisons at a
  different configuration, not formal pilots of the registered model.
- **2026-12-06**: the fused FLA chunk DPLR kernel replaced the plain-torch chunk scan on CUDA (audited cost
  unchanged), then `chunk_size` moved 64 → 16 with the safe-gate tensor-core A-stage (~1.54× faster per
  update on the pre-flight machine). Re-audit: 4.634335 GFLOPs/token (−0.815%), 23 layers / FFN 6,144
  unchanged.
- **2026-12-08**: a first formal attempt started with that configuration (783,814,728 parameters).
- **2026-12-09**: two implementation fixes landed: the time-mixing output is added to the mixed residual
  base (restoring the learned residual weights to the path), and the layer-0 value precursor is computed
  once instead of twice. Removing the duplicate took 14.16M FLOPs/token out of the audited cost, pushing
  the FFN-6,144 structure to −1.12%, outside the 1% admission band. The cost-only re-calibration selected
  FFN 6,272 (commit `b796d6e`): 4.674717 GFLOPs/token, +0.05%. The
  published run started from random initialization at `b796d6e` the same day and completed on 2026-12-13.
  The first attempt was stopped just after update 24,000 (its last logged update is 24,130) and discarded;
  it is not part of this result and was never resumed.

## Limitations

Single seed 42. The result trails the Dense baseline on both BPB and CORE. The mid-run spikes cost roughly
17,000 updates of progress (validation BPB returned below its pre-spike best only near update 33,000), and
the cause was not isolated beyond the logged losses and gradient norms. The fused-kernel path is covered by
equivalence tests against the plain-torch chunk form for outputs and gradients.

[Run record](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/rwkv7.json) ·
[Cumulative audit](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/evidence/audits/rwkv7.json)
---
title: 2K scaling protocol
description: Common training recipe, T3 and T4 size rules, cost accounting and forecast evaluation.
---

The public design is `nextt-scale-2k-v1`. Width is always 64 times executed depth `L`; attention head dimension is 128.

- **T3 (`1.0 × 10²⁰` theoretical training FLOPs per cell)**: four executed depths (`16, 20, 28, 32`) across four families (16 planned runs). Dense, Hybrid KDA–DSA and Looped R4 are complete; Vanilla MoE is pending `#68`.
- **T4 (`2.30 × 10²⁰` theoretical training FLOPs per cell, 2.3× T3)**: three executed depths (`20, 28, 36`) across four families (12 planned runs) to bracket the shifted optimum and refine the joint fit across two compute tiers. Dense, Hybrid KDA–DSA and Looped R4 are open now; Vanilla MoE T4 unlocks once `#68` merges. If an upper boundary (such as Dense `L36`) keeps declining at T4, `L40` can be added as an optional +4 boundary extension.

| Setting | T3 / T4 shared specification |
|---|---|
| Data | Pinned ClimbMix and tokenizer, vocab 32,768, BOS best-fit packing; identical token-stream prefixes, dev 06541, validation 06542 |
| Sequence and batch | Context 2,048 for training and evaluation; 1,048,576 input tokens per update |
| Seed and shell | Seed 42 throughout, standard residual stream, no value embeddings or VE gates |
| Optimizer | Muon on block matrices, AdamW on embeddings, head and scalars, width-scaled learning rates; 40-step warmup, final 65% linear warmdown to 5% of peak |
| Evaluation | Validation every 1,000 updates, full CORE-22 every 20,000 and at the endpoint, independent final BPB over 20,971,520 tokens |

### Family definitions

Dense uses causal MHA and a ReLU² FFN of width 4d. MoE retains that first block and subsequently uses 256 routed experts (top 8) plus one shared expert, each of width d/4. Freeze routing and optimization details using dev pilots. Hybrid repeats KDA, KDA, KDA, DSA over that same expert recipe. Its token-level index uses top-256 and 4 × 128 index heads with 64 rotary dimensions. Run 512 dense burn-in updates and account for the indexer, teacher, selected edges and backward paths. The published KDA + MLA hybrid has a different fourth layer.

Looped uses the same shared MoE feed-forward recipe with weights reused across depth, full backpropagation through every loop pass, and 0.5 residual scaling inside the shared core. The published Looped T3 sweep and the open Looped T4 sweep use the four-pass fixed recursive instance **R4** (`loops = 4`, prelude-output skip injection `core_input = "prelude"`): at T4, all three primary cells (`l20-shell`, `l28`, `l36`) share the uniform `4 + core × 4 + 4` shell (`pre = 4`, `core = (L − 8) / 4`, `post = 4`) so that `L20` and `L28` match T3 `l20-shell` and `l28` exactly for cross-tier token scaling, with `decay_reference_parameters` pinned to the two-pass (`loops = 2`, `p = floor(L/8 + 0.5)`) denominator. Capacity is counted by unique weights and compute by executed passes.

### Budgets and reporting

Round the planned token count to whole updates. For Dense the leading training FLOPs per token are 72Ld² + 12SLd + 6dV (S context, V vocabulary). The three expert families charge active expert and router work instead of the dense FFN term, and Looped charges it once per execution, so Looped and MoE plan the same token count at a given depth. Confirm actual cumulative costs against the target (within 1%). Hybrid needs separate burn-in and sparse-phase proofs; both [T3](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/evidence/costs/scaling-t3-experts-20261124) and [T4](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/evidence/costs/scaling-t4-experts-20261208) operator-level proofs are published. The [T3 specification](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/configs/scaling/t3.json) and [T4 specification](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/configs/scaling/t4.json) are the machine-readable manifests; the archived dense launcher reproduces the earlier 4K run. Matching 2K implementations and cost proofs are prerequisites for reporting formal results.

The observatory estimates GPU-hours from target FLOPs divided by effective per-device throughput and 3,600 seconds per hour, plus 15% operating overhead. Eight same-model GPUs for one day use 192 GPU-hours. Pilot runs and optional extra sizes have separate budgets.

Fit validation BPB as a function of model capacity and training tokens, with shared exponents and family-specific coefficients. Track CORE-22 at the chosen sizes. If a minimum sits on a declining boundary, consider a neighboring size. Forecasts are conditional on seed 42. Pre-register all four T5 predictions before observing T5 outcomes, score them, then include those observations in the final fit. Freeze all four C200 predictions before any final run begins.

---
title: Calibration and admission
description: How a method's structure is chosen to fit the shared budget, and what admission checks before a formal run.
---

## Thresholds

| Check | Threshold |
|---|---|
| Preflight (the audited configuration) | within **±1%** of the SSSL anchor |
| Final cumulative compute of the run | within **±2%** |
| Rolling deviation during training | recorded as an anomaly above **3%** |

The thresholds are frozen before any run and never relaxed for one method.

## Calibration

```bash
python -m nexttransformer.protocol.calibrate --methods <method> --cache .agent-work/cost-cache \
    --output configs --results evidence/costs/<proof-set>
```

New stacks start at 24 layers and FFN width 6144 and search **16–32 layers** within the registered layout. If needed,
the FFN width is adjusted within **[3d, 5d]** in multiples of **128**. Among candidates within 1%, the preferred one has
the FFN closest to 6144, then the smallest absolute cost error, then the depth closest to 24, then the shallower depth.
A full candidate table is published if monotonic assumptions fail. Existing configurations keep their recorded
selection provenance.

Padding with useless computation, training on fewer input tokens, early stopping, seed shopping and selection on
formal CORE are not allowed. If the grid cannot meet the budget, the configuration is recorded as
`calibration_pending` and a revised grid is preregistered.

Calibration writes the configuration under `configs/<family>/<method>.json` and its proof under `evidence/costs/`, next
to the SSSL anchor proof. Report parameters by component (embeddings and value embeddings, mixer, FFN, routers and
residual maps), physical blocks and unfolded calls, the forward, backward, auxiliary and optimizer costs, and stage
weights.

## Admission

`nexttransformer.protocol.admission.admit_config` refuses a configuration whose proof is stale or unmatched, was made
with a different PyTorch build, has changed model or protocol hashes, contains unknown operators or missing stages,
lies more than 1% from the anchor, or violates the capacity-conservation policy below. Formal runs
(`python -m nexttransformer.train --formal`) enforce admission and a step-0 control-flow parity check automatically;
research mode records the findings instead and its runs can never be published.

## Capacity conservation and pre-training gate

Standard FLOPs accounting does not charge for idle parameters or giant token-indexed lookup tables. To preserve
architectural fairness without invalidating historical cost proofs, Dense admission enforces the additive policy
**`dense-conservation-v1`** (machine-readable constants in `nexttransformer/protocol/policy.py`), decomposing every
model via FakeTensor storage-provenance tracing into lookup parameters `P_lookup` (any parameter indexed by token
IDs or integer hashes) and compute parameters `P_compute = P_total - P_lookup`, with compute-parameter density
`rho_compute = F_matrix_per_token / P_compute`.

| Guardrail | Limit (`dense-conservation-v1`, relaxed tier) | Purpose |
|---|---|---|
| Graph-traced lookup parameters `P_lookup` | `<= 704,643,072` (`14 × 32,768 × 1,536`) | Covers `wte` plus up to 13 shell value-embedding tables; adding Engram or hashed n-gram tables is allowed by trading off shell value embeddings within the same ceiling |
| Static non-parameter buffers `M_buffers` | `<= 64 MiB` | Prevents smuggling large lookup tables via `register_buffer` |
| Compute-parameter density `rho_compute` | `>= 3.0 FLOPs/param/token` | Admits zero-attention dense stacks (`rho_compute ≈ 6.0`) and up to 2× token downsampling while blocking hidden sparse MoE, PEER, or extreme token-skipping |
| Persistent training state `M_state` | `<= 32.0 GiB` | Bounds mixed-precision weights, gradients, FP32 masters, and Muon/AdamW optimizer state |
| Step-0 control-flow parity | `<= 2%` divergence (real vs. zero input) | Catches data-dependent compute or lookup bypasses at step 0 (`--formal`); declared dynamic-depth methods (`ut_act`, `ouro`) are exempt |

In addition to the hard gates, `nexttransformer/protocol/roofline.py` implements **`roofline-aten-v1`**, a diagnostic
3D Capacity Roofline ledger on a pinned reference dense BF16 device (`989.4 TFLOP/s`, `3.35 TB/s` memory bandwidth,
ridge `295.34 FLOP/byte`, micro-batch 16) that charges full-table optimizer memory traffic with no sparse-update
exemption.

### Fast CPU pre-training check

Before spending GPU hours on a `--formal` run, verify any Dense or MoE configuration on CPU in a few seconds:

```bash
python -m nexttransformer.checks.preflight --config configs/<family>/<method>.json --control-flow
```

The same admission check runs automatically inside `python -m nexttransformer.train --formal` before training begins,
adding ~1–3 seconds to preflight.

### Pre-policy Arena entries

Two Arena entries published before `dense-conservation-v1` took effect — **`hydra`** (`1,090.5M` lookup parameters)
and **`ngram_canon_attnres`** (`1,145.8M` lookup parameters) — exceed the `704.6M` lookup ceiling. Their frozen
configurations and cost proofs remain unmodified (`legacy-pre-cap`), and both runs are kept in the
[Arena](https://interactive-active-ai.github.io/NextTransformer/#arena) as `arena-only` entries off the main Dense
leaderboard and model showcase. All new submissions must satisfy `dense-conservation-v1`.

During training, `BudgetState` tracks optimizer steps, tokens, cumulative compute and the completed evaluation events;
an incomplete run cannot be `matched`.

The PyTorch build the proofs record is **2.9.1+cu128**. The audit runs on CPU, so any machine with that build can
reproduce a proof; maintainers re-audit a new method in that environment before admitting it.

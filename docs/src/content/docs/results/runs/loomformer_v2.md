---
title: Loomformer
description: 24-layer dual-stream Loom Attention with 48-slot per-slot normalized matrix memory under the 49.152B reference protocol.
---

**Loomformer** (`loomformer_v2`) implements a 24-layer dual-stream Loom Attention architecture (`arXiv:2611.30634`) that maintains a vector control stream $x_t \in \mathbb{R}^{1536}$ alongside an expanded per-token matrix memory $M_t \in \mathbb{R}^{48 \times 128}$. Relative to the 32-slot formulation, it adds two native matrix-memory improvements—expanding the memory pool to `d_k = 48` slots and applying parameter-free per-slot RMSNorm (`perslot_mnorm = true`) prior to `MShift`/`MRead` so high-frequency write slots do not suppress cold long-range slots—together with zero-mean LayerNorm after every low-rank GELU router (`router_ln = true`) and unified parameter-free QK RMSNorm across `[content, RoPE]` heads (`unified_qk_norm = true`, scale `1.2`).

## Benchmark Results

Over 46,875 updates (49.152B input tokens, seed 42, single uninterrupted formal segment), `loomformer_v2` achieved:

- **Periodic final validation BPB**: **0.652779** (at update 46,875, 41,943,040 tokens)
- **Independent final validation BPB**: **0.649912** (train BPB **0.652101**, 20,971,520 tokens per split)
- **Final full CORE-22**: **39.11** (`39.1070`, six-checkpoint trajectory: `25.79 → 25.31 → 31.01 → 34.78 → 37.35 → 39.11`)

The calibrated formal configuration uses 24 full-attention layers (`width = 1536`, `heads = 12`, `mlp_width = 4608`, `ffn_m_width = 1856`, `last_ffn_x_width = 6464`, `d_k = 48`, `d_r = 384`, `rope_dim = 32`), **1,348,342,766** parameters, and **4.717907 GFLOPs/token** (`+0.9740%` relative to the SSSL compute anchor).

## Audit and Reproducibility

- **Read-only cumulative audit**: `evidence/audits/loomformer_v2.json` (`ok: true`, `problems: []`, `final_status: "matched"`, `budget_anomalies: 0`).
- **Configuration and original cost proof**: `configs/residual/loomformer_v2.json`, `evidence/costs/loomformer_v2-2026-12-30/`.
- The compatibility and packaging audits are in `evidence/costs/loomformer_v2-compat-2027-01-01/` and `evidence/costs/loomformer_v2-package-2027-01-01/`. The configuration points to the latter. Both audits match the original model hash, operator counts and training FLOPs per token.
- **Exported run record**: `results/runs/loomformer_v2.json` (189 periodic validations, 6 full CORE-22 evaluations, independent final BPB).

## Scope and Limitations

All results come from a single training seed (seed 42) under `nextt-reference-50b-v1`. All six CORE-22 evaluations ran with uncropped full prompts (`truncation: "none"`, `maxEvaluatedTokens: 5835`).

---
title: Flash Residuals
description: Opt-in Triton kernels and reference implementations for 16+ modern residual architectures in Dense 2K and MoE 4K training.
---

`flash_residuals` is NextTransformer's standalone, zero-reverse-dependency PyTorch and Triton library for modern residual connections. It integrates with both the **Dense 2K** (`nexttransformer.train`) and **MoE 4K** (`moe.train` / `moe.throughput`) trainers through the `--speedups` flag without modifying published method definitions or cost fingerprints.

## Design principle: configuration selects the algorithm, `--speedups` selects the implementation

- **Zero pollution of published methods**: `nexttransformer/methods/*` and `moe/methods/*` remain unchanged; all 55 Dense fingerprints, 54 golden checks, and 19 MoE audit records remain valid.
- **Formal vs. research gating**:
  - `--formal` permits **only `exact` speedups** (`nexttransformer`: `exact`, `hyper_connection`, `depth_attention`; `moe`: `exact`, `hc`, `mhc`), which reproduce reference logits and gradients bit-for-bit under deterministic attention/routing.
  - Fused BF16 `fast` kernels (`simplehc_fast`, `mhc_fast`, `hc_fast` on Dense; `hc_fast`, `mhc_fast`, `simplehc`, `ihc`, `more` on MoE) are opt-in for research training and automatically refused under `--formal`.

## Usage in Dense 2K and MoE 4K training

```bash
# Dense 2K — formal bit-exact mHC speedup (1.58x on 8× sm_80 GPUs sm_80)
torchrun --nproc_per_node 8 -m nexttransformer.train \
  --config configs/residual/mhc.json --formal --speedups exact ...

# Dense 2K — research BF16 fused SimpleHC (1.63x on 8× sm_80 GPUs sm_80)
torchrun --nproc_per_node 8 -m nexttransformer.train \
  --config configs/residual/simplehc.json --speedups exact,simplehc_fast ...

# MoE d768 — formal bit-exact HC/mHC speedup
torchrun --nproc_per_node 8 -m moe.train \
  --config moe/configs/d768-240tpp/mhc.json --formal --speedups exact ...

# MoE d768 — research BF16 fused MoRE (unlocks micro_batch=8 on 80 GiB sm_80 GPU!)
torchrun --nproc_per_node 8 -m moe.train \
  --config moe/configs/d768-240tpp/more.json --micro-batch 8 --speedups more ...
```

## Measured 8× sm_80 GPUs (`sm_80`) End-to-End Results

All values below were measured on 8× 80 GiB sm_80 GPUs (`sm_80`, PyTorch 2.9.1+cu128, Triton 3.5.1) using alternating `10 warmup + 30 timed × 2 rounds`:

| Track | Method | Speedup spec | ms/step | Speedup | Peak VRAM / GPU |
|---|---|---|---:|---:|---:|
| Dense 2K | SimpleHC | `exact,simplehc_fast` | 1563.4 → **959.2** | **1.630×** | 35.48 → **29.36 GiB** |
| Dense 2K | mHC | `exact` / `exact,mhc_fast` | 2532.6 → 1600.5 / **1120.2** | **1.582×** / **2.261×** | 41.28 → **31.71 GiB** |
| Dense 2K | HC | `exact` / `exact,hc_fast` | 2480.4 → 2026.8 / **1687.5** | **1.224×** / **1.470×** | 44.47 → **32.94 GiB** |
| MoE d768 | HC | `exact` / `hc_fast` | 1138.2 → 1109.9 / **1018.5** | 1.026× / **1.118×** | 66.17 → **63.37 GiB** |
| MoE d768 | mHC | `exact` / `mhc_fast` | 1100.4 → 1011.5 / **930.9** | **1.088×** / **1.182×** | 72.00 → **65.81 GiB** |
| MoE d768 | SimpleHC | `simplehc` | 984.6 → **921.7** | **1.068×** | 68.67 → **66.73 GiB** |
| MoE d768 | iHC (Hy4) | `ihc` | 1005.1 → **947.1** | **1.061×** | 71.48 → **68.25 GiB** |
| MoE d768 | MoRE | `more` (`mb=8` vs `mb=4` ref) | 1480.8 → **1071.6** | **1.382×** | OOM → **65.90 GiB** |

## Covered Residual Families (16+)

- **Core & deepened production kernels**: `mHC`, `SimpleHC`, `HC`, `AttnRes`, `MSAR`, `ButterflyRes`, `iHC (Hy4)`, `MoRE`.
- **Phase II focal architectures**: `Gated Residual` (Qwen3.8 / Qwen4 GR with save vs. recompute read-gate trade-off), `Single-Pass mHC` (DeepSeek V4.1 explicit cross-layer weights), and `Multi-Query Block AttnRes` (Inkling 2 `Q=1..8`, NextT raw vs. normalized values).
- **Additional planned & classic scaled ops**: `xHC` (16-read / 4-sparse-write + causal conv), `ReZero`, `LayerScale`.
- **Research residual families** (`flash_residuals.ops.research`): `mHC-lite`, `MHAR`, `Delta AttnRes`, `Dual AttnRes (DAR)`, `M3Former`, and `TPHC`.

See [`flash_residuals/README.md`](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/flash_residuals/README.md) and [`flash_residuals/benchmarks/reports/sm80.md`](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/flash_residuals/benchmarks/reports/sm80.md) for full operator APIs, standalone installation, and raw measurement archives.

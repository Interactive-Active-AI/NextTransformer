---
title: Flash Residuals
description: Opt-in Triton kernels and reference implementations for 16+ modern residual architectures in Dense 2K and MoE 4K training.
---

`flash_residuals` provides standalone PyTorch references and Triton kernels.
Dense 2K and MoE 4K trainers can enable them through `--speedups` without changing
published model definitions or cost fingerprints.

## Choose a training mode

Configuration selects the algorithm. `--speedups` selects the implementation.
Speedups are off by default. With `--formal`, choose `exact` or a subset such as
`hyper_connection` and `depth_attention` for Dense, or `hc` and `mhc` for MoE.

| Entry point | Research-only BF16 residual speedups |
|---|---|
| `nexttransformer.train` | `simplehc_fast`, `mhc_fast`, `hc_fast` |
| `moe.train`, `moe.throughput` | `hc_fast`, `mhc_fast`, `simplehc`, `ihc`, `more` |

`exact` describes the operator precision contract. Dense HC, mHC and AttnRes
replay at step 46,875 matched logits bit for bit, with differences in full gradients.
MoE HC replay with deterministic routing accumulation matched both logits and gradients.
Dense mHC losses matched in a 20-step training and resume test. MoE HC and mHC had
maximum logged loss differences of 4.77e-6 and 1.43e-5 respectively.

## Launch training from the repository root

Set `DENSE_RESOURCES` and `MOE_RESOURCES` to the prepared resource directories for
each track. Run each example separately.

```bash
# Dense mHC, formal
torchrun --nproc_per_node 8 -m nexttransformer.train \
  --config configs/residual/mhc.json --formal --speedups exact \
  --resources "$DENSE_RESOURCES" --micro-batch 4 --output runs/dense-mhc-exact

# Dense SimpleHC, research
torchrun --nproc_per_node 8 -m nexttransformer.train \
  --config configs/residual/simplehc.json --speedups exact,simplehc_fast \
  --resources "$DENSE_RESOURCES" --micro-batch 4 --output runs/dense-simplehc-fast

# MoE mHC, formal
torchrun --nproc_per_node 8 -m moe.train \
  --config moe/configs/d768-240tpp/mhc.json --formal --speedups exact \
  --resources "$MOE_RESOURCES" --output runs/moe-mhc-exact

# MoE MoRE, research
torchrun --nproc_per_node 8 -m moe.train \
  --config moe/configs/d768-240tpp/more.json --micro-batch 8 --speedups more \
  --resources "$MOE_RESOURCES" --output runs/moe-more-fast
```

## Eight-GPU training step timings

The runs use eight 80 GiB `sm_80` GPUs, PyTorch 2.9.1+cu128 and Triton 3.5.1
with 262,144 tokens per update. Paired runs alternate two rounds of 10 warmup
and 30 timed steps. Dense timings use a smoke schedule with four microbatches
per GPU. Peak memory compares the reference with the fastest variant.

MoRE achieved **1.092×** at microbatch 4. In a separate test at microbatch 8,
the reference ran out of memory and the fast path took 1,071.57 ms per update
with a 65.90 GiB peak. That gives **1.382×** against the microbatch-4 reference.

| Track | Method | Speedup spec | ms/step | Speedup | Peak VRAM / GPU |
|---|---|---|---:|---:|---:|
| Dense 2K | SimpleHC | `exact,simplehc_fast` | 1563.4 → **959.2** | **1.630×** | 35.48 → **29.365 GiB** |
| Dense 2K | mHC | `exact` / `exact,mhc_fast` | 2532.6 → 1600.5 / **1120.2** | **1.582×** / **2.261×** | 41.28 → **31.71 GiB** |
| Dense 2K | HC | `exact` / `exact,hc_fast` | 2480.4 → 2026.8 / **1687.5** | **1.224×** / **1.470×** | 44.47 → **32.94 GiB** |
| MoE d768 | HC | `exact` / `hc_fast` | 1138.2 → 1109.9 / **1018.5** | 1.026× / **1.118×** | 66.17 → **63.37 GiB** |
| MoE d768 | mHC | `exact` / `mhc_fast` | 1100.4 → 1011.5 / **930.9** | **1.088×** / **1.182×** | 72.00 → **65.81 GiB** |
| MoE d768 | SimpleHC | `simplehc` | 984.6 → **921.7** | **1.068×** | 68.67 → **66.73 GiB** |
| MoE d768 | iHC (Hy4) | `ihc` | 1005.1 → **947.1** | **1.061×** | 71.48 → **68.25 GiB** |
| MoE d768 | MoRE | `more` (microbatch 4) | 1480.8 → **1355.8** | **1.092×** | 44.87 → **41.77 GiB** |

## Covered Residual Families (16+)

- **Residual kernels**: `mHC`, `SimpleHC`, `HC`, `AttnRes`, `MSAR`, `ButterflyRes`, `iHC (Hy4)`, `MoRE`.
- **Phase II focal architectures**: `Gated Residual` (Qwen3.8 / Qwen4 GR with save vs. recompute read-gate trade-off), `Single-Pass mHC` (DeepSeek V4.1 explicit cross-layer weights), and `Multi-Query Block AttnRes` (Inkling 2 `Q=1..8`, NextT raw vs. normalized values).
- **Additional planned & classic scaled ops**: `xHC` (16-read / 4-sparse-write + causal conv), `ReZero`, `LayerScale`.
- **Research residual families** (`flash_residuals.ops.research`): `mHC-lite`, `MHAR`, `Delta AttnRes`, `Dual AttnRes (DAR)`, `M3Former`, and `TPHC`.

See [`flash_residuals/README.md`](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/flash_residuals/README.md) and [`flash_residuals/benchmarks/reports/sm80.md`](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/flash_residuals/benchmarks/reports/sm80.md) for full operator APIs, standalone installation, and raw measurement archives.

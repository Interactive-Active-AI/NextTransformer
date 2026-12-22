---
title: Flash Residuals 残差加速
description: 面向 Dense 2K 与 MoE 4K 训练的 16+ 类现代残差连接 Triton 融合算子与参考实现指南。
---

`flash_residuals` 是 NextTransformer 内置的独立、零反向依赖 PyTorch / Triton 残差算子库，通过 `--speedups` 开关无缝接入 **Dense 2K**（`nexttransformer.train`）与 **MoE 4K**（`moe.train` / `moe.throughput`），在不改动任何已发布方法源码与算力指纹的前提下显著降低残差开销与显存占用。

## 核心约定：配置选算法，`--speedups` 选实现

- **零破坏已发布方法与指纹**：`nexttransformer/methods/*` 与 `moe/methods/*` 保持原样，全部 55 个 Dense 指纹、54 个 golden 逐位校验与 19 条 MoE 审计记录全部保持有效。
- **Formal 与 Research 隔离**：
  - `--formal` 仅允许 **`exact` 逐位一致模式**（Dense：`exact` / `hyper_connection` / `depth_attention`；MoE：`exact` / `hc` / `mhc`），在确定性注意力与路由下前反向逐位等价。
  - BF16 融合 `fast` 模式（Dense：`simplehc_fast`、`mhc_fast`、`hc_fast`；MoE：`hc_fast`、`mhc_fast`、`simplehc`、`ihc`、`more`）面向研究训练按需开启，`--formal` 下自动拒绝。

## Dense 2K 与 MoE 4K 使用示例

```bash
# Dense 2K — formal 逐位一致 mHC 加速（8× sm_80 GPUs sm_80 实测 1.58x）
torchrun --nproc_per_node 8 -m nexttransformer.train \
  --config configs/residual/mhc.json --formal --speedups exact ...

# Dense 2K — 研究模式 BF16 融合 SimpleHC（8× sm_80 GPUs sm_80 实测 1.63x）
torchrun --nproc_per_node 8 -m nexttransformer.train \
  --config configs/residual/simplehc.json --speedups exact,simplehc_fast ...

# MoE d768 — formal 逐位一致 HC/mHC 加速
torchrun --nproc_per_node 8 -m moe.train \
  --config moe/configs/d768-240tpp/mhc.json --formal --speedups exact ...

# MoE d768 — 研究模式 BF16 融合 MoRE（在 80 GiB sm_80 GPU 上解锁 micro_batch=8！）
torchrun --nproc_per_node 8 -m moe.train \
  --config moe/configs/d768-240tpp/more.json --micro-batch 8 --speedups more ...
```

## 8× sm_80 GPUs（`sm_80`）真实模型端到端实测

以下数据全部在 8× 80 GiB sm_80 GPUs（`sm_80`，PyTorch 2.9.1+cu128，Triton 3.5.1）上采用交替计时（`10 预热 + 30 计时 × 2 轮`）实测：

| 赛道 | 方法 | `--speedups` | ms/step | 端到端加速 | 峰值显存 / 卡 |
|---|---|---|---:|---:|---:|
| Dense 2K | SimpleHC | `exact,simplehc_fast` | 1563.4 → **959.2** | **1.630×** | 35.48 → **29.36 GiB** |
| Dense 2K | mHC | `exact` / `exact,mhc_fast` | 2532.6 → 1600.5 / **1120.2** | **1.582×** / **2.261×** | 41.28 → **31.71 GiB** |
| Dense 2K | HC | `exact` / `exact,hc_fast` | 2480.4 → 2026.8 / **1687.5** | **1.224×** / **1.470×** | 44.47 → **32.94 GiB** |
| MoE d768 | HC | `exact` / `hc_fast` | 1138.2 → 1109.9 / **1018.5** | 1.026× / **1.118×** | 66.17 → **63.37 GiB** |
| MoE d768 | mHC | `exact` / `mhc_fast` | 1100.4 → 1011.5 / **930.9** | **1.088×** / **1.182×** | 72.00 → **65.81 GiB** |
| MoE d768 | SimpleHC | `simplehc` | 984.6 → **921.7** | **1.068×** | 68.67 → **66.73 GiB** |
| MoE d768 | iHC (Hy4) | `ihc` | 1005.1 → **947.1** | **1.061×** | 71.48 → **68.25 GiB** |
| MoE d768 | MoRE | `more`（`mb=8` 对比 `mb=4` ref） | 1480.8 → **1071.6** | **1.382×** | OOM → **65.90 GiB** |

## 覆盖算子族（16+）

- **核心与深化生产算子**：`mHC`、`SimpleHC`、`HC`、`AttnRes`、`MSAR`、`ButterflyRes`、`iHC (Hy4)`、`MoRE`。
- **Phase II 重点实验架构**：`Gated Residual`（Qwen3.8 / Qwen4 GR，含读门保存 vs 重算显存权衡）、`Single-Pass mHC`（DeepSeek V4.1 显式跨层权重传递）、`Multi-Query Block AttnRes`（Inkling 2 多查询 `Q=1..8`，支持 NextT 原始值与 Inkling 2 归一化值双口径）。
- **新增规划与经典缩放算子**：`xHC`（16 路读 / 4 路稀疏写 + 因果卷积）、`ReZero`、`LayerScale`。
- **6 个研究型残差算子**（`flash_residuals.ops.research`）：`mHC-lite`、`MHAR`、`Delta AttnRes`、`Dual AttnRes (DAR)`、`M3Former`、`TPHC`。

完整 API、独立安装方式与原始实测 JSON 详见 [`flash_residuals/README.md`](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/flash_residuals/README.md) 与 [`flash_residuals/benchmarks/reports/sm80.md`](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/flash_residuals/benchmarks/reports/sm80.md)。

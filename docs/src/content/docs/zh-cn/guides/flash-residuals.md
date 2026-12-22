---
title: Flash Residuals 残差加速
description: 面向 Dense 2K 与 MoE 4K 训练的 16+ 类现代残差连接 Triton 融合算子与参考实现指南。
---

`flash_residuals` 提供独立的 PyTorch 参考实现和 Triton 内核。Dense 2K 和 MoE 4K 训练都可通过 `--speedups` 启用加速。已发布方法的模型定义与算力指纹保持原样。

## 选择训练模式

配置决定算法，`--speedups` 选择实现。默认关闭加速。`--formal` 只接受 `exact` 或其子集，例如 Dense 的 `hyper_connection` 和 `depth_attention`，以及 MoE 的 `hc` 和 `mhc`。

| 训练入口 | 仅供研究使用的 BF16 残差加速项 |
|---|---|
| `nexttransformer.train` | `simplehc_fast`、`mhc_fast`、`hc_fast` |
| `moe.train`、`moe.throughput` | `hc_fast`、`mhc_fast`、`simplehc`、`ihc`、`more` |

`exact` 指算子级的精度约定。Dense 第 46,875 步的 HC、mHC 和 AttnRes 回放中，logits 逐位相同，完整梯度存在差异。MoE HC 在确定性路由累加下回放，logits 和梯度均逐位相同。Dense mHC 的 20 步训练和恢复实验中，损失逐位相同。MoE HC 和 mHC 的最大已记录损失差分别为 4.77e-6 和 1.43e-5。

## 从仓库根目录启动训练

先将 `DENSE_RESOURCES` 和 `MOE_RESOURCES` 分别设为两条赛道准备好的资源目录。以下各命令独立运行。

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

## 八卡端到端计时

使用 8 张 80 GiB `sm_80` GPU、PyTorch 2.9.1+cu128 和 Triton 3.5.1，每步处理 262,144 个 token。配对测试交替运行两轮，每轮预热 10 步并计时 30 步。Dense 的计时使用短测配置，每卡累积 4 个微批次。显存列比较参考实现和最快实现。

MoRE 在微批量为 4 时加速 **1.092×**。另一次测试中，参考实现在微批量为 8 时显存不足，快速实现每步耗时 1,071.57 毫秒，峰值为 65.90 GiB。与微批量为 4 的参考实现相比，加速为 **1.382×**。

| 赛道 | 方法 | `--speedups` | ms/step | 端到端加速 | 峰值显存 / 卡 |
|---|---|---|---:|---:|---:|
| Dense 2K | SimpleHC | `exact,simplehc_fast` | 1563.4 → **959.2** | **1.630×** | 35.48 → **29.365 GiB** |
| Dense 2K | mHC | `exact` / `exact,mhc_fast` | 2532.6 → 1600.5 / **1120.2** | **1.582×** / **2.261×** | 41.28 → **31.71 GiB** |
| Dense 2K | HC | `exact` / `exact,hc_fast` | 2480.4 → 2026.8 / **1687.5** | **1.224×** / **1.470×** | 44.47 → **32.94 GiB** |
| MoE d768 | HC | `exact` / `hc_fast` | 1138.2 → 1109.9 / **1018.5** | 1.026× / **1.118×** | 66.17 → **63.37 GiB** |
| MoE d768 | mHC | `exact` / `mhc_fast` | 1100.4 → 1011.5 / **930.9** | **1.088×** / **1.182×** | 72.00 → **65.81 GiB** |
| MoE d768 | SimpleHC | `simplehc` | 984.6 → **921.7** | **1.068×** | 68.67 → **66.73 GiB** |
| MoE d768 | iHC (Hy4) | `ihc` | 1005.1 → **947.1** | **1.061×** | 71.48 → **68.25 GiB** |
| MoE d768 | MoRE | `more`（微批量为 4） | 1480.8 → **1355.8** | **1.092×** | 44.87 → **41.77 GiB** |

## 覆盖算子族（16+）

- **残差算子**：`mHC`、`SimpleHC`、`HC`、`AttnRes`、`MSAR`、`ButterflyRes`、`iHC (Hy4)`、`MoRE`。
- **Phase II 重点实验架构**：`Gated Residual`（Qwen3.8 / Qwen4 GR，含读门保存 vs 重算显存权衡）、`Single-Pass mHC`（DeepSeek V4.1 显式跨层权重传递）、`Multi-Query Block AttnRes`（Inkling 2 多查询 `Q=1..8`，支持 NextT 原始值与 Inkling 2 归一化值双口径）。
- **新增规划与经典缩放算子**：`xHC`（16 路读 / 4 路稀疏写 + 因果卷积）、`ReZero`、`LayerScale`。
- **6 个研究型残差算子**（`flash_residuals.ops.research`）：`mHC-lite`、`MHAR`、`Delta AttnRes`、`Dual AttnRes (DAR)`、`M3Former`、`TPHC`。

完整 API、独立安装方式与原始实测 JSON 详见 [`flash_residuals/README.md`](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/flash_residuals/README.md) 与 [`flash_residuals/benchmarks/reports/sm80.md`](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/flash_residuals/benchmarks/reports/sm80.md)。

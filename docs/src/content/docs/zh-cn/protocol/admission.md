---
title: 校准与准入
description: 如何选择方法的结构以符合共同预算，以及正式运行前准入要检查什么。
---

:::note
协议以[英文版](../../../protocol/admission/)为准；中文版仅便于阅读。
:::

## 阈值

| 检查 | 阈值 |
|---|---|
| 预检（经过审计的配置） | 与 SSSL 锚点相差 **±1%** 以内 |
| 运行结束时的累计算力 | **±2%** 以内 |
| 训练中的滚动偏差 | 超过 **3%** 时记为异常 |

阈值在任何运行开始之前就已冻结，不会为某个方法放宽。

## 校准

```bash
python -m nexttransformer.protocol.calibrate --methods <method> --cache .agent-work/cost-cache \
    --output configs --results evidence/costs/<proof-set>
```

新的结构从 24 层、FFN 宽度 6144 开始，在登记的布局内搜索 **16–32 层**。如有需要，FFN 宽度在 **[3d, 5d]** 范围内以 **128**
的倍数调整。在相差 1% 以内的候选中，优先选择 FFN 最接近 6144 的，其次是绝对成本误差最小的，再次是深度最接近 24 的，最后是更浅的。
若单调性假设不成立，会公开完整的候选表。已有配置保留其记录在案的选择依据。

不允许用无用计算填充、用更少的输入 token 训练、提前停止、挑选随机种子，或用正式 CORE 做选择。如果网格无法满足预算，该配置记为
`calibration_pending`，并预先登记修订后的网格。

校准把配置写入 `configs/<family>/<method>.json`，把证明写入 `evidence/costs/`，与 SSSL 锚点证明放在一起。需按组件报告参数量（嵌入和
value embedding、mixer、FFN、路由器和残差映射）、物理块数和展开后的调用次数、前向、反向、辅助和优化器成本，以及各阶段权重。

## 准入

`nexttransformer.protocol.admission.admit_config` 会拒绝以下配置：证明已过期或不匹配、由不同的 PyTorch 构建生成、模型或协议哈希已改变、
包含未知算子或缺失阶段、与锚点相差超过 1%，或违反下述容量守恒策略。正式运行（`python -m nexttransformer.train --formal`）会自动执行准入检查与第 0 步控制流一致性校验；研究模式只记录这些问题，其运行永远不能发布。

## 容量守恒与训前预检门禁

标准 FLOPs 核算不对闲置参数或超大词表查表计费。为在不破坏任何历史成本证明指纹的前提下守住架构对比的公平性，Dense 准入叠加了
**`dense-conservation-v1`** 策略（机器可读常量位于 `nexttransformer/protocol/policy.py`），通过 FakeTensor 存储来源追踪将模型参数
精确拆分为查表参数 `P_lookup`（所有由 token ID 或整型哈希索引的参数）与计算参数 `P_compute = P_total - P_lookup`，并计算参数密度
`rho_compute = F_matrix_per_token / P_compute`。

| 门禁项 | 阈值（`dense-conservation-v1`，宽松档） | 作用 |
|---|---|---|
| 图追踪查表参数 `P_lookup` | `<= 704,643,072`（`14 × 32,768 × 1,536`） | 覆盖 `wte` 与最多 13 张外壳 value embedding 表；若加入 Engram 或哈希 n-gram 查表，可通过删减外壳 value embedding 在同一上限内置换 |
| 静态非参数缓冲 `M_buffers` | `<= 64 MiB` | 防止通过 `register_buffer` 夹带超大查表 |
| 计算参数密度 `rho_compute` | `>= 3.0 FLOPs/param/token` | 允许零注意力纯稠密栈（`rho_compute ≈ 6.0`）与最高 2× token 下采样，拦截隐蔽稀疏 MoE、PEER 或极端跳 token 结构 |
| 持久训练状态 `M_state` | `<= 32.0 GiB` | 限制混合精度权重、梯度、FP32 主副本与 Muon/AdamW 优化器状态总量 |
| 第 0 步控制流一致性 | 真实输入与零输入偏差 `<= 2%` | 在 `--formal` 第 0 步拦截数据依赖的算力/查表绕过；显式声明的动态深度方法（`ut_act`、`ouro`）豁免 |

除硬门禁外，`nexttransformer/protocol/roofline.py` 还提供诊断性的 3D 容量 Roofline 账本 **`roofline-aten-v1`**，在锁定参考 BF16 设备
（`989.4 TFLOP/s` 算力、`3.35 TB/s` 显存带宽、拐点 `295.34 FLOP/byte`、micro-batch 16）上按全表优化器读写计费（不给稀疏更新豁免）。

### 快速 CPU 训前预检

在投入 GPU 跑 `--formal` 正式训练前，可在 CPU 上用数秒完成 Dense 或 MoE 配置的一键合规预检：

```bash
python -m nexttransformer.checks.preflight --config configs/<family>/<method>.json --control-flow
```

`python -m nexttransformer.train --formal` 启动前也会自动运行同一套准入预检，额外耗时仅约 1–3 秒。

### 规则生效前的历史 Arena 条目

在 `dense-conservation-v1` 生效前发布的两项 Arena 条目——**`hydra`**（查表参数 `1,090.5M`）与 **`ngram_canon_attnres`**（查表参数 `1,145.8M`）——超出 `704.6M` 查表上限。它们的冻结配置与成本证明保持不变（标记为 `legacy-pre-cap`），运行记录则保留在[竞技场](https://interactive-active-ai.github.io/NextTransformer/#arena)作为 `arena-only` 展示，不再进入主模型排行榜与图谱。所有新提交均须满足 `dense-conservation-v1`。

训练过程中，`BudgetState` 跟踪优化器步数、token 数、累计算力和已完成的评测事件；不完整的运行不可能是 `matched`。

证明记录的 PyTorch 构建是 **2.9.1+cu128**。审计在 CPU 上运行，因此任何装有该构建的机器都能复现证明；维护者会在该环境中重新审计新方法，然后再准入。

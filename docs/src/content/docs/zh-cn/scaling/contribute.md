---
title: 参与 T3 与 T4 研究
description: 选择计划点、核对实现与成本，并提交可复核的记录。
---

在[观测站](../../../../#scaling)切换 `T3` 或 `T4` 选择家族与深度，并下载对应配置清单（[T3](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/configs/scaling/t3.json) 或 [T4](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/configs/scaling/t4.json)）。例如 `dense-T4-L28` 为 28 层、宽 1,792、14 个头，在 `2.30 × 10²⁰` FLOPs 预算下计划训练 27,216 步（约 28.54B tokens）。

## 四个家族的参考代码与开放状态

[网站的 Contribute 入口](../../../../#contribute)列出 T4 单元的训练配置、成本证明和协作 issue。认领前请先查看是否已有协作 issue。已发布结果的单元会从列表中移除。

| 家族 | 可复用的代码与配置 | 当前 T3 与 T4 状态 |
| --- | --- | --- |
| Vanilla Dense | [全注意力骨干](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/models/backbone.py) · [T4 配置（`t4_dense_l*.json`）](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/configs/scaling) | T3 四点已全部发布。**T4 已开放**（`dense-T4-L20`、`L28`、`L36`），直接复用 `nexttransformer.scaling.train`。 |
| Vanilla MoE | [T4 L20 配置](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/configs/scaling/t4_moe_l20.json) · [`train_moe`](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/scaling/train_moe.py) · [Megatron-Core](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/moe_layer.py) · [T4 成本证明](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/evidence/costs/scaling-t4-experts-20261208) | T3 四个深度的结果已在 [PR #116](https://github.com/Interactive-Active-AI/NextTransformer/pull/116) 发布。**T4 已开放认领**，三个单元为 `moe-T4-L20`、`moe-T4-L28`、`moe-T4-L36`。 |
| Hybrid（以 KDA–DSA 为例） | [`KdaDsaGroup`](../../../../#contribute?cell=kda-dsa-T4-L20) · [T4 配置（`t4_kda_dsa_l*.json`）](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/configs/scaling) · [T4 成本证明](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/evidence/costs/scaling-t4-experts-20261208) | T3 四点（[#86](https://github.com/Interactive-Active-AI/NextTransformer/issues/86)）与 T4 全部三点（`kda-dsa-T4-L20`、`L28`、`L36`，[#120](https://github.com/Interactive-Active-AI/NextTransformer/issues/120)）均已发布，基于 `nexttransformer.scaling.expert_train` 与两阶段算子级成本证明。 |
| Looped | [T4 R4 配置](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/configs/scaling/looped_r4_t4) · [T4 启动脚本](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/launch/scaling/looped_r4_t4.sh) · [专家并行训练器](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/scaling/train_moe.py) | T3 四个主尺度 R4 与两组对照均已发布（[#99](https://github.com/Interactive-Active-AI/NextTransformer/issues/99)）。T4 三个主尺度 R4（`looped-T4-L20` 对应 `l20-shell`、`L28`、`L36`）及 `l32` 中间点均已发布；其余壳层对照仍可补充。 |

### 在 CPU 上运行示例

在仓库根目录[安装项目依赖](../../getting-started/installation/)后运行：

```sh
NANOCHAT_DTYPE=float32 OMP_NUM_THREADS=1 python -m nexttransformer.scaling.reference_blocks
```

示例用合成输入对已有的 Dense、固定递归基准模型以及三个专家家族执行前向和反向。MoE 的小例子从 8 个专家中选 2 个；Looped 与 Hybrid 在各自结构之上放同一个路由模块，并在整个栈的最底层保留一个稠密层。KDA–DSA 会分别运行预热和稀疏阶段。正式实验还需要对应训练器、成本核算和吞吐实测。

## 认领与提交

1. 在 [2K 扩展协作 issue](https://github.com/Interactive-Active-AI/NextTransformer/issues/new?template=scaling_cell.yml) 标注配置编号（如 `dense-T4-L28`、`kda-dsa-T4-L20`、`looped-T4-L36`）、想参与的工作及可用资源。安排算力前，与维护者确认实现和证明。
2. 按 [2K 协议](../protocol/)核对各家族的内核、数据前缀、显存、恢复行为与阶段成本，区分规划吞吐和实测吞吐。
3. 正式运行锁定经核对的实现、配置、证明与数据指纹，固定 seed 42，完整保留计划中的评测。记录独立最终 BPB、完整 CORE-22、实际 tokens 与累计 FLOPs，并附检查点和来源链接。
4. 在 PR 正文用 `Closes #N` 指向对应的协作 issue，记录合并后认领即自动关闭。若该 issue 还认领了本 PR 未交付的配置，改写 `Part of #N`，保留 issue 给其余部分。

也可参与拟合分析、审计和已发布模型的额外评测。T5 与 C200 将在 T3、T4 终点汇总并完成事前预测登记后开放。

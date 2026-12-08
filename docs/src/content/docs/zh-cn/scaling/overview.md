---
title: 固定算力下的规模扩展
description: 从 T3 与 T4 开始比较四个架构家族，先登记预测，再用独立训练检验。
---

给定相同的训练算力，每个家族应该选多大的模型、读多少 tokens？2K 研究从 **T3**（**10²⁰ FLOPs**，四深度 `16/20/28/32`）起步，现已开放 **T4**（**2.30 × 10²⁰ FLOPs**，三深度 `20/28/36`），在两档算力上共同比较四个架构家族。

| 家族 | 研究对象 |
|---|---|
| Vanilla Dense | 各层独立的全注意力与稠密 FFN |
| Vanilla MoE | 全注意力与按 token 激活的专家容量 |
| Hybrid | 线性注意力与稀疏检索注意力交替 |
| Looped | 权重在深度上复用 |

家族指的是一条设计轴，T3 与 T4 每条轴各以一个公开实例展开：Hybrid 以 KDA–DSA 为例，每三层 KDA 接一层 DSA；Looped 以固定递归结构为例，当前已发布和开放的是四圈 R4 实例（`4 + core × 4 + 4` 壳层，`core_input="prelude"`）。用设计轴命名，是为了后续阶段引入同族其他实例时不必再改家族名。

四个家族中有三个共用 Vanilla MoE 的前馈配方：首层保持稠密，其后为 256 个宽 d/4 的路由专家，每 token 选 8 个，另加 1 个共享专家。只有 Vanilla Dense 各层都用稠密 FFN。固定前馈这一侧，是为了让 Vanilla MoE、Hybrid 与 Looped 之间的差异能被读作注意力或权重复用带来的差异，而不是专家容量的差异。

[观测站](https://interactive-active-ai.github.io/NextTransformer/#scaling)可切换查看 T3 与 T4 各尺寸配置及硬件预算。[T3 配置清单](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/configs/scaling/t3.json)（`1.0 × 10²⁰` FLOPs，深度 16/20/28/32）与 [T4 配置清单](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/configs/scaling/t4.json)（`2.3 × 10²⁰` FLOPs，深度 20/28/36）提供机器可读设计。

## 阶段顺序

T3 扫描第一档的尺寸曲线（Dense、Hybrid KDA–DSA 与 Looped R4 均已完成，Vanilla MoE 待 `#68` 合并）。**T4（`2.30 × 10²⁰` FLOPs）现已向 Vanilla Dense、Hybrid KDA–DSA 与 Looped R4 开放**（Vanilla MoE T4 将在 `#68` 合并后开放认领），用于在两档算力上完善联合拟合。T5（`1.06 × 10²¹` FLOPs）检验基于 T3 与 T4 全部终点事前登记的预测；先给 T5 预测打分，再锁定四家的最终预测，在 C200 做独立盲测。

历史 [4K Dense 记录](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/scaling/runs/dense_200b.json)提供算力参照。新 2K 拟合只接收本协议下的质量观测。详见[协议](../protocol/)与[参与方式](../contribute/)。

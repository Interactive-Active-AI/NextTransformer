---
title: 版本与标识符
description: 记录中保存的协议和竞技场标识符，以及它们如何变更。
---

:::note
协议以[英文版](../../../protocol/versions/)为准；中文版仅便于阅读。
:::

| 名称 | 数据中保存的标识符 | 含义 |
|---|---|---|
| Reference Protocol v1 · 50B | `nextt-reference-50b-v1` | 本节各页描述的训练契约 |
| Cost ledger v2 | `reference-aten-math-v2` | [算力核算](../compute/)中的算子级核算 |
| Arena Protocol v1 | `arena-v1` | 自动研究参赛作品的规则，直到 `arena-v2` |
| Arena Protocol v2 | `arena-v2` | Arena Protocol v1 加上 `arena-only` 状态：参赛作品在竞技场展示，但不在排行榜上排名 |
| Dense Conservation Policy v1 | `dense-conservation-v1` | 叠加于 `nextt-reference-50b-v1` 之上的 Dense 准入容量守恒策略（查表上限、计算密度下限、训练状态上限与第 0 步控制流校验），不改变已有协议指纹 |
| MoE Conservation Policy v1 | `moe-conservation-v1` | 叠加于 `nextt-moe-v1` 之上的 MoE 准入容量守恒策略（严格禁用 value embedding 与额外查表、限制总容量与状态膨胀及第 0 步控制流校验） |
| 3D Capacity Roofline v1 | `roofline-aten-v1` | 基于锁定参考 BF16 设备的诊断性三维容量 Roofline 账本（计算 + 访存 + 持久状态容量） |

协议标识符是协议 SHA-256 指纹的一部分，每个配置和运行记录都携带该指纹；因此已有协议的标识符永远不会改变。网站和文档显示的是展示名称。

任何受控值的改变都会定义一个新协议，带有新的标识符和指纹。运行、证明和竞技场卡片保留它们创建时的版本，永远不会被改写。文档可以重新组织，而不改变协议。

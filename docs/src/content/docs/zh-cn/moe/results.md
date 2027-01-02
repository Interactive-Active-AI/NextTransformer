---
title: MoE 结果
description: 按训练预算查看 MoE 榜单、学习曲线、任务分数和模型配置。
---

在观测站的 Leaderboard、Results 和 Model atlas 中可以切换 Dense 与 MoE。MoE 主榜按 240 TPP 的两个档位分别排名。

## d768 · 240 TPP

240 TPP · 53,686 updates · 14.07B tokens

[Final BPB ↓](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp&metric=bpb) · [MoE-CORE ↑](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp&metric=core) · [曲线与任务分数](https://interactive-active-ai.github.io/NextTransformer/#results?track=d768-240tpp) · [模型配置](https://interactive-active-ai.github.io/NextTransformer/#atlas?track=d768-240tpp)

## d1024 · 240 TPP

240 TPP · 64,973 updates · 34.06B tokens

[Final BPB ↓](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp&metric=bpb) · [MoE-CORE ↑](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp&metric=core) · [曲线与任务分数](https://interactive-active-ai.github.io/NextTransformer/#results?track=d1024-240tpp) · [模型配置](https://interactive-active-ai.github.io/NextTransformer/#atlas?track=d1024-240tpp)

## d768

Marin 原始参考预算 · 16,875 updates · 4.42B tokens

[Final BPB ↓](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768&metric=bpb) · [MoE-CORE ↑](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768&metric=core) · [曲线与任务分数](https://interactive-active-ai.github.io/NextTransformer/#results?track=d768) · [模型配置](https://interactive-active-ai.github.io/NextTransformer/#atlas?track=d768)

## d1024

Marin 原始参考预算 · 16,080 updates · 8.43B tokens

[Final BPB ↓](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024&metric=bpb) · [MoE-CORE ↑](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024&metric=core) · [曲线与任务分数](https://interactive-active-ai.github.io/NextTransformer/#results?track=d1024) · [模型配置](https://interactive-active-ai.github.io/NextTransformer/#atlas?track=d1024)

各预算默认按六源宏平均 Final BPB 从低到高排名，也可选择按独立终评的 11 项 MoE-CORE 从高到低排名。训练曲线展示计划内评测和抽样验证。原始记录与审计可从模型卡打开。

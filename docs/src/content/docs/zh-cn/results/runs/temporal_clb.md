---
title: Temporal-CLB
description: Temporal-CLB 在 49.152B token 协议下的训练、审计和评测结果。
---

[Temporal-CLB](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/methods/temporal_clb/__init__.py)（`temporal_clb`）共包含 1,346,589,768 个参数，采用 23 层完整注意力骨干，前馈层宽度为 5,760。在跨层深度维度上，每个 token 维护 8 条残差流（`G=24`、`Dh=64`、`rank_h=64`），通过严格马尔可夫、零 `x0`、纯有理闭环 Cayley `SO(8)` 旋转、非对称零曲率有理阻尼 `gamma(u) in (0.32, 1.12)`、3 角色 Q/K/V 读出以及精确解析可逆反演（`anchor_every=2`）进行跨层工作记忆演化；在子层内部，通过零初始化 4-tap 严格因果深度卷积（Canon-A 位于注意力读出、Canon-B 位于值嵌入和 RoPE 之前的 Q/K/V 投影、Canon-C 位于 MLP 读出、Canon-D 位于 MLP 隐藏激活之前）注入局部时序混合，同时保持外层可逆 `SO(8)` 状态转移完整不变。

## 训练和评测

本次正式训练使用随机种子 42、2,048 token 上下文和每次更新 1,048,576 个 token 的全局批量（8 rank、`micro_batch=8`、`accumulation=8`、`--speedups exact`），在单段无中断训练中完成全部 46,875 次更新（0 次恢复）。累计计算量相对 SSSL 锚点为 **-0.1161%**（`4.6670 GFLOPs/token`），第 0 步控制流一致性审计 `relative_diff = 0.0`，预算异常为 0，第 500 步后最大梯度范数为 `0.5050`。

共完成 189 次周期验证和 6 次完整 22 任务 CORE 评测。最后一次周期验证的 BPB 为 **0.653781**（相对 Dense 基线 `-0.013391`，相对 `clean_clb` `-0.001055`）。独立最终验证在 20,971,520 个 token 上测得 **0.650941** BPB（训练集为 **0.653312** BPB）。最终 CORE ×100 为 **36.7368**（6 个检查点均值 CORE ×100 为 **30.6337**）。CORE 提示词未截断、未设置长度上限，最长实测输入为 5,835 个 token。

## 证据和局限

只读累计审计 `evidence/audits/temporal_clb.json`（`ok: true`、`problems: []`、`final_status: "matched"`）与完整运行记录 `results/runs/temporal_clb.json`、模型卡 `results/methods/temporal_clb.json` 以及标定算力凭证 `evidence/costs/temporal_clb-2026-12-26/` 完全匹配。结果来自单个随机种子（seed 42），无法估计不同训练种子之间的波动。

---
title: Final BPB 与 CORE
description: 在相同训练预算下比较架构，并用运行记录复算 Dense CORE-22 的加权分和等权分。
---

在[排行榜](../leaderboard/)选择适合研究问题的指标。只在**同一训练预算内**比较，排名使用舍入前的分数。

| 想回答的问题 | Dense 49.152B 榜单 | 应关注的结果 |
|---|---|---|
| 哪种架构对留出文本的预测更好？ | [Final BPB ↓](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=bpb) · 默认 | 第 46,875 步独立终评的验证集每字节比特数，同时核对训练算力 |
| 哪个模型更适合下游应用？ | [CORE-22 ↑](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=core) | 先看加权总分，再核对目标任务的得分与提示长度 |
| 怎样核对最初发布的成绩？ | [等权 CORE-22 ↑](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=equal) | 运行记录中 22 项中心化得分的算术平均值 |

[MoE](../../moe/results/) 在各自预算内按六个数据源全量终评的宏平均 Final BPB 或 11 项终评的 MoE-CORE 排名。下文的权重只适用于 49.152B Dense 主榜。按[竞技场规则](../../arena/rules/)，符合条件的参赛作品只参与主榜 CORE 排名，`arena-only` 作品仅在竞技场展示。

## 同一步的两次 BPB 测量

以 [Dense Baseline](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/dense_full.json) 为例，周期验证曲线的末点是 **0.667172**，覆盖 41,943,040 个 token。独立终评在验证集上测得 **0.664460**，覆盖 20,971,520 个 token。BPB 榜只使用后者，即 `finalBpb`。缺少这次测量的记录没有 BPB 名次。

开发时用训练损失或 [dev 划分](../../protocol/data-and-evaluation/) 筛选候选方案。验证集和下游任务留给正式运行。

## 加权 CORE-22

主榜采用[讨论 #159](https://github.com/Interactive-Active-AI/NextTransformer/discussions/159) 的固定权重（λ = 0.5）。每项任务的准确率减去该任务的基线，再除以相对基线可提升的空间。准确率和基线都按小数代入，中心化后的负值保留。

```text
centered_i = (accuracy_i − baseline_i) / (1 − baseline_i)
weight_i   = 0.5 / 22 + 0.5 × reliability_i
CORE-22    = 100 × Σ (weight_i × centered_i)
```

[22 项百分比权重](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/evaluation/core-22-weights.json)已经包含这次混合。所有方法共用一张表，BPB 和后续提交的成绩均不改变权重。[运行记录](../records/)保留原始等权 `core` 和逐任务分数。

<details>
<summary>可靠性权重如何标定</summary>

1. 取 45 条使用原始 2,048-token 截断策略的非基线运行。标定时，在每个检查点将两种 HellaSwag 提示的中心化得分取平均，得到 21 个任务族。
2. 在第 16k、24k、32k 步，计算中心化分数与前后各 8k 步两次分数均值的绝对差。每个任务族取这 135 项差值的中位数，记作 `j`，单位为分。
3. 21 个 `j` 的中位数为 `τ`，约 1.34175 分。设题量为 `n`、基线为 `b`，多答对一题带来的分数变化为 `d = 100 / (n × (1 − b))`。
4. 将各任务族的 `1 / (τ² + j² + d²)` 归一化到总和为 1。将 HellaSwag 的份额平分给两种提示，再与等权方案各取一半。

每次移除一个任务族，在 1,653 对方法中，有 149 对可能在某次移除后互换次序，等权方案下为 192 对。这项回顾性检查和混合比例的选择用的是同一批 58 条记录。训练曲线的波动也可能来自学习过程。分差较小时，换随机种子或[提示截断策略](../../protocol/data-and-evaluation/)都可能改变次序。

</details>

## 复算 Dense Baseline

在仓库根目录运行以下代码。同一个检查点的加权分为 **35.2154**，等权分为 **33.0952**。

```python
import json
from pathlib import Path
from nexttransformer.evaluation.scoring import weighted_core

run = json.loads(Path("results/runs/dense_full.json").read_text())
event = next(e for e in run["taskEvaluations"] if e["step"] == 46875)
equal = next(e["value"] for e in run["core"] if e["step"] == 46875)
print(f'{run["finalBpb"]:.6f} {100 * weighted_core(event["centered"]):.4f} {100 * equal:.4f}')
```

运行 `python -m nexttransformer.export_run --summary` 比较主榜上的 Dense 方法。加上 `--metric core` 或 `--metric equal` 可切换排名方式。

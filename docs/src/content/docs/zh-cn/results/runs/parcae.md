---
title: Parcae（谱约束对角注入）
description: 单段正式运行、稳定性审计，以及诚实的对比：Parcae 的终点成绩低于 Dense 基线与最强的已发布循环对照，高于六个已发布的循环方法。
---

在第 46,875 次更新（49.152B 输入 tokens，种子 42）时，Parcae 的**独立最终训练 BPB 为 0.681032**，**独立最终验证
BPB 为 0.679147**，**CORE ×100 为 31.1908**（0.311908）。终点周期验证 BPB 为 0.681856。运行为单段，8 个 rank、
每卡 microbatch 4、梯度累积 16 次；以退出码 0 结束，无重启、无人工干预。189 次验证事件与六次完整 CORE-22 评测全部
齐备，只读累计审计复现了全部聚合分数，无任何问题。

## 诚实对比（阴性结果）

Parcae **没有**超过最强的已发布对照。其终点 CORE（31.1908）与周期验证 BPB（0.681856）低于 Dense 基线
`dense_full`（33.0952 / 0.667172）、Fixed Recursive（32.4469 / 0.678398）、Hyperloop（32.1385 / 0.676524）与
LoopFormer-Fixed2（32.03，历史 native 赛道）。在这两项指标上，Parcae 均高于六个已发布的循环方法：UT-ACT
（30.07 / 0.6894）、MoR（30.37 / 0.6838）、Circle Loop（28.97 / 0.6912）、Ouro（27.70 / 0.7075）、Huginn
（27.26 / 0.7036）与 DeepLoop（25.45 / 0.7172）。MoR、Circle Loop 与 LoopFormer-Fixed2 为历史 native 赛道运行，
其余对照与参考协议一致。本方法的贡献是一个由构造保证收缩、训练干净且可复现的循环机制，而不是相对最强对照的
分数改进。本文不作任何优越性声明。

| 方法 | 终点周期验证 BPB ↓ | 终点 CORE ×100 ↑ |
|---|---:|---:|
| Dense 基线（`dense_full`） | 0.667172 | 33.0952 |
| Fixed Recursive | 0.678398 | 32.4469 |
| Hyperloop | 0.676524 | 32.1385 |
| **Parcae** | **0.681856** | **31.1908** |

所有行均使用种子 42、2,048-token 上下文与同一 49.152B-token 协议；BPB 越低越好，CORE 越高越好。独立最终验证 BPB
的排序相同：`dense_full` 0.664460、Hyperloop 0.673829、Fixed Recursive 0.675701、Parcae 0.679147。相对 Dense 基线，
Parcae 的终点 CORE 低 1.90 分，周期验证 BPB 高 0.01468。

CORE 轨迹（各计划事件的完整 CORE-22 聚合）：

| 更新步数 | 8,000 | 16,000 | 24,000 | 32,000 | 40,000 | 46,875 |
|---|---:|---:|---:|---:|---:|---:|
| CORE | 0.200388 | 0.225396 | 0.235164 | 0.266953 | 0.303131 | 0.311908 |

## 协议与稳定性审计

运行严格遵循冻结的 Dense 协议：2,048-token 上下文、每次更新 1,048,576 tokens、46,875 次更新、Muon + AdamW 调度、
189 次验证事件与六次完整 CORE-22 事件。CORE 使用参考评测路径、无截断（完整提示词；实际评分的最长输入为 5,835
tokens）。

稳定性审计干净：全程最大梯度范数为 **7.124，出现在第 20 步**（预热期）；预热后没有梯度范数超过 10（第 500 步之后
的最大值为 6.752）。无 NaN、显存溢出或 NCCL 故障，无重启。累计算力相对 SSSL 锚点为 **−0.8485%**，在 2% 容差内，
且每次更新都与准入凭证一致，预算异常为零。峰值显存 32.2 GiB，共使用 578.6 GPU 小时。

## 溯源

训练源码为冻结的 fork 修订 `9c88ce4d`（分支 `limezc/feat-parcae-plugin`），另加在正式 CUDA torch 构建
（2.9.1+cu128）下完成的本地仅验证性成本复审 `322bc974`。准入最初因 CPU 与 CUDA 的 torch 标识不一致（2.9.1 对
2.9.1+cu128）而失败；复审复现了**逐位一致**的每 token FLOPs（4.632754509602244 GFLOPs）、参数量（1,011,355,834）
与模型哈希，仅记录的 torch 标识与审计耗时不同——代码、配置结构与数值均未改变。只读审计与导出在本地提交为
`f91e330`。PR 审阅合并前已在 `2.9.1+cu128` 环境下对 `evidence/costs/parcae-20261215/` 与
`configs/looped/parcae.json` 重新完成成本审计以对齐 CI 准入要求，每 token FLOPs、参数量、算子计数与模型哈希均逐位一致。

## 局限

- 单种子 42；2,048-token 上下文；无多 seed 方差估计。
- 共骨干参考适配，而非官方模型的复现：固定算力锚下循环数取 3 而非论文的 8；主干始终执行完整
  `(loops−backprop)+backprop` 网格并对被掩码的非活跃行计费（官方依赖数据的 `max(n_i)/max(k_i)` 节省无法认证）；
  逐行深度使用按行确定的 Python Knuth 泊松；无参数 RMSNorm 替代可学习范数；保留骨干的 value embedding、smear、
  ReLU² MLP、不共享输出头、RoPE 底数 100000 与 15·tanh softcap。
- 参考实现，无优化内核；每步算力可精确审计，但未做速度优化。
- 泊松上限截断使平均有效深度降至 ≈2.38（官方采样器 ≈3.05）。
- 终点成绩不超过 Dense 基线或最强的已发布循环对照（Fixed Recursive、Hyperloop、LoopFormer-Fixed2）；这是一个稳定性/机制层面的结果。

[运行数据](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/parcae.json) ·
[累计审计](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/evidence/audits/parcae.json) ·
[方法来源](../../methods/sources/) ·
[插件](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/methods/parcae/__init__.py)
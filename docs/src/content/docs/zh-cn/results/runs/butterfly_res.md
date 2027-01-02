---
title: ButterflyRes
description: 逐 token 八流 SO(8) 蝶形正交残差工作记忆及其 NextTransformer 正式评测结果。
---

[ButterflyRes](https://github.com/yanghu819/butterflyres)（`butterfly_res`）将单路残差流扩展为 8 条逐 token 并行残差流（`G = 24` 组，每组 `Dh = 64` 通道），通过无界 adaLN-Zero 读取路由（为 Attention 的 Q/K/V 分别生成 3 路混合读取，为 MLP 生成 1 路读取）与匹配路由驱动的 3 级 12 角超立方体 Butterfly-Givens `SO(8)` 正交旋转及逐流 `(1 + g)` 门控进行状态更新。方法不包含任何时间卷积或 n-gram 查表，且对共享 Attention、MLP 与核心代码零修改。

## 基准结果

在 seed 42、46,875 次更新（49.152B 输入 tokens）下，ButterflyRes 取得 **0.655432 周期验证 BPB**、**0.652595 独立最终验证 BPB**（训练集 0.654860）以及 **36.7570 CORE ×100**。校准后的模型为 23 层、hidden 1,536、FFN 6,016，共 **1,354,727,688 个参数**。

其周期验证 BPB（**0.655432**）与独立最终验证 BPB（**0.652595**）均为当时已发布运行中的最低值，相对 Dense 基线分别降低 **0.01174** 与 **0.01187** BPB，相对 Hydra 分别降低 **0.00231** 与 **0.00240** BPB。按当时的等权 CORE ×100，ButterflyRes 位居 Residual 家族第一（**36.7570**，高于 Dense 基线 +3.66、高于 mHC +1.43、高于 AttnRes-Canon +0.76、高于 MSAR +0.01），全榜仅次于 Hydra（37.0390，差 −0.28）。在全部 6 次计划 CORE 评估（8k 至 46,875 步）中，其平均 CORE ×100 为 **30.45**（Hydra 为 30.10，MSAR 为 28.90）。

Δ 为相对 Dense 基线的 CORE ×100 / 周期验证 BPB 差值：

| 运行 | 模型族 | FFN | CORE ×100 | 周期验证 BPB | 最终验证 BPB | Δ vs Dense |
|---|---|---:|---:|---:|---:|---:|
| Dense Baseline (`dense_full`) | Baseline | 6144 | 33.0952 | 0.667172 | 0.664460 | — |
| Block AttnRes (`attnres`) | Residual | 6144 | 33.9971 | 0.662963 | 0.660217 | +0.90 / −0.00421 |
| mHC (`mhc`) | Residual | 6016 | 35.3278 | 0.661665 | 0.658908 | +2.23 / −0.00551 |
| AttnRes-Canon (`attnres_full_canon_abcd`) | Residual | 6144 | 35.9921 | 0.660520 | 0.657754 | +2.90 / −0.00665 |
| MSAR (`msar`) | Residual | 6144 | 36.7452 | 0.661044 | 0.658278 | +3.65 / −0.00613 |
| **ButterflyRes (`butterfly_res`)** | **Residual** | **6016** | **36.7570** | **0.655432** | **0.652595** | **+3.66 / −0.01174** |
| Hydra (`hydra`) | Others | 4608 | 37.0390 | 0.657746 | 0.654993 | +3.94 / −0.00943 |

与同深度（23 层）、同 FFN 宽度（6,016）的纯逐 token 残差方法 mHC 相比，ButterflyRes 在 17/22 项 CORE 任务上持平或领先（总分 +1.43，不含 BoolQ 的 21 项均值 +1.54）。与 MSAR 相比，在 14/22 项任务上持平或领先（总分 +0.01，不含 BoolQ +0.38），同时最终验证 BPB 降低 0.00568。与引入 3.355 亿 n-gram 查表参数及 162 层 Canon 卷积的 Hydra 相比，ButterflyRes 在 10/22 项任务上领先（总分 −0.28，不含 BoolQ 的 21 项均值 +0.08）。以上对比均为单 seed（seed 42）结果，不构成统计显著性排序。

## 协议、审计与执行

CORE-22 采用当前训练器默认的全长度无截断评估（`coreContext`: `truncation: "none"`, `maxTokens: null`, `maxEvaluatedTokens: 5835`）。

只读累计审计结果为 `ok: true`、`problems: []`、`final_status: "matched"`，完整核验 189 次周期验证、6 次完整 22 项 CORE 评估、独立最终 BPB 与最终检查点（`checkpoint_00046875/model.pt`，SHA-256 `e7f2592418d5f9524d95b51a944cf4ca3e01821242ab997c98f38547f92a06ca`）。算力计费为 **4.713379609 GFLOPs/token**（相对 SSSL 锚点 **+0.877093%**），累计 **2.316720345237398e20 训练 FLOPs**，零预算异常。

正式训练在 8 卡单机（micro-batch 8、梯度累积 8、BF16、SDPA、`--speedups exact`、`PyTorch 2.9.1+cu128`）上以单一未中断段完成，使用经 CUDA 数值一致性验证的单 warp Triton 融合核。训练耗时 185,563 s，评估耗时 12,653 s，全程梯度范数有限，无失败或中止的正式启动；训练源码快照与 fork 提交 [`5dcdbe9`](https://github.com/yanghu819/NextTransformer/tree/5dcdbe9823cb50d06324a9fcb923aa2f7686f1d4) 在全部插件与配置文件上逐比特一致。

全部 12 个可恢复检查点（含最终 `checkpoint_00046875/model.pt` 及 8 卡优化器状态）与完整训练日志、189 次验证和 6 次 CORE 原始文件均免登录公开托管于 ModelScope 的 `runs/butterfly_res_49b_formal/`（`checkpoint_00046875/` 与 `meta/`，commit `58ef70b7…`），完整复现步骤见 [`REPRODUCE.md`](https://github.com/yanghu819/butterflyres/blob/main/REPRODUCE.md)。

[运行记录](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/butterfly_res.json) · [累计审计](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/evidence/audits/butterfly_res.json) · [研究仓库与复现指南](https://github.com/yanghu819/butterflyres) · [公开检查点与训练日志（ModelScope）](https://modelscope.cn/models/torushy/butterflyres/files)

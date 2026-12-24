---
title: Clean-CLB
description: 零 x0、纯有理闭环 SO(8) 蝴蝶残差工作记忆及其 NextTransformer 正式基准结果。
---

[Clean-CLB](https://github.com/yanghu819/butterflyres)（`clean_clb`）是 `butterfly_res` 的严格马尔可夫、零 `x0`、纯有理迭代版本。方法去除了跨层 `x0` 跳连、逐通道写入矩阵 `W_c`、槽键表 `K` 以及状态更新与几何特征中的全部超越函数（`sin/cos/exp/log/tanh`），改为基于后验闭环反馈 `f(X_l, Y_l)` 驱动三拍 12 角有理 Cayley `SO(8)` 旋转、零曲率非对称有理阻尼 `gamma(u) in (0.32, 1.12)` 以及精确解析可逆反演（`anchor_every = 2`）。

## 基准结果

在 46,875 步（49.152B 输入 token、seed 42、单段无中断训练）下，Clean-CLB 取得 **0.654836 周期验证 BPB**、**0.652031 独立最终验证 BPB**（训练集 0.654197）以及 **36.6814 CORE x100**（6 检查点均值 **29.72**）。标定模型为 23 层、隐藏宽 1,536、FFN 宽 5,888，参数量 **1,354,114,632**（`4.711437 GFLOPs/token`，相对 SSSL 锚点 `+0.8355%`）。

相比 Dense Baseline，Clean-CLB 将周期与最终验证 BPB 分别降低 **-0.01234** 与 **-0.01243**，最终 CORE x100 提升 **+3.59**。相比我们此前合并的 `butterfly_res`（PR #128），Clean-CLB 在周期（**-0.00060**）与最终（**-0.00056**）验证 BPB 上继续改进，同时将 500 步后最大梯度范数压低 **28 倍**（`0.4961` vs `13.7637`），并借助精确可逆反演获得更高吞吐与更低显存占用。

## 审计与公开复现文件

- **全量只读审计**：`evidence/audits/clean_clb.json`（`ok: true`、`problems: []`、`final_status: "matched"`、`budget_anomalies: 0`）。
- **配置与算力证明**：`configs/residual/clean_clb.json`、`evidence/costs/clean_clb-2026-12-24/`。
- **公开权重与完整日志**：免登录托管于 [ModelScope (`torushy/butterflyres`)](https://modelscope.cn/models/torushy/butterflyres/files) `runs/clean_clb_formal_49b/`（`checkpoint_00046875/model.pt` SHA-256 `08bcf1ba9f468cc2741fd34ba70dd30e65e7e78ea0940abff0319fa5245d5386`，提交 `2abb8815`；完整步骤见 [`REPRODUCE.md`](https://github.com/yanghu819/butterflyres/blob/main/REPRODUCE.md)）。

## 范围与局限

以上结果均为单一种子（seed 42），不构成统计显著性排名。CORE-22 采用不截断全上下文评测（`truncation: "none"`，`maxEvaluatedTokens: 5835`）。Clean-CLB 严格逐 token 独立演化，不含时序卷积或哈希 n-gram 查表模块。

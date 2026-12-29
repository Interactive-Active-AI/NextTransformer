---
title: GDN Clean-CLB
description: GDN Clean-CLB 在 49.152B token 协议下的训练、恢复记录和评测结果。
---

[GDN Clean-CLB](https://github.com/yanghu819/butterflyres)（`gdn_clean_clb`）共包含 1,390,539,194 个参数。每 4 层由 3 层 Gated DeltaNet 和 1 层完整注意力组成。48 个四流控制器的秩为 24。完整注意力层分别读取 Q、K、V 输入，其余子层各读取一个输入。

## 训练和评测

本次正式训练使用随机种子 42、2,048 token 上下文和每次更新 1,048,576 个 token 的全局批量，完成 46,875 次更新。
审计记录了 10 个训练段，恢复步骤为 3000, 3500, 11500, 15500, 16000, 17000, 18000, 35000, 37500。累计计算量相对 SSSL 为 **+0.5457%**，预算异常为 0。

共完成 189 次周期验证和 6 次 CORE-22 评测。最后一次周期验证的 BPB 为 **0.657097**。
独立最终验证在 20,971,520 个 token 上测得 **0.654304** BPB，最终 CORE ×100 为 **35.4426**。
CORE 提示词没有截断，未设置长度上限，最长实测输入为 5,835 个 token。

## 证据和局限

累计审计 `evidence/audits/gdn_clean_clb.json` 与完整运行记录 `results/runs/gdn_clean_clb.json` 匹配。
结果来自单个随机种子，无法估计不同训练种子之间的波动。

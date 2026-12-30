---
title: Hyperloop Clean-CLB
description: Hyperloop Clean-CLB 在 49.152B token 协议下的训练、恢复记录和评测结果。
---

[Hyperloop Clean-CLB](https://github.com/yanghu819/butterflyres)（`hyperloop_clean_clb`）共包含 960,357,562 个参数。16 个物理层中的中间 4 层运行 3 次，形成 24 个采用 SSSL 注意力布局的虚拟层。循环之间共享注意力和前馈权重，48 个子层各自使用独立的秩 24 控制器和四流 Cayley 更新。

## 训练和评测

本次正式训练使用随机种子 42、2,048 token 上下文和每次更新 1,048,576 个 token 的全局批量，完成 46,875 次更新。
审计记录了 8 个训练段，恢复步骤为 1000, 5000, 8000, 8500, 16000, 20000, 44000。累计计算量相对 SSSL 为 **+0.5720%**，预算异常为 0。

共完成 189 次周期验证和 6 次 CORE-22 评测。最后一次周期验证的 BPB 为 **0.665413**。
独立最终验证在 20,971,520 个 token 上测得 **0.662718** BPB，最终 CORE ×100 为 **35.2489**。
CORE 提示词没有截断，未设置长度上限，最长实测输入为 5,835 个 token。

## 证据和局限

累计审计 `evidence/audits/hyperloop_clean_clb.json` 与完整运行记录 `results/runs/hyperloop_clean_clb.json` 匹配。
结果来自单个随机种子，无法估计不同训练种子之间的波动。

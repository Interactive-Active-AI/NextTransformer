---
title: Lightning Attention
description: micro-batch 8 的单段正式运行、中止的启动尝试与结果背景。
---

Lightning Attention 在 seed 42 下从随机初始化开始，单段完成 46,875 次更新和 49.152B 输入 tokens。最后一次周期验证 BPB 为 **0.67495267**，独立最终 BPB 训练集为 **0.67436912**、验证集为 **0.67217829**，**CORE ×100 为 29.809242**。累计训练成本为 **4.648152850 GFLOPs / 输入 token**，相对 SSSL 成本锚点为 **−0.518909%**。只读累计审计通过，包含 189 次验证、6 次完整 CORE-22 评测，记录的预算异常数为零。

[结果记录](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/lightning.json) · [累计审计](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/evidence/audits/lightning.json)

## 配置与身份

模型在每一层都使用纯 Lightning Attention 混合器（窗口模式 `L`）：23 层、宽度 1536、12 个头、FFN 宽度 6144、块大小 64，共 1,410,074,376 个参数，上下文为协议的 2048 tokens。训练使用 bfloat16、PyTorch 2.9.1+cu128 和参考分块实现（无自定义内核）；MiniMax 的混合比例与 MoE FFN 未复现。正式准入检查无发现项。

训练实现为提交 [`c9a9687248dcdfcac28e56259d4318681209ac9e`](https://github.com/limezc/NextTransformer/tree/c9a9687248dcdfcac28e56259d4318681209ac9e) 中的 `lightning` 插件，即添加该插件的拉取请求分支头；归档配置、成本证明与模型哈希均对应已准入的 `configs/linear/lightning.json`。

## 批布局与中止的尝试

此前两次 micro-batch 4 的启动尝试在取得实质进展前由操作者中止：第一次停在第 10 步，第二次停在第 150 步（含预热约 10.3 s/步）。两次均未记录 OOM、NaN 或训练错误，都结束于主动送达的 SIGTERM。其日志与部分运行目录由贡献者保留，不计入本结果。

正式运行使用 8 个 rank、micro-batch 8、梯度累积 8：8 × 8 × 8 × 2048 = 1,048,576 tokens/更新，协议全局批不变。每次更新的微步数减半使稳态步时约减半至 5.5–5.6 s/步（约 188,000–192,000 tokens/s；预热后早期窗口均值为 5.47 s/步、191,600 tokens/s），micro-batch 8 的设备侧峰值显存约 70 GiB/卡（torch allocator 峰值 66.05 GiB），可以容纳。评测批 4 使评测显存与 micro-batch 4 方案一致。训练约 75.3 小时，计划评测另约 7.5 小时。无续训：单个 provenance 段覆盖全部 46,875 次更新。

## 结果背景

CORE ×100 在第 8,000 / 16,000 / 24,000 / 32,000 / 40,000 / 46,875 步依次为 19.11 → 20.65 → 22.83 → 25.19 → 29.00 → 29.81。结果处于线性族的正常区间，但低于最强的线性方法（KDA 31.06、GLA 31.11、GDN 30.55 CORE ×100）；DeltaNet 为 28.34，低于本结果。这是单种子、2K 上下文的结果，不构成统计意义上的优越性。CORE 使用完整提示词、无截断（`coreContext.truncation: none`，实际评测的最长输入为 5,835 tokens）。主榜按最后一次周期验证 BPB 排名；独立采样的最终 BPB 每个 split 使用 20,971,520 tokens，单独保存。
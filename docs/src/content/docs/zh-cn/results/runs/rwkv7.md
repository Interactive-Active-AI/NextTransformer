---
title: RWKV-7
description: RWKV-7 Goose 插件及其 NextTransformer 正式评测结果。
---

[RWKV-7 "Goose"](https://arxiv.org/abs/2503.14456) 由 Bo Peng 等人提出，用向量门控的
delta 规则演化每个头的状态：逐通道衰减、移除键、替换键、向量值的上下文学习率、
相对首层 value 的 value 残差，以及 bonus 项。本页报告其在 NextTransformer 统一协议
下的评测结果。

## 基准结果

RWKV-7 在 seed 42 下完成 46,875 次更新、49.152B 输入 tokens，最终周期验证 BPB 为
**0.816696**，独立最终验证 BPB 为 **0.813890**（训练集为 0.815952），**CORE ×100 为
13.6613**。模型为 23 层、hidden 1,536、FFN 6,272，共 792,858,696 个参数。

该结果在各项指标上均**落后于已发布的 Dense 基线**（`dense_full`：周期验证 BPB
0.667172、独立最终 BPB 0.664460、CORE ×100 33.0952）。结果按实测如实报告。

插件用 WKV7 time mixing 替换骨干的 attention，保留 ReLU-squared FFN、smear 与训练
配方。RWKV-7 没有 value embedding 接口，因此丢弃骨干的 value embeddings，并用无参数
的 RMSNorm 替代论文的 LayerNorm 前置归一化与输出归一化。

## 算力审计

累计审计覆盖全部 189 次计划验证和 6 次完整 CORE-22 评估，结果为 `matched`，无审计
问题、零预算异常。每输入 token 的训练成本为 **4.674717 GFLOPs**，比 SSSL 算力锚点高
**0.04962%**，每一步与成本凭证一致，累计 **2.2977167633319127e20 训练 FLOPs**。CORE
使用完整提示词：截断方式 `none`、无 token 上限，实际评估的最长输入为 5,835 tokens。

## 运行身份与硬件

正式训练为单段、从随机初始化开始、无续训，源码为 RWKV-7 插件分支
（`feat/rwkv7-plugin`）的 `b796d6e` 提交，PyTorch 2.9.1+cu128，BF16，骨干 attention
使用 SDPA。递推在 CUDA 上走 FLA 融合 chunk DPLR Triton 内核（`chunk_size` 16）；
纯 torch 的 chunk 形式是等价性参考，也是 CPU 成本审计所计的路径。

本次运行使用**单节点八张 80 GB Hopper 世代 GPU——而非预登记中写明的八张 80 GB
Ampere 世代 GPU**——micro-batch 4、梯度累积 16（8 × 4 × 16 × 2,048 = 1,048,576
tokens/更新）。训练耗时 270,581 s（约 75.2 h），约 5.47 s/更新（约 191,600 tokens/s，
理论 MFU 约 0.113，601.3 GPU 小时）；计划内评测另耗 19,645 s。在预登记的 Ampere
机器上的预检以相同 batch 布局测得 9.86 s/更新，预计约 5.35 天。

## 训练稳定性

训练并不平稳，公开曲线保留全部扰动。协议不做梯度裁剪，运行中没有任何人工干预、
续训或超参修改。

- 早期不稳定出现在约 3,930–4,300 步：训练 loss 达 7.53，梯度范数量级 10⁶，周期验证
  BPB 在 4,000 步升至 2.00 后回落。约 2,750、8,500、11,500–11,750 步还有较小的波动。
- 最大的一次尖峰始于约 **16,450** 步（训练 loss 9.37）；梯度范数在 16,700 步达到峰值
  1.43×10¹³。验证 BPB 在 16,500 步达 2.2270，并在 **18,250 步出现第二个峰值 2.2790**，
  随后缓慢恢复：24,500 步回到 1.0 以下，33,000 步回到尖峰前最好值（16,000 步的
  0.8841）以下。24,000 步的 CORE 事件降至 6.7633 ×100，与这次扰动一致。
- 上述最终指标来自同一段不间断训练。33,000 步之后验证 BPB 恢复下降；40,900 步出现
  一次孤立的 5.2×10¹¹ 梯度范数尖峰，未扰动 loss 与验证曲线。

## 配置与 pilot 时间线

配置选择只依据成本（与 Dense 锚点相差 1% 以内）；有记录的历史中没有任何 pilot、
验证或 CORE 分数改变过配置值。

- **2026-12-05**：插件以逐 token 扫描形式加入；首次校准选 21 层 / FFN 6,272
  （732.65M 参数，−0.27%）。chunk 化递推（`chunk_size` 64）改为 23 层 / FFN 6,016
  （+0.515%），省显存的 matmul 形式再改为 FFN 6,144（783.81M，+0.446%）。PR 当天
  开启，附两次单卡 T4 研究性 pilot（256 宽 / 8 层 / 256 上下文，真实 ClimbMix 数据）：
  逐 token 扫描 7.86M tokens，验证 BPB 1.767 对 dense 1.827；chunk 形式
  （`chunk_size` 64）20.97M tokens，1.823 对 1.870。这些只是不同配置下的小规模趋势
  比较，不是注册模型的正式 pilot。
- **2026-12-06**：CUDA 上以 FLA 融合 chunk DPLR 内核替代纯 torch chunk 扫描（审计
  成本不变），随后 `chunk_size` 64 → 16 并启用 safe-gate tensor-core A-stage（预检
  机器上每步约快 1.54×）。重审计：4.634335 GFLOPs/token（−0.815%），23 层 / FFN
  6,144 不变。
- **2026-12-08**：首次正式尝试以该配置（783,814,728 参数）启动。
- **2026-12-09**：两项实现修复落地：time-mixing 输出加到混合残差基上（使学习的残差
  权重回到路径中），首层 value 前驱只计算一次而非两次。去掉重复计算使审计成本减少
  14.16M FLOPs/token，FFN 6,144 结构降到 −1.12%，超出 1% 准入带。仅按成本重新校准
  选定 FFN 6,272（提交 `b796d6e`）：4.674717 GFLOPs/token，+0.05%。公开运行当天从
  `b796d6e` 随机初始化重新开始，于 2026-12-13 完成。首次尝试在重校准后于 24,000 步
  之后停止（最后记录到 24,130 步）并废弃；它不属于本结果，也从未续训。

## 局限

单一 seed 42。结果在 BPB 与 CORE 上均落后于 Dense 基线。中途尖峰损失了约 17,000 步
的进度（验证 BPB 直到约 33,000 步才回到尖峰前最好值以下），除日志中的 loss 与梯度
范数外未进一步定位原因。融合内核路径与纯 torch chunk 形式的输出和梯度等价性有测试
覆盖。

[运行记录](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/rwkv7.json) ·
[累计审计](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/evidence/audits/rwkv7.json)
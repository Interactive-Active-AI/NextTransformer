# NextTransformer-MoE

[240 TPP 模型榜单](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp) · [训练曲线与任务分数](https://interactive-active-ai.github.io/NextTransformer/#results?track=d768-240tpp)

面向 **Mixture-of-Experts** 语言模型的算力受控对比平台。沿用 NextTransformer 的契约：数据相同、顺序相同、每 token 训练
FLOPs 相同、评测相同，并叠加 **`moe-conservation-v1`** 容量守恒门禁（严格禁用 value embedding 与任何额外查表，总参数量 `<= 1.50×`、持久训练状态 `<= 1.60×` 赛道基线）。平台设两个固定赛道，形状与预算复现 Marin 的 compute-optimal
Grug MoE：

| 赛道 | 结构 | 上下文 | 训练 token | 每 token FLOPs | 训练总 FLOPs | 总参数 / 激活参数 |
|---|---|---|---|---|---|---|
| **d768** | 8 层 × 768，GQA 6/1，256 个宽 384 的专家选 4，另有宽 768 的共享专家 | 4,096 | 4.42B（16,875 × 262,144） | 9.369 × 10⁸ | 4.14 × 10¹⁸ | 2.00B / 213M |
| **d1024** | 11 层 × 1024，GQA 8/2，256 个宽 512 的专家选 4，另有宽 1024 的共享专家 | 4,096 | 8.43B（16,080 × 524,288） | 1.695 × 10⁹ | 1.43 × 10¹⁹ | 4.71B / 347M |

[NextTransformer 240 TPP](PROTOCOL.md#240-tpp-comparison) 的六种残差对比方法（MoE Baseline、HC、mHC、SimpleHC、iHC、MoRE）均已在 [d768](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp)（14.07B tokens）和 [d1024](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp)（34.06B tokens）完训。两档的[正式结果](results/)与[审计记录](evidence/audits/)均已发布。

- **模型与训练**：按 Marin 跑出这两个结果时的 commit 逐行移植。
  - 组件：GatedNorm、XSA、head 门控、half-RoPE + PKO、文档掩码、QB 路由。
  - 优化器：MuonH / AdamH / Adam，学习率公式和调度同 Marin。
  - 唯一的差异是分词器和数据。
- **数据**：[`xjxyys/dolma3_hq_300B_shuffled_clean`](https://huggingface.co/datasets/xjxyys/dolma3_hq_300B_shuffled_clean)，固定 revision。
  - 分词器为 dolma2（tiktoken 实现，与 HF 逐 id 一致）。
  - shard 按固定顺序读；00255 作开发集；验证集保留给正式评测。
- **总分 MoE-CORE**：覆盖四个能力簇的精度加权中心化准确率评测体系——终点评测含 **11 个高信噪比任务**（**STEM**、**Knowledge**、**General**、**Long-context**，领域先验 `0.25 / 0.35 / 0.30 / 0.10` 经簇精度 $\mathrm{SE}_d^{-1/2}$ 阻尼后有效权重为 `21.1% / 42.7% / 31.1% / 5.1%`），训练过程 4 个计划评测步采用同口径 **6 任务子集**（直接逆标准误加权），另附 `RULER MK-NIAH-2 @ 4K`、`RULER S-NIAH-1 @ 8K`、`FDA Doc-F1` 与 `WinoGrande` 四个不计分诊断探针。
  - **STEM（4 项）**：MMLU-STEM（18 科 5-shot 完形选择）、ARC-E、ARC-C、SciQ。
  - **Knowledge（3 项）**：TriviaQA（全别名归一化 EM）、MMLU-NonSTEM（39 科 5-shot 完形选择）、Jeopardy。
  - **General（3 项）**：HellaSwag、LAMBADA、PIQA。
  - **Long-context（1 项）**：SWDE（真实网页长文本结构化抽取）。
- **吞吐**：统一由 `moe.throughput` 测量，每次在同一节点上先后测 baseline 和方法，发布两者的相对吞吐。
  - 8 卡实测：d768 为 686k tokens/s（MFU 8.1%，跑完 1.8 小时），d1024 为 536k tokens/s（MFU 11.5%，4.4 小时），micro-batch 都是 8。
- **算力与容量控制**：matmul FLOPs 逐 block 实测，注意力按边数规则计费；准入要求与 anchor 相差不超过 1%，整个训练累计不超过 2%；同时通过 `moe-conservation-v1` 严格禁用 value embedding / 额外查表并约束参数与状态上限。正式开训前可运行 `python -m nexttransformer.checks.preflight --config moe/configs/<track>/<name>.json --control-flow` 快速预检。

规范文本见 [PROTOCOL.md](PROTOCOL.md)，提交流程见 [README.md](README.md#submitting-a-method)。提交流程与原
NextTransformer 一致：插件 → 校准 → `--formal` 训练 → 吞吐测量 → 审计与导出 → PR。

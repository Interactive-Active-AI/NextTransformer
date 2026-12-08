---
title: 2K 规模扩展协议
description: 公共训练配方、T3 与 T4 尺寸规则、预算核算与预测检验。
---

协议标识为 `nextt-scale-2k-v1`。所有档位统一满足宽度为执行深度 `L` 的 64 倍、头维 128：

- **T3（`1.0 × 10²⁰` 理论训练 FLOPs / 单元）**：执行深度取 `16、20、28、32`，四族共 16 个计划点。目前 Dense、Hybrid KDA–DSA 与 Looped R4 均已发布，Vanilla MoE 待 `#68` 合并。
- **T4（`2.30 × 10²⁰` 理论训练 FLOPs / 单元，为 T3 的 2.3 倍）**：执行深度取 `20、28、36`，四族共 12 个计划点，用于夹住随算力右移的最优尺寸并在两档算力上收紧联合拟合。Dense、Hybrid KDA–DSA 与 Looped R4 现已开放，Vanilla MoE T4 待 `#68` 合并后开放。若某族上边界（例如 Dense `L36`）仍在下降，可按需补跑 `L40` 作为 +4 边界扩展点。

| 项目 | T3 / T4 共用配置 |
|---|---|
| 数据 | 锁定 ClimbMix 和 32,768 词表 tokenizer，BOS best-fit 打包，共用同一 token 流前缀；dev 06541，val 06542 |
| 长度与 batch | 训练与评测均为 2,048 tokens，每次更新消费 1,048,576 tokens |
| 随机性与残差 | 固定 seed 42，标准单流残差，关闭 value embedding 及其门控 |
| 优化 | 矩阵用 Muon，嵌入、输出头与标量用 AdamW，学习率按宽度缩放；预热 40 步，最后 65% 线性衰减至峰值的 5% |
| 评测 | 每 1,000 步验证，每 20,000 步及终点测完整 CORE-22；终点另用 20,971,520 tokens 计算独立 BPB |

### 家族定义

Dense 使用全因果 MHA 和宽 4d 的 ReLU² FFN。MoE 第一层保持稠密，后续各层 256 个路由专家选 8，另有 1 个共享专家，专家宽度 d/4。在 dev 试跑中冻结 router 与优化器细节。Hybrid 在同一套专家配方之上按三层 KDA 接一层 DSA 循环。DSA 用逐 token 因果 top-256、4 × 128 维索引头和 64 维旋转编码；前 512 步为稠密 burn-in，单独核算索引器、teacher、选中边和反传。原有 KDA + MLA 混合模型的第四层与新配置不同。

Looped 同样建立在这套专家配方之上，核心层权重在深度上复用、每次经过核心执行完整反向传播、且核心层内注意力与 FFN 残差增量乘以 0.5。当前已发布的 T3 主扫描与新开放的 T4 扫描均采用四圈固定递归实例 **R4**（`loops = 4`，`core_input = "prelude"` 跳连注入）：T4 的三个主单元（`l20-shell`、`l28`、`l36`）统一采用 `4 + core × 4 + 4` 壳层（`pre = 4`、`core = (L − 8) / 4`、`post = 4`），使 `L20` 与 `L28` 与 T3 的 `l20-shell`、`l28` 保持严格同构的跨档 token 缩放；优化器衰减分母 `decay_reference_parameters` 沿用对应深度两圈（`loops = 2`, `p = floor(L/8 + 0.5)`）的唯一参数量。容量按独立权重统计，算力按实际执行遍数累计。

### 预算与预测

tokens 按完整更新步取整。Dense 的训练 FLOPs/token 主项为 72Ld² + 12SLd + 6dV，S 表示窗口，V 表示词表。三个专家家族用激活专家与 router 的开销替换稠密 FFN 项，Looped 按每次执行各计一遍，因此同一深度下 Looped 与 MoE 的计划 tokens 相同。正式运行须核对累计 FLOPs，目标偏差不超过 1%。Hybrid（以 KDA–DSA 为例）的精确 tokens 由 burn-in 与稀疏两阶段的成本证明确定，[T3](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/evidence/costs/scaling-t3-experts-20261124) 与 [T4](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/evidence/costs/scaling-t4-experts-20261208) 的算子级证明均已公布。[T3 配置清单](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/configs/scaling/t3.json)与 [T4 配置清单](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/configs/scaling/t4.json)提供机器可读设计；归档 Dense 启动器用于复现旧 4K 运行。报告正式 2K 结果前，需要对应实现及成本证明。

观测站按各家族假定的单卡有效吞吐换算卡时，并计入 15% 运行开销。8 张同型号 GPU 连续使用 24 小时等于 192 卡时。小试与可选补点单列。

用模型容量、训练 tokens 拟合 val BPB，指数跨家族共享，系数分家族估计，并在选定点报告 CORE-22。若某侧端点仍在下降，可在该侧补一个尺寸。预测条件于 seed 42。先冻结四份 T5 预测，给它们打分后再纳入最终拟合。在任何 C200 正式训练开始前锁定四份最终预测。

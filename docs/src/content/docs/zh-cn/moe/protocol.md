---
title: MoE 协议
description: 两个 MoE 赛道（d768、d1024）的固定契约：Marin recipe、预算、算力、吞吐与 MoE-CORE。
---

以英文版 [MoE protocol](../../../moe/protocol/) 为准；机器可读数值见
[`moe/spec.py`](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/moe/spec.py)。

## 两个赛道

两个赛道完整复现 Marin "May Recipe" compute-optimal Grug MoE 单元（`moe_may_compute_opt_d768_ep1`、
`moe_may_compute_opt_d1024_ep1`），按启动 commit `d259a97068` 逐行移植。

| | **d768** | **d1024** |
|---|---|---|
| 宽度 / 层数 | 768 / 8 | 1024 / 11 |
| 注意力 | 6 个 query 头，1 个 KV 头，头维度 128 | 8 个 query 头，2 个 KV 头，头维度 128 |
| 全注意力层（其余层为 2,048 滑窗） | 3、7 | 3、7、10 |
| 路由专家 | 256 个 SwiGLU，宽 384，选 4 | 256 个 SwiGLU，宽 512，选 4 |
| 共享专家 | 1 个 SwiGLU，宽 768 | 1 个 SwiGLU，宽 1024 |
| 总参数 / 激活参数 | 1,996,408,320 / 212,780,544 | 4,707,434,496 / 347,455,488 |
| 激活参数（不含 embedding 和 head） | 58,639,872（与 Marin 一致；Marin 另把 router bias 算作参数） | 141,934,592（同左） |
| 每步 token | 64 × 4,096 = 262,144 | 128 × 4,096 = 524,288 |
| 更新步数（warmup） | 16,875（168） | 16,080（160） |
| **训练 token** | **4,423,680,000** | **8,430,551,040** |
| **每 token 训练 FLOPs（anchor）** | **936,884,736** | **1,694,558,208** |
| 峰值学习率：MuonH / Adam | 0.008373 / 0.001932 | 0.008791 / 0.002029 |
| MoE-CORE 评测步 | 4,000 / 8,000 / 12,000 / 16,875 | 4,000 / 8,000 / 12,000 / 16,080 |

[NextTransformer 240 TPP](../../../moe/protocol/#240-tpp-comparison) · d768 baseline / HC / mHC / SimpleHC / iHC / MoRE (14.07B tokens) · d1024 baseline / HC / mHC / SimpleHC / iHC / MoRE (34.06B tokens).

## 模型与优化器（与 Marin 一致）

- **结构**
  - 每个 block 先做 RMSNorm，再接 GatedNorm（`x·sigmoid(silu(xW_d)W_u)`，rank 128）。
  - 长层用 PKO，QK 做 RMS norm，half-RoPE（只转前 64 维）。
  - q × 1.3；注意力只看同一文档；短层另加 2,048 滑窗。
  - XSA；head 级门控 `2·sigmoid(aG)`。
  - embedding 与 head 不共享。
- **路由**
  - Marin 的 QB（quantile balancing）：bias = −β̄ + mean(β̄)。
  - 组合权重是 sigmoid 后归一化到和为 2.5。
  - 无辅助损失，无 z-loss。
- **初始化**：所有矩阵用截断正态，σ = 0.5/√d；head 级门控初始化为 0。
- **优化器**
  - 矩阵（含 GatedNorm，以及每个专家）用 MuonH：Nesterov 动量 0.95、5 步 quintic Newton–Schulz，再做 Frobenius 超球更新，使每个矩阵的范数保持不变。
  - head 用 AdamH；embedding、router、门控和各 gain 用 Adam。
  - 学习率按 Marin 的经验公式；warmup 1%，之后线性衰减到 0。
  - 无 weight decay，无梯度裁剪。
- **与 Marin 的差异**：
  - 分词器是 dolma2（Marin 用 Llama 3）。
  - 数据是 Dolma 3 HQ（Marin 用 Nemotron-CC）。
  - 文档从 `<|endoftext|>` 分隔符开始。

## 算力校准

提交者可以选择预计最能保留方法性能的结构调整方式。例如，依赖路由专家容量的方法可以保留路由专家宽度，调整共享专家宽度。
也可以调整路由专家宽度或层数，选用注意力投影秩等方法特有的维度，或组合调整多个维度。准入时，每个输入 token 的训练 FLOPs 与赛道基准的偏差须在 1% 以内。训练结束时，累计训练 FLOPs 与赛道总预算的偏差须在 2% 以内。

标准校准工具可自动调整一个维度。在插件的 `method.json` 中，将 `calibrate` 设为 `expert_width`、`shared_expert_width` 或 `layers`。若已自行选定各维度，可设为 `none`，让工具测量该配置的算力。省略 `calibrate` 时，工具使用 `expert_width`。

运行 `python -m moe.compute calibrate --method <name> --track <track>` 可生成算力记录，并保存通过准入的配置。

## 容量守恒与训前预检门禁

为防止 MoE 提交通过 value embedding、超大查表或无限堆叠非激活专家绕过 FLOPs 约束，MoE 准入叠加了 **`moe-conservation-v1`** 策略（机器可读常量位于 `moe/policy.py`）：

| 门禁项 | 阈值（`moe-conservation-v1`，宽松档） | 作用 |
|---|---|---|
| Value embedding 与额外查表 | **严格禁用**（仅允许骨干 `embed.weight`） | 同时通过静态 `nn.Embedding`/`nn.EmbeddingBag` 扫描与动态 FakeTensor 存储来源追踪强制拦截 |
| 静态非参数缓冲 | `<= 64 MiB` | 防止通过 `register_buffer` 夹带查表 |
| 总参数量膨胀上限 | `<= 1.50×` 赛道基线（`d768 <= 2.99B`，`d1024 <= 7.06B`） | 为结构探索保留宽松空间，同时拦截无限扩专家刷容量 |
| 持久训练状态膨胀上限 | `<= 1.60×` 赛道基线 | 约束混合精度权重、梯度、FP32 主副本及 MuonH/AdamH/Adam 优化器状态总量 |
| 第 0 步控制流一致性 | 真实输入与零输入偏差 `<= 2%` | `--formal` 启动第 0 步前以 FSDP2 安全同步方式执行（`dynamic_cost` 方法豁免） |

正式训练前可在 CPU 上用约 1–4 秒完成预检：

```bash
python -m nexttransformer.checks.preflight --config moe/configs/<track>/<method>.json --control-flow
```

`python -m moe.train --formal` 与 `python -m moe.audit --check` 均会自动强制执行 `moe-conservation-v1`。

## 评测：MoE-CORE

**MoE-CORE** 采用两层四能力簇（**STEM**、**Knowledge**、**General**、**Long-context**）的精度加权中心化准确率方案（`centered = (score − chance)/(1 − chance)`，簇内按逆标准误 `u_{d,t} ∝ SE_t^{-1}` 加权）。

### 终点 MoE-CORE（11 项，先验 `0.25 / 0.35 / 0.30 / 0.10`，经簇精度 `SE_d^{-1/2}` 阻尼后有效权重 21.1% / 42.7% / 31.1% / 5.1%）

| 能力簇（先验 → 有效） | 任务 | 来源 / 格式 | 打分 |
|---|---|---|---|
| **STEM（25% → 21.1%）** | MMLU-STEM（CF）、ARC-E、ARC-C、SciQ | MMLU 18 个 STEM 学科 5-shot 同科完形选择；DCLM 10-shot ARC-E/C；`allenai/sciq` 0-shot 完形选择 | 选项 UTF-8 每字节交叉熵最低者胜 |
| **Knowledge（35% → 42.7%）** | TriviaQA、MMLU-NonSTEM（CF）、Jeopardy | TriviaQA 3-shot（含全部 `aliases`）；MMLU 39 个非 STEM 学科 5-shot 同科完形；Jeopardy 10-shot | 生成类贪心解码至换行（≤16 tokens），取 SQuAD 归一化精确匹配；MMLU 按每字节交叉熵 |
| **General（30% → 31.1%）** | HellaSwag、LAMBADA、PIQA | DCLM 10-shot HellaSwag / PIQA；0-shot LAMBADA | 选择题按每字节交叉熵；LAMBADA 为目标词续写全 token 贪心精确匹配 |
| **Long-context（10% → 5.1%）** | SWDE | Based / JRT `swde`（1,111 条真实网页长文本抽取，有效样本量 `N_eff = 555`） | 贪心解码至换行（≤48 tokens），按大小写无关子串包含计分 |

### 计划内中间评测 MoE-CORE（6 项）

训练过程中 4 个计划评测步评估覆盖四簇的 6 任务子集（`Mid ⊂ Final`）：**STEM**（`arc_easy`）、**Knowledge**（`triviaqa`）、**General**（`hellaswag`、`lambada_openai`、`piqa`）、**Long-context**（`swde`），按各任务逆标准误 `w_t ∝ SE_t^{-1}` 直接加权。合成针检索 `RULER MK-NIAH-2 @ 4,096` 与 `RULER S-NIAH-1 @ 8,192`、PDF 裸续写 `FDA Doc-F1`（100 文档宏平均 Token-F1）以及 0-shot `WinoGrande` 统一记录在 `probes` 中作诊断探针，不计入主分。所有打分统一裁剪有效词表前 `100,278` 列，超长提示优先丢弃最早 few-shot 样本并保留首 token `<|endoftext|>`，周期性抽样验证在每个验证源上均匀步长抽取 128 行。

## 吞吐

`moe.throughput` 直接复用训练器的 update：
- 10 步预热，30 步计时，去掉首尾各 10%。
- 每次在同一节点上先后测 baseline 和待测方法，发布两者的相对吞吐。
- 8 卡实测（141 GiB 卡，torch 2.9.1+cu128）：

| | d768 | d1024 |
|---|---|---|
| micro-batch | 8 | 8 |
| tokens/s（每卡） | 686,005（85,751） | 536,017（67,002） |
| MFU | 8.1% | 11.5% |
| 跑完整预算的墙钟 | 1.8 小时（14.3 卡时） | 4.4 小时（35.0 卡时） |

d1024 在 141 GiB 的卡上 micro-batch 16 会 OOM。完整数值见 `references.json`。

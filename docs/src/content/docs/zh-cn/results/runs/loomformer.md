---
title: LoomFormer
description: 双流 Loom Attention（逐 token 矩阵记忆 + 动态重连电路）的 49.152B 正式基准结果。
---

[LoomFormer](https://github.com/Caiyun-AI/LoomFormer)（`loomformer`，[arXiv:2611.30634](https://arxiv.org/abs/2611.30634)）
将**控制流**（向量残差流 $x_t \in \mathbb{R}^D$）与**内容流**（逐 token 矩阵记忆 $M_t \in \mathbb{R}^{d_k \times d}$）解耦，使每个注意力头在每个 token 处动态重连其对前序头的垂直组合电路。每层对 $M$ 做 `MShift` 与 `MNorm`，经共享低秩瓶颈（$d_r = 256$）执行四路 `MRead`（`q, k, v, o`），采用 `rope_overwrite = true`（96 维内容 + 32 维 RoPE，原生对齐 Hopper FA3 `HEADDIM = 128`），执行严格因果水平注意力（$s < t$，$t = 0 \to 0$）并叠加本地垂直旁路 $o_m$，再将注意力输出与记忆 FFN（`ffn_m = 2,304`）经逐头 WriteVNorm（`m_emb_norm = true`、`m_ffn_norm = true`，已前反向融合进 Triton `MWrite` 核）写回 $M$。

## 基准结果

在第 46,875 次更新（49.152B 输入 token、seed 42、8 卡 H100 单段无中断完赛）时，LoomFormer 达到：

- **周期验证 BPB**：**0.657413**（第 46,875 步取得全程最低值）
- **独立最终验证 BPB**：**0.654567**（训练集独立 BPB **0.656705**）
- **最终 CORE-22**：**36.8754**（6 个评测点曲线：`23.33 -> 24.44 -> 27.90 -> 30.83 -> 35.31 -> 36.88`）

标定后模型为 24 层、隐藏宽度 1,536、12 头（`head_dim = 128`、`d_k = 32`、`d_r = 256`、`rope_dim = 32`）、`ffn_x = 4,608`、`ffn_m = 2,304`，总参数 **1,342,127,918**（`4.655132 GFLOPs/token`，相对 SSSL 锚点 **`-0.3695%`**）。开启 `--speedups exact` 全程训练耗时 **80,967 秒（~22.49 小时）**，步速 **~1.72 s/step**（~605k tokens/s，理论 MFU ~35.3%），全程零 NaN 与稳定性异常（`grad_norm_max_after_500 = 0.5339`）。

## 审计与产物

- **累计审计**：`evidence/audits/loomformer.json`（`ok: true`、`problems: []`、`final_status: "matched"`、`budget_anomalies: 0`）。
- **配置与算力证明**：`configs/residual/loomformer.json`、`evidence/costs/loomformer-2026-12-25/`。
- **插件与单测**：`nexttransformer/methods/loomformer/` 与 `tests/test_loomformer.py`。

## 说明与限制

全部结果均为单随机种子（seed 42），CORE-22 采用不截断完整 prompt 评测（`truncation: "none"`、`maxEvaluatedTokens: 5835`）。为适配 NextTransformer 共享底座与 Muon+AdamW 优化器，四路静态读键 `q_bar_{q,k,v,o}` 均以 $\mathcal{N}(0, d_k^{-1/2})$ 初始化（`o` 路从 `v` 路克隆），并在控制流 $x$ 上保留底座交替层值嵌入（`use_ve = true`）与原生残差标量（`resid_lambdas`、`x0_lambdas`、`backout_lambda`），矩阵记忆流 $M$ 严格保持原版语义。

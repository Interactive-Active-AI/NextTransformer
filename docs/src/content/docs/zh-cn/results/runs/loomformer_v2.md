---
title: Loomformer
description: 24 层双流 Loom Attention（48 槽逐槽归一化矩阵记忆）在 49.152B 参考协议下的正式基准结果。
---

**Loomformer**（`loomformer_v2`）基于双流 Loom Attention 架构（`arXiv:2611.30634`），为每个 token 同步维护控制流向量 $x_t \in \mathbb{R}^{1536}$ 与扩展后的矩阵记忆 $M_t \in \mathbb{R}^{48 \times 128}$。在 32 槽基础设计之上，方法引入两项纯原生矩阵记忆改进——将记忆槽扩充至 `d_k = 48` 并在每层 `MShift`/`MRead` 前对每个记忆槽执行无参数逐槽 RMSNorm（`perslot_mnorm = true`，避免高频写入槽挤压冷门长程推理槽的能量）——并结合低秩 GELU 路由器后的零均值 LayerNorm（`router_ln = true`）及 `[content, RoPE]` 拼接头上的统一无参数 QK RMSNorm（`unified_qk_norm = true`，缩放 `1.2`）。

## 基准结果

在 46,875 次更新（49.152B 输入 token、seed 42、单段无中断正式训练）下，`loomformer_v2` 取得：

- **周期最终验证 BPB**：**0.652779**（第 46,875 步，41,943,040 tokens）
- **独立最终验证 BPB**：**0.649912**（训练集 BPB **0.652101**，各 20,971,520 tokens）
- **最终完整 CORE-22**：**39.11**（`39.1070`，6 检查点轨迹：`25.79 → 25.31 → 31.01 → 34.78 → 37.35 → 39.11`）

标定模型为 24 层全因果注意力骨架（`width = 1536`、`heads = 12`、`mlp_width = 4608`、`ffn_m_width = 1856`、`last_ffn_x_width = 6464`、`d_k = 48`、`d_r = 384`、`rope_dim = 32`），参数量 **1,348,342,766**，训练计算量 **4.717907 GFLOPs/token**（相对 SSSL 锚点 **`+0.9740%`**）。

## 审计与可复现产物

- **全量只读累计审计**：`evidence/audits/loomformer_v2.json`（`ok: true`、`problems: []`、`final_status: "matched"`、`budget_anomalies: 0`）。
- **配置与原始算力证明**：`configs/residual/loomformer_v2.json`、`evidence/costs/loomformer_v2-2026-12-30/`。
- 兼容性修复和独立 Python 包适配分别在 `evidence/costs/loomformer_v2-compat-2027-01-01/` 和 `evidence/costs/loomformer_v2-package-2027-01-01/` 中复核。当前配置引用后者。两次复核的模型指纹、算子计数和每个 token 的训练计算量均与原始证明一致。
- **导出运行记录**：`results/runs/loomformer_v2.json`（全部 189 次周期验证、6 次完整 CORE-22 与独立最终 BPB）。

## 范围与局限

以上结果来自 `nextt-reference-50b-v1` 协议下的单一种子（seed 42）。全部 6 次 CORE-22 评测均采用不截断完整上下文（`truncation: "none"`，`maxEvaluatedTokens: 5835`）。

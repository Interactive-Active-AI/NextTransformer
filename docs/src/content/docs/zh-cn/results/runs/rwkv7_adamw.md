---
title: RWKV-7 · 官方 AdamW 配方
description: rwkv7_adamw 重新准入变体及其 NextTransformer 正式评测结果。
---

`rwkv7_adamw` 是 [RWKV-7 "Goose"](https://arxiv.org/abs/2503.14456) 的重新准入变体。WKV7
time mixing 与 ReLU² channel mixing 与已发布的 [`rwkv7`](../rwkv7/) 插件完全一致——相同的
每头 N×N 状态、chunk 化 DPLR 递推与 FLA 融合内核；有测试在两个插件之间映射权重并验证
前向逐位不变。改变的是方法自身低秩与向量参数的优化器处理方式：遵循官方 RWKV-7 配方，
而不是骨干默认的"所有矩阵都走 Muon"规则。本页报告其在 NextTransformer 统一协议下的
评测结果。

## 基准结果

`rwkv7_adamw` 在 seed 42 下完成 46,875 次更新、49.152B 输入 tokens，最终周期验证 BPB 为
**0.670973**，独立最终验证 BPB 为 **0.668420**（训练集为 0.670190），**CORE ×100 为
32.7636**。模型为 23 层、hidden 1,536、FFN 6,272，共 792,858,719 个参数。

验证 BPB 接近已发布的 Dense 基线（`dense_full`：周期验证 BPB 0.667172、独立最终 BPB
0.664460、CORE ×100 33.0952）：周期验证 BPB 高 0.0038。CORE 仍低于基线（−0.33 ×100），
但高于所有已发布的循环方法——最好的是 Fixed Recursive（32.4469 ×100）与
LoopFormer-Fixed2（32.0341 ×100）——也高于 fork 循环特性分支上的
[Hyperloop 结果](https://github.com/limezc/NextTransformer/blob/limezc/research-looped-transformer-feats/results/runs/hyperloop.json)
（32.1385 ×100）。相对旧配方下已发布的 `rwkv7` 运行（周期验证 BPB 0.816696、CORE ×100
13.6613），配方变更挽回了 19.10 CORE ×100 与 0.1457 验证 BPB。所有比较都是单种子观测，
不是统计结论。

## 旧的不稳定为何没有复发

已发布的 `rwkv7` 正式运行被诊断为优化器配方失配（item #54，2026-12-13）：所有 2D
参数——包括敏感的低秩 decay/iclr/value/gate 矩阵与 bonus 张量——都在 Muon lr ≈ 0.0283
下训练，骨干的 x0 混合标量在 AdamW lr ≈ 0.707 下训练，而协议不做梯度裁剪。那次运行
出现持续的梯度爆炸（梯度范数峰值 1.43×10¹³），x0 混合标量漂移到约 [−150, 331]。官方
RWKV-7 用 AdamW 以小学习率训练这些辅助参数，并把梯度裁剪到 1.0。本变体做了三项改动，
全部在插件内部：

1. **辅助 AdamW 替代 Muon。**decay/iclr/value/gate 矩阵与 bonus 张量进入骨干认可的辅助
   AdamW 组，学习率 `adamw_lr · √2 ≈ 8.485×10⁻⁴`（betas (0.9, 0.95)、eps 1e-10、零权重
   衰减）——约为已发布运行施加给它们的 Muon lr 的 1/33。
2. **插件内梯度裁剪。**协议把训练器全局 `grad_clip` 固定为 0，因此方法通过逐参数、
   逐 micro-batch 的 autograd hook 把自身辅助梯度裁剪到 `aux_grad_clip = 1.0`（官方值）。
   这弱于官方的全局范数裁剪：累积后的有效上界约为每参数 accumulation × 1.0，且骨干
   梯度不被裁剪。
3. **冻结 x0 混合标量。**原生 `x0_lambdas` 冻结在初始化值，由方法自有的副本
   （`transformer.branch_gate.x0_lambdas`）在辅助 AdamW 组中训练替代，沿用 DeepLoop
   先例。前向计算不变。

官方的逐参数 lr 乘数无法在单一共享辅助组内表达，因此所有辅助参数共享协议的辅助 lr
——这是有记录的适配，不是对官方调度表的精确复现。

本次运行中旧的扰动均未复发（见下）。三项改动针对的正是已发布运行中爆炸的参数，但
本次运行没有分离出哪一项改动起决定作用。

## 算力审计

累计审计覆盖全部 189 次计划验证和 6 次完整 CORE-22 评估，结果为 `matched`，无审计
问题、零预算异常。每输入 token 的训练成本为 **4.674632 GFLOPs**，比 SSSL 算力锚点高
**0.04781%**，每一步与成本凭证一致，累计 **2.2976752734661425e20 训练 FLOPs**。成本
凭证在正式运行的目标环境（torch 2.9.1+cu128）做了仅验证性质的重审计，准入结构锁定，
每 token FLOPs 与准入凭证逐位一致。CORE 使用完整提示词：截断方式 `none`、无 token
上限，实际评估的最长输入为 5,835 tokens。

## 运行身份与硬件

正式训练为单段、从随机初始化开始、无续训。首次启动尝试使用 `feat/rwkv7-official-recipe`
分支的 `790deae` 提交，被 fail-closed 准入的 torch 版本门禁在任何训练步之前拒绝
（退出码 1，零更新）。成功的正式运行训练于 `a8ab314`——即 `790deae` 加上目标环境中
仅验证性质的成本重审计（模型与训练代码不变，每 token FLOPs 逐位一致）——它也是
导出记录登记的源头部。PyTorch 2.9.1+cu128、CUDA 12.8、NCCL 2.27.5，BF16，骨干 attention 使用 SDPA。
递推在 CUDA 上走 FLA 融合 chunk DPLR Triton 内核（`chunk_size` 16）；纯 torch 的 chunk
形式是等价性参考，也是 CPU 成本审计所计的路径。

本次运行使用**单节点八张 80 GB Hopper 世代 GPU**，micro-batch 4、梯度累积 16
（8 × 4 × 16 × 2,048 = 1,048,576 tokens/更新）。训练耗时 280,802 s（约 78.0 h），
中位约 5.69 s/更新（约 184,300 tokens/s，理论 MFU 约 0.109，624.0 GPU 小时）；计划内
评测另耗 19,703 s。运行于 2026-12-14 启动，2026-12-18 以退出码 0 完成。

## 训练稳定性

训练平稳，公开曲线保留全部记录事件。运行中没有任何人工干预、续训或超参修改。

- 全部 4,689 个训练事件中，梯度范数从未超过 **5.91**（峰值出现在 42,790 步）；没有
  任何事件超过 100，也没有任何非有限的 loss 或梯度范数。记录到的最大训练 loss 是
  第 1 步的 10.40；最终 loss 为 2.2036。
- 旧运行的异常区间全部干净：约 2,700 步梯度范数峰值 1.19；3,900–4,400 步峰值 1.22
  （峰值在 4,310 步）；约 16,700 步峰值 1.71；约 18,250 步峰值 1.85；约 40,900 步峰值 5.12。
- 冻结的原生 `x0_lambdas` 保持在初始化范围 [0.05, 0.20]（旧运行中训练的标量达到约
  [−150, 331]）；训练的替代副本最终有界，范围 [−1.11, 4.61]。逐参数范数保持有界
  （最大的 transformer block 权重矩阵 L2 范数约 319，MLP c_fc；不含 embeddings）。
- 周期验证 BPB 从初始化的 3.1687 降至最终更新的 0.6710，只有小幅波动、没有尖峰；
  在每个 CORE 检查点都下降（0.7808、0.7659、0.7400、0.7134、0.6878、0.6710）。

## 局限

单一 seed 42，训练上下文 2,048 tokens。CORE 仍低于 Dense 基线。实现是参考插件：递推
使用 FLA 融合 chunk DPLR 内核，而非官方优化的 RWKV-7 内核；纯 torch chunk 形式是等价性
参考（测试覆盖输出与梯度）。辅助配方是有记录的适配（单一共享辅助 lr；插件内逐参数
裁剪弱于官方全局范数裁剪）。RWKV-7 没有 value embedding 接口，因此丢弃骨干的 value
embeddings（恢复它们是单独的后续工作），并用无参数的 RMSNorm 替代论文的 LayerNorm
前置归一化与 ln_out。

[运行记录](https://github.com/limezc/NextTransformer/blob/feat/rwkv7-official-recipe/results/runs/rwkv7_adamw.json) ·
[累计审计](https://github.com/limezc/NextTransformer/blob/feat/rwkv7-official-recipe/evidence/audits/rwkv7_adamw.json)
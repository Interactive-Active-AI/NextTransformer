---
title: 排行榜
description: 同一参考协议下完成的正式训练，以及各方法与 Dense 基线的差值。
---

[Final BPB ↓](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=bpb) · [加权 CORE-22 ↑](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=core) · [等权 CORE ↑](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=equal) · [MoE 各预算](../../moe/results/)

**Dense · 49.152B** 默认按第 46,875 步的独立 Final BPB 从低到高排名。下游评测使用[加权 CORE-22](../scoring/)，同时保留原等权分。Δ 为该项减去 Dense Baseline。点击模型名可查看原始记录。

缺少独立终评时，BPB 留空，不用定期验证值补位。† 表示历史记录的 `complete=false`，‡ 表示按竞技场规则只参加 CORE 排名。用 `python -m nexttransformer.export_run --summary` 复现下表，或加 `--metric core`、`--metric equal` 切换排序。

<div class="nt-ranking" role="region" tabindex="0" aria-label="Dense 排行榜">

<!-- generated:leaderboard -->
| 排名 | 模型 | 模型族 | Final BPB ↓ | Δ BPB | CORE-22 ↑ | Δ CORE | 等权 ↑ | GFLOPs/token |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | [Loomformer](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/loomformer_v2.json) | 残差 | 0.649912 | -0.014548 | 40.495 | +5.280 | 39.107 | 4.718 |
| 2 | [Temporal-CLB](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/temporal_clb.json) | 残差 | 0.650941 | -0.013519 | 38.135 | +2.920 | 36.737 | 4.667 |
| 3 | [Clean-CLB](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/clean_clb.json) | 残差 | 0.652031 | -0.012429 | 38.203 | +2.988 | 36.681 | 4.711 |
| 4 | [ButterflyRes](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/butterfly_res.json) | 残差 | 0.652595 | -0.011865 | 38.121 | +2.905 | 36.757 | 4.713 |
| 5 | [Clean-CLB S=4](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/clean_clb_s4.json) | 残差 | 0.653832 | -0.010628 | 38.668 | +3.452 | 37.488 | 4.714 |
| 6 | [GDN-CLB](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/gdn_clean_clb.json) | 混合 | 0.654304 | -0.010156 | 37.127 | +1.912 | 35.443 | 4.698 |
| 7 | [MSAR](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/msar.json) | 残差 | 0.658278 | -0.006182 | 37.726 | +2.511 | 36.745 | 4.716 |
| 8 | [mHC](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/mhc.json) | 残差 | 0.658908 | -0.005553 | 36.848 | +1.632 | 35.328 | 4.674 |
| 9 | [SimpleHC](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/simplehc.json) | 残差 | 0.660070 | -0.004390 | 36.680 | +1.464 | 35.113 | 4.693 |
| 10 | [AttnRes](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/attnres.json) | 残差 | 0.660217 | -0.004243 | 35.670 | +0.455 | 33.997 | 4.680 |
| 11 | [Canon A–D](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/canon_abcd.json) | 其他 | 0.661404 | -0.003056 | 36.302 | +1.086 | 34.935 | 4.683 |
| 12 | [HC](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/hc.json) | 残差 | 0.661683 | -0.002777 | 36.710 | +1.495 | 35.094 | 4.698 |
| 13 | [GDN–MHA 3:1](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/gdn_hybrid.json) | 混合 | 0.661963 | -0.002498 | 35.401 | +0.186 | 33.372 | 4.704 |
| 14 | [Static SConv](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/sconv_out.json) | 其他 | 0.662302 | -0.002158 | 36.310 | +1.095 | 34.530 | 4.678 |
| 15 | [Hyperloop-CLB](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/hyperloop_clean_clb.json) | 循环 | 0.662718 | -0.001742 | 36.717 | +1.501 | 35.249 | 4.699 |
| 16 | [GDN–MHA 1:1](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/gdn_hybrid_swa.json) | 混合 | 0.662907 | -0.001553 | 35.532 | +0.317 | 33.661 | 4.647 |
| 17 | [GDN–QSA](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/qsa_hybrid.json) | 混合 | 0.663760 | -0.000701 | 35.153 | -0.062 | 33.002 | 4.692 |
| 18 | [GDN–SWA](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/gdn_hybrid_swa512.json) | 混合 | 0.663800 | -0.000661 | 35.007 | -0.209 | 33.089 | 4.686 |
| 19 | [XSA](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/xsa.json) | 其他 | 0.664079 | -0.000381 | 34.181 | -1.035 | 31.735 | 4.676 |
| 20 | [KDA](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/kda.json) | 线性 | 0.664387 | -0.000073 | 33.248 | -1.968 | 31.061 | 4.692 |
| 21 | **[Dense Baseline](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/dense_full.json)** | 基线 | 0.664460 | — | 35.215 | — | 33.095 | 4.675 |
| 22 | [Gated Attn (head)](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/gated_attention_headwise.json) | 其他 | 0.664678 | +0.000218 | 35.914 | +0.699 | 34.274 | 4.677 |
| 23 | [Dynamic-KV SConv](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/sconv_dynamic_out.json) | 其他 | 0.664908 | +0.000448 | 35.502 | +0.286 | 33.386 | 4.700 |
| 24 | [NSA](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/nsa.json)† | 稀疏 | 0.665103 | +0.000643 | 35.620 | +0.404 | 33.784 | 4.639 |
| 25 | [DSA](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/dsa.json)† | 稀疏 | 0.665161 | +0.000701 | 34.052 | -1.163 | 31.770 | 4.651 |
| 26 | [Inkling REL](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/inkling_rel.json) | 其他 | 0.665655 | +0.001195 | 35.111 | -0.104 | 33.173 | 4.630 |
| 27 | [SeerAttn-style](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/seer.json)† | 稀疏 | 0.665913 | +0.001453 | 33.321 | -1.895 | 30.810 | 4.660 |
| 28 | [GLA](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/gla.json) | 线性 | 0.666320 | +0.001860 | 33.222 | -1.994 | 31.109 | 4.701² |
| 29 | [Gated Attn (elem)](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/gated_attention.json) | 其他 | 0.666731 | +0.002271 | 35.203 | -0.012 | 33.584 | 4.642 |
| 30 | [GDN](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/gdn.json) | 线性 | 0.667272 | +0.002811 | 32.778 | -2.438 | 30.550 | 4.687 |
| 31 | [MoBA–MHA](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/moba_hybrid.json) | 混合 | 0.667620 | +0.003159 | 34.705 | -0.510 | 32.742 | 4.660 |
| 32 | [QSA](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/qsa.json)† | 稀疏 | 0.668083 | +0.003623 | 32.412 | -2.803 | 29.823 | 4.628 |
| 33 | [RWKV-7](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/rwkv7_adamw.json) | 线性 | 0.668420 | +0.003960 | 34.524 | -0.691 | 32.764 | 4.675 |
| 34 | [DeltaNet–MHA](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/deltanet_hybrid.json) | 混合 | 0.670325 | +0.005865 | 31.897 | -3.318 | 29.901 | 4.675 |
| 35 | [KDA–MLA-NoPE](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/kda_hybrid.json) | 混合 | 0.671160 | +0.006700 | 33.347 | -1.868 | 31.542 | 4.692 |
| 36 | [Standard Residual](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/residual_standard.json) | 残差 | 0.671214 | +0.006754 | 34.033 | -1.182 | 31.951 | 4.674 |
| 37 | [MoBA](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/moba.json)† | 稀疏 | 0.671396 | +0.006936 | 33.537 | -1.679 | 31.043 | 4.674 |
| 38 | [GQA](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/gqa.json) | 其他 | 0.671447 | +0.006987 | 34.462 | -0.753 | 32.625 | 4.687 |
| 39 | [Lightning](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/lightning.json) | 线性 | 0.672178 | +0.007718 | 32.048 | -3.167 | 29.809 | 4.648 |
| 40 | [MLA-QK](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/mla_qknorm.json) | 其他 | 0.673241 | +0.008781 | 34.480 | -0.736 | 32.533 | 4.670 |
| 41 | [Hyperloop](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/hyperloop.json) | 循环 | 0.673829 | +0.009369 | 34.096 | -1.119 | 32.139 | 4.666 |
| 42 | [MQA](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/mqa.json) | 其他 | 0.674317 | +0.009856 | 33.966 | -1.249 | 31.962 | 4.664 |
| 43 | [Fixed Recursive](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/fixed_recursive.json)† | 循环 | 0.675701 | +0.011241 | 34.236 | -0.979 | 32.447 | 4.663 |
| 44 | [DeltaNet](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/deltanet.json) | 线性 | 0.675966 | +0.011506 | 30.637 | -4.578 | 28.336 | 4.685² |
| 45 | [Parcae](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/parcae.json) | 循环 | 0.679147 | +0.014687 | 33.242 | -1.973 | 31.191 | 4.633 |
| 46 | [RetNet](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/retnet.json) | 线性 | 0.679692 | +0.015232 | 31.558 | -3.658 | 29.365 | 4.630 |
| 47 | [GSA + QK-norm](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/gsa_qknorm.json) | 线性 | 0.682638 | +0.018178 | 30.370 | -4.846 | 28.172 | 4.689 |
| 48 | [MLA-NoPE-QK](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/mla_nope_qknorm.json) | 其他 | 0.682963 | +0.018503 | 30.282 | -4.933 | 27.654 | 4.686 |
| 49 | [UT-ACT](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/ut_act.json)† | 循环 | 0.686641 | +0.022181 | 32.295 | -2.920 | 30.069 | 4.660 |
| 50 | [ELU-Norm](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/elu_qknorm.json) | 线性 | 0.697047 | +0.032587 | 26.031 | -9.184 | 23.044 | 4.652 |
| 51 | [Huginn](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/huginn.json)† | 循环 | 0.700871 | +0.036411 | 29.345 | -5.870 | 27.259 | 4.649 |
| 52 | [Ouro](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/ouro.json)† | 循环 | 0.704742 | +0.040282 | 29.878 | -5.337 | 27.698 | 4.658 |
| 53 | [DeepLoop](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/deeploop.json)† | 循环 | 0.714455 | +0.049995 | 27.909 | -7.306 | 25.454 | 4.661 |
| — | [AttnRes-Canon](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/attnres_full_canon_abcd.json)‡ | 残差 | 0.657754 | -0.006706 | 37.288 | +2.073 | 35.992 | 4.695 |
| — | [Circle Loop](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/circle.json) | 循环 | — | — | 31.202 | -4.013 | 28.972 | 4.977¹ |
| — | [SSSL](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/sssl.json) | 其他 | — | — | 35.601 | +0.386 | 33.785 | 4.775¹ |
| — | [LoopFormer](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/loopformer.json) | 循环 | — | — | 34.097 | -1.118 | 32.034 | 4.776¹ |
| — | [MoR](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/mor.json) | 循环 | — | — | 32.478 | -2.737 | 30.368 | 4.958¹ |
<!-- /generated:leaderboard -->

</div>

所有运行均为单种子，所用机器和 rank 数可能不同。排名展示观测结果，不代表差异具有统计显著性。算力仅在相同标记下可直接比较：

- 无标记：算子级账本。
- ¹：早期原生实现采用的矩阵 FLOPs 估算。
- ²：包括反向重放的算子级账本，与当次运行的冻结源码对应。

循环与稀疏方法报告训练器的累计审计，独立的运行目录审计仍在进行。两项混合架构结果已完成元数据审计，pilot 与续训验收尚待完成。各运行的具体情况见[运行说明](../runs/)。

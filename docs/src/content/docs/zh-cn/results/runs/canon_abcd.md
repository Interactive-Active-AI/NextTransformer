---
title: 独立 Canon A–D 层
description: 在 Dense 49B 协议下训练加入 Canon A–D 层的模型，并使用完整提示词评估 CORE-22。
---

独立 Canon（`canon_abcd`）将 AttnRes-Canon 的四处 Canon 层放到全注意力 Dense 架构上。
模型采用 23 层、1,536 隐藏宽度、12 个注意力头及 6,144 FFN 宽度。138 个四抽头卷积共增加
1,271,808 个参数，模型总计 1,357,082,376 个参数。训练使用种子 42，完成 46,875 次更新
（491.52 亿个输入 token）、189 次验证和 6 次 CORE-22 评估。

| 模型 | 周期验证 BPB | 独立最终验证 BPB | 最终 CORE ×100 | CORE 提示词设置 |
| --- | ---: | ---: | ---: | --- |
| Dense 基线（`dense_full`） | 0.667172 | 0.664460 | 33.0952 | 左截断至 2,048 token |
| 独立 Canon（`canon_abcd`） | 0.664166 | 0.661404 | 34.9347 | 完整提示词 |
| AttnRes-Canon（`attnres_full_canon_abcd`） | 0.660520 | 0.657754 | 35.9921 | 左截断至 2,048 token |

独立最终训练 BPB 为 0.663469。在这次单种子比较中，Canon 的独立最终验证 BPB 比 Dense 低
0.003056。两个已发布对照的 CORE 使用历史截断设置。Canon 每次均以完整提示词评估全部 22 个任务，
最长提示词为 5,835 token。第 8,000、16,000、24,000、32,000、40,000 和 46,875 步的
CORE ×100 分别为 23.6175、23.1300、27.5714、27.6826、33.1492 和 34.9347。

正式训练使用固定源码
[`bb806ea`](https://github.com/jxlog/NextTransformer/commit/bb806ead30e24f30b6513b3656137c5ce0d6459f)，
每个作业在单节点上使用 8 个 GPU rank，微批量为 1，梯度累积为 64，并使用 BF16、SDPA 和
PyTorch 2.9.1+cu128。第一段保存了第 8,389 步的完整检查点，随后启动脚本在 shell 退出时失败。
队列中的交接作业在训练开始前退出。最终作业从第 8,389 步恢复模型、优化器和数据游标，并在一次
资源分配内完成剩余训练。累计审计核对了两段训练和最终检查点。

计算量证明和累计审计均报告每个输入 token 需要 4.682928 GFLOPs，比 SSSL 锚点高 0.225369%，
训练总计算量为 2.301753e20 FLOPs，预算异常为零。训练账本记录了 811.1 GPU 小时的更新耗时。
第 500 步及之后记录的更新耗时中位数为 7.626 秒（137,497 token/s），理论 MFU 中位数为 0.0814。
记录的显存峰值为 22.31 GiB。最终模型检查点的 SHA-256 为
`3b7470e02dbb8ef6436b534e30d85fef42b53104c8e1a07d9126a746bade748c`。

[方法提案](https://github.com/Interactive-Active-AI/NextTransformer/issues/74) ·
[正式结果](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/canon_abcd.json) ·
[累计审计](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/evidence/audits/canon_abcd.json) ·
[最终检查点](https://huggingface.co/jxlog/nextt-reference-canon-abcd-49b)

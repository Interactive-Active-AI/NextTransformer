---
title: Hyperloop
description: 包裹在超连接中的循环中间块；一次磁盘配额故障级联引发 NCCL 中断后分两段完成训练，并给出循环族内的对比。
---

Hyperloop（`hyperloop`）在第 46,875 步完成 49.152B tokens 的训练，种子 42。终点周期验证 BPB 为 **0.676524**，独立终验 BPB 为 **0.673829**（训练集 0.675730），CORE ×100 为 **32.1385**。布局按 SSSL 锚点做算力对齐：6 层 begin 栈执行一次，共享的 4 层中间栈循环三次，每次循环带超连接（sigmoid 读、2·sigmoid 写、对角 sigmoid 残差门）和逐循环位置嵌入，四条流取平均后 6 层 end 栈执行一次——宽度 1536、FFN 6144，共 24 次块执行，**956,528,359 参数**。累计训练开销为 **4.665965 GFLOPs/token**（低于 SSSL 锚点 0.138%），每条训练记录均与成本证明一致，预算异常为零。

| 纳入曲线的更新 | 训练段 | 训练源码 |
|---|---|---|
| 1–44,000 | 2026-12-13 09:21:54 → 2026-12-15 03:54:23（UTC+8） | `0b72a1b` |
| 44,001–46,875 | 2026-12-15 08:08:25 → 11:00:47（UTC+8），恢复段 | `0b72a1b` |

第一段以 `--resume never` 启动，记录到第 44,250 步（进度的 94.4%）后，rank 0 在写入第 44,250 步验证文件时遇到磁盘配额耗尽（`OSError: [Errno 122] Disk quota exceeded`）并退出；约 0.7 秒后其余 rank 以 NCCL 对等显存错误（`CUDA error: Invalid access of peer GPU memory over nvlink or a hardware error`，`cudaErrorContained`）中止，rank 4 收到 SIGABRT，训练器退出码 1。这是基础设施/存储层面的故障级联引发 NCCL 中断，而非模型或数值原因；日志并未证实硬件故障。中止前 loss 与梯度范数有限且平稳（第 500 步之后梯度范数最大 0.685）。原始日志已保留。恢复段在校验检查点 SHA-256 清单（全部九个文件）后，以 `--resume auto` 从 `checkpoint_00044000` 重启，重训第 44,001–46,875 步，未再复现故障，退出码 0。第一段第 44,001–44,250 步被覆盖，不计入发布账本；保留曲线严格递增。两段合计墙钟时间 45 小时 24 分 51 秒。

两段使用同一提交、配置与指纹：单节点 8 个数据并行 rank，每卡 microbatch 4、梯度累积 16 次（每次更新 1,048,576 tokens），bfloat16，SDPA 注意力，PyTorch 2.9.1+cu128、CUDA 12.8、NCCL 2.27.5。峰值显存每卡 27.87 GiB。两段重跑的 25 个记录步（44,010–44,250）中，单步 loss 最大差异 4.92e-4，梯度范数最大差异 0.117（第 44,240 步：0.2555 对 0.1389）——这是 250 个重训更新上 bf16 的非确定性，而非逐位一致；不做超出实测范围的保证。

在循环族内，Hyperloop 优于已发布的 LoopFormer-Fixed2（周期 BPB 0.679224、CORE 32.0341）：BPB 低 0.00270，CORE 高 0.10 分；但 LoopFormer 属于历史 native 赛道、采用矩阵 FLOPs 估算，算力口径不可比。Fixed Recursive 报告的 CORE 更高（32.4469），BPB 略差（0.678398），其独立只读审计尚未完成。相对全注意力 Dense 基线，Hyperloop 的 BPB 高 0.00935，CORE 低 0.96 分。所有运行均为单种子；排序是观测，不是统计结论。

只读审计覆盖全部 189 次计划验证、六次完整 CORE-22（复现中心化与聚合）、独立终验 BPB，以及两段一致的溯源（formal 模式、登记过的批量布局）。CORE-22 使用完整提示词、无截断（最长评测输入 5,835 tokens，训练上下文为 2,048 tokens）。

[运行数据](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/hyperloop.json) · [累计审计](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/evidence/audits/hyperloop.json) · [成本证明](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/evidence/costs/hyperloop-20261211/hyperloop.json)
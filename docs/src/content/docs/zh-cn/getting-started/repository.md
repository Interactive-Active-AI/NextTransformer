---
title: 仓库结构
description: 代码、配置、结果和证据分别放在哪里。
---

## 模型与实验

| 路径 | 用途 |
|---|---|
| [`nexttransformer/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/nexttransformer) | Dense 模型、训练与评测。开发[插件](../../guides/plugins/)从 `methods/` 开始，使用 [Python API](../library/) 从 `library/` 开始。 |
| [`moe/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/moe) | [4K MoE](../../moe/overview/) 方法和各预算对应的配置、审计与结果 |
| [`flash_residuals/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/flash_residuals) | [残差算子](../../guides/flash-residuals/)、示例与基准测试 |
| [`gym/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/gym) | [竞技场](../../arena/overview/)的智能体研究环境与工具 |
| [`nanochat/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/nanochat) | 锁定版本的上游数据加载、评测与优化器代码 |

<details>
<summary>Dense 命令行工具与共享代码</summary>

以 `python -m nexttransformer.<模块名>` 运行各模块。用 `prepare` 准备数据，`train` 训练，`evaluate` 和 `generate` 评测或试用检查点，再用 `audit_run` 和 `export_run` 审计并导出正式结果。`arena` 负责检查披露卡片及 PR 的改动范围。

在 `nexttransformer/` 下，`models/` 存放模型注册表和共享骨干，`protocol/` 定义成本核算和准入规则，`checks/` 提供回归测试和公开内容检查。

</details>

## 运行与比较模型

| 路径 | 用途 |
|---|---|
| [`configs/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/configs) | Dense 方法配置和[规模扩展研究](../../scaling/overview/)的实验设计 |
| [`launch/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/launch) | 环境搭建、torchrun 启动脚本 `train.sh` 和 Slurm 作业脚本 `slurm.sbatch` |
| [`requirements/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/requirements) | 额外依赖的版本约束。主环境使用 `pyproject.toml` 和 `uv.lock`。 |
| [`results/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/results) | 运行记录、模型卡片、竞技场披露和规模扩展实验结果 |
| [`evidence/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/evidence) | `costs/` 下的成本证明和 `audits/` 下的累计审计 |

将 [`docs/public/site.native.example.json`](../../../site.native.example.json) 复制到本地 `site.local.json`，再按[数据指南](../data/)填写机器路径。Git 会忽略 `*.local.json`。

Dense [排行榜](../../results/leaderboard/)通过 `nexttransformer/evaluation/scoring.py` 按[固定权重](../../results/scoring/)汇总各个任务的分数。已发布的运行记录仍保留原始总分。

## 测试与发布

| 路径 | 用途 |
|---|---|
| [`tests/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/tests) | 回归测试和 `tests/plugins/` 下的示例插件 |
| [`release/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/release) | Python 包和 Hugging Face 方法目录的发布工具 |
| [`website/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/website) | 基于 React 与 Vite 的交互式观测站 |
| [`docs/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/docs) | 中英文文档、可下载的模板和榜单生成脚本 |
| [`.github/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/.github) | CI 工作流、议题模板、README 图片、[行为准则](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/.github/CODE_OF_CONDUCT.md)和[安全策略](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/.github/SECURITY.md) |

[贡献指南](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/CONTRIBUTING.md)列出了各类改动涉及的文件和检查项。

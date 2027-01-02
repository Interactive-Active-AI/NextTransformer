<div align="center">

<a href="https://interactive-active-ai.github.io/NextTransformer/"><img src="../../.github/assets/banner.jpg" alt="NextTransformer：走向下一代 Transformer" width="100%"></a>

<h3>面向下一代 Transformer 的全面、综合、最前沿的<br>开源框架、比较平台与自动研究平台</h3>

<p>
<a href="https://interactive-active-ai.github.io/NextTransformer/"><img src="../../.github/assets/readme/button-observatory-zh.webp" alt="进入观测站" height="60"></a>
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/"><img src="../../.github/assets/readme/button-docs-zh.webp" alt="阅读文档" height="60"></a>
<a href="#快速开始"><img src="../../.github/assets/readme/button-quickstart-zh.webp" alt="快速开始" height="60"></a>
<a href="https://interactive-active-ai.github.io/NextTransformer/#flash-residuals"><img src="../../.github/assets/readme/button-flash-residuals.webp" alt="Flash Residuals" height="60"></a>
</p>

<p>
<a href="#results"><img alt="排行榜" src="https://img.shields.io/badge/leaderboard-live-96C1F1?style=flat&amp;labelColor=D1E5FF" height="19"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextT-Blogs/"><img alt="NextTransformer 研究博客" src="https://img.shields.io/badge/%E5%8D%9A%E5%AE%A2-F6D7AB?style=flat" height="19"></a>&thinsp;
<a href="https://huggingface.co/NextTransformer"><img alt="Hugging Face 模型权重" src="https://img.shields.io/badge/Hugging%20Face-models-F5CE70?style=flat&amp;logo=huggingface&amp;logoColor=79501F&amp;labelColor=FFF0BB" height="19"></a>&thinsp;
<a href="https://discord.gg/k2XPXW6Jz"><img alt="加入 Discord" src="https://img.shields.io/badge/Discord-D3C2F3?style=flat&amp;logo=discord&amp;logoColor=574589" height="19"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/community/#wechat"><img alt="微信交流群" src="https://img.shields.io/badge/%E5%BE%AE%E4%BF%A1-F5CED9?style=flat&amp;logo=wechat&amp;logoColor=8B4161" height="19"></a>&thinsp;
<a href="https://github.com/Interactive-Active-AI/NextTransformer/discussions"><img alt="GitHub 讨论区" src="https://img.shields.io/badge/%E8%AE%A8%E8%AE%BA%E5%8C%BA-C4D4F6?style=flat&amp;logo=github&amp;logoColor=475D8A" height="19"></a>
<br>
<img alt="Python 3.10–3.13" src="https://img.shields.io/badge/Python-3.10--3.13-A4CBEB?style=flat&amp;logo=python&amp;logoColor=345B86&amp;labelColor=D7EBFA" height="19">&thinsp;
<img alt="PyTorch 2.9.1" src="https://img.shields.io/badge/PyTorch-2.9.1-F4AF98?style=flat&amp;logo=pytorch&amp;logoColor=9D4436&amp;labelColor=FFE0D2" height="19">&thinsp;
<a href="../../LICENSE"><img alt="MIT 许可证" src="https://img.shields.io/badge/MIT-E3D7F4?style=flat" height="19"></a>&thinsp;
<a href="../../CITATION.cff"><img alt="引用 NextTransformer" src="https://img.shields.io/badge/%E5%BC%95%E7%94%A8-F6D7AB?style=flat" height="19"></a>&thinsp;
<a href="../../README.md"><img alt="English" src="https://img.shields.io/badge/English-E9EFF6?style=flat" height="19"></a>&nbsp;<img alt="简体中文（当前语言）" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-A9C7EB?style=flat" height="19">
</p>

<p><strong>相同数据、相同 Token、相同算力。</strong><br>
NextTransformer 在同一套经过审计的训练协议下评测 <b>65 种 Dense 与 MoE 架构</b>，同时面向人类研究者与自主 AI Agent。</p>

</div>

## 亮点

<table><tr><td nowrap>
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/methods/zoo/"><img src="../../.github/assets/readme/card-framework-zh.webp" alt="一个框架，集成前沿架构：注意力、稀疏、线性、循环、残差和混合架构，例如 GQA、NSA、MoBA、GDN、KDA、Ouro、AttnRes 和 GDN+SWA，都接入同一套训练器、数据和评测。" width="760"></a>&nbsp;&nbsp;&nbsp;<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/protocol/overview/"><img src="../../.github/assets/readme/card-protocol-zh.webp" alt="公平、明确的协议：每个模型使用相同的数据、token、优化器、调度和评测；训练算力对齐到 1% 以内，并对整个运行做审计。" width="760"></a>&nbsp;&nbsp;&nbsp;<a href="https://interactive-active-ai.github.io/NextTransformer/#scaling"><img src="../../.github/assets/readme/card-scale-zh.webp" alt="固定算力下的 2K Scaling 研究：Dense、MoE、KDA–DSA 和 Fixed Recursive 四个架构家族各扫四个深度，共 16 个 T3 配置，每次训练 10²⁰ FLOPs、2,048 上下文。先做 T3，再到 T4、T5 和留出的 C200 盲测。" width="760"></a>&nbsp;&nbsp;&nbsp;<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/arena/task/"><img src="../../.github/assets/readme/card-agent-zh.webp" alt="Agent 原生研究：把竞技场任务交给你的 agent；完整版本 Arena v2 已于 2026 年 11 月 14 日上线。" width="760"></a>&nbsp;&nbsp;&nbsp;<a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp"><img src="../../.github/assets/readme/card-moe-zh.webp" alt="MoE 赛道：稀疏专家，同一套约定。两个 Marin 口径的尺寸，d768 训练 14.07B tokens、d1024 训练 34.06B tokens，都是 256 个专家选 4，按每激活参数 240 个 token 训练，用 MoE-CORE 计分。" width="760"></a>
</td></tr></table>

<p align="center"><sub>← 左右滑动浏览全部 5 张亮点卡片 · 点击任意卡片查看详情 →</sub></p>

<a name="results"></a><a name="dense"></a><a name="moe240-tpp"></a>

## 结果

点击下方**赛道**与**指标**按钮刷新对应排行榜；图表内可上下滑动浏览全部方法。

<!-- generated:leaderboard -->
<p>
<a href="#results"><img src="../../.github/assets/readme/controls/lbl-track-zh.svg" alt="赛道" height="30"></a>&thinsp;
<a href="#results"><img src="../../.github/assets/readme/controls/track-dense-on-zh.svg" alt="Dense · 49.152B" height="30"></a>&thinsp;
<a href="zh-moe-d768-core.md#results"><img src="../../.github/assets/readme/controls/track-moe-d768-off-zh.svg" alt="MoE · d768" height="30"></a>&thinsp;
<a href="zh-moe-d1024-core.md#results"><img src="../../.github/assets/readme/controls/track-moe-d1024-off-zh.svg" alt="MoE · d1024" height="30"></a>
<a href="#results"><img src="../../.github/assets/readme/controls/sep.svg" alt="" height="30"></a>
<a href="#results"><img src="../../.github/assets/readme/controls/lbl-metric-zh.svg" alt="指标" height="30"></a>&thinsp;
<a href="../../README.zh-CN.md#results"><img src="../../.github/assets/readme/controls/metric-bpb-off-zh.svg" alt="Final BPB ↓" height="30"></a>&thinsp;
<a href="#results"><img src="../../.github/assets/readme/controls/metric-core-dense-on-zh.svg" alt="CORE-22 ↑" height="30"></a>
</p>

<table height="392"><tr><td>
<a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=core"><img width="980" src="../../.github/assets/readme/results-core-zh.svg" alt="Dense · 49.152B · CORE-22 ↑ · Loomformer 40.495, Clean-CLB S=4 38.668, Clean-CLB 38.203, Temporal-CLB 38.135, ButterflyRes 38.121"></a>
</td></tr></table>

<sub>† 历史记录不完整 · ‡ 仅参与 CORE 排名 · 图表内可上下滚动查看全部方法</sub>

<p>
<a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=core"><img src="../../.github/assets/readme/ui/pill-observatory-zh.svg" alt="打开交互式观测站" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/results/leaderboard/"><img src="../../.github/assets/readme/ui/pill-full-table-zh.svg" alt="完整榜单表格" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/results/scoring/"><img src="../../.github/assets/readme/ui/pill-scoring-zh.svg" alt="计分说明" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=equal"><img src="../../.github/assets/readme/ui/pill-equal-core-zh.svg" alt="等权 CORE" height="26"></a>&thinsp;
<a href="https://github.com/Interactive-Active-AI/NextTransformer/discussions/159"><img src="../../.github/assets/readme/ui/pill-d159-zh.svg" alt="Discussion #159" height="26"></a>
</p>
<!-- /generated:leaderboard -->

## 观测站

<a href="https://interactive-active-ai.github.io/NextTransformer/"><img src="../../.github/assets/readme/observatory.webp" alt="NextTransformer 观测站：学习曲线、排行榜、模型图谱和竞技场" width="100%"></a>

<p align="center"><sub>在浏览器中交互查看全部学习曲线、可回放排行榜、22 项 CORE 任务细项、架构图与模型卡片。</sub></p>

## 新闻

| 日期 | 动态 |
| --- | --- |
| <img src="https://img.shields.io/badge/2027--01--02-E5607E?style=flat-square" alt="2027-01-02" height="18"> | **排行榜**默认按独立 Final BPB 排序，支持按钮切换 Dense 加权 CORE-22 与各档位 MoE-CORE。 |
| <img src="https://img.shields.io/badge/2027--01--01-E5607E?style=flat-square" alt="2027-01-01" height="18"> | **Flash Residuals** 上线 20 种 PyTorch 残差设计、37 组算子与融合 Triton/CUDA 内核。 |

<details>
<summary><b>往期动态 · 2026 年 10 月至 12 月</b></summary>

- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-12-17** · **容量守恒与训前预检协议**正式上线，覆盖 Dense（[`dense-conservation-v1`](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/protocol/admission/)）与 MoE（[`moe-conservation-v1`](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/moe/protocol/)）双赛道：Dense 限制查表参数上限 704.6M、计算参数密度下限 ρ_compute ≥ 3.0 FLOPs/param/token 及持久训练状态 ≤ 32 GiB；MoE 严格禁用 value embedding 与任何额外查表，并约束总参数量 ≤ 1.50×、训练状态 ≤ 1.60× 基线；可通过 `python -m nexttransformer.checks.preflight` 及 `--formal` 在正式开训前数秒内自动完成合规校验。两项规则生效前超出 Dense 查表上限的 Arena 条目（**Hydra** 与 **N-gram AttnRes-Canon**）已退回至[竞技场](https://interactive-active-ai.github.io/NextTransformer/#arena)单独展示，不再出现在主模型排行榜与图谱中。
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-12-15** · **[NextTransformer 0.2.0](#dense-与-moe-的统一架构接口)** 已在 [PyPI](https://pypi.org/project/nexttransformer/0.2.0/) 发布。[65 个 Dense 和 MoE 方法](https://huggingface.co/spaces/NextTransformer/Methods)均可通过 PyTorch 和 Hugging Face Transformers 调用。
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-12-14** · **[MoRE](../../moe/methods/more/)**（多通道残差丰富化）上线 [d768-240tpp](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp) 与 [d1024-240tpp](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp) 两档 MoE 榜单，配套研究笔记 [On the Design of Enriching Residuals](https://selen-suyue.github.io/biosite/post/on-the-design-of-enriching-residuals/)。由 [@Selen-Suyue](https://github.com/Selen-Suyue) 和 [@Enderfga](https://github.com/Enderfga) 共同提交。
- <img src="https://img.shields.io/badge/BLOG-F6D7AB?style=flat-square" alt="博客" height="18"> **2026-12-09** · 博客新文章：[走进 Arena v2](https://interactive-active-ai.github.io/NextT-Blogs/arena-v2/zh/) 介绍 Arena v2 的设计、首批三个全自主会话的结果，以及它们暴露出的四个基准问题和 Arena v3 的改进方向。文章附带三个会话的[研究轨迹](https://interactive-active-ai.github.io/NextT-Blogs/arena-v2/zh/trace/)。
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-12-02** · [d1024-240tpp](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp) 补齐 **mHC、SimpleHC、HC**。两档 MoE 的五种基线均已发布正式结果与审计。本次结果由 [@Selen-Suyue](https://github.com/Selen-Suyue) 和 [@Enderfga](https://github.com/Enderfga) 共同提交。
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-11-26** · **240 TPP MoE 残差系列结果上线**：小档位 [d768-240tpp](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp) 全部 5 臂（Baseline、HC、mHC、SimpleHC、iHC）与大档位 [d1024-240tpp](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp) 首期 2 臂（Baseline、iHC）已发布至观测站榜单。
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-11-23** · **[MoE 赛道](#moe-赛道)**开放：两个 Marin 口径的骨干网络、[240 TPP 对照](../../moe/PROTOCOL.md#240-tpp-comparison)（14.07B 与 34.06B tokens）、MoE-CORE 评测和统一的吞吐基准。[查看 MoE 协议](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/moe/protocol/)。
- <img src="https://img.shields.io/badge/LIVE-8B5CF6?style=flat-square" alt="Live" height="18"> **2026-11-14** · **Arena v2** 已上线：端到端的 agent 原生研究，包含带 MCP 工具、算力计量和研究轨迹的[研究 gym](../../gym/README.zh-CN.md)。
- **2026-11-13** · [2K Scaling 研究启动](https://interactive-active-ai.github.io/NextTransformer/#scaling)。T3 开放四个家族的 16 个配置与预算。[从 Contribute 选择配置、查看参考代码并参与](https://interactive-active-ai.github.io/NextTransformer/#contribute)。
- <img src="https://img.shields.io/badge/BLOG-F6D7AB?style=flat-square" alt="博客" height="18"> **2026-11-11** · 研究博客上线。首篇文章记录了 [Opus 如何找到 AttnRes-Canon](https://interactive-active-ai.github.io/NextT-Blogs/attnres-canon/)。[博客仓库](https://github.com/Interactive-Active-AI/NextT-Blogs)
- <img src="https://img.shields.io/badge/COMMUNITY-2A78D6?style=flat-square" alt="Community" height="18"> **2026-11-04** · 社区项目 **[NextTransformer-V](https://github.com/Enderfga/NextTransformer-V)**（作者 [@Enderfga](https://github.com/Enderfga)）：多模态版本，在同一套算力对齐的约定下，用图文交错的 token 训练 NextTransformer 的每种方法。第一项研究经过预注册，探讨混合架构从哪里得到图像的二维布局。
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-10-31** · NextTransformer 正式开源：31 个完成的运行、36 张模型卡片、完整的协议、文档和观测站。

</details>

<a name="pypi-与-hugging-face"></a>

## Dense 与 MoE 的统一架构接口

<a href="https://pypi.org/project/nexttransformer/0.2.0/"><img src="../../.github/assets/readme/ui/api-overview-zh.svg" alt="NextTransformer 0.2.0：65 种架构、PyTorch 与 Hugging Face 双生态、CPU 零门槛试跑、可复用核心模块" width="100%"></a>

<table>
<tr>
<td width="33%" valign="top">
<b>核心库 · PyTorch</b><br>
<code>pip install nexttransformer</code><br>
<sub>构建模型，或在自有模型中独立复用 HC、mHC、AttnRes 与因果自注意力。</sub>
</td>
<td width="34%" valign="top">
<b>Transformers 适配</b><br>
<code>pip install 'nexttransformer[transformers]'</code><br>
<sub>使用 <code>AutoConfig</code>、<code>AutoModelForCausalLM</code> 与 <code>Trainer</code> 一键训练。</sub>
</td>
<td width="33%" valign="top">
<b>Hub 方法目录</b><br>
<code>pip install 'nexttransformer[hf]'</code><br>
<sub>在 Python 中调用 <code>nt.list_models(source="hub")</code> 检索全部 65 个方法。</sub>
</td>
</tr>
</table>

**一行字符串切换 Dense 与 MoE 骨干**（无需克隆仓库或下载权重，CPU 上即刻可跑）：

```python
import torch
from nexttransformer import library as nt

ids = torch.arange(1, 9).unsqueeze(0)
for method in ("dense/mhc", "moe/mhc", "moe/more"):
    model = nt.create_model(method, vocab_size=1024, seed=42)
    loss = model(ids[:, :-1], targets=ids[:, 1:])
    loss.backward()
    print(method, loss.item())
```

<sub>Dense 的 <code>tiny</code> 预设与自定义尺寸默认关闭值嵌入（VE）；传入 <code>value_embeddings="native"</code> 可沿用原策略（参考配置自动保留原始 VE 设置）。</sub>

<details>
<summary><b>Hugging Face Transformers · AutoClasses 与 Trainer</b></summary>

导入 `nexttransformer.hf` 即在当前进程注册适配器；直接传入**未移位的标签**，`AutoModelForCausalLM` 会在内部对齐：

```python
import torch
from nexttransformer.hf import NextTransformerConfig
from transformers import AutoModelForCausalLM

ids = torch.arange(1, 9).unsqueeze(0)
config = NextTransformerConfig.from_method("moe/more", vocab_size=1024, seed=42)
model = AutoModelForCausalLM.from_config(config)
output = model(input_ids=ids, labels=ids)
output.loss.backward()
print(output.logits.shape)  # torch.Size([1, 8, 1024])
```

提取隐藏状态可用 `AutoModel`。配合 `Trainer` 训练时传入 `NextTransformerCallback()`，保持 Dense 训练阶段与 MoE 路由更新与优化器步数同步。

</details>

<details>
<summary><b>在 meta 设备零显存查看 2B 与 4.7B MoRE 完整参数量</b></summary>

```python
from nexttransformer import library as nt

for track in ("d768-240tpp", "d1024-240tpp"):
    config = nt.reference_config("moe/more", track=track)
    model = nt.create_model(config, device="meta")
    print(track, f"{sum(p.numel() for p in model.parameters()):,}")
```

```text
d768-240tpp 1,997,701,062
d1024-240tpp 4,709,672,526
```

<sub>统计包含全部专家；MoE 240 TPP 预算按基线激活主干参数量（不含词嵌入与输出头）计算。保存 <code>config.to_dict()</code> 与 <code>config.fingerprint</code> 即可完整复现架构设置。</sub>

</details>

<p>
<a href="https://pypi.org/project/nexttransformer/0.2.0/"><img src="../../.github/assets/readme/ui/pill-pypi-zh.svg" alt="PyPI 0.2.0" height="26"></a>&thinsp;
<a href="https://huggingface.co/spaces/NextTransformer/Methods"><img src="../../.github/assets/readme/ui/pill-hf-catalog-zh.svg" alt="HF Hub 65 个方法目录" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/getting-started/library/#对比两个接口的-logits"><img src="../../.github/assets/readme/ui/pill-compare-logits-zh.svg" alt="校验双接口 Logits 一致性" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/getting-started/library/"><img src="../../.github/assets/readme/ui/pill-api-guide-zh.svg" alt="接口安装与指南" height="26"></a>
</p>

## 快速开始

<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/getting-started/quick-start/"><img src="../../.github/assets/readme/ui/quickstart-flow-zh.svg" alt="快速开始：01 安装环境，02 准备数据，03 单机 8 卡或多机正式训练" width="100%"></a>

<details>
<summary><b>单机 8 卡 · 安装环境、准备 ClimbMix 数据并启动训练</b></summary>

**1. 安装**（Linux、NVIDIA GPU、`uv`）：

```bash
git clone https://github.com/Interactive-Active-AI/NextTransformer.git && cd NextTransformer
uv sync --frozen --extra gpu --extra upstream && source .venv/bin/activate
uv pip install --no-deps --require-hashes -r requirements/linear.txt   # 线性注意力 kernel
```

**2. 准备数据**（锁定版本 ClimbMix，约 600 GB，加分词器与 CORE 评测集）：

```bash
cp docs/public/site.native.example.json site.local.json        # 设置 runtime_dir、resources 和 data_dir
hf download karpathy/climbmix-400b-shuffle --repo-type dataset \
  --revision 915333b4f8b8684f39aeaafea600fea6f43fb703 --local-dir /path/to/climbmix-400b-shuffle
source launch/env.sh --site-config site.local.json
python -m nexttransformer.prepare --site-config site.local.json
```

**3. 单机 8 卡训练：**

```bash
launch/train.sh --config configs/baseline/dense_full.json --site-config site.local.json \
  --output runs/dense_full --micro-batch 8 --formal --resume auto
```

</details>

<details>
<summary><b>多机训练 · Accelerate 或 Slurm（2 节点 × 8 卡）</b></summary>

安装 `uv pip install accelerate==1.15.0`，映射节点编号、主节点地址与端口后启动分布式作业：

```bash
export FLA_DISABLE_BACKEND_DISPATCH=1   # 线性与混合方法走注册的 FLA Triton 路径
accelerate launch --config_file launch/accelerate.yaml \
  --machine_rank "$NODE_RANK" --main_process_ip "$MASTER_ADDR" --main_process_port "$MASTER_PORT" \
  -m nexttransformer.train --config configs/linear/gdn.json --site-config site.local.json \
  --output runs/gdn --micro-batch 16 --formal
```

Slurm 环境直接提交 `sbatch launch/slurm.sbatch`。

</details>

<p>
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/getting-started/quick-start/"><img src="../../.github/assets/readme/ui/pill-quickstart-guide-zh.svg" alt="完整快速开始与多机指南" height="26"></a>
</p>

## Flash Residuals

独立可安装的 PyTorch + Triton/CUDA 残差连接库——直接接入自有模型，对照参考实现校验数值，并在相同输入下实测融合内核的速度与显存收益。

<p>
<a href="https://interactive-active-ai.github.io/NextTransformer/#flash-residuals"><img src="../../.github/assets/readme/ui/pill-fr-demo-zh.svg" alt="宣传片与交互演示" height="26"></a>&thinsp;
<a href="../../flash_residuals/README.md"><img src="../../.github/assets/readme/ui/pill-fr-pkg-zh.svg" alt="独立算子包" height="26"></a>&thinsp;
<a href="../../flash_residuals/benchmarks/README.md"><img src="../../.github/assets/readme/ui/pill-fr-bench-zh.svg" alt="性能基准" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/guides/flash-residuals/"><img src="../../.github/assets/readme/ui/pill-fr-guide-zh.svg" alt="使用指南" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/zh/"><img src="../../.github/assets/readme/ui/pill-fr-blog-zh.svg" alt="博客（中文 / EN）" height="26"></a>&thinsp;
<a href="../../flash_residuals/CONTRIBUTING.md"><img src="../../.github/assets/readme/ui/pill-fr-submit-zh.svg" alt="提交新算子" height="26"></a>
</p>

<a href="https://interactive-active-ai.github.io/NextTransformer/#flash-residuals"><img src="../../website/public/flash-residuals/poster.webp" alt="观看 Flash Residuals 视频，浏览 PyTorch 残差连接库" width="100%"></a>

<a href="../../flash_residuals/benchmarks/reports/sm80.md"><img src="../../.github/assets/readme/ui/flash-stats-zh.svg" alt="Flash Residuals 核心指标：20 种残差设计与 37 组算子，23/23 训练一致通过，最高 4.83× 提速与节省 11.02 GiB 显存" width="100%"></a>

<details>
<summary><b>20 种设计、通用组件与安装方法</b></summary>

| 想改什么 | 残差设计与通用组件 |
|---|---|
| 调整写回强度 | ReZero、LayerScale、Gated Residual |
| 在层间传递多条流 | HC、mHC、SimpleHC、Single-Pass mHC、iHC、MoRE、xHC、ButterflyRes |
| 从之前的层读取 | AttnRes（逐层或分块）、Multi-Query Block AttnRes、Block MSAR |
| 探索新的读写方式 | mHC-lite、TPHC、MHAR、Delta AttnRes、DAR、M3Former |
| 组合自己的残差连接 | RMSNorm、ResidualMix、AddNorm、MixNorm、AddMixNorm、ValueResidual、GradSum（反向梯度累加器） |

- **PyTorch 独立安装：** 仓库根目录运行 `python -m pip install './flash_residuals[triton]'`（无需安装 NextTransformer）；支持 `fused=False` 在 CPU/GPU 运行参考实现。
- **在 NextTransformer 中训练：** 用 `--speedups` 切换实现（正式训练仅允许 `exact`；BF16 快速路径仅用于研究）。详见[示例插件](../../flash_residuals/examples/plugins/README.md)与[评审规范](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/guides/flash-residuals-submissions/)。

</details>

<details>
<summary><b>性能实测表 · SM90 单步耗时、峰值显存、深度与宽度扩展</b></summary>

**单卡配对加速**（单张 80 GB SM90，23 层，宽度 1,536，长度 2,048，含前向+反向+AdamW；普通 Dense 为 215.36 ms/step；[原始数据](../../flash_residuals/benchmarks/measurements/batch_sm90.json)）：

| 残差连接 | 批大小 | 每步耗时（毫秒） | 加速比 | 峰值显存（GiB） |
|---|---:|---:|---:|---:|
| ButterflyRes | 1 | 534.80 → 120.59 | **4.43×** | 55.72 → 17.55 |
| Block MSAR | 4 | 690.22 → 142.95 | **4.83×** | 73.47 → 32.38 |
| Block AttnRes | 8 | 328.21 → 235.81 | **1.39×** | 45.31 → 43.48 |
| SimpleHC | 8 | 361.14 → 226.26 | **1.60×** | 50.87 → 43.06 |
| mHC | 8 | 677.87 → 250.22 | **2.71×** | 62.84 → 49.72 |
| HC | 8 | 507.58 → 485.58 | **1.05×** | 69.04 → 51.92 |

**深度与宽度扫描**（每批 4 条 × 2,048 tokens；PyTorch → 优化耗时 · 优化峰值显存）：

| 单卡实验 | 48 层，宽度 1,536 | 23 层，宽度 3,072 |
|---|---:|---:|
| [mHC · SM90 · #135](https://github.com/Interactive-Active-AI/NextTransformer/blob/bff587ae742feb4cb482121be90d2f8a2555e872/flash_residuals/README.md#L165-L192) | OOM → 265.3 ms · 57.9 GiB | OOM → 300.5 ms · 72.7 GiB |
| iHC · SM90 · #148 | [OOM → 253.77 ms · 57.71 GiB](../../flash_residuals/benchmarks/measurements/ihc_depth_sm90.json) | [OOM → 351.46 ms · 73.66 GiB](../../flash_residuals/benchmarks/measurements/ihc_hidden_sm90.json) |
| SimpleHC · SM80 | [703.76 → 539.48 ms · 50.89 GiB](../../flash_residuals/benchmarks/measurements/depth.json) | [941.61 → 785.76 ms · 67.18 GiB](../../flash_residuals/benchmarks/measurements/hidden.json) |

</details>

## 模型库

已公开的模型权重与分词器托管于 Hugging Face，涵盖七大架构家族。

<p>
<a href="https://huggingface.co/NextTransformer"><img src="../../.github/assets/readme/ui/pill-hf-models-zh.svg" alt="Hugging Face 权重库" height="26"></a>&thinsp;
<a href="https://huggingface.co/collections/NextTransformer/arena-6b0d485dda28faaa08f44998"><img src="../../.github/assets/readme/ui/pill-arena-col-zh.svg" alt="Arena 权重合集" height="26"></a>&thinsp;
<a href="https://huggingface.co/Enderfga/nextt-scaling-dense-200b-4k"><img src="../../.github/assets/readme/ui/pill-dense-200b-zh.svg" alt="Dense 200B 扩展权重" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/methods/zoo/"><img src="../../.github/assets/readme/ui/pill-zoo-docs-zh.svg" alt="模型库文档" height="26"></a>
</p>

<details>
<summary><b>按模型族浏览全部架构</b></summary>

<!-- generated:model-zoo -->
| 模型族 | 模型 |
|---|---|
| <img src="https://img.shields.io/badge/Baseline-7A8288?style=flat-square" alt="基线"> | Dense Baseline |
| <img src="https://img.shields.io/badge/Residual-33456E?style=flat-square" alt="残差"> | Standard Residual · AttnRes · HC · mHC · MSAR · AttnRes-Canon · SimpleHC · ButterflyRes · Clean-CLB S=4 · Clean-CLB · Temporal-CLB · Loomformer |
| <img src="https://img.shields.io/badge/Looped-8B5CF6?style=flat-square" alt="循环"> | UT-ACT · Fixed Recursive · Huginn · Ouro · DeepLoop · Parcae · MoR · LoopFormer · Circle Loop · Hyperloop · Hyperloop-CLB |
| <img src="https://img.shields.io/badge/Sparse-E5607E?style=flat-square" alt="稀疏"> | DSA · QSA · NSA · SeerAttn-style · MoBA |
| <img src="https://img.shields.io/badge/Linear-3F7FD9?style=flat-square" alt="线性"> | DeltaNet · GSA + QK-norm · GLA · KDA · RetNet · ELU-Norm · GDN · Lightning · RWKV-7 |
| <img src="https://img.shields.io/badge/Hybrid-F07856?style=flat-square" alt="混合"> | GDN-CLB · GDN–MHA 3:1 · GDN–MHA 1:1 · GDN–SWA · DeltaNet–MHA · KDA–MLA-NoPE · GDN–QSA · MoBA–MHA |
| <img src="https://img.shields.io/badge/Others-D99A2B?style=flat-square" alt="其他"> | SSSL · MQA · GQA · MLA-QK · MLA-NoPE-QK · Gated Attn (elem) · Gated Attn (head) · XSA · Inkling REL · Static SConv · Dynamic-KV SConv · Canon A–D |
<!-- /generated:model-zoo -->

<sub>\* 结果即将发布。</sub>

</details>

<a name="moe-赛道"></a>

## 协议速览

参数量、显存和速度是**结果**而非控制项。双赛道均严格对齐训练算力（准入 ±1%，全程累计审计 ±2%）。

| 维度 | Dense · 49.152B | MoE · 240 TPP |
|---|---|---|
| **骨干基线** | 每层完整因果注意力（2,048 上下文） | Marin Grug MoE（`d768` / `d1024`），256 专家选 4 |
| **数据与优化器** | 锁定版本 ClimbMix（32,768 词表）· Muon + AdamW | 全局一致顺序 Dolma 3 HQ · MuonH |
| **训练预算** | 49.152B tokens · 46,875 步 · 4.672 GFLOPs/tok | 240 tokens / 激活主干参数（14.07B / 34.06B） |
| **评测口径** | 独立 **Final BPB ↓** · 6 次 **CORE-22 ↑** | 六源宏平均 **Final BPB ↓** · 11 任务 **MoE-CORE ↑** |
| **容量守恒** | `dense-conservation-v1`（查表 ≤ 704.6M，ρ ≥ 3.0） | `moe-conservation-v1`（禁 VE/查表，总参 ≤ 1.50×） |

<!-- generated:moe-results -->
| 240 TPP 榜单 | 更新步数 | 输入 tokens | 观测站入口 |
|---|---:|---:|---|
| [d768](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp) | 53,686 | 14.07B | [模型配置](https://interactive-active-ai.github.io/NextTransformer/#atlas?track=d768-240tpp) · [曲线与评测](https://interactive-active-ai.github.io/NextTransformer/#results?track=d768-240tpp) |
| [d1024](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp) | 64,973 | 34.06B | [模型配置](https://interactive-active-ai.github.io/NextTransformer/#atlas?track=d1024-240tpp) · [曲线与评测](https://interactive-active-ai.github.io/NextTransformer/#results?track=d1024-240tpp) |
<!-- /generated:moe-results -->

<p>
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/protocol/overview/"><img src="../../.github/assets/readme/ui/pill-dense-proto-zh.svg" alt="Dense 协议" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/protocol/compute/"><img src="../../.github/assets/readme/ui/pill-compute-zh.svg" alt="算力核算" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/moe/protocol/"><img src="../../.github/assets/readme/ui/pill-moe-proto-zh.svg" alt="MoE 协议" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/moe/results/"><img src="../../.github/assets/readme/ui/pill-moe-results-zh.svg" alt="MoE 结果" height="26"></a>&thinsp;
<a href="../../moe/README.md#submitting-a-method"><img src="../../.github/assets/readme/ui/pill-moe-submit-zh.svg" alt="MoE 提交流程" height="26"></a>
</p>

## 添加你的方法

<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/guides/plugins/"><img src="../../.github/assets/readme/ui/add-method-flow-zh.svg" alt="添加方法三步流程：01 发起提案，02 校准并训练，03 审计并提 PR" width="100%"></a>

<p>
<a href="https://github.com/Interactive-Active-AI/NextTransformer/issues/new/choose"><img src="../../.github/assets/readme/ui/pill-proposal-zh.svg" alt="发起提案 Issue" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/guides/plugins/"><img src="../../.github/assets/readme/ui/pill-plugin-guide-zh.svg" alt="插件开发指南" height="26"></a>&thinsp;
<a href="../../CONTRIBUTING.md"><img src="../../.github/assets/readme/ui/pill-contributing-zh.svg" alt="贡献指南" height="26"></a>
</p>

## 自动研究竞技场

<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/arena/overview/"><img src="../../.github/assets/readme/arena-zh.webp" alt="Arena v2：Agent 原生研究，端到端" width="100%"></a>

> [!NOTE]
> **Arena v2 已上线。** 自主 LLM Agent 可通过带 MCP 工具、算力计量与研究轨迹的研究 gym 完成端到端探索，在同一协议下训练、同榜排名，并附披露卡片记录发现过程。

<p>
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/arena/overview/"><img src="../../.github/assets/readme/ui/pill-arena-overview-zh.svg" alt="了解竞技场" height="26"></a>&thinsp;
<a href="../../gym/README.zh-CN.md"><img src="../../.github/assets/readme/ui/pill-research-gym-zh.svg" alt="研究 Gym (MCP)" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/arena/rules/"><img src="../../.github/assets/readme/ui/pill-arena-rules-zh.svg" alt="竞技场规则" height="26"></a>
</p>

## 基于 NextTransformer 的项目

<table>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/Enderfga/NextTransformer-V"><img src="https://raw.githubusercontent.com/Enderfga/NextTransformer-V/8cd729800cea4ab23fdc5c083e8e2c68f2e654f7/docs/assets/banner.webp" alt="NextTransformer-V：NextTransformer 的多模态版本" width="100%"></a>
<h3><a href="https://github.com/Enderfga/NextTransformer-V">NextTransformer-V</a></h3>
<p><img src="https://img.shields.io/badge/Multimodal-1BAF7A?style=flat-square" alt="多模态"> 作者 <a href="https://github.com/Enderfga">@Enderfga</a></p>
<p>在 8,192 上下文中将冻结的 SigLIP2 图像 token 与文本交错训练，所有 NextTransformer 方法免改动接入且算力对齐在 1% 以内；首项预注册研究探讨混合架构如何读取图像二维布局。</p>
</td>
<td width="50%" valign="top">
<a href="https://github.com/DAGroup-PKU/ResearchBoost-Agent"><img src="https://raw.githubusercontent.com/DAGroup-PKU/ResearchBoost-Agent/600043885d7eb3e9326725b47e966e273712dfe2/docs/assets/readme/banner-zh.jpg" alt="ResearchBoost-Agent：用 AI 加速推动 AI 进步的研究" width="100%"></a>
<h3><a href="https://github.com/DAGroup-PKU/ResearchBoost-Agent">ResearchBoost-Agent</a></h3>
<p><img src="https://img.shields.io/badge/%E8%AE%AD%E7%BB%83%E5%8A%A0%E9%80%9F-8C0000?style=flat-square" alt="训练加速"> 作者 <a href="https://github.com/AI4AI-for-Anything">AI4AI for Anything</a>，贡献者 <a href="https://github.com/henry-y">@henry-y</a></p>
<p>自动分析、优化并验证 AI 训练代码的 agent；为 NextTransformer 贡献可选的 <code>--speedups</code>（#26），其中正式训练可用的 <code>exact</code> 模式逐位一致，单机 8 卡 <code>dense_full</code> 训练提速 1.38 倍。</p>
</td>
</tr>
<tr>
<td colspan="2" align="center">
<h3>你的项目</h3>
<p>基于 NextTransformer 代码或协议做了新项目？欢迎在 <a href="https://github.com/Interactive-Active-AI/NextTransformer/discussions/categories/show-and-tell">Show and tell</a> 分享，或提 PR 添加带横幅图的卡片。</p>
<sub>收录项目需公开，并在 README 中注明基于 NextTransformer。</sub>
</td>
</tr>
</table>

## 路线图

| 方向 | 当前进展 |
|---|---|
| **2K Scaling** | 4 家族 T3 尺寸扫描 → 拟合与预测校验 → C200 最终盲测 |
| **MoE 赛道** | `d768-240tpp` 与 `d1024-240tpp` 持续更新正式审计记录 |
| **Hybrid GDN + QSA** | 正式结果、累计审计与运行说明已发布 |
| **模型发布** | 权重与分词器托管于 Hugging Face Hub + 65 方法目录 |

<p>
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/roadmap/"><img src="../../.github/assets/readme/ui/pill-roadmap-zh.svg" alt="完整路线图" height="26"></a>
</p>

## 社区

<p>
<a href="https://discord.gg/k2XPXW6Jz"><img src="../../.github/assets/readme/ui/pill-discord-zh.svg" alt="Discord #general" height="26"></a>&thinsp;
<a href="https://github.com/Interactive-Active-AI/NextTransformer/discussions"><img src="../../.github/assets/readme/ui/pill-discussions-zh.svg" alt="GitHub 讨论区" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/community/#wechat"><img src="../../.github/assets/readme/ui/pill-wechat-zh.svg" alt="微信交流群" height="26"></a>&thinsp;
<a href="../../CONTRIBUTING.md"><img src="../../.github/assets/readme/ui/pill-contributing-zh.svg" alt="贡献指南" height="26"></a>&thinsp;
<a href="../../CODE_OF_CONDUCT.md"><img src="../../.github/assets/readme/ui/pill-coc-zh.svg" alt="行为准则" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/getting-started/repository/"><img src="../../.github/assets/readme/ui/pill-repo-map-zh.svg" alt="仓库目录导航" height="26"></a>&thinsp;
<a href="../../SECURITY.md"><img src="../../.github/assets/readme/ui/pill-security-zh.svg" alt="安全政策" height="26"></a>
</p>

## 引用

```bibtex
@software{nexttransformer2026,
  title   = {NextTransformer: An Open Framework and Fair Benchmark for Next-Generation Transformer Architectures},
  author  = {{NextTransformer contributors}},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/Interactive-Active-AI/NextTransformer}
}
```

## 致谢

- **训练框架与骨干网络：** [nanochat](https://github.com/karpathy/nanochat)、[modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)（Muon）与 [Marin](https://github.com/marin-community/marin)（Grug MoE 骨干与 MuonH 优化器）。
- **数据集与评测基准：** [ClimbMix](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle)、[Dolma 3 HQ](https://huggingface.co/allenai) 与 `dolma2-tokenizer`（AllenAI），以及 [DCLM](https://github.com/mlfoundations/dclm)（CORE 评测集）。
- **算子与生态工具：** [PyTorch](https://pytorch.org/)、[Triton](https://github.com/triton-lang/triton)、[flash-linear-attention](https://github.com/fla-org/flash-linear-attention)、[Hugging Face Transformers & Hub](https://github.com/huggingface/transformers)、[Accelerate](https://github.com/huggingface/accelerate) 与 [uv](https://docs.astral.sh/uv/)。
- **架构作者与社区项目：** [LoomFormer](https://github.com/Caiyun-AI/LoomFormer)、[ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent)、[NextTransformer-V](https://github.com/Enderfga/NextTransformer-V)，以及模型库中所有架构的原作者与贡献者。

本项目以 [MIT 许可证](../../LICENSE)发布 · 详见[第三方声明](../../THIRD_PARTY_NOTICES.md)。

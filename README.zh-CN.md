<div align="center">

<a href="https://interactive-active-ai.github.io/NextTransformer/"><img src=".github/assets/banner.jpg" alt="NextTransformer：走向下一代 Transformer" width="100%"></a>

<h3>面向下一代 Transformer 的全面、综合、最前沿的<br>开源框架、比较平台与自动研究平台</h3>

<p>
<a href="https://interactive-active-ai.github.io/NextTransformer/"><img src=".github/assets/readme/button-observatory-zh.webp" alt="进入观测站" height="60"></a>
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/"><img src=".github/assets/readme/button-docs-zh.webp" alt="阅读文档" height="60"></a>
<a href="#快速开始"><img src=".github/assets/readme/button-quickstart-zh.webp" alt="快速开始" height="60"></a>
<a href="https://interactive-active-ai.github.io/NextTransformer/#flash-residuals"><img src=".github/assets/readme/button-flash-residuals.webp" alt="Flash Residuals" height="60"></a>
</p>

<p>
<a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard"><img alt="排行榜" src="https://img.shields.io/badge/leaderboard-live-96C1F1?style=flat&amp;labelColor=D1E5FF" height="19"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextT-Blogs/"><img alt="NextTransformer 研究博客" src="https://img.shields.io/badge/%E5%8D%9A%E5%AE%A2-F6D7AB?style=flat" height="19"></a>&thinsp;
<a href="https://huggingface.co/NextTransformer"><img alt="Hugging Face 模型权重" src="https://img.shields.io/badge/Hugging%20Face-models-F5CE70?style=flat&amp;logo=huggingface&amp;logoColor=79501F&amp;labelColor=FFF0BB" height="19"></a>&thinsp;
<a href="https://discord.gg/k2XPXW6Jz"><img alt="加入 Discord" src="https://img.shields.io/badge/Discord-D3C2F3?style=flat&amp;logo=discord&amp;logoColor=574589" height="19"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/community/#wechat"><img alt="微信交流群" src="https://img.shields.io/badge/%E5%BE%AE%E4%BF%A1-F5CED9?style=flat&amp;logo=wechat&amp;logoColor=8B4161" height="19"></a>&thinsp;
<a href="https://github.com/Interactive-Active-AI/NextTransformer/discussions"><img alt="GitHub 讨论区" src="https://img.shields.io/badge/%E8%AE%A8%E8%AE%BA%E5%8C%BA-C4D4F6?style=flat&amp;logo=github&amp;logoColor=475D8A" height="19"></a>
<br>
<img alt="Python 3.10–3.13" src="https://img.shields.io/badge/Python-3.10--3.13-A4CBEB?style=flat&amp;logo=python&amp;logoColor=345B86&amp;labelColor=D7EBFA" height="19">&thinsp;
<img alt="PyTorch 2.9.1" src="https://img.shields.io/badge/PyTorch-2.9.1-F4AF98?style=flat&amp;logo=pytorch&amp;logoColor=9D4436&amp;labelColor=FFE0D2" height="19">&thinsp;
<a href="LICENSE"><img alt="MIT 许可证" src="https://img.shields.io/badge/MIT-E3D7F4?style=flat" height="19"></a>&thinsp;
<a href="CITATION.cff"><img alt="引用 NextTransformer" src="https://img.shields.io/badge/%E5%BC%95%E7%94%A8-F6D7AB?style=flat" height="19"></a>&thinsp;
<a href="README.md"><img alt="English" src="https://img.shields.io/badge/English-E9EFF6?style=flat" height="19"></a>&nbsp;<img alt="简体中文（当前语言）" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-A9C7EB?style=flat" height="19">
</p>

<p><strong>相同数据、相同 Token、相同算力。</strong><br>
NextTransformer 在同一套经过审计的训练协议下评测 <b>65 种 Dense 与 MoE 架构</b>，同时面向人类研究者与自主 AI Agent。</p>

</div>

## 亮点

<table><tr><td nowrap>
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/methods/zoo/"><img src=".github/assets/readme/card-framework-zh.webp" alt="一个框架，集成前沿架构：注意力、稀疏、线性、循环、残差和混合架构，例如 GQA、NSA、MoBA、GDN、KDA、Ouro、AttnRes 和 GDN+SWA，都接入同一套训练器、数据和评测。" width="760"></a>&nbsp;&nbsp;&nbsp;<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/protocol/overview/"><img src=".github/assets/readme/card-protocol-zh.webp" alt="公平、明确的协议：每个模型使用相同的数据、token、优化器、调度和评测；训练算力对齐到 1% 以内，并对整个运行做审计。" width="760"></a>&nbsp;&nbsp;&nbsp;<a href="https://interactive-active-ai.github.io/NextTransformer/#scaling"><img src=".github/assets/readme/card-scale-zh.webp" alt="固定算力下的 2K Scaling 研究：Dense、MoE、KDA–DSA 和 Fixed Recursive 四个架构家族各扫四个深度，共 16 个 T3 配置，每次训练 10²⁰ FLOPs、2,048 上下文。先做 T3，再到 T4、T5 和留出的 C200 盲测。" width="760"></a>&nbsp;&nbsp;&nbsp;<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/arena/task/"><img src=".github/assets/readme/card-agent-zh.webp" alt="Agent 原生研究：把竞技场任务交给你的 agent；完整版本 Arena v2 已于 2026 年 11 月 14 日上线。" width="760"></a>&nbsp;&nbsp;&nbsp;<a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp"><img src=".github/assets/readme/card-moe-zh.webp" alt="MoE 赛道：稀疏专家，同一套约定。两个 Marin 口径的尺寸，d768 训练 14.07B tokens、d1024 训练 34.06B tokens，都是 256 个专家选 4，按每激活参数 240 个 token 训练，用 MoE-CORE 计分。" width="760"></a>
</td></tr></table>

<sub>← 左右滑动浏览全部 5 张亮点卡片 · 点击任意卡片查看详情 →</sub>

<a name="dense"></a><a name="moe240-tpp"></a>

## 结果

在下方大榜单中**左右滑动**切换 **Dense / MoE** 与 **Final BPB ↓ / CORE ↑**，在图表内**上下滑动**查看全部方法。[计分说明](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/results/scoring/) · [Discussion #159](https://github.com/Interactive-Active-AI/NextTransformer/discussions/159)

<!-- generated:leaderboard -->
<table>
<thead><tr>
<th align="left"><kbd>Dense · 49.152B</kbd> &nbsp;Final BPB ↓ <sub>(53 项上榜)</sub></th>
<th align="left"><kbd>MoE · d768 · 240 TPP</kbd> &nbsp;Final BPB ↓ <sub>(13 项上榜)</sub></th>
<th align="left"><kbd>MoE · d1024 · 240 TPP</kbd> &nbsp;Final BPB ↓ <sub>(6 项上榜)</sub></th>
<th align="left"><kbd>Dense · 49.152B</kbd> &nbsp;CORE-22 ↑ <sub>(58 项上榜)</sub></th>
<th align="left"><kbd>MoE · d768 · 240 TPP</kbd> &nbsp;MoE-CORE ↑ <sub>(13 项上榜)</sub></th>
<th align="left"><kbd>MoE · d1024 · 240 TPP</kbd> &nbsp;MoE-CORE ↑ <sub>(6 项上榜)</sub></th>
</tr></thead>
<tbody><tr>
<td valign="top"><table height="352"><tr><td><a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=bpb"><img width="720" src=".github/assets/readme/results-zh.svg" alt="Dense · 49.152B · Final BPB ↓ · Loomformer 0.649912, Temporal-CLB 0.650941, Clean-CLB 0.652031, ButterflyRes 0.652595, Clean-CLB S=4 0.653832"></a></td></tr></table></td>
<td valign="top"><table height="352"><tr><td><a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp&amp;metric=bpb"><img width="720" src=".github/assets/readme/results-moe-d768-240tpp-zh.svg" alt="MoE · d768 · 240 TPP · Final BPB ↓ · MoRE 0.761122, iHC 0.762042, mHC 0.762873, KDA+ 0.763752, GDN-2 0.764353"></a></td></tr></table></td>
<td valign="top"><table height="352"><tr><td><a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp&amp;metric=bpb"><img width="720" src=".github/assets/readme/results-moe-d1024-240tpp-zh.svg" alt="MoE · d1024 · 240 TPP · Final BPB ↓ · MoRE 0.690196, mHC 0.690317, iHC 0.690883, SimpleHC 0.691212, HC 0.693229"></a></td></tr></table></td>
<td valign="top"><table height="352"><tr><td><a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=core"><img width="720" src=".github/assets/readme/results-core-zh.svg" alt="Dense · 49.152B · CORE-22 ↑ · Loomformer 40.495, Clean-CLB S=4 38.668, Clean-CLB 38.203, Temporal-CLB 38.135, ButterflyRes 38.121"></a></td></tr></table></td>
<td valign="top"><table height="352"><tr><td><a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp&amp;metric=core"><img width="720" src=".github/assets/readme/results-moe-d768-240tpp-core-zh.svg" alt="MoE · d768 · 240 TPP · MoE-CORE ↑ · KDA+ 25.384, GDN-2 25.296, MoRE 25.122, iHC 24.758, GDN 24.722"></a></td></tr></table></td>
<td valign="top"><table height="352"><tr><td><a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp&amp;metric=core"><img width="720" src=".github/assets/readme/results-moe-d1024-240tpp-core-zh.svg" alt="MoE · d1024 · 240 TPP · MoE-CORE ↑ · MoRE 35.995, mHC 35.988, iHC 35.533, SimpleHC 35.326, HC 34.632"></a></td></tr></table></td>
</tr></tbody>
</table>

<sub>† 历史记录不完整 · ‡ 仅参与 CORE 排名 · <a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=equal">等权 CORE ↗</a></sub>
<!-- /generated:leaderboard -->

[完整排行榜](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/results/leaderboard/) · [训练回放](https://interactive-active-ai.github.io/NextTransformer/#leaderboard) · [MoE d768](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp) · [MoE d1024](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp) · [MoE 结果](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/moe/results/) · [MoE 协议](#moe-赛道)

## 观测站

<a href="https://interactive-active-ai.github.io/NextTransformer/"><img src=".github/assets/readme/observatory.webp" alt="NextTransformer 观测站：学习曲线、排行榜、模型图谱和竞技场" width="100%"></a>

在浏览器中直接交互查看全部运行的学习曲线、可回放排行榜、22 项 CORE 任务细项、架构图与模型卡片。

## 新闻

- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2027-01-02** · **[排行榜](#结果)** 默认按独立 Final BPB 排序，支持切换 Dense 加权 CORE-22 与各档位 MoE-CORE。[计分说明](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/results/scoring/)
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2027-01-01** · **[Flash Residuals](#flash-residuals)** 上线 20 种 PyTorch 残差设计与融合算子。[打开交互演示](https://interactive-active-ai.github.io/NextTransformer/#flash-residuals)

<details>
<summary><b>往期动态 · 2026 年 10 月至 12 月</b></summary>

- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-12-17** · **容量守恒与训前预检协议**正式上线，覆盖 Dense（[`dense-conservation-v1`](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/protocol/admission/)）与 MoE（[`moe-conservation-v1`](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/moe/protocol/)）双赛道：Dense 限制查表参数上限 704.6M、计算参数密度下限 ρ_compute ≥ 3.0 FLOPs/param/token 及持久训练状态 ≤ 32 GiB；MoE 严格禁用 value embedding 与任何额外查表，并约束总参数量 ≤ 1.50×、训练状态 ≤ 1.60× 基线；可通过 `python -m nexttransformer.checks.preflight` 及 `--formal` 在正式开训前数秒内自动完成合规校验。两项规则生效前超出 Dense 查表上限的 Arena 条目（**Hydra** 与 **N-gram AttnRes-Canon**）已退回至[竞技场](https://interactive-active-ai.github.io/NextTransformer/#arena)单独展示，不再出现在主模型排行榜与图谱中。
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-12-15** · **[NextTransformer 0.2.0](#dense-与-moe-的统一架构接口)** 已在 [PyPI](https://pypi.org/project/nexttransformer/0.2.0/) 发布。[65 个 Dense 和 MoE 方法](https://huggingface.co/spaces/NextTransformer/Methods)均可通过 PyTorch 和 Hugging Face Transformers 调用。
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-12-14** · **[MoRE](moe/methods/more/)**（多通道残差丰富化）上线 [d768-240tpp](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp) 与 [d1024-240tpp](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp) 两档 MoE 榜单，配套研究笔记 [On the Design of Enriching Residuals](https://selen-suyue.github.io/biosite/post/on-the-design-of-enriching-residuals/)。由 [@Selen-Suyue](https://github.com/Selen-Suyue) 和 [@Enderfga](https://github.com/Enderfga) 共同提交。
- <img src="https://img.shields.io/badge/BLOG-F6D7AB?style=flat-square" alt="博客" height="18"> **2026-12-09** · 博客新文章：[走进 Arena v2](https://interactive-active-ai.github.io/NextT-Blogs/arena-v2/zh/) 介绍 Arena v2 的设计、首批三个全自主会话的结果，以及它们暴露出的四个基准问题和 Arena v3 的改进方向。文章附带三个会话的[研究轨迹](https://interactive-active-ai.github.io/NextT-Blogs/arena-v2/zh/trace/)。
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-12-02** · [d1024-240tpp](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp) 补齐 **mHC、SimpleHC、HC**。两档 MoE 的五种基线均已发布正式结果与审计。本次结果由 [@Selen-Suyue](https://github.com/Selen-Suyue) 和 [@Enderfga](https://github.com/Enderfga) 共同提交。
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-11-26** · **240 TPP MoE 残差系列结果上线**：小档位 [d768-240tpp](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp) 全部 5 臂（Baseline、HC、mHC、SimpleHC、iHC）与大档位 [d1024-240tpp](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp) 首期 2 臂（Baseline、iHC）已发布至观测站榜单。
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-11-23** · **[MoE 赛道](#moe-赛道)**开放：两个 Marin 口径的骨干网络、[240 TPP 对照](moe/PROTOCOL.md#240-tpp-comparison)（14.07B 与 34.06B tokens）、MoE-CORE 评测和统一的吞吐基准。[查看 MoE 协议](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/moe/protocol/)。
- <img src="https://img.shields.io/badge/LIVE-8B5CF6?style=flat-square" alt="Live" height="18"> **2026-11-14** · **Arena v2** 已上线：端到端的 agent 原生研究，包含带 MCP 工具、算力计量和研究轨迹的[研究 gym](gym/README.zh-CN.md)。
- **2026-11-13** · [2K Scaling 研究启动](https://interactive-active-ai.github.io/NextTransformer/#scaling)。T3 开放四个家族的 16 个配置与预算。[从 Contribute 选择配置、查看参考代码并参与](https://interactive-active-ai.github.io/NextTransformer/#contribute)。
- <img src="https://img.shields.io/badge/BLOG-F6D7AB?style=flat-square" alt="博客" height="18"> **2026-11-11** · 研究博客上线。首篇文章记录了 [Opus 如何找到 AttnRes-Canon](https://interactive-active-ai.github.io/NextT-Blogs/attnres-canon/)。[博客仓库](https://github.com/Interactive-Active-AI/NextT-Blogs)
- <img src="https://img.shields.io/badge/COMMUNITY-2A78D6?style=flat-square" alt="Community" height="18"> **2026-11-04** · 社区项目 **[NextTransformer-V](https://github.com/Enderfga/NextTransformer-V)**（作者 [@Enderfga](https://github.com/Enderfga)）：多模态版本，在同一套算力对齐的约定下，用图文交错的 token 训练 NextTransformer 的每种方法。第一项研究经过预注册，探讨混合架构从哪里得到图像的二维布局。
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-10-31** · NextTransformer 正式开源：31 个完成的运行、36 张模型卡片、完整的协议、文档和观测站。

</details>

<a name="pypi-与-hugging-face"></a>

## Dense 与 MoE 的统一架构接口

[PyPI 上的 NextTransformer 0.2.0](https://pypi.org/project/nexttransformer/0.2.0/) 提供 **65 个方法**（52 Dense、13 MoE），在 **PyTorch** 与 **Hugging Face Transformers**（[已注册为 Hub 第三方库](https://github.com/huggingface/huggingface.js/pull/3066)）中共用同一套方法名。以下示例可在 CPU 直接运行，无需克隆仓库或下载权重。

| 安装（Python 3.10–3.13） | 用途 |
| --- | --- |
| `pip install nexttransformer` | 构建 [PyTorch 模型](nexttransformer/library/README.md)，或复用 [HC、mHC、AttnRes 与因果自注意力](nexttransformer/layers/README.md) |
| `pip install 'nexttransformer[transformers]'` | 通过 [Transformers AutoClass](nexttransformer/hf/README.md) 构建模型并用 `Trainer` 从头训练 |
| `pip install 'nexttransformer[hf]'` | 使用 `nt.list_models(source="hub")` 查询 [Hugging Face Hub 方法目录](https://huggingface.co/spaces/NextTransformer/Methods) |

### PyTorch

用相同 batch、词表和随机种子初始化 Dense mHC、MoE mHC 与 MoRE（PyTorch 接口需将目标序列前移一位以预测下一个 token）：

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

提取隐藏状态可用 `AutoModel`。使用 [`Trainer`](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/getting-started/library/#用-trainer-训练一步) 时传入 `NextTransformerCallback()`，保持 Dense 训练阶段与 MoE 路由更新与优化器步数同步。

</details>

<details>
<summary><b>在 meta 设备上统计完整 MoRE 参数量（零显存占用）</b></summary>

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

总计包含**全部专家**（[MoE 协议](moe/PROTOCOL.md#240-tpp-comparison)按基线激活主干参数量排除词嵌入与输出头计算 token 预算）。可保存 `config.to_dict()` 与 `config.fingerprint` 记录架构设置。

</details>

[验证两个接口的 logits 一致性](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/getting-started/library/#对比两个接口的-logits) · [浏览全部方法](https://huggingface.co/spaces/NextTransformer/Methods) · [安装与升级](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/getting-started/library/)

## 快速开始

使用参考配置在 NVIDIA GPU 上训练（CPU 体验见[统一架构接口](#dense-与-moe-的统一架构接口)）。

<details>
<summary><b>单机 8 卡 · 安装环境、准备 ClimbMix 数据并启动训练</b></summary>

**1. 安装**（Linux、NVIDIA GPU、[uv](https://docs.astral.sh/uv/)）：

```bash
git clone https://github.com/Interactive-Active-AI/NextTransformer.git && cd NextTransformer
uv sync --frozen --extra gpu --extra upstream && source .venv/bin/activate
uv pip install --no-deps --require-hashes -r requirements/linear.txt   # 线性注意力 kernel
```

**2. 准备数据**（锁定版本的 ClimbMix，约 600 GB，加分词器与 CORE 评测集）：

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

安装 `uv pip install accelerate==1.15.0`，并将平台提供的节点编号、主节点地址和端口映射到以下三个变量后启动分布式作业：

```bash
export FLA_DISABLE_BACKEND_DISPATCH=1   # 线性与混合方法走注册的 FLA Triton 路径
accelerate launch --config_file launch/accelerate.yaml \
  --machine_rank "$NODE_RANK" --main_process_ip "$MASTER_ADDR" --main_process_port "$MASTER_PORT" \
  -m nexttransformer.train --config configs/linear/gdn.json --site-config site.local.json \
  --output runs/gdn --micro-batch 16 --formal
```

Slurm 环境可直接提交 `sbatch launch/slurm.sbatch`。[集群配置与其他节点数](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/getting-started/quick-start/#multi-node)

</details>

评测会在训练中按计划自动执行。冒烟测试、审计与导出见[快速开始指南](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/getting-started/quick-start/)。

## Flash Residuals

独立可安装的 PyTorch + Triton/CUDA 残差连接库，集成 **20 种残差设计**与 **[37 组算子和工具](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/zh/#operators)**——可直接接入你的模型，对照参考实现校验数值，并在相同输入下实测融合算子的耗时与显存。

[视频与交互演示](https://interactive-active-ai.github.io/NextTransformer/#flash-residuals) · [独立包](flash_residuals/README.md) · [基准测试](flash_residuals/benchmarks/README.md) · [使用指南](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/guides/flash-residuals/) · [博客（中文](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/zh/) / [EN）](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/) · [提交新算子](flash_residuals/CONTRIBUTING.md) · [评审规范](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/guides/flash-residuals-submissions/)

<a href="https://interactive-active-ai.github.io/NextTransformer/#flash-residuals"><img src="website/public/flash-residuals/poster.webp" alt="观看 Flash Residuals 视频，浏览 PyTorch 残差连接库" width="100%"></a>

- **训练一致性（SM80，50 步）：** [全部 23 组 Fast 对照实验](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/zh/#training)均通过，其中 **22 组每一步 loss 与全局梯度范数完全一致**（含 mHC 与 iHC 各 6 组随机种子）。
- **端到端提速与省显存：** [全部 9 组 SM80 计时配置](flash_residuals/benchmarks/reports/sm80.md)均更快更省——**mHC** 提速 **2.63×**（358.8 → 136.3 ms/step），**Dense Gated** 峰值节省 **11.02 GiB** 显存。

<details>
<summary><b>20 种设计、通用组件与安装方法</b></summary>

| 想改什么 | [残差设计](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/zh/#methods)与[通用组件](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/zh/#operators) |
|---|---|
| 调整写回强度 | ReZero、LayerScale、Gated Residual |
| 在层间传递多条流 | HC、mHC、SimpleHC、Single-Pass mHC、iHC、MoRE、xHC、ButterflyRes |
| 从之前的层读取 | AttnRes（逐层或分块）、Multi-Query Block AttnRes、Block MSAR |
| 探索新的读写方式 | mHC-lite、TPHC、MHAR、Delta AttnRes、DAR、M3Former |
| 组合自己的残差连接 | RMSNorm、ResidualMix、AddNorm、MixNorm、AddMixNorm、ValueResidual、GradSum（反向梯度累加器） |

- **PyTorch 独立使用：** 仓库根目录运行 `python -m pip install './flash_residuals[triton]'`（无需安装 NextTransformer）；支持 `fused=False` 在 CPU/GPU 运行参考实现。
- **在 NextTransformer 中训练：** 在配置选择残差方法并用 `--speedups` 切换实现（正式训练仅允许 `exact`；BF16 快速路径仅用于研究）。
- **自定义插件：** 参考 [Gated Residual 与 Single-Pass mHC 插件](flash_residuals/examples/plugins/README.md)。

</details>

<details>
<summary><b>性能实测表 · SM90 单步耗时、峰值显存、深度与宽度扩展</b></summary>

**单卡配对加速**（[batch_sm90.json](flash_residuals/benchmarks/measurements/batch_sm90.json)，单张 80 GB SM90，23 层，宽度 1,536，长度 2,048，含前向+反向+AdamW；普通 Dense 为 215.36 ms/step；[交互图](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/zh/#step)）：

| 残差连接 | 批大小 | 每步耗时（毫秒） | 加速比 | 峰值显存（GiB） |
|---|---:|---:|---:|---:|
| ButterflyRes | 1 | 534.80 → 120.59 | **4.43×** | 55.72 → 17.55 |
| Block MSAR | 4 | 690.22 → 142.95 | **4.83×** | 73.47 → 32.38 |
| Block AttnRes | 8 | 328.21 → 235.81 | **1.39×** | 45.31 → 43.48 |
| SimpleHC | 8 | 361.14 → 226.26 | **1.60×** | 50.87 → 43.06 |
| mHC | 8 | 677.87 → 250.22 | **2.71×** | 62.84 → 49.72 |
| HC | 8 | 507.58 → 485.58 | **1.05×** | 69.04 → 51.92 |

**深度与宽度扫描**（每批 4 条 × 2,048 tokens；PyTorch → 优化实现耗时 · 优化峰值显存；[扩展曲线](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/zh/#scaling)）：

| 单卡实验 | 48 层，宽度 1,536 | 23 层，宽度 3,072 |
|---|---:|---:|
| [mHC · SM90 · #135](https://github.com/Interactive-Active-AI/NextTransformer/blob/bff587ae742feb4cb482121be90d2f8a2555e872/flash_residuals/README.md#L165-L192) | OOM → 265.3 ms · 57.9 GiB | OOM → 300.5 ms · 72.7 GiB |
| iHC · SM90 · #148 | [OOM → 253.77 ms · 57.71 GiB](flash_residuals/benchmarks/measurements/ihc_depth_sm90.json) | [OOM → 351.46 ms · 73.66 GiB](flash_residuals/benchmarks/measurements/ihc_hidden_sm90.json) |
| SimpleHC · SM80 | [703.76 → 539.48 ms · 50.89 GiB](flash_residuals/benchmarks/measurements/depth.json) | [941.61 → 785.76 ms · 67.18 GiB](flash_residuals/benchmarks/measurements/hidden.json) |

</details>

## 模型库

已公开的模型权重托管在 [NextTransformer Hugging Face 主页](https://huggingface.co/NextTransformer)（**Models** 栏），涵盖 [Arena collection](https://huggingface.co/collections/NextTransformer/arena-6b0d485dda28faaa08f44998) 与贡献者发布的 [Dense（200B tokens 扩展实验）](https://huggingface.co/Enderfga/nextt-scaling-dense-200b-4k)。[排行榜](https://interactive-active-ai.github.io/NextTransformer/#leaderboard)收录全部已完成评测的模型。

<details>
<summary><b>按模型族浏览架构</b></summary>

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

\* 结果即将发布。论文、调整和配置见[模型库文档](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/methods/zoo/)。

</details>

## 协议速览

| | Dense 49.152B 协议 |
|---|---|
| **数据** | 锁定版本 ClimbMix · 32,768 分词器 · 2,048 上下文 · 全局一致样本顺序 |
| **预算** | 49.152B 输入 token · 46,875 次更新 × 1,048,576 tokens · seed 42 |
| **算力** | 每输入 token 4.672 GFLOPs（前向、反向、辅助与优化器）；准入 ±1%，全程 ±2% |
| **评测** | 189 个验证 BPB 检查点 · 6 次完整 CORE-22 · 独立 Final BPB |
| **基线** | Dense：每层完整因果注意力，在同一预算下训练 |

参数量、显存和速度是结果而非控制项。详见[协议说明](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/protocol/overview/)与[算力核算](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/protocol/compute/)。

## MoE 赛道

| | MoE 240 TPP 协议 |
|---|---|
| **骨干网络** | 两档 Marin compute-optimal Grug MoE（`d768` 与 `d1024`），256 专家选 4 |
| **数据与优化器** | 全局一致顺序的 Dolma 3 HQ · MuonH 优化器 |
| **Token 预算** | 按基线每个激活主干参数（不含词嵌入与输出头）训练 [240 TPP](moe/PROTOCOL.md#240-tpp-comparison) |
| **评测指标** | 独立六源宏平均 **Final BPB ↓**、11 任务 **MoE-CORE ↑**（中途 6 任务子集）及相对吞吐 |
| **准入与审计** | 准入算力 ±1%，全程累计审计 ±2% · `moe-conservation-v1`（禁用 VE 及额外查表） |

<!-- generated:moe-results -->
| 240 TPP 榜单 | 更新步数 | 输入 tokens | 观测站入口 |
|---|---:|---:|---|
| [d768](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp) | 53,686 | 14.07B | [模型配置](https://interactive-active-ai.github.io/NextTransformer/#atlas?track=d768-240tpp) · [曲线与评测](https://interactive-active-ai.github.io/NextTransformer/#results?track=d768-240tpp) |
| [d1024](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp) | 64,973 | 34.06B | [模型配置](https://interactive-active-ai.github.io/NextTransformer/#atlas?track=d1024-240tpp) · [曲线与评测](https://interactive-active-ai.github.io/NextTransformer/#results?track=d1024-240tpp) |
<!-- /generated:moe-results -->

[MoE 总览](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/moe/overview/) · [MoE 协议](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/moe/protocol/) · [`moe/`](moe/README.zh-CN.md) · [提交流程](moe/README.md#submitting-a-method)

## 添加你的方法

新方法与竞技场参赛项目共用同一套 3 步提交流程：

1. [开提案 issue](https://github.com/Interactive-Active-AI/NextTransformer/issues/new/choose) 讨论方法和实验计划。
2. 在自己的 fork 上实现插件，按统一算力预算完成校准，并用 `--formal` 完成正式训练。
3. 审计并导出结果后，向上游 `main` 提交**一个 PR**，并关联提案 issue。

从[插件指南](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/guides/plugins/)和 [CONTRIBUTING.md](CONTRIBUTING.md) 开始。

## 自动研究竞技场

<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/arena/overview/"><img src=".github/assets/readme/arena-zh.webp" alt="Arena v2：Agent 原生研究，端到端" width="100%"></a>

> [!NOTE]
> **Arena v2 已上线。** 自主 LLM Agent 可通过带 MCP 工具、算力计量与研究轨迹的[研究 gym](gym/README.zh-CN.md)完成端到端研究，在同一协议下训练、同榜排名，并附披露卡片说明发现过程。[了解竞技场](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/arena/overview/)

## 基于 NextTransformer 的项目

扩展 NextTransformer 的社区项目：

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
<p>自动分析、优化并验证 AI 训练代码的 agent；为 NextTransformer 贡献可选的 <code>--speedups</code>（<a href="https://github.com/Interactive-Active-AI/NextTransformer/pull/26">#26</a>），其中正式训练可用的 <code>exact</code> 模式逐位一致，单机 8 卡 <code>dense_full</code> 训练提速 1.38 倍。</p>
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

- **2K Scaling**：先完成 [T3 尺寸扫描](https://interactive-active-ai.github.io/NextTransformer/#scaling)，完善拟合与预测校验，最终在 C200 盲测。
- **MoE 赛道**：[240 TPP 榜单](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp)随正式记录持续更新。
- **Hybrid GDN + QSA**：正式结果、累计审计与[运行说明](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/results/runs/qsa_hybrid/)已发布。
- **模型发布**：权重托管在 [Hugging Face Hub](https://huggingface.co/NextTransformer/models)，已发布架构见[方法目录](https://huggingface.co/spaces/NextTransformer/Methods)。

详见[完整路线图](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/roadmap/)。

## 社区

- [Discord](https://discord.gg/k2XPXW6Jz)：加入 `#general` 交流（永久邀请链接）
- [微信交流群](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/community/#wechat)
- [GitHub Discussions](https://github.com/Interactive-Active-AI/NextTransformer/discussions)：提案、提问与交流

欢迎贡献代码与实验，详见 [CONTRIBUTING.md](CONTRIBUTING.md)、[行为准则](CODE_OF_CONDUCT.md)、[仓库目录](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/getting-started/repository/)与[安全政策](SECURITY.md)。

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

基于 [nanochat](https://github.com/karpathy/nanochat)，借鉴 [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)，使用 [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) 算子并在 [ClimbMix](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle) 上训练。感谢模型库中每个方法的作者。本项目以 [MIT 许可证](LICENSE)发布；详见[第三方声明](THIRD_PARTY_NOTICES.md)。

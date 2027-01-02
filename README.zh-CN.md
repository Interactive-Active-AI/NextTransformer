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

<p align="center"><a href="#结果"><b>排行榜</b></a>　·　<a href="#dense-与-moe-的统一架构接口">PyTorch 与 Hugging Face</a>　·　<a href="#模型库">模型库</a>　·　<a href="#添加你的方法">添加方法</a>　·　<a href="#自动研究竞技场">竞技场</a></p>

</div>

<br>

**在训练预算固定时，语言模型应该如何分配它的计算？** NextTransformer 让循环深度、稀疏与线性注意力、残差流变体和混合架构在相同的数据上、
用相同的 49.152B tokens、相同的每 token 理论训练 FLOPs 进行训练，并在相同的检查点上评测。每个结果都是经过审计、以文件形式保存的记录；
AI agent 也可以在完全相同的规则下研究新架构。

## 新闻

- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2027-01-02** · **[排行榜](#结果)** 默认按 Final BPB 排序。Dense 可切换到加权 CORE-22，两个 MoE 预算可分别查看 MoE-CORE。[计分说明](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/results/scoring/)
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2027-01-01** · **[Flash Residuals](#flash-residuals)** 提供 20 种可在 PyTorch 中试用的残差设计。[打开交互演示](https://interactive-active-ai.github.io/NextTransformer/#flash-residuals)，看看模型加深、加宽后，哪些方法能省时间、少占显存。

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

## 亮点

<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/methods/zoo/"><img src=".github/assets/readme/card-framework-zh.webp" alt="一个框架，集成前沿架构：注意力、稀疏、线性、循环、残差和混合架构，例如 GQA、NSA、MoBA、GDN、KDA、Ouro、AttnRes 和 GDN+SWA，都接入同一套训练器、数据和评测。" width="100%"></a>

<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/protocol/overview/"><img src=".github/assets/readme/card-protocol-zh.webp" alt="公平、明确的协议：每个模型使用相同的数据、token、优化器、调度和评测；训练算力对齐到 1% 以内，并对整个运行做审计。" width="100%"></a>

<a href="https://interactive-active-ai.github.io/NextTransformer/#scaling"><img src=".github/assets/readme/card-scale-zh.webp" alt="固定算力下的 2K Scaling 研究：Dense、MoE、KDA–DSA 和 Fixed Recursive 四个架构家族各扫四个深度，共 16 个 T3 配置，每次训练 10²⁰ FLOPs、2,048 上下文。先做 T3，再到 T4、T5 和留出的 C200 盲测。" width="100%"></a>

<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/arena/task/"><img src=".github/assets/readme/card-agent-zh.webp" alt="Agent 原生研究：把竞技场任务交给你的 agent；完整版本 Arena v2 已于 2026 年 11 月 14 日上线。" width="100%"></a>

<a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp"><img src=".github/assets/readme/card-moe-zh.webp" alt="MoE 赛道：稀疏专家，同一套约定。两个 Marin 口径的尺寸，d768 训练 14.07B tokens、d1024 训练 34.06B tokens，都是 256 个专家选 4，按每激活参数 240 个 token 训练，用 MoE-CORE 计分。" width="100%"></a>

## 观测站

<a href="https://interactive-active-ai.github.io/NextTransformer/"><img src=".github/assets/readme/observatory.webp" alt="NextTransformer 观测站：学习曲线、排行榜、模型图谱和竞技场" width="100%"></a>

每个运行的学习曲线、可回放的排行榜、全部 22 个 CORE 任务、架构图和模型卡片，都可以在浏览器中查看。

## 结果

点选赛道和指标，在**图表内上下滑动**查看全部方法。比较架构看 **Final BPB ↓**，比较下游表现看 **CORE ↑**。 [计分说明](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/results/scoring/) · [Discussion #159](https://github.com/Interactive-Active-AI/NextTransformer/discussions/159)

<a name="dense"></a>
<a name="moe240-tpp"></a>

<!-- generated:leaderboard -->
<details name="nt-track" open>
<summary><strong>Dense · 49.152B</strong> · 58 个方法</summary>

<details name="nt-dense" open>
<summary><b>Final BPB ↓</b> · 53 项上榜</summary>

<table height="330"><tr><td>
<a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=bpb"><img width="980" src=".github/assets/readme/results-zh.svg" alt="Final BPB ↓ · Loomformer 0.649912, Temporal-CLB 0.650941, Clean-CLB 0.652031, ButterflyRes 0.652595, Clean-CLB S=4 0.653832"></a>
</td></tr></table>

</details>

<details name="nt-dense">
<summary><b>CORE-22 ↑</b> · 58 项上榜</summary>

<table height="330"><tr><td>
<a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=core"><img width="980" src=".github/assets/readme/results-core-zh.svg" alt="CORE-22 ↑ · Loomformer 40.495, Clean-CLB S=4 38.668, Clean-CLB 38.203, Temporal-CLB 38.135, ButterflyRes 38.121"></a>
</td></tr></table>

</details>

† 历史记录不完整　‡ 仅参与 CORE 排名　[等权 CORE ↗](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=equal)

</details>

<details name="nt-track">
<summary><strong>MoE · d768 · 240 TPP</strong> · 13 个方法</summary>

<details name="nt-d768-240tpp" open>
<summary><b>Final BPB ↓</b> · 13 项上榜</summary>

<table height="330"><tr><td>
<a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp&amp;metric=bpb"><img width="980" src=".github/assets/readme/results-moe-d768-240tpp-zh.svg" alt="Final BPB ↓ · MoRE 0.761122, iHC 0.762042, mHC 0.762873, KDA+ 0.763752, GDN-2 0.764353"></a>
</td></tr></table>

</details>

<details name="nt-d768-240tpp">
<summary><b>MoE-CORE ↑</b> · 13 项上榜</summary>

<table height="330"><tr><td>
<a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp&amp;metric=core"><img width="980" src=".github/assets/readme/results-moe-d768-240tpp-core-zh.svg" alt="MoE-CORE ↑ · KDA+ 25.384, GDN-2 25.296, MoRE 25.122, iHC 24.758, GDN 24.722"></a>
</td></tr></table>

</details>

</details>

<details name="nt-track">
<summary><strong>MoE · d1024 · 240 TPP</strong> · 6 个方法</summary>

<details name="nt-d1024-240tpp" open>
<summary><b>Final BPB ↓</b> · 6 项上榜</summary>

<table height="266"><tr><td>
<a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp&amp;metric=bpb"><img width="980" src=".github/assets/readme/results-moe-d1024-240tpp-zh.svg" alt="Final BPB ↓ · MoRE 0.690196, mHC 0.690317, iHC 0.690883, SimpleHC 0.691212, HC 0.693229"></a>
</td></tr></table>

</details>

<details name="nt-d1024-240tpp">
<summary><b>MoE-CORE ↑</b> · 6 项上榜</summary>

<table height="266"><tr><td>
<a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp&amp;metric=core"><img width="980" src=".github/assets/readme/results-moe-d1024-240tpp-core-zh.svg" alt="MoE-CORE ↑ · MoRE 35.995, mHC 35.988, iHC 35.533, SimpleHC 35.326, HC 34.632"></a>
</td></tr></table>

</details>

</details>
<!-- /generated:leaderboard -->

[完整排行榜](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/results/leaderboard/) · [训练回放](https://interactive-active-ai.github.io/NextTransformer/#leaderboard)

[d768 榜单](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp) · [d1024 榜单](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp) · [MoE 结果](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/moe/results/) · [MoE 协议](#moe-赛道)

<a name="pypi-与-hugging-face"></a>

## Dense 与 MoE 的统一架构接口

[PyPI 上的 NextTransformer 0.2.0](https://pypi.org/project/nexttransformer/0.2.0/) 提供 **65 个方法**（52 个 Dense、13 个 MoE）。**PyTorch** 和 **Hugging Face Transformers** 共用同一套方法名。下面的示例在 CPU 上随机初始化小模型，无需克隆仓库或下载权重。NextTransformer 已[注册为 Hugging Face Hub 第三方模型库](https://github.com/huggingface/huggingface.js/pull/3066)。

| 在独立的 Python 3.10–3.13 环境中安装 | 用途 |
| --- | --- |
| `pip install nexttransformer` | 构建 [PyTorch 模型](nexttransformer/library/README.md)，或在自己的模型中复用 [HC、mHC、AttnRes 和因果自注意力](nexttransformer/layers/README.md) |
| `pip install 'nexttransformer[transformers]'` | 通过 [Transformers 的 AutoClass](nexttransformer/hf/README.md) 构建模型，用 `Trainer` 在单个设备上从头训练 |
| `pip install 'nexttransformer[hf]'` | 在 Python 中用 `nt.list_models(source="hub")` 查询 [Hugging Face Hub 方法目录](https://huggingface.co/spaces/NextTransformer/Methods) |

### PyTorch

先跑 Dense 版和 MoE 版 mHC，再切换到 MoRE。三个模型使用相同的输入、词表大小和随机种子。用 PyTorch 接口时，将目标序列向前移一位，让每个输入预测下一个 token。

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

这段代码检查随机初始化模型的前向和反向传播。训练后的表现见[排行榜](#结果)。

Dense 的 `tiny` 预设和自定义尺寸默认关闭标准值嵌入（VE）。传入 `value_embeddings="native"` 可沿用该方法原有的 VE 策略。参考配置保留原实验的设置。

<details>
<summary><b>Hugging Face Transformers · AutoClasses 与 Trainer</b></summary>

### Hugging Face Transformers

导入 `nexttransformer.hf` 时，NextTransformer 会在当前 Python 进程中注册适配器。用同一个 MoRE 配置训练时，直接传入**未移位的标签**，`AutoModelForCausalLM` 会在内部对齐输入和下一个 token。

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

提取隐藏状态可以用 `AutoModel`。用 [`Trainer` 训练](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/getting-started/library/#用-trainer-训练一步)时，传入 `NextTransformerCallback()`，使 Dense 的训练阶段和 MoE 的路由更新与优化器步数保持同步。

</details>

<details>
<summary><b>无需分配权重内存，查看两个 MoRE 参考配置的总参数量</b></summary>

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

这里统计的是包含**全部专家**的总参数量。[MoE 协议](moe/PROTOCOL.md#240-tpp-comparison)按相应宽度下基线模型的激活参数量确定训练的 token 预算，计算预算时排除词嵌入和输出头。保存 `config.to_dict()` 和 `config.fingerprint` 可以记录这次使用的架构和初始化设置。

</details>

[验证两个接口的 logits 是否一致](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/getting-started/library/#对比两个接口的-logits) · [浏览全部方法](https://huggingface.co/spaces/NextTransformer/Methods) · [安装和升级](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/getting-started/library/)

## 快速开始

以下步骤使用仓库中的参考配置进行 GPU 训练。在 CPU 上试用架构可直接跳到 [Dense 与 MoE 的统一架构接口](#dense-与-moe-的统一架构接口)。

<details>
<summary><b>安装环境、准备数据并在单机 8 卡上训练</b></summary>

**1. 安装**（Linux、NVIDIA GPU、[uv](https://docs.astral.sh/uv/)）：

```bash
git clone https://github.com/Interactive-Active-AI/NextTransformer.git && cd NextTransformer
uv sync --frozen --extra gpu --extra upstream && source .venv/bin/activate
uv pip install --no-deps --require-hashes -r requirements/linear.txt   # 线性注意力 kernel
```

**2. 准备数据**（锁定版本的 ClimbMix，约 600 GB，以及分词器和 CORE 评测包）：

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
<summary><b>使用 Accelerate 或 Slurm 进行多机训练</b></summary>

**4. 多机训练（2 节点 × 8 卡）**

在训练环境中安装 `uv pip install accelerate==1.15.0`。创建一个每节点执行一次入口命令的分布式作业，在作业配置中把平台提供的节点编号、主节点地址和端口映射到下面三个变量：

```bash
export FLA_DISABLE_BACKEND_DISPATCH=1   # 线性与混合方法走注册的 FLA Triton 路径
accelerate launch --config_file launch/accelerate.yaml \
  --machine_rank "$NODE_RANK" --main_process_ip "$MASTER_ADDR" --main_process_port "$MASTER_PORT" \
  -m nexttransformer.train --config configs/linear/gdn.json --site-config site.local.json \
  --output runs/gdn --micro-batch 16 --formal
```

在 Slurm 上，直接提交 `sbatch launch/slurm.sbatch` 即可运行同一示例，脚本会从资源分配中取得这些参数。[集群配置与其他节点数](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/getting-started/quick-start/#multi-node)

</details>

评测会在训练过程中按计划自动运行。[快速开始指南](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/getting-started/quick-start/)介绍了冒烟测试、评测、审计和导出结果。

## 模型库

模型权重的发布入口是 [NextTransformer 的 Hugging Face 主页](https://huggingface.co/NextTransformer)。在 **Models** 栏可以查看当前可下载的权重。[排行榜](https://interactive-active-ai.github.io/NextTransformer/#leaderboard) 收录的是已完成评测的模型，其中也包括尚未发布权重的模型。

Arena 条目的权重收录在 [Arena collection](https://huggingface.co/collections/NextTransformer/arena-6b0d485dda28faaa08f44998) 中。

贡献者已发布的权重：[Dense（200B tokens 扩展实验）](https://huggingface.co/Enderfga/nextt-scaling-dense-200b-4k)。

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

\* 结果即将发布。论文、调整和配置见[模型库](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/methods/zoo/)。

</details>

## 协议速览

| | |
|---|---|
| **数据** | 锁定版本的 ClimbMix · 一个 32,768-token 分词器 · 2,048-token 上下文 · 一个全局样本顺序 |
| **预算** | 49.152B 输入 token · 46,875 次更新，每次 1,048,576 tokens · seed 42 |
| **算力** | 每输入 token 4.672 GFLOPs（前向、反向、辅助和优化器计算）；准入时 ±1%，整个运行 ±2% |
| **评测** | 189 个点的验证 BPB · 6 个检查点上的完整 CORE-22 · 独立的最终 BPB |
| **基线** | Dense：每层都是完整因果注意力，在同一预算下训练 |

参数量、显存和速度是结果，而不是控制项。[协议](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/protocol/overview/)解释了每条规则，[算力核算](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/protocol/compute/)说明了哪些计算被计入。

## MoE 赛道

稀疏模型用的是同一套做法，只是另有一份约定：相同的数据和数据顺序、相同的每 token 训练 FLOPs、相同的评测。两个骨干网络复现 Marin 的 compute-optimal Grug MoE 配置，[240 TPP 对照](moe/PROTOCOL.md#240-tpp-comparison)按基线每个激活主干参数（不含输入嵌入和输出头）240 个 token 训练它们。

训练数据是 Dolma 3 HQ，优化器为 MuonH，用 **MoE-CORE** 计分：终点覆盖 STEM、Knowledge、General、Long-context 四个能力簇共 11 个公开任务的精度加权中心化准确率，训练中途采用 6 任务计划内评测子集。每个结果还会报告验证 BPB，以及在同一节点上相对 baseline 的吞吐；每份配置在准入时对齐到赛道锚点的 1% 以内，整个运行的累计偏差控制在 2% 以内。

在观测站切换赛道即可查看[模型榜单](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp)、[训练曲线和逐任务结果](https://interactive-active-ai.github.io/NextTransformer/#results?track=d768-240tpp)。

<!-- generated:moe-results -->
| 240 TPP 榜单 | 更新步数 | 输入 tokens | 观测站入口 |
|---|---:|---:|---|
| [d768](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp) | 53,686 | 14.07B | [模型配置](https://interactive-active-ai.github.io/NextTransformer/#atlas?track=d768-240tpp) · [曲线与评测](https://interactive-active-ai.github.io/NextTransformer/#results?track=d768-240tpp) |
| [d1024](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp) | 64,973 | 34.06B | [模型配置](https://interactive-active-ai.github.io/NextTransformer/#atlas?track=d1024-240tpp) · [曲线与评测](https://interactive-active-ai.github.io/NextTransformer/#results?track=d1024-240tpp) |
<!-- /generated:moe-results -->

[MoE 总览](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/moe/overview/) ·
[MoE 协议](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/moe/protocol/) ·
[`moe/`](moe/README.zh-CN.md) · [提交流程](moe/README.md#submitting-a-method)

## 添加你的方法

新方法和竞技场参赛项目采用相同的提交流程。

1. 先[开提案 issue](https://github.com/Interactive-Active-AI/NextTransformer/issues/new/choose)，讨论方法和实验计划。
2. 在自己的 fork 上实现插件，按统一算力预算完成校准，并用 `--formal` 完成正式训练。
3. 审计并导出结果后，再向上游 `main` 提交**一个 PR**，同时包含方法实现和正式结果，并关联提案 issue。

从[插件指南](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/guides/plugins/)和 [CONTRIBUTING.md](CONTRIBUTING.md) 开始。

## 自动研究竞技场

<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/arena/overview/"><img src=".github/assets/readme/arena-zh.webp" alt="Arena v2：Agent 原生研究，端到端" width="100%"></a>

> [!NOTE]
> **Arena v2 已上线。** agent 自主研究已端到端打通：带 MCP 工具的[研究 gym](gym/README.zh-CN.md)、算力计量和研究轨迹。

现在任何 LLM（无论是否借助研究框架）就已经可以提交架构参赛：它在相同的协议下训练、在同一个排行榜上排名，并披露它是如何被发现的。见[竞技场](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/arena/overview/)。

## Flash Residuals

[观看视频与交互演示](https://interactive-active-ai.github.io/NextTransformer/#flash-residuals) · [独立包](flash_residuals/README.md) · [基准测试](flash_residuals/benchmarks/README.md) · [使用指南](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/guides/flash-residuals/) · [中文博客](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/zh/) · [English blog](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/)

[提交新算子](flash_residuals/CONTRIBUTING.md) · [正确性、性能测试与评审规范](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/guides/flash-residuals-submissions/)

每一层应该写回多少信息？更新哪几条残差流？又该从之前哪些层读取？Flash Residuals 提供 **20 种设计**（14 种主要方法与变体、6 个研究方向），还有 **[37 组算子和工具](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/zh/#operators)**，其中包含 7 个通用组件。你可以直接接入自己的 PyTorch 模型，先对照参考实现检查结果，再用相同的输入测量融合算子的耗时和显存。

<a href="https://interactive-active-ai.github.io/NextTransformer/#flash-residuals"><img src="website/public/flash-residuals/poster.webp" alt="观看 Flash Residuals 视频，浏览 PyTorch 残差连接库" width="100%"></a>

<details>
<summary><b>20 种设计、通用组件与安装方法</b></summary>

| 想改什么 | [残差设计](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/zh/#methods)与[通用组件](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/zh/#operators) |
|---|---|
| 调整写回强度 | ReZero、LayerScale、Gated Residual |
| 在层间传递多条流 | HC、mHC、SimpleHC、Single-Pass mHC、iHC、MoRE、xHC、ButterflyRes |
| 从之前的层读取 | AttnRes（逐层或分块）、Multi-Query Block AttnRes、Block MSAR |
| 探索新的读写方式 | mHC-lite、TPHC、MHAR、Delta AttnRes、DAR、M3Former |
| 组合自己的残差连接 | RMSNorm、ResidualMix、AddNorm、MixNorm、AddMixNorm、ValueResidual、GradSum（反向传播时的梯度累加器） |

- **在 PyTorch 中使用。** 在仓库根目录运行 `python -m pip install './flash_residuals[triton]'` 即可单独安装，无需安装 NextTransformer。支持 `fused` 参数的算子可以用 `fused=False` 在 CPU 或 GPU 上运行参考实现。
- **在 NextTransformer 中训练。** Dense 和 MoE 训练器已接入其中一些方法。在模型配置里选残差连接，用 `--speedups` 选实现。正式训练只允许 `exact` 范围内的加速项，完整训练回放仍可能出现数值差异。BF16 快速实现仅用于研究。
- **试验新设计。** [Gated Residual 和 Single-Pass mHC 插件](flash_residuals/examples/plugins/README.md)演示了如何在保留原有训练循环的情况下接入新方法。

</details>

<details>
<summary><b>性能实测表 · 单步时间、峰值显存、深度和宽度</b></summary>

**能省多少时间和显存？** [这组单卡实验](flash_residuals/benchmarks/measurements/batch_sm90.json)对比了六种残差连接。每一行都在同一批大小下比较同一方法的 PyTorch 参考实现和优化版。切换到[交互图](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/zh/#step)可以查看其他批大小和显存不足的情况。

| 残差连接 | 批大小 | 每步耗时（毫秒） | 加速比 | 峰值显存（GiB） |
|---|---:|---:|---:|---:|
| ButterflyRes | 1 | 534.80 → 120.59 | **4.43×** | 55.72 → 17.55 |
| Block MSAR | 4 | 690.22 → 142.95 | **4.83×** | 73.47 → 32.38 |
| Block AttnRes | 8 | 328.21 → 235.81 | **1.39×** | 45.31 → 43.48 |
| SimpleHC | 8 | 361.14 → 226.26 | **1.60×** | 50.87 → 43.06 |
| mHC | 8 | 677.87 → 250.22 | **2.71×** | 62.84 → 49.72 |
| HC | 8 | 507.58 → 485.58 | **1.05×** | 69.04 → 51.92 |

2026 年 12 月实测，单张 80 GB SM90 GPU，23 层，宽度 1,536，序列长度 2,048。每步包括前向、反向和 AdamW 更新，预热 3 步后取 6 步平均。批大小为 8 时，mHC 峰值少了 13.12 GiB，普通 Dense 模型每步耗时 215.36 毫秒。

**加深或加宽后，显存还够吗？** [深度和宽度实验](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/zh/#scaling)里，下表两种尺寸都用每批 4 条序列，每条 2,048 个 token。每格先列每步耗时（PyTorch 参考实现 → 优化实现），再列优化实现的峰值显存。各组实验的硬件、软件和模型主干有所不同。OOM 表示参考实现显存不足，此时无法计算加速比。

| 单卡实验 | 48 层，宽度 1,536 | 23 层，宽度 3,072 |
|---|---:|---:|
| [mHC · SM90 · #135](https://github.com/Interactive-Active-AI/NextTransformer/blob/bff587ae742feb4cb482121be90d2f8a2555e872/flash_residuals/README.md#L165-L192) | OOM → 265.3 ms · 57.9 GiB | OOM → 300.5 ms · 72.7 GiB |
| iHC · SM90 · #148 | [OOM → 253.77 ms · 57.71 GiB](flash_residuals/benchmarks/measurements/ihc_depth_sm90.json) | [OOM → 351.46 ms · 73.66 GiB](flash_residuals/benchmarks/measurements/ihc_hidden_sm90.json) |
| SimpleHC · SM80 | [703.76 → 539.48 ms · 50.89 GiB](flash_residuals/benchmarks/measurements/depth.json) | [941.61 → 785.76 ms · 67.18 GiB](flash_residuals/benchmarks/measurements/hidden.json) |

</details>

**换成 Fast，训练曲线还一样吗？** 在一张 80 GB 的 SM80 GPU 上，我们让 Fast 和原生实现从相同权重出发，用相同数据各自训练 50 步。[23 组对照](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/zh/#training)全部通过，其中 **22 组每一步的 loss 和全局梯度范数都完全一致**。mHC 和 iHC 各测了 6 个随机种子，结果都逐步吻合。

另有 [9 组计时](flash_residuals/benchmarks/reports/sm80.md)，Fast 每步都更快，峰值显存也更低。mHC 每步从 358.8 ms 降到 136.3 ms（**2.63×**），Dense Gated 搭配 AdamW 节省 **11.02 GiB** 峰值显存。

## 基于 NextTransformer 的项目

扩展 NextTransformer 的社区项目。

<table>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/Enderfga/NextTransformer-V"><img src="https://raw.githubusercontent.com/Enderfga/NextTransformer-V/8cd729800cea4ab23fdc5c083e8e2c68f2e654f7/docs/assets/banner.webp" alt="NextTransformer-V：NextTransformer 的多模态版本" width="100%"></a>
<h3><a href="https://github.com/Enderfga/NextTransformer-V">NextTransformer-V</a></h3>
<p><img src="https://img.shields.io/badge/Multimodal-1BAF7A?style=flat-square" alt="多模态"> 作者 <a href="https://github.com/Enderfga">@Enderfga</a></p>
<p>冻结的 SigLIP2 图像 token 与文本交错排进 8,192 长度的上下文，NextTransformer 的每种方法都不用改动就能直接训练，训练算力对齐到 1% 以内。第一项研究经过预注册，探讨混合架构从哪里读取图像的二维布局。</p>
</td>
<td width="50%" valign="top">
<a href="https://github.com/DAGroup-PKU/ResearchBoost-Agent"><img src="https://raw.githubusercontent.com/DAGroup-PKU/ResearchBoost-Agent/600043885d7eb3e9326725b47e966e273712dfe2/docs/assets/readme/banner-zh.jpg" alt="ResearchBoost-Agent：用 AI 加速推动 AI 进步的研究" width="100%"></a>
<h3><a href="https://github.com/DAGroup-PKU/ResearchBoost-Agent">ResearchBoost-Agent</a></h3>
<p><img src="https://img.shields.io/badge/%E8%AE%AD%E7%BB%83%E5%8A%A0%E9%80%9F-8C0000?style=flat-square" alt="训练加速"> 作者 <a href="https://github.com/AI4AI-for-Anything">AI4AI for Anything</a>，贡献者 <a href="https://github.com/henry-y">@henry-y</a></p>
<p>自动分析、优化并验证 AI 训练代码的 agent。它为 NextTransformer 贡献了可选的 <code>--speedups</code>（<a href="https://github.com/Interactive-Active-AI/NextTransformer/pull/26">#26</a>），把所有方法共用的外壳融合成更少的 kernel。其中 <code>exact</code> 模式与默认路径逐位一致，可用于正式运行，在单机 8 卡上把 <code>dense_full</code> 的训练提速 1.38 倍。</p>
</td>
</tr>
<tr>
<td colspan="2" align="center">
<h3>你的项目</h3>
<p>做了基于 NextTransformer 代码或协议的项目？欢迎在 <a href="https://github.com/Interactive-Active-AI/NextTransformer/discussions/categories/show-and-tell">Show and tell</a> 分享，或提交 pull request 加一张卡片，并附一张宽幅横幅图。</p>
<sub>收录的项目需公开，并在 README 中注明基于 NextTransformer。</sub>
</td>
</tr>
</table>

## 路线图

- **2K Scaling**：先做 [T3 尺寸扫描](https://interactive-active-ai.github.io/NextTransformer/#scaling)，再完善拟合、校验预测，最终在 C200 盲测。
- **MoE 赛道**：[240 TPP 榜单](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp)随正式记录更新。
- **Hybrid GDN + QSA：** 正式结果、累计审计与[运行说明](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/results/runs/qsa_hybrid/)已发布。
- **模型发布** · 在 [Hugging Face Hub](https://huggingface.co/NextTransformer/models) 查看已公开的权重和分词器，在[方法目录](https://huggingface.co/spaces/NextTransformer/Methods) 查看已发布的架构。

详见[路线图](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/roadmap/)。

## 社区

- [Discord](https://discord.gg/k2XPXW6Jz)：加入 #general 交流（永久邀请链接）
- [微信交流群](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/community/#wechat)
- [GitHub Discussions](https://github.com/Interactive-Active-AI/NextTransformer/discussions)：提问与想法

欢迎参与贡献；请阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 和[行为准则](CODE_OF_CONDUCT.md)。社区项目见[基于 NextTransformer 的项目](#基于-nexttransformer-的项目)。

[仓库目录](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/getting-started/repository/) · [安全政策](SECURITY.md)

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

NextTransformer 基于 [nanochat](https://github.com/karpathy/nanochat)，借鉴了 [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) 的思路，使用
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention) 的 kernel，并在 [ClimbMix](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle)
上训练。感谢模型库中每个方法的作者。本项目以 [MIT 许可证](LICENSE)发布；见[第三方声明](THIRD_PARTY_NOTICES.md)。

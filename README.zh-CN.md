<div align="center">

<a href="https://interactive-active-ai.github.io/NextTransformer/"><img src=".github/assets/banner.jpg" alt="NextTransformer：走向下一代 Transformer" width="100%"></a>

<strong>在相同训练预算下比较 Transformer 架构。</strong>

<p>
<a href="https://interactive-active-ai.github.io/NextTransformer/"><img src=".github/assets/readme/button-observatory-zh.webp" alt="进入观测站" height="60"></a>
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/"><img src=".github/assets/readme/button-docs-zh.webp" alt="阅读文档" height="60"></a>
<a href="#快速开始"><img src=".github/assets/readme/button-quickstart-zh.webp" alt="快速开始" height="60"></a>
<a href="https://interactive-active-ai.github.io/NextTransformer/#flash-residuals"><img src=".github/assets/readme/button-flash-residuals.webp" alt="Flash Residuals" height="60"></a>
</p>

<p>
<a href="https://interactive-active-ai.github.io/NextT-Blogs/"><img alt="NextTransformer 研究博客" src="https://img.shields.io/badge/%E5%8D%9A%E5%AE%A2-F6D7AB?style=flat" height="19"></a>&thinsp;
<a href="https://huggingface.co/NextTransformer"><img alt="Hugging Face 模型权重" src="https://img.shields.io/badge/Hugging%20Face-models-F5CE70?style=flat&amp;logo=huggingface&amp;logoColor=79501F&amp;labelColor=FFF0BB" height="19"></a>&thinsp;
<a href="LICENSE"><img alt="MIT 许可证" src="https://img.shields.io/badge/MIT-E3D7F4?style=flat" height="19"></a>&thinsp;
<a href="README.md"><img alt="English" src="https://img.shields.io/badge/English-E9EFF6?style=flat" height="19"></a>&nbsp;<img alt="简体中文（当前语言）" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-A9C7EB?style=flat" height="19">
</p>

</div>

你可以训练新架构、对比学习曲线，也可以在 PyTorch 中单独复用一个层。Dense 在相同的 **49.152B tokens** 和对齐的算力预算下比较。MoE 两档主榜分别按[协议](moe/PROTOCOL.md#240-tpp-comparison)规定的活跃参数量训练 **240 TPP**。

<a name="moe-赛道"></a>
<a name="moe240-tpp"></a>
<a name="dense"></a>

## 结果

比较架构看 **Final BPB ↓**，筛选下游模型看 **CORE ↑**。[计分方法](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/results/scoring/) · [讨论 #159](https://github.com/Interactive-Active-AI/NextTransformer/discussions/159)

展开赛道和指标，查看前五名与基线。点击图表可上下滚动查看完整榜单。

<!-- generated:leaderboard -->
<details name="nt-track" open>
<summary><strong>Dense · 49.152B</strong> · 58 个方法</summary>

<details name="nt-dense" open>
<summary><b>Final BPB ↓</b> · 53 项上榜</summary>

[![Final BPB ↓ · Loomformer 0.649912, Temporal-CLB 0.650941, Clean-CLB 0.652031, ButterflyRes 0.652595, Clean-CLB S=4 0.653832](.github/assets/readme/results-zh.svg)](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=bpb)

</details>

<details name="nt-dense">
<summary><b>CORE-22 ↑</b> · 58 项上榜</summary>

[![CORE-22 ↑ · Loomformer 40.495, Clean-CLB S=4 38.668, Clean-CLB 38.203, Temporal-CLB 38.135, ButterflyRes 38.121](.github/assets/readme/results-core-zh.svg)](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=core)

</details>

完整榜　[Final BPB ↗](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=bpb) · [CORE-22 ↗](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=core) · [等权 ↗](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=equal)

</details>

<details name="nt-track">
<summary><strong>MoE · d768 · 240 TPP</strong> · 13 个方法</summary>

<details name="nt-d768-240tpp" open>
<summary><b>Final BPB ↓</b> · 13 项上榜</summary>

[![Final BPB ↓ · MoRE 0.761122, iHC 0.762042, mHC 0.762873, KDA+ 0.763752, GDN-2 0.764353](.github/assets/readme/results-moe-d768-240tpp-zh.svg)](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp&metric=bpb)

</details>

<details name="nt-d768-240tpp">
<summary><b>MoE-CORE ↑</b> · 13 项上榜</summary>

[![MoE-CORE ↑ · KDA+ 25.384, GDN-2 25.296, MoRE 25.122, iHC 24.758, GDN 24.722](.github/assets/readme/results-moe-d768-240tpp-core-zh.svg)](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp&metric=core)

</details>

完整榜　[Final BPB ↗](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp&metric=bpb) · [MoE-CORE ↗](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp&metric=core)

</details>

<details name="nt-track">
<summary><strong>MoE · d1024 · 240 TPP</strong> · 6 个方法</summary>

<details name="nt-d1024-240tpp" open>
<summary><b>Final BPB ↓</b> · 6 项上榜</summary>

[![Final BPB ↓ · MoRE 0.690196, mHC 0.690317, iHC 0.690883, SimpleHC 0.691212, HC 0.693229](.github/assets/readme/results-moe-d1024-240tpp-zh.svg)](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp&metric=bpb)

</details>

<details name="nt-d1024-240tpp">
<summary><b>MoE-CORE ↑</b> · 6 项上榜</summary>

[![MoE-CORE ↑ · MoRE 35.995, mHC 35.988, iHC 35.533, SimpleHC 35.326, HC 34.632](.github/assets/readme/results-moe-d1024-240tpp-core-zh.svg)](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp&metric=core)

</details>

完整榜　[Final BPB ↗](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp&metric=bpb) · [MoE-CORE ↗](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp&metric=core)

</details>
<!-- /generated:leaderboard -->

<a name="pypi-与-hugging-face"></a>
<a name="dense-与-moe-的统一架构接口"></a>

## 快速开始

在 Python 3.10–3.13 环境中运行 `pip install nexttransformer`，即可用同一套接口在 CPU 上试跑 Dense 和 MoE。以下示例从随机权重开始。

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

[PyTorch 接口](nexttransformer/library/README.md) · [Hugging Face 与 Trainer](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/getting-started/library/) · [模型库](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/methods/zoo/) · [已发布权重](https://huggingface.co/NextTransformer/models)

<details>
<summary><b>在 8 张 GPU 上训练 Dense 基线</b></summary>

需要 Linux、NVIDIA GPU 和 [uv](https://docs.astral.sh/uv/)。为 ClimbMix 预留约 600 GB，准备数据前先填写 `site.local.json` 中的本地路径。[小规模验证与多机启动](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/getting-started/quick-start/)

```bash
git clone https://github.com/Interactive-Active-AI/NextTransformer.git && cd NextTransformer
uv sync --frozen --extra gpu --extra upstream && source .venv/bin/activate
uv pip install --no-deps --require-hashes -r requirements/linear.txt   # 线性注意力 kernel
```

```bash
cp docs/public/site.native.example.json site.local.json        # 设置 runtime_dir、resources 和 data_dir
hf download karpathy/climbmix-400b-shuffle --repo-type dataset \
  --revision 915333b4f8b8684f39aeaafea600fea6f43fb703 --local-dir /path/to/climbmix-400b-shuffle
source launch/env.sh --site-config site.local.json
python -m nexttransformer.prepare --site-config site.local.json
```

```bash
launch/train.sh --config configs/baseline/dense_full.json --site-config site.local.json \
  --output runs/dense_full --micro-batch 8 --formal --resume auto
```

</details>

## Flash Residuals

试用 **20 种残差设计**，或单独复用残差相加与 RMSNorm 等算子。在单张 80 GB SM80 GPU 上的 9 组配对训练中，Fast 均缩短了单步耗时并降低了峰值显存。[查看实测条件与结果](flash_residuals/benchmarks/reports/sm80.md)。

[短片与交互演示](https://interactive-active-ai.github.io/NextTransformer/#flash-residuals) · [算子库](flash_residuals/) · [提交算子](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/guides/flash-residuals-submissions/)

<a name="观测站"></a>
<a name="协议速览"></a>
<a name="模型库"></a>
<a name="自动研究竞技场"></a>
<a name="添加你的方法"></a>
<a name="亮点"></a>
<a name="路线图"></a>
<a name="新闻"></a>

## 探索与贡献

| 想做什么 | 从这里开始 |
|---|---|
| 核对结果 | [Dense 记录](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/results/leaderboard/) · [MoE 预算](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/moe/results/) · [训练曲线](https://interactive-active-ai.github.io/NextTransformer/#results) |
| 设计新方法 | [Dense 插件](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/guides/plugins/) · [MoE 提交](moe/README.md#submitting-a-method) · [训练协议](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/protocol/overview/) |
| 研究规模效应 | [Scaling 实验](https://interactive-active-ai.github.io/NextTransformer/#scaling) · [可参与的实验](https://interactive-active-ai.github.io/NextTransformer/#contribute) |
| 运行研究智能体 | [自动研究竞技场](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/arena/overview/) · [研究环境](gym/) · [披露规则](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/arena/rules/) |

[目录导航](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/getting-started/repository/) · [参与贡献](CONTRIBUTING.md) · [路线图](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/roadmap/)

<details>
<summary><b>预览观测站</b></summary>

<a href="https://interactive-active-ai.github.io/NextTransformer/"><img src=".github/assets/readme/observatory.webp" alt="NextTransformer 观测站：学习曲线、排行榜、模型图谱和竞技场" width="100%"></a>

</details>

## 社区

[讨论区](https://github.com/Interactive-Active-AI/NextTransformer/discussions) · [Discord](https://discord.gg/k2XPXW6Jz) · [微信群](https://interactive-active-ai.github.io/NextTransformer/docs/zh-cn/community/#wechat) · [行为准则](.github/CODE_OF_CONDUCT.md) · [安全政策](.github/SECURITY.md)

<a name="基于-nexttransformer-的项目"></a>

<details>
<summary><b>基于 NextTransformer 的项目</b></summary>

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

</details>

<a name="引用"></a>

<details>
<summary><b>引用</b></summary>

```bibtex
@software{nexttransformer2026,
  title   = {NextTransformer: An Open Framework and Fair Benchmark for Next-Generation Transformer Architectures},
  author  = {{NextTransformer contributors}},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/Interactive-Active-AI/NextTransformer}
}
```

</details>

<a name="致谢"></a>

<details>
<summary><b>致谢</b></summary>

NextTransformer 基于 [nanochat](https://github.com/karpathy/nanochat)，借鉴了 [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) 的思路，使用
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention) 的 kernel，并在 [ClimbMix](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle)
上训练。感谢模型库中每个方法的作者。本项目以 [MIT 许可证](LICENSE)发布；见[第三方声明](THIRD_PARTY_NOTICES.md)。

</details>

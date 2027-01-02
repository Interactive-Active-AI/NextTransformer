<div align="center">

<a href="https://interactive-active-ai.github.io/NextTransformer/"><img src=".github/assets/banner.jpg" alt="NextTransformer: toward the next generation of Transformers" width="100%"></a>

<strong>Compare Transformer architectures at a fixed training budget.</strong>

<p>
<a href="https://interactive-active-ai.github.io/NextTransformer/"><img src=".github/assets/readme/button-observatory-en.webp" alt="Explore the observatory" height="60"></a>
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/"><img src=".github/assets/readme/button-docs-en.webp" alt="Read the docs" height="60"></a>
<a href="#quick-start"><img src=".github/assets/readme/button-quickstart-en.webp" alt="Quick start" height="60"></a>
<a href="https://interactive-active-ai.github.io/NextTransformer/#flash-residuals"><img src=".github/assets/readme/button-flash-residuals.webp" alt="Flash Residuals" height="60"></a>
</p>

<p>
<a href="https://interactive-active-ai.github.io/NextT-Blogs/"><img alt="NextTransformer research blog" src="https://img.shields.io/badge/Blog-F6D7AB?style=flat" height="19"></a>&thinsp;
<a href="https://huggingface.co/NextTransformer"><img alt="Model weights on Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-models-F5CE70?style=flat&amp;logo=huggingface&amp;logoColor=79501F&amp;labelColor=FFF0BB" height="19"></a>&thinsp;
<a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/MIT-E3D7F4?style=flat" height="19"></a>&thinsp;
<img alt="English (current language)" src="https://img.shields.io/badge/English-A9C7EB?style=flat" height="19">&nbsp;<a href="README.zh-CN.md"><img alt="简体中文" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-E9EFF6?style=flat" height="19"></a>
</p>

</div>

Train a new architecture, compare its learning curve or reuse a layer in PyTorch. Dense runs share **49.152B tokens** and a matched compute budget. The two main MoE tracks each use **240 tokens per active parameter** under the [MoE counting rules](moe/PROTOCOL.md#240-tpp-comparison).

<a name="the-moe-track"></a>
<a name="moe-240-tpp"></a>
<a name="dense"></a>

## Results

Use **Final BPB ↓** for architecture comparisons and **CORE ↑** to shortlist models for downstream tasks. [How scoring works](https://interactive-active-ai.github.io/NextTransformer/docs/results/scoring/) · [Discussion #159](https://github.com/Interactive-Active-AI/NextTransformer/discussions/159)

Choose a track and a metric to see the top five and the baseline. Select a chart to scroll through the full ranking.

<!-- generated:leaderboard -->
<details name="nt-track" open>
<summary><strong>Dense · 49.152B</strong> · 58 methods</summary>

<details name="nt-dense" open>
<summary><b>Final BPB ↓</b> · 53 ranked</summary>

[![Final BPB ↓ · Loomformer 0.649912, Temporal-CLB 0.650941, Clean-CLB 0.652031, ButterflyRes 0.652595, Clean-CLB S=4 0.653832](.github/assets/readme/results-en.svg)](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=bpb)

</details>

<details name="nt-dense">
<summary><b>CORE-22 ↑</b> · 58 ranked</summary>

[![CORE-22 ↑ · Loomformer 40.495, Clean-CLB S=4 38.668, Clean-CLB 38.203, Temporal-CLB 38.135, ButterflyRes 38.121](.github/assets/readme/results-core-en.svg)](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=core)

</details>

All　[Final BPB ↗](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=bpb) · [CORE-22 ↗](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=core) · [Equal CORE ↗](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=equal)

</details>

<details name="nt-track">
<summary><strong>MoE · d768 · 240 TPP</strong> · 13 methods</summary>

<details name="nt-d768-240tpp" open>
<summary><b>Final BPB ↓</b> · 13 ranked</summary>

[![Final BPB ↓ · MoRE 0.761122, iHC 0.762042, mHC 0.762873, KDA+ 0.763752, GDN-2 0.764353](.github/assets/readme/results-moe-d768-240tpp-en.svg)](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp&metric=bpb)

</details>

<details name="nt-d768-240tpp">
<summary><b>MoE-CORE ↑</b> · 13 ranked</summary>

[![MoE-CORE ↑ · KDA+ 25.384, GDN-2 25.296, MoRE 25.122, iHC 24.758, GDN 24.722](.github/assets/readme/results-moe-d768-240tpp-core-en.svg)](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp&metric=core)

</details>

All　[Final BPB ↗](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp&metric=bpb) · [MoE-CORE ↗](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp&metric=core)

</details>

<details name="nt-track">
<summary><strong>MoE · d1024 · 240 TPP</strong> · 6 methods</summary>

<details name="nt-d1024-240tpp" open>
<summary><b>Final BPB ↓</b> · 6 ranked</summary>

[![Final BPB ↓ · MoRE 0.690196, mHC 0.690317, iHC 0.690883, SimpleHC 0.691212, HC 0.693229](.github/assets/readme/results-moe-d1024-240tpp-en.svg)](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp&metric=bpb)

</details>

<details name="nt-d1024-240tpp">
<summary><b>MoE-CORE ↑</b> · 6 ranked</summary>

[![MoE-CORE ↑ · MoRE 35.995, mHC 35.988, iHC 35.533, SimpleHC 35.326, HC 34.632](.github/assets/readme/results-moe-d1024-240tpp-core-en.svg)](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp&metric=core)

</details>

All　[Final BPB ↗](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp&metric=bpb) · [MoE-CORE ↗](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp&metric=core)

</details>
<!-- /generated:leaderboard -->

<a name="pypi-and-hugging-face"></a>
<a name="a-unified-api-for-dense-and-moe-architectures"></a>

## Quick start

Try a Dense model and two MoE models on CPU. Install [NextTransformer](https://pypi.org/project/nexttransformer/) with `pip install nexttransformer` in Python 3.10–3.13. This example starts from random weights.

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

[PyTorch API](nexttransformer/library/README.md) · [Hugging Face & Trainer](https://interactive-active-ai.github.io/NextTransformer/docs/getting-started/library/) · [Model zoo](https://interactive-active-ai.github.io/NextTransformer/docs/methods/zoo/) · [Released weights](https://huggingface.co/NextTransformer/models)

<details>
<summary><b>Train the Dense baseline on eight GPUs</b></summary>

Use Linux, NVIDIA GPUs and [uv](https://docs.astral.sh/uv/). Allow about 600 GB for ClimbMix. Set the local paths in `site.local.json` before preparing data. [Smoke tests and multi-node launch](https://interactive-active-ai.github.io/NextTransformer/docs/getting-started/quick-start/)

```bash
git clone https://github.com/Interactive-Active-AI/NextTransformer.git && cd NextTransformer
uv sync --frozen --extra gpu --extra upstream && source .venv/bin/activate
uv pip install --no-deps --require-hashes -r requirements/linear.txt   # linear-attention kernels
```

```bash
cp docs/public/site.native.example.json site.local.json        # set runtime_dir, resources and data_dir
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

Try **20 residual designs** or use a single operator such as residual addition with RMSNorm. In nine paired training comparisons on one 80 GB SM80 GPU, Fast reduced both step time and peak memory. [See the measurements](flash_residuals/benchmarks/reports/sm80.md).

[Film and interactive demo](https://interactive-active-ai.github.io/NextTransformer/#flash-residuals) · [Library](flash_residuals/) · [Submit an operator](flash_residuals/CONTRIBUTING.md)

<a name="the-observatory"></a>
<a name="the-protocol-at-a-glance"></a>
<a name="model-zoo"></a>
<a name="auto-research-arena"></a>
<a name="add-your-method"></a>
<a name="highlights"></a>
<a name="roadmap"></a>
<a name="news"></a>

## Explore and contribute

| Goal | Start here |
|---|---|
| Read a result | [Dense records](https://interactive-active-ai.github.io/NextTransformer/docs/results/leaderboard/) · [MoE budgets](https://interactive-active-ai.github.io/NextTransformer/docs/moe/results/) · [Training curves](https://interactive-active-ai.github.io/NextTransformer/#results) |
| Design a method | [Dense plugins](https://interactive-active-ai.github.io/NextTransformer/docs/guides/plugins/) · [MoE submissions](moe/README.md#submitting-a-method) · [Training protocol](https://interactive-active-ai.github.io/NextTransformer/docs/protocol/overview/) |
| Explore scaling | [Scaling study](https://interactive-active-ai.github.io/NextTransformer/#scaling) · [Open experiments](https://interactive-active-ai.github.io/NextTransformer/#contribute) |
| Run an agent | [Auto-research arena](https://interactive-active-ai.github.io/NextTransformer/docs/arena/overview/) · [Research gym](gym/) · [Disclosure rules](https://interactive-active-ai.github.io/NextTransformer/docs/arena/rules/) |

[Repository map](https://interactive-active-ai.github.io/NextTransformer/docs/getting-started/repository/) · [Contributing](CONTRIBUTING.md) · [Roadmap](https://interactive-active-ai.github.io/NextTransformer/docs/roadmap/)

<details>
<summary><b>Preview the observatory</b></summary>

<a href="https://interactive-active-ai.github.io/NextTransformer/"><img src=".github/assets/readme/observatory.webp" alt="The NextTransformer observatory: learning curves, leaderboard, model atlas and arena" width="100%"></a>

</details>

## Community

[Discussions](https://github.com/Interactive-Active-AI/NextTransformer/discussions) · [Discord](https://discord.gg/k2XPXW6Jz) · [WeChat](https://interactive-active-ai.github.io/NextTransformer/docs/community/#wechat) · [Code of conduct](.github/CODE_OF_CONDUCT.md) · [Security](.github/SECURITY.md)

<a name="built-on-nexttransformer"></a>

<details>
<summary><b>Built on NextTransformer</b></summary>

Community projects that extend NextTransformer.

<table>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/Enderfga/NextTransformer-V"><img src="https://raw.githubusercontent.com/Enderfga/NextTransformer-V/8cd729800cea4ab23fdc5c083e8e2c68f2e654f7/docs/assets/banner.webp" alt="NextTransformer-V: a multimodal track for NextTransformer" width="100%"></a>
<h3><a href="https://github.com/Enderfga/NextTransformer-V">NextTransformer-V</a></h3>
<p><img src="https://img.shields.io/badge/Multimodal-1BAF7A?style=flat-square" alt="Multimodal"> by <a href="https://github.com/Enderfga">@Enderfga</a></p>
<p>Every NextTransformer method on frozen SigLIP2 image tokens interleaved with text at an 8,192-token context, compute-matched within 1%. Its first study, pre-registered, asks where hybrid backbones read the 2D layout of an image.</p>
</td>
<td width="50%" valign="top">
<a href="https://github.com/DAGroup-PKU/ResearchBoost-Agent"><img src="https://raw.githubusercontent.com/DAGroup-PKU/ResearchBoost-Agent/600043885d7eb3e9326725b47e966e273712dfe2/docs/assets/readme/banner-en.jpg" alt="ResearchBoost-Agent: AI that accelerates the research that advances AI" width="100%"></a>
<h3><a href="https://github.com/DAGroup-PKU/ResearchBoost-Agent">ResearchBoost-Agent</a></h3>
<p><img src="https://img.shields.io/badge/Training%20speedups-8C0000?style=flat-square" alt="Training speedups"> by <a href="https://github.com/AI4AI-for-Anything">AI4AI for Anything</a>, contributed by <a href="https://github.com/henry-y">@henry-y</a></p>
<p>An agent that profiles, optimizes and validates AI training code. It contributed NextTransformer's opt-in <code>--speedups</code> (<a href="https://github.com/Interactive-Active-AI/NextTransformer/pull/26">#26</a>): fused kernels for the shell every method shares. Its <code>exact</code> mode reproduces the default path bit for bit, formal runs accept it, and it trains <code>dense_full</code> 1.38× faster on one eight-GPU node.</p>
</td>
</tr>
<tr>
<td colspan="2" align="center">
<h3>Your project here</h3>
<p>Built something on NextTransformer's code or protocol? Share it in <a href="https://github.com/Interactive-Active-AI/NextTransformer/discussions/categories/show-and-tell">Show and tell</a> or open a pull request that adds a card with a wide banner image.</p>
<sub>Listed projects are public and say in their README that they build on NextTransformer.</sub>
</td>
</tr>
</table>

</details>

<a name="citation"></a>

<details>
<summary><b>Citation</b></summary>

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

<a name="acknowledgments"></a>

<details>
<summary><b>Acknowledgments</b></summary>

NextTransformer builds on [nanochat](https://github.com/karpathy/nanochat) and ideas from
[modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt), uses
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention) kernels, and trains on
[ClimbMix](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle). We thank the authors of every method in the
zoo. Released under the [MIT License](LICENSE); see [third-party notices](THIRD_PARTY_NOTICES.md).

</details>

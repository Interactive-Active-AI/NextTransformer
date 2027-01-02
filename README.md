<div align="center">

<a href="https://interactive-active-ai.github.io/NextTransformer/"><img src=".github/assets/banner.jpg" alt="NextTransformer: toward the next generation of Transformers" width="100%"></a>

<h3>The comprehensive, cutting-edge open-source framework, benchmark<br>and auto-research platform for next-generation Transformers</h3>

<p>
<a href="https://interactive-active-ai.github.io/NextTransformer/"><img src=".github/assets/readme/button-observatory-en.webp" alt="Explore the observatory" height="60"></a>
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/"><img src=".github/assets/readme/button-docs-en.webp" alt="Read the docs" height="60"></a>
<a href="#quick-start"><img src=".github/assets/readme/button-quickstart-en.webp" alt="Quick start" height="60"></a>
<a href="https://interactive-active-ai.github.io/NextTransformer/#flash-residuals"><img src=".github/assets/readme/button-flash-residuals.webp" alt="Flash Residuals" height="60"></a>
</p>

<p>
<a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard"><img alt="Leaderboard" src="https://img.shields.io/badge/leaderboard-live-96C1F1?style=flat&amp;labelColor=D1E5FF" height="19"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextT-Blogs/"><img alt="NextTransformer research blog" src="https://img.shields.io/badge/Blog-F6D7AB?style=flat" height="19"></a>&thinsp;
<a href="https://huggingface.co/NextTransformer"><img alt="Model weights on Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-models-F5CE70?style=flat&amp;logo=huggingface&amp;logoColor=79501F&amp;labelColor=FFF0BB" height="19"></a>&thinsp;
<a href="https://discord.gg/k2XPXW6Jz"><img alt="Join Discord" src="https://img.shields.io/badge/Discord-D3C2F3?style=flat&amp;logo=discord&amp;logoColor=574589" height="19"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/community/#wechat"><img alt="WeChat group" src="https://img.shields.io/badge/WeChat-F5CED9?style=flat&amp;logo=wechat&amp;logoColor=8B4161" height="19"></a>&thinsp;
<a href="https://github.com/Interactive-Active-AI/NextTransformer/discussions"><img alt="GitHub Discussions" src="https://img.shields.io/badge/Discussions-C4D4F6?style=flat&amp;logo=github&amp;logoColor=475D8A" height="19"></a>
<br>
<img alt="Python 3.10–3.13" src="https://img.shields.io/badge/Python-3.10--3.13-A4CBEB?style=flat&amp;logo=python&amp;logoColor=345B86&amp;labelColor=D7EBFA" height="19">&thinsp;
<img alt="PyTorch 2.9.1" src="https://img.shields.io/badge/PyTorch-2.9.1-F4AF98?style=flat&amp;logo=pytorch&amp;logoColor=9D4436&amp;labelColor=FFE0D2" height="19">&thinsp;
<a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/MIT-E3D7F4?style=flat" height="19"></a>&thinsp;
<a href="CITATION.cff"><img alt="Cite NextTransformer" src="https://img.shields.io/badge/Cite-F6D7AB?style=flat" height="19"></a>&thinsp;
<img alt="English (current language)" src="https://img.shields.io/badge/English-A9C7EB?style=flat" height="19">&nbsp;<a href="README.zh-CN.md"><img alt="简体中文" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-E9EFF6?style=flat" height="19"></a>
</p>

<p><strong>Same data. Same tokens. Same FLOPs.</strong><br>
Benchmarking <b>65 Dense &amp; MoE architectures</b> under one audited protocol — for humans and AI agents alike.</p>

</div>

## Highlights

<table><tr><td nowrap>
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/methods/zoo/"><img src=".github/assets/readme/card-framework-en.webp" alt="Many architectures, one framework: attention, sparse, linear, looped, residual and hybrid models such as GQA, NSA, MoBA, GDN, KDA, Ouro, AttnRes and GDN+SWA plug into one shared trainer, data pipeline and evaluation." width="760"></a>&nbsp;&nbsp;&nbsp;<a href="https://interactive-active-ai.github.io/NextTransformer/docs/protocol/overview/"><img src=".github/assets/readme/card-protocol-en.webp" alt="A fair, explicit protocol: same data, tokens, optimizer, schedule and evaluation for every model; training compute matched to within 1% and audited over the whole run." width="760"></a>&nbsp;&nbsp;&nbsp;<a href="https://interactive-active-ai.github.io/NextTransformer/#scaling"><img src=".github/assets/readme/card-scale-en.webp" alt="2K scaling study at fixed compute: Dense, MoE, KDA–DSA and Fixed Recursive each sweep four depths, 16 T3 configurations at 10²⁰ training FLOPs per run with a 2,048-token context. T3 comes first, then T4, T5 and a held-out C200 test." width="760"></a>&nbsp;&nbsp;&nbsp;<a href="https://interactive-active-ai.github.io/NextTransformer/docs/arena/task/"><img src=".github/assets/readme/card-agent-en.webp" alt="Agent-native research: hand the arena task to your agent; the full version, Arena v2, has been live since November 14, 2026." width="760"></a>&nbsp;&nbsp;&nbsp;<a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp"><img src=".github/assets/readme/card-moe-en.webp" alt="MoE track: sparse experts under one contract. Two Marin-derived sizes, d768 at 14.07B tokens and d1024 at 34.06B tokens, both 256 experts with top-4 routing at 240 tokens per active parameter, scored by MoE-CORE." width="760"></a>
</td></tr></table>

<sub>← Scroll horizontally to browse all 5 highlights · Click any card to explore →</sub>

<a name="dense"></a><a name="moe-240-tpp"></a>

## Results

Swipe **horizontally** across **Dense** and **MoE** tracks (**Final BPB ↓** first, then **CORE ↑**); scroll **vertically** inside any chart for all methods. [Scoring guide](https://interactive-active-ai.github.io/NextTransformer/docs/results/scoring/) · [Discussion #159](https://github.com/Interactive-Active-AI/NextTransformer/discussions/159)

<!-- generated:leaderboard -->
<table>
<thead><tr>
<th align="left"><kbd>Dense · 49.152B</kbd> &nbsp;Final BPB ↓ <sub>(53 ranked)</sub></th>
<th align="left"><kbd>MoE · d768 · 240 TPP</kbd> &nbsp;Final BPB ↓ <sub>(13 ranked)</sub></th>
<th align="left"><kbd>MoE · d1024 · 240 TPP</kbd> &nbsp;Final BPB ↓ <sub>(6 ranked)</sub></th>
<th align="left"><kbd>Dense · 49.152B</kbd> &nbsp;CORE-22 ↑ <sub>(58 ranked)</sub></th>
<th align="left"><kbd>MoE · d768 · 240 TPP</kbd> &nbsp;MoE-CORE ↑ <sub>(13 ranked)</sub></th>
<th align="left"><kbd>MoE · d1024 · 240 TPP</kbd> &nbsp;MoE-CORE ↑ <sub>(6 ranked)</sub></th>
</tr></thead>
<tbody><tr>
<td valign="top"><table height="352"><tr><td><a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=bpb"><img width="720" src=".github/assets/readme/results-en.svg" alt="Dense · 49.152B · Final BPB ↓ · Loomformer 0.649912, Temporal-CLB 0.650941, Clean-CLB 0.652031, ButterflyRes 0.652595, Clean-CLB S=4 0.653832"></a></td></tr></table></td>
<td valign="top"><table height="352"><tr><td><a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp&amp;metric=bpb"><img width="720" src=".github/assets/readme/results-moe-d768-240tpp-en.svg" alt="MoE · d768 · 240 TPP · Final BPB ↓ · MoRE 0.761122, iHC 0.762042, mHC 0.762873, KDA+ 0.763752, GDN-2 0.764353"></a></td></tr></table></td>
<td valign="top"><table height="352"><tr><td><a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp&amp;metric=bpb"><img width="720" src=".github/assets/readme/results-moe-d1024-240tpp-en.svg" alt="MoE · d1024 · 240 TPP · Final BPB ↓ · MoRE 0.690196, mHC 0.690317, iHC 0.690883, SimpleHC 0.691212, HC 0.693229"></a></td></tr></table></td>
<td valign="top"><table height="352"><tr><td><a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=core"><img width="720" src=".github/assets/readme/results-core-en.svg" alt="Dense · 49.152B · CORE-22 ↑ · Loomformer 40.495, Clean-CLB S=4 38.668, Clean-CLB 38.203, Temporal-CLB 38.135, ButterflyRes 38.121"></a></td></tr></table></td>
<td valign="top"><table height="352"><tr><td><a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp&amp;metric=core"><img width="720" src=".github/assets/readme/results-moe-d768-240tpp-core-en.svg" alt="MoE · d768 · 240 TPP · MoE-CORE ↑ · KDA+ 25.384, GDN-2 25.296, MoRE 25.122, iHC 24.758, GDN 24.722"></a></td></tr></table></td>
<td valign="top"><table height="352"><tr><td><a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp&amp;metric=core"><img width="720" src=".github/assets/readme/results-moe-d1024-240tpp-core-en.svg" alt="MoE · d1024 · 240 TPP · MoE-CORE ↑ · MoRE 35.995, mHC 35.988, iHC 35.533, SimpleHC 35.326, HC 34.632"></a></td></tr></table></td>
</tr></tbody>
</table>

<sub>† Partial record · ‡ CORE rank only · <a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=equal">Equal-weight CORE ↗</a></sub>
<!-- /generated:leaderboard -->

[Full leaderboard](https://interactive-active-ai.github.io/NextTransformer/docs/results/leaderboard/) · [Training replay](https://interactive-active-ai.github.io/NextTransformer/#leaderboard) · [MoE d768](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp) · [MoE d1024](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp) · [MoE results](https://interactive-active-ai.github.io/NextTransformer/docs/moe/results/) · [MoE protocol](#the-moe-track)

## The observatory

<a href="https://interactive-active-ai.github.io/NextTransformer/"><img src=".github/assets/readme/observatory.webp" alt="The NextTransformer observatory: learning curves, leaderboard, model atlas and arena" width="100%"></a>

Inspect learning curves, replayable leaderboards, all 22 CORE tasks, architecture diagrams and model cards directly in your browser.

## News

- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2027-01-02** · **[Leaderboards](#results)** now default to independent Final BPB, with weighted CORE-22 for Dense and MoE-CORE for MoE. [Scoring guide](https://interactive-active-ai.github.io/NextTransformer/docs/results/scoring/)
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2027-01-01** · **[Flash Residuals](#flash-residuals)** ships 20 PyTorch residual designs and fused GPU kernels. [Try the interactive demo](https://interactive-active-ai.github.io/NextTransformer/#flash-residuals)

<details>
<summary><b>Earlier updates · October–December 2026</b></summary>

- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-12-17** · **Capacity conservation & pre-training protocol gates** are live for Dense ([`dense-conservation-v1`](https://interactive-active-ai.github.io/NextTransformer/docs/protocol/admission/#capacity-conservation-and-pre-training-gate)) and MoE ([`moe-conservation-v1`](https://interactive-active-ai.github.io/NextTransformer/docs/moe/protocol/#capacity-conservation-and-pre-training-gate)): Dense caps lookup-table parameters at 704.6M with a compute-density floor (ρ_compute ≥ 3.0 FLOPs/param/token) and a 32 GiB training-state ceiling; MoE strictly bans value embeddings and extra lookup tables while bounding total parameter (≤ 1.50×) and state (≤ 1.60×) expansion; `python -m nexttransformer.checks.preflight` and `--formal` verify compliance in seconds before training starts. Pre-policy Arena entries exceeding the Dense lookup cap (**Hydra** and **N-gram AttnRes-Canon**) are now shown in the [Arena](https://interactive-active-ai.github.io/NextTransformer/#arena) only.
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-12-15** · **[NextTransformer 0.2.0](#a-unified-api-for-dense-and-moe-architectures)** is on [PyPI](https://pypi.org/project/nexttransformer/0.2.0/). All [65 Dense and MoE methods](https://huggingface.co/spaces/NextTransformer/Methods) work with PyTorch and Hugging Face Transformers.
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-12-14** · **[MoRE](moe/methods/more/)** (Multi-channel Residual Enrichment) joins both [d768-240tpp](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp) and [d1024-240tpp](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp) MoE leaderboards, accompanied by the research note [On the Design of Enriching Residuals](https://selen-suyue.github.io/biosite/post/on-the-design-of-enriching-residuals/). Contributed by [@Selen-Suyue](https://github.com/Selen-Suyue) and [@Enderfga](https://github.com/Enderfga).
- <img src="https://img.shields.io/badge/BLOG-F6D7AB?style=flat-square" alt="Blog" height="18"> **2026-12-09** · New blog post: [Inside Arena v2](https://interactive-active-ai.github.io/NextT-Blogs/arena-v2/) covers how Arena v2 works, what the first three fully autonomous sessions produced, and the four problems they exposed in the benchmark, which Arena v3 sets out to fix. It comes with a [research trace](https://interactive-active-ai.github.io/NextT-Blogs/arena-v2/trace/) of all three sessions.
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-12-02** · **mHC, SimpleHC and HC** complete the [d1024-240tpp](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp) MoE comparison. All five baselines now have audited results at both widths. Contributed by [@Selen-Suyue](https://github.com/Selen-Suyue) and [@Enderfga](https://github.com/Enderfga).
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-11-26** · **240 TPP MoE residual results** are live across both tracks: all five arms (Baseline, HC, mHC, SimpleHC, iHC) on [d768-240tpp](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp), plus Baseline and iHC on [d1024-240tpp](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp).
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-11-23** · The **[MoE track](#the-moe-track)** is open: two Marin-derived backbones, a [240 TPP comparison](moe/PROTOCOL.md#240-tpp-comparison) at 14.07B and 34.06B tokens, MoE-CORE and a shared throughput harness. [Read the MoE protocol](https://interactive-active-ai.github.io/NextTransformer/docs/moe/protocol/).
- <img src="https://img.shields.io/badge/LIVE-8B5CF6?style=flat-square" alt="Live" height="18"> **2026-11-14** · **Arena v2** is live: agent-native research end to end, through a [research gym](gym/README.md) with MCP tools, metered compute and research traces.
- **2026-11-13** · The [2K scaling study is open](https://interactive-active-ai.github.io/NextTransformer/#scaling), starting with 16 T3 configurations across four families. [Choose a configuration, find reference code and contribute](https://interactive-active-ai.github.io/NextTransformer/#contribute).
- <img src="https://img.shields.io/badge/BLOG-F6D7AB?style=flat-square" alt="Blog" height="18"> **2026-11-11** · The research blog is live. The first post traces [how Opus found AttnRes-Canon](https://interactive-active-ai.github.io/NextT-Blogs/attnres-canon/en/). [Blog repository](https://github.com/Interactive-Active-AI/NextT-Blogs)
- <img src="https://img.shields.io/badge/COMMUNITY-2A78D6?style=flat-square" alt="Community" height="18"> **2026-11-04** · **[NextTransformer-V](https://github.com/Enderfga/NextTransformer-V)** by [@Enderfga](https://github.com/Enderfga): a community multimodal track that trains every NextTransformer method on interleaved image and text tokens under the same compute-matched contract. Its first study, pre-registered, asks where hybrid backbones get the 2D layout of an image.
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-10-31** · NextTransformer is now open source: 31 finished runs, 36 model cards, the full protocol, the documentation and the observatory.

</details>

<a name="pypi-and-hugging-face"></a>

## A unified API for Dense and MoE architectures

[NextTransformer 0.2.0 on PyPI](https://pypi.org/project/nexttransformer/0.2.0/) exposes **65 methods** (52 Dense, 13 MoE) under identical IDs in **PyTorch** and **Hugging Face Transformers** ([registered third-party Hub library](https://github.com/huggingface/huggingface.js/pull/3066)). Examples run on CPU without cloning the repo or downloading weights.

| Install (Python 3.10–3.13) | What it unlocks |
| --- | --- |
| `pip install nexttransformer` | Build [PyTorch models](nexttransformer/library/README.md) or reuse [HC, mHC, AttnRes and causal self-attention](nexttransformer/layers/README.md) |
| `pip install 'nexttransformer[transformers]'` | Use [Transformers AutoClasses](nexttransformer/hf/README.md) and train from scratch with `Trainer` |
| `pip install 'nexttransformer[hf]'` | Query the [Hugging Face Hub catalog](https://huggingface.co/spaces/NextTransformer/Methods) with `nt.list_models(source="hub")` |

### PyTorch

Initialize Dense mHC, MoE mHC and MoRE with the same batch, vocabulary and seed (shift targets by one token for next-token prediction):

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

<sub>Tiny/custom Dense presets disable value embeddings (VE) by default; pass <code>value_embeddings="native"</code> to keep the method’s original VE policy (reference configs preserve native VE).</sub>

<details>
<summary><b>Hugging Face Transformers · AutoClasses and Trainer</b></summary>

Importing `nexttransformer.hf` registers the adapter in the current process. Pass **unshifted labels** — `AutoModelForCausalLM` shifts them internally:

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

Use `AutoModel` for hidden states. With [`Trainer`](https://interactive-active-ai.github.io/NextTransformer/docs/getting-started/library/#one-step-with-trainer), pass `NextTransformerCallback()` to keep Dense training stages and MoE router updates aligned with optimizer steps.

</details>

<details>
<summary><b>Count full-size MoRE parameters on meta device (zero allocation)</b></summary>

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

Totals include **all experts** (the [MoE protocol](moe/PROTOCOL.md#240-tpp-comparison) sizes token budgets from baseline active parameters excluding embedding and output head). Save `config.to_dict()` and `config.fingerprint` to record the setup.

</details>

[Compare logits across APIs](https://interactive-active-ai.github.io/NextTransformer/docs/getting-started/library/#compare-logits) · [Browse all methods](https://huggingface.co/spaces/NextTransformer/Methods) · [Install and upgrade](https://interactive-active-ai.github.io/NextTransformer/docs/getting-started/library/)

## Quick start

Train a reference configuration on NVIDIA GPUs (for CPU experiments, see the [unified API](#a-unified-api-for-dense-and-moe-architectures)).

<details>
<summary><b>Single node · Install, prepare ClimbMix and train on 8 GPUs</b></summary>

**1. Install** (Linux, NVIDIA GPUs, [uv](https://docs.astral.sh/uv/)):

```bash
git clone https://github.com/Interactive-Active-AI/NextTransformer.git && cd NextTransformer
uv sync --frozen --extra gpu --extra upstream && source .venv/bin/activate
uv pip install --no-deps --require-hashes -r requirements/linear.txt   # linear-attention kernels
```

**2. Prepare data** (pinned ClimbMix revision, ~600 GB, plus tokenizer and CORE bundle):

```bash
cp docs/public/site.native.example.json site.local.json        # set runtime_dir, resources and data_dir
hf download karpathy/climbmix-400b-shuffle --repo-type dataset \
  --revision 915333b4f8b8684f39aeaafea600fea6f43fb703 --local-dir /path/to/climbmix-400b-shuffle
source launch/env.sh --site-config site.local.json
python -m nexttransformer.prepare --site-config site.local.json
```

**3. Train on 8 GPUs:**

```bash
launch/train.sh --config configs/baseline/dense_full.json --site-config site.local.json \
  --output runs/dense_full --micro-batch 8 --formal --resume auto
```

</details>

<details>
<summary><b>Multi-node · Accelerate or Slurm (2 nodes × 8 GPUs)</b></summary>

Install `uv pip install accelerate==1.15.0` and launch one distributed job with node rank, main address and port mapped below:

```bash
export FLA_DISABLE_BACKEND_DISPATCH=1   # registered FLA Triton path (linear and hybrid methods)
accelerate launch --config_file launch/accelerate.yaml \
  --machine_rank "$NODE_RANK" --main_process_ip "$MASTER_ADDR" --main_process_port "$MASTER_PORT" \
  -m nexttransformer.train --config configs/linear/gdn.json --site-config site.local.json \
  --output runs/gdn --micro-batch 16 --formal
```

On Slurm, submit `sbatch launch/slurm.sbatch` directly. [Cluster setup and other node counts](https://interactive-active-ai.github.io/NextTransformer/docs/getting-started/quick-start/#multi-node)

</details>

Evaluation runs on schedule during training. See the [quick start guide](https://interactive-active-ai.github.io/NextTransformer/docs/getting-started/quick-start/) for smoke tests, auditing and result exports.

## Flash Residuals

**20 residual designs** and **[37 operator groups](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/#operators)** in a standalone PyTorch + Triton/CUDA library — drop into your own model, check against a PyTorch reference, and benchmark fused GPU kernels on identical inputs.

[Demo & film](https://interactive-active-ai.github.io/NextTransformer/#flash-residuals) · [Package](flash_residuals/README.md) · [Benchmarks](flash_residuals/benchmarks/README.md) · [Guide](https://interactive-active-ai.github.io/NextTransformer/docs/guides/flash-residuals/) · [Blog (EN](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/) / [中文)](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/zh/) · [Submit an operator](flash_residuals/CONTRIBUTING.md) · [Review spec](https://interactive-active-ai.github.io/NextTransformer/docs/guides/flash-residuals-submissions/)

<a href="https://interactive-active-ai.github.io/NextTransformer/#flash-residuals"><img src="website/public/flash-residuals/poster.webp" alt="Watch Flash Residuals and explore the PyTorch library" width="100%"></a>

- **Training parity (SM80, 50 steps):** [All 23 Fast vs. reference runs](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/#training) passed; **22 matched loss and global gradient norm at every step** (including all 6 seeds each for mHC and iHC).
- **End-to-end speed & memory:** Faster and lighter in [all 9 timed SM80 configs](flash_residuals/benchmarks/reports/sm80.md) — **mHC** sped up **2.63×** (358.8 → 136.3 ms/step), and **Dense Gated** saved **11.02 GiB** peak memory.

<details>
<summary><b>All 20 designs, reusable components and installation</b></summary>

| What you want to change | [Designs](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/#methods) and [components](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/#operators) |
|---|---|
| Scale or gate an update | ReZero, LayerScale, Gated Residual |
| Carry several streams | HC, mHC, SimpleHC, Single-Pass mHC, iHC, MoRE, xHC, ButterflyRes |
| Read earlier layers | AttnRes (full or block), Multi-Query Block AttnRes, Block MSAR |
| Explore a research idea | mHC-lite, TPHC, MHAR, Delta AttnRes, DAR, M3Former |
| Build your own connection | RMSNorm, ResidualMix, AddNorm, MixNorm, AddMixNorm, ValueResidual, GradSum (backward accumulator) |

- **Standalone PyTorch:** `python -m pip install './flash_residuals[triton]'` from the repo root (no NextTransformer dependency). Where available, `fused=False` runs the PyTorch reference on CPU or GPU.
- **Inside NextTransformer:** Pick a method in config and select kernels via `--speedups` (formal runs allow only `exact`; BF16 fast paths are for research).
- **Custom plugins:** See [Gated Residual and Single-Pass mHC plugins](flash_residuals/examples/plugins/README.md).

</details>

<details>
<summary><b>Benchmark tables · SM90 step time, peak memory, depth and width sweeps</b></summary>

**Single-GPU paired speedup** ([batch_sm90.json](flash_residuals/benchmarks/measurements/batch_sm90.json), 80 GB SM90, 23 layers, width 1,536, seq 2,048, fwd+bwd+AdamW; plain Dense = 215.36 ms/step; [interactive chart](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/#step)):

| Residual design | Batch | Step time (ms) | Speedup | Peak memory (GiB) |
|---|---:|---:|---:|---:|
| ButterflyRes | 1 | 534.80 → 120.59 | **4.43×** | 55.72 → 17.55 |
| Block MSAR | 4 | 690.22 → 142.95 | **4.83×** | 73.47 → 32.38 |
| Block AttnRes | 8 | 328.21 → 235.81 | **1.39×** | 45.31 → 43.48 |
| SimpleHC | 8 | 361.14 → 226.26 | **1.60×** | 50.87 → 43.06 |
| mHC | 8 | 677.87 → 250.22 | **2.71×** | 62.84 → 49.72 |
| HC | 8 | 507.58 → 485.58 | **1.05×** | 69.04 → 51.92 |

**Depth & width sweeps** (4 × 2,048 tokens; PyTorch → optimized ms/step · optimized peak; [scaling charts](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/#scaling)):

| Single-GPU study | 48 layers, width 1,536 | 23 layers, width 3,072 |
|---|---:|---:|
| [mHC · SM90 · #135](https://github.com/Interactive-Active-AI/NextTransformer/blob/bff587ae742feb4cb482121be90d2f8a2555e872/flash_residuals/README.md#L165-L192) | OOM → 265.3 ms · 57.9 GiB | OOM → 300.5 ms · 72.7 GiB |
| iHC · SM90 · #148 | [OOM → 253.77 ms · 57.71 GiB](flash_residuals/benchmarks/measurements/ihc_depth_sm90.json) | [OOM → 351.46 ms · 73.66 GiB](flash_residuals/benchmarks/measurements/ihc_hidden_sm90.json) |
| SimpleHC · SM80 | [703.76 → 539.48 ms · 50.89 GiB](flash_residuals/benchmarks/measurements/depth.json) | [941.61 → 785.76 ms · 67.18 GiB](flash_residuals/benchmarks/measurements/hidden.json) |

</details>

## Model zoo

Released weights live on the [NextTransformer Hugging Face Hub](https://huggingface.co/NextTransformer) (**Models** tab), including the [Arena collection](https://huggingface.co/collections/NextTransformer/arena-6b0d485dda28faaa08f44998) and contributor-hosted [Dense 200B scaling weights](https://huggingface.co/Enderfga/nextt-scaling-dense-200b-4k). The [leaderboard](https://interactive-active-ai.github.io/NextTransformer/#leaderboard) covers all evaluated runs.

<details>
<summary><b>Browse architectures by family</b></summary>

<!-- generated:model-zoo -->
| Family | Models |
|---|---|
| <img src="https://img.shields.io/badge/Baseline-7A8288?style=flat-square" alt="Baseline"> | Dense Baseline |
| <img src="https://img.shields.io/badge/Residual-33456E?style=flat-square" alt="Residual"> | Standard Residual · AttnRes · HC · mHC · MSAR · AttnRes-Canon · SimpleHC · ButterflyRes · Clean-CLB S=4 · Clean-CLB · Temporal-CLB · Loomformer |
| <img src="https://img.shields.io/badge/Looped-8B5CF6?style=flat-square" alt="Looped"> | UT-ACT · Fixed Recursive · Huginn · Ouro · DeepLoop · Parcae · MoR · LoopFormer · Circle Loop · Hyperloop · Hyperloop-CLB |
| <img src="https://img.shields.io/badge/Sparse-E5607E?style=flat-square" alt="Sparse"> | DSA · QSA · NSA · SeerAttn-style · MoBA |
| <img src="https://img.shields.io/badge/Linear-3F7FD9?style=flat-square" alt="Linear"> | DeltaNet · GSA + QK-norm · GLA · KDA · RetNet · ELU-Norm · GDN · Lightning · RWKV-7 |
| <img src="https://img.shields.io/badge/Hybrid-F07856?style=flat-square" alt="Hybrid"> | GDN-CLB · GDN–MHA 3:1 · GDN–MHA 1:1 · GDN–SWA · DeltaNet–MHA · KDA–MLA-NoPE · GDN–QSA · MoBA–MHA |
| <img src="https://img.shields.io/badge/Others-D99A2B?style=flat-square" alt="Others"> | SSSL · MQA · GQA · MLA-QK · MLA-NoPE-QK · Gated Attn (elem) · Gated Attn (head) · XSA · Inkling REL · Static SConv · Dynamic-KV SConv · Canon A–D |
<!-- /generated:model-zoo -->

\* Results coming soon. Papers, adaptations and configs are in the [model zoo docs](https://interactive-active-ai.github.io/NextTransformer/docs/methods/zoo/).

</details>

## The protocol at a glance

| | Dense 49.152B contract |
|---|---|
| **Data** | Pinned ClimbMix · 32,768-token tokenizer · 2,048 context · one global sample order |
| **Budget** | 49.152B input tokens · 46,875 updates × 1,048,576 tokens · seed 42 |
| **Compute** | 4.672 GFLOPs/token (fwd, bwd, aux & optimizer); ±1% at admission, ±2% over the run |
| **Evaluation** | 189 validation BPB checkpoints · 6 full CORE-22 events · independent Final BPB |
| **Baseline** | Dense full causal attention trained under the identical budget |

Parameters, memory and speed are outcomes, not controls. See the [full protocol](https://interactive-active-ai.github.io/NextTransformer/docs/protocol/overview/) and [compute accounting](https://interactive-active-ai.github.io/NextTransformer/docs/protocol/compute/).

## The MoE track

| | MoE 240 TPP contract |
|---|---|
| **Backbones** | Two Marin compute-optimal Grug MoE widths (`d768` & `d1024`), 256 experts, top-4 routing |
| **Data & optimizer** | Dolma 3 HQ in identical sample order · MuonH optimizer |
| **Token budget** | [240 tokens per active baseline parameter](moe/PROTOCOL.md#240-tpp-comparison) (excl. embedding & head) |
| **Evaluation** | Independent 6-source macro **Final BPB ↓**, 11-task **MoE-CORE ↑** (6-task mid-run subset) & relative throughput |
| **Admission** | ±1% compute at admission, ±2% cumulative audit · `moe-conservation-v1` (no VE/extra lookups) |

<!-- generated:moe-results -->
| 240 TPP leaderboard | Updates | Input tokens | Observatory views |
|---|---:|---:|---|
| [d768](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp) | 53,686 | 14.07B | [Model atlas](https://interactive-active-ai.github.io/NextTransformer/#atlas?track=d768-240tpp) · [Curves and evaluations](https://interactive-active-ai.github.io/NextTransformer/#results?track=d768-240tpp) |
| [d1024](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp) | 64,973 | 34.06B | [Model atlas](https://interactive-active-ai.github.io/NextTransformer/#atlas?track=d1024-240tpp) · [Curves and evaluations](https://interactive-active-ai.github.io/NextTransformer/#results?track=d1024-240tpp) |
<!-- /generated:moe-results -->

[MoE overview](https://interactive-active-ai.github.io/NextTransformer/docs/moe/overview/) · [MoE protocol](https://interactive-active-ai.github.io/NextTransformer/docs/moe/protocol/) · [`moe/`](moe/README.md) · [Submission flow](moe/README.md#submitting-a-method)

## Add your method

New methods and Arena entries follow the same 3-step workflow:

1. [Open a proposal issue](https://github.com/Interactive-Active-AI/NextTransformer/issues/new/choose) to discuss the method and run plan.
2. Implement the plugin on your fork, calibrate to the shared budget, and run `--formal`.
3. Audit and export the result, then open **one pull request** to `main` linking the proposal issue.

Start with the [plugin guide](https://interactive-active-ai.github.io/NextTransformer/docs/guides/plugins/) and [CONTRIBUTING.md](CONTRIBUTING.md).

## Auto-research arena

<a href="https://interactive-active-ai.github.io/NextTransformer/docs/arena/overview/"><img src=".github/assets/readme/arena-en.webp" alt="Arena v2: agent-native research, end to end" width="100%"></a>

> [!NOTE]
> **Arena v2 is live.** Autonomous LLM agents can research end to end through our [research gym](gym/README.md) (MCP tools, metered compute and traces), and submit architectures trained under the exact same protocol, ranked on the same leaderboard with a disclosure card. [Explore the Arena](https://interactive-active-ai.github.io/NextTransformer/docs/arena/overview/)

## Built on NextTransformer

Community projects extending NextTransformer:

<table>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/Enderfga/NextTransformer-V"><img src="https://raw.githubusercontent.com/Enderfga/NextTransformer-V/8cd729800cea4ab23fdc5c083e8e2c68f2e654f7/docs/assets/banner.webp" alt="NextTransformer-V: a multimodal track for NextTransformer" width="100%"></a>
<h3><a href="https://github.com/Enderfga/NextTransformer-V">NextTransformer-V</a></h3>
<p><img src="https://img.shields.io/badge/Multimodal-1BAF7A?style=flat-square" alt="Multimodal"> by <a href="https://github.com/Enderfga">@Enderfga</a></p>
<p>Trains every NextTransformer method on frozen SigLIP2 image tokens interleaved with text at 8,192 context, compute-matched within 1%. Its pre-registered first study investigates where hybrid backbones read 2D image layout.</p>
</td>
<td width="50%" valign="top">
<a href="https://github.com/DAGroup-PKU/ResearchBoost-Agent"><img src="https://raw.githubusercontent.com/DAGroup-PKU/ResearchBoost-Agent/600043885d7eb3e9326725b47e966e273712dfe2/docs/assets/readme/banner-en.jpg" alt="ResearchBoost-Agent: AI that accelerates the research that advances AI" width="100%"></a>
<h3><a href="https://github.com/DAGroup-PKU/ResearchBoost-Agent">ResearchBoost-Agent</a></h3>
<p><img src="https://img.shields.io/badge/Training%20speedups-8C0000?style=flat-square" alt="Training speedups"> by <a href="https://github.com/AI4AI-for-Anything">AI4AI for Anything</a>, contributed by <a href="https://github.com/henry-y">@henry-y</a></p>
<p>Profiles, optimizes and validates AI training code. Contributed NextTransformer’s opt-in <code>--speedups</code> (<a href="https://github.com/Interactive-Active-AI/NextTransformer/pull/26">#26</a>): fused shared-shell kernels whose formal-safe <code>exact</code> mode matches bit-for-bit and trains <code>dense_full</code> 1.38× faster on 8 GPUs.</p>
</td>
</tr>
<tr>
<td colspan="2" align="center">
<h3>Your project here</h3>
<p>Built on NextTransformer’s code or protocol? Share it in <a href="https://github.com/Interactive-Active-AI/NextTransformer/discussions/categories/show-and-tell">Show and tell</a> or open a PR adding a banner card.</p>
<sub>Listed projects are public and credit NextTransformer in their README.</sub>
</td>
</tr>
</table>

## Roadmap

- **2K scaling:** start with the [T3 size sweep](https://interactive-active-ai.github.io/NextTransformer/#scaling), refine fits, check preregistered forecasts, then hold out C200.
- **MoE track:** the [240 TPP leaderboard](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp) updates with every published run.
- **Hybrid GDN + QSA:** formal results, cumulative audit and [run notes](https://interactive-active-ai.github.io/NextTransformer/docs/results/runs/qsa_hybrid/) live.
- **Model releases:** published weights on [Hugging Face Hub](https://huggingface.co/NextTransformer/models) and released architectures in the [method catalog](https://huggingface.co/spaces/NextTransformer/Methods).

See the [full roadmap](https://interactive-active-ai.github.io/NextTransformer/docs/roadmap/).

## Community

- [Discord](https://discord.gg/k2XPXW6Jz) — chat in `#general` (permanent invite)
- [GitHub Discussions](https://github.com/Interactive-Active-AI/NextTransformer/discussions) — proposals, questions and ideas
- [WeChat group](https://interactive-active-ai.github.io/NextTransformer/docs/community/#wechat)

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md), [Code of Conduct](CODE_OF_CONDUCT.md), [Repository map](https://interactive-active-ai.github.io/NextTransformer/docs/getting-started/repository/) and [Security](SECURITY.md).

## Citation

```bibtex
@software{nexttransformer2026,
  title   = {NextTransformer: An Open Framework and Fair Benchmark for Next-Generation Transformer Architectures},
  author  = {{NextTransformer contributors}},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/Interactive-Active-AI/NextTransformer}
}
```

## Acknowledgments

Built on [nanochat](https://github.com/karpathy/nanochat) and ideas from [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt), using [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) kernels and [ClimbMix](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle). We thank the authors of every method in the zoo. Released under the [MIT License](LICENSE); see [third-party notices](THIRD_PARTY_NOTICES.md).

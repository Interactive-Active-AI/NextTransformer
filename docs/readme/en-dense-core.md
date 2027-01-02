<div align="center">

<a href="https://interactive-active-ai.github.io/NextTransformer/"><img src="../../.github/assets/banner.jpg" alt="NextTransformer: toward the next generation of Transformers" width="100%"></a>

<h3>The comprehensive, cutting-edge open-source framework, benchmark<br>and auto-research platform for next-generation Transformers</h3>

<p>
<a href="https://interactive-active-ai.github.io/NextTransformer/"><img src="../../.github/assets/readme/button-observatory-en.webp" alt="Explore the observatory" height="60"></a>
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/"><img src="../../.github/assets/readme/button-docs-en.webp" alt="Read the docs" height="60"></a>
<a href="#quick-start"><img src="../../.github/assets/readme/button-quickstart-en.webp" alt="Quick start" height="60"></a>
<a href="https://interactive-active-ai.github.io/NextTransformer/#flash-residuals"><img src="../../.github/assets/readme/button-flash-residuals.webp" alt="Flash Residuals" height="60"></a>
</p>

<p>
<a href="#results"><img alt="Leaderboard" src="https://img.shields.io/badge/leaderboard-live-96C1F1?style=flat&amp;labelColor=D1E5FF" height="19"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextT-Blogs/"><img alt="NextTransformer research blog" src="https://img.shields.io/badge/Blog-F6D7AB?style=flat" height="19"></a>&thinsp;
<a href="https://huggingface.co/NextTransformer"><img alt="Model weights on Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-models-F5CE70?style=flat&amp;logo=huggingface&amp;logoColor=79501F&amp;labelColor=FFF0BB" height="19"></a>&thinsp;
<a href="https://discord.gg/k2XPXW6Jz"><img alt="Join Discord" src="https://img.shields.io/badge/Discord-D3C2F3?style=flat&amp;logo=discord&amp;logoColor=574589" height="19"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/community/#wechat"><img alt="WeChat group" src="https://img.shields.io/badge/WeChat-F5CED9?style=flat&amp;logo=wechat&amp;logoColor=8B4161" height="19"></a>&thinsp;
<a href="https://github.com/Interactive-Active-AI/NextTransformer/discussions"><img alt="GitHub Discussions" src="https://img.shields.io/badge/Discussions-C4D4F6?style=flat&amp;logo=github&amp;logoColor=475D8A" height="19"></a>
<br>
<img alt="Python 3.10–3.13" src="https://img.shields.io/badge/Python-3.10--3.13-A4CBEB?style=flat&amp;logo=python&amp;logoColor=345B86&amp;labelColor=D7EBFA" height="19">&thinsp;
<img alt="PyTorch 2.9.1" src="https://img.shields.io/badge/PyTorch-2.9.1-F4AF98?style=flat&amp;logo=pytorch&amp;logoColor=9D4436&amp;labelColor=FFE0D2" height="19">&thinsp;
<a href="../../LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/MIT-E3D7F4?style=flat" height="19"></a>&thinsp;
<a href="../../CITATION.cff"><img alt="Cite NextTransformer" src="https://img.shields.io/badge/Cite-F6D7AB?style=flat" height="19"></a>&thinsp;
<img alt="English (current language)" src="https://img.shields.io/badge/English-A9C7EB?style=flat" height="19">&nbsp;<a href="../../README.zh-CN.md"><img alt="简体中文" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-E9EFF6?style=flat" height="19"></a>
</p>

<p><strong>Same data. Same tokens. Same FLOPs.</strong><br>
Benchmarking <b>65 Dense &amp; MoE architectures</b> under one audited protocol — for humans and AI agents alike.</p>

</div>

## Highlights

<table><tr><td nowrap>
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/methods/zoo/"><img src="../../.github/assets/readme/card-framework-en.webp" alt="Many architectures, one framework: attention, sparse, linear, looped, residual and hybrid models such as GQA, NSA, MoBA, GDN, KDA, Ouro, AttnRes and GDN+SWA plug into one shared trainer, data pipeline and evaluation." width="760"></a>&nbsp;&nbsp;&nbsp;<a href="https://interactive-active-ai.github.io/NextTransformer/docs/protocol/overview/"><img src="../../.github/assets/readme/card-protocol-en.webp" alt="A fair, explicit protocol: same data, tokens, optimizer, schedule and evaluation for every model; training compute matched to within 1% and audited over the whole run." width="760"></a>&nbsp;&nbsp;&nbsp;<a href="https://interactive-active-ai.github.io/NextTransformer/#scaling"><img src="../../.github/assets/readme/card-scale-en.webp" alt="2K scaling study at fixed compute: Dense, MoE, KDA–DSA and Fixed Recursive each sweep four depths, 16 T3 configurations at 10²⁰ training FLOPs per run with a 2,048-token context. T3 comes first, then T4, T5 and a held-out C200 test." width="760"></a>&nbsp;&nbsp;&nbsp;<a href="https://interactive-active-ai.github.io/NextTransformer/docs/arena/task/"><img src="../../.github/assets/readme/card-agent-en.webp" alt="Agent-native research: hand the arena task to your agent; the full version, Arena v2, has been live since November 14, 2026." width="760"></a>&nbsp;&nbsp;&nbsp;<a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp"><img src="../../.github/assets/readme/card-moe-en.webp" alt="MoE track: sparse experts under one contract. Two Marin-derived sizes, d768 at 14.07B tokens and d1024 at 34.06B tokens, both 256 experts with top-4 routing at 240 tokens per active parameter, scored by MoE-CORE." width="760"></a>
</td></tr></table>

<p align="center"><sub>← Scroll horizontally to browse all 5 highlights · Click any card to explore →</sub></p>

<a name="dense"></a><a name="moe-240-tpp"></a>

## Results

Select a **Track** and **Metric** to switch leaderboards; scroll vertically inside the chart for all methods.

<!-- generated:leaderboard -->
<p>
<a href="#results"><img src="../../.github/assets/readme/controls/lbl-track-en.svg" alt="Track" height="30"></a>&thinsp;
<a href="#results"><img src="../../.github/assets/readme/controls/track-dense-on-en.svg" alt="Dense · 49.152B" height="30"></a>&thinsp;
<a href="en-moe-d768-core.md#results"><img src="../../.github/assets/readme/controls/track-moe-d768-off-en.svg" alt="MoE · d768" height="30"></a>&thinsp;
<a href="en-moe-d1024-core.md#results"><img src="../../.github/assets/readme/controls/track-moe-d1024-off-en.svg" alt="MoE · d1024" height="30"></a>
<a href="#results"><img src="../../.github/assets/readme/controls/sep.svg" alt="" height="30"></a>
<a href="#results"><img src="../../.github/assets/readme/controls/lbl-metric-en.svg" alt="Metric" height="30"></a>&thinsp;
<a href="../../README.md#results"><img src="../../.github/assets/readme/controls/metric-bpb-off-en.svg" alt="Final BPB ↓" height="30"></a>&thinsp;
<a href="#results"><img src="../../.github/assets/readme/controls/metric-core-dense-on-en.svg" alt="CORE-22 ↑" height="30"></a>
</p>

<table height="392"><tr><td>
<a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=core"><img width="980" src="../../.github/assets/readme/results-core-en.svg" alt="Dense · 49.152B · CORE-22 ↑ · Loomformer 40.495, Clean-CLB S=4 38.668, Clean-CLB 38.203, Temporal-CLB 38.135, ButterflyRes 38.121"></a>
</td></tr></table>

<sub>† Partial record · ‡ CORE rank only · Scroll vertically inside the chart for all methods</sub>

<p>
<a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=core"><img src="../../.github/assets/readme/ui/pill-observatory-en.svg" alt="Open Interactive Observatory" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/results/leaderboard/"><img src="../../.github/assets/readme/ui/pill-full-table-en.svg" alt="Full Table" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/results/scoring/"><img src="../../.github/assets/readme/ui/pill-scoring-en.svg" alt="Scoring Guide" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=equal"><img src="../../.github/assets/readme/ui/pill-equal-core-en.svg" alt="Equal-weight CORE" height="26"></a>&thinsp;
<a href="https://github.com/Interactive-Active-AI/NextTransformer/discussions/159"><img src="../../.github/assets/readme/ui/pill-d159-en.svg" alt="Discussion #159" height="26"></a>
</p>
<!-- /generated:leaderboard -->

## The observatory

<a href="https://interactive-active-ai.github.io/NextTransformer/"><img src="../../.github/assets/readme/observatory.webp" alt="The NextTransformer observatory: learning curves, leaderboard, model atlas and arena" width="100%"></a>

<p align="center"><sub>Interactive learning curves, replayable leaderboards, all 22 CORE tasks, architecture diagrams and model cards — live in your browser.</sub></p>

## News

| Date | Update |
| --- | --- |
| <img src="https://img.shields.io/badge/2027--01--02-E5607E?style=flat-square" alt="2027-01-02" height="18"> | **Leaderboards** now default to independent Final BPB, with button toggles for weighted Dense CORE-22 and MoE-CORE. |
| <img src="https://img.shields.io/badge/2027--01--01-E5607E?style=flat-square" alt="2027-01-01" height="18"> | **Flash Residuals** ships 20 PyTorch residual designs, 37 operator groups and fused Triton/CUDA kernels. |

<details>
<summary><b>Earlier updates · October–December 2026</b></summary>

- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-12-17** · **Capacity conservation & pre-training protocol gates** are live for Dense ([`dense-conservation-v1`](https://interactive-active-ai.github.io/NextTransformer/docs/protocol/admission/#capacity-conservation-and-pre-training-gate)) and MoE ([`moe-conservation-v1`](https://interactive-active-ai.github.io/NextTransformer/docs/moe/protocol/#capacity-conservation-and-pre-training-gate)): Dense caps lookup-table parameters at 704.6M with a compute-density floor (ρ_compute ≥ 3.0 FLOPs/param/token) and a 32 GiB training-state ceiling; MoE strictly bans value embeddings and extra lookup tables while bounding total parameter (≤ 1.50×) and state (≤ 1.60×) expansion; `python -m nexttransformer.checks.preflight` and `--formal` verify compliance in seconds before training starts. Pre-policy Arena entries exceeding the Dense lookup cap (**Hydra** and **N-gram AttnRes-Canon**) are now shown in the [Arena](https://interactive-active-ai.github.io/NextTransformer/#arena) only.
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-12-15** · **[NextTransformer 0.2.0](#a-unified-api-for-dense-and-moe-architectures)** is on [PyPI](https://pypi.org/project/nexttransformer/0.2.0/). All [65 Dense and MoE methods](https://huggingface.co/spaces/NextTransformer/Methods) work with PyTorch and Hugging Face Transformers.
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-12-14** · **[MoRE](../../moe/methods/more/)** (Multi-channel Residual Enrichment) joins both [d768-240tpp](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp) and [d1024-240tpp](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp) MoE leaderboards, accompanied by the research note [On the Design of Enriching Residuals](https://selen-suyue.github.io/biosite/post/on-the-design-of-enriching-residuals/). Contributed by [@Selen-Suyue](https://github.com/Selen-Suyue) and [@Enderfga](https://github.com/Enderfga).
- <img src="https://img.shields.io/badge/BLOG-F6D7AB?style=flat-square" alt="Blog" height="18"> **2026-12-09** · New blog post: [Inside Arena v2](https://interactive-active-ai.github.io/NextT-Blogs/arena-v2/) covers how Arena v2 works, what the first three fully autonomous sessions produced, and the four problems they exposed in the benchmark, which Arena v3 sets out to fix. It comes with a [research trace](https://interactive-active-ai.github.io/NextT-Blogs/arena-v2/trace/) of all three sessions.
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-12-02** · **mHC, SimpleHC and HC** complete the [d1024-240tpp](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp) MoE comparison. All five baselines now have audited results at both widths. Contributed by [@Selen-Suyue](https://github.com/Selen-Suyue) and [@Enderfga](https://github.com/Enderfga).
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-11-26** · **240 TPP MoE residual results** are live across both tracks: all five arms (Baseline, HC, mHC, SimpleHC, iHC) on [d768-240tpp](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp), plus Baseline and iHC on [d1024-240tpp](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp).
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-11-23** · The **[MoE track](#the-moe-track)** is open: two Marin-derived backbones, a [240 TPP comparison](../../moe/PROTOCOL.md#240-tpp-comparison) at 14.07B and 34.06B tokens, MoE-CORE and a shared throughput harness. [Read the MoE protocol](https://interactive-active-ai.github.io/NextTransformer/docs/moe/protocol/).
- <img src="https://img.shields.io/badge/LIVE-8B5CF6?style=flat-square" alt="Live" height="18"> **2026-11-14** · **Arena v2** is live: agent-native research end to end, through a [research gym](../../gym/README.md) with MCP tools, metered compute and research traces.
- **2026-11-13** · The [2K scaling study is open](https://interactive-active-ai.github.io/NextTransformer/#scaling), starting with 16 T3 configurations across four families. [Choose a configuration, find reference code and contribute](https://interactive-active-ai.github.io/NextTransformer/#contribute).
- <img src="https://img.shields.io/badge/BLOG-F6D7AB?style=flat-square" alt="Blog" height="18"> **2026-11-11** · The research blog is live. The first post traces [how Opus found AttnRes-Canon](https://interactive-active-ai.github.io/NextT-Blogs/attnres-canon/en/). [Blog repository](https://github.com/Interactive-Active-AI/NextT-Blogs)
- <img src="https://img.shields.io/badge/COMMUNITY-2A78D6?style=flat-square" alt="Community" height="18"> **2026-11-04** · **[NextTransformer-V](https://github.com/Enderfga/NextTransformer-V)** by [@Enderfga](https://github.com/Enderfga): a community multimodal track that trains every NextTransformer method on interleaved image and text tokens under the same compute-matched contract. Its first study, pre-registered, asks where hybrid backbones get the 2D layout of an image.
- <img src="https://img.shields.io/badge/NEW-E5607E?style=flat-square" alt="New" height="18"> **2026-10-31** · NextTransformer is now open source: 31 finished runs, 36 model cards, the full protocol, the documentation and the observatory.

</details>

<a name="pypi-and-hugging-face"></a>

## A unified API for Dense and MoE architectures

<a href="https://pypi.org/project/nexttransformer/0.2.0/"><img src="../../.github/assets/readme/ui/api-overview-en.svg" alt="NextTransformer 0.2.0: 65 methods across Dense and MoE, PyTorch and Hugging Face Transformers, CPU ready, reusable layers" width="100%"></a>

<table>
<tr>
<td width="33%" valign="top">
<b>Core · PyTorch</b><br>
<code>pip install nexttransformer</code><br>
<sub>Build models or import standalone HC, mHC, AttnRes and causal self-attention layers.</sub>
</td>
<td width="34%" valign="top">
<b>Transformers</b><br>
<code>pip install 'nexttransformer[transformers]'</code><br>
<sub>Use <code>AutoConfig</code>, <code>AutoModelForCausalLM</code> and <code>Trainer</code> with one method ID.</sub>
</td>
<td width="33%" valign="top">
<b>Hub Catalog</b><br>
<code>pip install 'nexttransformer[hf]'</code><br>
<sub>Query all 65 registered methods from Python via <code>nt.list_models(source="hub")</code>.</sub>
</td>
</tr>
</table>

**Swap Dense and MoE backbones in one loop** (runs immediately on CPU with identical batch, vocabulary and seed):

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

<sub>Tiny/custom Dense presets disable value embeddings (VE) by default; pass <code>value_embeddings="native"</code> to keep native VE (reference configs preserve it automatically).</sub>

<details>
<summary><b>Hugging Face Transformers · AutoClasses and Trainer</b></summary>

Importing `nexttransformer.hf` registers NextTransformer’s adapter in the current process. Pass **unshifted labels** — `AutoModelForCausalLM` shifts them internally:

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

Use `AutoModel` for hidden states. With `Trainer`, pass `NextTransformerCallback()` to keep Dense training stages and MoE router updates synchronized with optimizer steps.

</details>

<details>
<summary><b>Inspect full-size 2B &amp; 4.7B MoRE models on meta device (zero memory)</b></summary>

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

<sub>Totals include all experts; the MoE 240 TPP token budget counts baseline active backbone parameters (excluding embedding and output head). Save <code>config.to_dict()</code> and <code>config.fingerprint</code> to record exact architecture settings.</sub>

</details>

<p>
<a href="https://pypi.org/project/nexttransformer/0.2.0/"><img src="../../.github/assets/readme/ui/pill-pypi-en.svg" alt="PyPI 0.2.0" height="26"></a>&thinsp;
<a href="https://huggingface.co/spaces/NextTransformer/Methods"><img src="../../.github/assets/readme/ui/pill-hf-catalog-en.svg" alt="65 Methods on HF Hub" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/getting-started/library/#compare-logits"><img src="../../.github/assets/readme/ui/pill-compare-logits-en.svg" alt="Compare Logits (PT vs HF)" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/getting-started/library/"><img src="../../.github/assets/readme/ui/pill-api-guide-en.svg" alt="Library Docs" height="26"></a>
</p>

## Quick start

<a href="https://interactive-active-ai.github.io/NextTransformer/docs/getting-started/quick-start/"><img src="../../.github/assets/readme/ui/quickstart-flow-en.svg" alt="Quick start: 01 Install with uv, 02 Prepare ClimbMix, 03 Train on 8 GPUs or multi-node" width="100%"></a>

<details>
<summary><b>Single node · Install, prepare ClimbMix and train on 8 GPUs</b></summary>

**1. Install** (Linux, NVIDIA GPUs, `uv`):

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

Install `uv pip install accelerate==1.15.0` and launch one distributed job:

```bash
export FLA_DISABLE_BACKEND_DISPATCH=1   # registered FLA Triton path (linear and hybrid methods)
accelerate launch --config_file launch/accelerate.yaml \
  --machine_rank "$NODE_RANK" --main_process_ip "$MASTER_ADDR" --main_process_port "$MASTER_PORT" \
  -m nexttransformer.train --config configs/linear/gdn.json --site-config site.local.json \
  --output runs/gdn --micro-batch 16 --formal
```

On Slurm, submit `sbatch launch/slurm.sbatch` directly.

</details>

<p>
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/getting-started/quick-start/"><img src="../../.github/assets/readme/ui/pill-quickstart-guide-en.svg" alt="Full Quick Start & Multi-Node Guide" height="26"></a>
</p>

## Flash Residuals

A standalone PyTorch + Triton/CUDA residual connection library — drop into your own model, verify against a PyTorch reference, and benchmark fused GPU kernels on identical inputs.

<p>
<a href="https://interactive-active-ai.github.io/NextTransformer/#flash-residuals"><img src="../../.github/assets/readme/ui/pill-fr-demo-en.svg" alt="Film & Interactive Demo" height="26"></a>&thinsp;
<a href="../../flash_residuals/README.md"><img src="../../.github/assets/readme/ui/pill-fr-pkg-en.svg" alt="Standalone Package" height="26"></a>&thinsp;
<a href="../../flash_residuals/benchmarks/README.md"><img src="../../.github/assets/readme/ui/pill-fr-bench-en.svg" alt="Benchmarks" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/guides/flash-residuals/"><img src="../../.github/assets/readme/ui/pill-fr-guide-en.svg" alt="Docs Guide" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/"><img src="../../.github/assets/readme/ui/pill-fr-blog-en.svg" alt="Blog (EN / 中文)" height="26"></a>&thinsp;
<a href="../../flash_residuals/CONTRIBUTING.md"><img src="../../.github/assets/readme/ui/pill-fr-submit-en.svg" alt="Submit an Operator" height="26"></a>
</p>

<a href="https://interactive-active-ai.github.io/NextTransformer/#flash-residuals"><img src="../../website/public/flash-residuals/poster.webp" alt="Watch Flash Residuals and explore the PyTorch library" width="100%"></a>

<a href="../../flash_residuals/benchmarks/reports/sm80.md"><img src="../../.github/assets/readme/ui/flash-stats-en.svg" alt="Flash Residuals highlights: 20 designs and 37 op groups, 23 of 23 parity checks passed, up to 4.83x faster and 11.02 GiB saved" width="100%"></a>

<details>
<summary><b>All 20 designs, reusable components and installation</b></summary>

| What you want to change | Designs and reusable components |
|---|---|
| Scale or gate an update | ReZero, LayerScale, Gated Residual |
| Carry several streams | HC, mHC, SimpleHC, Single-Pass mHC, iHC, MoRE, xHC, ButterflyRes |
| Read earlier layers | AttnRes (full or block), Multi-Query Block AttnRes, Block MSAR |
| Explore a research idea | mHC-lite, TPHC, MHAR, Delta AttnRes, DAR, M3Former |
| Build your own connection | RMSNorm, ResidualMix, AddNorm, MixNorm, AddMixNorm, ValueResidual, GradSum (backward accumulator) |

- **Standalone PyTorch:** `python -m pip install './flash_residuals[triton]'` from the repo root (no NextTransformer dependency); `fused=False` runs the PyTorch reference on CPU or GPU.
- **Inside NextTransformer:** Select via `--speedups` (formal runs allow only `exact`; BF16 fast paths are for research). See [example plugins](../../flash_residuals/examples/plugins/README.md) and the [submission review spec](https://interactive-active-ai.github.io/NextTransformer/docs/guides/flash-residuals-submissions/).

</details>

<details>
<summary><b>Benchmark tables · SM90 step time, peak memory, depth and width sweeps</b></summary>

**Single-GPU paired speedup** (80 GB SM90, 23 layers, width 1,536, seq 2,048, fwd+bwd+AdamW; plain Dense = 215.36 ms/step; [raw data](../../flash_residuals/benchmarks/measurements/batch_sm90.json)):

| Residual design | Batch | Step time (ms) | Speedup | Peak memory (GiB) |
|---|---:|---:|---:|---:|
| ButterflyRes | 1 | 534.80 → 120.59 | **4.43×** | 55.72 → 17.55 |
| Block MSAR | 4 | 690.22 → 142.95 | **4.83×** | 73.47 → 32.38 |
| Block AttnRes | 8 | 328.21 → 235.81 | **1.39×** | 45.31 → 43.48 |
| SimpleHC | 8 | 361.14 → 226.26 | **1.60×** | 50.87 → 43.06 |
| mHC | 8 | 677.87 → 250.22 | **2.71×** | 62.84 → 49.72 |
| HC | 8 | 507.58 → 485.58 | **1.05×** | 69.04 → 51.92 |

**Depth & width sweeps** (4 × 2,048 tokens; PyTorch → optimized ms/step · optimized peak):

| Single-GPU study | 48 layers, width 1,536 | 23 layers, width 3,072 |
|---|---:|---:|
| [mHC · SM90 · #135](https://github.com/Interactive-Active-AI/NextTransformer/blob/bff587ae742feb4cb482121be90d2f8a2555e872/flash_residuals/README.md#L165-L192) | OOM → 265.3 ms · 57.9 GiB | OOM → 300.5 ms · 72.7 GiB |
| iHC · SM90 · #148 | [OOM → 253.77 ms · 57.71 GiB](../../flash_residuals/benchmarks/measurements/ihc_depth_sm90.json) | [OOM → 351.46 ms · 73.66 GiB](../../flash_residuals/benchmarks/measurements/ihc_hidden_sm90.json) |
| SimpleHC · SM80 | [703.76 → 539.48 ms · 50.89 GiB](../../flash_residuals/benchmarks/measurements/depth.json) | [941.61 → 785.76 ms · 67.18 GiB](../../flash_residuals/benchmarks/measurements/hidden.json) |

</details>

## Model zoo

Released model weights and tokenizers are hosted on Hugging Face across seven architecture families.

<p>
<a href="https://huggingface.co/NextTransformer"><img src="../../.github/assets/readme/ui/pill-hf-models-en.svg" alt="Hugging Face Models" height="26"></a>&thinsp;
<a href="https://huggingface.co/collections/NextTransformer/arena-6b0d485dda28faaa08f44998"><img src="../../.github/assets/readme/ui/pill-arena-col-en.svg" alt="Arena Collection" height="26"></a>&thinsp;
<a href="https://huggingface.co/Enderfga/nextt-scaling-dense-200b-4k"><img src="../../.github/assets/readme/ui/pill-dense-200b-en.svg" alt="Dense 200B Scaling Weights" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/methods/zoo/"><img src="../../.github/assets/readme/ui/pill-zoo-docs-en.svg" alt="Model Zoo Docs" height="26"></a>
</p>

<details>
<summary><b>Browse all architectures by family</b></summary>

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

<sub>\* Results coming soon.</sub>

</details>

<a name="the-moe-track"></a>

## The protocol at a glance

Parameters, memory and speed are **outcomes**, never controls. Both tracks enforce strict compute parity (±1% at admission, ±2% cumulative audit).

| Dimension | Dense · 49.152B | MoE · 240 TPP |
|---|---|---|
| **Backbone** | Full causal attention baseline (2,048 context) | Marin Grug MoE (`d768` & `d1024`), 256 experts, top-4 |
| **Data & optimizer** | Pinned ClimbMix (32,768 vocab) · Muon + AdamW | Dolma 3 HQ (global sample order) · MuonH |
| **Budget** | 49.152B tokens · 46,875 updates · 4.672 GFLOPs/tok | 240 tokens / active baseline param (14.07B & 34.06B) |
| **Evaluation** | Independent **Final BPB ↓** · 6× **CORE-22 ↑** | 6-source macro **Final BPB ↓** · 11-task **MoE-CORE ↑** |
| **Capacity gate** | `dense-conservation-v1` (lookup ≤ 704.6M, ρ ≥ 3.0) | `moe-conservation-v1` (no VE/lookups, params ≤ 1.50×) |

<!-- generated:moe-results -->
| 240 TPP leaderboard | Updates | Input tokens | Observatory views |
|---|---:|---:|---|
| [d768](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp) | 53,686 | 14.07B | [Model atlas](https://interactive-active-ai.github.io/NextTransformer/#atlas?track=d768-240tpp) · [Curves and evaluations](https://interactive-active-ai.github.io/NextTransformer/#results?track=d768-240tpp) |
| [d1024](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d1024-240tpp) | 64,973 | 34.06B | [Model atlas](https://interactive-active-ai.github.io/NextTransformer/#atlas?track=d1024-240tpp) · [Curves and evaluations](https://interactive-active-ai.github.io/NextTransformer/#results?track=d1024-240tpp) |
<!-- /generated:moe-results -->

<p>
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/protocol/overview/"><img src="../../.github/assets/readme/ui/pill-dense-proto-en.svg" alt="Dense Protocol" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/protocol/compute/"><img src="../../.github/assets/readme/ui/pill-compute-en.svg" alt="Compute Accounting" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/moe/protocol/"><img src="../../.github/assets/readme/ui/pill-moe-proto-en.svg" alt="MoE Protocol" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/moe/results/"><img src="../../.github/assets/readme/ui/pill-moe-results-en.svg" alt="MoE Results" height="26"></a>&thinsp;
<a href="../../moe/README.md#submitting-a-method"><img src="../../.github/assets/readme/ui/pill-moe-submit-en.svg" alt="MoE Submission Flow" height="26"></a>
</p>

## Add your method

<a href="https://interactive-active-ai.github.io/NextTransformer/docs/guides/plugins/"><img src="../../.github/assets/readme/ui/add-method-flow-en.svg" alt="Add your method: 01 Propose, 02 Calibrate and Train, 03 Audit and Open PR" width="100%"></a>

<p>
<a href="https://github.com/Interactive-Active-AI/NextTransformer/issues/new/choose"><img src="../../.github/assets/readme/ui/pill-proposal-en.svg" alt="Open Proposal Issue" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/guides/plugins/"><img src="../../.github/assets/readme/ui/pill-plugin-guide-en.svg" alt="Plugin Guide" height="26"></a>&thinsp;
<a href="../../CONTRIBUTING.md"><img src="../../.github/assets/readme/ui/pill-contributing-en.svg" alt="CONTRIBUTING.md" height="26"></a>
</p>

## Auto-research arena

<a href="https://interactive-active-ai.github.io/NextTransformer/docs/arena/overview/"><img src="../../.github/assets/readme/arena-en.webp" alt="Arena v2: agent-native research, end to end" width="100%"></a>

> [!NOTE]
> **Arena v2 is live.** Autonomous LLM agents research end to end via our MCP research gym (metered compute & full traces), train under the exact same protocol, and enter the same leaderboard with a disclosure card.

<p>
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/arena/overview/"><img src="../../.github/assets/readme/ui/pill-arena-overview-en.svg" alt="Arena Overview" height="26"></a>&thinsp;
<a href="../../gym/README.md"><img src="../../.github/assets/readme/ui/pill-research-gym-en.svg" alt="Research Gym (MCP)" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/arena/rules/"><img src="../../.github/assets/readme/ui/pill-arena-rules-en.svg" alt="Arena Rules" height="26"></a>
</p>

## Built on NextTransformer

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
<p>Profiles, optimizes and validates AI training code. Contributed NextTransformer’s opt-in <code>--speedups</code> (#26): fused shared-shell kernels whose formal-safe <code>exact</code> mode matches bit-for-bit and trains <code>dense_full</code> 1.38× faster on 8 GPUs.</p>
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

| Focus | Current milestone |
|---|---|
| **2K scaling** | T3 size sweep across 4 families → refine scaling fits → held-out C200 test |
| **MoE track** | Continuous audited updates on `d768-240tpp` and `d1024-240tpp` |
| **Hybrid GDN + QSA** | Formal results, cumulative audit and run notes published |
| **Model releases** | Open weights & tokenizers on Hugging Face Hub + 65-method catalog |

<p>
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/roadmap/"><img src="../../.github/assets/readme/ui/pill-roadmap-en.svg" alt="Full Roadmap" height="26"></a>
</p>

## Community

<p>
<a href="https://discord.gg/k2XPXW6Jz"><img src="../../.github/assets/readme/ui/pill-discord-en.svg" alt="Discord #general" height="26"></a>&thinsp;
<a href="https://github.com/Interactive-Active-AI/NextTransformer/discussions"><img src="../../.github/assets/readme/ui/pill-discussions-en.svg" alt="GitHub Discussions" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/community/#wechat"><img src="../../.github/assets/readme/ui/pill-wechat-en.svg" alt="WeChat Group" height="26"></a>&thinsp;
<a href="../../CONTRIBUTING.md"><img src="../../.github/assets/readme/ui/pill-contributing-en.svg" alt="CONTRIBUTING.md" height="26"></a>&thinsp;
<a href="../../CODE_OF_CONDUCT.md"><img src="../../.github/assets/readme/ui/pill-coc-en.svg" alt="Code of Conduct" height="26"></a>&thinsp;
<a href="https://interactive-active-ai.github.io/NextTransformer/docs/getting-started/repository/"><img src="../../.github/assets/readme/ui/pill-repo-map-en.svg" alt="Repository Map" height="26"></a>&thinsp;
<a href="../../SECURITY.md"><img src="../../.github/assets/readme/ui/pill-security-en.svg" alt="Security Policy" height="26"></a>
</p>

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

- **Training runtimes & backbones:** [nanochat](https://github.com/karpathy/nanochat), [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) (Muon), and [Marin](https://github.com/marin-community/marin) (compute-optimal Grug MoE & MuonH).
- **Datasets & evaluation:** [ClimbMix](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle), [Dolma 3 HQ](https://huggingface.co/allenai) & `dolma2-tokenizer` (AllenAI), and [DCLM](https://github.com/mlfoundations/dclm) (CORE benchmark suite).
- **Kernels & ecosystem:** [PyTorch](https://pytorch.org/), [Triton](https://github.com/triton-lang/triton), [flash-linear-attention](https://github.com/fla-org/flash-linear-attention), [Hugging Face Transformers & Hub](https://github.com/huggingface/transformers), [Accelerate](https://github.com/huggingface/accelerate), and [uv](https://docs.astral.sh/uv/).
- **Methods & community:** [LoomFormer](https://github.com/Caiyun-AI/LoomFormer), [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent), [NextTransformer-V](https://github.com/Enderfga/NextTransformer-V), and the authors and contributors of every architecture in the zoo.

Released under the [MIT License](../../LICENSE) · See [third-party notices](../../THIRD_PARTY_NOTICES.md).

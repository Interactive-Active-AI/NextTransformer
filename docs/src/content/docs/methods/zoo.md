---
title: Model zoo
description: Every method in NextTransformer, by family.
---

NextTransformer has 61 model cards in seven families. Every method runs in the same shell and is calibrated to
the same training compute. Open a method in the [observatory](https://interactive-active-ai.github.io/NextTransformer/#atlas) for its architecture diagram, curves and
model card; "registered" methods have a card and a configuration but no published run, and "arena only" results are
shown in the [arena](https://interactive-active-ai.github.io/NextTransformer/#arena), not on the leaderboard.

| Family | Method | Paper | Result |
|---|---|---|---|
| Baseline | Dense Baseline (`dense_full`) | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | published |
| Looped | UT-ACT (`ut_act`) | [Universal Transformers](https://arxiv.org/abs/1807.03819) | published |
| Looped | Fixed Recursive (`fixed_recursive`) | Fixed Recursive · shared-core control baseline | published |
| Looped | Huginn (`huginn`) | [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171) | published |
| Looped | Ouro (`ouro`) | [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/abs/2510.25741) | published |
| Looped | DeepLoop (`deeploop`) | [DeepLoop · v2](https://arxiv.org/abs/2607.13491v2) | published |
| Looped | Parcae (`parcae`) | [Parcae: Scaling Laws For Stable Looped Language Models](https://arxiv.org/abs/2604.12946) | published |
| Looped | MoR (`mor`) | [Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation](https://arxiv.org/abs/2507.10524) | published |
| Looped | LoopFormer (`loopformer`) | [LoopFormer: Elastic-Depth Looped Transformers for Latent Reasoning via Shortcut Modulation](https://arxiv.org/abs/2602.11451) | published |
| Looped | Circle Loop (`circle`) | Circle Loop · method specification | published |
| Looped | Hyperloop (`hyperloop`) | [Hyperloop Transformers](https://arxiv.org/abs/2604.21254) | published |
| Looped | Hyperloop-CLB (`hyperloop_clean_clb`) | [ButterflyRes: Orthogonal Multi-Stream Residual Working Memory via Closed-Loop Cayley Rotations](https://github.com/yanghu819/butterflyres) | published |
| Sparse | DSA (`dsa`) | [DeepSeek-V3.2-Exp · DeepSeek Sparse Attention](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/87e509a2e5a100d221c97df52c6e8be7835f0057/DeepSeek_V3_2.pdf) | published |
| Sparse | QSA (`qsa`) | [Qwen3.8-Next technical report · §2.1.2 QSA](https://arxiv.org/html/2608.30320v1#S2.SS1.SSS2) | published |
| Sparse | NSA (`nsa`) | [Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](https://arxiv.org/abs/2502.11089) | published |
| Sparse | SeerAttn-style (`seer`) | [SeerAttention: Learning Intrinsic Sparse Attention in Your LLMs](https://arxiv.org/abs/2410.13276) | published |
| Sparse | MoBA (`moba`) | [MoBA: Mixture of Block Attention for Long-Context LLMs](https://arxiv.org/abs/2502.13189) | published |
| Linear | DeltaNet (`deltanet`) | [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/abs/2406.06484) | published |
| Linear | GSA + QK-norm (`gsa_qknorm`) | [Gated Slot Attention for Efficient Linear-Time Sequence Modeling](https://arxiv.org/abs/2409.07146) | published |
| Linear | GLA (`gla`) | [Gated Linear Attention Transformers with Hardware-Efficient Training](https://arxiv.org/abs/2312.06635) | published |
| Linear | KDA (`kda`) | [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692) | published |
| Linear | RetNet (`retnet`) | [Retentive Network: A Successor to Transformer for Large Language Models](https://arxiv.org/abs/2307.08621) | published |
| Linear | ELU-Norm (`elu_qknorm`) | [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236) | published |
| Linear | GDN (`gdn`) | [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464) | published |
| Linear | Lightning (`lightning`) | [MiniMax-01: Scaling Foundation Models with Lightning Attention](https://arxiv.org/abs/2501.08313) | published |
| Linear | RWKV-7 (`rwkv7_adamw`) | [RWKV-7 "Goose" with Expressive Dynamic State Evolution](https://arxiv.org/abs/2503.14456) | published |
| Residual | Standard Residual (`residual_standard`) | [Identity Mappings in Deep Residual Networks](https://arxiv.org/abs/1603.05027) | published |
| Residual | AttnRes (`attnres`) | [Attention Residuals](https://arxiv.org/abs/2603.15031) | published |
| Residual | HC (`hc`) | [Hyper-Connections](https://arxiv.org/abs/2409.19606) | published |
| Residual | mHC (`mhc`) | [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880) | published |
| Residual | MSAR (`msar`) | [Multi-Stream Attention Residuals](https://arxiv.org/abs/2610.13630) | published |
| Residual | AttnRes-Canon (`attnres_full_canon_abcd`) | [Physics of Language Models: Part 4.1, Architecture Design and the Magic of Canon Layers](https://arxiv.org/abs/2512.17351) | published |
| Residual | SimpleHC (`simplehc`) | [On the Design of Hyper-Connections: Simplification, Stability, and Scalability](https://arxiv.org/abs/2611.05984) | published |
| Residual | N-gram AttnRes-Canon (`ngram_canon_attnres`) | [Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/abs/2601.07372) | arena only |
| Residual | ButterflyRes (`butterfly_res`) | [ButterflyRes: Orthogonal Multi-Stream Residual Working Memory](https://github.com/yanghu819/butterflyres) | published |
| Residual | Clean-CLB S=4 (`clean_clb_s4`) | [ButterflyRes: Orthogonal Multi-Stream Residual Working Memory via Closed-Loop Cayley Rotations](https://github.com/yanghu819/butterflyres) | published |
| Residual | Clean-CLB (`clean_clb`) | [Clean-CLB: Pure-Rational Closed-Loop Butterfly Residual Working Memory](https://github.com/yanghu819/butterflyres) | published |
| Residual | Temporal-CLB (`temporal_clb`) | [Temporal-CLB: Pure-Rational Closed-Loop Butterfly Residual Working Memory with Causal Canon A-D Mixing](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/methods/temporal_clb/__init__.py) | published |
| Residual | Loomformer (`loomformer_v2`) | [Rewirable Circuits in Transformers with Loom Attention](https://arxiv.org/abs/2611.30634) | published |
| Hybrid | GDN-CLB (`gdn_clean_clb`) | [ButterflyRes: Orthogonal Multi-Stream Residual Working Memory via Closed-Loop Cayley Rotations](https://github.com/yanghu819/butterflyres) | published |
| Hybrid | GDN–MHA 3:1 (`gdn_hybrid`) | [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464) | published |
| Hybrid | GDN–MHA 1:1 (`gdn_hybrid_swa`) | [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464) | published |
| Hybrid | GDN–SWA (`gdn_hybrid_swa512`) | [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464) | published |
| Hybrid | DeltaNet–MHA (`deltanet_hybrid`) | [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/abs/2406.06484) | published |
| Hybrid | KDA–MLA-NoPE (`kda_hybrid`) | [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692) | published |
| Hybrid | GDN–QSA (`qsa_hybrid`) | [Qwen3.8-Next technical report · §2.1.2 QSA](https://arxiv.org/html/2608.30320v1#S2.SS1.SSS2) | published |
| Hybrid | MoBA–MHA (`moba_hybrid`) | [MoBA: Mixture of Block Attention for Long-Context LLMs](https://arxiv.org/abs/2502.13189) | published |
| Others | SSSL (`sssl`) | [nanochat · GPT d24 implementation](https://github.com/karpathy/nanochat/tree/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd) | published |
| Others | MQA (`mqa`) | [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150) | published |
| Others | GQA (`gqa`) | [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) | published |
| Others | MLA-QK (`mla_qknorm`) | [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434) | published |
| Others | MLA-NoPE-QK (`mla_nope_qknorm`) | [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434) | published |
| Others | Gated Attn (elem) (`gated_attention`) | [Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free](https://arxiv.org/abs/2505.06708) | published |
| Others | Gated Attn (head) (`gated_attention_headwise`) | [Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free](https://arxiv.org/abs/2505.06708) | published |
| Others | XSA (`xsa`) | [Exclusive Self Attention](https://arxiv.org/abs/2603.09078v1) | published |
| Others | Inkling REL (`inkling_rel`) | [Inkling: content-dependent relative position logits](https://huggingface.co/thinkingmachines/Inkling) | published |
| Others | Static SConv (`sconv_out`) | [Introducing Inkling](https://thinkingmachines.ai/news/introducing-inkling/) | published |
| Others | Dynamic-KV SConv (`sconv_dynamic_out`) | [Inkling 2 Small](https://thinkingmachines.ai/news/inkling-2-small/) | published |
| Others | Gated AttnRes-Canon (`canon_depth_lab`) | [Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free](https://arxiv.org/abs/2505.06708) | arena only |
| Others | Hydra (`hydra`) | [Over-Tokenized Transformer: Vocabulary is Generally Worth Scaling](https://arxiv.org/abs/2501.16975) | arena only |
| Others | Canon A–D (`canon_abcd`) | [Physics of Language Models: Part 4.1, Architecture Design and the Magic of Canon Layers](https://arxiv.org/abs/2512.17351) | published |

See the [configuration reference](../configurations/) for training configurations. Add your own as a [plugin](../../guides/plugins/).

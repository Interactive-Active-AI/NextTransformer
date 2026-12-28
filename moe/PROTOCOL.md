# MoE track protocol (`nextt-moe-v1`)

The MoE track asks the NextTransformer question for sparse models: **when the training budget is fixed, how should
a Mixture-of-Experts language model spend its computation?**

Every method trains on the same tokens, in the same order, at the same theoretical training FLOPs per token as the
track's reference baseline. Every method is scored with the same throughput harness and the same MoE-CORE suite.

This page is normative. The shared controls and May tracks are in [`spec.py`](spec.py). The long budgets are in [`budgets.py`](budgets.py). Every configuration, run and record
carries the protocol and track fingerprints.

## Lifecycle

```text
 implement          calibrate              admit                 train                   evaluate               audit + export
 a plugin under ─▶  FLOPs/token within ─▶  config + cost   ─▶   all updates, seed 42 ─▶ val BPB every 500,  ─▶  ledger within 2%,
 moe/methods/       1% of the anchor       record match         --formal                MoE-CORE x 4 + final   record + throughput
                                           the source                                                          → pull request
```

This is the dense protocol's lifecycle. Only the shapes, budgets, recipe, data and evaluation differ.

## Two tracks, reproducing Marin

Both tracks are Marin's "May Recipe" compute-optimal Grug MoE cells: architecture, optimizer, schedule, balancing,
context, batch and number of updates. Sources:
- [Marin README](https://github.com/marin-community/marin/blob/cd0e932c780e0171c5612658faa0f180a851569e/experiments/grug/moe/README.md)
- [issue #6074](https://github.com/marin-community/marin/issues/6074)
- the launch commit `d259a97068`, which started `moe_may_compute_opt_d{768,1024}_ep1`

| | **d768** | **d1024** |
|---|---|---|
| Marin cell | `moe_may_compute_opt_d768_ep1` | `moe_may_compute_opt_d1024_ep1` |
| Width / layers | 768 / 8 | 1024 / 11 |
| Attention | 6 query heads, 1 KV head, head dim 128 | 8 query heads, 2 KV heads, head dim 128 |
| Long (full-attention) layers | 3, 7 | 3, 7, 10 |
| Routed experts | 256 SwiGLU, width 384, top 4 | 256 SwiGLU, width 512, top 4 |
| Shared expert | 1 SwiGLU, width 768 | 1 SwiGLU, width 1024 |
| Parameters, total | 1,996,408,320 | 4,707,434,496 |
| Parameters, active per token | 212,780,544 | 347,455,488 |
| Active, excluding embedding and head | 58,639,872 (Marin: 58,641,920 incl. router bias) | 141,934,592 (Marin: 141,937,408) |
| Context | 4,096 tokens | 4,096 tokens |
| Rows × tokens per update | 64 × 4,096 = 262,144 | 128 × 4,096 = 524,288 |
| Updates (warmup) | 16,875 (168) | 16,080 (160) |
| **Training tokens** | **4,423,680,000** | **8,430,551,040** |
| **Training FLOPs per token** (the anchor) | **936,884,736** | **1,694,558,208** |
| Training FLOPs | 4.1445 × 10¹⁸ | 1.4286 × 10¹⁹ |
| Same budget in Marin's formula | 2.797 × 10¹⁸ (Marin: 2.81 × 10¹⁸) | 1.152 × 10¹⁹ (Marin: 1.16 × 10¹⁹) |
| Peak LR: MuonH / Adam | 0.008373 / 0.001932 | 0.008791 / 0.002029 |
| Adam β₂ / ε | 0.998001 / 1.26e-15 | 0.996006 / 1.23e-15 |
| QB groups per update | 16 × 4 rows | 16 × 8 rows |
| MoE-CORE events | 4,000 / 8,000 / 12,000 / 16,875 | 4,000 / 8,000 / 12,000 / 16,080 |
| Validation events | 35 (0, every 500, 16,875) | 34 (0, every 500, 16,080) |

Marin's budget formula covers the attention, router and expert matrices plus non-causal attention. It leaves out the
head, the GatedNorms and the gates. With that formula the two shapes land within 0.7% of Marin's published budgets.
This protocol counts every matmul and the exact attention edges, so its anchor is larger.

## 240 TPP comparison

NextTransformer also defines a longer budget for each May backbone. TPP here is the number of input tokens per
**active baseline parameter excluding both the token embedding and the output head**. Each method at a given
width uses the same reference parameter count and the same prefix of the training stream.

| Quantity | `d768-240tpp` | `d1024-240tpp` |
|---|---:|---:|
| Active baseline parameters for TPP | 58,639,872 | 141,934,592 |
| Rows × sequence length | 64 × 4,096 | 128 × 4,096 |
| Input tokens per update | 262,144 | 524,288 |
| Updates / warmup steps | 53,686 / 536 | 64,973 / 649 |
| **Training input tokens** | **14,073,462,784** | **34,064,564,224** |
| Peak LR, MuonH and AdamH / Adam | 0.005300844 / 0.001223272 | 0.005063817 / 0.001168573 |
| MoE-CORE steps | 12,726 / 25,451 / 38,177 / 53,686 | 16,162 / 32,325 / 48,487 / 64,973 |
| Eight-device layout, micro-batch × accumulation per device | 8 × 1 | 8 × 2 |
| Admitted methods | baseline, HC, mHC, SimpleHC, iHC, MoRE | baseline, HC, mHC, SimpleHC, iHC, MoRE |

Round `240 × active baseline parameters / tokens per update` to the nearest whole update, with halves rounded up.
The d1024 target is exactly 64,972.5 updates. CORE events retain their fractions of the original track and
validation runs at step zero, every 500 updates and the final step. The schedule derives peak rates, warmup
and Adam epsilon from the new budget. Both tracks use the shared data order, seed, quantile-balancing groups
and FLOPs admission windows of this protocol.

For d1024 on eight 80 GiB GPUs, a custom training loop can recompute attention and expert activations
during backward. Keep the router outside recomputation so its statistics update once per micro-batch.
Record this setting when comparing throughput.

NextTransformer defines these budgets on the May backbones. Marin's MuonH learning-rate sweep lists
240 TPP at widths 768 and 1024, with global batches of 64 and 128 rows respectively.
[Marin issue #5951](https://github.com/marin-community/marin/issues/5951)

The Marin reference measurements above belong to the original cells. In `moe.compute report`, divide `total_tokens` by `parameters.active_non_embedding`
to recover this TPP convention. The separate `tokens_per_active_parameter` field includes the embedding and head.

## Reference baseline: Marin's Grug MoE (`method = "baseline"`)

[`model.py`](model.py) is a line-by-line port of Marin's run-time code.

**Model structure**
```text
h = embed_gated(embed_norm(E[tok]))
block:  x += Attn(attn_gated(attn_norm(x)));  x += MoE(m) + Shared(m),  m = mlp_gated(mlp_norm(x))
logits = final_gated(final_norm(x)) @ head        (untied embedding and head)
```

**Norms and gates**
- **RMSNorm:** fp32 statistics, eps 1e-5, learned gain.
- **GatedNorm:** `y = x · sigmoid(silu(x W_down) W_up)`, rank 128.

**Attention**
- GQA without biases.
- **PKO** on long layers: the rope-free half of each key comes from the previous token of the same document, and is zero at document starts.
- QK RMS norm without weights, eps 1e-6.
- **Half-RoPE** on the first 64 of the 128 dims, θ = 10,000.
- q × 1.3, softmax scale 1/√128.
- Mask: causal and same-document. Short layers add a 2,048-key window; long layers are every fourth layer plus the last.
- **XSA:** subtract the output's component along the token's own value.
- Head-wise gate `2·sigmoid(a G)`, with G initialized to zero.

**MoE**
- 256 routed SwiGLU experts (top 4) plus one always-on SwiGLU shared expert of width d.
- Dropless.

**Router (QB)**
- bf16 logits, top-4 on logits plus a balancing bias.
- Combine weights are sigmoid(logits), renormalized to sum to 2.5.
- The bias is set by Marin's quantile balancing:
  - Each group of rows (one Marin device's share of the batch; 16 groups per update) records, per expert, the q-th largest `logit − α`. Here α is the token's 5th-largest biased logit and q = tokens·4/256.
  - After the update, `bias = −β̄ + mean(β̄)`.
- No auxiliary loss, no z-loss.

**Initialization**
- Every matrix: truncated normal (±3σ) with σ = 0.5/√d. This includes the embedding, head, router, GatedNorms and experts.
- Head-wise gates: zero. Norm gains: one.

**Optimizer** ([`optim.py`](optim.py), Marin's MuonH):

| Group | Parameters | Update |
|---|---|---|
| MuonH | All other matrices, including the GatedNorms and each expert separately | Nesterov momentum 0.95, five quintic Newton–Schulz steps per matrix, then the Frobenius-hyperball update `W ← (W − lr·U·‖W‖/‖U‖)·‖W‖/‖W'‖`, which keeps every matrix at its initial norm |
| AdamH | The head | The same hyperball update applied to the Adam step |
| Adam | Embedding, routers, head-wise gates, gains | Standard Adam (β₁ 0.9062, β₂ and ε per track) |

- **Learning rates:** `adam_lr = 0.06602 · T^-0.395 · d^-0.150 · √B` and `muonh_lr = 13/3 · adam_lr`, where T is the training tokens, d the width and B the tokens per update.
- **Schedule:** linear warmup from zero over `int(1%)` of the updates, then linear decay to zero.
- No weight decay, no gradient clipping.

**The only intended differences from Marin's runs:**
- **Tokenizer:** dolma2, vocabulary 100,278 padded to 100,352. Marin used Llama 3 (128,256).
- **Data:** Dolma 3 HQ instead of Nemotron-CC.
- **Document boundaries:** a document begins at its `<|endoftext|>` separator. Marin uses BOS/EOS.

**Implementation detail:** training on CUDA uses compiled FlexAttention and `torch._grouped_mm`. Evaluation uses
SDPA with an explicit mask, because evaluation prompts vary in length and would otherwise recompile the kernel per
length. The CPU path computes the same function; the CPU tests and a GPU equivalence check verify this.

## What is controlled

| Control | Value |
|---|---|
| Data | [`xjxyys/dolma3_hq_300B_shuffled_clean`](https://huggingface.co/datasets/xjxyys/dolma3_hq_300B_shuffled_clean) at revision `128a6856…`. Training reads shards 00000, 00001, … in order. Shard 00255 is the development split. The six `validation/*.parquet` files are reserved |
| Tokenizer | `allenai/dolma2-tokenizer`, revision `5292e5d6…`, `tokenizer.json` SHA-256 pinned. Reproduced id for id with tiktoken |
| Packing | Every document is prefixed with `<|endoftext|>`, and documents are concatenated in file order. Row k is tokens [4096k, 4096k + 4097). Attention is masked to the document |
| Data order | Update u reads rows [uR, (u+1)R). Ranks take contiguous slices, and micro-batches must hold whole QB groups. Any world size that divides R gives the same update |
| Budget | The track's tokens, including warmup |
| Randomness | Seed 42 |
| Compute | Training FLOPs per token within **1%** of the track anchor at admission, and within **2%** cumulatively |
| Recipe | Marin's MuonH / AdamH / Adam groups, learning rates, β, ε and schedule (above). Methods cannot change them |
| Precision | bf16 parameters and compute, with fp32 master weights and gradient reduction (FSDP2) |
| Evaluation | Validation BPB at step 0, every 500 updates and the last update. MoE-CORE at the four evaluation steps and at the end |

Parameters, memory and throughput are **outcomes**.

## Compute accounting

Training FLOPs per input token = **measured matmul FLOPs** + **attention edges charged by rule**.

- **Matmul FLOPs are measured.** Each block, the embedding/final GatedNorms and the head run one forward and backward
  pass at full size on CPU under `FlopCounterMode`, one block at a time. Dropless routing makes the matmul cost
  independent of which experts are chosen. For the baseline the measurement equals the closed form exactly.
- **Softmax attention is charged by rule.** It goes through `moe.model.attention`, which is charged
  3 × 4 × heads × head_dim × (causal or windowed key edges per query) at the 4,096-token context. The document mask is
  not credited.
- **Optimizer arithmetic is not charged.** This follows Marin's budget, and every method shares the same optimizer.

### Calibration

Choose the architectural adjustment you expect will best preserve your method's performance at the track's compute
budget. For example, a method that relies on routed expert capacity can keep the routed width and adjust the shared
expert width. Other options include adjusting the routed expert width, depth, a method-specific dimension such as
an attention projection rank, or several dimensions together. Training FLOPs per input token must be within 1% of
the track anchor at admission, and cumulative training FLOPs must be within 2% of the track budget at the end of the run.

The standard calibrator can vary one dimension automatically. In the plugin's `method.json`, set `calibrate` to
`expert_width`, `shared_expert_width` or `layers`. Use `none` to measure a configuration whose dimensions you have
already chosen. If you omit `calibrate`, the tool uses `expert_width`.

Run `python -m moe.compute calibrate --method <name> --track <track>` to write the cost record to
`moe/evidence/costs/<track>/<name>.json`. The record fingerprints `moe/{model,optim,plugins,compute,spec}.py` and
the method's files. The command saves admitted configurations to `moe/configs/<track>/<name>.json`.

When a shared ledger change reproduces a published configuration's costs, the configuration points to a new proof
under `moe/evidence/costs/<track>/reaudits/`. Its `reaudit_of` field links to the original measurement. The run audit
checks that both proofs agree on all cost and model fields.

## Throughput standard

`python -m moe.throughput` runs the trainer's own update on the real training rows:
- 10 warm-up updates, then 30 timed updates, dropping the fastest and slowest 10%.
- The method and the baseline run back to back on the same node.
- It reports seconds per update, tokens/s, tokens/s per device, MFU (against 989.4 TFLOP/s dense bf16 per device) and peak memory.

The published comparison is the **relative throughput**: the method's tokens/s divided by the baseline's, measured
on the same node in the same invocation.

Measured baseline (8 devices of 141 GiB, torch 2.9.1+cu128; full numbers in [`references.json`](references.json)):

| | d768 | d1024 |
|---|---|---|
| Micro-batch | 8 (1 gradient accumulation step) | 8 (2 steps) |
| Tokens/s (per device) | 686,005 (85,751) | 536,017 (67,002) |
| MFU | 8.1% | 11.5% |
| Wall clock for the full budget | 1.8 h (14.3 device-hours) | 4.4 h (35.0 device-hours) |

A micro-batch of 16 does not fit d1024 on 141 GiB devices.

## Evaluation: MoE-CORE

**MoE-CORE** is a two-tier precision-weighted benchmark over four capability clusters — **STEM**, **Knowledge**,
**General** and **Long-context** — using centered accuracy scores `centered = (score − chance)/(1 − chance)` in `[0, 1]`
(generative and open-ended tasks have `chance = 0`). Within each cluster `d`, task weights are proportional to inverse
standard error `u_{d,t} ∝ SE_t^{-1}`, where `SE_t = 0.5 / (sqrt(N_{eff,t}) · (1 − c_t))`.

### Final MoE-CORE (11 tasks)

Final rankings use **11 high-SNR tasks** evaluated on the final checkpoint, aggregated across clusters with domain
priors `α = (0.25, 0.35, 0.30, 0.10)` dampened by cluster precision `W_d ∝ α_d · SE_d^{-1/2}` (`SE_d = sqrt(sum_t (u_{d,t} SE_t)^2)`),
yielding effective cluster weights **STEM 21.1%**, **Knowledge 42.7%**, **General 31.1%** and **Long-context 5.1%**:

| Cluster (prior → effective) | Entry (`N_eff`, `chance`) | Source and format | Scoring |
|---|---|---|---|
| **STEM (25% → 21.1%)** | `mmlu_stem_cf` (3,018, 0.25) | DCLM `mmlu_expand` over the 18 Hendrycks STEM subjects, 5-shot within-subject cloze formulation | Per-UTF8-byte option cross-entropy |
| | `arc_easy` (2,376, 0.25), `arc_challenge` (1,172, 0.25) | Pinned DCLM bundle, 10-shot cloze multiple choice | Per-UTF8-byte option cross-entropy |
| | `sciq` (1,000, 0.25) | `allenai/sciq` test split (pinned revision and SHA-256), 0-shot 4-way cloze multiple choice | Per-UTF8-byte option cross-entropy |
| **Knowledge (35% → 42.7%)** | `triviaqa` (11,313, 0) | Pinned DCLM `triviaqa`, 3-shot | Greedy generation (≤ 16 tokens until newline); max SQuAD-normalized exact match over `answer` and all `aliases` |
| | `mmlu_nonstem_cf` (11,024, 0.25) | DCLM `mmlu_expand` over the 39 non-STEM subjects, 5-shot within-subject cloze formulation | Per-UTF8-byte option cross-entropy |
| | `jeopardy` (2,117, 0) | Pinned DCLM `jeopardy_all`, 10-shot | Greedy generation (≤ 16 tokens until newline); SQuAD-normalized exact match |
| **General (30% → 31.1%)** | `hellaswag` (10,042, 0.25), `piqa` (1,838, 0.50) | Pinned DCLM bundle, 10-shot cloze multiple choice | Per-UTF8-byte option cross-entropy |
| | `lambada_openai` (5,153, 0) | Pinned DCLM `lambada_openai`, 0-shot | Exact greedy token match over the target continuation |
| **Long-context (10% → 5.1%)** | `swde` (555, 0; 1,111 rows) | Based / JRT `swde` (~1.7K tokens) | Greedy generation until newline (≤ 48 tokens); case-insensitive value containment |

### Scheduled intermediate MoE-CORE (6 tasks)

At the track's four scheduled `core_steps`, training evaluates a fast 6-task subset (`Mid ⊂ Final`) spanning all four
clusters — **STEM** (`arc_easy`), **Knowledge** (`triviaqa`), **General** (`hellaswag`, `lambada_openai`, `piqa`) and
**Long-context** (`swde`) — weighted directly by inverse standard error `w_t ∝ SE_t^{-1}` across the six tasks.

- **Diagnostic probes (unscored):** synthetic needle retrieval RULER `niah_multikey_2` at 4,096 tokens
  (`ruler_mk_niah_4k`) and RULER S-NIAH-1 at 8,192 tokens (`ruler_niah_8k`), 100-document macro token-F1 on Based `fda`
  (`fda_doc_f1`), and 0-shot `winogrande` are reported under `probes` and excluded from the composite score so synthetic
  copy-head variance and unformatted PDF OCR continuation length bias do not distort broad language-modeling rankings.
- **Scoring invariants:** model logits are sliced to the active vocabulary (`100,278` tokens); prompts exceeding 4,096
  tokens drop earliest few-shot examples first while preserving the leading `<|endoftext|>` token; periodic validation
  BPB scores 128 uniformly strided rows per validation source, and final validation scores every complete row.

New results on both `d768-240tpp` and `d1024-240tpp` must use `uniform128-mid6-v2` throughout training.
Use the shared evaluator for all six tasks and derive the last Mid CORE from the corresponding final task scores.
The trainer logs the sampled row indices. The audit verifies them against each full source, checks the six terminal
scores and binds the exported curves to the passing audit. Only the exact pre-tag records in
[`curve_history.json`](evaluation/curve_history.json) are exempt. The Results panel identifies the legacy subset,
which used the first 128 rows per source and reweighted older task scores.

## Capacity conservation and pre-training gate

To prevent MoE submissions from inflating off-FLOPs capacity with value embeddings, giant lookup tables, or
unbounded inactive experts, MoE admission enforces the additive policy **`moe-conservation-v1`** (machine-readable
constants in `moe/policy.py`):

| Guardrail | Limit (`moe-conservation-v1`, relaxed tier) | Purpose |
|---|---|---|
| Value embeddings & extra lookup tables | **Strictly banned** (only backbone `embed.weight` allowed) | Enforced via both static `nn.Embedding`/`nn.EmbeddingBag` scan and dynamic FakeTensor storage-provenance tracking |
| Static non-parameter buffers | `<= 64 MiB` | Prevents smuggling lookup tables through `register_buffer` |
| Total parameter expansion | `<= 1.50×` track baseline (`<= 2.99B` on `d768`, `<= 7.06B` on `d1024`) | Allows modest architectural exploration while blocking unbounded sparse-expert inflation |
| Persistent training state expansion | `<= 1.60×` track baseline | Bounds mixed-precision weights, gradients, FP32 masters, and MuonH/AdamH/Adam optimizer state |
| Step-0 control-flow parity | `<= 2%` divergence (real vs. zero input) | Lockstep FSDP2-safe check before step 0 on `--formal` (exempts `dynamic_cost` methods) |

Before launching a formal run, verify any MoE configuration on CPU in ~1–4 seconds:

```bash
python -m nexttransformer.checks.preflight --config moe/configs/<track>/<method>.json --control-flow
```

## Formal and research modes

`python -m moe.train` runs in research mode by default. Research runs are never published.

`--formal` requires all of the following:
- an admitted configuration whose cost record matches the current source files and PyTorch version (2.9.1) and passes `moe-conservation-v1`;
- step-0 real-vs-zero control-flow parity (`<= 2%`) on non-`dynamic_cost` methods;
- a complete, verified data manifest;
- the full schedule and full evaluations;
- formal mode in every resumed segment.

The audit (`python -m moe.audit`) checks every event, the ledger and the throughput measurement before `--export`
writes the record.

## Versioning

Changing any value above creates a new protocol version, and records of different versions are never ranked
together. Larger budgets or sizes are added as new tracks; existing tracks never change.

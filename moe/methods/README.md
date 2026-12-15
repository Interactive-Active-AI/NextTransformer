# MoE method plugins

Each contributed MoE method is one directory here, `moe/methods/<name>/`, with a `method.json` declaration
and a Python package that implements its hooks (`router`, `ffn`, `mixer`, `block`, `model`, `init`, `check`).
The registry discovers it; a plugin never edits `moe/model.py`, the trainer, the data stream, the ledger or the
evaluation, so it cannot change another method.

The hook contract is in [`moe/plugins.py`](../plugins.py) and the end-to-end submission flow (calibrate,
train `--formal`, evaluate, audit, export, pull request) is in [`moe/README.md`](../README.md#submitting-a-method).
Test plugins in [`tests/moe_plugins/`](../../tests/moe_plugins) show a router and a whole-FFN replacement.

## 240 TPP residual comparison (`d768-240tpp` and `d1024-240tpp`)

The [d768-240tpp](../configs/d768-240tpp/) and [d1024-240tpp](../configs/d1024-240tpp/) configurations share the
same attention, experts and routing within each track. The five plugins each carry four residual streams, and
each plugin's declaration links to the paper and fixes its options.

| Method | Residual computation | `d768-240tpp` FLOPs/tok vs baseline | `d1024-240tpp` FLOPs/tok vs baseline |
|---|---|---:|---:|
| [baseline](../model.py) | The reference model adds every attention and FFN output to one residual stream. | 0.0000% | 0.0000% |
| [HC](hc/) | Dynamic read, residual mixing and write weights for each attention and FFN sublayer. | +0.3463% | +0.3510% |
| [mHC](mhc/) | Constrained mixing with 20 Sinkhorn iterations per sublayer. | +0.9129% | +0.9253% |
| [SimpleHC](simplehc/) | One group's read and write gates are computed at block entry for its two sublayers. | +0.3148% | +0.3191% |
| [iHC](ihc/) | Each sublayer reads and writes four streams with scalar gates and identity residual transport. A learned read merges the final streams. | +0.2931% | +0.2944% |
| [MoRE](more/) | Channel-grouped multi-stream read and write gates (`G=64, r=8` on `d768-240tpp`; `G=16, r=8` on `d1024-240tpp`) with centered static group biases and a low-rank dynamic offset on top of iHC. | +0.8558% | +0.8247% |

The [d768-240tpp](../evidence/costs/d768-240tpp/) and [d1024-240tpp](../evidence/costs/d1024-240tpp/) cost
records contain each measured configuration and its source hash.

## 240 TPP looped and recursive MoE comparison (`d768-240tpp`)

These three plugins test depth-wise weight sharing and per-token selective recursion against the eight-layer
`d768-240tpp` baseline under the same 240 TPP budget.

| Method | Depth recurrence / sharing | `d768-240tpp` expert width | `d768-240tpp` FLOPs/tok vs baseline |
|---|---|---:|---:|
| [Sparse Layers](looped_moe/) | Four distinct MoE blocks looped twice (`L=4`, `T=2`) for 8 logical layers. | 384 | +0.0000% |
| [LoopMoE](loopmoe_full/) | Sandwich topology (2 outer + 2x2-layer looped MLA/MoE core + 2 outer) with pass-conditioned AdaLN modulation. | 384 | -0.3030% |
| [MoR](mor/) | Sandwich topology with per-token sigmoid depth gates selecting 3/3, 2/3, and 1/3 tokens across 3 core recursions. | 416 | +0.6734% |

## 240 TPP hybrid linear/SSM comparison (`d768-240tpp`)

These four plugins replace the six windowed short-attention layers (layers 1-3 and 5-7) with recurrent linear/SSM
mixers while preserving full softmax attention on layers 4 and 8 and keeping the baseline router, MoE FFN, and
single residual stream. All four keep routed experts at width 384 and calibrate the shared expert to the same
training budget. The [shared-width runs](../experiments/shared-width-20261212/) represent these methods on the
[leaderboard](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp).
The [earlier routed-width runs](../experiments/routed-width-pr117/) remain available for comparison.

| Method | Short-layer sequence mixer | Shared expert width | FLOPs/tok vs baseline |
|---|---|---:|---:|
| [GDN](gated_deltanet/) | Gated DeltaNet uses head-wise decay with a shared scalar erase/write gate (rank-1 delta rule). | 1024 | -0.3261% |
| [GDN-2](gdn2/) | Key-channel decay with decoupled key-channel erase and value-channel write gates. | 576 | -0.3615% |
| [KDA+](kda_plus/) | Channel-wise Kimi Delta Attention with decoupled erase/write gates and shared short conv. | 576 | +0.0162% |
| [Mamba-3](mamba3_siso/) | Single-input, single-output (SISO) exponential-decay SSM with trapezoidal discretization, complex RoPE state transitions and BC bias. | 512 | -0.2789% |

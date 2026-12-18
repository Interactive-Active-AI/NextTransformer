# Parcae — spectral-constrained diagonal injection (`parcae`)

An implementation of the looping mechanism of **Parcae: Scaling Laws For Stable Looped Language
Models** (Prairie, Novack, Berg-Kirkpatrick, Fu, [arXiv 2604.12946](https://arxiv.org/abs/2604.12946)),
adapted onto the shared reference shell. It is a *common-backbone study of one mechanism*, not a
reproduction of the official model, dataset, recipe or results. See the
[source notes](../../../docs/src/content/docs/methods/sources.md) for the retained mechanism and every
local adaptation.

## Mechanism

A prelude stack runs once on the embedding; its (optionally normed) output `e` is injected into a
recurrent state `h` at every loop through a **diagonal injection**, a shared core stack recurs `loops`
times, a readout projection `C` maps the final state back to the residual width, and a coda stack runs
once. The injection is the discretization of a negative-diagonal linear system (paper Eq. 3):

```
A     = -exp(A_log)                    negative diagonal => eigenvalues < 0
dt    = softplus(dt_bias)              positive step size
decay = exp(-dt * exp(A_log))          ZOH bar-A; rho(bar-A) < 1 by construction
h'    = decay * h + dt * (e @ B.T)     Euler bar-B = dt * B
```

`decay` is a product of exponentials of negative reals, so it lies in `(0, 1)` per channel for **any**
parameter values: the recurrent map is contractive without a spectral penalty or projection. The core
blocks are ordinary pre-norm residual transformers (the paper's `R̄(h, e)`); the contraction comes
solely from the injection.

Initialization follows the official code: `A_log = 0` (A = 1), `B` identity, `C` orthogonal with gain
`sqrt(2/5)`, and `dt_bias` set so the initial decay equals `decay_init` (default `sqrt(1/5) ≈ 0.4472`,
the official "scaled" `ssm_decay`). The state `h0` is a row-keyed truncated normal with std
`sqrt(2/(5d))` (the paper's "like-init"), drawn with `torch.randn` and `clamp(-3σ, 3σ)` as an
approximation of the official `trunc_normal_` resampling (clamping piles tail mass at the boundary
instead of resampling); the distributional difference is negligible and has no correctness impact.

## Truncated backpropagation and the fixed execution grid

With mean recurrence `loops` (μ_rec) and `backprop_loops` (μ_bwd, default `ceil(μ_rec/2)`), each
sequence draws `T_i ~ clamp(Poisson(μ_rec), 1, μ_rec)`; `k_i = min(T_i, μ_bwd)` loops carry gradient and
`n_i = T_i − k_i` run under `no_grad` (depth sampler: paper Algorithm 4 / Table 18; truncated
backpropagation: Algorithms 2/4). Per-sequence depth is the paper's loss-spike remedy. The upper clamp
at `μ_rec` truncates the Poisson upper tail — the official sampler clamps only at 1 and is unbounded
above — lowering the mean effective depth to ≈2.38 versus ≈3.05 for the official sampler at `μ_rec = 3`.

The cost ledger audits a single fake step and cannot infer a data-dependent loop count, so the trunk
always executes exactly `(μ_rec − μ_bwd)` no-grad iterations followed by `μ_bwd` with-grad iterations —
the upper bounds of `n_i` and `k_i` when `T_i ≤ μ_rec`. Each row is gated by `torch.where(step < n_i, …)`
/ `torch.where(step < k_i, …)`, so a row only updates for its own `T_i` effective loops; the per-row
function is identical to the official per-sequence sampler. Inactive rows still execute (and are
charged) but are masked out, giving constant, exactly auditable per-step compute. The official code
instead runs `max(n_i)`/`max(k_i)` iterations, saving the masked tail; that saving is data-dependent and
cannot be certified under the protocol, so this plugin charges the full grid honestly.

Per-row depths are drawn with a row-keyed Python RNG (Knuth Poisson), identical in distribution to
`torch.poisson` but kept out of the counted graph; `h0` uses a row-keyed `torch.randn` (the Huginn
precedent). Both are keyed by `routing_seed + global row`, so resume and microbatch splitting are
unchanged.

## Optimizer routing (no shared file edited)

The official recipe trains `A`, `dt`, `B`, `C` with AdamW and no weight decay. The shell's
`training/optimizer.py` already owns a sanctioned auxiliary AdamW namespace (the `rwkv7_adamw` /
`gated_attention` precedent): 1D parameters fall to the non-matrix AdamW rule, and any parameter whose
name contains `.gate_up.` / `.gate_down.` / `.dt_bias` joins the auxiliary AdamW group (`adamw_lr`,
betas `(0.9, 0.95)`, zero decay). The plugin names its parameters into that namespace:

| Parameter | Module name | Optimizer |
|---|---|---|
| `B` (input up-projection `e → state`) | `transformer.adapter.gate_up` | auxiliary AdamW |
| `C` (readout down-projection `state → output`) | `transformer.readout.gate_down` | auxiliary AdamW |
| `dt_bias` | `transformer.adapter.dt_bias` | auxiliary AdamW (`.dt_bias`) |
| `A_log` | `transformer.adapter.A_log` (1D) | non-matrix AdamW |
| `c_q/c_k/c_v/c_proj`, `mlp.c_fc/c_proj`, embeddings, `lm_head`, smear | unchanged | repo default |

The native learned residual/x0 scalars are **frozen to identity** (`resid_lambdas = 1`,
`x0_lambdas = 0`) so the loop trunk is plain pre-norm residual; leaving them at their `>1` init would
multiply the state each block and break the by-construction `rho < 1` guarantee (the DeepLoop precedent
of disabling native mixing). `backout_lambda` is frozen and unused (Parcae has no backout).

## Options

| Option | Default | Meaning |
|---|---|---|
| `loops` | 3 | mean recurrence μ_rec (total core iterations) |
| `backprop_loops` | 2 | μ_bwd, loops carrying gradient (`1 ≤ μ_bwd ≤ loops`) |
| `begin_layers` | 6 | prelude depth |
| `end_layers` | 6 | coda depth |
| `decay_init` | 0.4472 | initial per-channel decay (`sqrt(1/5)`) |
| `prelude_norm` | true | RMSNorm on the injected `e` |
| `sampling` | `poisson-truncated-full` | per-sequence depth; `fixed` runs `T = loops` for every row |

`layer_multiple = 4` keeps the physical core depth (`layers − begin − end`) a multiple of the SSSL
window period so a physical core layer sees the same window type on every loop; `check()` warns
otherwise (debug layouts excepted).

## Status

**Published formal run** (seed 42, 49.152B tokens, 46,875 updates, one segment, 189 validations and six
full CORE-22 events, no restarts): final independent BPB 0.681032 (train) / 0.679147 (validation),
final CORE 0.311908 (31.19 ×100). Calibrated to 16 layers / FFN 7168 / 1,011,355,834 params /
4.632755 GFLOPs per token (−0.85% vs the SSSL anchor); `admit_config` passes with no findings, the
fingerprint matches, and the full CPU suite passes. The admitted cost audit runs under the CPU torch
build (2.9.1); a verification-only re-audit under the formal CUDA build (2.9.1+cu128) reproduced
bit-identical FLOPs per token, parameter count and model hash (local commit `322bc974`).

Honest result: the run does **not** beat the strongest published comparators. Final CORE (0.311908) and periodic
validation BPB (0.681856) are below the Dense Baseline `dense_full` (0.330952 / 0.667172), Fixed Recursive
(0.324469 / 0.678398), Hyperloop (0.321385 / 0.676524) and LoopFormer-Fixed2 (0.3203, historical native track), and
above six published looped methods on both metrics: UT-ACT (0.3007 / 0.6894), MoR (0.3037 / 0.6838), Circle Loop
(0.2897 / 0.6912), Ouro (0.2770 / 0.7075), Huginn (0.2726 / 0.7036) and DeepLoop (0.2545 / 0.7172). MoR, Circle Loop
and LoopFormer-Fixed2 are historical native-track runs; the other comparators share the reference protocol. The
contribution is a by-construction contractive looping mechanism that trains stably (run-wide max gradient norm 7.124
at warmup update 20, none above 10 afterwards; no NaN, OOM or NCCL faults), not a score improvement over the strongest
comparators. See the
[run notes](../../../docs/src/content/docs/results/runs/parcae.md) for the comparison table, stability
audit and caveats.
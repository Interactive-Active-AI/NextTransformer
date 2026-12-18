# RWKV-7 "Goose" — official-style AdamW auxiliary recipe (`rwkv7_adamw`)

A re-admission variant of the [`rwkv7`](../rwkv7/) plugin. The WKV7 time mixing and ReLU² channel
mixing are **identical** to `rwkv7` (same equations, same chunked DPLR recurrence, same FLA fused
kernel, same initialization); a test maps weights between the two plugins and checks the forward is
unchanged. What changes is the **optimizer treatment** of the method's own low-rank and vector
parameters, to follow the official RWKV-7 recipe instead of the shell's default
Muon-on-every-matrix rule.

## Why a new method id

The published `rwkv7` formal run routed every 2D parameter to Muon (lr ≈ 0.0283), including the
low-rank decay/iclr/value/gate matrices (`w1/w2`, `a1/a2`, `v1/v2`, `g1/g2`) and the 2D bonus tensor
`r_k`, while the shell's x0 blending scalars trained at AdamW lr ≈ 0.707 and the protocol applies no
gradient clipping. That recipe mismatch produced chronic gradient explosion (gradient norm peaked at
1.43×10¹³). Official RWKV-7 trains these auxiliary parameters with AdamW at small learning rates and
clips gradients at 1.0. Published runs and proofs are frozen, and a change of method semantics gets a
new id (CONTRIBUTING / arena rules), so this variant is registered separately as `rwkv7_adamw`.
Its formal run is published as a separate result (`results/runs/rwkv7_adamw.json`); the published
`rwkv7` run remains reported as measured.

## How the grouping is expressed (no shared file edited)

`nexttransformer/training/optimizer.py` already owns an explicit method-auxiliary AdamW group: a
parameter whose name contains one of a fixed set of substrings (`.decay_proj.`, `.beta_proj.`,
`.branch_gate.`, `.output_gate.`, …) trains under AdamW at
`adamw_lr · sqrt(global_batch_tokens / 524288)` with betas `(0.9, 0.95)`, eps `1e-10` and zero weight
decay, instead of Muon. This is the same sanctioned mechanism the `gated_attention` and
`ngram_canon_attnres` plugins use. The variant names its own parameters into that namespace:

| Parameter | Module name | Optimizer |
|---|---|---|
| decay MLP `w1/w2` | `attn.decay_proj.{w1,w2}` | auxiliary AdamW |
| in-context lr MLP `a1/a2` | `attn.beta_proj.{a1,a2}` | auxiliary AdamW |
| value-residual gate `v1/v2` | `attn.branch_gate.{v1,v2}` | auxiliary AdamW |
| output gate `g1/g2` | `attn.output_gate.{g1,g2}` | auxiliary AdamW |
| bonus `ρ` (`r_k`) | flat `[d]`, viewed `[heads, head_dim]` | non-matrix AdamW |
| `mu_*`, `w0/a0/v0`, `k_k`, `k_a`, `ln_x_*`, `mlp.mu_k` | 1D | non-matrix AdamW |
| x0 blending coefficients | `transformer.branch_gate.x0_lambdas` | auxiliary AdamW |
| `c_q/c_k/c_v/c_proj`, `mlp.c_fc/c_proj`, embeddings, `lm_head`, `resid_lambdas`, smear/backout | unchanged | repo default (Muon / embedding AdamW) |

With the protocol batch (1,048,576 tokens) the auxiliary AdamW lr is `0.0006 · √2 ≈ 8.485×10⁻⁴`,
the same order as the official RWKV-7 learning rate, and ~33× smaller than the Muon lr the published
run applied to these matrices. The official recipe's per-parameter lr multipliers cannot be expressed
inside the single shared auxiliary group; every auxiliary parameter shares the protocol's auxiliary
AdamW lr. This is documented as an adaptation, not a claim to reproduce the official schedule exactly.

The shell's `x0_lambdas` are owned by the shared optimizer at `scalar_lr` (≈ 0.707) and cannot be
re-grouped by name. Following the DeepLoop precedent (which freezes the native residual/x0 scalars and
replaces the mixing), this variant freezes `x0_lambdas` (listed in `frozen`) and trains its own
replacement `transformer.branch_gate.x0_lambdas` in the auxiliary AdamW group, initialized to the
shell's x0 values (`0.20 − 0.15·i/(n_layer−1)`). The forward computation is unchanged.

## Gradient clipping

The protocol fixes the trainer's global `grad_clip` at `0.0` for every method (a controlled training
field), so a method cannot enable global-norm clipping through its config. Instead this variant clips
the gradients of its **own** auxiliary parameters plugin-side, via autograd hooks registered in
`init`: each auxiliary gradient is scaled so its L2 norm is at most `aux_grad_clip` (default `1.0`,
the official RWKV-7 value; `0` disables). This is per-parameter, per-microbatch clipping of the
method's own gradients — not the trainer's global-norm clip — and is the plugin-local analogue of the
per-group clipping the native Circle/LoopFormer architectures apply to their router/conditioner. The
cost audit counts the hook arithmetic (`linalg_vector_norm`, `clamp`, `mul`) in the backward phase.
The debug configuration sets `aux_grad_clip` to `0` so the equation-oracle tests compare unclipped
gradients; a dedicated test checks the clip bounds a large gradient.

## Options

`w_rank`, `a_rank`, `v_rank`, `g_rank`, `chunk_size`, `kernel` are as in `rwkv7`. `aux_grad_clip`
(float, default `1.0`, `0` disables) sets the plugin-local auxiliary gradient clip.

## Checks and calibration

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 NANOCHAT_DTYPE=float32 TORCH_COMPILE_DISABLE=1 \
  python -m pytest -q tests/test_rwkv7_adamw.py
CUDA_VISIBLE_DEVICES= python -m nexttransformer.protocol.calibrate \
  --methods rwkv7_adamw --cache .agent-work/rwkv7-adamw-cost-cache \
  --output configs --results evidence/costs/rwkv7-adamw-<date>
CUDA_VISIBLE_DEVICES= python -m nexttransformer.protocol.fingerprint
```

The tests cover the equation oracle (forward and gradients, with and without the value residual),
causal row isolation, the official recurrence, chunked/per-token equivalence, shell placement and
parameter naming, the official-recipe optimizer grouping (auxiliary AdamW vs Muon), the frozen/replaced
x0 scalars, the gradient clip, forward equivalence with the published `rwkv7` algebra, that every
trainable parameter receives a gradient, option validation, registration, and the cost audit (with and
without the clip hook). The CUDA FLA-kernel equivalence tests skip when no GPU is present.
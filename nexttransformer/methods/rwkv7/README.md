# RWKV-7 "Goose"

This plugin implements the WKV7 time mixing of
[RWKV-7 "Goose" with Expressive Dynamic State Evolution](https://arxiv.org/abs/2503.14456)
(Bo Peng et al., RWKV project), Equations 3–24, and its ReLU² channel mixing. The
recurrence is checked against the official RWKV-LM reference (`RWKV-v7/rwkv_v7_demo_rnn.py`
and `RWKV-v7/rwkv_v7_numpy.py`, `RWKV-v7/train_temp/src/model.py`) and against the paper's
Appendix G pseudocode.

## Time mixing

For each layer and head, with head size `N` and token-shifted inputs (µ in [0, 1] per channel):

```text
r  = W_r x^r                        receptance
d  = tanh(x^w W_w1) W_w2 + λ_w      decay precursor (low rank)
w  = exp(-exp(-0.5) · sigmoid(d))   channel-wise decay, in (exp(-exp(-0.5)), 1)
k  = W_k x^k                        key precursor
κ  = k ⊙ ξ,  κ̂ = κ / max(‖κ‖₂, 1e-12)   removal key (normalized per head)
k̃  = k ⊙ (1 + (a - 1) ⊙ α)          replacement key
a  = sigmoid(x^a W_a1 W_a2 + λ_a)   vector-valued in-context learning rate (low rank)
v  = W_v x^v  (layer 0), or v' + (v_first - v') ⊙ sigmoid(x^v W_ν1 W_ν2 + λ_ν)
S  = S diag(w) - (S κ̂) ⊗ (a ⊙ κ̂) + v ⊗ k̃
y  = LayerNorm(S r)                 per head, eps = N·1e-5 (official 64e-5 at head 64)
u  = (r · (ρ ⊙ k̃)) v                bonus
o  = W_o ((y + u) ⊙ g),  g = sigmoid(x^g W_g1) W_g2 (low rank)
```

The state `S` is the per-head `N×N` weighted-key-value matrix, kept in FP32 for BF16/FP16
input. `v_first` is the layer-0 value precursor, shared across layers by the value residual
(Equation 10). The decay, removal key and replacement key are decoupled (ξ is the removal
multiplier, α the replacement-rate booster); the removal key is normalized per head.

## Channel mixing

`k' = W_{k'} lerp(x, x_prev, μ_{k'})`, `o' = W_{v'} ReLU(k')²`, with `W_{k'}` the shell's
`mlp.c_fc` (width → mlp_width) and `W_{v'}` the shell's `mlp.c_proj`.

## Mapping onto the shared shell

| RWKV-7 | Shell layer |
|---|---|
| receptance `W_r` | `attn.c_q` |
| key `W_k` | `attn.c_k` |
| value `W_v` | `attn.c_v` |
| output `W_o` | `attn.c_proj` |
| FFN key / value `W_{k'}`, `W_{v'}` | `mlp.c_fc`, `mlp.c_proj` |

The token-shift vectors, low-rank decay/iclr/value/gate MLPs, removal multiplier ξ, replacement
booster α, bonus multiplier ρ and per-head readout norm are the plugin's own parameters. The
shell's parameter-free RMSNorm replaces the paper's per-layer LayerNorm pre-norms and final
`ln_out`; the learned residual/x0 coefficients, smear, backout and logit softcap are retained as
shared-shell features. RWKV-7 has no Value Embedding interface, so the shell's value embeddings
are dropped and the value residual uses the first-layer value precursor instead. The recurrence runs
in the official block-parallel (chunked) DPLR form — pairwise decay, the Woodbury inverse of the
rank-1 removal terms, and one state read/update per chunk, built only from operators the cost ledger
counts (cumsum, exp, matmul, triangular solve) — with the exact per-token scan kept as the equivalence
reference. The `chunk_size` option selects the chunk length (16 by default; 0 selects the reference).

On CUDA with BF16/FP16 activations the `kernel="fla"` option runs the same chunked DPLR algebra through
FLA's fused Triton kernel (`fla.ops.rwkv7.chunk_rwkv7`, `fla-core==0.5.2` from `requirements/linear.txt`),
with BF16 operands and an FP32 carry and log decay inside the kernel; `kernel="torch"` (the default, and
the only path the CPU cost audit runs) keeps the plain-torch chunk form above. Because the log decay is
always in `(-exp(-0.5), 0)` (it is `-exp(-0.5) · sigmoid`), the call passes that `lower_bound` and
`safe_gate`, which licenses FLA's centered tensor-core A-stage (M=16) instead of the sequential fallback —
the same contract the official FLA RWKV-7 layer uses. The fused and plain paths
are compared against the per-token scan on outputs and on gradients with respect to every input, at
sequence lengths that do and do not divide the chunk size, for both the first layer (no value residual)
and a later layer (value residual); the tests skip when no CUDA GPU is available.

## Initialization

The official RWKV-7 initialization is reproduced in `init(model)`: layer-dependent token-shift
profiles `1 - (i/d)^p`, orthonormal low-rank up-projections (gain 0.1) with zero down-projections,
the per-channel decay/iclr/value biases, `ξ = 0.71 - linear·0.1`, `α = 1.02`, `ρ = -0.04`, and the
receptance/value (0.5/√d), key (0.05/√d) and zero output projections.

## Checks and calibration

```bash
source launch/env.sh --site-config site.local.json
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 NANOCHAT_DTYPE=float32 TORCH_COMPILE_DISABLE=1 \
  python -m pytest -q tests/test_rwkv7.py
CUDA_VISIBLE_DEVICES= python -m nexttransformer.protocol.calibrate \
  --methods rwkv7 --cache .agent-work/rwkv7-cost-cache \
  --output configs --results evidence/costs/rwkv7
CUDA_VISIBLE_DEVICES= python -m nexttransformer.protocol.fingerprint
```

On a CUDA GPU the fused-kernel tests (`test_fla_kernel_matches_scan_and_chunk`,
`test_fla_mixer_matches_torch_mixer_forward_and_backward`) also run and compare the FLA kernel against
the per-token scan and the plain-torch chunk form; they are skipped (reported as such) when no GPU is
present.

The tests compare outputs and gradients against an independent loop-per-token oracle written
straight from the equations (with and without the value residual), check causal row isolation,
shell placement and parameter naming, that every trainable parameter receives a gradient, option
validation, registration, and the official recurrence copied into the test on small inputs.

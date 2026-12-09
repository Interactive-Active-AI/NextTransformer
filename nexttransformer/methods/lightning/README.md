# Lightning Attention in the shared Dense shell

This plugin implements the softmax-free linear attention of MiniMax-01 (arXiv:2501.08313) as a channel
mixer. It is the pure Lightning Attention; the paper's hybrid ratio (one softmax block every eight
transnormer blocks) and its Mixture-of-Experts FFN are not reproduced.

For a layer's input `x` and head `h`, with `d` the head dimension, `B` the block size and `s_h` the
head's decay rate (`slope_rate`):

```text
q = RMSNorm(RoPE(W_q x)),  k = RMSNorm(RoPE(W_k x)),  v = W_v x
D[t, u] = exp(-s_h (t - u))                  # per-head decay, t >= u
O_intra_t = [(Q_t K_t^T) ⊙ M ⊙ D] V_t        # within-block left product, M causal
O_inter_t = (Q_t ⊙ d_q) (KV)                 # between-block right product, d_q = exp(-s_h p)
KV <- exp(-s_h B) KV + (K_t ⊙ d_k)^T V_t     # running state, d_k = exp(-s_h (B - p)), FP32
y = RMSNorm(O_intra + O_inter) · SiLU(W_g x)
```

This is the paper's NormAttention `O = Norm((Q K^T) V)` linearized to `O = Norm(Q (K^T V))`, tiled
exactly as the paper's Algorithm 1. Q and K are RMS-normalized per head and Q is scaled by
`1/sqrt(head_dim)`; the attention output is RMS-normalized over the full width before the bias-free
SiLU output gate, as in the released MiniMax-01 code (`output = self.norm(output)`). The decay
rates are the released model's ALiBi-style per-head schedule, scaled per layer by
`1 - layer / (n_layer - 1) + 1e-5`; the cross-block factors compose so every pair `(t, u)` carries
exactly `exp(-s_h (t - u))`. The running `KV` state accumulates in FP32 (the released code's
dtype), is local to a packed row and resets at each row boundary, never at internal BOS tokens.

`reference.py` holds both the naive quadratic form (Eq. 4) and the tiled form (Algorithm 1); the
model trains and the cost ledger bills the tiled form, and tests check they agree on outputs and
gradients. The tiled form is the "efficient path": `O(n d^2 + n B d)` rather than `O(n^2 d)`. No
custom Triton or CUDA kernel is needed; the tiling is the algorithm's contribution.

## Adaptations

- RoPE is applied to the full head dimension (the shell's tables); the paper applies RoPE to half the
  head dimension.
- Value embeddings enter V through the shell's gated VE path, which the paper does not have.
- QK RMS-norm has no 1.2 gain (that gain is a softmax-attention convention; linear attention has no
  softmax).
- The output norm and the decay schedule follow the released MiniMax-01 code, but the norms are the
  shell's parameter-free RMSNorm (the released model's norms carry a learned gain), and the gate is
  SiLU as the paper describes (the released inference code uses sigmoid).
- The paper's hybrid ratio and MoE FFN are out of scope; this is the pure Lightning Attention mixer.

## Protocol configuration

`configs/linear/lightning.json` is calibrated against the fixed SSSL anchor by the shared structural
search (`python -m nexttransformer.protocol.calibrate --methods lightning`). The proof is under
`evidence/costs/`; the plugin, reference and shared core are fingerprinted. Calibration uses no data
or held-out scores.

## Verification

`tests/test_lightning.py` checks naive/chunked parity (outputs and gradients at several lengths and
block sizes), the explicit `exp(-s (t - u))` decay semantics, FP32 state accumulation under bf16
inputs, causality, the mixer against an independent oracle, the shell contract (parameter
names, gradients reaching every trainable parameter, `check` rejecting invalid options), optimizer
ownership, registration and ledger coverage.

```bash
CUDA_VISIBLE_DEVICES= NANOCHAT_DTYPE=float32 TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1 \
  python -m pytest -q tests/test_lightning.py
```

## Sources

- MiniMax-01: https://arxiv.org/abs/2501.08313 (Algorithm 1 and §2.2.1).
- Released MiniMax-Text-01 code: https://huggingface.co/MiniMaxAI/MiniMax-Text-01
  (`modeling_minimax_text_01.py`: the decayed block recurrence, the FP32 KV state, the output norm
  and the per-head/per-layer slope schedule).

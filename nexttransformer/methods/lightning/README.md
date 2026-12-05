# Lightning Attention in the shared Dense shell

This plugin implements the softmax-free linear attention of MiniMax-01 (arXiv:2501.08313) as a channel
mixer. It is the pure Lightning Attention; the paper's hybrid ratio (one softmax block every eight
transnormer blocks) and its Mixture-of-Experts FFN are not reproduced.

For a layer's input `x` and head `h`, with `d` the head dimension and `B` the block size:

```text
q = RMSNorm(RoPE(W_q x)),  k = RMSNorm(RoPE(W_k x)),  v = W_v x
O_intra_t = [(Q_t K_t^T) ⊙ M] V_t           # within-block left product, M causal
O_inter_t = Q_t (KV),  KV <- KV + K_t^T V_t # between-block right product, running state
y = (O_intra + O_inter) · SiLU(W_g x)
```

This is the paper's NormAttention `O = Norm((Q K^T) V)` linearized to `O = Norm(Q (K^T V))`, tiled
exactly as the paper's Algorithm 1. Q and K are RMS-normalized per head and Q is scaled by
`1/sqrt(head_dim)`; the paper's "SiLU activation and gating" is the bias-free output gate. The running
`KV` state is local to a packed row and resets at each row boundary, never at internal BOS tokens.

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
- The paper's hybrid ratio and MoE FFN are out of scope; this is the pure Lightning Attention mixer.

## Protocol configuration

`configs/linear/lightning.json` is calibrated against the fixed SSSL anchor by the shared structural
search (`python -m nexttransformer.protocol.calibrate --methods lightning`). The proof is under
`evidence/costs/`; the plugin, reference and shared core are fingerprinted. Calibration uses no data
or held-out scores.

## Verification

`tests/test_lightning.py` checks naive/chunked parity (outputs and gradients at several lengths and
block sizes), causality, the mixer against an independent oracle, the shell contract (parameter
names, gradients reaching every trainable parameter, `check` rejecting invalid options), optimizer
ownership, registration and ledger coverage.

```bash
CUDA_VISIBLE_DEVICES= NANOCHAT_DTYPE=float32 TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1 \
  python -m pytest -q tests/test_lightning.py
```

## Sources

- MiniMax-01: https://arxiv.org/abs/2501.08313 (Algorithm 1 and §2.2.1).

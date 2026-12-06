# SALA in the shared Dense shell

This plugin is the sparse-linear hybrid of MiniCPM-SALA (arXiv:2602.11761), composed from the two
plugins above through the repository's plugin mechanism: the `mixer` hook dispatches per layer, so no
code is copied.

- Three Lightning Attention layers for every one InfLLM-v2 sparse layer (the paper's 1:3 ratio). The
  sparse layer sits at the last position of each repeating unit of four, so the final layer is sparse.
- QK normalization on every layer (both mixers normalize their Q/K).
- HyPE (Hybrid Positional Encoding): RoPE stays on the linear layers; it is removed from the sparse
  layers (`use_rope=False`) so the sparse KV cache is position-free.
- An output gate follows every attention block: Lightning Attention already carries its SiLU gate;
  the sparse layers add one (`output_gate=True`).

The paper's HALO layer selection keeps the first and last layers unconverted; this registered
repeating unit reproduces the 3:1 ratio and the final-sparse property, an adaptation noted in the
source notes. The paper's continual-training conversion (HALO distillation, multi-stage LR) and its
HyPE frequency schedule are out of scope; this is a from-scratch architecture in the shared shell.

## Cost accounting (research mode)

SALA composes Lightning Attention (linear) layers with InfLLM-v2 sparse layers. The linear layers
have no sparse selection and are billed by the operators the tiled algorithm runs. The sparse layers
are exactly InfLLM-v2, whose gathered top-k attention is billed by the cost ledger's generic matrix
operators at their actual gathered sizes rather than the edge-exact rule (which is hardcoded to the
built-in sparse methods), so the selected causal edges, the partial boundary block and the dedup of
the init/local/top-k union are not billed edge-exactly. The method is therefore implemented for
research; it is not admitted for a formal 49B-token run, and the formal entry point refuses it until
an accounting rule is agreed. See the source notes.

## Verification

`tests/test_sala.py` checks the per-layer mixer layout, that the composed model equals the two plugins
layer by layer (same weights, same outputs), the shell contract, registration and ledger coverage.

```bash
CUDA_VISIBLE_DEVICES= NANOCHAT_DTYPE=float32 TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1 \
  python -m pytest -q tests/test_sala.py
```

## Sources

- MiniCPM-SALA: https://arxiv.org/abs/2602.11761 (the 1:3 sparse:linear ratio and §2.1 architectural
  choices: QK-normalization, HyPE, output gates).

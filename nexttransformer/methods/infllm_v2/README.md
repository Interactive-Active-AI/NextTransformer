# InfLLM-v2 in the shared Dense shell

This plugin implements the dense-sparse switchable attention of InfLLM-v2 (arXiv:2509.24663) as a
channel mixer that reuses the Dense baseline's `c_q`, `c_k`, `c_v`, `c_proj` and value-embedding gate
with **no added parameters**. For long inputs each query token attends to a union of three block sets
(Eq. 2-3):

```text
I(i) = I_init  U  I_local(i)  U  I_topk(i)
```

`I_init` are the first few "memory unit" blocks every token attends to; `I_local(i)` are the most
recent blocks ending at the query's block; `I_topk(i)` are the highest-scoring remaining blocks. The
scores come from a parameter-free compression (Eq. 4-7): keys are mean-pooled into compressed blocks,
scored against the query with a causal softmax, and reduced to one score per block. The sparse
attention is ordinary causal softmax attention over the gathered tokens, so when the selection covers
the whole context it equals the shell's dense attention exactly.

## Adaptations

- The paper uses GQA with group size 16 (block selection shared across a group); the shell is MHA, so
  each head selects its own blocks (group size 1).
- The compression is a single-stage non-overlapping mean-pool (`window == stride == block_size`); the
  paper's three-stage coarse-to-fine compression (`l_C1 = B/2`, `s_C1 = B/4`, then a `5 x 4` max-pool)
  is a hardware-oriented fine-granularity refinement, not part of the block-selection structure.
- The paper's block budget (`B = 64`, `|I| = 96`) is tuned for 32k contexts; at the repository's
  2,048-token context it would cover the whole context, so the registered configuration scales
  `n_local` and `n_topk` down (the selection mechanism is unchanged).
- Value embeddings enter V through the shell's gated VE path, which the paper does not have.

## Cost accounting (research mode)

The repository's cost ledger bills softmax attention edges exactly through a dedicated rule
(`selected_edges`) that is hardcoded to the built-in sparse methods (`dsa`, `qsa`, `nsa`, `seer`,
`moba`). InfLLM-v2's mixer is a plugin, so that rule never sees it; its attention runs as plain
PyTorch operators billed by the generic ledger at their actual tensor sizes: the compressed-key score
`q @ k_compᵀ` over all `N` blocks, the softmax over those blocks, and the gathered score/softmax/value
sum over `K = (n_init + n_local + n_topk) × block_size` slots. The selected causal edges, the partial
boundary block and the dedup of the init/local/top-k union are not billed edge-exactly. The method is
therefore implemented for research; it is not admitted for a formal 49B-token run, and the formal
entry point refuses it until an accounting rule is agreed. See the source notes.

## Verification

`tests/test_infllm_v2.py` checks naive/vectorized parity (outputs and gradients), the dense limit
(selection == full context reproduces dense attention), causality, the mixer against an independent
oracle, no added parameters versus the Dense baseline, the shell contract, registration and ledger
coverage.

```bash
CUDA_VISIBLE_DEVICES= NANOCHAT_DTYPE=float32 TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1 \
  python -m pytest -q tests/test_infllm_v2.py
```

## Sources

- InfLLM-v2: https://arxiv.org/abs/2509.24663 (Eq. 2-7, §3.2-3.4).

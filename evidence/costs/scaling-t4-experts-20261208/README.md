# T4 cost proofs for the expert families

Cost proofs of the nine T4 cells of Vanilla MoE, Hybrid (KDA–DSA) and Looped (R4), written by
`nexttransformer/scaling/expert_cost.py` from the models in `nexttransformer/scaling/expert_model.py`
against the [T4 manifest used for the audit](https://github.com/Interactive-Active-AI/NextTransformer/blob/b566bf0307feb7726f6c34318782a4d52086f530/configs/scaling/t4.json).
The `manifest_sha256` in each proof identifies that version. The subsequent release of Vanilla MoE
for claims changed only the claim status in the manifest. `summary.json` collects the budgets; each `<cell>.json` holds the
full operator record.

## What is counted

The audit executes one full-size update on fake tensors: 512 packed rows of 2,048 tokens, the forward
pass, the training loss with its routing and indexer terms, and the backward pass that autograd
actually runs. Routed experts receive the balanced, shape-determined count of 32,768 slots each; a
dropless top-k layer costs the same whatever the assignment. Hybrid is audited twice: the `burnin`
stage (dense DSA attention and teacher, the first 512 updates) and the `sparse` stage (top-256 keys).
Looped executes its four-pass R4 stack (`4 + core x 4 + 4`, full backpropagation across all four core
passes), charging every executed pass identically to Vanilla MoE at the same executed depth.

Each operator is charged in two conventions:

- **Main term** (`scaling-main-term-v1`), which fixes the budget: matmul-class FLOPs with every product
  at its full rectangular shape. This matches the T3 proofs and the published T3 records.
- **Operator ledger** (`reference-aten-math-v2`, the 49B proofs' ledger), reported alongside: every
  floating operator, with causal attention edges and causal chunk pairs only.

Optimizer work is excluded from both.

## Budgets

Tokens are whole updates of 1,048,576 tokens targeting **2.30 × 10²⁰** cumulative main-term training
FLOPs (2.3× T3). Hybrid runs 512 burn-in updates and then as many sparse updates as bring cumulative
main-term FLOPs nearest 2.30 × 10²⁰.

| Cell | Main term, GFLOPs/token | Updates | Tokens | Relative error |
|---|---|---|---|---|
| kda-dsa-T4-L20 | 2.454436 burn-in, 2.316810 sparse | 94,645 | 99,242,475,520 | −5.0e-7 |
| kda-dsa-T4-L28 | 6.079955 burn-in, 5.810209 sparse | 37,728 | 39,560,675,328 | +2.6e-6 |
| kda-dsa-T4-L36 | 12.264376 burn-in, 11.818470 sparse | 18,540 | 19,440,599,040 | −1.1e-5 |
| looped-T4-L20, moe-T4-L20 | 2.623734 | 83,600 | 87,660,953,600 | −4.3e-6 |
| looped-T4-L28, moe-T4-L28 | 6.312886 | 34,746 | 36,433,821,696 | +1.1e-5 |
| looped-T4-L36, moe-T4-L36 | 12.473008 | 17,586 | 18,440,257,536 | +2.4e-5 |

All nine rows match `configs/scaling/t4.json` to the exact update.

## Reproduce

```sh
export CUDA_VISIBLE_DEVICES= NANOCHAT_DTYPE=float32 TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1
python -m nexttransformer.scaling.expert_cost \
  --manifest configs/scaling/t4.json \
  --cells kda-dsa-T4-L20 kda-dsa-T4-L28 kda-dsa-T4-L36 \
          moe-T4-L20 moe-T4-L28 moe-T4-L36 \
          looped-T4-L20 looped-T4-L28 looped-T4-L36 \
  --output <directory> --summary
```

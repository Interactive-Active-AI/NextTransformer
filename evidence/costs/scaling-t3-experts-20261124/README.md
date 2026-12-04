# T3 cost proofs for the expert families

Cost proofs of the twelve T3 cells of Vanilla MoE, Hybrid (KDA–DSA) and Looped, written by
`nexttransformer/scaling/expert_cost.py` from the models in `nexttransformer/scaling/expert_model.py`.
`summary.json` collects the budgets; each `<cell>.json` holds the full operator record.

## What is counted

The audit executes one full-size update on fake tensors: 512 packed rows of 2,048 tokens, the forward
pass, the training loss with its routing and indexer terms, and the backward pass that autograd
actually runs. Routed experts receive the balanced, shape-determined count of 32,768 slots each; a
dropless top-k layer costs the same whatever the assignment. Hybrid is audited twice: the `burnin`
stage (dense DSA attention and teacher, the first 512 updates) and the `sparse` stage (top-256 keys).

Each operator is charged in two conventions.

- **Main term** (`scaling-main-term-v1`), which fixes the budget: matmul-class FLOPs with every product
  at its full rectangular shape. Dense attention charges all S keys of each query, DSA its 256 selected
  keys, a KDA chunk tile its whole 64 × 64 square, and every weight matmul its forward and its actual
  backward (the DSA indexer's detached input has no input gradient). This is the convention of the
  published Dense T3 records and of the manifest's Vanilla MoE and Looped estimates.
- **Operator ledger** (`reference-aten-math-v2`, the 49B proofs' ledger), reported alongside: every
  floating operator, with causal attention edges and causal chunk pairs only.

Optimizer work is excluded from both; the main-term convention has never charged it.

## Why the main term can be trusted here

The tests in `tests/test_scaling_expert_cost.py` show that the same counter

1. reproduces the published Dense T3-L20 record (3.240099984 GFLOPs per token) on the native Dense graph;
2. reproduces the manifest's updates and tokens for all eight Vanilla MoE and Looped cells; and
3. equals an independent hand derivation (`main_term_formula`) for all three families and both Hybrid
   stages. Every proof here repeats check 3 at full size before it is written.

## Budgets

Tokens are whole updates of 1,048,576 tokens. Hybrid runs 512 burn-in updates and then as many sparse
updates as bring cumulative main-term FLOPs nearest 10^20.

| Cell | Main term, GFLOPs/token | Updates | Tokens | Relative error |
|---|---|---|---|---|
| kda-dsa-T3-L16 | 1.382892 burn-in, 1.294811 sparse | 73,619 | 77,195,116,544 | +4.0e-6 |
| kda-dsa-T3-L20 | 2.454436 burn-in, 2.316810 sparse | 41,133 | 43,131,076,608 | +4.1e-6 |
| kda-dsa-T3-L28 | 6.079955 burn-in, 5.810209 sparse | 16,390 | 17,186,160,640 | +2.6e-8 |
| kda-dsa-T3-L32 | 8.808628 burn-in, 8.456307 sparse | 11,256 | 11,802,771,456 | −3.0e-5 |
| looped-T3-L16, moe-T3-L16 | 1.505231 | 63,357 | 66,434,629,632 | −5.4e-6 |
| looped-T3-L20, moe-T3-L20 | 2.623734 | 36,348 | 38,113,640,448 | +5.1e-7 |
| looped-T3-L28, moe-T3-L28 | 6.312886 | 15,107 | 15,840,837,632 | +1.4e-5 |
| looped-T3-L32, moe-T3-L32 | 9.043968 | 10,545 | 11,057,233,920 | +1.3e-5 |

The Vanilla MoE and Looped rows equal the manifest. They are included to show that the counter applies
one convention to all three families.

## The two conventions disagree by family

The operator ledger is 0.87–0.91 of the main term for Vanilla MoE and Looped, but 0.997–0.998 of it for
Hybrid's sparse stage. The main term charges full attention for all S keys although causal attention
needs about half, while DSA's 256 keys are charged nearly as executed. Budgets fixed with the ledger
would give the full-attention families 9.5–15% more updates (L32 to L16) and Hybrid 0.2–0.3% more. These proofs
keep the established main term; the choice of convention for the whole study is the maintainers'.

## Reproduce

```sh
export CUDA_VISIBLE_DEVICES= NANOCHAT_DTYPE=float32 TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1
python -m nexttransformer.scaling.expert_cost --cells kda-dsa-T3-L20 --output <directory>
```

Each cell takes a few seconds (Vanilla MoE, Looped) to about 40 s (Hybrid L32) on one CPU core.

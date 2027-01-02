---
title: Submit a Flash Residuals operator
description: Choose the evidence for a PyTorch reference, an Exact or Fast kernel, or a paired training benchmark.
---

An operator can land as a standalone library contribution. You can submit a PyTorch reference without training a leaderboard model. Start with the [submission protocol and PR checklist](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/flash_residuals/CONTRIBUTING.md).

## What are you adding?

| Claim | Include in the pull request |
|---|---|
| PyTorch reference | Equation and source, shapes, dtype, state, a CPU example, tests for outputs and gradients |
| Fused kernel | The reference above, plus dispatch rules, unsupported inputs, GPU tests for forward and backward, and numerical scope |
| Training integration | An opt-in [example plugin](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/flash_residuals/examples/plugins), checkpoint replay and independent training traces |
| Speed or memory | Matched reference and accelerated measurements, hardware and software, commands, raw JSON and failures |

For new families or shared APIs, [open an issue](https://github.com/Interactive-Active-AI/NextTransformer/issues/new/choose) first. Place functions under `flash_residuals/ops/<family>/` and trainable layers under `modules/`. Keep CPU imports independent of CUDA, Triton and the host trainers. Cite the source and preserve its license.

## Verify correctness

From the repository root, run the first command on CPU and the second on the GPU you support. Report skipped tests. Check shapes near kernel boundaries and the behavior of noncontiguous inputs. For stateful reads, test causality and recomputation.

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest -q flash_residuals/tests tests/test_flash_residuals_compat.py
python -m pytest -q flash_residuals/tests tests/test_flash_residuals_integration.py
```

**Exact** requires bitwise agreement with the reference on the declared outputs and gradients. **Fast** allows different rounding. Document tolerances and worst errors. A benchmark requesting a kernel must make an unsupported path visible. Never time a silent fallback as an acceleration.

## Support a training claim

[Register both paths](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/flash_residuals/benchmarks) in the benchmark model and the parity checker. This example uses mHC.

```bash
python -m flash_residuals.benchmarks.verify_parity --methods mhc --steps 50
python -m flash_residuals.benchmarks.bench_e2e --methods dense,mhc_torch,mhc_fast \
  --width 1536 --layers 23 --batch-size 8 --seq-len 2048 --out-json paired.json
```

Both optimizers update independently from identical initial weights on the same batches. All 50 steps must stay finite. The maximum relative error must be at most **0.001 for loss** and **0.01 for global gradient norm**. Copying reference weights each step is useful for diagnosis only.

Time the same full step with the same optimizer, device and model shape. The standard standalone timing uses three warmups and six timed steps. Record peak allocated GiB including warmup. Divide the method's reference time by its accelerated time for speedup. Calculate overhead against the matching Dense baseline. Keep OOMs visible and omit ratios with missing values. See [a paired report](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/flash_residuals/benchmarks/reports/sm80.md).

## Publish the right evidence

Add new measurements without replacing existing records. Link the commands, environment and raw evidence in the [PR checklist](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/flash_residuals/CONTRIBUTING.md#4-open-the-pull-request). Performance results apply to the measured configurations. Formal architecture scores require the separate [Dense](../submit-a-result/) or [MoE](../../moe/protocol/) process. [Fast modes](../flash-residuals/) remain research-only.

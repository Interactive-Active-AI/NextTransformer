# Submitting a Flash Residuals operator

A pull request can add a PyTorch reference, accelerate an existing operation or report a reproducible measurement. State which claim you are making. A library change alone needs no 49B training run and grants no architecture leaderboard entry.

[Library map](README.md#find-an-implementation) · [Benchmark commands](benchmarks/README.md) · [Example training plugins](examples/plugins/) · [Repository rules](../CONTRIBUTING.md)

## 1. Define the operation

For a new family or a shared interface change, [open an issue](https://github.com/Interactive-Active-AI/NextTransformer/issues/new/choose) first. Give the equation, shapes and state passed between layers. Describe which tensors require gradients, which may alias, the accumulation dtype, and the behavior on unsupported inputs. Link the paper or original implementation and retain licenses in [third-party notices](THIRD_PARTY_NOTICES.md).

| Change | Where it belongs | Evidence to include |
|---|---|---|
| PyTorch reference | `ops/<family>/naive.py` or a small existing family module | CPU forward, input and parameter gradients, edge cases and a minimal usage example |
| Trainable wrapper | `modules/` and the relevant public exports | Initialization, state-dict round trip, shape and backward tests |
| Triton or CUDA path | Beside its reference in `ops/<family>/` | Dispatch tests, matched outputs and gradients on supported hardware, unsupported-shape behavior |
| Training integration | [Example plugins](examples/plugins/) for research | Checkpoint replay, training comparison and explicit opt-in. Discuss changes to shared training code separately |
| Timing or memory result | [Measurements](benchmarks/measurements/) and [reports](benchmarks/reports/) | Paired observations, environment, reproduction command and failures |

Keep optional CUDA and Triton dependencies out of the CPU import path. An automatic path may fall back to the reference. A benchmark that requests acceleration explicitly must fail or report unsupported when it cannot run the kernel.

## 2. Check the claim

Run commands from the repository root. Include the test names, versions, device capability and any skipped cases in the PR.

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest -q flash_residuals/tests tests/test_flash_residuals_compat.py
python -m pytest -q flash_residuals/tests tests/test_flash_residuals_integration.py
```

The first command checks CPU behavior. Run the second on the claimed GPU and confirm the relevant CUDA cases actually ran. Test the shapes and dtypes you advertise, including boundary sizes, tails, noncontiguous inputs or rejection, and the backward path. For stateful depth reads, check causality and checkpoint recomputation. Add capture and replay tests when claiming CUDA graph support.

- **Exact** requires bitwise equality to the named reference for the outputs and gradients within the declared scope. Report the rounding order, deterministic settings and any exclusions. A toleranced match cannot establish Exact.
- **Fast** allows different rounding. Give justified per-tensor tolerances and the worst observed errors. Use the independent training check below for a training claim. Fast remains research-only in the trainers, even together with `exact`.
- **Formal runs** accept only the exact options already admitted by each trainer. A standalone test cannot change that set. Follow the [Dense](https://interactive-active-ai.github.io/NextTransformer/docs/guides/submit-a-result/) or [MoE](../moe/README.md#submitting-a-method) protocol for architecture results.

## 3. Reproduce training and speed claims

For a new training pair, register the two backends in [the benchmark model](benchmarks/model.py) and [the parity checker](benchmarks/verify_parity.py). Substitute your registered method names for the mHC example.

```bash
python -m flash_residuals.benchmarks.verify_parity --methods mhc --steps 50 \
  --width 1536 --layers 23 --batch-size 2 --seq-len 1024 --seed 42 --lr 3e-4
python -m flash_residuals.benchmarks.bench_e2e --methods dense,mhc_torch,mhc_fast \
  --width 1536 --layers 23 --batch-size 8 --seq-len 2048 --out-json paired.json
```

**Training.** Start both models from identical weights, use the same batches and let each optimizer update independently. Report the maximum relative error over all 50 steps, using `abs(actual − reference) / (abs(reference) + 1e-8)`. The supplied check requires finite values, loss error ≤ 0.001 and global gradient norm error ≤ 0.01. Include both histories or the command output. Disclose other settings separately. The `--shared-weights` diagnostic cannot establish independent training agreement or long-run quality.

**Performance.** Match device, precision, optimizer, input, model shape and execution mode within each pair. Include the revision, GPU capability and memory, PyTorch/CUDA/Triton versions, compilation, checkpointing and graph settings. For the standard standalone comparison, time six synchronized full steps after three warmups and record peak allocated GiB including warmup. Report microbenchmarks separately.

| Quantity | Calculation |
|---|---|
| Speedup | Same method’s reference ms / accelerated ms |
| Overhead vs Dense | 100 × (method ms / matched Dense ms − 1) |
| Memory saved | Reference peak GiB − accelerated peak GiB |

Record OOM and unsupported cases explicitly. Leave ratios blank when either timing is missing. Keep profiles separate across devices and shapes. Add a new raw file for a new measurement and link it from the report. Preserve earlier evidence. Only attach quality from the corresponding formal run ID, using [Final BPB and weighted CORE-22](https://interactive-active-ai.github.io/NextTransformer/docs/results/scoring/) for Dense.

## 4. Open the pull request

Use this block in the [PR description](../.github/PULL_REQUEST_TEMPLATE.md). Mark inapplicable claims and explain skipped checks. Include only public paths and hardware details appropriate for the repository.

```text
Operator, issue and reference equation
Claim (reference / Exact / Fast / measurement) and supported inputs
Implementation, dispatch and fallback
Tests run, skipped cases, output and gradient errors
Training comparison, seeds and worst loss / gradient-norm errors
Paired ms, peak GiB, OOMs, commands, revision and raw evidence
Limitations, licenses and documentation changes
```

Run the [repository checks](../CONTRIBUTING.md#local-checks). If the public API changes, update the library examples and both language guides. If the method list changes, update the website catalog and its tests.

# Benchmarking Flash Residuals

Run these commands from a checkout or install the standalone package with
`pip install './flash_residuals[triton,plots]'`. The benchmark model only imports PyTorch
and Flash Residuals. Plotting uses Matplotlib. CUDA is required for timings and training parity.

[Submission protocol](../CONTRIBUTING.md) · [Profiling tools](profiling/) · [Raw measurements](measurements/) · [Hardware reports](reports/)

## Block AttnRes and Block MSAR

Block AttnRes groups the queries that read the same completed sources.
Block MSAR shares this history within a block. At each write it adds the
new output to the single-stream prefix, then applies that writer's
length-4, 8 and 12 causal filters to the entire sum. The raw sum and
three filtered streams feed the next depth read. The [plugin parity
test](../../tests/test_flash_msar_semantics.py) checks the output and
gradients against the training plugin.

The [reference](../ops/msar/naive.py) and [Triton operators](../ops/msar/fused.py)
use the same four streams. The [block reader](../ops/msar/fast_read.py)
selects [CUDA kernels](../ops/msar/kernels.cu) for supported SM90 shapes
and software versions. `msar_recompute_fast` reconstructs intermediate values
during backward to reduce peak memory. The following commands compare
batches of 1, 2, 4, 6 and 8 and check training against each reference.

```bash
python -m flash_residuals.benchmarks.bench_e2e --sweep batch --methods dense,attnres_fast,msar_fast,msar_recompute_fast
python -m flash_residuals.benchmarks.verify_parity --methods attnres,msar,msar_recompute --steps 50
```

Run `python -m flash_residuals.benchmarks.bench_depth_stack` to time
the residual stack without the optimizer.

## Choose a hardware profile

- The [current `sm_90` batch sweep](measurements/batch_sm90.json) covers batches 1, 2, 4, 6 and 8.
- The [`sm_90` report](reports/sm90.md) preserves the contributor's original timings,
  training comparisons and [submitted leaderboard](reports/sm90.json).
- The [`sm_80` report](reports/sm80.md) covers 23 independent training comparisons
  and nine paired timings on one A800. [Download the loss traces and timings](measurements/training_sm80.json)
  or [inspect each step](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/#training).
  The December 2026 [standalone benchmark](measurements/single.json) and
  [eight-GPU trainer runs](measurements/wbs5_level3_e2e_timing_sm80.json) use separate setups.

Keep hardware profiles separate. Use each method's own PyTorch timing for speedup.
Only compute overhead when the matching Dense baseline is available. Record the GPU
capability, memory, software versions, code revision and model shape for each run.
An OOM applies to the tested batch, sequence length and memory budget.

## What the numbers measure

`BenchmarkTransformerLM` uses a 32,768-token embedding, causal SDPA, a squared ReLU MLP of
width 4D and an untied output projection. At D=1536 and L=23 this gives 751,828,992 Dense
parameters. Only the residual implementation changes between runs at a given point.
The benchmark uses the same vocabulary and backbone for all timings, independently of
the formal NextTransformer training configurations.

A timed step clears gradients, uses BF16 autocast for the forward pass, runs backward
outside autocast and updates the FP32 weights using fused AdamW (learning rate 0.0001).
The CUDA events enclose six steps after three warmups with synchronization at both ends.
Peak memory includes warmup and uses `torch.cuda.max_memory_allocated()`.
The timed runs use eager execution without compilation, CUDA graphs or activation checkpointing.
Names ending in `_fast` require an eligible accelerated implementation. Unsupported shapes
raise an error. Each plot treats an out-of-memory result as a missing timing.

The checked-in [single point](measurements/single.json), [width sweep](measurements/hidden.json)
and [depth sweep](measurements/depth.json) use one 80 GB-class GPU (`sm_80`) per run with
PyTorch 2.9.1+cu128, CUDA 12.8 and Triton 3.5.1. Each file includes its own settings,
baseline, mean latency and peak memory. The single point is the Phase II run.
The earlier width and depth sweeps used
[revision f5c4c5c](https://github.com/Interactive-Active-AI/NextTransformer/commit/f5c4c5c46689078bb51881d2b996cea31b54b91d)
with deterministic algorithms disabled. Timings vary with hardware and load.

## Check the implementations

```bash
CUDA_VISIBLE_DEVICES= python -m pytest -q flash_residuals/tests tests/test_flash_residuals_compat.py
python -m pytest -q flash_residuals/tests
python -m flash_residuals.benchmarks.verify_parity --methods mhc,simplehc \
    --steps 50 --width 1536 --layers 23 --batch-size 2 --seq-len 1024 --lr 3e-4
```

The parity run uses two independently updated models initialized with seed 42.
Both cycle through the same eight synthetic batches generated with CUDA seed 2026.
Each input sequence contains random token IDs from 0 through 511, with the following
token as the target at each position. The output vocabulary still has 32,768 entries.
Each model uses fused AdamW with weight decay 0.1.
Each step compares loss and global gradient norm. The command fails on a non-finite
value or if the largest relative difference exceeds 0.001 for loss or 0.01 for gradient norm.
The parity command requests deterministic PyTorch operations to reduce reference noise.
The mHC pre-normalization backward pass then uses fixed-order reductions for
the gate, bias and projection gradients. SimpleHC still uses some atomic reductions.
In the [A800 checks](reports/sm80.md#3-numerical-scope), all 23 comparisons passed.
Both recorded metrics matched at every step for 22 pairs, including all six seeds
for each of mHC and iHC. The [standalone commands](../README.md#rechecking-bf16-training)
cover 16 pairs. Seven more use the training plugins on real data. These short checks
do not establish long-run convergence or downstream quality.

To isolate numerical differences at the same weights, run the diagnostic below.
Only the reference optimizer updates its parameters. Each step first copies the current
reference weights into the accelerated model. The independent training check above
retains its own pass/fail result.

```bash
python -m flash_residuals.benchmarks.verify_parity --methods mhc,simplehc --shared-weights
```

## Reproduce the single point

```bash
python -m flash_residuals.benchmarks.bench_e2e --batch-size 8 \
    --methods dense,hc_torch,hc,hc_fast,mhc_torch,mhc_fast,simplehc_torch,simplehc_fast,attnres_torch,attnres_fast,msar_torch,msar_fast,butterfly_res_torch,butterfly_res_fast,gated_torch,gated_fast,single_pass_mhc_torch,single_pass_mhc_fast,mq_attnres_torch,mq_attnres_fast \
    --out-json single.json
python -m flash_residuals.benchmarks.plot_leaderboard --sync-benchmark single.json \
    --markdown --out leaderboard_pareto.png
```

`--sync-benchmark` replaces timing entries together. Missing methods lose old timings so
different Dense baselines cannot get mixed. The plot pairs these times with the
independent quality measurements in [leaderboard.json](leaderboard.json).
The current board uses independent `final_bpb` and `weighted_core` from [Dense scoring](https://interactive-active-ai.github.io/NextTransformer/docs/results/scoring/).
It keeps `val_bpb` (periodic) and `core` (equal weight) for historical comparisons.
Archived reports retain their original definitions. Bundled plots work standalone.
To refresh quality from the NextTransformer checkout, run from its root with
`--sync-nextt-results results/runs` to read the frozen weight file. Only complete,
matching protocol records at the expected step are accepted. Use `--write-json` to persist
changes to a writable leaderboard file selected with `--leaderboard`.

## Check memory at smaller batch sizes

The [B=4](measurements/batch4.json), [B=2](measurements/batch2.json) and [B=1](measurements/batch1.json) measurements use
the same `sm_80` setup and a new Dense measurement at each batch size.

```bash
for batch in 4 2 1; do
    python -m flash_residuals.benchmarks.bench_e2e --batch-size "$batch" \
        --methods dense,msar_torch,msar_fast,butterfly_res_torch,butterfly_res_fast \
        --out-json "batch$batch.json"
done
```

## Reproduce the batch figures

With the `plots` extra installed, run this command from the repository root
to reproduce both `sm_90` figures on CPU.

```bash
python -m flash_residuals.benchmarks.plot_overhead \
    --batch-json flash_residuals/benchmarks/measurements/batch_sm90.json \
    --out-dir flash_residuals/assets
```

The [batch sweep](measurements/batch_sm90.json) supplies all step times.
The Pareto chart pairs the largest batch with the official CORE-22 scores
from [the leaderboard](leaderboard.json). Hollow markers show naive PyTorch
times and filled markers show optimized overhead relative to Dense. The batch
chart compares Dense with each family's naive and optimized step times
on a shared millisecond scale. Both figures mark out-of-memory runs as OOM.
To plot a new sweep, pass its JSON and choose a separate output directory.

## Reproduce the scaling figure

```bash
methods=dense,simplehc_torch,simplehc_fast,mhc_torch,mhc_fast
python -m flash_residuals.benchmarks.bench_e2e --sweep hidden --methods "$methods" --out-json hidden.json
python -m flash_residuals.benchmarks.bench_e2e --sweep depth --width 1536 --batch-size 4 \
    --methods "$methods" --out-json depth.json
python -m flash_residuals.benchmarks.plot_overhead --hidden-json hidden.json \
    --depth-json depth.json --out e2e_overhead_scaling.png
```

## Add a residual family

Follow the [operator submission protocol](../CONTRIBUTING.md) for the evidence each claim needs.

1. Register both backends in `BenchmarkTransformerLM` and the pair in `verify_parity.PARITY_PAIRS`.
2. Check CPU fallback, CUDA forward and backward, graph replay and short-run training.
3. Measure both backends and Dense together. Include the shape, software, GPU capability,
   memory capacity, warmup count and timed step count. Keep the raw benchmark JSON.
4. Use the same method ID for quality and efficiency when an official quality run exists.
   Leave quality blank otherwise. Regenerate the plots and Markdown table from the measurements.

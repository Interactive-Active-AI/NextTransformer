# Benchmarking Flash Residuals

Run these commands from a checkout or install the standalone package with
`pip install './flash_residuals[triton,plots]'`. The benchmark model only imports PyTorch
and Flash Residuals. Plotting uses Matplotlib. CUDA is required for timings and training parity.

## Choose a hardware profile

- [`sm_90` contributor report](reports/sm90.md` (Hopper `sm_90`, preserved untouched) and `reports/sm80.md` (Ampere 8× sm_80 GPUs `sm_80` Phase II+ report; raw JSONs in `measurements/wbs*.json`)) preserves the original width and depth
  tables, the short training results and the [submitted leaderboard](reports/sm90.json).
  The submitted timings apply to the original kernels.
- [`sm_80` maintainer results](../README.md#hardware-and-training-speed) include
  [paired timings](measurements/single.json) on the revised implementation.
  The reproduction commands below target this standalone setup.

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
baseline, mean latency and peak memory. The main three files use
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
The [observed results](../README.md#numerical-agreement) include an independent mHC loss
deviation above tolerance on `sm_80`. This short check does not establish
long-run convergence or downstream quality.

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
    --methods dense,simplehc_torch,simplehc_fast,mhc_torch,mhc_fast,hc_torch,hc_fast,attnres_torch,attnres_fast,msar_torch,msar_fast,butterfly_res_torch,butterfly_res_fast \
    --out-json single.json
python -m flash_residuals.benchmarks.plot_leaderboard --sync-benchmark single.json \
    --markdown --out leaderboard_pareto.png
```

`--sync-benchmark` replaces timing entries together. Missing methods lose old timings so
different Dense baselines cannot get mixed. The plot pairs these times with the
independent quality measurements in [leaderboard.json](leaderboard.json).
To refresh quality in a checkout, add `--sync-nextt-results results/runs`. Only complete,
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

1. Register both backends in `BenchmarkTransformerLM` and the pair in `verify_parity.PARITY_PAIRS`.
2. Check CPU fallback, CUDA forward and backward, graph replay and short-run training.
3. Measure both backends and Dense together. Include the shape, software, GPU capability,
   memory capacity, warmup count and timed step count. Keep the raw benchmark JSON.
4. Use the same method ID for quality and efficiency when an official quality run exists.
   Leave quality blank otherwise. Regenerate the plots and Markdown table from the measurements.

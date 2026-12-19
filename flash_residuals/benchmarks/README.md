# Flash Residuals Benchmarks & Parity Suite

Standalone, framework-agnostic benchmarking and end-to-end training parity suite for
`flash_residuals`. Zero dependency on `nexttransformer` or any external training repo: every
residual family (`dense`, `hc`, `mhc`, `simplehc`, and future families) is evaluated inside the
same minimal BF16 Transformer (`model.py`) under identical conditions.

## Directory layout

| File | Purpose |
|---|---|
| `model.py` | Minimal standalone `BenchmarkTransformerLM` (PyTorch SDPA + MLP + pluggable residual registry) |
| `bench_e2e.py` | End-to-end training step latency & peak VRAM benchmark (single-point, Hidden Size sweep, Depth sweep) |
| `verify_parity.py` | 50-step short-run training parity gate (`naive` vs `fast` with identical seed, data, and Fused AdamW) |
| `plot_overhead.py` | Dual-panel scaling plot generator from `bench_e2e.py` JSON outputs |
| `leaderboard.json` | Data-driven Quality-Efficiency leaderboard aligned with NextTransformer `methodId` keys |
| `plot_leaderboard.py` | Pareto leaderboard figure & Markdown table generator (optional NextTransformer sync) |

## Standard evaluation protocol

All benchmark and parity reports for `flash_residuals` PRs should follow this protocol so results
remain comparable across residual families and contributors:

1. **Precision & Optimizer**: `torch.amp.autocast("cuda", dtype=torch.bfloat16)` with FP32 master weights and `torch.optim.AdamW(..., fused=True)`.
2. **Execution Mode**: Pure eager PyTorch + Triton (`CUDAGraph=False`, `torch.compile=False`, `activation_checkpointing=False`) unless explicitly noted.
3. **Timing & Memory**: Warm up for `>= 3` steps, time `>= 6` steady-state full training steps (`zero_grad + forward + backward + AdamW.step`) with `torch.cuda.Event` + `torch.cuda.synchronize()`, and record `torch.cuda.max_memory_allocated()`.
4. **Environment Disclosure**: Report GPU capability (e.g., `sm_90`), memory capacity, CUDA / PyTorch / Triton versions, and exact `(D, L, B, T, N, K)` shapes.

## Reproducing existing experiments

### 1. Operator unit tests (CPU CI + CUDA + CUDAGraph)

```bash
# Pure-CPU CI fallback check
CUDA_VISIBLE_DEVICES= pytest -q flash_residuals/tests/ tests/test_flash_residuals_compat.py

# Full CUDA parity + CUDAGraph check
pytest -q flash_residuals/tests/
```

### 2. Short-run end-to-end training parity (50 steps)

```bash
python -m flash_residuals.benchmarks.verify_parity     --methods mhc,simplehc     --steps 50 --width 1536 --layers 23 --batch-size 2 --seq-len 1024 --lr 3e-4
```

Exits with code `0` if both `loss` (`max_loss_rel <= 1e-3`) and `grad_norm`
(`max_gnorm_rel <= 1e-2`) stay aligned across all 50 optimizer steps; exits non-zero otherwise.
*(For strict long-horizon convergence equivalence, run larger global batch sizes such as `128-256`
over `~5k` training steps.)*

### 3. End-to-end Hidden Size & Depth sweeps + scaling figure

```bash
# Hidden Size sweep: D in {1024, 1536, 2048, 3072, 4096}
python -m flash_residuals.benchmarks.bench_e2e     --sweep hidden     --methods dense,simplehc_torch,simplehc_fast,mhc_torch,mhc_fast     --out-json /tmp/hidden_sweep.json

# Depth sweep: L in {8, 16, 24, 32, 40, 48} at D=1536, B=4, T=2048
python -m flash_residuals.benchmarks.bench_e2e     --sweep depth --width 1536 --batch-size 4     --methods dense,simplehc_fast,mhc_fast     --out-json /tmp/depth_sweep.json

# Generate dual-panel overhead scaling plot
python -m flash_residuals.benchmarks.plot_overhead     --hidden-json /tmp/hidden_sweep.json     --depth-json /tmp/depth_sweep.json     --methods mhc_fast,simplehc_fast     --out flash_residuals/assets/e2e_overhead_scaling.png
```

### 4. Quick single-point check

```bash
python -m flash_residuals.benchmarks.bench_e2e     --width 1536 --layers 23 --batch-size 4 --seq-len 2048     --methods dense,simplehc_fast,mhc_fast
```

### 5. Quality-Efficiency Pareto Leaderboard

```bash
# Standalone (reads bundled leaderboard.json)
python -m flash_residuals.benchmarks.plot_leaderboard \
    --out flash_residuals/assets/leaderboard_pareto.png --markdown

# Inside a NextTransformer checkout (syncs latest official 49B Val BPB & CORE scores)
python -m flash_residuals.benchmarks.plot_leaderboard \
    --sync-nextt-results results/runs --write-json \
    --out flash_residuals/assets/leaderboard_pareto.png --markdown
```

## Adding a new residual family

To onboard a new operator family (e.g., `ihc`, `more`, `attnres`, `butterfly_res`) into this suite:

1. Register `<family>_torch` and `<family>_fast` in `BenchmarkTransformerLM` (`model.py`).
2. Add `"<family>": ("<family>_torch", "<family>_fast")` to `PARITY_PAIRS` in `verify_parity.py`.
3. Run the 3 verification gates (unit tests + 50-step `verify_parity.py` + `bench_e2e.py` sweeps).
4. Update your method entry in `benchmarks/leaderboard.json`, run `plot_leaderboard.py`, and include the updated Pareto figure and tables in your PR.

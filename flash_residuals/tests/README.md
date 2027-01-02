# Flash Residuals tests

From the repository root, run `python -m pytest -q flash_residuals/tests`.
Set `CUDA_VISIBLE_DEVICES=` to run CPU checks only. For a focused run,
give pytest a directory or file from the table.

| Directory | Checks |
|---|---|
| [ops/](ops/) | Public CPU and CUDA operators, gradient parity, checkpointing and edge cases |
| [depth/](depth/) | AttnRes and MSAR depth reads, layouts, grouped queries and replay |
| [dispatch/](dispatch/) | Kernel selection, optional Triton support and CUDA graph capture |
| [benchmarks/](benchmarks/) | Timings, leaderboard consistency, plots and profiling summaries |

The iHC, residual edge and benchmark checks used in [PR #148](https://github.com/Interactive-Active-AI/NextTransformer/pull/148) now run with

```bash
python -m pytest -q flash_residuals/tests/dispatch/test_ihc_dispatch.py \
    flash_residuals/tests/ops/test_residual_edges.py \
    flash_residuals/tests/benchmarks/test_benchmarks.py
```

The parent project's [compatibility](../../tests/test_flash_residuals_compat.py)
and [integration](../../tests/test_flash_residuals_integration.py) tests run separately.

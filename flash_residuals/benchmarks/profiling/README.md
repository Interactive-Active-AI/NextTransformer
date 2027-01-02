# Profiling depth reads

Run each CUDA diagnostic in a fresh process with PyTorch and Triton installed.
The examples use Block MSAR. Use the [benchmark guide](../README.md) to compare
training parity and end-to-end speed.

```bash
tools=flash_residuals.benchmarks.profiling
out=runs/flash-profile
python -m "$tools.profile_depth" msar_fast --trace 0 --output "$out/timings.json"
python -m "$tools.profile_depth_storage" msar_fast --output "$out/storage.json"
python -m "$tools.check_msar_projection" --output "$out/projection.json"
```

- `profile_depth` times the forward pass, backward pass and optimizer before adding trace hooks. Use `--trace 1` with Nsight Systems and CUDA/NVTX tracing to capture one additional step inside the CUDA profiler API range.
- `profile_depth_storage` groups live CUDA allocations at the loss and reports the peak across the step. The labeled allocations cover only the tracked residual state.
- `check_msar_projection` compares the packed four-term input gradient with a BF16 matrix multiplication on the same device.

To summarize a trace, export the Nsight Systems capture as SQLite. Add
`--counters` with a matching Nsight Compute raw CSV for device memory traffic.

```bash
python -m flash_residuals.benchmarks.profiling.summarize_depth_profile \
    runs/flash-profile/trace.sqlite --output runs/flash-profile/summary.json
```

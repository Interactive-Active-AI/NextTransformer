# Flash Residuals

Efficient, memory-aware kernels and reference implementations for modern residual connections.

`flash_residuals` consolidates the residual-connection operators developed in
[NextTransformer](https://github.com/Interactive-Active-AI/NextTransformer) into a standalone
PyTorch/Triton package so Dense, MoE, and external PyTorch models can share the same tested
implementations without importing the NextTransformer training framework.

## Operator coverage

| Family | Location | Triton kernels | Pure-PyTorch reference | Mode |
|---|---|---|---|---|
| Common | `flash_residuals.ops.common` | `RMSNorm` + ATen-order primitives | `rms_norm_ref` | Bit-exact (`exact`) |
| Base residual | `flash_residuals.ops.base` | `ResidualMix`, `AddNorm`, `MixNorm`, `AddMixNorm`, `GradSum`, `ValueResidual` | `residual_mix_ref`, `add_norm_ref`, `mix_norm_ref`, `add_mix_norm_ref`, `value_residual_ref` | Bit-exact (`exact`) |
| Hyper-Connections (HC) | `flash_residuals.ops.hc` | `NormDualProj`, `HcReadMix`, `HyperWrite` | `hc_read_ref`, `hc_write_ref` | Bit-exact (`exact`) |
| Manifold HC (mHC) | `flash_residuals.ops.mhc` | `SinkhornKnopp`, `NormProj`, `MhcGatingSinkhorn`, `MhcReadMix`, `HyperWrite`; fast BF16-parity `mhc_read_pre_norm`, `mhc_mix_write`, `mhc_mix_write_sum` | `sinkhorn_knopp_ref`, `mhc_maps_ref`, `mhc_read_ref`, `mhc_write_ref` | Bit-exact (`exact=True`) & BF16 parity (`exact=False`) |
| Attention Residuals | `flash_residuals.ops.attnres` | `DepthWeights`, `DepthMix` | `depth_attention_ref` | Bit-exact (`exact`) |
| MSAR | `flash_residuals.ops.msar` | Causal K4/8/12 `temporal`, fused `completed_values` | `temporal_ref`, `completed_read_ref`, `source_key`, `merge_partial` | CUDA parity |
| ButterflyRes | `flash_residuals.ops.butterfly_res` | `read_stats`, `read_reduce`, `write_stats`, `bf_write_nextstats` | `butterfly_so8`, `butterfly_*_ref` | CUDA parity |
| SimpleHC | `flash_residuals.ops.simplehc` | Planned (Phase II) | `simplehc_group_gates_ref`, `simplehc_group_read_base_ref`, `simplehc_sublayer_input_ref`, `simplehc_group_write_ref` | Reference |
| iHC (Hy4) | `flash_residuals.ops.ihc` | Planned (Phase II) | `ihc_read_ref`, `ihc_write_ref` | Reference |
| MoRE | `flash_residuals.ops.more` | Planned (Phase II) | `more_group_offsets_ref`, `more_group_read_ref`, `more_group_write_ref` | Reference |

## Quick usage

```python
from flash_residuals import HyperConnection, ManifoldHyperConnection, AttentionResidualRead
from flash_residuals.ops import sinkhorn_knopp, depth_attention, hc_read, hc_write
```

Every functional entry point accepts `fused=None` (auto-dispatch to Triton on eligible CUDA
tensors with clean fallback to the reference implementation), `fused=False` (force PyTorch
reference), or `fused=True` (require Triton).

### Fast mHC (BF16 parity, fused pre-RMSNorm & deferred mixing)

To eliminate redundant `4D`-wide HBM traffic, the fast mHC path fuses parameterless sublayer
pre-RMSNorm into `read_pre_norm` and defers `H_res @ streams` into `mix_write` (fusing
`H_res @ streams + H_post * out` in a single pass, and fusing the final stream sum in
`mix_write_sum`). Sublayers called with `nh` must omit their own pre-RMSNorm.

```python
from flash_residuals.modules.mhc import ManifoldHyperConnection

# Build one ManifoldHyperConnection per sublayer (Attention / MLP)
mhc_layers = [ManifoldHyperConnection(width=1536, streams=4, index=k).cuda() for k in range(num_sublayers)]

# Expand input x [B, T, D] -> [B, T, N, D] (stride-0 view, zero copy)
streams = x[:, :, None, :].expand(-1, -1, 4, -1)
for k, mhc in enumerate(mhc_layers):
    nh, state, weights = mhc.read_pre_norm(streams)       # fused RMSNorm + Sinkhorn + H_pre @ streams + pre-RMSNorm
    out = sublayers[k](nh)                                # sublayer without pre-RMSNorm
    if k + 1 < len(mhc_layers):
        streams = mhc.mix_write(state, out, weights)      # fused H_res @ streams + H_post * out
    else:
        hidden = mhc.mix_write_sum(state, out, weights)   # fused final write + sum(dim=2) -> BF16 [B, T, D]
```

Existing `mhc.read(..., exact=True)` / `mhc.write(..., exact=True)` bit-exact APIs remain
unchanged; pass `exact=False` to opt into the BF16-parity fast path with the original interface.

## Benchmarks (End-to-End Training Step)

**Benchmark configuration:**
- **Hardware & Precision**: Single 80GB GPU (`sm_90`), `torch.amp.autocast("cuda", dtype=torch.bfloat16)`, FP32 master weights, `torch.optim.AdamW(..., fused=True)`.
- **Execution Mode**: Pure eager PyTorch + Triton (no `CUDAGraph`, no `torch.compile`), `activation_checkpointing=False`.
- **Model Setup**: Transformer with `T=2048`, `head_dim=128`, `mlp_width=4D`, `N=4` residual streams; `L=23` for `D=1024..3072` (`B=8/8/6/4`), `L=16, B=2` for `D=4096`. All baselines share identical backbone speedups so residual kernels are the sole variable.
- **Metric**: Steady-state full training step (`zero_grad + forward + backward + AdamW.step`), averaged after warmup via `torch.cuda.Event`, and peak allocated VRAM.

| Hidden Size `D` | Params | `dense_full` | mHC PyTorch | **mHC Fast (Triton)** | Speedup vs PyTorch | Peak VRAM (`Dense / Torch / Fast`) |
|---:|---:|---:|---:|---:|---:|---:|
| `1024` | 0.76B | `89.4 ms` | `451.7 ms` (`+405.3%`) | **`114.2 ms` (`+27.63%`)** | **`3.96x`** | `22.2 / 43.7 / 28.1 GiB` |
| `1536` | 1.36B | `156.7 ms` | `643.2 ms` (`+310.5%`) | **`188.2 ms` (`+20.27%`)** | **`3.42x`** | `35.1 / 63.1 / 43.9 GiB` |
| `2048` | 2.10B | `189.5 ms` | `667.3 ms` (`+252.1%`) | **`221.0 ms` (`+16.53%`)** | **`3.02x`** | `42.6 / 68.6 / 51.5 GiB` |
| `3072` | 4.01B | `267.9 ms` | `OOM (>80 GiB)` | **`300.5 ms` (`+12.20%`)** | **Fits in 80 GiB** | `63.9 / OOM / 72.7 GiB` |
| `4096` | 4.56B | `187.9 ms` | `OOM (>80 GiB)` | **`204.6 ms` (`+9.05%`)** | **Fits in 80 GiB** | `65.5 / OOM / 65.9 GiB` |

## Verification & Parity Standards

Every accelerated kernel family in `flash_residuals` is validated across three gates before merge:

1. **Public & Static Checks**: `python -m nexttransformer.checks.public` (`no findings`), standalone package compatibility (`tests/test_flash_residuals_compat.py`), and pure-CPU CI fallback tests (`CUDA_VISIBLE_DEVICES=`).
2. **Operator Unit Parity (CPU + CUDA + CUDAGraph)**: Forward/backward numerical parity against `naive.py` across multiple shapes (`N=2/4/8`, `D=256/1536`), FP32/BF16 weights, partial gradients, and CUDA Graph capture/replay.
3. **Short-Run End-to-End Training Parity (50 steps)**: Identical seed and data (`D=1536, L=23, B=2, T=1024, lr=3e-4`, BF16 + Fused AdamW):
   - **mHC (`naive` vs `fast`)**: Step 1 `|Δloss| = 0.00e+00`, Step 50 `|Δloss| = 7.63e-6` (`rel = 1.22e-6`), `grad_norm` relative diff `<= 3.0e-4` across all 50 steps.
   - *Note*: The 50-step small-batch run validates forward/backward numerical parity and optimization stability. Strict long-horizon convergence equivalence should be verified with larger global batch sizes (e.g., 128–256) over ~5k training steps.

## Installation

Inside a NextTransformer checkout, `flash_residuals` is directly importable from the repository
root. To install it standalone in another project:

```bash
pip install ./flash_residuals
```

## Testing

```bash
pytest flash_residuals/tests
```

CPU tests validate every reference operator and module; CUDA tests automatically run when a GPU
and Triton are available and verify bit-exact / numerical parity against the pure-PyTorch
references.

## Provenance and licenses

Original authorship, commit history, and third-party notices (including the NVIDIA BSD-3-Clause
license for the K4/8/12 causal temporal convolution kernels) are recorded in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

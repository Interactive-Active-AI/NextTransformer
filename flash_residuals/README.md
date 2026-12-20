# Flash Residuals

Standalone PyTorch operators and Triton kernels for residual connections. Each family
has a PyTorch reference you can run on CPU. The accelerated mHC and SimpleHC paths
fuse pre-normalization, stream mixing and the final readout.

The new fused BF16 mHC path is experimental. See [numerical agreement](#numerical-agreement)
for the independent training check and the shared-weight diagnostic.

## Quality and training cost

In the [standalone benchmark](benchmarks/measurements/single.json), a Dense training step took
**468.45 ms**. SimpleHC went from 655.67 to **496.89 ms**
and mHC from 1047.09 to **557.43 ms** with the fused kernels.
Each timing uses one 80 GB-class `sm_80` GPU, BF16, fused AdamW and the same
`BenchmarkTransformerLM` backbone (D=1536, L=23, B=8, T=2048, 751,828,992 Dense parameters).

![Reference quality and standalone training overhead by residual family](assets/leaderboard_pareto.png)

| Method (`methodId`) | 49B CORE-22 (↑) | 49B Val BPB (↓) | PyTorch overhead | Triton overhead | Triton peak | Implementation |
|---|---:|---:|---:|---:|---:|---|
| Dense (`dense_full`) | 33.10 | 0.6672 | 0.00% | 0.00% | 40.8 GiB | Baseline |
| mHC (`mhc`) | 35.33 (+2.23) | 0.6617 | +123.52% | **+18.99%** | 49.6 GiB | Experimental BF16 |
| SimpleHC (`simplehc`) | 35.11 (+2.02) | 0.6628 | +39.97% | **+6.07%** | 43.0 GiB | Fused BF16 |
| HC (`hc`) | 35.09 (+2.00) | 0.6644 | +131.14% | **+113.55%** | 60.4 GiB | Initial Triton |
| iHC (Hy4) (`ihc`) | - | - | - | - | - | Reference only |
| AttnRes (`attnres`) | 34.00 (+0.90) | 0.6630 | +39.03% | **+21.71%** | 45.3 GiB | Initial Triton |
| MSAR (`msar`) | 36.75 (+3.65) | 0.6610 | OOM | OOM | - | Initial Triton |
| ButterflyRes (`butterfly_res`) | 36.76 (+3.66) | 0.6554 | OOM | **+105.95%** | 70.8 GiB | Initial Triton |

The two axes come from **separate experiments** joined by `methodId`.

- **Quality** comes from [NextTransformer's official runs](../results/runs/) at step 46,875
  (49.152B tokens, `reference-v1`). These scores describe the original methods.
- **Overhead** is `100 × (method_ms / dense_ms − 1)` within one benchmark run.
  Peak memory is the maximum allocated by PyTorch. OOM means that run exhausted available
  GPU memory. A dash means no measurement is available.

The [benchmark guide](benchmarks/README.md) explains how to refresh the
[leaderboard](benchmarks/leaderboard.json) and reproduce the figures.

## Operator coverage

| Family | Location | Optimization Status | Triton kernels | Pure-PyTorch reference | Mode |
|---|---|---|---|---|---|
| Common | `flash_residuals.ops.common` | Baseline primitive | `RMSNorm` + ATen-order primitives | `rms_norm_ref` | Bit-exact (`exact`) |
| Base residual | `flash_residuals.ops.base` | Baseline primitive | `ResidualMix`, `AddNorm`, `MixNorm`, `AddMixNorm`, `GradSum`, `ValueResidual` | `residual_mix_ref`, `add_norm_ref`, `mix_norm_ref`, `add_mix_norm_ref`, `value_residual_ref` | Bit-exact (`exact`) |
| Manifold HC (mHC) | `flash_residuals.ops.mhc` | Fused BF16 | `SinkhornKnopp`, `NormProj`, `MhcGatingSinkhorn`, `MhcReadMix`, `HyperWrite`, fast BF16 `mhc_read_pre_norm`, `mhc_mix_write`, `mhc_mix_write_sum` | `sinkhorn_knopp_ref`, `mhc_maps_ref`, `mhc_read_ref`, `mhc_write_ref` | Bit-exact (`exact=True`) & experimental BF16 (`exact=False`) |
| SimpleHC | `flash_residuals.ops.simplehc` | Fused BF16 | `simplehc_group_prepare`, `simplehc_corr_norm`, `simplehc_group_write_fused`, `simplehc_group_write_and_prepare_next`, `simplehc_group_write_sum` | `simplehc_group_gates_ref`, `simplehc_group_read_base_ref`, `simplehc_sublayer_input_ref`, `simplehc_group_write_ref` | Fused BF16 & Reference |
| Hyper-Connections (HC) | `flash_residuals.ops.hc` | Initial Triton | `NormDualProj`, `HcReadMix`, `HyperWrite` | `hc_read_ref`, `hc_write_ref` | Bit-exact (`exact`) |
| Attention Residuals | `flash_residuals.ops.attnres` | Initial Triton | `DepthWeights`, `DepthMix` | `depth_attention_ref` | Bit-exact (`exact`) |
| MSAR | `flash_residuals.ops.msar` | Initial Triton | Causal K4/8/12 `temporal`, fused `completed_values` | `temporal_ref`, `completed_read_ref`, `source_key`, `merge_partial` | CUDA parity |
| ButterflyRes | `flash_residuals.ops.butterfly_res` | Initial Triton | `read_stats`, `read_reduce`, `write_stats`, `bf_write_nextstats` | `butterfly_so8`, `butterfly_*_ref` | CUDA parity |
| iHC (Hy4) | `flash_residuals.ops.ihc` | Reference only (Planned) | Planned (Phase II) | `ihc_read_ref`, `ihc_write_ref` | Reference |
| MoRE | `flash_residuals.ops.more` | Reference only (Planned) | Planned (Phase II) | `more_group_offsets_ref`, `more_group_read_ref`, `more_group_write_ref` | Reference |

## Quick usage

```python
from flash_residuals import HyperConnection, ManifoldHyperConnection, AttentionResidualRead
from flash_residuals.ops import sinkhorn_knopp, depth_attention, hc_read, hc_write
```

At dispatch points, use `fused=None` (auto-dispatch to Triton on eligible CUDA
tensors with clean fallback to the reference implementation), `fused=False` (force PyTorch
reference), or `fused=True` (require Triton).

### Fast mHC (experimental BF16, fused pre-RMSNorm & deferred mixing)

To eliminate redundant `4D`-wide HBM traffic, the fast mHC path fuses parameterless sublayer
pre-RMSNorm into `read_pre_norm` and defers `H_res @ streams` into `mix_write` (fusing
`H_res @ streams + H_post * out` in a single pass, and fusing the final stream sum in
`mix_write_sum`). Sublayers called with `nh` must omit their own pre-RMSNorm.

```python
from flash_residuals.modules.mhc import ManifoldHyperConnection

# Build one ManifoldHyperConnection per sublayer (Attention / MLP)
mhc_layers = [ManifoldHyperConnection(width=1536, streams=4, index=k).cuda() for k in range(len(sublayers))]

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
unchanged. Pass `exact=False` to opt into the BF16 fast path with the original interface.

### Fast SimpleHC (BF16, grouped pre-RMSNorm & cross-group boundary fusion)

SimpleHC shares gates across `K` consecutive sublayers (default `K=4`, with remainder groups
such as `K=2` handled automatically) and uses identity transitions (`H_res = I`).

The high-level helper accepts BF16 sublayer outputs on the active CUDA device. It handles
initial stream broadcast, cross-group fusion and the final stream sum. Set `fused=False`
when sublayers return another dtype.

```python
from flash_residuals.modules.simplehc import SimpleHCGroupGates, apply_simplehc_groups_prenormed
from flash_residuals.ops.simplehc import simplehc_group_sizes

# Example: 23-layer Transformer (46 sublayers) -> groups of [4, 4, ..., 4, 2]
groups = [SimpleHCGroupGates(width=1536, streams=4, size=s).cuda() for s in simplehc_group_sizes(46, 4)]
# `sublayers` is a flat list of 46 callables `fn(rms_norm(h)) -> out` (without internal pre-RMSNorm)
hidden = apply_simplehc_groups_prenormed(groups, x, sublayers)  # x: [B, T, D] -> hidden: [B, T, D]
```

<details>
<summary>Low-level interface for custom forward loops</summary>


```python
from flash_residuals.ops.simplehc import (
    simplehc_group_prepare,
    simplehc_corr_norm,
    simplehc_group_write_and_prepare_next,
    simplehc_group_write_sum,
)

nh0, state = simplehc_group_prepare(x, groups[0].projection, groups[0].alpha, groups[0].bias, groups[0].size)
k = 0
for gi, gates in enumerate(groups):
    outputs = []
    for a in range(gates.size):
        h_norm = nh0 if a == 0 else simplehc_corr_norm(state, a, outputs)
        outputs.append(sublayers[k](h_norm))
        k += 1
    if gi + 1 < len(groups):
        nxt = groups[gi + 1]
        nh0, state = simplehc_group_write_and_prepare_next(
            state, outputs, nxt.projection, nxt.alpha, nxt.bias, nxt.size
        )
    else:
        hidden = simplehc_group_write_sum(state, outputs)
```

</details>

## Scaling with width and depth

![Step overhead at five widths and six depths](assets/e2e_overhead_scaling.png)

Each row reports the mean step time in milliseconds after three warmups and six timed steps.
Each sweep times its own Dense baseline. All models use T=2048, head dimension 128 and MLP width 4D.
mHC and SimpleHC have four streams. SimpleHC groups four consecutive sublayers when possible.

<details>
<summary>Width sweep and batch sizes</summary>

| D | L | B | Dense params | Dense | mHC Torch | mHC Triton | SimpleHC Torch | SimpleHC Triton |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 23 | 8 | 0.36B | 261.17 | 683.35 (+161.6%) | 322.85 (+23.6%) | 389.71 (+49.2%) | 280.53 (+7.4%) |
| 1536 | 23 | 8 | 0.75B | 470.46 | 1051.31 (+123.5%) | 558.25 (+18.7%) | 656.59 (+39.6%) | 497.88 (+5.8%) |
| 2048 | 23 | 6 | 1.29B | 564.55 | 1139.26 (+101.8%) | 646.44 (+14.5%) | 748.68 (+32.6%) | 589.86 (+4.5%) |
| 3072 | 23 | 4 | 2.81B | 759.46 | OOM | 848.47 (+11.7%) | 941.61 (+24.0%) | 785.76 (+3.5%) |
| 4096 | 16 | 2 | 3.49B | 483.20 | 762.46 (+57.8%) | 523.92 (+8.4%) | 565.56 (+17.0%) | 494.72 (+2.4%) |

[Timings and peak memory](benchmarks/measurements/hidden.json)

</details>

<details>
<summary>Depth sweep at D=1536 and B=4</summary>

| D | L | B | Dense params | Dense | mHC Torch | mHC Triton | SimpleHC Torch | SimpleHC Triton |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1536 | 8 | 4 | 0.33B | 98.34 | 217.35 (+121.0%) | 116.96 (+18.9%) | 132.39 (+34.6%) | 103.34 (+5.1%) |
| 1536 | 16 | 4 | 0.55B | 179.58 | 416.06 (+131.7%) | 216.97 (+20.8%) | 246.64 (+37.3%) | 190.50 (+6.1%) |
| 1536 | 24 | 4 | 0.78B | 261.36 | 614.99 (+135.3%) | 316.45 (+21.1%) | 360.89 (+38.1%) | 277.79 (+6.3%) |
| 1536 | 32 | 4 | 1.01B | 343.14 | 813.81 (+137.2%) | 416.31 (+21.3%) | 475.21 (+38.5%) | 365.33 (+6.5%) |
| 1536 | 40 | 4 | 1.23B | 424.41 | 1012.65 (+138.6%) | 515.47 (+21.5%) | 589.56 (+38.9%) | 452.41 (+6.6%) |
| 1536 | 48 | 4 | 1.46B | 506.26 | 1211.30 (+139.3%) | 615.51 (+21.6%) | 703.76 (+39.0%) | 539.48 (+6.6%) |

[Timings and peak memory](benchmarks/measurements/depth.json)

</details>

## Numerical agreement

The [50-step check](benchmarks/README.md#check-the-implementations) compares the
fused BF16 paths against PyTorch on synthetic next-token prediction (D=1536, L=23, B=2,
T=1024). It flags any step with relative loss error above 0.1% or global gradient
norm error above 1%. The table shows the largest relative errors observed on `sm_80`.

| Method | Weight updates | Loss | Gradient norm | Result |
|---|---|---:|---:|---|
| SimpleHC | Independent | 0.0727% | 0.0422% | Pass |
| mHC | Independent | 0.453% | 0.141% | **Loss exceeds tolerance** |
| SimpleHC | Shared weights | 0.0125% | 0.0212% | Pass |
| mHC | Shared weights | 0.00439% | 0.00604% | Pass |

**The fused mHC path is experimental.** The two optimizers can follow different
trajectories. With deterministic reductions enabled, the independent mHC check
reproduced the same loss deviation across repeated runs. At the timing revision with atomic reductions,
separate trials fell on both sides of the loss threshold. Use the default
`mhc.read(..., exact=True)` and `mhc.write(..., exact=True)` for exact behavior.

The shared-weight diagnostic compares both implementations at each reference
optimizer step. It isolates local numerical differences. Only the independent runs
test how differences accumulate during training. Neither check measures downstream quality.

## Installation

Inside a NextTransformer checkout, `flash_residuals` is directly importable from the repository
root. To install it as a standalone package from the repository root, run

```bash
pip install ./flash_residuals
```

## Testing

```bash
python -m pytest -q flash_residuals/tests
```

CPU tests cover reference operators and modules. CUDA tests run when a GPU
and Triton are available and verify bit-exact / numerical parity against the pure-PyTorch
references.

## Provenance and licenses

Original authorship, commit history, and third-party notices (including the NVIDIA BSD-3-Clause
license for the K4/8/12 causal temporal convolution kernels) are recorded in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

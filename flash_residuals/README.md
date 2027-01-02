# Flash Residuals

Flash Residuals provides PyTorch reference implementations and fused Triton
and CUDA kernels for residual connections. The [standalone benchmark](benchmarks/README.md)
compares them on the same Transformer backbone. All reference paths run on CPU.

[Start in PyTorch](#quick-usage) · [Operator coverage](#operator-coverage) · [Submit an operator](CONTRIBUTING.md) · [Training results](benchmarks/reports/sm80.md)

## Find an implementation

| Goal | Directory |
|---|---|
| Call a function or inspect its reference | [ops/](ops/) by family, with shared building blocks in [ops/common/](ops/common/) |
| Add a trainable connection | [modules/](modules/) and [public exports](__init__.py) |
| Try a Dense or MoE plugin | [examples/plugins/](examples/plugins/) |
| Verify a change | [tests/](tests/) for operators, dispatch, depth reads and benchmark checks |
| Reproduce a figure or timing | [benchmarks/](benchmarks/) for commands, [measurements](benchmarks/measurements/) for inputs and [reports](benchmarks/reports/) for scope |

[23 short training comparisons](#numerical-agreement) passed the numerical checks.
[All nine paired timings](#training-on-one-a800-sm_80) on one SM80 GPU showed
lower step time and peak memory. Each result applies to the recorded setup.

## Operator coverage

| Family | Location | Optimization Status | Accelerated operators | Pure-PyTorch reference | Mode |
|---|---|---|---|---|---|
| Common | `flash_residuals.ops.common` | Baseline primitive | `RMSNorm` + ATen-order primitives | `rms_norm_ref` | Bit-exact (`exact`) |
| Base residual | `flash_residuals.ops.base` | Baseline primitive | `ResidualMix`, `AddNorm`, `MixNorm`, `AddMixNorm`, `GradSum`, `ValueResidual` | `residual_mix_ref`, `add_norm_ref`, `mix_norm_ref`, `add_mix_norm_ref`, `value_residual_ref` | Bit-exact (`exact`) |
| Manifold HC (mHC) | `flash_residuals.ops.mhc` | Fused BF16 | `SinkhornKnopp`, `NormProj`, `MhcGatingSinkhorn`, `MhcReadMix`, `HyperWrite`, fast BF16 `mhc_read_pre_norm`, `mhc_mix_write`, `mhc_mix_write_sum` | `sinkhorn_knopp_ref`, `mhc_maps_ref`, `mhc_read_ref`, `mhc_write_ref` | Bit-exact (`exact=True`) & BF16 (`exact=False`) |
| SimpleHC | `flash_residuals.ops.simplehc` | Fused BF16 | `simplehc_group_prepare`, `simplehc_corr_norm`, `simplehc_group_write_fused`, `simplehc_group_write_and_prepare_next`, `simplehc_group_write_sum` | `simplehc_group_gates_ref`, `simplehc_group_read_base_ref`, `simplehc_sublayer_input_ref`, `simplehc_group_write_ref` | Fused BF16 & Reference |
| Hyper-Connections (HC) | `flash_residuals.ops.hc` | Fused BF16 + Exact | Exact `NormDualProj`/`HcReadMix`/`HyperWrite` + deferred-mix `hc_read_pre_fast`/`hc_mix_write_fast` | `hc_read_ref`, `hc_write_ref` | Bit-exact (`exact`) & BF16 (`hc_fast`) |
| Attention Residuals | `flash_residuals.ops.attnres` | Fused BF16 | `DepthWeights`, `DepthMix`, `apply_groups` (grouped reads + pre-RMSNorm), `multi_query_depth_attention` | `depth_attention_ref`, `multi_query_depth_attention_ref` | Bit-exact (`exact`) & Grouped BF16 |
| MSAR | `flash_residuals.ops.msar` | Fused BF16 | `temporal` (causal K4/8/12), `completed_read_fused`, `merge_partial_fused`, `ordered_read`, `online_read` | `temporal_ref`, `completed_read_ref`, `source_key`, `merge_partial` | BF16 (Fast / Recompute) |
| ButterflyRes | `flash_residuals.ops.butterfly_res` | Deepened Triton | `triton_butterfly_{read_stats,read_reduce,write_stats,bf_write_nextstats,readout}` | `butterfly_so8`, `butterfly_*_ref` | CUDA parity |
| iHC (Hy4) | `flash_residuals.ops.ihc` | Fused BF16 | `ihc_read`, `ihc_write`, fast BF16 `ihc_read_pre_norm`, `ihc_write_and_read_pre_norm`, `ihc_write_sum` | `ihc_read_ref`, `ihc_write_ref` | Fused BF16 & Reference |
| MoRE | `flash_residuals.ops.more` | Fused BF16 | `more_group_read` (no `[B,T,N,D]` expansion), `more_group_write` | `more_group_offsets_ref`, `more_group_read_ref`, `more_group_write_ref` | Fused BF16 & Reference |
| Gated Residual (Qwen4 GR) | `flash_residuals.ops.gated` | Fused BF16 | `gated_read` (save/recompute gate), `gated_write` (4-stream RMSNorm + low-rank read + scalar write) | `gated_read_ref`, `gated_write_ref` | Fused BF16 (save/recomp) |
| Single-Pass mHC (DS V4.1) | `flash_residuals.ops.mhc.single_pass` | Fused BF16 | `single_pass_mhc_{init,step,final}` (explicit cross-layer weights) | `mode="ref"` | Fused BF16 (3-tier ablation) |
| Multi-Query Block AttnRes | `flash_residuals.ops.attnres.multi_query` | Fused BF16 | `multi_query_depth_attention` (`Q=1..8`, grouped queries, raw & Inkling-2 normalized values, zero saved keys) | `multi_query_depth_attention_ref` | Fused BF16 & Reference |
| xHC | `flash_residuals.ops.xhc` | Fused BF16 | `xhc_read` (16-stream), `xhc_sparse_write` (4-stream active) + causal K4/8/12 conv | `xhc_read_ref`, `xhc_sparse_write_ref` | Fused BF16 & Reference |
| ReZero & LayerScale | `flash_residuals.ops.scaled` | Fused BF16 | `scaled_residual_add`, `scaled_residual_add_norm` | `scaled_residual_add_ref`, `scaled_residual_add_norm_ref` | Fused BF16 & Reference |
| Research (6 families) | `flash_residuals.ops.research` | Reference + Fused | `mhc_lite_step`, `mhar_read`, `delta_attnres` (custom on-the-fly Triton), `dual_attnres_{read,write}`, `m3former_read`, `tphc_sharded_step` | `mhc_lite_maps_ref`, `mhar_read_ref`, `delta_attnres_ref`, `dual_attnres_read_ref`, `m3former_read_ref`, PyTorch shard simulation | Reference + Fused Triton |

## Quick usage

Fast mHC and SimpleHC reads use CUDA BF16 activations and 2, 4 or 8
streams. mHC supports widths divisible by 4 through 8192. SimpleHC supports
widths divisible by 64 through 4096 and group sizes 1–4.

```python
from flash_residuals import HyperConnection, ManifoldHyperConnection, AttentionResidualRead
from flash_residuals.ops import sinkhorn_knopp, depth_attention, hc_read, hc_write
```

At dispatch points, use `fused=None` (auto-dispatch to Triton on eligible CUDA
tensors with clean fallback to the reference implementation), `fused=False` (force PyTorch
reference), or `fused=True` (require Triton).

### Block AttnRes and Block MSAR

The [benchmark model](benchmarks/model.py) groups up to three Transformer
layers per block. Block AttnRes batches queries over completed sources,
then merges each result with the current block's running sum.

Block MSAR expands the embedding once. Each subsequent writer applies its
own causal filters of lengths 4, 8 and 12 to the **entire running sum**.
The raw sum and the three filtered streams feed depth attention. The
[SM90 kernels](ops/msar/kernels.cu) fuse live expansion, the online
softmax merge and HPre gating. `msar_fast` saves more activations for
backward. `msar_recompute_fast` reconstructs earlier reads to lower peak
memory.

The [dispatcher](ops/msar/fast_read.py) checks the shape, GPU and software
before using the specialized CUDA path. The measured device has 132 streaming
multiprocessors. See the [benchmark guide](benchmarks/README.md#block-attnres-and-block-msar)
for the PyTorch reference and accelerated method names.

### Fast mHC (BF16, fused pre-RMSNorm & deferred mixing)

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

### Fast iHC (BF16, cross-sublayer write+read fusion & pre-RMSNorm)

The fast iHC path fuses sublayer pre-RMSNorm into `ihc_read_pre_norm`, fuses
cross-sublayer write-back with the next sublayer's RMSNorm + gate projection in
`ihc_write_and_read_pre_norm`, and fuses the final stream reduction in `ihc_write_sum`.
All autograd functions are stateless and support `torch.use_deterministic_algorithms(True)`.

```python
from flash_residuals.modules.ihc import IdentityHyperConnection, apply_ihc_prenormed

# Build one IdentityHyperConnection per sublayer (Attention / MLP)
ihc_layers = [IdentityHyperConnection(width=1536, streams=4).cuda() for _ in range(len(sublayers))]
# `sublayers` is a flat list of callables `fn(rms_norm(h)) -> out` (without internal pre-RMSNorm)
hidden = apply_ihc_prenormed(ihc_layers, x, sublayers)  # x: [B, T, D] -> hidden: [B, T, D]
```

## Hardware and training speed

### Single-GPU training on `sm_90`

The [benchmark](benchmarks/bench_e2e.py) follows the training-step protocol
from [PR #135](https://github.com/Interactive-Active-AI/NextTransformer/pull/135).
All methods use the [same Transformer backbone](benchmarks/model.py) on one
80 GB `sm_90` GPU with D=1536, L=23, T=2048 and B=8.

HC, mHC, SimpleHC and Block MSAR use four streams. ButterflyRes uses eight.
SimpleHC groups up to four sublayers. Block AttnRes and Block MSAR use
blocks of up to three Transformer layers.

Each step clears gradients, runs the forward pass with BF16 autocast, runs
backward and updates FP32 weights with fused AdamW. Timings are the mean of
six steps after three warmups in eager mode. Each method’s [quality scores](benchmarks/leaderboard.json) come from separate
49.152B-token runs. All implementations of a method share its independent Final BPB
and [weighted CORE-22](https://interactive-active-ai.github.io/NextTransformer/docs/results/scoring/).
A faster kernel earns no new model score.

![CORE-22 versus step overhead at B=8 on sm_90. Arrows compare naive PyTorch and optimized implementations. The OOM column marks runs without a timing.](assets/leaderboard_pareto_sm90.png)

| Method | Final BPB ↓ | Weighted CORE-22 ↑ | Naive → Optimized (ms) | Speedup | Overhead | Peak (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 0.664460 | 35.215 | 215.36 | — | 0.00% | 40.88 |
| mHC | 0.658908 | 36.848 | 677.87 → 250.22 | 2.71× | +16.19% | 49.72 |
| SimpleHC | 0.660070 | 36.680 | 361.14 → 226.26 | 1.60× | +5.06% | 43.06 |
| HC | 0.661683 | 36.710 | 507.58 → 485.58 | 1.05× | +125.47% | 51.92 |
| Block AttnRes | 0.660217 | 35.670 | 328.21 → 235.81 | 1.39× | +9.50% | 43.48 |
| Block MSAR Fast | 0.658278 | 37.726 | OOM → 265.18 | — | +23.13% | 54.93 |
| Block MSAR Recompute | 0.658278 | 37.726 | OOM → 274.16 | — | +27.30% | 43.45 |
| ButterflyRes | 0.652595 | 38.121 | OOM → 508.92 | — | +136.31% | 70.46 |


**Speedup** is the naive PyTorch step time divided by the optimized step
time. **Overhead** is the percentage change in step time from Dense.
**Peak** reports the maximum GPU memory allocated by PyTorch for the
optimized run, including warmup. OOM means the run exhausted GPU memory
before timing completed. A dash indicates that no paired speedup is available.

#### Batch sweep on `sm_90`

The [batch sweep](benchmarks/measurements/batch_sm90.json) uses B=1, 2, 4, 6
and 8 with all other settings fixed. Each panel compares Dense, the naive
PyTorch reference and one optimized implementation. Labels above the hollow
bars give naive step times in ms.

![Dense, naive and optimized step times for six residual families at batch sizes 1, 2, 4, 6 and 8 on sm_90. OOM marks runs that exhausted GPU memory.](assets/batch_scaling_sm90.png)

<details>
<summary>Step time (ms) / peak allocated memory (GiB) for each implementation</summary>

| Method | Implementation | B=1 | B=2 | B=4 | B=6 | B=8 |
|---|---|---:|---:|---:|---:|---:|
| Dense | Baseline | 43.47 / 13.72 | 67.61 / 17.57 | 116.46 / 25.34 | 166.52 / 33.11 | 215.36 / 40.88 |
| mHC | Naive | 255.29 / 16.54 | 250.78 / 23.12 | 385.57 / 36.36 | 531.85 / 49.61 | 677.87 / 62.84 |
| mHC | Optimized | 51.89 / 14.89 | 80.16 / 19.83 | 136.78 / 29.79 | 194.72 / 39.77 | 250.22 / 49.72 |
| SimpleHC | Naive | 62.92 / 15.00 | 108.66 / 20.09 | 193.58 / 30.35 | 277.60 / 40.61 | 361.14 / 50.87 |
| SimpleHC | Optimized | 46.15 / 14.02 | 71.26 / 18.13 | 122.69 / 26.44 | 175.22 / 34.75 | 226.26 / 43.06 |
| HC | Naive | 89.83 / 17.22 | 151.80 / 24.61 | 269.22 / 39.41 | 389.11 / 54.22 | 507.58 / 69.04 |
| HC | Optimized | 80.63 / 15.10 | 143.63 / 20.32 | 257.87 / 30.85 | 373.09 / 41.39 | 485.58 / 51.92 |
| Block AttnRes | Naive | 66.77 / 14.28 | 103.46 / 18.68 | 179.24 / 27.55 | 254.78 / 36.43 | 328.21 / 45.31 |
| Block AttnRes | Optimized | 49.48 / 14.05 | 75.19 / 18.22 | 128.64 / 26.64 | 182.12 / 35.06 | 235.81 / 43.48 |
| Block MSAR | Naive | 203.67 / 25.74 | 365.13 / 41.65 | 690.22 / 73.47 | OOM | OOM |
| Block MSAR | Fast | 56.94 / 15.50 | 84.20 / 21.11 | 142.95 / 32.38 | 204.95 / 43.66 | 265.18 / 54.93 |
| Block MSAR | Recompute | 55.01 / 14.08 | 85.52 / 18.24 | 146.45 / 26.64 | 209.59 / 35.05 | 274.16 / 43.45 |
| ButterflyRes | Naive | 534.80 / 55.72 | OOM | OOM | OOM | OOM |
| ButterflyRes | Optimized | 120.59 / 17.55 | 162.78 / 25.05 | 272.56 / 40.19 | 398.27 / 55.38 | 508.92 / 70.46 |

</details>

<details>
<summary>Reproduce the batch sweep and 50-step training checks</summary>

Run from the repository root on a single GPU. This sweep used PyTorch 2.9.1,
CUDA 12.8 and Triton 3.5.1. The Dense model has 751,828,992 parameters.
The [benchmark](benchmarks/bench_e2e.py) uses CUDA events for timing and
`torch.cuda.max_memory_allocated()` for peak memory, including warmup.

```bash
methods=dense,mhc_torch,mhc_fast,simplehc_torch,simplehc_fast
methods+=,hc_torch,hc_fast,attnres_torch,attnres_fast
methods+=,msar_torch,msar_fast,msar_recompute_fast,butterfly_res_torch,butterfly_res_fast
python -m flash_residuals.benchmarks.bench_e2e --sweep batch --methods "$methods" --out-json sm90.json
python -m flash_residuals.benchmarks.plot_overhead --batch-json sm90.json
python -m flash_residuals.benchmarks.verify_parity --methods attnres,msar,msar_recompute --steps 50
```

To [regenerate the figures](benchmarks/README.md#reproduce-the-batch-figures)
without a GPU, use the bundled measurements. See [numerical agreement](#numerical-agreement)
for the training configuration and results.

</details>

<details>
<summary>Earlier reports on <code>sm_90</code> and <code>sm_80</code></summary>

The [original `sm_90` report](benchmarks/reports/sm90.md) and the
[maintainer's `sm_80` run](benchmarks/measurements/single.json) used
D=1536, L=23, B=8 and T=2048. The original width sweep used a 1.36B
Dense model (156.7 ms). The `sm_80` run used the 0.75B standalone model
(468.51 ms). Each speedup uses the reference in its own report.

The earlier standalone MSAR implementation copied the same running sum to all four streams.
The current benchmark applies each writer's causal filters to that sum,
matching the [training plugin](../nexttransformer/methods/msar/ops.py).

| Family | `sm_90` reported · Torch → Triton | Speedup | `sm_80` measured · Torch → Triton | Speedup |
|---|---:|---:|---:|---:|
| mHC | 643.2 → 188.2 | **3.42×** | 1048.42 → 558.03 | **1.88×** |
| SimpleHC | 373.7 → 163.9 | **2.28×** | 656.48 → 493.69 | **1.33×** |
| HC | OOM → 384.0 | — | 1083.32 → 819.63 | 1.32× |
| AttnRes | 420.93 → 315.83 | 1.33× | 652.21 → 571.29 | 1.14× |
| MSAR | OOM → OOM | — | OOM → OOM | — |
| ButterflyRes | OOM → OOM | — | OOM → 960.99 | — |

**Smaller batches on `sm_80`**. At D=1536, L=23 and T=2048, reducing the batch
let both MSAR implementations fit. Dense was not measured at B=6. Times are
milliseconds per step and the peak is PyTorch's allocated memory for the Triton run.

| Batch | Dense | Method | Torch → Triton | Speedup | Triton peak |
|---|---:|---|---:|---:|---:|
| [B=4](benchmarks/measurements/wbs4_deepened_kernels_sm80.json) | 238.28 | MSAR (Phase II deepened) | 1049.81 → **627.54** | **1.67×** | **43.7 GiB** |
| [B=6](benchmarks/measurements/wbs4_deepened_kernels_sm80.json) | — | MSAR (Phase II deepened) | OOM → **921.35** | — | **61.1 GiB** |
| [B=4](benchmarks/measurements/batch4.json) | 249.15 | ButterflyRes | OOM → 513.44 | — | 40.3 GiB |
| [B=2](benchmarks/measurements/batch2.json) | 140.01 | MSAR | 556.99 → 464.80 | 1.20× | 38.9 GiB |
| [B=2](benchmarks/measurements/batch2.json) | 140.01 | ButterflyRes | OOM → 284.41 | — | 25.1 GiB |
| [B=1](benchmarks/measurements/batch1.json) | 84.13 | MSAR | 304.93 → 256.79 | 1.19× | 24.3 GiB |
| [B=1](benchmarks/measurements/batch1.json) | 84.13 | ButterflyRes | 857.66 → 170.88 | 5.02× | 17.6 GiB |

</details>

## Reference quality and `sm_80` training cost

The [earlier measurements](benchmarks/measurements/single.json) use a single
80 GB `sm_80` GPU at D=1536, L=23, B=8 and T=2048.

<details>
<summary>View the earlier <code>sm_80</code> quality and cost comparison</summary>

![Earlier sm_80 reference quality and standalone training overhead by residual family](assets/leaderboard_pareto.png)

| Method (`methodId`) | Weighted CORE-22 (↑) | Final BPB (↓) | PyTorch overhead | Triton overhead | Triton peak | Implementation |
|---|---:|---:|---:|---:|---:|---|
| Dense (`dense_full`) | 35.22 | 0.6645 | 0.00% | 0.00% | 40.8 GiB | Baseline |
| mHC (`mhc`) | 36.85 (+1.63) | 0.6589 | +123.78% | **+19.11%** | 49.7 GiB | Fused BF16 |
| SimpleHC (`simplehc`) | 36.68 (+1.46) | 0.6601 | +40.12% | **+5.37%** | 43.0 GiB | Fused BF16 |
| HC (`hc`) | 36.71 (+1.50) | 0.6617 | +131.23% | **+74.94%** | 51.9 GiB | Fused BF16 |
| iHC (Hy4) (`ihc`) | - | - | - | - | - | Pending benchmark |
| AttnRes (`attnres`) | 35.67 (+0.45) | 0.6602 | +39.21% | **+21.94%** | 45.3 GiB | Optimized |
| MSAR (`msar`) | 37.73 (+2.51) | 0.6583 | OOM | OOM | - | Optimized |
| ButterflyRes (`butterfly_res`) | 38.12 (+2.91) | 0.6526 | OOM | **+105.12%** | 70.4 GiB | Optimized |

The two axes come from **separate experiments** joined by `methodId`.

- **Quality** comes from [NextTransformer's official runs](../results/runs/) at step 46,875
  (49.152B tokens, `reference-v1`). These scores describe the original methods.
- **Overhead** is `100 × (method_ms / dense_ms − 1)` within one benchmark run.
  Peak memory is the maximum allocated by PyTorch. OOM means that run exhausted available
  GPU memory. A dash means no measurement is available.

The [benchmark guide](benchmarks/README.md) explains how to refresh the
[leaderboard](benchmarks/leaderboard.json) and reproduce the figures.

</details>

### Training on one A800 (`sm_80`)

Fast ran faster and used less peak memory in [all nine timed configurations](benchmarks/reports/sm80.md).
Each row below compares the same optimizer, model and microbatch. The examples use fused AdamW.
Both time and memory cover a full training step, including the optimizer update.

| Method | Tokens / step | ms / step | Speedup | Peak GiB |
|---|---:|---:|---:|---:|
| mHC | 2 × 1,024 | 358.8 → 136.3 | **2.63×** | 16.54 → 15.17 |
| iHC | 2 × 1,024 | 147.5 → 122.6 | **1.20×** | 16.19 → 15.09 |
| Dense Gated | 2 × 2,048 | 460.5 → 280.0 | **1.64×** | 38.12 → 27.11 |
| MoE Gated | 4 × 4,096 | 1,596.3 → 1,470.8 | **1.09×** | 68.88 → 60.93 |
| Dense Single-Pass mHC (`fuse_all`) | 2 × 2,048 | 461.8 → 258.5 | **1.79×** | 25.49 → 22.76 |

The [full measurements](benchmarks/measurements/training_sm80.json) include the second
Single-Pass fusion mode, Muon + AdamW runs and all 23 [numerical comparisons](#numerical-agreement).
The [eight-GPU measurements](benchmarks/reports/sm80.md#4-other-hardware-and-archived-experiments)
use a separate distributed training setup.

## Scaling with width and depth

These plots show `sm_80`. The [`sm_90` report](benchmarks/reports/sm90.md) retains
the contributor's five width and six depth measurements, including peak memory.

![Step overhead on sm_80 at five widths and six depths](assets/e2e_overhead_scaling.png)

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

### Independent BF16 training on one A800

[All 23 pairs](benchmarks/reports/sm80.md#3-numerical-scope) stayed within 0.1% relative error in loss
and 1% in global gradient norm throughout 50 independent updates. **In 22 pairs both metrics
matched at every step.** These include six seeds each for mHC and iHC, three Block AttnRes
and MSAR comparisons, and seven Dense and MoE plugin runs with real data.
Use the [interactive curves](https://interactive-active-ai.github.io/NextT-Blogs/flash-residuals/#training)
to compare the two runs at any step.

In a [separate 20-step Dense mHC run](benchmarks/reports/sm80.md#dense-mhc-in-nexttransformer)
on real data, both implementations ended at 7.543466 training loss and 2.561956 validation
bits per byte. Resuming Fast from step 10 reproduced the last ten updates.

### Rechecking BF16 training

Four-stream mHC and Single-Pass mHC on `sm_8x` preserve the BF16 rounding
of normalized inputs and state updates for widths from 128 through 2048 in
multiples of 128. The pre-normalized mHC read uses the fused ATen RMSNorm
when available. The iHC and Gated Residual kernels also preserve rounding
at the projection and residual boundaries.

Run the 16 standalone pairs from the repository root. Changing the model seed
keeps the same eight input batches.

```bash
for seed in 42 43 44 45 46 47; do
    python -m flash_residuals.benchmarks.verify_parity --methods mhc,ihc --seed "$seed" --steps 50 || exit 1
done
python -m flash_residuals.benchmarks.verify_parity --methods attnres,msar,msar_recompute,simplehc --steps 50
```

The default model seed is 42 and the data seed is 2026. The check enables
deterministic algorithms. GPU architecture, input layout and the available
matrix product kernels can affect rounding. Fast paths remain research options.

### Block AttnRes and Block MSAR on `sm_90`

In the [50-step check](benchmarks/verify_parity.py), `attnres_fast`,
`msar_fast` and `msar_recompute_fast` each matched their PyTorch reference
at every step. The maximum relative errors in loss and global gradient
norm were both zero for all three comparisons. Each model had an
independent fused AdamW optimizer. The checks used seed 42, D=1536, L=23,
B=2, T=1024, BF16 autocast and a learning rate of 3e-4. The tolerances
were 0.1% for loss and 1% for gradient norm.

The [MSAR schedule test](../tests/test_flash_msar_semantics.py) also checks
outputs and gradients against the training plugin for 1, 3, 4, 7 and 23 layers.

### mHC and SimpleHC

On the original `sm_90` setup, the [contributor](benchmarks/reports/sm90.md#short-training-comparison)
reported relative loss differences **at step 50** of 1.22e-6 for mHC and 4.14e-5
for SimpleHC. These endpoint values describe that hardware profile only.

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

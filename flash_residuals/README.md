# Flash Residuals

Efficient, memory-aware kernels and reference implementations for modern residual connections.

## Why Flash Residuals?

Modern residual architectures, including **Hyper-Connections (HC / mHC / SimpleHC)**,
**Attention Residuals (AttnRes)**, **MSAR**, and **ButterflyRes**, consistently deliver
meaningful quality gains (up to `+2.0` to `+3.7` CORE-22 points at matched FLOPs) and are
increasingly adopted in frontier language models.

In practice, however, **naive PyTorch implementations are severely memory-bandwidth and
kernel-launch bound**: despite negligible theoretical FLOPs overhead, pure-PyTorch multi-stream
and depth-attention residuals routinely add **`+138%` to `+310%+` wall-clock training step
overhead** and heavy activation memory (even triggering OOM at larger hidden sizes). This
distorts the real **quality-efficiency trade-off** and makes otherwise strong architectures
impractical for real training runs.

While large labs rely on dedicated infra and kernel teams to hand-craft fused CUDA/Triton
implementations, building numerically verified, memory-aware forward/backward kernels for every
new residual design is a high barrier for individual researchers and smaller teams.

`flash_residuals` bridges this gap by packaging the residual operators developed in
[NextTransformer](https://github.com/Interactive-Active-AI/NextTransformer) into a **standalone,
framework-agnostic PyTorch/Triton library**, complete with pure-PyTorch references, parity
verification gates, and a standardized end-to-end benchmark suite, so Dense, MoE, and external
PyTorch models can adopt modern residual connections at near-Dense speed (e.g., cutting
mHC overhead from +310.5% to **+20.3%** and SimpleHC from +138.5% to **+4.4%**) without
importing the NextTransformer training framework.

## Quality-Efficiency Leaderboard

`flash_residuals` pairs official **NextTransformer 49B (`reference-v1`, step 46,875)** quality
metrics (`results/runs/<methodId>.json`, calibrated to ~4.67 GFLOPs/token) with measured
**end-to-end training step overhead** (`D=1536, L=23, B=8, T=2048, BF16 + Fused AdamW`, eager
mode on 1x 80GB `sm_90` GPU). Entries share NextTransformer's exact `methodId` keys so official
quality scores can be synced automatically while keeping `flash_residuals` 100% standalone.

![Quality-Efficiency Pareto Leaderboard](assets/leaderboard_pareto.png)

| Method (`methodId`) | 49B CORE-22 (↑) | 49B Val BPB (↓) | E2E Overhead with Naive Torch | E2E Overhead with Flash Kernels | Peak VRAM | Optimization Status |
|---|---:|---:|---:|---:|---:|---|
| Dense (`dense_full`) | 33.10 | 0.6672 | 0.00% | 0.00% | 35.1 GiB | Baseline |
| mHC (`mhc`) | 35.33 (+2.23) | 0.6617 | +310.5% | **+20.27%** | 43.9 GiB | **Fully optimized** |
| SimpleHC (`simplehc`) | 35.11 (+2.02) | 0.6628 | +138.5% | **+4.42%** | 37.3 GiB | **Fully optimized** |
| HC (`hc`) | 35.09 (+2.00) | 0.6644 | OOM (>80G) | **+85.27%** | 54.0 GiB | Initial Triton (open headroom) |
| iHC (Hy4) (`ihc`) | - | - | - | - | - | Reference only (Planned) |
| AttnRes (`attnres`) | 34.00 (+0.90) | 0.6630 | +103.1% | **+52.38%** | 47.5 GiB | Initial Triton (open headroom) |
| MSAR (`msar`) | 36.75 (+3.65) | 0.6610 | OOM (>80G) | OOM (>80G) | >80 GiB | Initial Triton (OOM at B=8) |
| ButterflyRes (`butterfly_res`) | 36.76 (+3.66) | 0.6554 | OOM (>80G) | OOM (>80G) | >80 GiB | Initial Triton (OOM at B=8) |

**Optimization maturity tiers:**
- **Fully optimized** (`mHC`, `SimpleHC`): Deep multi-round BF16-parity kernel fusion and memory-traffic optimization.
- **Initial Triton (open headroom)** (`HC`, `AttnRes`, `MSAR`, `ButterflyRes`): Baseline or partial Triton kernels with substantial fusion and recompute headroom remaining (contributions welcome).
- **Reference only (Planned)** (`iHC`, `MoRE`): Pure-PyTorch reference implementations awaiting fused Triton kernels.

*Data source: [`benchmarks/leaderboard.json`](benchmarks/leaderboard.json); regenerate the figure and table with `python -m flash_residuals.benchmarks.plot_leaderboard --markdown` (add `--sync-nextt-results results/runs --write-json` inside a NextTransformer checkout to refresh official 49B scores).*

## Operator coverage

| Family | Location | Optimization Status | Triton kernels | Pure-PyTorch reference | Mode |
|---|---|---|---|---|---|
| Common | `flash_residuals.ops.common` | Baseline primitive | `RMSNorm` + ATen-order primitives | `rms_norm_ref` | Bit-exact (`exact`) |
| Base residual | `flash_residuals.ops.base` | Baseline primitive | `ResidualMix`, `AddNorm`, `MixNorm`, `AddMixNorm`, `GradSum`, `ValueResidual` | `residual_mix_ref`, `add_norm_ref`, `mix_norm_ref`, `add_mix_norm_ref`, `value_residual_ref` | Bit-exact (`exact`) |
| Manifold HC (mHC) | `flash_residuals.ops.mhc` | **Fully optimized** | `SinkhornKnopp`, `NormProj`, `MhcGatingSinkhorn`, `MhcReadMix`, `HyperWrite`; fast BF16-parity `mhc_read_pre_norm`, `mhc_mix_write`, `mhc_mix_write_sum` | `sinkhorn_knopp_ref`, `mhc_maps_ref`, `mhc_read_ref`, `mhc_write_ref` | Bit-exact (`exact=True`) & BF16 parity (`exact=False`) |
| SimpleHC | `flash_residuals.ops.simplehc` | **Fully optimized** | `simplehc_group_prepare`, `simplehc_corr_norm`, `simplehc_group_write_fused`, `simplehc_group_write_and_prepare_next`, `simplehc_group_write_sum` | `simplehc_group_gates_ref`, `simplehc_group_read_base_ref`, `simplehc_sublayer_input_ref`, `simplehc_group_write_ref` | BF16 parity (fused) & Reference |
| Hyper-Connections (HC) | `flash_residuals.ops.hc` | Initial Triton (open headroom) | `NormDualProj`, `HcReadMix`, `HyperWrite` | `hc_read_ref`, `hc_write_ref` | Bit-exact (`exact`) |
| Attention Residuals | `flash_residuals.ops.attnres` | Initial Triton (open headroom) | `DepthWeights`, `DepthMix` | `depth_attention_ref` | Bit-exact (`exact`) |
| MSAR | `flash_residuals.ops.msar` | Initial Triton (open headroom) | Causal K4/8/12 `temporal`, fused `completed_values` | `temporal_ref`, `completed_read_ref`, `source_key`, `merge_partial` | CUDA parity |
| ButterflyRes | `flash_residuals.ops.butterfly_res` | Initial Triton (open headroom) | `read_stats`, `read_reduce`, `write_stats`, `bf_write_nextstats` | `butterfly_so8`, `butterfly_*_ref` | CUDA parity |
| iHC (Hy4) | `flash_residuals.ops.ihc` | Reference only (Planned) | Planned (Phase II) | `ihc_read_ref`, `ihc_write_ref` | Reference |
| MoRE | `flash_residuals.ops.more` | Reference only (Planned) | Planned (Phase II) | `more_group_offsets_ref`, `more_group_read_ref`, `more_group_write_ref` | Reference |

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

### Fast SimpleHC (BF16 parity, grouped pre-RMSNorm & cross-group boundary fusion)

SimpleHC shares gates across `K` consecutive sublayers (default `K=4`, with remainder groups
such as `K=2` handled automatically) and uses identity transitions (`H_res = I`).

**High-level one-line helper** (recommended; automatically uses Group-0 zero-copy broadcast,
cross-group boundary fusion, and final stream sum):

```python
from flash_residuals.modules.simplehc import SimpleHCGroupGates, apply_simplehc_groups_prenormed
from flash_residuals.ops.simplehc import simplehc_group_sizes

# Example: 23-layer Transformer (46 sublayers) -> groups of [4, 4, ..., 4, 2]
groups = [SimpleHCGroupGates(width=1536, streams=4, size=s).cuda() for s in simplehc_group_sizes(46, 4)]
# `sublayers` is a flat list of 46 callables `fn(rms_norm(h)) -> out` (without internal pre-RMSNorm)
hidden = apply_simplehc_groups_prenormed(groups, x, sublayers)  # x: [B, T, D] -> hidden: [B, T, D]
```

**Low-level functional loop** (for custom model forward loops):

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

## Benchmarks (End-to-End Training Step)

> Multi-scale Hidden Size and Depth sweeps currently cover the fully optimized **mHC** and **SimpleHC** kernels; additional residual families (`HC`, `AttnRes`, `MSAR`, `ButterflyRes`, `iHC`, `MoRE`) will be added under the same benchmark protocol.

![End-to-End Training Step Overhead Scaling](assets/e2e_overhead_scaling.png)

*Figure data: Left panel plots the **Scaling with Hidden Size** table below (`D=1024..4096`); right panel plots the **Scaling with Depth** table below (`L=8..48` at `D=1536`). Both report steady-state full training step overhead (`%`) relative to Dense.*

**Benchmark configuration:**
- **Hardware & Precision**: Single 80GB GPU (`sm_90`), `torch.amp.autocast("cuda", dtype=torch.bfloat16)`, FP32 master weights, `torch.optim.AdamW(..., fused=True)`.
- **Execution Mode**: Pure eager PyTorch + Triton (no `CUDAGraph`, no `torch.compile`), `activation_checkpointing=False`.
- **Model Setup**: Transformer with `T=2048`, `head_dim=128`, `mlp_width=4D`, `N=4` residual streams (`K=4` for SimpleHC). All variants within each table share an identical backbone so residual kernels are the sole variable.
- **Metric**: Steady-state full training step (`zero_grad + forward + backward + AdamW.step`), averaged after warmup via `torch.cuda.Event`, and peak allocated VRAM.

### Scaling with Hidden Size (`T=2048, N=4, K=4`, NextTransformer `dense_full` backbone)

`L=23` for `D=1024/1536/2048/3072` (`B=8/8/6/4`); `L=16, B=2` for `D=4096`.

| Hidden Size `D` | Params | Dense | mHC Naive Torch | mHC Flash | SimpleHC Naive Torch | SimpleHC Flash | Peak VRAM (`Dense / mHC / SHC`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 0.76B | 89.4 ms | 451.7 ms (+405.3%) | **114.2 ms (+27.63%)** | 227.4 ms (+154.4%) | **94.8 ms (+6.01%)** | 22.2 / 28.1 / 23.7 GiB |
| 1536 | 1.36B | 156.7 ms | 643.2 ms (+310.5%) | **188.2 ms (+20.27%)** | 373.7 ms (+138.5%) | **163.9 ms (+4.42%)** | 35.1 / 43.9 / 37.3 GiB |
| 2048 | 2.10B | 189.5 ms | 667.3 ms (+252.1%) | **221.0 ms (+16.53%)** | 375.0 ms (+97.9%) | **196.3 ms (+3.63%)** | 42.6 / 51.5 / 44.8 GiB |
| 3072 | 4.01B | 267.9 ms | OOM (>80 GiB) | **300.5 ms (+12.20%)** | OOM (>80 GiB) | **274.2 ms (+2.30%)** | 63.9 / 72.7 / 66.1 GiB |
| 4096 | 4.56B | 187.9 ms | OOM (>80 GiB) | **204.6 ms (+9.05%)** | 290.5 ms (+54.6%) | **190.7 ms (+1.27%)** | 65.5 / 65.9 / 65.9 GiB |

### Scaling with Depth (`D=1536, B=4, T=2048, N=4, K=4`, standalone `BenchmarkTransformerLM`)

| Depth `L` | Params | Dense | mHC Naive Torch | mHC Flash | SimpleHC Naive Torch | SimpleHC Flash | Peak VRAM (`Dense / mHC / SHC`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.33B | 45.1 ms | 183.1 ms (+306.3%) | **52.3 ms (+16.11%)** | 92.2 ms (+104.5%) | **46.9 ms (+4.15%)** | 11.4 / 12.9 / 11.7 GiB |
| 16 | 0.55B | 80.8 ms | 354.5 ms (+338.9%) | **95.1 ms (+17.69%)** | 174.1 ms (+115.6%) | **84.5 ms (+4.61%)** | 18.8 / 21.9 / 19.5 GiB |
| 24 | 0.78B | 116.4 ms | 526.6 ms (+352.5%) | **141.1 ms (+21.25%)** | 256.1 ms (+120.0%) | **122.4 ms (+5.20%)** | 26.3 / 30.9 / 27.4 GiB |
| 32 | 1.01B | 152.5 ms | 698.1 ms (+357.9%) | **180.0 ms (+18.07%)** | 338.0 ms (+121.7%) | **160.0 ms (+4.96%)** | 33.8 / 39.9 / 35.2 GiB |
| 40 | 1.23B | 188.3 ms | OOM (>80 GiB) | **223.3 ms (+18.60%)** | 420.3 ms (+123.2%) | **197.7 ms (+5.02%)** | 41.2 / 48.9 / 43.1 GiB |
| 48 | 1.46B | 223.9 ms | OOM (>80 GiB) | **265.3 ms (+18.48%)** | 502.1 ms (+124.2%) | **235.8 ms (+5.29%)** | 48.7 / 57.9 / 51.0 GiB |

## Verification & Parity Standards

Every accelerated kernel family in `flash_residuals` is validated across three gates before merge:

1. **Public & Static Checks**: `python -m nexttransformer.checks.public` (`no findings`), standalone package compatibility (`tests/test_flash_residuals_compat.py`), and pure-CPU CI fallback tests (`CUDA_VISIBLE_DEVICES=`).
2. **Operator Unit Parity (CPU + CUDA + CUDAGraph)**: Forward/backward numerical parity against `naive.py` across multiple shapes (`N=2/4/8`, `D=256/1536`), FP32/BF16 weights, partial gradients, and CUDA Graph capture/replay.
3. **Short-Run End-to-End Training Parity (50 steps)**: Identical seed and data (`D=1536, L=23, B=2, T=1024, lr=3e-4`, BF16 + Fused AdamW):
   - **mHC (`naive` vs `fast`)**: Step 1 `|Δloss| = 0.00e+00`, Step 50 `|Δloss| = 7.63e-6` (`rel = 1.22e-6`), `grad_norm` relative diff `<= 3.0e-4` across all 50 steps.
   - **SimpleHC (`naive` vs `fast`)**: Step 1 `|Δloss| = 0.00e+00`, Step 50 `|Δloss| = 2.58e-4` (`rel = 4.14e-5`), `grad_norm` relative diff `<= 1.0e-4` across all 50 steps.
   - *Note*: The 50-step small-batch run validates forward/backward numerical parity and optimization stability. Strict long-horizon convergence equivalence should be verified with larger global batch sizes (e.g., 128-256) over ~5k training steps.

See [`benchmarks/README.md`](benchmarks/README.md) for the standalone benchmark suite, 50-step parity gate, and exact reproduction commands.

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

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
| Manifold HC (mHC) | `flash_residuals.ops.mhc` | `SinkhornKnopp`, `NormProj`, `MhcGatingSinkhorn`, `MhcReadMix`, `HyperWrite` | `sinkhorn_knopp_ref`, `mhc_maps_ref`, `mhc_read_ref`, `mhc_write_ref` | Bit-exact (`exact`) |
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

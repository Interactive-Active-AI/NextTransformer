# Third-party notices and provenance

`flash_residuals` is released under the [MIT License](../LICENSE) as part of
[NextTransformer](https://github.com/Interactive-Active-AI/NextTransformer).
Its initial operator set consolidates residual-connection kernels contributed to
NextTransformer alongside adapted upstream Triton kernels, preserving original
authorship, commit provenance, and upstream licenses.

## Consolidated NextTransformer kernel contributions

- **Base residual and fused norm kernels** (`ops/common/`, `ops/base/`): extracted
  from `nexttransformer/runtime/speedups/kernels.py` (initial `--speedups` suite in
  commit `99a69bf` by `henry`; Tier-N0 exact tuning in commit `0973007` by `kaikai23`;
  `GradSum` guard hardening in commit `e43373b`).
- **Attention Residuals (`depth_attention`)** (`ops/attnres/`): extracted from
  `nexttransformer/runtime/speedups/kernels.py` (PR #103, commit `616a659` by
  `kaikai23`; call-scoped transfers and gradients in commit `fd11e4b` by `Selen-Suyue`).
- **Hyper-Connections & Manifold-Constrained Hyper-Connections** (`ops/hc/`, `ops/mhc/`):
  extracted from `nexttransformer/runtime/speedups/hyper.py` (PR #113, commits `61dfb9e`
  and `3808468` by `kaikai23`).
- **Multi-Stream Attention Residuals (MSAR)** (`ops/msar/`): extracted from
  `nexttransformer/methods/msar/` (commit `92e6f1c` by `Xiaohan Qin`).
- **ButterflyRes (SO(8) residual working memory)** (`ops/butterfly_res/`): extracted
  from `nexttransformer/methods/butterfly_res/kernels.py` (commit `5dcdbe9` by `yanghu819`).

## NVIDIA BSD-3-Clause notice (`ops/msar/_temporal_kernels.py`)

`flash_residuals/ops/msar/_temporal_kernels.py` contains K4/8/12 causal depthwise
temporal convolution kernels extracted unchanged from xHC `fused_xhc_v3.py` (source
SHA-256 `dcb2f90d9e90b64e760659206113098be8b81dcf4fe020f7f4fd2269b9bbf79d`). The
full upstream BSD-3-Clause copyright notice and disclaimer are preserved verbatim
inside `flash_residuals/ops/msar/_temporal_kernels.py`.

## Phase II+ residual operator additions

- **Focal, planned, deepened, and research residual operators** (`ops/gated/`, `ops/mhc/single_pass.py`,
  `ops/attnres/multi_query.py`, `ops/hc/fast.py`, `ops/ihc/fused.py`, `ops/more/fused.py`,
  `ops/msar/fast_read.py`, `ops/xhc/`, `ops/scaled/`, `ops/research/`): original PyTorch reference
  and Triton kernel implementations written for NextTransformer / `flash_residuals` under the MIT License,
  reusing `ops/msar/_temporal_kernels.py` (NVIDIA BSD-3-Clause, preserved verbatim) where applicable for xHC.

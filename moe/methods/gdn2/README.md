# Hybrid gated delta MoE

Two research plugins compare gated delta updates in the short mixer slots.
On d768 the first three layers of each four-layer group use a delta mixer;
layers 4 and 8 use the track's full attention. Both plugins keep the baseline
residual stream, router, routed expert width and objective. They adjust the
shared expert width to match the training budget.

| Method | Log decay | Erase and write |
| --- | --- | --- |
| baseline | Original windowed/full attention | Original windowed/full attention |
| gated_deltanet | One decay per head | One shared scalar per head |
| gdn2 | One decay per key channel | Separate key-channel erase and value-channel write gates |

The second row provides the Gated DeltaNet control. Comparing it to the third
row tests the combined update changes, including the granularity of decay.
Both delta mixers use the full causal history within each document and row,
four-tap depthwise Q/K/V convolutions, normalized keys and queries, equal
key/value head widths, and the same gated output normalization. This is a
from-scratch adaptation of the recurrence to the MoE track. The shared Python
source is linked into the control's plugin directory so both source digests
cover the code they execute.

## Local and GPU verification

CPU uses a separate PyTorch recurrence and a per-document causal convolution.
CUDA uses packed FLA convolution and chunked forward/backward kernels. The
packed offsets include the first token of every physical row and each in-row
document separator. A new forward builds new offsets and starts from zero
state. No model weights or datasets are required for the tests.

From the repository root, run:

```sh
python -m pytest -q tests/test_moe_gated_delta.py
python -m moe.methods.gdn2.research_cost --track d768-240tpp
```

The optional CUDA implementation targets
[Flash Linear Attention at 4d80e92](https://github.com/fla-org/flash-linear-attention/tree/4d80e92e36fd8964aafa028c312800a11fd30ff9).
The CUDA tests compare the fused layer output, input gradient and all parameter
gradients to the FP32 CPU implementation on a batch containing short documents
and one spanning chunk boundaries. They skip on CPU. The CUDA node still needs
this pinned backend and a successful BF16 parity run before any training.

## Compute accounting and admission

The hybrid `moe/compute.py` adjustment charges softmax attention only on layers that invoke `moe.model.attention`
(layers 4 and 8 on `d768-240tpp`), while the short-layer projections and recurrent updates are measured under the
track's PyTorch flop-counter. Calibration varies `shared_expert_width` to stay within the 1% admission window. The read-only
`research_cost.py` diagnostic provides an analytical cross-check of the recurrent contractions and short convolution.
Admitted `d768-240tpp` configurations, cost proofs, audits, and formal results are recorded under
`moe/configs/d768-240tpp/`, `moe/evidence/`, and `moe/results/d768-240tpp/`.

[Gated DeltaNet](https://arxiv.org/abs/2412.06464) ·
[Gated DeltaNet-2](https://arxiv.org/abs/2605.22791) ·
[Kimi Linear / KDA](https://arxiv.org/abs/2510.26692)

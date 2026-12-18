# Execution speedups for shared components

`--speedups` makes training faster without changing what a method computes. It accelerates the parts
that every architecture shares: the shell around the mixer, the loss and the data path.

```bash
launch/train.sh --config configs/baseline/dense_full.json --output runs/x --micro-batch 16 --speedups all
```

| Name | Replaces | Scope |
|---|---|---|
| `norm` | `F.rms_norm`, with several rows per program | every method |
| `mlp` | `F.relu(h).square()`, one pass each way | every method with the shared FFN |
| `residual` | `resid_lambdas[i]*x+x0_lambdas[i]*x0` | methods with the native residual scalars |
| `depth_attention` | `residual.depth_attention` weighted sum, fused `dv`/`dw` and outer-product key gradients | methods calling `depth_attention` (`attnres` and AttnRes-based plugins) |
| `hyper_connection` | `residual.sinkhorn_knopp`, `ManifoldHyperConnection.maps`/`read`/`write` and `HyperConnection.read`/`write` (fused log-domain Sinkhorn, recomputed stream norm, fused stream mixing and fused write) | methods calling `ManifoldHyperConnection`, `HyperConnection` or `sinkhorn_knopp` (`mhc`, `hc`) |
| `readout` | soft cap and cross entropy around ATen's `log_softmax` | every method |
| `embedding` | dense embedding gradients, one sort per batch for all tables | every method |
| `attention` | rotary + QK norm + scale, the value-embedding gate, and the input gradient of the projections | softmax attention layers |
| `data` | row packing on a background thread | every method (exclusive and shared streams) |
| `weights` | `weight.to(bf16)`, once per update instead of once per micro batch | every `Linear` |
| `addnorm` | `x+attn(...)` with the next norm, the residual mix with the first norm, and the residual gradients around them | methods on the shared `Block` |

`exact` selects all of the above. Each one reproduces the eager result bit for bit: rounding points
are preserved, and reductions keep ATen's exact order. Parameters, optimizer state and the data
cursor after a run with `exact` equal those of a run without it, on the deterministic path.

`all` adds two options that compute the same function with other rounding, so such a run is not
comparable bit for bit:

| Name | Replaces |
|---|---|
| `cudnn` | prefers cuDNN SDPA where FlashAttention-3 is unavailable; off with `--deterministic-attention` |
| `merge` | removes intermediate roundings to save memory traffic: projection gradients add inside the GEMMs, the residual scalars' gradients sum inside the kernel, rotary embedding rounds once, weight gradients leave the GEMM in FP32, and the MLP residual is written over its input |

On a run of `dense_full`, the loss of `all` stays within what two runs of the default path differ by,
since SDPA flash is not deterministic either. Use `exact` where a run must match the default path.

The residual, RMSNorm, `depth_attention`, and `hyper_connection` Triton kernels live canonically in `flash_residuals/` and are re-exported here for `--speedups` compatibility.

## Off by default; formal runs accept `exact`

The kernel and prefetch patches in this package remain off unless `--speedups` is given. Formal runs accept only
`exact` or a comma list of its parts, which reproduce the default path bit for bit; the trainer refuses `all`,
`cudnn` and `merge` with `--formal`. Separately from `--speedups`, bit-exact default-path improvements (fast
`BestFitStream` packing, DDP `gradient_as_bucket_view` with power-of-two CUDA `ReduceOp.AVG`, periodic GC at
`val_every`, and multi-node intra-node NCCL optimizer sharding) apply in the default trainer and optimizer while
preserving bit identity.
The selection is part of the segment's software identity: a resumed segment must use the same one, the audit
rejects formal segments with anything outside `exact`, and the exported result records it as `proof.speedups`.

## Resuming a multi-node run

Keep the original code revision, software environment, `--speedups` selection and rank layout for each
run. In particular, finish existing runs that shard optimizer state across the entire world with the
revision that wrote their checkpoints.

New multi-node NCCL runs with a uniform, contiguous local rank layout can shard optimizer state within
each node. This also applies when `--speedups` is omitted. The checkpoint records the effective
intra-node layout. Loading checks that layout and the optimizer state shapes before the next update.
Changing the number of ranks per node can invalidate a checkpoint even if the total world size stays
the same. A layout mismatch stops the restore. Resume with the original layout and code revision.

## Gains depend on the GPU

The gain follows the share of the step that is memory-bound shell work, which differs by GPU. Measured by the
maintainers on one node of eight 80 GB Ampere-generation GPUs (torch 2.9.1, SDPA flash, no FlashAttention-3),
reference and optimized runs alternating:

| `dense_full`, 8 GPUs, micro batch 16 | ms/update | speedup | peak memory |
|---|---|---|---|
| default | 4384 | 1.00× | 75.0 GiB |
| `exact` | 3183 | 1.38× | 63.1 GiB |
| `exact,merge` | 3128 | 1.40× | |
| `exact,cudnn` | 3300 | 1.33× | |
| `all` | 3244 | 1.35× | 60.9 GiB |

On one of these GPUs with micro batch 8, `all` gave 1.12× (`mhc`) to 1.46× (`ouro`) across eight methods and
lowered peak memory by 6–17 GiB. On these GPUs cuDNN attention is slower than SDPA flash, so `exact` (or
`exact,merge` in research) is the better choice; measure before relying on `cudnn` elsewhere.

The following eight-H200 measurements are from the original prototype at `ae88683` (torch 2.9.1, SDPA flash,
micro batch 16). They include its cross-call gradient accumulation. The current kernels let autograd accumulate
each backward pass separately and use independently owned host memory for asynchronous copies.

| 8×H200, micro batch 16 | ms/update | vs default | vs `exact` without `depth_attention` | peak memory |
|---|---|---|---|---|
| `attnres` default | 2560 | 1.00× | 0.77× | 81.7 GiB |
| `attnres` `exact` (without `depth_attention`) | 1970 | 1.30× | 1.00× | 69.7 GiB |
| `attnres` `exact` (with `depth_attention`) | 1545 | 1.66× | 1.28× | 69.7 GiB |
| `attnres` `all` (with `depth_attention`) | 1437 | 1.78× | 1.37× | 69.7 GiB |
| `hydra` `exact` (without `depth_attention`) | 6513 | — | 1.00× | 99.6 GiB |
| `hydra` `exact` (with `depth_attention`) | 5149 | — | 1.27× | 100.4 GiB |
| `hydra` `all` (with `depth_attention`) | 4642 | — | 1.40× | 97.8 GiB |

Alternating eight-H200 measurements for `hyper_connection` (torch 2.9.1, SDPA flash, micro batch 16, two
interleaved passes of 14 updates per arm after 4 warmup updates):

| 8×H200, micro batch 16 | ms/update | vs default | vs `exact` without `hyper_connection` | MFU | peak memory |
|---|---|---|---|---|---|
| `mhc` default | 4981 | 1.00× | 0.91× | 12.4% | 116.3 GiB |
| `mhc` `exact` (without `hyper_connection`) | 4511 | 1.10× | 1.00× | 13.7% | 104.3 GiB |
| `mhc` `exact` (with `hyper_connection`) | 2739 | 1.82× | 1.65× | 22.6% | 82.5 GiB |
| `hc` default | 3899 | 1.00× | 0.87× | 16.0% | 128.9 GiB |
| `hc` `exact` (without `hyper_connection`) | 3376 | 1.15× | 1.00× | 18.4% | 116.9 GiB |
| `hc` `exact` (with `hyper_connection`) | 2171 | 1.80× | 1.56× | 28.7% | 100.1 GiB |

On the same node, `dense_full` `exact` showed no regression (`1334` vs `1333 ms/update`, `63.1 GiB`), and
with FlashAttention-3 enabled `mhc` improved from `4858 ms/update` (default) and `4340 ms/update`
(`exact` without `hyper_connection`) to `2613 ms/update` (`1.86×` vs default, `1.66×` vs prior `exact`,
`23.7%` MFU, `82.5 GiB`).

## Reproduce

`python -m nexttransformer.checks.speedups` covers the GPU tests, alternating timing, bit identity across the
architecture families, resume and the numerics of `all`; its docstring has the commands. Run it after touching
this package or a function listed in `REVIEWED`.

## Rules

- The shared model files are untouched and the cost audit never imports this package, so published
  proofs and fingerprints stay valid.
- A fast path applies only to CUDA BF16 tensors with the expected layout. Anything else takes the
  original code.
- `install` refuses a torch build or a patched function it was not reviewed against. A new torch
  version needs `tests/test_speedups.py` to pass, since it pins ATen's reduction order. A change to a
  patched function needs the patch reviewed, then its hash updated in `REVIEWED`.
- The kernels are pure elementwise and reduction code without `tl.dot`, and nothing here is tied to one GPU generation.

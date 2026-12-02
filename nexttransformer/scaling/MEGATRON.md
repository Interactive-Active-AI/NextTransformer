# Megatron-Core adapter for the 2K scaling expert families

The [2K trainer](train_moe.py) supports full-attention Vanilla MoE and Looped MoE. The registered
T3 Looped references use two core passes. The [four-pass R4 sweep](../../configs/scaling/looped_r4/) adds
four depth configurations and two controls with separate run IDs. Short CUDA runs exercise grouped
experts, selective recomputation, eight-rank training and checkpoint recovery. Full-budget metrics
and operator-level cost verification are tracked separately for each configuration.

## Architecture

`moe_recipe.py` reads the twelve cells of the three expert families in `configs/scaling/t3.json`
and refuses an incompatible architecture. The guard compares only the feed-forward keys the three
families hold in common, so a family may change its own attention or structure without review
here, while the recipe they share may not drift unnoticed. That shared recipe is a first dense 4d
FFN, then 256 routed experts, normalized top-8 weights and one ungated shared expert, each expert
a two-matrix ReLU-squared FFN of width d/4. All three omit value embeddings.

The families differ in what sits above that FFN. Vanilla MoE and Looped use native full causal MHA
including the native QK normalization and RoPE; Hybrid interleaves KDA and DSA mixers, which this
adapter does not build (see `reference_blocks.py`). Looped stores its shared core once and executes
it for the configured number of passes. The recipe records both its executed depth, which sets
the main training cost, and its unique depth, which holds the weights. Because the core is stored once, the experts placed there are one set of weights
reused across depth, which is what the family's weight sharing means.

Costs follow from that split. `estimate()` charges executed layers, so Looped and Vanilla MoE plan
the same token count at a given executed depth. `weight_counts()` reports stored model parameters
and distinguishes the active unique blocks from all active block executions. The legacy `counts()`
view covers flat full-attention stacks. Hybrid needs its own cost model.

`megatron_moe.py` replaces only FFNs after the first layer. The GPU path constructs the real
MCore `MoELayer`, `TopKRouter`, `SequentialMLP`, `SharedExpertMLP` and all-to-all dispatcher.
The CPU path uses the same router and expert modules with a local expert-major gather/scatter;
its router subclass overrides only the CUDA-only gating allocation for explicit CPU testing.
The custom TP=1 linear spec keeps NextT's FP32 master weights and casts them to activation dtype
for matmuls. Expert initialization is keyed by global expert ID, not local shard index.

The trainer uses TP=1, expert-TP=1, PP=1 and CP=1. Its grouped BF16 local expert projections
keep one FP32 master per individual matrix. R4 can reuse their BF16 packs through one optimizer
update and recompute just the attention branch to avoid replaying the MoE exchanges in backward.
Block recomputation and uncached projections are available for controlled comparisons.

## Pilot routing and optimizer

The initial *pilot* settings are FP32 routing, top-k followed by softmax, micro-batch auxiliary
load-balancing loss with coefficient 0.01, and router Z-loss with coefficient 0.001. Forced/random
load balancing, expert bias, token dropping, shared-expert gating and routing fusion are disabled.
The coefficients and router initialization std (0.02) remain pilot choices, not frozen outcomes.

`megatron_optimizer.py` preserves the native Muon/AdamW update kernels, schedules and width/batch
learning-rate scaling. Embedding/head/native scalar groups stay on AdamW; router matrices have
a separate AdamW group without weight decay; attention, dense FFN and each 2D expert matrix use
Muon. Expert matrices remain separate 2D parameters, rather than flattening a whole 3D expert bank
into one Muon update. Weight-decay normalization uses the logical global parameter count by default. R4 pins the
reference parameter count to the two-pass configuration at the same depth.

The adapter optimizer owns gradient averaging: dense/shared/router gradients average over dense
sample owners; routed-expert gradients reduce only over replicas of the *same* expert, with an
additional division by EP size because dispatch backward sums EP sample-owner contributions.
Do not also wrap the model in DDP. Optimizer states are initially unsharded.

Before backward with gradient accumulation, call `set_aux_loss_scale(1 / accumulation, device=...)`
and multiply the main loss by `1 / accumulation` as well. MCore attaches auxiliary gradients through its
autoscaler; the native returned CE and BPB continue to exclude router regularizers. The CPU
continuation experiment saves/restores model, optimizer and CPU RNG and verifies the next update.
The distributed trainer saves each rank's model shard, optimizer, RNG, routing RNG and data cursor.
Resume validates configuration and source identity before continuing from a complete checkpoint.

## Reproduce CPU checks

Tested with PyTorch 2.9.1 and MCore 0.21.0 at commit
`b6d7b650df555987a618ec440654306b9c8539a8`. Use a separate environment or an existing compatible
stack; this adapter does not add Megatron to the default project dependencies. Point
`MEGATRON_ROOT` to that checkout, with the project and MCore dependencies available in the Python
interpreter. All commands below hide CUDA devices explicitly.

```sh
# Inspect a T3 recipe without importing Megatron.
CUDA_VISIBLE_DEVICES='' python -m nexttransformer.scaling.megatron_moe --cell moe-T3-L20

# Math, all-parameter gradients, optimizer groups, aux-gradient accumulation and resume.
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 PYTHONPATH=".:$MEGATRON_ROOT" \
  python -m unittest discover -s tests -p test_megatron_moe.py -v

# Quantitative report: 256/top-8 parity plus a reduced complete model continuation.
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 PYTHONPATH=".:$MEGATRON_ROOT" \
  python -m nexttransformer.scaling.megatron_cpu \
  --output artifacts/moe-megatron-2k/cpu-experiments.json

# Four CPU processes: EP=2 with two replicas for each expert shard.
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 PYTHONPATH=".:$MEGATRON_ROOT" \
  torchrun --standalone --nproc-per-node=4 -m nexttransformer.scaling.megatron_cpu --gradient-groups
```

The 256/top-8 experiment uses width 32, not the full T3 width. It randomizes expert output weights
before the parity comparison, so agreement cannot come from zero-initialized outputs. The CPU
BF16 experiment also checks activation-dtype matmuls with FP32 masters and finite gradients;
MCore weights expert activations before FC2 whereas the native reference weights the FC2
output, so BF16 rounding differs even though the FP32 algebra agrees. It also
covers experts receiving no tokens. The reduced full-model experiment uses 3 layers, width 32,
8 routed experts/top-2 and synthetic tokens; it is not a convergence or quality result.
The four-process test checks gradient ownership/scaling with prescribed gradients, not CUDA
all-to-all forward/backward communication.

## CUDA checks and full-budget evaluation

`tests/test_megatron_moe.py` compares grouped and sequential expert math and exercises a recurrent
CUDA backbone with recomputation. `tests/test_scaling_looped_r4.py` checks cached expert gradients
across multiple backward passes, including empty experts. The R4 launcher uses single-node EP=8.
Use the same microbatch, global batch and data cursor when comparing recomputation or caching modes.

The trainer records source, data and configuration fingerprints, validates the pinned data stream
and writes step-aligned BPB and CORE-22 records. Full-depth operator accounting and full-budget
metrics are separate deliverables. The generic adapter manifest's `gpu_validated`,
`formal_training_ready` and `cost_proof_complete` flags describe the scope of the generic pilot.
See the [R4 configurations and comparisons](../../configs/scaling/looped_r4/) for the tested path
and its experiment IDs.

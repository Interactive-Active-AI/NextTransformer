# T3 expert families: Vanilla MoE, Hybrid (KDA–DSA) and Looped

Status: CPU mathematics, expert parallelism, cost proofs, optimizer and trainer resume verified on CPU.
GPU kernels verified on H200 for KDA (FLA chunk kernels against the FP64 oracle). Throughput and memory
measurements are in progress. Routing coefficients are pilot settings, not frozen.

## Files

| File | Contents |
|---|---|
| `expert_model.py` | `ExpertArchitecture` (read from `configs/scaling/t3.json`), `RoutedExperts`, `ExpertLM`, `build_expert_model` |
| `expert_cost.py` | Cost proofs: one fake-tensor update charged in the T3 main term and the `reference-aten-math-v2` ledger |
| `expert_optimizer.py` | Optimizer groups, gradient ownership under expert parallelism, Muon on expert banks |
| `expert_checkpoint.py` | Node-local checkpoints with one expert shard per rank; `consolidated_state` |
| `expert_train.py` | The trainer: Dense T3 run contract, expert parallelism inside one node |
| `configs/scaling/t3_{kda_dsa,looped}_l{16,20,28,32}.json` | The eight Hybrid and Looped cells with their proven budgets |
| `evidence/costs/scaling-t3-experts-20261124/` | Cost proofs of all twelve expert-family cells |

## Model

One implementation serves the three families that share the T3 feed-forward recipe, so a difference
between them comes from attention or weight sharing, not from two MoE implementations.

- **Shell**: the native GPT shell of the published Dense T3 cells (token embedding and smear, per-layer
  residual and x0 scalars, backout at half the executed depth, softcapped untied head), full causal
  attention, no value embeddings or VE gates.
- **Feed-forward**: layer zero keeps the dense 4d ReLU² FFN; every other physical layer has 256 routed
  experts of width d/4, top-8 and one ungated shared expert. The router runs in FP32 on FP32 master
  weights, also under autocast; top-k selects on the logits and a softmax normalizes the selected ones.
  Dispatch is dropless and deterministic (stable sorts; every gather and scatter is a permutation; the k
  expert outputs of a token are summed by one reduction). Expert banks run as grouped GEMMs.
- **Routing losses**: the Megatron-Core micro-batch switch loss (coefficient 0.01) and router z-loss
  (0.001), over each rank's tokens, added to the training loss and never to the reported CE.
  Expert initialization is keyed by layer and global expert id exactly as in `megatron_moe.py`.
- **Hybrid** repeats KDA, KDA, KDA, DSA with the project's `LinearMixer` and `SparseMixer`. KDA trains with
  the registered 64-token chunk algorithm (FLA on CUDA). DSA trains densely with its indexer loss for the
  first 512 updates, then attends to its top-256 keys; CUDA uses the `kernel` backend, which computes
  the same function as the audited reference path.
- **Looped** stores p prelude, c core and p coda blocks and executes the core twice; the core's experts
  are one set of weights, and backpropagation runs through both passes.

## Expert parallelism

A cell runs on one node with expert parallelism over its ranks: rank r of P holds experts
[r·E/P, (r+1)·E/P). Slots go to the owner of their expert and their outputs come back by two all-to-all
exchanges whose backward is the reverse exchange. Everything else is replicated. After the micro-batches
of an update, replicated gradients are averaged over the ranks and expert gradients are divided by P,
since the reverse exchange already summed every rank's tokens into them. There is no DDP.

## Verification on CPU

`tests/test_scaling_expert_model.py`, `test_scaling_expert_cost.py`, `test_scaling_expert_optimizer.py`,
and the multi-rank `test_scaling_expert_parallel.py` and `test_scaling_expert_train.py` (`-m slow`):

1. Each family's whole model equals a reference model built only from reference parts (`ReferenceLM`
   with `reference_blocks.RoutedFFN`, and KDA mixers placed into the DSA row for Hybrid): loss and the
   gradient of every parameter, on both sides of the DSA burn-in.
2. The Hybrid stack equals `KdaDsaGroup` repeated, bitwise; the chunked KDA algorithm matches the
   recurrent reference over several chunks; the models are causal; both Looped passes reach the core's
   experts; the router stays FP32 under BF16 autocast; repeated steps are bitwise identical.
3. Four Gloo ranks with expert parallelism equal one rank holding every expert, for one layer (with
   empty experts and empty exchanges) and for a whole Hybrid model in both DSA stages.
4. Muon on an expert bank equals Muon on each expert matrix, bitwise.
5. The trainer on four ranks, stopped after update 3 and resumed, equals the continuous run bitwise
   (every loss, the gradient norm, routing loads, every weight and data cursor); CORE runs on the
   consolidated model of an expert-parallel checkpoint.

## Cost

`expert_cost.py` executes one full-size update (512 × 2,048 tokens) on fake tensors and charges every
operator twice. The **main term** — matmul-class FLOPs at full rectangular shapes, the convention of the
Dense T3 records and of the manifest's Vanilla MoE and Looped estimates — fixes the budget; the tests show
it reproduces the Dense T3-L20 record and all eight manifest MoE/Looped budgets exactly, and equals an
independent hand derivation for each family and Hybrid stage. Hybrid needs 73,619 / 41,133 / 16,390 /
11,256 updates at L16 / L20 / L28 / L32. See the evidence directory's README for the numbers and for how the
two conventions differ between families.

## Training

`python -m nexttransformer.scaling.expert_train --config configs/scaling/t3_kda_dsa_l20.json ...` takes the
options of `nexttransformer.scaling.train`. Differences from the Dense trainer:

- One node per cell; formal runs need eight ranks, which keeps the frozen 8-stream data layout, so every
  update reads the same 512 sequences as the published Dense cells.
- BF16 compute without autocast, the convention of the 49B trainer under which KDA and DSA were validated
  (the FLA kernels need one operand dtype).
- Per-update FLOPs are the main term of the update's stage. A full run requires the cell's cost proof,
  with the same budget, recorded on the current source.
- Train events add the routing losses, the index loss and the per-layer max violation of expert load.
- Full CORE runs after training from the final and milestone checkpoints, each rank holding the
  consolidated model without expert parallelism; `--core-only` repeats pending evaluations. CORE gives
  ranks unequal numbers of variable-length examples, which the experts' exchanges cannot follow. The
  scores are those of the same weights.

## Launching

The launchers of `launch/scaling/` serve both trainers; `TRAINER` selects this one. On the cell's node:

```bash
export TRAINER=nexttransformer.scaling.expert_train NNODES=1 NODE_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29500
CONFIG=configs/scaling/t3_kda_dsa_l20.json
python -m nexttransformer.scaling.expert_train --config $CONFIG --site-config site.local.json --dry-run
OUTPUT_DIR=$RUNS/smoke launch/scaling/node.sh $CONFIG --site-config site.local.json --smoke-steps 6 --stop-after 3
OUTPUT_DIR=$RUNS/smoke launch/scaling/node.sh $CONFIG --site-config site.local.json --smoke-steps 6 --resume auto
# The run: the watchdog resumes from the newest complete checkpoint; s3_sync mirrors checkpoints and records.
OUTPUT_DIR=$RUNS/kda-dsa-T3-L20 launch/scaling/watchdog.sh $CONFIG --site-config site.local.json --wandb-metrics full
OUTPUT_DIR=$RUNS/kda-dsa-T3-L20 S3_PREFIX=s3://bucket/prefix/kda-dsa-T3-L20 launch/scaling/s3_sync.sh
```

`MICRO_BATCH` sets rows per rank and micro-step; the accumulation follows from the global batch.

## Open questions for maintainers

1. The main term charges full attention for all S keys and DSA for its 256 keys; under the operator
   ledger the full-attention families would get 9.5–15% more updates and Hybrid 0.2–0.3% more.
2. The manifest still lists Hybrid budgets as pending; the proofs here would fill them in.
3. BF16 without autocast for the expert families, versus autocast in the Dense T3 runs.
4. CORE after training instead of inline.
5. Routing coefficients (0.01 / 0.001, router init std 0.02) are to be frozen with dev-shard pilots,
   together with #68.

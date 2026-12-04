# T3 expert families: Vanilla MoE, Hybrid (KDA–DSA) and Looped

Status: CPU mathematics, expert parallelism, cost proofs, optimizer and trainer resume verified on CPU.
On one 8×H200 node: KDA kernels against the FP64 oracle, the routed-expert layer against the CPU and
across expert layouts, throughput and memory of all eight Hybrid and Looped cells, and the trainer on the
pinned data and tokenizer (resource verification, resume, validation BPB, full CORE-22, and the launch
of a formal configuration). Routing coefficients are pilot settings, not frozen.

## Files

| File | Contents |
|---|---|
| `expert_model.py` | `ExpertArchitecture` (read from `configs/scaling/t3.json`), `RoutedExperts`, `ExpertLM`, `build_expert_model` |
| `expert_cost.py` | Cost proofs: one fake-tensor update charged in the T3 main term and the `reference-aten-math-v2` ledger |
| `expert_optimizer.py` | Optimizer groups, gradient ownership under expert parallelism, Muon on expert banks |
| `expert_checkpoint.py` | Node-local checkpoints with one expert shard per rank; `consolidated_state` |
| `expert_train.py` | The trainer: Dense T3 run contract, expert parallelism inside one node |
| `configs/scaling/t3_kda_dsa_l{16,20,28,32}.json` | The four Hybrid configurations for this trainer |
| `configs/scaling/t3_looped_l{16,20,28,32}.json` | The registered Looped configurations for [the Megatron trainer](MEGATRON.md) |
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

## Expert parallelism and multi-node scaling

`--expert-parallel P` splits the experts over groups of `P` consecutive ranks inside each node
(`P <= local_world_size` and `local_world_size % P == 0`, so expert all-to-all exchanges never cross
nodes). Rank `r` of a group holds experts `[r·E/P, (r+1)·E/P)`; groups replicate one another both within
and across nodes. Slots go to the owner of their expert and their outputs come back by two all-to-all
exchanges whose backward is the reverse exchange. Everything else is replicated. After the micro-batches
of an update, replicated gradients are averaged over all ranks; expert gradients, which the reverse
exchange already summed over the group, are summed over replicas across all nodes and divided by the
total number of ranks. Replicas share the expert Muon update. There is no DDP. Each node's checkpoint
holds one copy of every expert shard (written by its first local expert group, `local_rank < P`).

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

- Single-node or multi-node per cell; formal runs require `world_size` to be a multiple of 8 and keep
  the frozen 8-stream `BestFitStream` layout (`ShardedBestFitStream` splits each logical stream across
  `world_size // 8` nodes in disjoint micro-batch slices), so every update reads the exact same 512
  sequences as the published 8-GPU Dense cells (for example, 64 GPUs = 8 nodes × 8 GPUs per cell:
  L16/L20 with `P=1, mb=8, acc=1`; L28 with `P=2, mb=4, acc=2`; L32 with `P=4, mb=4, acc=2`).
- BF16 compute without autocast, the convention of the 49B trainer under which KDA and DSA were validated
  (the FLA kernels need one operand dtype).
- Per-update FLOPs are the main term of the update's stage. A full run requires the cell's cost proof,
  with the same budget, recorded on the current source.
- Train events add the routing losses, the index loss and the per-layer max violation of expert load.
- Full CORE runs after training from the final and milestone checkpoints, each rank holding the
  consolidated model without expert parallelism; `--core-only` repeats pending evaluations. CORE gives
  ranks unequal numbers of variable-length examples, which the experts' exchanges cannot follow. The
  scores are those of the same weights.

## Measured on one 8×H200 node

The trainer's `--benchmark` on synthetic tokens, optimizer included, for the fastest layout that fits.
GPU-hours are for the cell's whole budget, before evaluation and checkpoint overhead.

| Cell | Expert layout | Micro-batch | Seconds per update | Tokens/s per GPU | MFU | GPU-hours | Peak memory |
|---|---|---|---|---|---|---|---|
| kda-dsa-T3-L16 | P=1 | 16 | 1.79 | 73,400 | 10.3% | 274 | 92 GiB |
| kda-dsa-T3-L20 | P=1 | 8 | 3.09 | 42,400 | 10.5% | 267 | 92 GiB |
| kda-dsa-T3-L28 | P=2 | 4 | 7.47 | 17,600 | 10.8% | 260 | 106 GiB |
| kda-dsa-T3-L32 | P=4 | 4 | 9.50 | 13,800 | 12.3% | 229 | 110 GiB |
| looped-T3-L16 | P=1 | 16 | 1.15 | 114,300 | 17.4% | 162 | 61 GiB |
| looped-T3-L20 | P=1 | 16 | 1.85 | 70,700 | 18.8% | 150 | 93 GiB |
| looped-T3-L28 | P=2 | 8 | 4.82 | 27,200 | 17.4% | 162 | 100 GiB |
| looped-T3-L32 | P=4 | 4 | 7.11 | 18,400 | 16.9% | 166 | 74 GiB |

- Expert layout: P is the size of an expert group; the other groups replicate it. With P=8 the two
  all-to-all exchanges per routed layer took about half of each micro-step (about 300 GB/s per GPU over
  NVLink, close to its practical limit), so the smallest P that fits memory is fastest.
- Hybrid runs at lower MFU than Looped mainly because DSA's GPU kernel executes 128 × 128 tiles and
  the 256 selected keys of a query spread over most tiles at a 2,048-token context, so the executed work
  is close to dense attention while the main term charges 256 keys. KDA's FLA kernels take about a quarter
  of a Hybrid micro-step.
- Checks on the same node: the routed-expert layer at the L20 width with 256 experts matches the CPU to
  about 1e-6 in IEEE FP32, and expert parallelism over 8 GPUs equals one GPU holding every expert bitwise
  in outputs and replicated gradients; trainer runs stopped after update 3 and resumed equal continuous
  runs bitwise, and NCCL used NVLink peer-to-peer. A whole Hybrid group on the GPU, with KDA's PyTorch
  chunk algorithm and DSA's reference path in IEEE FP32, matches the CPU in the dense burn-in stage
  (median gradient error 2e-6). In the sparse stage, DSA's indexer scores pass a ReLU, so many keys tie
  at zero and top-256 chooses among the ties differently on CPU and CUDA; runs on one device remain
  bitwise reproducible. The FLA and DSA kernels add their own precision (logits within 6e-3 of the CPU
  in FP32, within 2e-2 in BF16). NVIDIA containers set `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE`; the router
  matmul stays IEEE FP32 regardless.

## Single-node run on the pinned data

With the pinned ClimbMix revision (all 6,543 shards) and tokenizer, verified by `verify_resources`:

- kda-dsa-T3-L20, P=1: a run stopped after update 3 and resumed equals the continuous run bitwise in
  every loss, gradient norm and the validation BPB; the training loss falls from 10.40 to 9.46 in six
  updates. Data loading takes about 0.05 s of a 3.1 s update; one full validation (41,943,040 tokens)
  takes 46 s.
- Full CORE-22 on the consolidated checkpoint: 22 entries without truncation (maxEvaluatedTokens 5,835),
  about 28 minutes for L20 on eight GPUs. CORE runs DSA's reference path, as the 49B trainer does,
  because its inputs are not multiples of 128 tokens, and runs length-specialized compiled kernels
  eagerly.
- kda-dsa-T3-L32, P=4: validation through the expert exchanges stays in step across ranks.
- The unmodified formal L20 configuration launches with its cost proof current, validates on the
  full validation budget (BPB 3.1689 at update 0, against 3.1688 for the published Dense T3-L20 record),
  and stops cleanly. Throughput on real data equals the synthetic measurements (L20: 3.09 s per update
  for Hybrid, 1.87 s for Looped).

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

# Looped R4 at T3

All six cells train a recurrent MoE from scratch under the 2K T3 protocol. Each uses approximately 10²⁰ main-term training FLOPs. The four primary cells test a cross-scale design rule. Two additional Looped controls isolate the input source and the allocation of logical depth. The registered two-pass references live in [the parent directory](../) as `t3_looped_l{16,20,28,32}.json`. Each four-pass run exports under its own `looped-r4-t3-<cell>` ID. The operator-level cost proof and full-budget endpoints are tracked in the [coordination issue](https://github.com/Interactive-Active-AI/NextTransformer/issues/99).

| Cell | Width | Prelude | Core | Core passes | Coda | Stored blocks | Updates | Core input at each pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| l16 | 1024 | 2 | 3 | 4 | 2 | 7 | 63,357 | Prelude output |
| l20 | 1280 | 2 | 4 | 4 | 2 | 8 | 36,348 | Prelude output |
| l28 | 1792 | 4 | 5 | 4 | 4 | 13 | 15,107 | Prelude output |
| l32 | 2048 | 4 | 6 | 4 | 4 | 14 | 10,545 | Prelude output |
| l20-shell | 1280 | 4 | 3 | 4 | 4 | 11 | 36,348 | Prelude output |
| l32-embed | 2048 | 4 | 6 | 4 | 4 | 14 | 10,545 | Original embedding |

## Completed T3 results

All six full-budget records are published under [`results/scaling/runs/`](../../../results/scaling/runs/). Each run completed its scheduled validation curve, independent final BPB pass and full 22-task CORE-22 evaluation under `nextt-scale-2k-v1` (seed 42, 1,048,576 input tokens per update, ~10²⁰ main-term training FLOPs). The four primary four-pass runs (`l16`, `l20`, `l28`, `l32`) populate the Looped T3 slots in the [observatory](https://interactive-active-ai.github.io/NextTransformer/#scaling), alongside the `l20-shell` and `l32-embed` controls; two-pass reference configs remain in [`configs/scaling/`](../) ([issue #99](https://github.com/Interactive-Active-AI/NextTransformer/issues/99)).

| Cell | Stored params | Updates | Input tokens | Final val BPB ↓ | Final train BPB | Full CORE-22 ↑ | GPU hours | Record |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| l16 | 0.915B | 63,357 | 66.43B | 0.709902 | 0.711818 | 0.2588 | 409.7 | [`looped-r4-t3-l16.json`](../../../results/scaling/runs/looped-r4-t3-l16.json) |
| l20 | 1.625B | 36,348 | 38.11B | 0.688591 | 0.690450 | 0.2833 | 325.5 | [`looped-r4-t3-l20.json`](../../../results/scaling/runs/looped-r4-t3-l20.json) |
| l28 | 5.267B | 15,107 | 15.84B | 0.673338 | 0.675240 | 0.3114 | 134.4 | [`looped-r4-t3-l28.json`](../../../results/scaling/runs/looped-r4-t3-l28.json) |
| l32 | 7.416B | 10,545 | 11.06B | 0.679604 | 0.681484 | 0.2896 | 251.4 | [`looped-r4-t3-l32.json`](../../../results/scaling/runs/looped-r4-t3-l32.json) |
| l20-shell | 2.278B | 36,348 | 38.11B | 0.676803 | 0.678879 | 0.2970 | 158.6 | [`looped-r4-t3-l20-shell.json`](../../../results/scaling/runs/looped-r4-t3-l20-shell.json) |
| l32-embed | 7.416B | 10,545 | 11.06B | 0.683554 | 0.685367 | 0.2787 | 259.2 | [`looped-r4-t3-l32-embed.json`](../../../results/scaling/runs/looped-r4-t3-l32-embed.json) |

- **Primary sweep (`l16`, `l20`, `l28`, `l32`)**: `l28` achieves the lowest final validation BPB (`0.673338`) and highest full CORE-22 (`0.3114`).
- **Input-source control (`l32` vs `l32-embed`)**: feeding prelude output into each core pass improves final validation BPB by `-0.003949` (`0.679604` vs `0.683554`) and full CORE-22 by `+0.0109` (`0.2896` vs `0.2787`) at matched capacity, updates and seed.
- **Depth-allocation control (`l20-shell` vs `l20`)**: moving from `2+4×4+2` (`8` stored blocks, `1.625B` total parameters) to `4+3×4+4` (`11` stored blocks, `2.278B` total parameters) at the same `20` executed layers and `36,348` updates improves final validation BPB by `-0.011788` (`0.676803` vs `0.688591`) and full CORE-22 by `+0.0137` (`0.2970` vs `0.2833`), reflecting the larger resident parameter capacity.
- **Execution provenance**: `l16`, `l20`, `l32` and `l32-embed` ran with attention-only recomputation (`source.sha256` `1166506f`), while `l20-shell` and `l28` ran with no activation recomputation and larger microbatch (`source.sha256` `3f8576f2`) under identical configurations (`configSha256` unchanged), which accounts for their lower GPU hours. All six runs used a single 8-GPU node with `EP=8`.

## Architecture and comparisons

For the primary cells, reserve an equal number of untied layers for the prelude and coda, close to one eighth of logical depth each, subject to a whole number of four-pass core layers. The prelude forms a contextual representation and includes the dense first FFN. Each core pass reuses full Transformer blocks including their attention, router and experts. The untied coda transforms the final recurrent state for prediction. The second through fourth passes backpropagate through the earlier passes. There is no token dropping or truncated backward pass. The exact ratios and four passes are hypotheses for this budget.

The old backbone learns a scalar skip from the input embedding at each physical block. In the prelude-input cells only the first block of each core pass takes this skip from the contextualized prelude output. The learnable scalar is shared across passes, keeps its native depth-dependent initialization (0.20 to 0.05 across physical blocks) and its usual optimizer group. The other skip connections and the midpoint readout retain the original behavior. The prelude stays attached to autograd. This gives the model the option of writing context again, with the same parameter count and matrix FLOPs as the embedding-input control. It is a smaller adaptation of Huginn's input injection.

- Compare primary L32 to L32-embed for the input source at identical capacity, physical and logical depth, batch, seed and budget.
- Compare primary L20 to L20-shell for recurrent depth allocation. Moving from a 2/4/2 to a 4/3/4 layout preserves four passes and 20 logical layer applications. It increases the number of distinct blocks from 8 to 11. The native residual and skip scalar initialization is indexed by physical depth, so its values across the stack also follow the changed layout. Report both the budget and stored parameter counts.
- Compare L32-embed to the previous two-pass L32 at matched optimizer updates and input tokens. Both use four untied layers on either side and the original embedding skip. The two-pass baseline is usable through its last common validation step if it is paused. A comparison at a mismatched endpoint would bias the result.
- Across sizes, keep width, attention, router, top-8 of 256 routed experts plus one shared expert, residual multiplier 0.5, seed 42, data order, token batch, evaluation and the legacy depth-specific optimizer schedule. The effective Muon decay denominator is pinned to the original two-pass cell at each depth, so simply tying more weights does not raise decay. Report resident capacity, input tokens and actual GPU hours with BPB and full-context CORE-22. The cross-size comparisons use one seed and do not establish a universal allocation optimum.

The Huginn release used a 2-layer prelude, 4-layer recurrent block and 2-layer coda with a much larger mean recurrence budget. Controlled 2026 comparisons of sandwich versus full-stack recurrence support untied outer layers. They also report task-dependent effects from reintroducing context. This motivates the input-source control. The training protocol here fixes the iteration count so computation and data exposure are comparable at every step. [Huginn paper](https://arxiv.org/abs/2502.05171) · [Released model configuration](https://huggingface.co/tomg-group-umd/huginn-0125/blob/bb6621b65e90b6a4b9b29ef88dc83866d450470c/config.json) · [Controlled recurrent topology and MoE ablations](https://arxiv.org/abs/2610.23036)

## Execution and measurements

The grouped BF16 matmul path retains individual FP32 expert matrices for Muon and checkpoints. With weight caching enabled, each unique local expert projection is packed once per optimizer update. Each use gets a fresh autograd edge back to the FP32 masters. Cached weights are released after the last microbatch, before updating the masters. The attention-only recomputation policy keeps MoE dispatch, expert activations and combine results for backward, trading memory for fewer repeated collective operations. Both switches can be disabled independently.

TorchTitan demonstrates grouped expert projections with a native expert dimension. Megatron documents the communication and memory consequences of full and selective recomputation. The local implementation preserves the existing expert initialization, gradient ownership, optimizer and saved parameter names. [TorchTitan routed experts](https://github.com/pytorch/torchtitan/blob/086bf6c166ec85c1298eb5596fa9bf95f6a2d840/torchtitan/models/common/moe.py) · [Megatron-Core MoE](https://docs.nvidia.com/megatron/moe) · [NVIDIA activation recomputation](https://docs.nvidia.com/nemo/megatron-bridge/latest/training/activation-recomputation.html)

Compare throughput within one recipe and one node using a fixed microbatch, EP, batch, seed and input cursor. Exclude compilation and warm-up, and report sample count, median step seconds, tokens/s and peak allocated memory. Use full-block recomputation without caching as the baseline. Toggle caching and attention-only recomputation independently to isolate each effect. A separate microbatch sweep changes accumulation but keeps 1,048,576 tokens per update. Report each accelerator and software backend separately. A shorter core at the same logical depth changes resident capacity more directly than executed FLOPs.

## Plan and launch

From the repository root, print the complete training plan, including the configuration hash, parameter counts, update count and gradient accumulation:

```sh
bash launch/scaling/looped_r4.sh l32 --plan
```

For training, install the [pinned Megatron-Core integration](../../../nexttransformer/scaling/MEGATRON.md). Set `R4_MEGATRON` to its checkout and `R4_PYTHON` to the compatible Python executable. Set `R4_RUNTIME` to the prepared 2K runtime, `R4_RESOURCES` to the pinned resource directory and `R4_OUTPUT_ROOT` to a persistent output directory dedicated to this node. Authenticate W&B, then run:

```sh
bash launch/scaling/looped_r4.sh l32
```

The launcher starts one eight-rank expert-parallel run and exports its record after the final BPB and full CORE-22 evaluations. Touch `$R4_OUTPUT_ROOT/formal/<cell>/STOP` for a checkpointed pause. Remove the marker if it is still present, then repeat the same command with the same source, configuration and output root to resume. Each R4 cell starts in its own directory.

# Looped R4 at T4

All cells in this directory train four-pass recurrent MoE models from scratch under the `nextt-scale-2k-v1` T4 compute budget (`2.30e20` main-term training FLOPs, 2.3x T3), keeping the identical 2,048-token context, 32,768 vocabulary, `1,048,576` tokens/update batch size, seed 42, single-pass ClimbMix data order, and `core_input="prelude"` / `core_residual_scale=0.5` recipe validated at T3.

The three primary T4 manifest cells in [`configs/scaling/t4.json`](../t4.json) (`looped-T4-L20`, `looped-T4-L28`, `looped-T4-L36`) use the uniform `4 + core x 4 + 4` shell (`l20-shell`, `l28`, `l36`) for direct cross-tier token scaling from T3 `l20-shell` and `l28`. Four optional controls (`l32`, `l20`, `l24-shell`, `l36-shell`) are included alongside for shell-depth and interior-grid ablations.

## Primary Manifest Cells and Optional Controls

| Cell | Width | Prelude + Core x 4 + Coda | Stored blocks | Stored params | Updates | Input tokens | Role |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `l20-shell` | 1280 | `4 + 3 x 4 + 4` | 11 | 2.278B | 83,600 | 87.66B | Primary (`looped-T4-L20`, matches T3 `l20-shell`) |
| `l28` | 1792 | `4 + 5 x 4 + 4` | 13 | 5.267B | 34,746 | 36.43B | Primary (`looped-T4-L28`, matches T3 `l28`) |
| `l36` | 2304 | `4 + 7 x 4 + 4` | 15 | 10.070B | 17,586 | 18.44B | Primary (`looped-T4-L36`, upper T4 anchor) |
| `l32` | 2048 | `4 + 6 x 4 + 4` | 14 | 7.416B | 24,253 | 25.43B | Optional interior slot (matches T3 `l32`) |
| `l20` | 1280 | `2 + 4 x 4 + 2` | 8 | 1.625B | 83,600 | 87.66B | Optional thin-shell control (matches T3 `l20`) |
| `l24-shell` | 1536 | `4 + 4 x 4 + 4` | 12 | 3.572B | 52,231 | 54.77B | Optional midpoint control |
| `l36-shell` | 2304 | `6 + 6 x 4 + 6` | 18 | 12.182B | 17,586 | 18.44B | Optional thick-shell upper control |

At every depth `L`, `decay_reference_parameters` is pinned to the corresponding two-pass (`loops=2`, `p = floor(L/8 + 0.5)`) unique parameter denominator (`block_total + embedding_and_head // 2`), preserving exact cross-tier optimizer continuity with T3 `looped_r4`.

## Completed T4 results

Four full-budget records are published under [`results/scaling/runs/`](../../../results/scaling/runs/): all three primary T4 manifest slots (`l20-shell`, `l28`, `l36`) plus the optional `l32` interior point. Each run completed its scheduled validation curve, independent final BPB pass and full 22-task CORE-22 evaluation under `nextt-scale-2k-v1` (seed 42, 1,048,576 input tokens per update, `2.30e20` main-term training FLOPs). The three primary records (`looped-r4-t4-l20-shell`, `looped-r4-t4-l28`, `looped-r4-t4-l36`) populate the Looped T4 slots in the [observatory](https://interactive-active-ai.github.io/NextTransformer/#scaling).

| Cell | Stored params | Updates | Input tokens | Final val BPB ↓ | Final train BPB | Full CORE-22 ↑ | GPU hours | Record |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `l20-shell` | 2.278B | 83,600 | 87.66B | 0.667966 | 0.669992 | 0.3114 | 370.0 | [`looped-r4-t4-l20-shell.json`](../../../results/scaling/runs/looped-r4-t4-l20-shell.json) |
| `l28` | 5.267B | 34,746 | 36.43B | 0.648600 | 0.650838 | 0.3429 | 306.9 | [`looped-r4-t4-l28.json`](../../../results/scaling/runs/looped-r4-t4-l28.json) |
| `l32` | 7.416B | 24,253 | 25.43B | 0.650048 | 0.652146 | 0.3335 | 302.2 | [`looped-r4-t4-l32.json`](../../../results/scaling/runs/looped-r4-t4-l32.json) |
| `l36` | 10.070B | 17,586 | 18.44B | 0.655998 | 0.657997 | 0.3289 | 308.9 | [`looped-r4-t4-l36.json`](../../../results/scaling/runs/looped-r4-t4-l36.json) |

- **T4 optimum (`l20-shell`, `l28`, `l32`, `l36`)**: `l28` (`5.267B` stored parameters, `36.43B` tokens) achieves the lowest final validation BPB (`0.648600`) and highest full CORE-22 (`0.3429`), closely followed by the `l32` interior point (`0.650048` BPB, `0.3335` CORE-22).
- **Cross-tier T3 → T4 scaling (matched `4 + core x 4 + 4` shell, `2.3x` tokens)**: `l20-shell` improves by `-0.008837` BPB (`0.676803 → 0.667966`) and `+0.0144` CORE-22 (`0.2970 → 0.3114`); `l28` improves by `-0.024738` BPB (`0.673338 → 0.648600`) and `+0.0315` CORE-22 (`0.3114 → 0.3429`); `l32` improves by `-0.029556` BPB (`0.679604 → 0.650048`) and `+0.0439` CORE-22 (`0.2896 → 0.3335`).
- **Execution provenance**: all four runs used a single 8-GPU node with `EP=8` (`source.sha256` `ca3c1267`); `l20-shell` (`microBatch=16`), `l28` (`microBatch=8`) and `l32` (`microBatch=8`) ran with no activation recomputation, while `l36` (`microBatch=8`) ran with attention-only recomputation across all 15 stored blocks.

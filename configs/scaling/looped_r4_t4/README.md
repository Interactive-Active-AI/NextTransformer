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

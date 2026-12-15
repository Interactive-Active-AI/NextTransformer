# Mixture-of-Recursions on d768-240tpp

The experiment combines per-token recursion depth with the native dropless top-4 MoE.
It adapts the three-recursion expert-choice recipe from [Bae et al., NeurIPS 2025](https://arxiv.org/abs/2507.10524)
and the [authors' training code](https://github.com/raymin0223/mixture_of_recursions/tree/82c97f29cd140efa01f5cc4fe0de73a4c3b6ffd6).
Two distinct front blocks feed a two-block recurrent core, followed by two distinct back blocks.
The front, core and back use baseline attention layer indices (0,1), (2,3) and (6,7).
This is an adaptation to the MoE track. Each executed block has the track's QB experts and shared expert.

**Training.** In a 4,096-token row, the three linear sigmoid depth gates select 4,096, 2,731 and 1,365
tokens, respectively. Complementary integer rounding gives two core visits per input token on average.
Candidates must survive the preceding round. Selected tokens stay in original order.
Only participating tokens enter attention and the expert FFN. The selected block output is added to the
incoming state with weight 0.1 times the sigmoid score. BCE on the top-k labels, summed across the three
routers with coefficient 0.001, trains the depth gates alongside LM loss. Whole-row top-k at training time
depends on other positions, including the suffix. This is the expert-choice training approximation.

**Scoring.** Every token gets its first visit. Later visits require its own router logit to be nonnegative.
BPB and CORE can score prefixes without future-dependent selection. Validation records the actual token
counts at each recursion. The attention support is recursion-wise. RoPE, sliding windows, document
boundaries and previous-token key adjacency use the original positions. This implementation supports the
track's full-sequence scoring; it does not implement incremental generation with a persistent KV cache.

**Compute.** From the repository root run `python -m moe.methods.mor.calibrate`. It uses the track's measured
native block/head matmuls, measures the three depth projections, and counts attention only between selected
positions at 4K. The stock fixed-depth calibration cannot express these edges. Preflight requires both
bounds on the possible attention cost to fall within 1%. The cost proof's headline number is the upper
bound. During training each rank counts the actual eligible edges (ignoring document boundaries for charging
as required by the protocol). Counts are reduced across ranks, checkpointed and exported in the cumulative
ledger. See the two candidate intervals in `moe/evidence/costs/d768-240tpp/mor.json`.

**Eight GPUs.** With the prepared data path in `MOE_RESOURCES`, run:

```sh
torchrun --standalone --nproc_per_node=8 -m moe.train --formal --method mor --track d768-240tpp \
  --resources "$MOE_RESOURCES" --output <new-output-directory>
```

Standard training, BPB, MoE-CORE, audit, export and throughput use the existing entry points.

# Shared-expert-width formal experiments

These four `d768-240tpp` runs follow the hybrid linear/SSM methods published in [PR #117](https://github.com/Interactive-Active-AI/NextTransformer/pull/117). They keep routed expert width at 384 and adjust shared expert width to fit the same training-compute budget. The runs completed on December 12, 2026.

| Method | Routed / shared width | Final macro BPB ↓ | Final MoE-CORE ↑ | Training throughput (tokens/s) ↑ |
| --- | --- | --- | --- | --- |
| KDA+ | 384 / 576 | 0.763752 | 0.253836 | 187,891 |
| GDN2 | 384 / 576 | 0.764353 | 0.252963 | 196,331 |
| Gated DeltaNet | 384 / 1024 | 0.767082 | 0.247219 | 195,049 |
| Mamba-3 SISO | 384 / 512 | 0.765661 | 0.245232 | 216,688 |

The throughput column is the standard update harness, not the training-log average or inference generation speed. Each method and its baseline ran back to back in the same invocation on the same eight-device node, with micro-batch 4, no activation offloading and PyTorch 2.9.1+cu128. Each measurement used 10 warm-up updates and 30 timed updates, trimming the fastest and slowest 10%. The records retain the paired relative throughput and peak memory.

All runs completed 53,686 updates and 14,073,462,784 input tokens. Admission and cumulative compute gaps were respectively −0.3261% / −0.3261% for Gated DeltaNet, −0.3615% / −0.3615% for GDN2, +0.0162% / +0.0162% for KDA+, and −0.2789% / −0.2789% for Mamba-3 SISO. All are within the protocol's 1% admission and 2% cumulative windows.

## Leaderboard and evidence

All four runs from [PR #119](https://github.com/Interactive-Active-AI/NextTransformer/pull/119) now represent
their methods on the [d768 leaderboard](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp).
The same calibration choice applies to all four methods, including those whose final MoE-CORE decreased.
The [previous runs](../routed-width-pr117/) preserve the comparison with a fixed shared width of 768.

The [configurations](../../configs/d768-240tpp/), [cost proofs](../../evidence/costs/d768-240tpp/),
[run audits](../../evidence/audits/d768-240tpp/) and [results](../../results/d768-240tpp/) are the original
files from [the submission](https://github.com/Interactive-Active-AI/NextTransformer/tree/be05699b3fd1992bd65d95d9187c6e6487a2d961/moe/experiments/shared-width-20261212/moe).
Their notes describe the archive at submission time. The model IDs, fingerprints and scores are unchanged.
The runs were audited and exported using `374bac9c677864dd0c65e90400caf5509f260c1b`.

Run `python -m moe.audit --check` for the current leaderboard and
`python -m pytest tests/test_moe_shared_width_results.py -q` to check both sets.

There is one formal run and one short throughput measurement per configuration. These are point estimates, not evidence of statistical significance or uniformly better performance: for example, the GDN2 8K retrieval probe is lower than in #117 despite its higher aggregate MoE-CORE. No datasets, checkpoints, full logs, deployment scripts or private machine details are included.

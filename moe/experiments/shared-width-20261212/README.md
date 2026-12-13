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

## Evidence and identity

The `moe/` subtree is a self-contained evidence root with four admitted configurations, four cost proofs, four passing official run audits and four complete exported result records. The original configurations and cost proofs are preserved without changing their method IDs, model hashes or numerical values. The records include the validation curves, four scheduled evaluations, final six-source BPB, 11-task MoE-CORE and diagnostic probes.

The runs were audited and exported using upstream `374bac9c677864dd0c65e90400caf5509f260c1b`; their cost-proof source fingerprints match that revision. The final throughput model hashes match these runs rather than the earlier configurations from #117.

References such as `moe/evidence/audits/d768-240tpp/gdn2.json` resolve **inside this experiment directory**, not to the earlier top-level published entries. Retaining the normal `moe/` layout avoids relabeling the actual training identity.

This is an append-only experiment archive, **not a replacement leaderboard entry**. The top-level published configurations, costs, audits and results remain unchanged. The standard `python -m moe.audit --check` validates those top-level records; the archive has its own explicit check using the same unmodified record validator:

```bash
python -m pytest tests/test_moe_shared_width_results.py -q
```

The test binds the validator to this isolated evidence root, checks every record and its matching evidence, verifies the compute tolerances and confirms that the archived configurations differ from the existing published entries. It does not weaken or modify the validator.

There is one formal run and one short throughput measurement per configuration. These are point estimates, not evidence of statistical significance or uniformly better performance: for example, the GDN2 8K retrieval probe is lower than in #117 despite its higher aggregate MoE-CORE. No datasets, checkpoints, full logs, deployment scripts or private machine details are included.

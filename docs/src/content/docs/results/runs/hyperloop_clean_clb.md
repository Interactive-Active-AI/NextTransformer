---
title: Hyperloop-CLB
description: Training, checkpoint resumes and evaluation for Hyperloop-CLB on the 49.152B-token benchmark.
---

[Hyperloop-CLB](https://github.com/yanghu819/butterflyres) (`hyperloop_clean_clb`) has 960,357,562 parameters.
The middle four of 16 blocks run three times. This gives 24 virtual layers with the SSSL attention pattern.
Attention and FFN weights are shared across passes, while each of the 48 sublayers has its own rank-24
controller and four-stream Cayley update.

## Training and evaluation

The formal run used seed 42, a training context of 2,048 tokens and 1,048,576 tokens per update.
It completed 46,875 updates in 8 segments, resuming at updates 1000, 5000, 8000, 8500, 16000, 20000, 44000.
Cumulative compute was **+0.5720%** relative to SSSL. The audit found no budget anomalies.

The run includes 189 periodic validations and six CORE-22 evaluations. The last periodic validation
measured **0.665413** BPB. Independent final validation on 20,971,520 tokens measured **0.662718** BPB.
Final CORE ×100 was **35.2489**. CORE used full prompts without truncation or a token limit.
The longest evaluated input contained 5,835 tokens.

## Evidence and limitations

The cumulative audit in `evidence/audits/hyperloop_clean_clb.json` matches the complete run record in
`results/runs/hyperloop_clean_clb.json`. A single seed does not measure variability across training runs.

The plugin now requires non-negative integer counts for the initial and final layers. The formal configuration is unchanged. A new cost audit reproduced all operator counts in the original proof.

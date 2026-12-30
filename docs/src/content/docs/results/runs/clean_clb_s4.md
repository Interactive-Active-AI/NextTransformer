---
title: Clean-CLB S=4
description: Training, checkpoint resumes and evaluation for Clean-CLB S=4 on the 49.152B-token benchmark.
---

[Clean-CLB S=4](https://github.com/yanghu819/butterflyres) (`clean_clb_s4`) has 1,357,764,360 parameters.
Each token carries four streams through 23 full-attention blocks. The rank-56 controller uses the normalized
sublayer input and the sublayer output to control the Cayley rotation and gated write.
When attention reads Q, K and V separately, the controller uses the Q input. The FFN width is 6,016.

## Training and evaluation

The formal run used seed 42, a training context of 2,048 tokens and 1,048,576 tokens per update.
It completed 46,875 updates in 8 segments, resuming at updates 1000, 5500, 10500, 11000, 26500, 28500, 31000.
Cumulative compute was **+0.8996%** relative to SSSL. The audit found no budget anomalies.

The run includes 189 periodic validations and six CORE-22 evaluations. The last periodic validation
measured **0.656635** BPB. Independent final validation on 20,971,520 tokens measured **0.653832** BPB.
Final CORE ×100 was **37.4881**. CORE used full prompts without truncation or a token limit.
The longest evaluated input contained 5,835 tokens.

## Evidence and limitations

The cumulative audit in `evidence/audits/clean_clb_s4.json` matches the complete run record in
`results/runs/clean_clb_s4.json`. A single seed does not measure variability across training runs.

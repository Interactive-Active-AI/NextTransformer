---
title: GDN Clean-CLB
description: Training, checkpoint resumes and evaluation for GDN Clean-CLB on the 49.152B-token benchmark.
---

[GDN Clean-CLB](https://github.com/yanghu819/butterflyres) (`gdn_clean_clb`) has 1,390,539,194 parameters.
Each group of four blocks contains three Gated DeltaNet mixers and one full-attention layer. The 48 four-
stream controllers use rank 24. Each softmax attention layer reads separate Q, K and V inputs. The other
sublayers read one input each.

## Training and evaluation

The formal run used seed 42, a training context of 2,048 tokens and 1,048,576 tokens per update.
It completed 46,875 updates in 10 segments, resuming at updates 3000, 3500, 11500, 15500, 16000, 17000, 18000, 35000, 37500.
Cumulative compute was **+0.5457%** relative to SSSL. The audit found no budget anomalies.

The run includes 189 periodic validations and six CORE-22 evaluations. The last periodic validation
measured **0.657097** BPB. Independent final validation on 20,971,520 tokens measured **0.654304** BPB.
Final CORE ×100 was **35.4426**. CORE used full prompts without truncation or a token limit.
The longest evaluated input contained 5,835 tokens.

## Evidence and limitations

The cumulative audit in `evidence/audits/gdn_clean_clb.json` matches the complete run record in
`results/runs/gdn_clean_clb.json`. A single seed does not measure variability across training runs.

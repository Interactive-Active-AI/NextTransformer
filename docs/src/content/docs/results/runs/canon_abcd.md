---
title: Standalone Canon layers A–D
description: A compute-matched Dense 49B run with Canon layers A–D and full-prompt CORE-22.
---

Standalone Canon (`canon_abcd`) adds the four Canon placements from AttnRes-Canon to the full-attention Dense shell.
The 23-layer, 1,536-wide model uses 12 heads and a 6,144-wide FFN. The 138 four-tap convolutions add 1,271,808
parameters, bringing the total to 1,357,082,376. The run completed all 46,875 updates (49.152B input tokens), 189
validations and six CORE-22 evaluations at seed 42.

| Run | Periodic val BPB | Independent final val BPB | Final CORE ×100 | CORE prompt policy |
| --- | ---: | ---: | ---: | --- |
| Dense Baseline (`dense_full`) | 0.667172 | 0.664460 | 33.0952 | 2,048-token left crop |
| Standalone Canon (`canon_abcd`) | 0.664166 | 0.661404 | 34.9347 | Full prompts |
| AttnRes-Canon (`attnres_full_canon_abcd`) | 0.660520 | 0.657754 | 35.9921 | 2,048-token left crop |

The independent final train BPB is 0.663469. Canon lowers independent final validation BPB by 0.003056 relative to
Dense in this single-seed comparison. The published controls' CORE values are historical references with a
different prompt policy. Canon scored all 22 tasks at each evaluation with no truncation and reached 5,835 tokens on
the longest prompt. Its CORE ×100 values at updates 8,000, 16,000, 24,000, 32,000, 40,000 and 46,875 were 23.6175,
23.1300, 27.5714, 27.6826, 33.1492 and 34.9347.

The formal run used frozen source
[`bb806ea`](https://github.com/jxlog/NextTransformer/commit/bb806ead30e24f30b6513b3656137c5ce0d6459f),
eight GPU ranks on one node, micro-batch 1, accumulation 64, BF16, SDPA and PyTorch 2.9.1+cu128. The first job wrote a complete
checkpoint at step 8,389 before the launcher failed during shell exit. A queued handoff job exited before
starting training. The final job restored the model, optimizer and data cursor at step 8,389 and completed the run
in one allocation. The cumulative audit verifies both training segments and the final checkpoint.

The cost proof and cumulative audit both report 4.682928 GFLOPs per input token (+0.225369% against the SSSL
anchor) and 2.301753e20 total training FLOPs. There were no budget anomalies. The training ledger records 811.1
GPU-hours for updates. The median for logged updates from step 500 was 7.626 s/update (137,497 tokens/s) and
0.0814 theoretical MFU. The maximum recorded GPU memory was 22.31 GiB. The final model checkpoint has SHA-256
`3b7470e02dbb8ef6436b534e30d85fef42b53104c8e1a07d9126a746bade748c`.

[Proposal](https://github.com/Interactive-Active-AI/NextTransformer/issues/74) ·
[Formal run record](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/canon_abcd.json) ·
[Cumulative audit](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/evidence/audits/canon_abcd.json) ·
[Final checkpoint](https://huggingface.co/jxlog/nextt-reference-canon-abcd-49b)

---
title: Final BPB and CORE
description: Compare architectures at a fixed budget and reproduce weighted and equal-weight Dense CORE-22 from a run record.
---

Choose the [leaderboard](../leaderboard/) view that fits your question. Compare models **within one training budget** and use scores before rounding.

| Question | Dense 49.152B view | What to check |
|---|---|---|
| Which architecture predicts held-out text better? | [Final BPB ↓](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=bpb) · default | Independent validation bits per byte at update 46,875, alongside training compute |
| Which model fits a downstream use? | [CORE-22 ↑](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=core) | Weighted score, then the tasks and prompt lengths that matter to you |
| Can I reproduce the original result? | [Equal-weight CORE-22 ↑](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?metric=equal) | Arithmetic mean of all 22 centered scores, as recorded in the run |

[MoE](../../moe/results/) ranks each budget separately by full six-source macro Final BPB or final 11-task MoE-CORE. The Dense weights below apply only to the 49.152B main leaderboard. [Arena rules](../../arena/rules/) still restrict eligible entries to CORE ranks and exclude `arena-only` entries from the main leaderboard.

## Two BPB measurements at the same step

For the [Dense Baseline](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/results/runs/dense_full.json), the final point on the periodic validation curve is **0.667172** over 41,943,040 tokens. The separate final validation pass reports **0.664460** over 20,971,520 tokens. Only the latter, `finalBpb`, determines the BPB rank. A missing final measurement leaves the run unranked for BPB.

Use training loss or the [dev split](../../protocol/data-and-evaluation/) to select candidates. The formal validation and downstream tasks stay reserved for reporting.

## Weighted CORE-22

The main board uses the fixed 50/50 blend (λ = 0.5) from [Discussion #159](https://github.com/Interactive-Active-AI/NextTransformer/discussions/159). For each task, subtract its baseline accuracy and divide by the improvement possible above that baseline. Keep negative values. Accuracy and baseline are fractions.

```text
centered_i = (accuracy_i − baseline_i) / (1 − baseline_i)
weight_i   = 0.5 / 22 + 0.5 × reliability_i
CORE-22    = 100 × Σ (weight_i × centered_i)
```

The [22 percentages](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/evaluation/core-22-weights.json) already include the blend. Each submission uses this same table. Neither BPB nor a new model's scores change the weights. The [run record](../records/) retains the original equal-weight `core` and all task scores.

<details>
<summary>How the reliability weights were calibrated</summary>

1. Use the 45 non-baseline runs with the original 2,048-token crop. Average the two HellaSwag prompts at each checkpoint for calibration, leaving 21 families.
2. At updates 16k, 24k and 32k, measure the absolute gap between the centered score in points and the mean of its neighbors 8k updates away. Take each family's median over the 135 gaps as `j`.
3. Let `τ` be the median of the 21 values of `j` (about 1.34175 points). For `n` questions with baseline `b`, one extra correct answer is worth `d = 100 / (n × (1 − b))` points.
4. Normalize `1 / (τ² + j² + d²)` across families to sum to one. Divide HellaSwag's share equally between its two prompts, then blend with equal weights.

When each task family was omitted in turn, 149 of 1,653 method pairs could reverse order under this blend, compared with 192 under equal weights. This retrospective check used the same 58 results that informed the blend. Training curves also reflect learning, and a small score gap may change across seeds or [prompt policies](../../protocol/data-and-evaluation/).

</details>

## Reproduce the Dense Baseline

Run this from the repository root. The same checkpoint gives **35.2154** weighted points and **33.0952** equal-weight points.

```python
import json
from pathlib import Path
from nexttransformer.evaluation.scoring import weighted_core

run = json.loads(Path("results/runs/dense_full.json").read_text())
event = next(e for e in run["taskEvaluations"] if e["step"] == 46875)
equal = next(e["value"] for e in run["core"] if e["step"] == 46875)
print(f'{run["finalBpb"]:.6f} {100 * weighted_core(event["centered"]):.4f} {100 * equal:.4f}')
```

To compare listed Dense methods, use `python -m nexttransformer.export_run --summary`. Add `--metric core` or `--metric equal` to change the ranking.

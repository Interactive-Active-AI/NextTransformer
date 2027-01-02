---
title: Repository layout
description: Where code, configurations, results and evidence live.
---

## Models and experiments

| Path | What to look for |
|---|---|
| [`nexttransformer/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/nexttransformer) | Dense models, training and evaluation. Start with `methods/` for a [plugin](../../guides/plugins/) or `library/` for the [Python API](../library/). |
| [`moe/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/moe) | [4K MoE](../../moe/overview/) methods, per-budget configurations, audits and results |
| [`flash_residuals/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/flash_residuals) | [Residual operators](../../guides/flash-residuals/), examples and benchmarks |
| [`gym/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/gym) | Agent research environment and tools for the [Arena](../../arena/overview/) |
| [`nanochat/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/nanochat) | Pinned upstream data loading, evaluation and optimization code |

## Dense modules and command-line tools

| Path | Contents |
|---|---|
| `nexttransformer/models/` | Built-in architectures, the registry and the shared shell |
| `nexttransformer/methods/` | Contributed methods, one plugin package each |
| `nexttransformer/protocol/` | The protocol specification, cost ledger, calibration, admission and fingerprints |
| `nexttransformer/train.py`, `evaluate.py`, `generate.py`, `prepare.py` | Command-line entry points |
| `nexttransformer/audit_run.py`, `export_run.py` | Audit a finished run; export it as a results record |
| `nexttransformer/checks/` | Bounded GPU checks, change classification, bitwise comparison, public-content scan |
| `nexttransformer/arena.py` | Arena disclosure cards and the scope of arena pull requests |

## Running and comparing models

| Path | What to look for |
|---|---|
| [`configs/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/configs) | Dense method configurations in `<family>/<method>.json` and [scaling study](../../scaling/overview/) specifications |
| [`launch/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/launch) | Environment setup, `train.sh` for torchrun and `slurm.sbatch` for Slurm |
| [`requirements/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/requirements) | Additional dependency pins. The main environment uses `pyproject.toml` and `uv.lock`. |
| [`results/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/results) | Run records, method cards, Arena disclosures and scaling results |
| [`evidence/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/evidence) | Cost proofs in `costs/` and cumulative run audits in `audits/` |

Keep machine paths in a local `site.local.json` copied from [`docs/public/site.native.example.json`](../../site.native.example.json).
The [data guide](../data/) explains the settings. Git ignores `*.local.json`.
The template used to live at the repository root. Keep machine paths out of scientific configurations. Supply data, cache and output paths through command-line options, the local site file or environment variables.

For the Dense [leaderboard](../../results/leaderboard/), `nexttransformer/evaluation/scoring.py` applies
the [frozen weights](../../results/scoring/) to each run’s task scores. Published records retain their original aggregate.

## Tests, releases and publishing

| Path | What to look for |
|---|---|
| [`tests/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/tests) | Regression tests and example plugins in `tests/plugins/` |
| [`release/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/release) | Python distribution and Hugging Face method catalog |
| [`website/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/website) | Interactive observatory built with React and Vite |
| [`docs/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/docs) | English and Chinese guides, downloadable templates and the leaderboard generator |
| [`.github/`](https://github.com/Interactive-Active-AI/NextTransformer/tree/main/.github) | CI workflows, issue templates and README artwork |
| [Repository root](https://github.com/Interactive-Active-AI/NextTransformer) | [Code of conduct](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/CODE_OF_CONDUCT.md) and [security policy](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/SECURITY.md) |

See [the contribution guide](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/CONTRIBUTING.md) for the files and checks required for each type of change.

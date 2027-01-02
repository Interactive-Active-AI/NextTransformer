# Contributing

Choose a track from the [Contribute page](https://interactive-active-ai.github.io/NextTransformer/#contribute). The Dense 49B benchmark, [4K MoE comparison](https://interactive-active-ai.github.io/NextTransformer/#leaderboard?track=d768-240tpp) and 2K scaling study each have their own protocol.

## Contribute a residual operator

Follow the [Flash Residuals submission protocol](flash_residuals/CONTRIBUTING.md) for a reference implementation,
a fused kernel or a paired timing. A standalone operator submission does not require a formal architecture run.

## Join the 2K scaling study

Pick a T3 cell on the [Contribute page](https://interactive-active-ai.github.io/NextTransformer/#contribute) to find its reference code, outstanding work and coordination issue form. Consult the [T3 contribution guide](https://interactive-active-ai.github.io/NextTransformer/docs/scaling/contribute/) for all four families. The [T3 manifest](configs/scaling/t3.json) is a design specification. Formal training needs a corresponding verified implementation and cost proof.

## How to contribute

1. **Open an issue first** for a new method ([proposal form](https://github.com/Interactive-Active-AI/NextTransformer/issues/new/choose))
   or for any change to shared code. Questions and ideas go to
   [Discussions](https://github.com/Interactive-Active-AI/NextTransformer/discussions).
2. **Fork the repository** and work on a branch of your fork.
3. **For a new method**, discuss the run plan in the issue, then calibrate and test the plugin on your fork, complete a `--formal` run, and audit and export its result.
   Only then open one pull request into upstream `main` with the implementation and result together. Name the proposal issue with `Closes #N` so it closes on merge.
4. Run the local checks below before submitting. For Arena entries, preregister the fork commit and calibrated configuration in the proposal issue before the formal run.

By contributing you agree that your contribution is licensed under the [MIT License](LICENSE).

## What a pull request contains

| Contribution | Files | Guide |
|---|---|---|
| A T3 scaling contribution | The selected cell ID, implementation or cost proof, or a reviewed result under `results/scaling/runs/` | [T3 contribution guide](https://interactive-active-ai.github.io/NextTransformer/docs/scaling/contribute/) |
| A MoE method or result | An admitted configuration and cost proof under `moe/`, the formal record under `moe/results/<track>/` and its matching run audit | [MoE submission flow](moe/README.md#submitting-a-method) |
| A new Dense result for an existing method | `results/runs/<method>.json` from `export_run`, its audit `evidence/audits/<method>.json` from `audit_run`, a run-notes page, and the tables refreshed by `docs/scripts/generate.py` | [Submit a result](https://interactive-active-ai.github.io/NextTransformer/docs/guides/submit-a-result/) |
| A new Dense method | A plugin `nexttransformer/methods/<method>/`, a calibrated `configs/<family>/<method>.json` and its cost proof under `evidence/costs/`, tests, a model card `results/methods/<method>.json`, a source-notes entry, and the formal run artifacts from the row above | [Method plugins](https://interactive-active-ai.github.io/NextTransformer/docs/guides/plugins/) |
| Documentation or the website | Pages under `docs/`, code under `website/` | [Documentation README](docs/README.md), [website README](website/README.md) |
| A change to shared code | Agreed in an issue first; see the guide for the audit it needs | [Changing shared code](https://interactive-active-ai.github.io/NextTransformer/docs/guides/changing-shared-code/) |
| An arena entry | The method and audited formal result in one PR linked to the preregistration issue, plus the completed disclosure card with checkpoint and training log links | [Arena rules](https://interactive-active-ai.github.io/NextTransformer/docs/arena/rules/) |

## Local checks

```bash
uv sync --frozen --extra cpu
export CUDA_VISIBLE_DEVICES= NANOCHAT_DTYPE=float32 TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1
uv run python -m nexttransformer.checks.changes --base origin/main   # what your change needs
uv run python -m pytest -q -n auto                                   # the same fast suite CI runs
```

On pull requests and pushes to `main`, CI selects fast tests and site checks from the changed files.
To run the slow suite (`pytest -m slow`), start **Full tests** in Actions or add the `full-ci` label to a
pull request. Adding the label also checks every method against the base branch bit for bit. To test a later
revision of the pull request, remove and reapply the label.

## Rules that keep comparisons fair

- Never change the data, tokenizer, token budget, global batch, schedule, seed or evaluation points for one method.
- A new method changes no shared file; its cost proof covers its own plugin and the shared core.
- Published runs, their audits and cost proofs are never edited; a new version of a method gets a new method id.
- Publish complete formal runs only, with their cumulative audit; record failed attempts in the run notes.
- Keep machine details, local paths and credentials out of the repository. CI's public-content check enforces this.
- Keep code, comments and documentation in English (the Chinese documentation is a translation).

# Releasing the architecture library

The root project and `uv.lock` define the research environment. The smaller distribution
uses [release/pyproject.toml](pyproject.toml) and reads the version from
[nexttransformer/__init__.py](../nexttransformer/__init__.py). Keep the two project versions in sync.
Use separate environments for an installed library and an editable research checkout.

## Build and verify

Run these commands in a clean Linux checkout with `uv` available. Choose a fresh directory for each build.

```bash
set -euo pipefail
mkdir -p .agent-work
work=$(mktemp -d "$PWD/.agent-work/package.XXXXXX")
uv venv --python 3.11 "$work/tools"
uv pip install --python "$work/tools/bin/python" build twine
"$work/tools/bin/python" -I release/stage.py "$work/src"
"$work/tools/bin/python" -m build --installer uv --outdir "$work/dist" "$work/src"
"$work/tools/bin/python" -m twine check --strict "$work"/dist/*
"$work/tools/bin/python" -I release/check.py "$work/src" "$work/dist" > "$work/SHA256SUMS"
uv venv --python 3.11 "$work/clean"
py="$work/clean/bin/python"
uv pip install --python "$py" --no-deps torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python "$py" "$work"/dist/*.whl pytest
uv pip check --python "$py"
"$py" -I release/catalog.py --source "$work/source.json"
"$py" -I release/catalog.py "$work/methods.json"
diff -u "$work/source.json" "$work/methods.json"
cp tests/test_library*.py "$work/"
(cd "$work" && "$py" -I -m pytest -q test_library.py test_library_layers.py)
wheel=("$work"/dist/*.whl)
uv pip install --python "$py" "${wheel[0]}[transformers]"
uv pip check --python "$py"
(cd "$work" && "$py" -I -c 'import accelerate, nexttransformer.hf' && "$py" -I -m pytest -q test_library_hf.py)
```

Staging copies the selected tracked files into a new directory. Internal MoE and nanochat
imports move under `nexttransformer` in this directory only. The build backend creates a source
archive first and builds the wheel from that archive. Both outputs must match the staged contents.
The catalog ignores external plugin directories and compares the two registries on the same CPU
and PyTorch build. Step hashes are local parity checks, not cross-platform benchmarks.

## Publish a version

1. Check the [distribution workflow](../.github/workflows/publish.yml) and the research CI on
   the target `main` commit. A branch push or manual workflow run only builds and tests artifacts.
2. For the first release, configure a [pending PyPI publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
   for project `nexttransformer`, owner `Interactive-Active-AI`, repository `NextTransformer`,
   workflow `publish.yml` and environment `pypi`. Restrict the GitHub environment to release tags
   and review who can push those tags. Keep production credentials out of the repository.
3. Push the matching `vX.Y.Z` tag at the verified tip of `main`. The workflow requires identical
   package and tag versions and verifies the wheel on Python 3.10 and 3.13. The publishing job
   downloads those artifacts and uses OIDC. Only that job can request a token.
4. Confirm the index check retrieved the exact wheel from PyPI and passed its installed tests.
   Keep the checksums and per-interpreter catalogs with the release. If verification fails after
   upload, investigate before promoting the catalog. Use a new version for corrected files.

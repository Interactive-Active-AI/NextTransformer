---
title: Installation
description: Use the PyPI package in your own project or install the research environment from source.
---

To try a Dense or MoE architecture in your own project, follow the [PyPI and Hugging Face guide](../library/).
Its small examples run a forward pass, backpropagation and one training step on CPU.

## Install from source

For experiments or method development, use a separate environment with [uv](https://docs.astral.sh/uv/) and
the repository's `uv.lock`. The research environment uses Python 3.10–3.13. Formal training requires Linux with
NVIDIA GPUs (8 on one node, or 16 or 32 across nodes).

## GPU training environment

```bash
git clone https://github.com/Interactive-Active-AI/NextTransformer.git
cd NextTransformer
uv sync --frozen --extra gpu --extra upstream --extra tracking
source .venv/bin/activate
# Linear-attention methods on CUDA use the hash-pinned flash-linear-attention kernels:
uv pip install --no-deps --require-hashes -r requirements/linear.txt
```

The `gpu` extra installs PyTorch **2.9.1** with CUDA 12.8, the build every cost proof records. Formal runs need it;
research runs work with any build. `upstream` adds the optional FlashAttention-3 kernel hub and dataset tooling, and
`tracking` adds Weights & Biases (disabled unless you turn it on).

On a cluster where each job needs a self-contained environment, `launch/setup_environment.sh` creates one under a
persistent runtime directory from the same lock file:

```bash
bash launch/setup_environment.sh --site-config site.local.json --tracking --upstream
```

## CPU development environment

```bash
uv sync --frozen --extra cpu
export CUDA_VISIBLE_DEVICES= NANOCHAT_DTYPE=float32 TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1
uv run python -m pytest -q -n auto
```

The test suite builds every registered method at debug size, checks causality, gradients, checkpoint round trips, the
cost ledger and the published records. Slow tests (full-size cost audits, multi-rank data layouts) run with
`pytest -m slow`.

## Next

- [Prepare the data](../data/) once per machine or shared filesystem.
- Follow the [quick start](../quick-start/) to train on one node or several.

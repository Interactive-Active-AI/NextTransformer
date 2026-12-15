# Architecture library

Build a randomly initialized model from either registry without a dataset, tokenizer, or checkpoint.
Use Python 3.10–3.13 and PyTorch 2.9.1. In a fresh environment, install a
[verified distribution](https://github.com/Interactive-Active-AI/NextTransformer/actions/workflows/publish.yml)
with `python -m pip install /path/to/nexttransformer-<version>-py3-none-any.whl`.
The [standalone package](../../release/README.md) includes both registries and reference presets.
See [build instructions](../../release/RELEASING.md) to prepare a wheel from source.

For research, run `python -m pip install .` in a separate environment at the repository root.
The original experiment and training commands are unchanged.

## Run a small model

```python
import torch
from nexttransformer import library as nt

print(nt.list_models("dense"))
print(nt.list_models("moe"))

for name in ("dense/mhc", "moe/more"):
    model = nt.create_model(name, size="tiny")
    tokens = torch.arange(1, 10).unsqueeze(0)
    x, targets = tokens[:, :-1], tokens[:, 1:]
    logits = model(x)
    loss = model(x, targets=targets)
    loss.backward()
    print(name, logits.shape, loss.item())
```

`list_models()` discovers both local registries, including installed method plugins.
The prefix is required because methods such as `dense/mhc` and `moe/mhc` have different implementations.
`dense/dense_full` is the full-attention baseline. `dense/dense` is the historical SSSL cost anchor.

The returned module uses its original PyTorch forward signature. Inputs and targets have shape
`[batch, sequence]`. Supply already shifted targets and use `-1` to ignore a position.
Use the method's native training code for schedule-dependent behavior, router balancing and auxiliary losses.
The example checks differentiation only.

## Customize an architecture

```python
from nexttransformer import library as nt

dense = nt.create_model("dense/mhc", width=128, heads=4, layers=3,
                        vocab_size=1024, sequence_len=128, residual_streams=4)
moe = nt.create_model("moe/more", width=128, routed_experts=16,
                      top_k=2, options={"groups": 8}, seed=7)
```

- The default is a CPU-sized `tiny` configuration. Overrides start from the tiny preset.
  The Dense MLP defaults to four times the requested width. For built-in looped models use
  `pre_layers`, `core_layers` and `post_layers` instead of `layers`.
- Use the native [Dense](../models/config.py) or [MoE](../../moe/model.py) field names.
  A partial `options` mapping overrides only named plugin options. Inspect `model.config` for the
  effective dimensions. Plugins can constrain dimensions. MoE keeps independent head and expert widths.
- Dense construction in this API defaults to `value_embeddings=False`. This removes the standard
  per-layer value tables and gates while preserving token embeddings, value projections and plugin memory
  such as Hydra's n-grams. Pass `value_embeddings="native"` (or `True`) to follow the method's
  original policy. Methods such as GQA remain VE-free. MoE does not accept this option.
- The tiny presets use the native debug paths. Accelerator-specific kernels can require additional
  dependencies. Small-model results do not establish performance or training equivalence at full size.

## Inspect a reference architecture

```python
from nexttransformer import library as nt

print(nt.reference_tracks("moe/more"))
dense_cfg = nt.reference_config("dense/dense_full")
moe_cfg = nt.reference_config("moe/more", track="d768-240tpp")
for cfg in (dense_cfg, moe_cfg):
    model = nt.create_model(cfg, device="meta")
    print(cfg.name, sum(p.numel() for p in model.parameters()))
```

Reference mode reads and validates the original configuration files, including the native VE policy
and the exact MoE track options. It rejects overrides. Use `device="meta"` for shape inspection
without allocating full-size weights. Omit it only when you have room to initialize the full model.
The model starts from scratch. Reference shapes alone do not reproduce a published experiment.

## Keep a reproducible recipe

```python
import json
from nexttransformer import library as nt

cfg = nt.create_config("dense/hc", seed=17)
saved = json.dumps(cfg.to_dict())
model = nt.create_model(nt.config_from_dict(json.loads(saved)))
assert model.library_config.fingerprint == cfg.fingerprint
```

The recipe records the library version, qualified name, size preset, seed, native fields and plugin options.
A disabled VE policy is explicit in the Dense configuration. The library fingerprint is separate from
experiment hashes. Keep the source revision and environment with your recipe. Use the existing
[Dense](../../README.md#quick-start) and [MoE](../../moe/README.md) entry points for formal runs.

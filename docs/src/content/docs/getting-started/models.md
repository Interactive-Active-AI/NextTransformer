---
title: Models API
description: Build, load, evaluate and sample any registered method from Python.
---

Every built-in method and every plugin is built through one interface.

```python
from nexttransformer.models import build_model, load_model, METHODS, FAMILY
from nexttransformer.models.config import candidate_config, debug_config

model = build_model(debug_config("dsa"))                       # a registered method at debug size (CPU-friendly)
model, saved = load_model("runs/dsa/checkpoint_00046875", "cuda")   # a trained checkpoint
print(len(METHODS), sorted(set(FAMILY.values())))
```

For formal use, admit the configuration first; admission checks the cost proof against the code and PyTorch build:

```python
from nexttransformer.protocol.admission import admit_config
from nexttransformer.models import build_model
from nexttransformer.training.optimizer import build_optimizer

config, proof = admit_config("configs/linear/kda.json")
model = build_model(config, "cuda")
model.set_training_stage(0)   # decide trainable parameters before building the optimizer and DDP
optimizer = build_optimizer(model)
```

## Calling a model

- `model(x, y)` returns the scalar training objective (cross-entropy plus any registered auxiliary loss).
- `model(x)` returns float32 logits.
- `model(x, y, loss_reduction="none")` returns plain per-token cross-entropy without auxiliary terms; BPB uses this.
- `model(x, embed_override=(mask, values))` replaces the token embedding at the masked positions; see below.
- `model.eval()` selects the registered evaluation depth or exit policy.
- `last_lm_loss`, `last_aux_loss`, `last_stats` and `last_trace` expose diagnostics of the last call.

Set the optimizer step with `set_step(step)` and each microbatch's first global row with `set_row_offset(row_id)`;
methods with keyed randomness, such as Huginn's sampled depth, depend on them.

## Replacing embeddings

For rows that carry something other than tokens, such as image patches, an optional argument replaces the
embedding at given positions:

```python
mask = torch.zeros(x.shape, dtype=torch.bool); mask[:, 1:5] = True   # an id that stands for something other than a token
values = torch.randn(int(mask.sum()), config.width, dtype=model.transformer.wte.weight.dtype, device=x.device)
logits = model(x, embed_override=(mask, values))                      # with targets: the training objective, as above
```

- `mask` is a `bool` tensor shaped like `x`. `values` is `(N, width)` with one row per True position, in
  row-major order (the order `masked_scatter` takes), on the device of `x` and in the embedding dtype.
- At a True position the token embedding `transformer.wte` returns that row of `values`, where every method
  reads the embedding, before the shell's normalization and smear. Every table of `value_embeds` returns zeros
  there, since the id selects no learned value. The other positions are unchanged.
- Gradients flow to `values`. A method without value embeddings only replaces the token embedding.
- The override is scoped to the call that asked for it, on the model it was given to. `(mask, values)` is held
  for that one invocation in a context variable owned by the model and read by forward hooks on its embedding
  modules; a plain or overridden call on the same model in another thread or task reads its own context, and a
  call on another model reads that model's variable, so overlapping calls never see each other's mask or values.
  The hooks are installed at build time, or on the first overridden call of a directly constructed
  `ReferenceLM(config)`, and a copied model (`copy.deepcopy`) gets its own context. Without the argument the
  hooks do nothing and every method computes what it did.
- A row of `values` is required for every True position; the count is read on the host (`mask.sum()`), so a call
  with an override synchronizes the device once before the embeddings are read. Because of that host read, an
  overridden call cannot be captured in a CUDA graph.
- The cost audit covers every operator the override uses, so an override adds nothing to the forward count;
  the gradient into `values` is one `scatter_add`.
- Every method built from a `ModelConfig` takes the argument, plugins with a `model` hook included
  ([plugin guide](../guides/plugins/)). The historical native track does not; the opt-in `--speedups` runtime
  forwards it through the same mechanism.

## Evaluate and sample

```bash
python -m nexttransformer.evaluate --checkpoint runs/dsa/checkpoint_00046875 --output eval.json --eval bpb,core
python -m nexttransformer.generate --help
```

Checkpoints store tensors by parameter name and a plain-dictionary configuration, so they load without pickled code.
Parameter names and configuration fields are part of checkpoint compatibility.

## Families and modules

| Module | Contents |
|---|---|
| `registry.py` | Registered methods and their families |
| `config.py` | `ModelConfig`, hybrid layouts, candidate and debug configurations |
| `backbone.py` | The nanochat d24 GPT backbone (byte-pinned upstream file) |
| `lm.py` | `ReferenceLM`: assembles every registered method from the backbone and the family mixers |
| `looped.py`, `sparse.py`, `linear.py`, `residual.py`, `others.py` | Family implementations |
| `native/` | The historical native track: SSSL, MoR, LoopFormer, Circle Loop |
| `plugins.py` | The plugin interface for contributed methods in `nexttransformer/methods/` |

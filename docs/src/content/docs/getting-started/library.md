---
title: Dense and MoE architecture library
description: Build Dense and MoE models in PyTorch and Hugging Face Transformers, compare logits and train from scratch with Trainer on a single device.
---

The [NextTransformer package on PyPI](https://pypi.org/project/nexttransformer/) uses the same method IDs
in PyTorch and Hugging Face Transformers. For example, `dense/mhc` and `moe/mhc` select the Dense and
MoE variants of mHC. Change the ID to `moe/more` to run MoRE on the same input.

Start with eight token IDs on CPU. The examples initialize models from scratch, check that both APIs
produce matching logits and run one optimizer step with `Trainer`. You need no tokenizer, dataset
or pretrained weights.

To pick a method first, open the [Hugging Face Space](https://huggingface.co/spaces/NextTransformer/Methods).
Select a method and switch between **PyTorch** and **Transformers** to copy the matching install command and code.

## Choose an installation

Use a fresh Python 3.10–3.13 environment outside the research checkout. The 0.2.0 release uses PyTorch 2.9.1
and includes **52 Dense methods and 13 MoE methods**. Choose one row for the features you want.

| Install | What you get |
| --- | --- |
| `pip install nexttransformer` | The local model registry and [standalone PyTorch layers](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/layers/README.md) for HC, mHC, attention residuals and causal self-attention |
| `pip install 'nexttransformer[hf]'` | The base package plus `huggingface_hub` for catalog queries |
| `pip install 'nexttransformer[transformers]'` | The base package plus Transformers and Accelerate for AutoClasses and Trainer |

The names in brackets select optional dependencies. Keep the quotes in your shell.
This command installs both sets of dependencies and pins the package version used below.

```bash
python -m pip install 'nexttransformer[hf,transformers]==0.2.0'
```

The separate `[gpu]` extra provides some accelerator dependencies. Check each method's kernel and precision
requirements before moving to CUDA. For benchmark runs use the [research installation](../installation/).

## Run a model in PyTorch

The base install works offline. The family prefix distinguishes methods such as `dense/mhc` and `moe/mhc`.

```python
import torch
from nexttransformer import library as nt

print(len(nt.list_models("dense")), len(nt.list_models("moe")))
ids = torch.arange(1, 9).unsqueeze(0)
for name in ("dense/mhc", "moe/more"):
    model = nt.create_model(name, seed=42)
    print(name, model(ids).shape)
    loss = model(ids[:, :-1], targets=ids[:, 1:])
    loss.backward()
```

The first line prints `52 13` with a clean 0.2.0 install. The two outputs have shapes
`[1, 8, 64]` and `[1, 8, 512]` for batch, sequence and vocabulary. The native PyTorch API expects
next-token targets shifted by the caller. Use `-1` to ignore a target.

Tiny and custom Dense models omit standard value embeddings (VE) by default.
Use `nt.create_model("dense/mhc", value_embeddings="native")` to restore the method's original policy.
Reference configurations preserve the experiment's VE settings. Omit this argument for MoE.
See the [architecture API](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/library/README.md)
for custom sizes and reference models on the meta device.

## Use Transformers locally

NextTransformer is [registered on the Hugging Face Hub](https://github.com/huggingface/huggingface.js/pull/3066)
as a third-party model library. Install the `[transformers]` extra and import `nexttransformer.hf` in each
Python process. That import registers the local mappings for `AutoConfig`, `AutoModel` and `AutoModelForCausalLM`.
Transformers alone does not include these architectures.

```python
import torch
from nexttransformer.hf import NextTransformerConfig
from transformers import AutoModelForCausalLM

ids = torch.arange(1, 9).unsqueeze(0)
config = NextTransformerConfig.from_method("dense/mhc", seed=42)
model = AutoModelForCausalLM.from_config(config)
output = model(input_ids=ids, labels=ids)
output.loss.backward()
print(output.logits.shape, output.loss.item())
```

Pass **unshifted** labels here. The adapter shifts them once and ignores `-100`.
For features, use `AutoModel.from_config(config)` and read `last_hidden_state`.

### One step with Trainer

Include `NextTransformerCallback` so the model updates its training state at the correct step.
This CPU example accumulates two microbatches and disables checkpoint saving.

```python
from nexttransformer.hf import NextTransformerCallback, NextTransformerConfig
from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

config = NextTransformerConfig.from_method("moe/more")
rows = [[1, 2, 3, 0, 5, 6, 7, 8], [4, 5, 6, 0, 8, 9, 10, 11]]
trainer = Trainer(
    model=AutoModelForCausalLM.from_config(config),
    args=TrainingArguments(
        output_dir="trainer-output", use_cpu=True, max_steps=1,
        per_device_train_batch_size=1, gradient_accumulation_steps=2,
        optim="adamw_torch", save_strategy="no", report_to="none",
    ),
    train_dataset=[{"input_ids": row, "labels": row} for row in rows],
    callbacks=[NextTransformerCallback()],
)
print(trainer.train().global_step)
```

The [adapter](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/hf/README.md)
supports single-device training from scratch on full sequences. Version 0.2.0 does not provide pretrained
weight loading, generation, a KV cache, distributed training or checkpoint resume through the adapter.
For released weights follow the individual [Hub model cards](https://huggingface.co/NextTransformer/models).

## Compare logits

When moving a PyTorch experiment to Transformers, check the outputs before the first optimizer step.
This example builds two independent models for each method with the same input, vocabulary size and seed.

```python
import torch
from nexttransformer import library as nt
from nexttransformer.hf import NextTransformerConfig
from transformers import AutoModelForCausalLM

ids = torch.arange(1, 9).unsqueeze(0)
with torch.no_grad():
    for method in ("dense/mhc", "moe/mhc", "moe/more"):
        native = nt.create_model(method, vocab_size=1024, seed=42).eval()
        config = NextTransformerConfig.from_method(method, vocab_size=1024, seed=42)
        lm = AutoModelForCausalLM.from_config(config).eval()
        assert native.library_config.fingerprint == config.to_library_config().fingerprint
        torch.testing.assert_close(native(ids), lm(input_ids=ids).logits)
        print(method, "OK")
```

The first check compares configuration fingerprints covering the package version, method ID, dimensions,
plugin options and seed. The second compares the `[1, 8, 1024]` logits across APIs for each method.
Each successful pair prints `OK`. The fingerprint identifies the initialization settings and excludes trained weights.

## Check the Hub for new methods

With the `[hf]` extra, compare the latest verified release with your installed methods.

```python
from nexttransformer import library as nt

catalog = nt.hub_catalog()
print(catalog["version"])
print(sorted(set(catalog["methods"]) - set(nt.list_models())))
```

An empty list means every method in the catalog is already installed. You can also list just the published
MoE methods with `nt.list_models("moe", source="hub")` or inspect a specific release with
`nt.hub_catalog(version="0.2.0")`.

The Space refreshes after each verified PyPI release. Catalog queries read JSON only.
To install new implementations, upgrade the package with your chosen extras and restart Python.

```bash
python -m pip install --upgrade 'nexttransformer[hf,transformers]'
```

# Local Transformers integration

Install the optional dependencies in a fresh Python 3.10–3.13 environment. The research
environment remains separate. The base wheel and the [standalone layers](../layers/README.md)
work without Transformers.

```bash
python -m pip install 'nexttransformer[transformers]==0.2.0'
```

## Start from a method

Importing `nexttransformer.hf` registers three local AutoClass mappings in the current process.
This is an extension of Transformers. The models are initialized locally from a recipe.
There is no model download, checkpoint conversion or remote code execution.

```python
import torch
from nexttransformer.hf import NextTransformerConfig
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
cfg = NextTransformerConfig.from_method("dense/mhc", seed=42)
lm = AutoModelForCausalLM.from_config(cfg)
out = lm(input_ids=ids, labels=ids)
out.loss.backward()
print(out.logits.shape, out.loss.item())

moe = AutoConfig.for_model("nexttransformer", method="moe/more")
features = AutoModel.from_config(moe)(input_ids=ids).last_hidden_state
print(features.shape)
```

- Use `from_method` with any [library preset or custom dimensions](../library/README.md).
  Dense defaults to standard VE off. Use `value_embeddings="native"` for the method's original
  policy. For MoE, leave this setting out. Qualified IDs keep the two families separate.
- The full library recipe is stored in the config. `cfg.save_pretrained(folder)` writes just
  `config.json`. In another process import `nexttransformer.hf` and use
  `AutoConfig.from_pretrained(folder, local_files_only=True)`, then build with `from_config`.
  Pin the package version when reusing a recipe. Keep weights outside this workflow.
- To inspect a large reference preset, use
  `cfg = NextTransformerConfig.from_method("moe/more", size="reference", track="d768-240tpp")`
  and `AutoModelForCausalLM.from_config(cfg, device="meta")`. Reference presets keep the original
  VE policy. Omitting the meta device allocates real parameters.
- `AutoModel` returns the final normalized features passed to the vocabulary projection,
  including Ouro's selected exit at evaluation time. It runs the native head as part of the
  forward. Use `AutoModelForCausalLM` for training. Both expose the underlying model as `.native`.

## One optimizer update with Trainer

This CPU example uses two microbatches, no logging services and no checkpoint writes.

```python
from nexttransformer.hf import NextTransformerCallback, NextTransformerConfig
from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

config = NextTransformerConfig.from_method("moe/mhc")
model = AutoModelForCausalLM.from_config(config)
rows = [[1, 2, 3, 0, 5, 6, 7, 8], [4, 5, 6, 0, 8, 9, 10, 11]]
args = TrainingArguments(
    output_dir="trainer-output", max_steps=1, use_cpu=True,
    per_device_train_batch_size=1, gradient_accumulation_steps=2,
    optim="adamw_torch", save_strategy="no", report_to="none",
)
trainer = Trainer(
    model=model, args=args,
    train_dataset=[{"input_ids": row, "labels": row} for row in rows],
    callbacks=[NextTransformerCallback()],
)
trainer.train()
```

Include the callback for training. It coordinates Dense optimizer steps, Huginn row offsets,
Ouro stages, MoE quantile balancing and MoR accounting. It supports single-device training
from scratch with the model's own loss. Leave label smoothing off. Each microbatch contributes
its mean objective, following native accumulation. This example uses the Trainer optimizer.
Use the research entry points for the benchmark optimizer, data order, budgets and evaluation.

## Input and loss contract

| Input or output | Semantics |
| --- | --- |
| `input_ids` | Integer tensor of shape [batch, time] within the configured context. The historical `dense/dense` anchor needs at least two tokens per row. |
| `labels` | Unshifted int64 targets, same shape as IDs. The adapter shifts once, drops the unmatched last prediction and translates `-100` to the native ignore index. |
| `attention_mask` | Optional binary mask of the same shape. Each row needs a single contiguous span of real tokens. Interior holes and empty rows fail explicitly. |
| Padding | Padded rows run individually. Only real tokens enter convolutions, attention and routing. Padded outputs are zero and row objectives are weighted by supervised token count. Padded MoE training needs `qb_group_rows=1`. |
| Documents | Preserve native segmentation. The tiny MoE separator is token 0. Keep its mask at 1. The separator remains a prediction target unless you set the corresponding label to `-100`. Dense follows each method's own causal context. |
| Loss | Training keeps native auxiliary terms, including Ouro's mixture of exits and MoR's depth loss. Evaluation reports token cross entropy. A batch with no supervised targets returns zero. |

The tested path is full-sequence computation with FP32 master parameters. Accelerator-specific
methods also need their native kernels and precision. The adapter does not provide a KV cache,
generation, distributed training, checkpoint resume or per-layer hidden-state histories.
The CPU checks cover small presets and compare native parameters, logits, loss and gradients.
The reference checks inspect shapes only. These checks do not establish model quality.

### CUDA notes

The tiny examples above run on CPU. For a small CUDA check, use a supported head size
for `dense/inkling_rel` (for example `width=64, heads=2`). The adapter scopes PyTorch's math
SDPA to rotary MLA with an unaligned value slice. For Dense chunked linear methods the
`backend="reference"` override selects the PyTorch reference path on a tiny preset.
The optimized FLA path needs compatible kernels, shapes and BF16. On CUDA, the MoE
delta variants need FLA and `moe/mamba3_siso` uses the separate Mamba-3 SISO kernel.
The CPU implementations require none of these optional kernels.

# NextTransformer

Build randomly initialized Dense and Mixture-of-Experts language models in PyTorch.
Start on a CPU with a short token sequence. No checkpoint, tokenizer or training data is required.

```sh
python -m pip install nexttransformer
```

Use Python 3.10–3.13 and PyTorch 2.9.1. To select a CPU or CUDA build, install
[PyTorch](https://pytorch.org/get-started/previous-versions/) first in a fresh environment.
The optional `nexttransformer[gpu]` extra adds kernels for compatible accelerators.
For optional local Transformers support, install `nexttransformer[transformers]`.
The `nexttransformer[hf]` extra is sufficient for online catalog queries.

## Use Transformers locally

```python
import torch
from nexttransformer.hf import NextTransformerConfig
from transformers import AutoModelForCausalLM

cfg = NextTransformerConfig.from_method("dense/mhc")
model = AutoModelForCausalLM.from_config(cfg)
ids = torch.arange(1, 9).unsqueeze(0)
out = model(input_ids=ids, labels=ids)
out.loss.backward()
print(out.logits.shape, out.loss.item())
```

The [Transformers guide](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/hf/README.md)
covers the local AutoClass mappings, unshifted labels, padding and the single-device Trainer callback.
Use [standalone PyTorch layers](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/layers/README.md)
to reuse HC, mHC, AttnRes and causal self-attention in your own architectures.

## Try a method

```python
import torch
from nexttransformer import library as nt

print(nt.list_models())
tokens = torch.arange(1, 10).unsqueeze(0)
for name in ("dense/mhc", "moe/more"):
    model = nt.create_model(name)
    loss = model(tokens[:, :-1], targets=tokens[:, 1:])
    loss.backward()
    print(name, loss.item())
```

Tiny Dense models omit standard value embeddings by default. Pass
`value_embeddings="native"` to use the method's original setting. Reference configurations
preserve the experiment architecture. Inspect one without allocating full-size parameters.

```python
from nexttransformer import library as nt

cfg = nt.reference_config("moe/more", track="d768-240tpp")
model = nt.create_model(cfg, device="meta")
print(sum(p.numel() for p in model.parameters()))
```

[API examples](https://github.com/Interactive-Active-AI/NextTransformer/blob/main/nexttransformer/library/README.md)
cover custom dimensions and reproducible configurations. Use the
[research repository](https://github.com/Interactive-Active-AI/NextTransformer)
for training, evaluation, data preparation, and published results.

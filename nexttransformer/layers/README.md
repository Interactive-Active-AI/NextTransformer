# Reusable PyTorch layers

The layers ship with the base `nexttransformer` package. They reuse the Dense reference
implementations and initialize their own parameters. No model registry, VE table, checkpoint
or Transformers installation is needed to construct a layer.

```python
import torch
from torch import nn
from nexttransformer.layers import (
    AttentionResidual, CausalSelfAttention, HyperConnections, ManifoldHyperConnections,
)

x = torch.randn(2, 8, 48, requires_grad=True)
route = ManifoldHyperConnections(width=48, streams=4, index=0)
attention = CausalSelfAttention(width=48, heads=2)
branch = nn.Sequential(nn.RMSNorm(48, elementwise_affine=False), attention)
streams = route(route.expand(x), branch)
hidden = streams.sum(dim=2)
read = AttentionResidual(48)
out = read([x, hidden])
out.square().mean().backward()
print(out.shape)
```

| Layer | Contract |
| --- | --- |
| `HyperConnections` | Dynamic HC. Use one instance per sublayer. The zero-based index selects the initial read stream. |
| `ManifoldHyperConnections` | Same interface with a Sinkhorn-projected mixing matrix. Defaults to four streams, twenty iterations and a gate scale of 0.01. |
| `AttentionResidual` | One trainable depth query per read. Supply a list of [batch, time, width] sources, including the current partial sum. The initial read is a uniform average. |
| `CausalSelfAttention` | Native RoPE and QK normalization on [batch, time, width]. Optional `kv_heads` enables GQA. A positive `window` includes the current token. The output projection starts at zero, as in the reference. Use unpadded rows. |

The caller owns sublayers, pre-normalization, any additional masks and the lifetime of residual
streams. Register branches as children of your own module so the optimizer sees their weights.
HC and mHC receive [batch, time, streams, width] and return the same shape. Start with
`route.expand(x)`, keep the streams between sublayers and sum once at the end. The `read`
and `write` methods are also available for branches that return multiple outputs.
For a complete architecture use the [model library](../library/README.md).

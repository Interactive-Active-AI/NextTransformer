"""Independent components use the reference parameters and equations."""

import pytest
import torch

from nexttransformer import library as nt
from nexttransformer.layers import (
    AttentionResidual,
    CausalSelfAttention,
    HyperConnections,
    ManifoldHyperConnections,
)
from nexttransformer.models.backbone import norm
from nexttransformer.models.residual import depth_attention


@pytest.mark.parametrize(
    "name,cls", [("dense/hc", HyperConnections), ("dense/mhc", ManifoldHyperConnections)]
)
def test_stream_layer(name, cls):
    ref = nt.create_model(name).residual_maps[1]
    layer = cls(48, index=1)
    torch.testing.assert_close(layer.state_dict(), ref.state_dict(), rtol=0, atol=0)
    x = torch.randn(2, 8, 48, requires_grad=True)
    streams = layer.expand(x)
    branch = torch.nn.Linear(48, 48)
    out = layer(streams, branch)
    h, mixed, weights = ref.read(streams)
    torch.testing.assert_close(out, ref.write(mixed, branch(h), weights))
    out.sum(dim=2).square().mean().backward()
    for p in [x, *layer.parameters(), *branch.parameters()]:
        assert p.grad is not None and p.grad.isfinite().all()
    with pytest.raises(ValueError, match="branch"):
        layer(streams, lambda h: h[..., :1])
    with pytest.raises(ValueError, match="streams"):
        layer(x, branch)


def test_attention_residual():
    layer = AttentionResidual(48)
    sources = [torch.randn(2, 8, 48, requires_grad=True) for _ in range(3)]
    torch.testing.assert_close(layer(sources), torch.stack(sources).mean(0))
    with torch.no_grad():
        layer.query.normal_()
    out = layer(sources)
    torch.testing.assert_close(out, depth_attention(layer.query, sources, [norm(x) for x in sources]))
    out.square().mean().backward()
    assert layer.query.grad.norm() > 0 and all(x.grad is not None for x in sources)
    with pytest.raises(ValueError):
        layer([])
    with pytest.raises(ValueError):
        layer([sources[0], sources[1][:, :1]])


def test_native_attention_and_causality():
    native = nt.create_model("dense/dense_full")
    ref = native.transformer.h[0].attn
    layer = CausalSelfAttention(48, 2)
    assert layer.ve_gate is None and not layer.c_proj.weight.any()
    with torch.no_grad():
        ref.c_proj.weight.normal_()
    layer.load_state_dict(ref.state_dict(), strict=True)
    x = torch.randn(2, 8, 48, requires_grad=True)
    y = layer(x)
    torch.testing.assert_close(y, ref(x, None, (native.cos[:, :8], native.sin[:, :8]), (-1, 0), None))
    torch.testing.assert_close(y[:, :5], layer(x[:, :5]))
    y.square().mean().backward()
    assert x.grad.norm() > 0
    local = CausalSelfAttention(48, 4, kv_heads=2, window=3)
    with torch.no_grad():
        local.c_proj.weight.normal_()
    z = x.detach().clone()
    z[:, :4].zero_()
    torch.testing.assert_close(local(x)[:, 6:], local(z)[:, 6:])
    with pytest.raises(ValueError):
        CausalSelfAttention(48, 4, kv_heads=3)
    with pytest.raises(ValueError):
        ManifoldHyperConnections(32, iterations=0)

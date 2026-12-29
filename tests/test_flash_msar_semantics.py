"""Run both MSAR schedules with identical residual parameters and sublayers."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from flash_residuals.benchmarks.model import BenchmarkTransformerLM
from nexttransformer.methods.msar import MSARModel
from nexttransformer.methods.msar.ops import DepthRead, TemporalAugmentation


@pytest.mark.parametrize("layers", [1, 3, 4, 7, 23])
def test_standalone_msar_matches_plugin(layers):
    torch.manual_seed(127 + layers)
    d = 64
    model = BenchmarkTransformerLM(method="msar_torch", width=d, layers=layers, heads=1, vocab_size=17)
    x = torch.randn(2, 13, d, requires_grad=True)
    idx = torch.zeros(x.shape[:2], dtype=torch.long)
    count = 2 * layers - 1

    # Isolate the residual schedule. Both sides call the very same SDPA and MLP.
    shell = SimpleNamespace(
        config=SimpleNamespace(n_layer=layers),
        block_sizes=tuple(min(3, layers - start) for start in range(0, layers, 3)),
        msar_initial=TemporalAugmentation(d),
        msar_writes=nn.ModuleList(TemporalAugmentation(d) for _ in range(count)),
        residual_maps=nn.ModuleList(DepthRead(d) for _ in range(count)),
        transformer=SimpleNamespace(h=[SimpleNamespace(mlp=mlp) for mlp in model.mlps]),
        _embed_reference=lambda _: x,
        _attention_branch=lambda h, idx, k: model._run_sublayer(h, 2 * k, prenormed=False),
        _record=lambda *args, **kwargs: None,
    )
    common = [x, *model.attns.parameters(), *model.mlps.parameters()]
    actual_inputs, expected_inputs = common.copy(), common.copy()
    for name in ("msar_initial", "msar_writes", "residual_maps"):
        actual, expected = getattr(model, name), getattr(shell, name)
        with torch.no_grad():
            for param in actual.parameters():
                param.normal_(std=0.07)
        expected.load_state_dict(actual.state_dict(), strict=True)
        actual_inputs.extend(actual.parameters())
        expected_inputs.extend(expected.parameters())

    output = model._msar_hidden(x)
    reference, _ = MSARModel._ordinary_hidden(shell, idx)
    torch.testing.assert_close(output, reference, rtol=0, atol=0)
    upstream = torch.randn_like(output)
    grads = torch.autograd.grad(output, actual_inputs, upstream)
    oracle = torch.autograd.grad(reference, expected_inputs, upstream)
    for grad, expected in zip(grads, oracle, strict=True):
        torch.testing.assert_close(grad, expected, rtol=0, atol=0)

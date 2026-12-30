"""MSAR fallback reads must respect the caller's strides and coefficient precision."""

import pytest
import torch

from flash_residuals.modules.msar import DepthRead
from flash_residuals.utils.precision import HAS_TRITON

pytestmark = pytest.mark.skipif(not HAS_TRITON or not torch.cuda.is_available(), reason="needs CUDA Triton")


def _interleave(x):
    # Plain pointer arithmetic would read the sentinel between adjacent elements.
    return torch.stack((x, torch.full_like(x, 8)), dim=-1)[..., 0]


@pytest.mark.parametrize("width,rows", [(256, 32), (1536, 2048)])
def test_live_strided_parameters_and_partial(width, rows):
    from flash_residuals.ops.msar.fused import live

    torch.manual_seed(37)
    layer = DepthRead(width).cuda()
    with torch.no_grad():
        layer.query.normal_(std=0.02)
        layer.bias_pre.normal_(std=0.1)
    v = torch.randn(1, rows, 4, width, device="cuda", dtype=torch.bfloat16)
    p = _interleave(torch.randn_like(v)).requires_grad_()
    lse = torch.randn(v.shape[:-1], device="cuda")
    dy = torch.randn(1, rows, width, device="cuda")

    def evaluate(partial):
        h = live(layer, v, lse, partial, prenorm=width == 1536)
        return h, torch.autograd.grad(h, (partial, *layer.parameters()), dy)

    expected = evaluate(p.contiguous())
    for name in ("query", "proj_pre", "bias_pre"):
        setattr(layer, name, torch.nn.Parameter(_interleave(getattr(layer, name))))
    torch.testing.assert_close(evaluate(p), expected, rtol=0, atol=0)


@pytest.mark.parametrize("recompute", [False, True])
def test_ordered_read_strided_sources(recompute):
    from flash_residuals.ops.msar.fast_read import KeyBank, ordered_read
    from flash_residuals.ops.msar.fused import live

    torch.manual_seed(79)
    layer = DepthRead(256).cuda()
    q = (torch.randn(1, 4, 256, device="cuda") * 0.05).requires_grad_()
    values = [
        torch.randn(1, 35, 4, 512, device="cuda", dtype=torch.bfloat16)[..., ::2].requires_grad_()
        for _ in range(2)
    ]
    dy = torch.randn(1, 35, 256, device="cuda")

    def evaluate(sources):
        bank = KeyBank(len(sources))
        for value in sources:
            bank.append(value)
        v, lse, recipes = ordered_read(q, sources, bank, recompute=recompute)
        h = live(layer, v[0], lse[0], None, history=recipes[0] if recompute else None)
        return v, h, torch.autograd.grad(h, (q, *sources, layer.proj_pre), dy)

    torch.testing.assert_close(evaluate(values), evaluate([v.contiguous() for v in values]), rtol=0, atol=0)


@pytest.mark.parametrize("method", ["msar_fast", "msar_recompute_fast"])
def test_bf16_parameters_forward_and_backward(method):
    from flash_residuals.benchmarks.model import BenchmarkTransformerLM

    torch.manual_seed(42)
    model = BenchmarkTransformerLM(method=method, width=256, layers=4, vocab_size=64).cuda().bfloat16()
    ids = torch.randint(64, (2, 16), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(ids, ids)
    loss.backward()
    assert torch.isfinite(loss)
    for p in model.parameters():
        assert p.grad is not None and p.grad.dtype == torch.bfloat16 and torch.isfinite(p.grad).all()

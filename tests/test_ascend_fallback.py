"""The optional NPU math can be checked without an NPU runtime."""
import pytest
import torch
from torch.nn import functional as F

from nanochat import ascend
from nanochat.flash_attention import _sdpa_attention


@pytest.mark.parametrize("length,keys,window,gqa", [(7, 7, -1, False), (7, 7, 2, True),
                                                     (1, 8, 3, False), (3, 8, 2, True)])
def test_explicit_attention_matches_sdpa_and_gradients(monkeypatch, length, keys, window, gqa):
    gen = torch.Generator().manual_seed(23)
    def sample(heads, tokens):
        return torch.randn(2, tokens, heads, 8, generator=gen).transpose(1, 2).requires_grad_()

    q = sample(4, length)
    k, v = (sample(2 if gqa else 4, keys) for _ in range(2))
    grad = torch.randn(q.shape, generator=gen)

    def run():
        y = _sdpa_attention(q, k, v, (window, 0), gqa)
        return y, *torch.autograd.grad(y, (q, k, v), grad)

    reference = run()
    # Exercise the real caller's mask alignment on CPU with both kernels.
    monkeypatch.setattr(F, "scaled_dot_product_attention", ascend.attention)
    torch.testing.assert_close(run(), reference, atol=2e-6, rtol=1e-5)


def test_cpu_dispatch_does_not_depend_on_ascend(monkeypatch):
    monkeypatch.setattr(ascend, "ENABLED", True)
    monkeypatch.setattr(ascend, "attention", None)
    x = torch.randn(1, 2, 5, 8)
    torch.testing.assert_close(_sdpa_attention(x, x, x, (-1, 0), False),
                               F.scaled_dot_product_attention(x, x, x, is_causal=True))


def test_inference_then_training_with_the_same_causal_mask():
    x = torch.randn(1, 2, 13, 8, requires_grad=True)
    with torch.inference_mode():
        ascend.attention(x, x, x, is_causal=True)
    y = ascend.attention(x, x, x, is_causal=True)
    # Evicting the mask must not invalidate the one saved for backward.
    ascend.attention(x[:, :, :4], x[:, :, :4], x[:, :, :4], is_causal=True)
    y.sum().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_muon_norms_cover_rectangular_matrices_and_zero_rows(dtype):
    x = torch.randn(3, 5, 11, generator=torch.Generator().manual_seed(4), dtype=dtype)
    x[0] = 0
    x[1, 2] = 0
    target, rows = ascend.row_norms(x)
    torch.testing.assert_close(target, x.float().norm(dim=(-2, -1), keepdim=True) / 5**0.5)
    torch.testing.assert_close(rows, x.float().norm(dim=-1, keepdim=True).clamp_min(1e-6))
    assert torch.isfinite(x * (target / rows).to(dtype)).all()

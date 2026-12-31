"""Regression tests for fused MSAR DepthRead parameter layouts and strides."""

from __future__ import annotations

import pytest
import torch

from flash_residuals.ops.msar import msar_depth_read, msar_depth_read_ref
from flash_residuals.utils.precision import HAS_TRITON

pytestmark = pytest.mark.skipif(not HAS_TRITON or not torch.cuda.is_available(), reason="needs CUDA Triton")


def _interleave(x: torch.Tensor, sentinel: float = 8.0) -> torch.Tensor:
    """Create a stride-2 view with sentinel values between adjacent elements."""
    return torch.stack((x, torch.full_like(x, sentinel)), dim=-1)[..., 0]


def test_msar_depth_read_strided_bf16_bias_repro():
    """Verify strided BF16 bias matches contiguous and reference under autocast."""
    kw = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.ones(1, 4, 4, 128, **kw)
    w = torch.zeros(512, 4, **kw)
    a = torch.ones(1, **kw)
    b = torch.tensor([0, 8, 0, 8, 0, 8, 0, 8], **kw)[::2]
    assert b.stride() == (2,)
    assert not b.is_contiguous()

    with torch.autocast("cuda", dtype=torch.bfloat16):
        ref_strided = msar_depth_read(x, w, a, b, fused=False)
        auto_strided = msar_depth_read(x, w, a, b, fused=None)
        fused_strided = msar_depth_read(x, w, a, b, fused=True)
        auto_contig = msar_depth_read(x, w, a, b.contiguous(), fused=None)

    torch.testing.assert_close(auto_strided, ref_strided, rtol=0, atol=0)
    torch.testing.assert_close(fused_strided, ref_strided, rtol=0, atol=0)
    torch.testing.assert_close(auto_strided, auto_contig, rtol=0, atol=0)
    assert auto_strided.mean().item() == pytest.approx(2.0, abs=1e-4)


@pytest.mark.parametrize("param_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [128, 256])
def test_msar_depth_read_strided_params_fwd_and_bwd(param_dtype, width):
    """Strided proj_pre, alpha_pre, and bias_pre must match contiguous fwd and bwd."""
    torch.manual_seed(101 + width)
    x_base = torch.randn(2, 16, 4, width, device="cuda", dtype=torch.bfloat16)
    w_base = torch.randn(4 * width, 4, device="cuda", dtype=param_dtype) * 0.02
    a_base = torch.tensor([0.5], device="cuda", dtype=param_dtype)
    b_base = torch.randn(4, device="cuda", dtype=param_dtype) * 0.25
    dy = torch.randn(2, 16, width, device="cuda", dtype=torch.float32)

    def run(make_strided: bool, fused: bool | None):
        x = x_base.clone().requires_grad_()
        if make_strided:
            w = _interleave(w_base.clone()).detach().requires_grad_()
            a = _interleave(a_base.clone()).detach().requires_grad_()
            b = _interleave(b_base.clone()).detach().requires_grad_()
            assert not w.is_contiguous() and not b.is_contiguous()
        else:
            w = w_base.clone().requires_grad_()
            a = a_base.clone().requires_grad_()
            b = b_base.clone().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = msar_depth_read(x, w, a, b, fused=fused)
        grads = torch.autograd.grad(out, (x, w, a, b), dy)
        return out, grads

    out_contig, grads_contig = run(make_strided=False, fused=True)
    out_strided, grads_strided = run(make_strided=True, fused=True)
    out_ref, grads_ref = run(make_strided=True, fused=False)

    torch.testing.assert_close(out_strided, out_contig, rtol=0, atol=0)
    for gs, gc in zip(grads_strided, grads_contig):
        torch.testing.assert_close(gs, gc, rtol=0, atol=0)

    torch.testing.assert_close(out_strided, out_ref, rtol=2e-2, atol=2e-2)
    for gs, gr in zip(grads_strided, grads_ref):
        torch.testing.assert_close(gs, gr, rtol=3e-2, atol=3e-2)


def test_msar_depth_read_neg_view_params():
    """Negated views (is_neg() == True) must not leak stale signs into Triton kernels."""
    torch.manual_seed(7)
    x = torch.randn(1, 8, 4, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(512, 4, device="cuda", dtype=torch.bfloat16) * 0.02
    a = torch.tensor([0.3], device="cuda", dtype=torch.bfloat16)
    b = torch.tensor([0.5, -0.5, 1.0, -1.0], device="cuda", dtype=torch.bfloat16)

    w_neg = torch._neg_view(w)
    a_neg = torch._neg_view(a)
    b_neg = torch._neg_view(b)
    assert w_neg.is_neg() and a_neg.is_neg() and b_neg.is_neg()

    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_fused = msar_depth_read(x, w_neg, a_neg, b_neg, fused=True)
        out_ref = msar_depth_read_ref(x, w_neg, a_neg, b_neg)
    torch.testing.assert_close(out_fused, out_ref, rtol=2e-2, atol=2e-2)

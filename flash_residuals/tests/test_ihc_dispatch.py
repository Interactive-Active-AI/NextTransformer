"""Unit, edge-case, deterministic, and CUDAGraph parity tests for fast iHC kernels."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from flash_residuals.modules.ihc import IdentityHyperConnection, apply_ihc_prenormed
from flash_residuals.ops.ihc import (
    ihc_read_pre_norm,
    ihc_read_ref,
    ihc_write_and_read_pre_norm,
    ihc_write_ref,
    ihc_write_sum,
)
from flash_residuals.utils.precision import HAS_TRITON, MAX_ROW

NEED_CUDA_TRITON = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON),
    reason="CUDA + Triton required",
)


def _rel_err(got: torch.Tensor, ref: torch.Tensor) -> float:
    diff = (got.detach().float() - ref.detach().float()).norm().item()
    denom = ref.detach().float().norm().item() + 1e-12
    return diff / denom


def _make_ihc(width: int, streams: int, *, read_only: bool = False, dtype=torch.float32, device="cpu"):
    m = IdentityHyperConnection(width, streams=streams, read_only=read_only).to(device=device, dtype=dtype)
    with torch.no_grad():
        m.projection.normal_(std=0.05)
        m.scales.fill_(0.05)
        m.bias.normal_(std=0.1)
    return m


def test_ihc_fast_api_cpu_fallback():
    torch.manual_seed(101)
    b, t, n, d = 2, 6, 4, 64
    layers = [_make_ihc(d, n, device="cpu") for _ in range(3)]
    x = torch.randn(b, t, d, requires_grad=True)
    subs = [torch.randn(b, t, d, requires_grad=True) for _ in range(3)]

    # Reference chain
    s = x[:, :, None, :].expand(b, t, n, d)
    for ihc, u in zip(layers, subs):
        h, post = ihc.read(s, fused=False)
        out = u + 0.1 * F.rms_norm(h, (d,))
        s = ihc.write(s, out, post, fused=False)
    ref = s.sum(dim=2)

    # High-level prenormed chain (CPU fallback)
    got = apply_ihc_prenormed(layers, x, [lambda nh, u=u: u + 0.1 * nh for u in subs])
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)

    # Also test read_only=True CPU fallback
    m_ro = _make_ihc(d, n, read_only=True, device="cpu")
    nh_ro, po_ro = m_ro.read_pre_norm(x, fused=False)
    assert po_ro is None
    h_ro, _ = ihc_read_ref(x[:, :, None, :].expand(b, t, n, d), m_ro.projection, m_ro.scales, m_ro.bias, read_only=True)
    torch.testing.assert_close(nh_ro, F.rms_norm(h_ro, (d,)), atol=1e-5, rtol=1e-5)

    # fused=True on CPU must raise ValueError
    with pytest.raises(ValueError):
        m_ro.read_pre_norm(x, fused=True)


@NEED_CUDA_TRITON
@pytest.mark.parametrize("n", [2, 4, 8])
@pytest.mark.parametrize("d", [64, 256, 1536])
@pytest.mark.parametrize("w_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("is_bcast", [False, True])
def test_ihc_read_pre_norm_cuda_parity(n, d, w_dtype, is_bcast):
    torch.manual_seed(11 + n + d)
    b, t = 2, 17
    m = _make_ihc(d, n, dtype=w_dtype, device="cuda")
    if is_bcast:
        s_ref = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    else:
        s_ref = torch.randn(b, t, n, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    s_fast = s_ref.detach().clone().requires_grad_(True)
    m_fast = _make_ihc(d, n, dtype=w_dtype, device="cuda")
    m_fast.load_state_dict(m.state_dict())

    g_nh = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16)
    g_post = torch.randn(b, t, n, device="cuda", dtype=torch.float32)

    nh_r, po_r = m.read_pre_norm(s_ref, fused=False)
    nh_f, po_f = m_fast.read_pre_norm(s_fast, fused=True)
    assert _rel_err(nh_f, nh_r) < 1e-2
    assert _rel_err(po_f, po_r) < 5e-3

    (nh_r * g_nh).sum().add((po_r * g_post).sum()).backward()
    (nh_f * g_nh).sum().add((po_f * g_post).sum()).backward()
    assert _rel_err(s_fast.grad, s_ref.grad) < 1e-2
    if is_bcast:
        # When all N streams are identical (broadcast x), rms_norm((sum pre) * x) is
        # scale-invariant in pre, so d_pre is analytically zero and BF16 ref/fast differ
        # only by quantization noise in the pre-gate slice; compare the post-gate slice.
        assert _rel_err(m_fast.projection.grad[:, n:], m.projection.grad[:, n:]) < 2e-2
        assert _rel_err(m_fast.scales.grad[1:], m.scales.grad[1:]) < 5e-2
        assert _rel_err(m_fast.bias.grad[n:], m.bias.grad[n:]) < 2e-2
    else:
        assert _rel_err(m_fast.projection.grad, m.projection.grad) < 2e-2
        assert _rel_err(m_fast.scales.grad, m.scales.grad) < 2.5e-2
        assert _rel_err(m_fast.bias.grad, m.bias.grad) < 1.5e-1


@NEED_CUDA_TRITON
@pytest.mark.parametrize("n", [2, 4, 8])
@pytest.mark.parametrize("d", [64, 256, 1536])
@pytest.mark.parametrize("is_bcast", [False, True])
def test_ihc_write_and_read_pre_norm_cuda_parity(n, d, is_bcast):
    torch.manual_seed(23 + n + d)
    b, t = 2, 19
    m = _make_ihc(d, n, device="cuda")
    m_fast = _make_ihc(d, n, device="cuda")
    m_fast.load_state_dict(m.state_dict())

    if is_bcast:
        s_ref = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    else:
        s_ref = torch.randn(b, t, n, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    u_ref = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    po_prev_ref = torch.rand(b, t, n, device="cuda", dtype=torch.float32, requires_grad=True)

    s_fast = s_ref.detach().clone().requires_grad_(True)
    u_fast = u_ref.detach().clone().requires_grad_(True)
    po_prev_fast = po_prev_ref.detach().clone().requires_grad_(True)

    sn_r, nh_r, po_r = m.write_and_read_pre_norm(s_ref, u_ref, po_prev_ref, fused=False)
    sn_f, nh_f, po_f = m_fast.write_and_read_pre_norm(s_fast, u_fast, po_prev_fast, fused=True)
    assert _rel_err(sn_f, sn_r) < 1e-2
    assert _rel_err(nh_f, nh_r) < 1e-2
    assert _rel_err(po_f, po_r) < 5e-3

    g_sn = torch.randn_like(sn_r)
    g_nh = torch.randn_like(nh_r)
    g_po = torch.randn_like(po_r)
    ((sn_r * g_sn).sum() + (nh_r * g_nh).sum() + (po_r * g_po).sum()).backward()
    ((sn_f * g_sn).sum() + (nh_f * g_nh).sum() + (po_f * g_po).sum()).backward()

    assert _rel_err(s_fast.grad, s_ref.grad) < 1e-2
    assert _rel_err(u_fast.grad, u_ref.grad) < 1e-2
    assert _rel_err(po_prev_fast.grad, po_prev_ref.grad) < 1.5e-2
    assert _rel_err(m_fast.projection.grad, m.projection.grad) < 2.5e-2
    assert _rel_err(m_fast.scales.grad, m.scales.grad) < 2e-1
    assert _rel_err(m_fast.bias.grad, m.bias.grad) < 1.5e-1


@NEED_CUDA_TRITON
@pytest.mark.parametrize("n", [2, 4, 8])
@pytest.mark.parametrize("is_bcast", [False, True])
def test_ihc_write_sum_cuda_parity(n, is_bcast):
    torch.manual_seed(37 + n)
    b, t, d = 2, 13, 256
    s_ref = torch.randn((b, t, d) if is_bcast else (b, t, n, d), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    u_ref = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    po_ref = torch.rand(b, t, n, device="cuda", dtype=torch.float32, requires_grad=True)

    s_fast = s_ref.detach().clone().requires_grad_(True)
    u_fast = u_ref.detach().clone().requires_grad_(True)
    po_fast = po_ref.detach().clone().requires_grad_(True)

    y_r = ihc_write_sum(s_ref, u_ref, po_ref, streams_n=n, fused=False)
    y_f = ihc_write_sum(s_fast, u_fast, po_fast, streams_n=n, fused=True)
    assert _rel_err(y_f, y_r) < 1e-2

    gy = torch.randn_like(y_r)
    (y_r * gy).sum().backward()
    (y_f * gy).sum().backward()
    assert _rel_err(s_fast.grad, s_ref.grad) < 1e-2
    assert _rel_err(u_fast.grad, u_ref.grad) < 1e-2
    assert _rel_err(po_fast.grad, po_ref.grad) < 1e-2


@NEED_CUDA_TRITON
def test_ihc_edge_cases_read_only_partial_grads_strided_deterministic():
    torch.manual_seed(55)
    b, t, n, d = 2, 11, 4, 128

    # 1. read_only=True
    m_ro = _make_ihc(d, n, read_only=True, device="cuda")
    m_ro_f = _make_ihc(d, n, read_only=True, device="cuda")
    m_ro_f.load_state_dict(m_ro.state_dict())
    s = torch.randn(b, t, n, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    sf = s.detach().clone().requires_grad_(True)
    nh_r, po_r = m_ro.read_pre_norm(s, fused=False)
    nh_f, po_f = m_ro_f.read_pre_norm(sf, fused=True)
    assert po_r is None and po_f is None
    assert _rel_err(nh_f, nh_r) < 1e-2
    g = torch.randn_like(nh_r)
    (nh_r * g).sum().backward()
    (nh_f * g).sum().backward()
    assert _rel_err(sf.grad, s.grad) < 1e-2

    # 2. Partial grads (only nh receives grad) + non-contiguous strided input
    m = _make_ihc(d, n, device="cuda")
    m_f = _make_ihc(d, n, device="cuda")
    m_f.load_state_dict(m.state_dict())
    s_raw = torch.randn(b, t * 2, n, d, device="cuda", dtype=torch.bfloat16)[:, ::2].requires_grad_(True)
    sf_raw = s_raw.detach().clone().requires_grad_(True)
    u = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    uf = u.detach().clone().requires_grad_(True)
    po = torch.rand(b, t, n, device="cuda", dtype=torch.float32, requires_grad=True)
    pof = po.detach().clone().requires_grad_(True)

    sn_r, nh_r, _ = m.write_and_read_pre_norm(s_raw, u, po, fused=False)
    sn_f, nh_f, _ = m_f.write_and_read_pre_norm(sf_raw, uf, pof, fused=True)
    (nh_r * g).sum().backward()
    (nh_f * g).sum().backward()
    assert _rel_err(uf.grad, u.grad) < 1.5e-2
    assert _rel_err(pof.grad, po.grad) < 1.5e-2

    # 3. Deterministic mode: bitwise-identical repeated runs
    prev_det = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        layers_a = [_make_ihc(d, n, device="cuda") for _ in range(3)]
        layers_b = [_make_ihc(d, n, device="cuda") for _ in range(3)]
        for la, lb in zip(layers_a, layers_b):
            lb.load_state_dict(la.state_dict())
        x = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16)
        xa = x.clone().requires_grad_(True)
        xb = x.clone().requires_grad_(True)
        ya = apply_ihc_prenormed(layers_a, xa, [lambda h: h * 0.5 for _ in range(3)], fused=True)
        yb = apply_ihc_prenormed(layers_b, xb, [lambda h: h * 0.5 for _ in range(3)], fused=True)
        torch.testing.assert_close(ya, yb, atol=0, rtol=0)
        ya.sum().backward()
        yb.sum().backward()
        torch.testing.assert_close(xa.grad, xb.grad, atol=0, rtol=0)
        for la, lb in zip(layers_a, layers_b):
            torch.testing.assert_close(la.projection.grad, lb.projection.grad, atol=0, rtol=0)
            torch.testing.assert_close(la.scales.grad, lb.scales.grad, atol=0, rtol=0)
            torch.testing.assert_close(la.bias.grad, lb.bias.grad, atol=0, rtol=0)
    finally:
        torch.use_deterministic_algorithms(prev_det)


@NEED_CUDA_TRITON
def test_ihc_cudagraph_capture_and_replay():
    torch.manual_seed(99)
    b, t, n, d = 2, 16, 4, 256
    layers = [_make_ihc(d, n, device="cuda") for _ in range(4)]
    x_static = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run():
        for p in [x_static] + [p for m in layers for p in m.parameters()]:
            p.grad = None
        y = apply_ihc_prenormed(layers, x_static, [lambda h: h * 0.25 for _ in range(4)], fused=True)
        y.sum().backward()
        return y

    # Warmup before capture
    for _ in range(3):
        run()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_cap = run()
    g.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(y_cap).all()
    assert torch.isfinite(x_static.grad).all()


@NEED_CUDA_TRITON
@pytest.mark.parametrize("is_bcast", [False, True])
def test_ihc_bias_shape_preserved_in_backward(is_bcast: bool):
    from flash_residuals.modules.ihc import IdentityHyperConnection
    from flash_residuals.ops.ihc import ihc_read_pre_norm, ihc_write_and_read_pre_norm

    torch.manual_seed(123)
    b, t, n, d = 2, 5, 4, 64
    m = IdentityHyperConnection(d, streams=n).cuda()
    x = torch.randn((b, t, d) if is_bcast else (b, t, n, d), device="cuda", dtype=torch.bfloat16)
    u = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16)
    po_prev = torch.rand(b, t, n, device="cuda", dtype=torch.float32)

    # 1. ihc_read_pre_norm with [2, n] bias
    b_ref = m.bias.detach().clone().view(2, n).requires_grad_(True)
    b_fast = m.bias.detach().clone().view(2, n).requires_grad_(True)
    h_r, post_r = ihc_read_pre_norm(x, m.projection, m.scales, b_ref, streams_n=n, fused=False)
    h_f, post_f = ihc_read_pre_norm(x, m.projection, m.scales, b_fast, streams_n=n, fused=True)
    (gb_r,) = torch.autograd.grad(h_r.float().sum() + post_r.sum(), b_ref)
    (gb_f,) = torch.autograd.grad(h_f.float().sum() + post_f.sum(), b_fast)
    assert gb_f.shape == (2, n)
    assert _rel_err(gb_f, gb_r) < 1e-2

    # 2. ihc_write_and_read_pre_norm with [2, n] bias
    b_ref2 = m.bias.detach().clone().view(2, n).requires_grad_(True)
    b_fast2 = m.bias.detach().clone().view(2, n).requires_grad_(True)
    s_r, h_r2, post_r2 = ihc_write_and_read_pre_norm(
        x, u, po_prev, m.projection, m.scales, b_ref2, streams_n=n, fused=False
    )
    s_f, h_f2, post_f2 = ihc_write_and_read_pre_norm(
        x, u, po_prev, m.projection, m.scales, b_fast2, streams_n=n, fused=True
    )
    (gb_r2,) = torch.autograd.grad(s_r.float().sum() + h_r2.float().sum() + post_r2.sum(), b_ref2)
    (gb_f2,) = torch.autograd.grad(s_f.float().sum() + h_f2.float().sum() + post_f2.sum(), b_fast2)
    assert gb_f2.shape == (2, n)
    assert _rel_err(gb_f2, gb_r2) < 1e-2


@NEED_CUDA_TRITON
@pytest.mark.parametrize("is_bcast", [False, True])
def test_ihc_write_post_bf16_rounding_cancellation(is_bcast: bool):
    from flash_residuals.ops.ihc import ihc_write_and_read_pre_norm, ihc_write_sum

    b, t, n, d = 2, 5, 4, 64
    streams = torch.full((b, t, d) if is_bcast else (b, t, n, d), -1.0, device="cuda", dtype=torch.bfloat16)
    update = torch.ones((b, t, d), device="cuda", dtype=torch.bfloat16)
    post = torch.full((b, t, n), 1.001, device="cuda", dtype=torch.float32)
    proj = torch.zeros((n * d, 2 * n), device="cuda", dtype=torch.float32)
    scales = torch.ones((2,), device="cuda", dtype=torch.float32)
    bias = torch.zeros((2 * n,), device="cuda", dtype=torch.float32)

    s_r, nh_r, po_r = ihc_write_and_read_pre_norm(
        streams, update, post, proj, scales, bias, streams_n=n, fused=False
    )
    s_f, nh_f, po_f = ihc_write_and_read_pre_norm(
        streams, update, post, proj, scales, bias, streams_n=n, fused=True
    )
    torch.testing.assert_close(s_f, s_r, atol=0, rtol=0)
    torch.testing.assert_close(nh_f, nh_r, atol=0, rtol=0)
    torch.testing.assert_close(po_f, po_r, atol=1e-5, rtol=1e-5)

    y_r = ihc_write_sum(streams, update, post, streams_n=n, fused=False)
    y_f = ihc_write_sum(streams, update, post, streams_n=n, fused=True)
    torch.testing.assert_close(y_f, y_r, atol=0, rtol=0)


@NEED_CUDA_TRITON
def test_ihc_read_pre_bf16_rounding_cancellation():
    from flash_residuals.ops.ihc import ihc_read_pre_norm, ihc_write_and_read_pre_norm

    b, t, n, d = 2, 5, 4, 64
    x = torch.tensor([1.0, -1.0, 1.0, -1.0], device="cuda", dtype=torch.bfloat16)
    x = x.view(1, 1, n, 1).expand(b, t, n, d).contiguous()
    p = torch.zeros((n * d, 2 * n), device="cuda", dtype=torch.float32)
    scales = torch.ones((2,), device="cuda", dtype=torch.float32)
    bias = torch.zeros((2 * n,), device="cuda", dtype=torch.float32)
    bias[0] = 0.004

    h_r, po_r = ihc_read_pre_norm(x, p, scales, bias, fused=False)
    h_f, po_f = ihc_read_pre_norm(x, p, scales, bias, fused=True)
    torch.testing.assert_close(h_f, h_r, atol=0, rtol=0)
    torch.testing.assert_close(po_f, po_r, atol=1e-5, rtol=1e-5)

    zero_upd = torch.zeros((b, t, d), device="cuda", dtype=torch.bfloat16)
    po_prev = torch.ones((b, t, n), device="cuda", dtype=torch.float32)
    s_r, h_r2, po_r2 = ihc_write_and_read_pre_norm(x, zero_upd, po_prev, p, scales, bias, fused=False)
    s_f, h_f2, po_f2 = ihc_write_and_read_pre_norm(x, zero_upd, po_prev, p, scales, bias, fused=True)
    torch.testing.assert_close(s_f, s_r, atol=0, rtol=0)
    torch.testing.assert_close(h_f2, h_r2, atol=0, rtol=0)
    torch.testing.assert_close(po_f2, po_r2, atol=1e-5, rtol=1e-5)


@NEED_CUDA_TRITON
def test_ihc_read_4d_repeated_launch_determinism():
    from flash_residuals.ops.ihc import ihc_read_pre_norm

    torch.manual_seed(7)
    b, t, n, d = 2, 17, 2, 256
    x = torch.randn((b, t, n, d), device="cuda", dtype=torch.bfloat16)
    p = torch.randn((n * d, 2 * n), device="cuda", dtype=torch.bfloat16)
    scales = torch.ones((2,), device="cuda", dtype=torch.float32)
    bias = torch.zeros((2 * n,), device="cuda", dtype=torch.float32)

    h_ref, po_ref = ihc_read_pre_norm(x, p, scales, bias, fused=False)
    h0, po0 = ihc_read_pre_norm(x, p, scales, bias, fused=True)
    for _ in range(12):
        hi, poi = ihc_read_pre_norm(x, p, scales, bias, fused=True)
        torch.testing.assert_close(hi, h0, atol=0, rtol=0)
        torch.testing.assert_close(poi, po0, atol=0, rtol=0)
    assert _rel_err(h0, h_ref) < 2e-2
    assert _rel_err(po0, po_ref) < 5e-3


@NEED_CUDA_TRITON
def test_ihc_fast_broadcast_projection_keeps_bf16_products():
    """Summing broadcast weights in BF16 first would erase the small residual."""
    n, d = 4, 256
    x = torch.full((2, 5, d), 1.5, device="cuda", dtype=torch.bfloat16)
    x[..., 1] = -1.5
    proj = torch.zeros((n * d, 2 * n), device="cuda")
    proj[:2, n] = 1.0
    proj[d, n] = 1.0 / 256
    scales = torch.tensor([1.0, 16.0], device="cuda")
    bias = torch.zeros(2 * n, device="cuda")
    _, ref = ihc_read_pre_norm(x, proj, scales, bias, streams_n=n, fused=False)
    _, got = ihc_read_pre_norm(x, proj, scales, bias, streams_n=n, fused=True)
    assert torch.all(ref[..., 0] > 1.02)
    torch.testing.assert_close(got, ref, atol=1e-6, rtol=0)


@NEED_CUDA_TRITON
@pytest.mark.parametrize("final", [False, True])
def test_ihc_fast_write_grad_rounds_before_summing(final):
    """Both update and post gradients reduce products already rounded to BF16."""
    n, d = 4, 256
    streams = torch.zeros((2, 5, n, d), device="cuda", dtype=torch.bfloat16)
    update = torch.zeros((2, 5, d), device="cuda", dtype=torch.bfloat16)
    update[..., 0], update[..., 1] = 1.0, -1.0078125
    update.requires_grad_()
    post = torch.tensor([1.0, -1.0078125, 0.0, 0.0], device="cuda").expand(2, 5, n).requires_grad_()
    proj = torch.zeros((n * d, 2 * n), device="cuda")
    scales = torch.ones(2, device="cuda")
    bias = torch.zeros(2 * n, device="cuda")

    def grads(fused):
        if final:
            y = ihc_write_sum(streams, update, post, fused=fused)
        else:
            y, _, _ = ihc_write_and_read_pre_norm(streams, update, post, proj, scales, bias, fused=fused)
        return torch.autograd.grad(y, (update, post), torch.full_like(y, 1.5))

    ref = grads(False)
    got = grads(True)
    for actual, expected in zip(got, ref):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@NEED_CUDA_TRITON
def test_ihc_fast_shared_broadcast_gradient():
    """Add read and skip adjoints per stream before reducing into the broadcast input."""
    n, d = 4, 256
    m = IdentityHyperConnection(d, streams=n).cuda()
    with torch.no_grad():
        m.projection.zero_()
        m.bias[:n].copy_(m.bias.new_tensor([0.0, -1.0, 1.0, 2.0]))
    x = torch.ones((2, 5, d), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.full_like(x, 1.5)
    grad[..., 1::2].neg_()
    streams = x.unsqueeze(-2).expand(-1, -1, n, -1)
    nh, post = m.read_pre_norm(streams, fused=False)
    ref = m.write_sum(streams, nh * 0.75, post, fused=False)
    got = apply_ihc_prenormed([m], x, [lambda h: h * 0.75], fused=True)
    dx_ref, = torch.autograd.grad(ref, x, grad)
    dx_got, = torch.autograd.grad(got, x, grad)
    torch.testing.assert_close(dx_got, dx_ref, atol=0, rtol=0)

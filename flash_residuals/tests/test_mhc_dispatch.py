"""Regression tests for mHC deferred mixing, dispatch and CUDA specialization."""

import pytest
import torch

from flash_residuals.modules.mhc import ManifoldHyperConnection
from flash_residuals.ops.mhc import can_use_mhc_fast_triton, can_use_mhc_write_fast_triton, mhc_write
from flash_residuals.utils.precision import is_triton_available

cuda = pytest.mark.skipif(not is_triton_available(), reason="requires CUDA and Triton")


def test_mhc_cpu_deferred_state_is_differentiable():
    torch.manual_seed(43)
    layer = ManifoldHyperConnection(16, streams=2).double()
    x = torch.randn(1, 2, 2, 16, dtype=torch.float64, requires_grad=True)
    h, state, weights = layer.read_pre(x)
    y = layer.mix_write(state, h, weights)
    ref_h, mixed, ref_weights = layer.read(x, fused=False)
    ref = layer.write(mixed, ref_h, ref_weights, fused=False)
    g = torch.randn_like(y)
    inputs = (x, *layer.parameters())
    torch.testing.assert_close(y, ref)
    torch.testing.assert_close(torch.autograd.grad(y, inputs, g), torch.autograd.grad(ref, inputs, g))


@cuda
@pytest.mark.parametrize("reader", ["read_pre", "read_pre_norm"])
@pytest.mark.parametrize("fr,fw,dtype", [
    (False, True, torch.bfloat16),
    (True, False, torch.bfloat16),
    (None, None, torch.float32),
])
def test_mhc_mixed_dispatch_gradients(reader, fr, fw, dtype):
    torch.manual_seed(44)
    layer = ManifoldHyperConnection(128).cuda()
    x = torch.randn(1, 64, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn_like(x)

    def run(read_fast, write_fast):
        h, state, post = getattr(layer, reader)(x, fused=read_fast)
        # Isolate the residual branch. FP32 sublayer outputs force auto fallback.
        y = layer.mix_write(state, torch.zeros_like(h, dtype=dtype), post, fused=write_fast)
        dx, db = torch.autograd.grad(y, (x, layer.bias), g.to(y.dtype))
        return y, dx, db[8:]

    for actual, ref in zip(run(fr, fw), run(False, False)):
        torch.testing.assert_close(actual, ref, rtol=0.015, atol=0.002)


@cuda
def test_mhc_rejects_wrong_shapes_and_strided_parameters():
    layer = ManifoldHyperConnection(128).cuda()
    x = torch.empty(1, 64, 4, 256, device="cuda", dtype=torch.bfloat16)
    assert not can_use_mhc_fast_triton(x, layer.projection, layer.bias, layer.gates, 20)
    with pytest.raises(ValueError, match="preconditions"):
        layer.read_pre_norm(x, fused=True)
    x = x[..., :128]
    bad_projection = layer.projection.T.contiguous().T
    assert not can_use_mhc_fast_triton(x, bad_projection, layer.bias, layer.gates, 20)
    weights = torch.empty(1, 64, 4, device="cuda")
    bad_res = torch.empty(1, 64, 2, 2, device="cuda")
    assert not can_use_mhc_write_fast_triton(x, x[:, :, 0], weights, bad_res)
    with pytest.raises(ValueError, match="preconditions"):
        layer.mix_write((x, bad_res), x[:, :, 0], weights, fused=True)


@cuda
def test_mhc_small_signal_and_variable_token_count():
    layer = ManifoldHyperConnection(132).cuda()
    for length in (1, 64):
        x = torch.full((1, length, 4, 132), 1 / 128, device="cuda", dtype=torch.bfloat16)
        actual, state, post = layer.read_pre_norm(x, fused=True)
        ref, _, _ = layer.read_pre_norm(x, fused=False)
        torch.testing.assert_close(actual, ref, rtol=0.01, atol=0)
        y = layer.mix_write(state, actual, post, fused=True)
        torch.testing.assert_close(y, layer.mix_write(state, ref, post, fused=False), rtol=0.01, atol=0)


@cuda
def test_mhc_final_sum_preserves_sinkhorn_cancellation():
    torch.manual_seed(45)
    layer = ManifoldHyperConnection(128).cuda()
    x = torch.randn(1, 64, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    h, state, post = layer.read_pre_norm(x, fused=True)
    y = layer.mix_write_sum(state, torch.zeros_like(h), post, fused=True)
    db, = torch.autograd.grad(y, layer.bias, torch.randn_like(y))
    # At the symmetric initialization, summing all output streams cancels
    # gradients to the doubly stochastic mixing map.
    assert db[8:].abs().max() < 1e-4


@cuda
@pytest.mark.parametrize("reader", ["read_pre", "read_pre_norm"])
def test_mhc_state_can_feed_both_paired_and_unpacked_writes(reader):
    torch.manual_seed(46)
    layer = ManifoldHyperConnection(128).cuda()
    x = torch.randn(1, 256, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g, g_other = torch.randn_like(x), torch.randn_like(x)

    def run(fused):
        h, state, post = getattr(layer, reader)(x, fused=fused)
        output = torch.zeros_like(h)
        paired = layer.mix_write(state, output, post, fused=fused)
        ordinary = layer.mix_write(tuple(state), output, post, fused=fused)
        return torch.autograd.grad((paired, ordinary), (x, layer.bias), (g, g_other))

    for actual, ref in zip(run(True), run(False)):
        assert (actual.float() - ref.float()).norm() <= 0.015 * ref.float().norm() + 1e-4


@cuda
@pytest.mark.parametrize("width", [768, 1024, 1536])
@pytest.mark.parametrize("layout", ["transposed", "sliced"])
def test_mhc_exact_write_covers_all_width_tiles(width, layout):
    # The shared HC write kernel flattens the token and width tiles into one grid.
    torch.manual_seed(49)
    b, t = 2, 17
    kw = dict(device="cuda", dtype=torch.bfloat16)
    if layout == "transposed":
        residual = torch.randn(b, t, width, 4, **kw).transpose(-1, -2)
    else:
        residual = torch.randn(b, t, 5, width, **kw)[:, :, 1:]
    output = torch.randn(b, t, width, **kw)
    weights = torch.randn(b, t, 4, device="cuda")
    inputs = tuple(x.requires_grad_() for x in (residual, output, weights))
    actual = mhc_write(*inputs, fused=True, exact=True)
    expected = mhc_write(*inputs, fused=False)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grad = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad),
                               torch.autograd.grad(expected, inputs, grad), rtol=0, atol=0)


@cuda
def test_mhc_fused_write_preserves_bf16_rounding():
    torch.manual_seed(47)
    layer = ManifoldHyperConnection(128).cuda()
    x = torch.randn(1, 64, 1, 128, device="cuda", dtype=torch.bfloat16).expand(-1, -1, 4, -1)
    h, state, post = layer.read_pre_norm(x, fused=True)
    sub = torch.randn_like(h)
    # Keep the coefficients identical, isolating rounding of the write itself.
    for write in (layer.mix_write, layer.mix_write_sum):
        actual = write(state, sub, post, fused=True)
        expected = write(state, sub, post, fused=False)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@cuda
def test_mhc_prenorm_deterministic_partial_reductions():
    torch.manual_seed(48)
    layer = ManifoldHyperConnection(128).cuda()
    with torch.no_grad():
        layer.projection.normal_(std=0.02)
    # Exercise multiple chunks and a partial final CTA in both reductions.
    x = torch.randn(1, 513, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    upstream = torch.randn_like(x)

    def gradients():
        h, state, post = layer.read_pre_norm(x, fused=True)
        y = layer.mix_write(state, h, post, fused=True)
        return torch.autograd.grad(y, (x, *layer.parameters()), upstream)

    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        first, second = gradients(), gradients()
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        torch.use_deterministic_algorithms(False)
        torch.testing.assert_close(first, gradients(), rtol=2e-5, atol=2e-5)
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@cuda
@pytest.mark.parametrize("width,rows,layout", [
    (256, 19, "dense"), (768, 64, "dense"), (1536, 32, "expanded"),
    (1536, 32, "materialized"), (1536, 36, "dense"),
])
@pytest.mark.parametrize("reduce", [False, True])
def test_mhc_prenorm_ampere_bf16_boundaries(width, rows, layout, reduce):
    """Exercise the predictor, pre-read RMS and deferred write on the same graph."""
    if torch.cuda.get_device_capability()[0] != 8 or not hasattr(torch.ops.aten, "_fused_rms_norm"):
        pytest.skip("requires the Ampere fused RMSNorm schedule")
    torch.manual_seed(640)
    layer = ManifoldHyperConnection(width, streams=4).cuda()
    with torch.no_grad():
        layer.projection.normal_(std=0.02)
    kw = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(1, rows, 4 if layout == "dense" else 1, width, **kw)
    x = x.expand(-1, -1, 4, -1).requires_grad_()
    y = torch.randn(1, rows, width, requires_grad=True, **kw)
    dh = torch.randn_like(y)
    dz = torch.randn_like(y if reduce else x)

    def run(fused):
        if fused:
            # Some callers materialize the initial embedding before dispatch.
            arg = x.contiguous() if layout == "materialized" else x
            h, state, post = layer.read_pre_norm(arg, fused=True)
            write = layer.mix_write_sum if reduce else layer.mix_write
            z = write(state, y, post, fused=True)
        else:
            h, mixed, post = layer.read(x, fused=False)
            h = torch.nn.functional.rms_norm(h, (width,))
            z = layer.write(mixed, y, post, fused=False)
            if reduce:
                z = z.sum(2)
        return h, z, *torch.autograd.grad((h, z), (x, y, *layer.parameters()), (dh, dz))

    actual, expected = run(True), run(False)
    torch.testing.assert_close(actual[:2], expected[:2], rtol=0, atol=0)
    torch.testing.assert_close(actual[2:], expected[2:], rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("reduce", [False, True])
def test_mhc_bf16_logical_values_and_saved_views(reduce):
    if torch.cuda.get_device_capability()[0] != 8 or not hasattr(torch.ops.aten, "_fused_rms_norm"):
        pytest.skip("requires the Ampere fused RMSNorm schedule")
    torch.manual_seed(641)
    layer = ManifoldHyperConnection(512, streams=4).cuda()
    with torch.no_grad():
        layer.projection.normal_(std=0.02)
    x = torch.randn(1, 12, 4, 512, device="cuda", dtype=torch.bfloat16)
    y = torch.randn_like(x[:, :, 0])
    dh, dz = torch.randn_like(y), torch.randn_like(y if reduce else x)

    def view(t):
        return torch._neg_view(-t)

    def unpack(t):
        if t.ndim > 1:
            t = t.mT.contiguous().mT
        return view(t)

    def run(transform):
        a, b = transform(x).requires_grad_(), transform(y).requires_grad_()
        h, state, post = layer.read_pre_norm(a, fused=True)
        write = layer.mix_write_sum if reduce else layer.mix_write
        z = write(state, b, post, fused=True)
        return h, z, *torch.autograd.grad((h, z), (a, b, *layer.parameters()), (transform(dh), transform(dz)))

    expected = run(torch.clone)
    with torch.autograd.graph.saved_tensors_hooks(torch.detach, unpack):
        actual = run(view)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

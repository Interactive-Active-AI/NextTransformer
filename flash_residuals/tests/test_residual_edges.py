"""Regression tests for layouts, bounds and numerical edge cases."""

import pytest
import torch

from flash_residuals.modules.gated import GatedResidual
from flash_residuals.ops.ihc import ihc_read, ihc_write
from flash_residuals.ops.mhc import single_pass_mhc_init, single_pass_mhc_step
from flash_residuals.ops.more import more_group_read, more_group_write
from flash_residuals.ops.msar import completed_read_fused
from flash_residuals.ops.research import dual_attnres_read, dual_attnres_read_ref, mhc_lite_maps_ref, tphc_sharded_step
from flash_residuals.ops.scaled import scaled_residual_add
from flash_residuals.ops.xhc import xhc_sparse_write
from flash_residuals.utils.precision import is_triton_available

cuda = pytest.mark.skipif(not is_triton_available(), reason="requires CUDA and Triton")


def test_dual_attention_respects_epsilon():
    torch.manual_seed(17)
    a, b = [[torch.randn(1, 3, 32) * 0.01 for _ in range(3)] for _ in range(2)]
    qa, qb = torch.randn(2, 32)
    args = qa, qb, a, b
    actual = dual_attnres_read(*args, eps=0.02)
    torch.testing.assert_close(actual, dual_attnres_read_ref(*args, eps=0.02))


def test_tphc_rejects_missing_shards_and_counts_payload_bytes():
    s = torch.randn(1, 2, 4, 8)
    p, b, g = torch.zeros(32, 24), torch.zeros(24), torch.ones(3)
    with pytest.raises(ValueError):
        tphc_sharded_step([s, s], [torch.tanh], [p, p], b, g)
    with pytest.raises(ValueError):
        tphc_sharded_step([s, s], [torch.tanh] * 2, [p], b, g)
    _, stats = tphc_sharded_step([s, s], [torch.tanh] * 2, [p, p], b, g)
    assert stats["naive_allgather_bytes"] == 2 * s.numel() * s.element_size()


def test_mhc_lite_inference_before_training():
    s = torch.randn(1, 2, 4, 8, dtype=torch.float64, requires_grad=True)
    args = s, torch.randn(32, 32), torch.zeros(32), torch.ones(3)
    with torch.inference_mode():
        mhc_lite_maps_ref(*args)
    mhc_lite_maps_ref(*args)[2][..., 0, 1].sum().backward()
    assert torch.isfinite(s.grad).all()


def _activation(*shape):
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)


@cuda
def test_msar_strided_history_and_query_limit():
    torch.manual_seed(12)
    q = torch.randn(3, 4, 128, device="cuda")
    src = [_activation(2, 7, 4, 256)[..., ::2] for _ in range(3)]
    actual = completed_read_fused(q, src)
    expected = completed_read_fused(q, [s.contiguous() for s in src])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    go = tuple(torch.randn_like(t) for t in actual)
    torch.testing.assert_close(torch.autograd.grad(actual, src, go), torch.autograd.grad(expected, src, go))
    with pytest.raises(ValueError):
        completed_read_fused(q.repeat(3, 1, 1), src)


@cuda
@pytest.mark.parametrize("mode", ["fuse_update_read", "fuse_all"])
def test_single_pass_strided_predictors(mode):
    torch.manual_seed(23)
    s, y = _activation(1, 65, 4, 128), _activation(1, 65, 128)
    params = (torch.randn(24, 512, device="cuda").T * 0.02, torch.randn(48, device="cuda")[::2],
              torch.randn(6, device="cuda")[::2])
    for p in params:
        p.requires_grad_()

    def run(p, b, g):
        u, _, w0, w1 = single_pass_mhc_init(s, p, b, g, proj_1=p, bias_1=b, gates_1=g, mode=mode)
        sn, un, w2 = single_pass_mhc_step(s, y, w0, w1, proj_next2=p, bias_next2=b, gates_next2=g, mode=mode)
        return u, sn, un, *w0, *w2

    got = run(*params)
    ref = run(*(p.contiguous() for p in params))
    torch.testing.assert_close(got, ref, atol=0, rtol=0)
    grad = tuple(torch.randn_like(t) for t in got)
    torch.testing.assert_close(torch.autograd.grad(got, params, grad), torch.autograd.grad(ref, params, grad),
                               rtol=1e-4, atol=1e-4)


@cuda
@pytest.mark.parametrize("save", [True, False])
def test_zero_gate_scales_have_zero_gradients(save):
    s = _activation(1, 13, 4, 128)
    m = GatedResidual(128, read_scale=0., write_scale=0., save_read_gate=save).cuda()
    h, gw = m.read(s, fused=True)
    (h.sum() + gw.sum()).backward()
    for p in (s, *m.parameters()):
        assert torch.equal(p.grad, torch.zeros_like(p))


@cuda
@pytest.mark.parametrize("read", [ihc_read, more_group_read])
@pytest.mark.parametrize("read_only", [False, True])
def test_stream_read_negative_bias(read, read_only):
    # contiguous() alone leaves the lazy sign bit on this view.
    maps = 1 if read_only else 2
    x = torch.ones(1, 4, 4, 128, device="cuda", dtype=torch.bfloat16)
    w = x.new_zeros((512, 4 * maps))
    scales = torch.ones(maps, device="cuda")
    bias = torch._neg_view(torch.full((4 * maps,), 8., device="cuda")).requires_grad_()
    assert bias.is_contiguous() and bias.is_neg()
    kwargs = {}
    if read is more_group_read:
        kwargs = dict(u=x.new_zeros((512, 8 * maps)), v_read=x.new_zeros((8, 64)),
                      v_write=None if read_only else x.new_zeros((8, 64)), alpha=scales,
                      bias_g=x.new_zeros((maps, 4, 16)), groups=16, rank=8)

    def run(b, fused):
        out, post = read(x, w, scales, b, read_only=read_only, fused=fused, **kwargs)
        return (out,) if read_only else (out, post)

    actual = run(bias, None)
    dense = run(bias.resolve_neg(), True)
    torch.testing.assert_close(actual, dense, rtol=0, atol=0)
    torch.testing.assert_close(actual, run(bias, False))
    grad = tuple(torch._neg_view(torch.ones_like(y)) for y in actual)
    plain_grad = tuple(g.resolve_neg() for g in grad)
    torch.testing.assert_close(torch.autograd.grad(actual, bias, grad), torch.autograd.grad(dense, bias, plain_grad),
                               rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("write", [ihc_write, more_group_write])
def test_stream_write_negative_views(write):
    x = torch.ones(1, 4, 4, 128, device="cuda", dtype=torch.bfloat16)
    update = x.new_ones((1, 4, 128), requires_grad=True)
    shape = (1, 4, 4) if write is ihc_write else (1, 4, 4, 16)
    post = torch._neg_view(torch.ones(shape, device="cuda")).requires_grad_()
    out = write(x, update, post, fused=True)
    assert (out == 0).all()
    grad = torch._neg_view(torch.ones_like(x))
    du, dp = torch.autograd.grad(out, (update, post), grad)
    assert (du == 4).all()
    assert (dp == (-128 if write is ihc_write else -8)).all()


@cuda
def test_ihc_large_token_grid():
    # Four rows per block would require 65,536 blocks along grid.y.
    x = torch.ones(64, 4096, 2, 64, device="cuda", dtype=torch.bfloat16)
    w = x.new_zeros((128, 4))
    out, _ = ihc_read(x, w, torch.ones(2, device="cuda"), torch.zeros(4, device="cuda"),
                      gate_eps=0., fused=True)
    assert (out == 1).all()


@cuda
def test_ihc_strided_upstream_and_empty_scaled_add():
    s = _activation(2, 7, 4, 128)
    p = torch.randn(512, 8, device="cuda", requires_grad=True)
    _, post = ihc_read(s, p, torch.ones(2, device="cuda"), torch.zeros(8, device="cuda"), fused=True)
    grad = torch.randn(7, 2, 4, device="cuda").transpose(0, 1)
    got = torch.autograd.grad(post, s, grad, retain_graph=True)
    ref = torch.autograd.grad(post, s, grad.contiguous())
    torch.testing.assert_close(got, ref)
    x = s[..., :0]
    assert scaled_residual_add(x, x, torch.ones((), device="cuda")).shape == x.shape


@cuda
def test_reject_undersized_kernel_operands():
    from flash_residuals.ops.butterfly_res import triton_butterfly_readout

    x = _activation(1, 5, 8, 64)
    idx = torch.tensor([1, 4], device="cuda")
    with pytest.raises(ValueError):
        xhc_sparse_write(x, x[:, :, 0], idx, torch.ones(1, 5, 2, 2, device="cuda"),
                         torch.ones(1, 5, 1, device="cuda"), fused=True)
    with pytest.raises(ValueError):
        triton_butterfly_readout(x.unsqueeze(2), torch.ones(1, 8, 32, device="cuda"))


@cuda
def test_hc_rejects_short_projection_and_benchmark_rejects_reference_step():
    from flash_residuals.benchmarks.model import BenchmarkTransformerLM
    from flash_residuals.ops.hc import hc_read_pre_fast

    x = _activation(1, 3, 4, 128)
    with pytest.raises(ValueError, match="fused HC"):
        hc_read_pre_fast(x, _activation(127, 5), _activation(127, 1),
                         _activation(4, 5), _activation(4), _activation(1), _activation(1))
    model = BenchmarkTransformerLM(method="single_pass_mhc_fast", width=160, layers=1, vocab_size=16).cuda()
    with torch.autocast("cuda", torch.bfloat16), pytest.raises(ValueError, match="fused single-pass"):
        model(torch.zeros(1, 4, dtype=torch.long, device="cuda"))

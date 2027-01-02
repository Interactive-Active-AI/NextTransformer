"""Four-stream BF16 transitions, including the delayed Single-Pass predictor."""

from __future__ import annotations

import pytest
import torch

from flash_residuals.modules.mhc import SinglePassMHC
from flash_residuals.utils.precision import is_triton_available


pytestmark = pytest.mark.skipif(
    not is_triton_available() or torch.cuda.get_device_capability()[0] != 8,
    reason="requires the SM8x four-stream fast kernels",
)


@pytest.mark.parametrize("d", [192, 1536])
@pytest.mark.parametrize("reduce", [False, True])
def test_mix_write_bf16(d, reduce):
    from flash_residuals.ops.mhc._mix4 import mix_write, update_grad

    torch.manual_seed(3101)
    s = torch.randn(1, 67, 4, d, dtype=torch.bfloat16, device="cuda")
    y = torch.randn(1, 67, d, dtype=torch.bfloat16, device="cuda")
    post = torch.rand(1, 67, 4, device="cuda")
    res = torch.rand(1, 67, 4, 4, device="cuda") + 0.1
    # Padded MMA rows may see zero * inf. They must not contaminate the
    # four live rows or spread non-finite values to other feature tiles.
    s[0, 3, 0, 0] = float("inf")
    s[0, 4, 1, -1] = float("nan")
    inputs = tuple(x.requires_grad_() for x in (s, y, post, res))
    ref = torch.einsum("btij,btjd->btid", res.bfloat16(), s) + post.bfloat16()[..., None] * y[:, :, None]
    if reduce:
        ref = ref.sum(2)
    result = mix_write(s, y, post, res, reduce=reduce)[int(reduce)]
    torch.testing.assert_close(result, ref, rtol=0, atol=0, equal_nan=True)
    g = torch.randn_like(ref)
    grads = update_grad(s, y, post.bfloat16(), res.bfloat16(), g, reduce=reduce)
    expected = torch.autograd.grad(ref, inputs, g)
    for actual, want in zip(grads, expected):
        torch.testing.assert_close(actual.to(want.dtype), want, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("mode", ["fuse_update_read", "fuse_all"])
@pytest.mark.parametrize("pre_norm", [False, True])
def test_single_pass_bf16_boundaries(mode, pre_norm):
    from flash_residuals.ops.mhc import single_pass as ops

    torch.manual_seed(3103)
    d = 1536
    sp = SinglePassMHC(d, 3, streams=4, iterations=20, pre_norm=pre_norm, mode=mode).cuda()
    with torch.no_grad():
        for predictor in sp.predictors:
            predictor.projection.normal_(std=0.02)
    x = torch.randn(2, 2048, 4, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ys = tuple(torch.randn(2, 2048, d, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3))

    def run(route):
        u0, state, w0, w1 = sp.init_sublayer(x, mode=route)
        s1, u1, w2 = sp.step_sublayer(0, state, ys[0], w0, w1, mode=route)
        s2, u2, _ = sp.step_sublayer(1, s1, ys[1], w1, w2, mode=route)
        out = sp.final_readout(s2, ys[2], w2, mode=route)
        return u0, s1, u1, s2, u2, out

    ref, actual = run("ref"), run(mode)
    assert ops._rounded.supported(x)
    assert type(actual[1].grad_fn).__name__ == (
        "FastSinglePassUpdateReadProjBackward" if mode == "fuse_all" else "FastSinglePassUpdateReadBackward"
    )
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    upstream = tuple(torch.randn_like(t) for t in ref)
    inputs = (x, *ys, *sp.parameters())
    expected = torch.autograd.grad(ref, inputs, upstream)
    grads = torch.autograd.grad(actual, inputs, upstream)
    torch.testing.assert_close(grads, expected, rtol=0, atol=0)


@pytest.mark.parametrize("batched", [False, True])
def test_thin_mm_without_cublas(batched, monkeypatch):
    from flash_residuals.ops.common import _thin_mm

    torch.manual_seed(3104)
    batch = (7,) if batched else ()
    # Integral products avoid differences in the BLAS reduction order.
    a = torch.randint(-2, 3, (*batch, 131, 17), device="cuda").bfloat16().mT
    b = torch.randint(-2, 3, (*batch, 24, 131), device="cuda").bfloat16().mT
    expected = a @ b
    monkeypatch.setattr(_thin_mm, "should_use_blas", lambda **kw: False)
    torch.testing.assert_close(_thin_mm.thin_mm(a, b), expected, atol=0, rtol=0)

"""CUDA Triton kernel parity and bit-exact tests for Flash Residuals."""

from __future__ import annotations

import pytest
import torch

from flash_residuals import (
    AttentionResidualRead,
    ButterflySublayer,
    HyperConnection,
    ManifoldHyperConnection,
    TemporalAugmentation,
)
from flash_residuals.ops import (
    add_mix_norm,
    add_norm,
    completed_values,
    depth_attention,
    hc_write,
    mix_norm,
    residual_mix,
    rms_norm,
    sinkhorn_knopp,
    value_residual,
)
from flash_residuals.utils.precision import is_triton_available

pytestmark = pytest.mark.skipif(not is_triton_available(), reason="requires CUDA and Triton")


def identical(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.dtype == b.dtype and a.shape == b.shape
    view = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[a.dtype]
    assert torch.equal(a.contiguous().view(view), b.contiguous().view(view))


def close_bf16(actual: torch.Tensor, expected: torch.Tensor, relative: float = 0.015, norm_atol: float = 1e-4) -> None:
    a, b = actual.float(), expected.float()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert (a - b).norm() <= relative * b.norm() + norm_atol
    assert (a - b).abs().max() <= relative * 4 * b.abs().max().clamp_min(1e-8) + norm_atol + 1e-6


def _fwd_bwd(fn, inputs, upstream):
    for t in inputs:
        t.grad = None
    out = fn(*inputs)
    if isinstance(out, tuple):
        torch.autograd.backward(out, upstream)
        outs = [o.detach().clone() for o in out]
    else:
        out.backward(upstream)
        outs = [out.detach().clone()]
    grads = [t.grad.clone() for t in inputs]
    for t in inputs:
        t.grad = None
    return outs + grads


def test_base_and_common_bit_exact_cuda():
    torch.manual_seed(11)
    x = torch.randn(4, 64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x0 = torch.randn(4, 64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    d = torch.randn(4, 64, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    a = torch.tensor(0.91, device="cuda", dtype=torch.float32, requires_grad=True)
    b = torch.tensor(0.13, device="cuda", dtype=torch.float32, requires_grad=True)
    g = torch.randn_like(x)
    g2 = torch.randn_like(x)

    for r, f in zip(
        _fwd_bwd(lambda t: rms_norm(t, fused=False), [x], g),
        _fwd_bwd(lambda t: rms_norm(t, fused=True), [x], g),
    ):
        identical(r, f)

    for r, f in zip(
        _fwd_bwd(lambda a_, x_, b_, x0_: residual_mix(a_, x_, b_, x0_, fused=False), [a, x, b, x0], g),
        _fwd_bwd(lambda a_, x_, b_, x0_: residual_mix(a_, x_, b_, x0_, fused=True), [a, x, b, x0], g),
    ):
        identical(r, f)

    for r, f in zip(
        _fwd_bwd(lambda x_, d_: add_norm(x_, d_, fused=False), [x, d], (g, g2)),
        _fwd_bwd(lambda x_, d_: add_norm(x_, d_, fused=True), [x, d], (g, g2)),
    ):
        identical(r, f)

    for r, f in zip(
        _fwd_bwd(lambda a_, x_, b_, x0_: mix_norm(a_, x_, b_, x0_, fused=False), [a, x, b, x0], (g, g2)),
        _fwd_bwd(lambda a_, x_, b_, x0_: mix_norm(a_, x_, b_, x0_, fused=True), [a, x, b, x0], (g, g2)),
    ):
        identical(r, f)

    for r, f in zip(
        _fwd_bwd(lambda a_, u_, d_, b_, x0_: add_mix_norm(a_, u_, d_, b_, x0_, fused=False), [a, x, d, b, x0], (g, g2)),
        _fwd_bwd(lambda a_, u_, d_, b_, x0_: add_mix_norm(a_, u_, d_, b_, x0_, fused=True), [a, x, d, b, x0], (g, g2)),
    ):
        identical(r, f)

    v = torch.randn(4, 64, 12, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    e = torch.randn_like(v, requires_grad=True)
    gate = (3 * torch.rand(4, 64, 12, device="cuda")).bfloat16().requires_grad_()
    gv = torch.randn_like(v)
    for r, f in zip(
        _fwd_bwd(lambda v_, gate_, e_: value_residual(v_, gate_, e_, fused=False), [v, gate, e], gv),
        _fwd_bwd(lambda v_, gate_, e_: value_residual(v_, gate_, e_, fused=True), [v, gate, e], gv),
    ):
        identical(r, f)


@pytest.mark.parametrize("n", [2, 4, 8])
def test_sinkhorn_bit_exact_cuda(n):
    torch.manual_seed(20 + n)
    logits = (torch.randn(2, 32, n, n, device="cuda", dtype=torch.float32) * 3.0).requires_grad_()
    g = torch.randn_like(logits)
    for r, f in zip(
        _fwd_bwd(lambda z: sinkhorn_knopp(z, 20, fused=False), [logits], g),
        _fwd_bwd(lambda z: sinkhorn_knopp(z, 20, fused=True), [logits], g),
    ):
        identical(r, f)


def test_hc_and_mhc_modules_bit_exact_cuda():
    torch.manual_seed(31)
    streams = torch.randn(2, 32, 4, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gh = torch.randn(2, 32, 256, device="cuda", dtype=torch.bfloat16)
    gm = torch.randn_like(streams)
    gb = torch.randn(2, 32, 4, device="cuda", dtype=torch.float32)

    hc = HyperConnection(width=256, streams=4, index=1, gate_init=0.05).cuda()
    with torch.no_grad():
        hc.dynamic_alpha.normal_(std=0.02)
        hc.dynamic_beta.normal_(std=0.02)
    ref_hc = _fwd_bwd(lambda s: hc.read(s, fused=False), [streams], (gh, gm, gb))
    p_ref = [p.grad.clone() for p in hc.parameters()]
    for p in hc.parameters():
        p.grad = None
    fused_hc = _fwd_bwd(lambda s: hc.read(s, fused=True), [streams], (gh, gm, gb))
    p_fused = [p.grad.clone() for p in hc.parameters()]
    for a, b in zip(ref_hc + p_ref, fused_hc + p_fused):
        identical(a, b)

    # Write bit-exact check
    out_sub = torch.randn(2, 32, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(2, 32, 4, device="cuda", dtype=torch.float32, requires_grad=True)
    for a, b in zip(
        _fwd_bwd(lambda s, o, wt: hc_write(s, o, wt, fused=False), [streams, out_sub, w], gm),
        _fwd_bwd(lambda s, o, wt: hc_write(s, o, wt, fused=True), [streams, out_sub, w], gm),
    ):
        identical(a, b)

    # mHC module
    mhc = ManifoldHyperConnection(width=256, streams=4, index=0, gate_init=0.05, iterations=20).cuda()
    with torch.no_grad():
        mhc.projection.normal_(std=0.02)
    ref_mhc = _fwd_bwd(lambda s: mhc.read(s, fused=False), [streams], (gh, gm, gb))
    pm_ref = [p.grad.clone() for p in mhc.parameters()]
    for p in mhc.parameters():
        p.grad = None
    fused_mhc = _fwd_bwd(lambda s: mhc.read(s, fused=True), [streams], (gh, gm, gb))
    pm_fused = [p.grad.clone() for p in mhc.parameters()]
    for a, b in zip(ref_mhc + pm_ref, fused_mhc + pm_fused):
        identical(a, b)


def test_attnres_bit_exact_cuda():
    torch.manual_seed(41)
    mod = AttentionResidualRead(width=512).cuda()
    with torch.no_grad():
        mod.query.normal_(std=0.2)
    sources = [torch.randn(2, 32, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(6)]
    keys = [torch.randn(2, 32, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(6)]
    g = torch.randn(2, 32, 512, device="cuda", dtype=torch.bfloat16)

    ref = _fwd_bwd(
        lambda q, *rest: depth_attention(q, list(rest[:6]), list(rest[6:]), fused=False),
        [mod.query, *sources, *keys],
        g,
    )
    fused = _fwd_bwd(
        lambda q, *rest: depth_attention(q, list(rest[:6]), list(rest[6:]), fused=True),
        [mod.query, *sources, *keys],
        g,
    )
    for a, b in zip(ref, fused):
        identical(a, b)


def test_msar_cuda_parity():
    torch.manual_seed(51)
    aug = TemporalAugmentation(width=128).cuda()
    with torch.no_grad():
        for w in aug.taps:
            w.normal_(std=0.02)
    x = torch.randn(2, 33, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    actual = aug(x, fused=True)
    expected = aug(x, fused=False)
    close_bf16(actual, expected)
    g = torch.randn_like(actual)
    ga = torch.autograd.grad(actual, (x, *aug.taps), g)
    gb = torch.autograd.grad(expected, (x, *aug.taps), g)
    for a, b in zip(ga, gb):
        close_bf16(a, b)

    sources = [torch.randn(2, 16, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(4)]
    weights = torch.randn(3, 4, 2, 16, 4, device="cuda").softmax(1).bfloat16().requires_grad_()
    cv_fused = completed_values(weights, sources, fused=True)
    cv_ref = completed_values(weights, sources, fused=False)
    identical(cv_fused, cv_ref)
    gcv = torch.randn_like(cv_fused)
    for a, b in zip(
        torch.autograd.grad(cv_fused, (weights, *sources), gcv),
        torch.autograd.grad(cv_ref, (weights, *sources), gcv),
    ):
        close_bf16(a, b)


def test_butterfly_res_cuda_parity():
    torch.manual_seed(61)
    sub = ButterflySublayer(width=256, groups=4, streams=8, n_roles=3, rank=16, reverse_bf=False).cuda()
    with torch.no_grad():
        sub.W_r2.normal_(std=0.05)
        sub.W_p2.normal_(std=0.05)
    x = torch.randn(2, 16, 4, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = torch.randn(2, 16, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    next_k = torch.randn(4, 8, 64, device="cuda", dtype=torch.float32, requires_grad=True)

    def run(fused):
        u, fb = sub.read(x, fused=fused)
        x_next, _ = sub.write(x, y, fb, next_k=(next_k if fused else None), fused=fused)
        loss = (u[0].float().square().mean() + u[1].float().square().mean() + u[2].float().square().mean()
                + x_next.float().square().mean())
        grads = torch.autograd.grad(loss, (x, y, *sub.parameters()))
        return (u[0].detach(), u[1].detach(), u[2].detach(), x_next.detach(), *grads)

    for a, b in zip(run(True), run(False)):
        close_bf16(a, b)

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


@pytest.mark.parametrize("n,d", [(2, 256), (4, 256), (8, 256), (4, 1536)])
def test_mhc_fast_cuda_parity(n, d):
    from flash_residuals.ops.mhc import mhc_read, mhc_write

    torch.manual_seed(71 + n + d)
    b, t = 2, 64
    mhc = ManifoldHyperConnection(width=d, streams=n, iterations=20, exact=False).cuda()
    with torch.no_grad():
        mhc.projection.normal_(std=0.02)
        mhc.bias.normal_(std=0.1)
        mhc.gates.fill_(0.05)

    s = torch.randn(b, t, n, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    sub = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(b, t, n, d, device="cuda", dtype=torch.bfloat16)

    def run(fused, exact, inplace=False):
        li, mx, po = mhc.read(s, fused=fused, exact=exact)
        out = mhc.write(mx, sub + 0.1 * li, po, fused=fused, exact=exact, inplace=inplace)
        grads = torch.autograd.grad(out, (s, sub, mhc.projection, mhc.bias, mhc.gates), g)
        return (out.detach(), *grads)

    ref = run(fused=False, exact=True)
    fast = run(fused=True, exact=False)
    for a, b_ref in zip(fast, ref):
        close_bf16(a, b_ref)

    fast_inp = run(fused=True, exact=False, inplace=True)
    for a, b_ref in zip(fast_inp, ref):
        close_bf16(a, b_ref)

    # Functional API + non-contiguous expanded streams + eval/no_grad parity
    base = torch.randn(b, t, 1, d, device="cuda", dtype=torch.bfloat16)
    expanded = base.expand(b, t, n, d)
    mhc.eval()
    with torch.no_grad():
        li_f, mx_f, po_f = mhc.read(expanded)
        li_r, mx_r, po_r = mhc_read(expanded, mhc.projection, mhc.bias, mhc.gates, mhc.iterations, fused=False)
        close_bf16(li_f, li_r)
        close_bf16(mx_f, mx_r)
        close_bf16(po_f, po_r)
        out_f = mhc_write(mx_f, sub.detach(), po_f, fused=True, exact=False)
        out_r = mhc_write(mx_r, sub.detach(), po_r, fused=False)
        close_bf16(out_f, out_r)


def test_mhc_fast_cuda_partial_grads():
    from flash_residuals.ops.mhc import mhc_read

    torch.manual_seed(89)
    b, t, n, d = 2, 32, 4, 256
    mhc = ManifoldHyperConnection(width=d, streams=n, iterations=20, exact=False).cuda()
    with torch.no_grad():
        mhc.projection.normal_(std=0.02)
        mhc.bias.normal_(std=0.1)
        mhc.gates.fill_(0.05)

    s = torch.randn(b, t, n, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gh = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16)
    gp = torch.randn(b, t, n, device="cuda", dtype=torch.float32)

    # Only layer_input + post receive gradients (g_mixed is None)
    li_f, _mx_f, po_f = mhc_read(s, mhc.projection, mhc.bias, mhc.gates, mhc.iterations, fused=True, exact=False)
    li_r, _mx_r, po_r = mhc_read(s, mhc.projection, mhc.bias, mhc.gates, mhc.iterations, fused=False)
    gf = torch.autograd.grad((li_f, po_f), (s, mhc.projection, mhc.bias, mhc.gates), (gh, gp))
    gr = torch.autograd.grad((li_r, po_r), (s, mhc.projection, mhc.bias, mhc.gates), (gh, gp))
    for a, b_ref in zip(gf, gr):
        close_bf16(a, b_ref)


@pytest.mark.parametrize("n,d", [(2, 256), (4, 256), (8, 256), (4, 1536)])
def test_mhc_f_post_res_and_prenorm_cuda(n, d):
    torch.manual_seed(100 + n + d)
    b, t = 4, 64  # m=256 exercises K1+K3 fast backward path for n=4
    mhc = ManifoldHyperConnection(width=d, streams=n, iterations=20).cuda()
    with torch.no_grad():
        mhc.projection.normal_(std=0.02)
        mhc.bias.normal_(std=0.1)
        mhc.gates.fill_(0.05)

    s = torch.randn(b, t, n, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    sub = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(b, t, n, d, device="cuda", dtype=torch.bfloat16)
    g_sum = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16)

    # 1. read_pre + mix_write
    li_r, st_r, po_r = mhc.read_pre(s, fused=False)
    out_r = mhc.mix_write(st_r, sub + 0.1 * li_r, po_r, fused=False)
    gr = torch.autograd.grad(out_r, (s, sub, mhc.projection, mhc.bias, mhc.gates), g)

    li_f, st_f, po_f = mhc.read_pre(s, fused=True)
    out_f = mhc.mix_write(st_f, sub + 0.1 * li_f, po_f, fused=True)
    gf = torch.autograd.grad(out_f, (s, sub, mhc.projection, mhc.bias, mhc.gates), g)
    for idx_t, (a, b_ref) in enumerate(zip((out_f.detach(), *gf), (out_r.detach(), *gr))):
        close_bf16(a, b_ref, relative=0.05 if idx_t == 5 else 0.015)

    # 2. read_pre_norm + mix_write
    nh_r, st_r, po_r = mhc.read_pre_norm(s, fused=False)
    out_r = mhc.mix_write(st_r, sub + 0.1 * nh_r, po_r, fused=False)
    gr = torch.autograd.grad(out_r, (s, sub, mhc.projection, mhc.bias, mhc.gates), g)

    nh_f, st_f, po_f = mhc.read_pre_norm(s, fused=True)
    out_f = mhc.mix_write(st_f, sub + 0.1 * nh_f, po_f, fused=True)
    gf = torch.autograd.grad(out_f, (s, sub, mhc.projection, mhc.bias, mhc.gates), g)
    for idx_t, (a, b_ref) in enumerate(zip((out_f.detach(), *gf), (out_r.detach(), *gr))):
        close_bf16(a, b_ref, relative=0.05 if idx_t == 5 else 0.015)

    # 3. read_pre_norm + mix_write_sum (final layer)
    nh_r, st_r, po_r = mhc.read_pre_norm(s, fused=False)
    ys_r = mhc.mix_write_sum(st_r, sub + 0.1 * nh_r, po_r, fused=False)
    gr = torch.autograd.grad(ys_r, (s, sub, mhc.projection, mhc.bias, mhc.gates), g_sum)

    nh_f, st_f, po_f = mhc.read_pre_norm(s, fused=True)
    ys_f = mhc.mix_write_sum(st_f, sub + 0.1 * nh_f, po_f, fused=True)
    gf = torch.autograd.grad(ys_f, (s, sub, mhc.projection, mhc.bias, mhc.gates), g_sum)
    assert ys_f.dtype == torch.bfloat16
    for idx_t, (a, b_ref) in enumerate(zip((ys_f.detach(), *gf), (ys_r.detach(), *gr))):
        close_bf16(a, b_ref, relative=0.05 if idx_t == 5 else 0.015)


def test_mhc_prenorm_bf16_proj_and_cudagraph_cuda():
    torch.manual_seed(202)
    b, t, n, d = 4, 64, 4, 256
    mhc = ManifoldHyperConnection(width=d, streams=n, iterations=20).cuda()
    with torch.no_grad():
        mhc.projection.normal_(std=0.02)
        mhc.bias.normal_(std=0.1)
        mhc.gates.fill_(0.05)
    mhc.projection = torch.nn.Parameter(mhc.projection.to(torch.bfloat16))

    s = torch.randn(b, t, n, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    sub = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(b, t, n, d, device="cuda", dtype=torch.bfloat16)

    nh_r, st_r, po_r = mhc.read_pre_norm(s, fused=False)
    out_r = mhc.mix_write(st_r, sub + 0.1 * nh_r, po_r, fused=False)
    gr = torch.autograd.grad(out_r, (s, sub, mhc.projection, mhc.bias, mhc.gates), g)

    nh_f, st_f, po_f = mhc.read_pre_norm(s, fused=True)
    out_f = mhc.mix_write(st_f, sub + 0.1 * nh_f, po_f, fused=True)
    gf = torch.autograd.grad(out_f, (s, sub, mhc.projection, mhc.bias, mhc.gates), g)
    for idx_t, (a, b_ref) in enumerate(zip((out_f.detach(), *gf), (out_r.detach(), *gr))):
        close_bf16(a, b_ref, relative=0.05 if idx_t == 5 else 0.015)

    # Verify CUDAGraph capture & replay (fresh leaf tensors bound to capture stream)
    mhc_cg = ManifoldHyperConnection(width=d, streams=n, iterations=20).cuda()
    mhc_cg.projection = torch.nn.Parameter(mhc.projection.detach().clone())
    mhc_cg.bias = torch.nn.Parameter(mhc.bias.detach().clone())
    mhc_cg.gates = torch.nn.Parameter(mhc.gates.detach().clone())
    s_cg = s.detach().clone().requires_grad_(True)
    sub_cg = sub.detach().clone().requires_grad_(True)

    def step():
        s_cg.grad = sub_cg.grad = None
        for p in mhc_cg.parameters():
            p.grad = None
        nh, st, po = mhc_cg.read_pre_norm(s_cg, fused=True)
        out = mhc_cg.mix_write(st, sub_cg + 0.1 * nh, po, fused=True)
        out.backward(g)
        return out

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
    stream.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg, stream=stream):
        out_g = step()
    cg.replay()
    torch.cuda.synchronize()
    close_bf16(out_g.detach(), out_r.detach())


@pytest.mark.parametrize("n,d,k", [
    (2, 256, 4),
    (4, 256, 1),
    (4, 256, 2),
    (4, 256, 3),
    (4, 256, 4),
    (8, 256, 4),
    (4, 1536, 2),
    (4, 1536, 4),
])
def test_simplehc_fused_triton_parity(n, d, k):
    from flash_residuals.modules.simplehc import SimpleHCGroupGates
    from flash_residuals.ops.simplehc import (
        simplehc_group_gates_ref,
        simplehc_group_read_base_ref,
        simplehc_group_write_ref,
        simplehc_sublayer_input_ref,
    )

    torch.manual_seed(200 + n + d + k)
    b, t = 2, 64
    shc = SimpleHCGroupGates(width=d, streams=n, size=k, init_std=0.02, alpha_init=0.05).cuda()
    with torch.no_grad():
        shc.bias.normal_(std=0.1)
    s = torch.randn(b, t, n, d, device="cuda", dtype=torch.bfloat16)
    subs = [torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16) for _ in range(k)]
    g = torch.randn(b, t, n, d, device="cuda", dtype=torch.bfloat16)
    g_sum = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16)

    # 1. Normal group parity
    s_r = s.clone().requires_grad_(True)
    subs_r = [u.clone().requires_grad_(True) for u in subs]
    pre_r, post_r = simplehc_group_gates_ref(s_r, shc.projection, shc.alpha, shc.bias, k)
    base_r = simplehc_group_read_base_ref(s_r, pre_r)
    outs_r = []
    for a in range(k):
        h = simplehc_sublayer_input_ref(base_r[:, :, a], pre_r[:, :, a], post_r[:, :, :a], outs_r)
        outs_r.append(subs_r[a] + 0.1 * torch.nn.functional.rms_norm(h, (d,)))
    out_r = simplehc_group_write_ref(s_r, outs_r, post_r)
    gr = torch.autograd.grad(out_r, (s_r, *subs_r, shc.projection, shc.alpha, shc.bias), g, retain_graph=True)

    s_f = s.clone().requires_grad_(True)
    subs_f = [u.clone().requires_grad_(True) for u in subs]
    out_f = shc.apply_group_prenormed(
        s_f, [lambda nh, u=u: u + 0.1 * nh for u in subs_f], sum_streams=False, fused=True
    )
    gf = torch.autograd.grad(out_f, (s_f, *subs_f, shc.projection, shc.alpha, shc.bias), g)
    for a_t, b_t in zip([out_f, *gf], [out_r, *gr]):
        close_bf16(a_t, b_t, relative=0.025)

    # 2. Final-group write_sum parity
    ys_r = out_r.sum(dim=2).to(torch.bfloat16)
    gr_s = torch.autograd.grad(ys_r, (s_r, *subs_r, shc.projection, shc.alpha, shc.bias), g_sum)
    s_f2 = s.clone().requires_grad_(True)
    subs_f2 = [u.clone().requires_grad_(True) for u in subs]
    ys_f = shc.apply_group_prenormed(
        s_f2, [lambda nh, u=u: u + 0.1 * nh for u in subs_f2], sum_streams=True, fused=True
    )
    assert ys_f.dtype == torch.bfloat16
    gf_s = torch.autograd.grad(ys_f, (s_f2, *subs_f2, shc.projection, shc.alpha, shc.bias), g_sum)
    for a_t, b_t in zip([ys_f, *gf_s], [ys_r, *gr_s]):
        close_bf16(a_t, b_t, relative=0.025)


def test_simplehc_group0_broadcast_and_cudagraph():
    from flash_residuals.modules.simplehc import SimpleHCGroupGates
    from flash_residuals.ops.simplehc import (
        simplehc_group_gates_ref,
        simplehc_group_read_base_ref,
        simplehc_group_write_ref,
        simplehc_sublayer_input_ref,
    )

    torch.manual_seed(303)
    b, t, n, d, k = 2, 64, 4, 256, 4
    shc = SimpleHCGroupGates(width=d, streams=n, size=k, init_std=0.02, alpha_init=0.05).cuda()
    with torch.no_grad():
        shc.bias.normal_(std=0.1)
    x0 = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16)
    subs = [torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16) for _ in range(k)]
    g = torch.randn(b, t, n, d, device="cuda", dtype=torch.bfloat16)

    x_r = x0.clone().requires_grad_(True)
    subs_r = [u.clone().requires_grad_(True) for u in subs]
    s_r = x_r[:, :, None, :].expand(b, t, n, d)
    pre_r, post_r = simplehc_group_gates_ref(s_r, shc.projection, shc.alpha, shc.bias, k)
    base_r = simplehc_group_read_base_ref(s_r, pre_r)
    outs_r = []
    for a in range(k):
        h = simplehc_sublayer_input_ref(base_r[:, :, a], pre_r[:, :, a], post_r[:, :, :a], outs_r)
        outs_r.append(subs_r[a] + 0.1 * torch.nn.functional.rms_norm(h, (d,)))
    out_r = simplehc_group_write_ref(s_r, outs_r, post_r)
    gr = torch.autograd.grad(out_r, (x_r, *subs_r, shc.projection, shc.alpha, shc.bias), g)

    for mode in ("3d", "4d_expand"):
        x_f = x0.clone().requires_grad_(True)
        subs_f = [u.clone().requires_grad_(True) for u in subs]
        inp = x_f if mode == "3d" else x_f[:, :, None, :].expand(b, t, n, d)
        out_f = shc.apply_group_prenormed(
            inp, [lambda nh, u=u: u + 0.1 * nh for u in subs_f], sum_streams=False, fused=True
        )
        gf = torch.autograd.grad(out_f, (x_f, *subs_f, shc.projection, shc.alpha, shc.bias), g)
        for a_t, b_t in zip([out_f, *gf], [out_r, *gr]):
            close_bf16(a_t, b_t, relative=0.025)

    # CUDAGraph capture & replay with mutated inputs (fresh module bound to capture stream)
    shc_cg = SimpleHCGroupGates(width=d, streams=n, size=k, init_std=0.02, alpha_init=0.05).cuda()
    with torch.no_grad():
        shc_cg.projection.copy_(shc.projection)
        shc_cg.alpha.copy_(shc.alpha)
        shc_cg.bias.copy_(shc.bias)
    x_cg = x0.clone().requires_grad_(True)
    subs_cg = [u.clone().requires_grad_(True) for u in subs]
    g_cg = g.clone()

    def step():
        x_cg.grad = None
        for u in subs_cg:
            u.grad = None
        for p in shc_cg.parameters():
            p.grad = None
        out = shc_cg.apply_group_prenormed(
            x_cg, [lambda nh, u=u: u + 0.1 * nh for u in subs_cg], sum_streams=False, fused=True
        )
        out.backward(g_cg)
        return out

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
    stream.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg, stream=stream):
        out_cg = step()
    with torch.no_grad():
        x_cg.normal_()
        for u in subs_cg:
            u.normal_()
        g_cg.normal_()
    cg.replay()
    torch.cuda.synchronize()
    cg_snap = [out_cg.detach().clone(), x_cg.grad.detach().clone(), shc_cg.projection.grad.detach().clone()]
    out_eg = step()
    torch.cuda.synchronize()
    eg_snap = [out_eg.detach().clone(), x_cg.grad.detach().clone(), shc_cg.projection.grad.detach().clone()]
    for a_t, b_t in zip(cg_snap, eg_snap):
        close_bf16(a_t, b_t, relative=1e-4)


@pytest.mark.parametrize("next_k,sum_final", [(4, False), (2, True)])
def test_simplehc_cross_group_write_and_prepare_next_cuda(next_k: int, sum_final: bool):
    from flash_residuals.modules.simplehc import SimpleHCGroupGates
    from flash_residuals.ops.simplehc import (
        simplehc_corr_norm_fast,
        simplehc_group_prepare_fast,
        simplehc_group_write_and_prepare_next_fast,
        simplehc_group_write_fast,
        simplehc_group_write_sum_fast,
    )

    torch.manual_seed(404 + next_k)
    b, t, n, d = 2, 64, 4, 256
    g1 = SimpleHCGroupGates(width=d, streams=n, size=4, init_std=0.02, alpha_init=0.05).cuda()
    g2 = SimpleHCGroupGates(width=d, streams=n, size=next_k, init_std=0.02, alpha_init=0.05).cuda()
    with torch.no_grad():
        g1.bias.normal_(std=0.1)
        g2.bias.normal_(std=0.1)
    s0 = torch.randn(b, t, n, d, device="cuda", dtype=torch.bfloat16)
    subs1 = [torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16) for _ in range(4)]
    subs2 = [torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16) for _ in range(next_k)]
    grad = torch.randn(b, t, d if sum_final else n * d, device="cuda", dtype=torch.bfloat16)
    if not sum_final:
        grad = grad.view(b, t, n, d)

    def run(fused_boundary: bool):
        s = s0.clone().requires_grad_(True)
        u1 = [u.clone().requires_grad_(True) for u in subs1]
        u2 = [u.clone().requires_grad_(True) for u in subs2]
        nh0, st1 = simplehc_group_prepare_fast(s, g1.projection, g1.alpha, g1.bias, 4)
        outs1 = [u1[0] + 0.1 * nh0]
        for a in range(1, 4):
            outs1.append(u1[a] + 0.1 * simplehc_corr_norm_fast(st1, a, outs1))
        if fused_boundary:
            nh0_2, st2 = simplehc_group_write_and_prepare_next_fast(
                st1, outs1, g2.projection, g2.alpha, g2.bias, next_k
            )
        else:
            s_mid = simplehc_group_write_fast(st1, outs1)
            nh0_2, st2 = simplehc_group_prepare_fast(s_mid, g2.projection, g2.alpha, g2.bias, next_k)
        outs2 = [u2[0] + 0.1 * nh0_2]
        for a in range(1, next_k):
            outs2.append(u2[a] + 0.1 * simplehc_corr_norm_fast(st2, a, outs2))
        out = simplehc_group_write_sum_fast(st2, outs2) if sum_final else simplehc_group_write_fast(st2, outs2)
        grads = torch.autograd.grad(
            out,
            (s, *u1, *u2, g1.projection, g1.alpha, g1.bias, g2.projection, g2.alpha, g2.bias),
            grad,
        )
        return (out.detach(), *[x.detach() for x in grads])

    ref = run(False)
    got = run(True)
    for a_t, b_t in zip(got, ref):
        close_bf16(a_t, b_t, relative=0.01)

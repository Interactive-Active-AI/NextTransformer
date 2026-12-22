"""Regression tests for SimpleHC dispatch and fused gradient accumulation."""

import pytest
import torch

from flash_residuals.modules.simplehc import SimpleHCGroupGates, apply_simplehc_groups_prenormed
from flash_residuals.ops.simplehc import (
    can_use_simplehc_fast_triton,
    simplehc_corr_norm,
    simplehc_group_prepare,
    simplehc_group_write_sum,
)
from flash_residuals.utils.precision import is_triton_available

cuda = pytest.mark.skipif(not is_triton_available(), reason="requires CUDA and Triton")


def _prepare(group, streams, fused=None):
    return simplehc_group_prepare(
        streams, group.projection, group.alpha, group.bias, group.size, fused=fused
    )


def test_simplehc_validates_groups_and_parameters():
    x = torch.randn(1, 5, 16)
    group = SimpleHCGroupGates(16, size=2)
    with pytest.raises(ValueError, match="non-empty"):
        apply_simplehc_groups_prenormed([], x, [])
    with pytest.raises(ValueError, match="one callable"):
        apply_simplehc_groups_prenormed([group], x, [torch.tanh] * 3)
    with pytest.raises(ValueError, match="parameters"):
        _prepare(group, x[:, :, None].expand(-1, -1, 2, -1))
    with pytest.raises(ValueError, match="parameters"):
        simplehc_group_prepare(x, group.projection, group.alpha[:1], group.bias, group.size)


@cuda
def test_simplehc_small_activations_and_dynamic_rows():
    group = SimpleHCGroupGates(128, size=2, alpha_init=0).cuda()
    for tokens in (1, 64, 17):
        x = torch.full((1, tokens, 128), 1 / 128, dtype=torch.bfloat16, device="cuda")
        ref, state_ref = _prepare(group, x, False)
        fast, state_fast = _prepare(group, x, True)
        torch.testing.assert_close(fast, ref)
        zeros = [torch.zeros_like(x)]
        torch.testing.assert_close(
            simplehc_corr_norm(state_fast, 1, zeros), simplehc_corr_norm(state_ref, 1, zeros)
        )


@cuda
def test_simplehc_rejects_incompatible_kernel_inputs():
    group = SimpleHCGroupGates(128, size=2).cuda()
    x = torch.randn(1, 64, 4, 128, device="cuda", dtype=torch.bfloat16)
    proj, alpha, bias = group.projection, group.alpha, group.bias
    assert not can_use_simplehc_fast_triton(x, proj, alpha[:1], bias, 2)
    assert not can_use_simplehc_fast_triton(x, proj, alpha, bias.cpu(), 2)
    transposed = proj.t().contiguous().t()
    assert not can_use_simplehc_fast_triton(x, transposed, alpha, bias, 2)
    out, state = simplehc_group_prepare(x, transposed, alpha, bias, 2)
    assert state[0] == "ref"
    torch.testing.assert_close(out, _prepare(group, x, False)[0])
    _, state = _prepare(group, x, True)
    with pytest.raises(ValueError, match="index"):
        simplehc_corr_norm(state, 0, [])
    with pytest.raises(ValueError, match="outputs"):
        simplehc_group_write_sum(state, [out])
    with pytest.raises(ValueError, match="outputs"):
        simplehc_corr_norm(state, 1, [out[:, :, :32]])


@cuda
def test_simplehc_unsupported_next_group_falls_back():
    groups = [SimpleHCGroupGates(128, size=k, alpha_init=0).cuda() for k in (4, 5)]
    x = torch.full((1, 64, 128), 1 / 128, dtype=torch.bfloat16, device="cuda")
    fns = [torch.zeros_like] * 9
    actual = apply_simplehc_groups_prenormed(groups, x, fns)
    ref = apply_simplehc_groups_prenormed(groups, x, fns, fused=False)
    torch.testing.assert_close(actual, ref)
    with pytest.raises(ValueError, match="preconditions"):
        apply_simplehc_groups_prenormed(groups, x, fns, fused=True)


@cuda
@pytest.mark.parametrize("sizes", [(3,), (4, 2)])
def test_simplehc_detached_sublayer_gradients(sizes):
    torch.manual_seed(523)
    groups = [SimpleHCGroupGates(128, size=k).cuda() for k in sizes]
    params = tuple(p for g in groups for p in g.parameters())
    x = torch.randn(1, 64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    upstream = torch.randn_like(x)

    def run(fused):
        outputs = []

        def first(h):
            outputs.append(h)
            return h

        # The second sublayer severs the chain, but later corrections still
        # depend on the first output, as does a separate loss branch.
        fns = [first, torch.zeros_like] + [torch.tanh] * (sum(sizes) - 2)
        out = apply_simplehc_groups_prenormed(groups, x, fns, fused=fused)
        return torch.autograd.grad((out, outputs[0]), (x, *params), (upstream, upstream))

    for got, ref in zip(run(True), run(False)):
        assert (got.float() - ref.float()).norm() <= 0.03 * ref.float().norm() + 1e-4


@cuda
def test_simplehc_expanded_view_preserves_per_stream_gradients():
    group = SimpleHCGroupGates(128, size=2).cuda()
    x = torch.ones(1, 64, 1, 128, device="cuda", dtype=torch.bfloat16)
    streams = x.expand(-1, -1, 4, -1).requires_grad_()
    # With zero outputs the group is the identity, even for a stride-zero input.
    out = group.apply_group_prenormed(streams, [torch.zeros_like] * 2, fused=True)
    upstream = torch.arange(4, device="cuda", dtype=x.dtype)[None, None, :, None].expand_as(out)
    grad, = torch.autograd.grad(out, (streams,), upstream)
    torch.testing.assert_close(grad, upstream)


@cuda
@pytest.mark.parametrize("sizes", [(1,), (2,), (3,), (4,), (4, 2), (4, 3), (2, 2, 2)])
def test_simplehc_tail_groups_and_linear_vs_general_parity(sizes):
    torch.manual_seed(701)
    groups = [SimpleHCGroupGates(128, size=k).cuda() for k in sizes]
    params = tuple(p for g in groups for p in g.parameters())
    x = torch.randn(2, 64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    upstream = torch.randn_like(x)
    fns = [torch.tanh] * sum(sizes)

    from flash_residuals.modules.simplehc import apply_simplehc_groups_linear

    y_ref = apply_simplehc_groups_prenormed(groups, x, fns, fused=False)
    g_ref = torch.autograd.grad(y_ref, (x, *params), upstream)

    for fn in (apply_simplehc_groups_prenormed, apply_simplehc_groups_linear):
        y_got = fn(groups, x, fns, fused=True)
        g_got = torch.autograd.grad(y_got, (x, *params), upstream)
        assert (y_got.float() - y_ref.float()).norm() <= 0.01 * y_ref.float().norm() + 1e-4
        for gg, gr in zip(g_got, g_ref):
            assert (gg.float() - gr.float()).norm() <= 0.03 * gr.float().norm() + 1e-4


@cuda
@pytest.mark.parametrize("sizes", [(4,), (4, 2), (4, 4)])
def test_simplehc_detached_only_and_aux_loss_guard(sizes):
    """Detached middle sublayers work in BOTH general & linear paths; aux loss works in general and raises clearly in linear."""
    from flash_residuals.modules.simplehc import apply_simplehc_groups_linear

    torch.manual_seed(702)
    groups = [SimpleHCGroupGates(128, size=k).cuda() for k in sizes]
    params = tuple(p for g in groups for p in g.parameters())
    x = torch.randn(1, 64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    upstream = torch.randn_like(x)

    # 1) Detached sublayer in group 0 AND group 1 (if present), no aux loss -> BOTH general and linear pass!
    def make_detached_fns():
        fns = [torch.tanh] * sum(sizes)
        fns[1] = torch.zeros_like
        if len(sizes) > 1 and sizes[1] >= 2:
            fns[sizes[0] + 1] = torch.zeros_like
        return fns

    y_ref = apply_simplehc_groups_prenormed(groups, x, make_detached_fns(), fused=False)
    g_ref = torch.autograd.grad(y_ref, (x, *params), upstream)
    got_both = []
    for fn in (apply_simplehc_groups_prenormed, apply_simplehc_groups_linear):
        y_got = fn(groups, x, make_detached_fns(), fused=True)
        g_got = torch.autograd.grad(y_got, (x, *params), upstream)
        got_both.append(g_got)
        # Input gradient must stay tight (<= 1%); small BF16 alpha/bias params stay within baseline BF16 floor.
        assert (g_got[0].float() - g_ref[0].float()).norm() <= 0.01 * g_ref[0].float().norm() + 1e-4
        for gg, gr in zip(g_got[1:], g_ref[1:]):
            assert (gg.float() - gr.float()).norm() <= 0.12 * gr.float().norm() + 1e-4
    # General hook-fused path and linear path must agree tightly with each other!
    for ga, gb in zip(got_both[0], got_both[1]):
        assert (ga.float() - gb.float()).norm() <= 0.005 * gb.float().norm() + 1e-4

    # 2) Auxiliary loss attached to o_0 -> general path matches reference; linear path refuses silently corrupting!
    def run_aux(fn, fused):
        captured = []
        def first(h):
            out = torch.tanh(h)
            captured.append(out)
            return out
        fns = [first] + [torch.tanh] * (sum(sizes) - 1)
        out = fn(groups, x, fns, fused=fused)
        return torch.autograd.grad((out, captured[0]), (x, *params), (upstream, upstream))

    g_aux_ref = run_aux(apply_simplehc_groups_prenormed, False)
    g_aux_gen = run_aux(apply_simplehc_groups_prenormed, True)
    for gg, gr in zip(g_aux_gen, g_aux_ref):
        assert (gg.float() - gr.float()).norm() <= 0.03 * gr.float().norm() + 1e-4

    with pytest.raises(RuntimeError, match="external gradient branch"):
        run_aux(apply_simplehc_groups_linear, True)


@cuda
def test_simplehc_partial_backward_without_group_write():
    """Differentiating an intermediate corr_norm output without GroupWrite running falls back cleanly."""
    torch.manual_seed(703)
    group = SimpleHCGroupGates(128, size=4).cuda()
    x = torch.randn(1, 64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    upstream = torch.randn_like(x)

    def run(fused):
        nh0, state = _prepare(group, x, fused)
        o0 = torch.tanh(nh0)
        nh1 = simplehc_corr_norm(state, 1, (o0,))
        o1 = torch.tanh(nh1)
        nh2 = simplehc_corr_norm(state, 2, (o0, o1))
        return torch.autograd.grad(nh2, (x, group.projection, group.alpha, group.bias), upstream)

    g_fast, g_ref = run(True), run(False)
    assert (g_fast[0].float() - g_ref[0].float()).norm() <= 0.01 * g_ref[0].float().norm() + 1e-4
    for gg, gr in zip(g_fast[1:], g_ref[1:]):
        assert (gg.float() - gr.float()).norm() <= 0.15 * gr.float().norm() + 1e-4


@cuda
@pytest.mark.parametrize("use_reentrant", [False, True])
def test_simplehc_activation_checkpointing(use_reentrant):
    from torch.utils.checkpoint import checkpoint
    from flash_residuals.modules.simplehc import apply_simplehc_groups_linear

    torch.manual_seed(704)
    groups = torch.nn.ModuleList([SimpleHCGroupGates(128, size=k).cuda() for k in (4, 2)])
    x = torch.randn(1, 64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    upstream = torch.randn_like(x)

    def fwd_ref(inp):
        return apply_simplehc_groups_prenormed(groups, inp, [torch.tanh] * 6, fused=False)

    def fwd_gen(inp):
        return apply_simplehc_groups_prenormed(groups, inp, [torch.tanh] * 6, fused=True)

    def fwd_lin(inp):
        return apply_simplehc_groups_linear(groups, inp, [torch.tanh] * 6, fused=True)

    params = tuple(groups.parameters())
    g_ref = torch.autograd.grad(fwd_ref(x), (x, *params), upstream)
    for fn in (fwd_gen, fwd_lin):
        x_in = x.detach().clone().requires_grad_(True)
        for p_i in params:
            p_i.grad = None
        y = checkpoint(fn, x_in, use_reentrant=use_reentrant)
        y.backward(upstream)
        g_got = (x_in.grad, *(p_i.grad for p_i in params))
        for gg, gr in zip(g_got, g_ref):
            assert gg is not None
            assert (gg.float() - gr.float()).norm() <= 0.03 * gr.float().norm() + 1e-4


@cuda
def test_simplehc_reentrant_retain_graph_backward():
    from flash_residuals.modules.simplehc import apply_simplehc_groups_linear

    torch.manual_seed(705)
    groups = torch.nn.ModuleList([SimpleHCGroupGates(128, size=k).cuda() for k in (4, 2)])
    params = tuple(groups.parameters())
    x = torch.randn(1, 64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    u1 = torch.randn_like(x)
    u2 = torch.randn_like(x)

    y_ref = apply_simplehc_groups_prenormed(groups, x, [torch.tanh] * 6, fused=False)
    g1_ref = torch.autograd.grad(y_ref, (x, *params), u1, retain_graph=True)
    g2_ref = torch.autograd.grad(y_ref, (x, *params), u2, retain_graph=False)

    for fn in (apply_simplehc_groups_prenormed, apply_simplehc_groups_linear):
        y = fn(groups, x, [torch.tanh] * 6, fused=True)
        g1 = torch.autograd.grad(y, (x, *params), u1, retain_graph=True)
        g2 = torch.autograd.grad(y, (x, *params), u2, retain_graph=False)
        for gg, gr in zip(g1, g1_ref):
            assert (gg.float() - gr.float()).norm() <= 0.03 * gr.float().norm() + 1e-4
        for gg, gr in zip(g2, g2_ref):
            assert (gg.float() - gr.float()).norm() <= 0.03 * gr.float().norm() + 1e-4


@cuda
def test_simplehc_concurrent_cuda_streams():
    from flash_residuals.modules.simplehc import apply_simplehc_groups_linear

    torch.manual_seed(706)
    g_a = torch.nn.ModuleList([SimpleHCGroupGates(128, size=4).cuda(), SimpleHCGroupGates(128, size=2).cuda()])
    g_b = torch.nn.ModuleList([SimpleHCGroupGates(128, size=4).cuda(), SimpleHCGroupGates(128, size=2).cuda()])
    x_a = torch.randn(1, 64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_b = torch.randn(1, 64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    u_a = torch.randn_like(x_a)
    u_b = torch.randn_like(x_b)

    ref_a = torch.autograd.grad(apply_simplehc_groups_prenormed(g_a, x_a, [torch.tanh] * 6, fused=False), (x_a, *g_a.parameters()), u_a)
    ref_b = torch.autograd.grad(apply_simplehc_groups_prenormed(g_b, x_b, [torch.tanh] * 6, fused=False), (x_b, *g_b.parameters()), u_b)

    default_stream = torch.cuda.current_stream()
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    s1.wait_stream(default_stream)
    s2.wait_stream(default_stream)
    with torch.cuda.stream(s1):
        y_a = apply_simplehc_groups_linear(g_a, x_a, [torch.tanh] * 6, fused=True)
    with torch.cuda.stream(s2):
        y_b = apply_simplehc_groups_prenormed(g_b, x_b, [torch.tanh] * 6, fused=True)
    with torch.cuda.stream(s1):
        got_a = torch.autograd.grad(y_a, (x_a, *g_a.parameters()), u_a)
    with torch.cuda.stream(s2):
        got_b = torch.autograd.grad(y_b, (x_b, *g_b.parameters()), u_b)
    torch.cuda.synchronize()

    single_a = torch.autograd.grad(apply_simplehc_groups_linear(g_a, x_a, [torch.tanh] * 6, fused=True), (x_a, *g_a.parameters()), u_a)
    single_b = torch.autograd.grad(apply_simplehc_groups_prenormed(g_b, x_b, [torch.tanh] * 6, fused=True), (x_b, *g_b.parameters()), u_b)
    for gg, sg, gr in zip(got_a, single_a, ref_a):
        assert (gg.float() - sg.float()).norm() <= 1e-3 * sg.float().norm() + 1e-4
        assert (gg.float() - gr.float()).norm() <= 0.05 * gr.float().norm() + 1e-4
    for gg, sg, gr in zip(got_b, single_b, ref_b):
        assert (gg.float() - sg.float()).norm() <= 1e-3 * sg.float().norm() + 1e-4
        assert (gg.float() - gr.float()).norm() <= 0.05 * gr.float().norm() + 1e-4


@cuda
def test_repeated_correction_accumulates_both_gradients():
    torch.manual_seed(63)
    group = SimpleHCGroupGates(128, size=4).cuda()
    x = torch.randn(1, 64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn_like(x)

    def run(fused):
        h, state = _prepare(group, x, fused)
        outputs = [h.tanh()]
        for row in range(1, 4):
            outputs.append(simplehc_corr_norm(state, row, outputs).tanh())
        y = simplehc_group_write_sum(state, outputs)
        aux = simplehc_corr_norm(state, 1, outputs[:1])
        return torch.autograd.grad((y, aux), (x, *group.parameters()), (grad, 10 * grad))

    for got, ref in zip(run(True), run(False)):
        assert (got.float() - ref.float()).norm() < 0.03 * ref.float().norm() + 1e-4


@cuda
def test_linear_guard_survives_group_boundary():
    from flash_residuals.modules.simplehc import apply_simplehc_groups_linear

    groups = [SimpleHCGroupGates(128, size=k).cuda() for k in (4, 2)]
    x = torch.randn(1, 64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    captured = []

    def capture(h):
        captured.append(h.tanh())
        return captured[-1]

    y = apply_simplehc_groups_linear(groups, x, [torch.tanh] * 4 + [capture, torch.tanh], fused=True)
    with pytest.raises(RuntimeError, match="external gradient branch"):
        torch.autograd.grad(y.sum() + captured[0].sum(), x)

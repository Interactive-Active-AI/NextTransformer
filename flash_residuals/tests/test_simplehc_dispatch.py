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

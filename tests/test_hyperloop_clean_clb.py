"""Check the hyperloop_clean_clb plugin with small CPU models and nonzero residual updates."""

from dataclasses import replace

import pytest
import torch

from nexttransformer.methods.hyperloop_clean_clb.kernels_s4 import cayley_so4_ref
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model


def test_tied_middle_blocks_use_distinct_controllers():
    model = build_model(debug_config("hyperloop_clean_clb"), seed=5)
    maps = model.residual_maps
    assert model.virtual_ids == [0, 1, 2, 1, 2, 3]
    assert [m.roles_out for m in maps] == [1, 3] * 5 + [1, 1]
    assert [m.m_x for m in maps] == [1] + [4] * 11
    assert len({id(m.W_enc) for m in maps}) == len(maps)


@pytest.mark.parametrize("roles", [1, 3])
def test_initial_identity_causality_and_controller_gradients(roles):
    cfg = debug_config("hyperloop_clean_clb")
    cfg = replace(cfg, options=dict(cfg.options, attn_roles=roles))
    model = build_model(cfg, seed=7)
    gen = torch.Generator().manual_seed(9)
    tokens = torch.randint(cfg.vocab_size, (2, 8), generator=gen)
    with torch.no_grad():
        hidden, _ = model._ordinary_hidden(tokens)
        torch.testing.assert_close(
            hidden, model._embed_reference(tokens), atol=3e-6, rtol=1e-5
        )
        # Activate the zero-initialized output projections and controller paths.
        for p in model.parameters():
            if p.requires_grad:
                p.add_(0.02 * torch.randn(p.shape, generator=gen, dtype=p.dtype))
        changed = tokens.clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % cfg.vocab_size
        original, _ = model._ordinary_hidden(tokens)
        modified, _ = model._ordinary_hidden(changed)
        torch.testing.assert_close(original[:, :4], modified[:, :4], rtol=0, atol=0)
        assert not torch.equal(original[:, 4:], modified[:, 4:])

    loss = model(tokens, tokens.roll(-1, dims=1))
    assert torch.isfinite(loss)
    loss.backward()
    for name, param in model.residual_maps.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    assert all(torch.count_nonzero(m.W_2.grad) for m in model.residual_maps)


def test_cayley_transport_is_orthogonal_and_reversible():
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(2, 3, 4, 16, generator=gen, dtype=torch.float64)
    angles = torch.randn(2, 3, 6, generator=gen, dtype=torch.float64)
    y = cayley_so4_ref(x, angles)
    torch.testing.assert_close(y.square().sum(-2), x.square().sum(-2))
    torch.testing.assert_close(cayley_so4_ref(y, -angles, reverse=True), x)


@pytest.mark.parametrize(
    "key,value",
    [
        ("dh", 7),
        ("rank_h", 0),
        ("attn_roles", 2),
        ("full_stream_enc", 2),
        ("loops", 0),
        ("begin_layers", 3),
        ("begin_layers", -1),
        ("end_layers", -1),
        ("begin_layers", 1.5),
        ("end_layers", 1.5),
        ("begin_layers", True),
        ("end_layers", False),
    ],
)
def test_invalid_controller_options(key, value):
    cfg = debug_config("hyperloop_clean_clb")
    with pytest.raises(ValueError, match=key):
        replace(cfg, options={**dict(cfg.options), key: value})


def test_zero_prefix_and_suffix_repeat_the_whole_model():
    cfg = debug_config("hyperloop_clean_clb")
    cfg = replace(cfg, options=dict(cfg.options, begin_layers=0, end_layers=0))
    model = build_model(cfg, seed=5)
    assert model.virtual_ids == list(range(cfg.n_layer)) * cfg.option("loops")

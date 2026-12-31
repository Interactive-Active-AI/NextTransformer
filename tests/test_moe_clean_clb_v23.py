"""Exercise the clean_clb_v23 residual, optimizer groups and both 240 TPP configurations."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from moe import optim, plugins, spec, train
from moe.model import build_model


@pytest.mark.parametrize("track_name", ["d768-240tpp", "d1024-240tpp"])
def test_admission_and_cost_evidence(track_name):
    cfg, calibration = spec.load_config(spec.config_path("clean_clb_v23", track_name))
    record = train.formal_checks(
        cfg,
        calibration,
        None,
        SimpleNamespace(smoke_steps=None),
        8,
        spec.track(track_name),
    )
    assert record["model_hash"] == cfg.fingerprint
    assert record["source"]["sha256"] == calibration["source_sha256"]
    assert abs(calibration["relative_gap"]) <= spec.PROTOCOL.preflight_tolerance


@pytest.mark.parametrize("dual", [0, 1])
def test_write_ports_readouts_and_optimizer_groups(dual):
    cfg = plugins.config_for("clean_clb_v23", "d768-240tpp", debug=True)
    cfg = replace(cfg, options=tuple(dict(cfg.options, dual_moe_write=dual).items()))
    gen = torch.Generator().manual_seed(42)
    model = build_model(cfg)
    for i, block in enumerate(model.blocks):
        assert block.attn_clb.write_ports == 1
        assert block.ffn_clb.write_ports == 1 + dual
        assert block.ffn_clb.roles_out == (1 if i == cfg.layers - 1 else 3)
        assert block.attn_clb.m_x == (1 if i == 0 else 4)
        assert block.ffn_clb.m_x == 4
        for sublayer in (block.attn_clb, block.ffn_clb):
            router = sublayer.router
            assert router.R_c_next.numel() == sublayer.roles_out * sublayer.groups * 4
            for param in (router.W_2, router.W_geo, router.p_0):
                assert torch.count_nonzero(param) == 0

    # Nonzero controllers exercise the encoder gradients on the first backward pass.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "_clb.router." in name:
                assert p.ndim == 1 and optim.group_of(name, p) == "adam"
                p.add_(0.02 * torch.randn(p.shape, generator=gen, dtype=p.dtype))
    tokens = torch.randint(1, cfg.vocab_size, (cfg.qb_group_rows, 16), generator=gen)
    loss = model(tokens, tokens.roll(-1, dims=1))
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        if "_clb.router." in name:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert torch.count_nonzero(model.blocks[0].ffn_clb.router.W_2.grad)


@pytest.mark.parametrize(
    "key,value",
    [
        ("streams", 2),
        ("dh", 7),
        ("rank_h", 0),
        ("dual_moe_write", 2),
        ("eps_neg", -1),
        ("full_stream_enc", 2),
        ("alpha_ctrl", 0),
    ],
)
def test_configuration_rejects_invalid_options(key, value):
    cfg = plugins.config_for("clean_clb_v23", "d768-240tpp", debug=True)
    options = {**dict(cfg.options), key: value}
    with pytest.raises(ValueError, match=key):
        plugins.module(cfg.method).check(replace(cfg, options=tuple(options.items())))

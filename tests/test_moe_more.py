"""Multi-channel Residual Enrichment (MoRE): zero-init equivalence, optimizer routing, and admitted configs."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from moe import compute, optim, plugins, spec, train
from moe.model import build_model


def test_more_matches_ihc_at_initialization_and_trains_group_offsets():
    torch.manual_seed(7)
    cfg_more = plugins.config_for("more", "d768-240tpp", debug=True)
    cfg_ihc = plugins.config_for("ihc", "d768-240tpp", debug=True)
    more_lm = build_model(cfg_more, "cpu").eval()
    ihc_lm = build_model(cfg_ihc, "cpu").eval()

    # Copy shared trunk + scalar StreamMapping parameters so only GroupCorrection differs.
    ihc_state = dict(ihc_lm.named_parameters())
    with torch.no_grad():
        for name, param in more_lm.named_parameters():
            if name in ihc_state:
                param.copy_(ihc_state[name])

    tokens = torch.randint(0, cfg_more.vocab_size, (cfg_more.qb_group_rows, 16))
    torch.testing.assert_close(more_lm(tokens), ihc_lm(tokens), rtol=1e-5, atol=1e-5)

    more_lm.train()
    loss = more_lm(tokens, tokens.roll(-1, dims=1))
    loss.backward()
    assert torch.isfinite(loss)
    corr = more_lm.blocks[0].attn_mapping.correction
    for p in (corr.v_read, corr.v_write, corr.bias_g):
        assert p.grad is not None and torch.isfinite(p.grad).all() and torch.count_nonzero(p.grad)
        # Group-centered readout guarantees zero sum of gradients across groups.
        assert abs(p.grad.double().sum().item()) < 1e-9


def test_more_routes_low_rank_encoder_to_adam_and_validates_options():
    cfg = plugins.config_for("more", "d768-240tpp", debug=True)
    lm = build_model(cfg, "cpu")
    groups = {name: optim.group_of(name, p) for name, p in lm.named_parameters() if ".correction." in name}
    assert groups and set(groups.values()) == {"adam"}

    plugin = plugins.module("more")
    for name, bad in (("groups", 5), ("rank", 0), ("u_init_std", -1.0), ("u_adam", 2)):
        opts = dict(cfg.options, **{name: bad})
        with pytest.raises(ValueError):
            plugin.check(replace(cfg, options=tuple(opts.items())))


@pytest.mark.parametrize("track_name,expected_groups", [
    ("d768-240tpp", 64),
    ("d1024-240tpp", 16),
])
def test_more_240tpp_configs_are_admitted(track_name, expected_groups):
    track = spec.track(track_name)
    config, calibration = spec.load_config(spec.config_path("more", track_name))
    assert config.option("groups") == expected_groups and config.option("rank") == 8
    record = train.formal_checks(config, calibration, None, SimpleNamespace(smoke_steps=None), 8, track)
    assert (record["model_hash"], record["track"], record["method"]) == (config.fingerprint, track_name, "more")
    assert calibration["source_sha256"] == record["source"]["sha256"]
    assert abs(calibration["relative_gap"]) <= spec.PROTOCOL.preflight_tolerance

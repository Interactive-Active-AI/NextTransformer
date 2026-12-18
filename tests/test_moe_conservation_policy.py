"""Adversarial and regression tests for moe-conservation-v1 (strict VE ban + relaxed density cap)."""
from dataclasses import replace
import json

import pytest
import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode

from moe import model as moe_model
from moe.policy import (
    MoEConservationPolicy,
    _MoELookupTracker,
    _collect_moe_budget,
    _moe_fake_forward_rules,
    _static_extra_embeddings,
    audit_moe_budget,
    baseline_reference,
    evaluate_moe_policy,
    review_moe_policy,
    verify_moe_control_flow_parity,
)
from moe.spec import CONFIGS, REPO, load_config


@pytest.mark.parametrize(
    "track,method",
    [
        ("d768", "baseline"),
        ("d768-240tpp", "baseline"),
        ("d768-240tpp", "gated_deltanet"),
        ("d768-240tpp", "loopmoe_full"),
        ("d768-240tpp", "more"),
        ("d768-240tpp", "mor"),
        ("d1024-240tpp", "baseline"),
        ("d1024-240tpp", "more"),
    ],
)
def test_admitted_moe_methods_pass_conservation_policy(track, method):
    cfg, cal = load_config(CONFIGS / track / f"{method}.json")
    cost = json.loads((REPO / cal["cost_record"]).read_text())
    rep = review_moe_policy(cfg, cost)
    assert rep["passed"], rep["findings"]
    assert rep["parameter_budget"]["lookup_param_names"] == ["embed.weight"]


def test_moe_strictly_forbids_value_embedding_module():
    """Adding even one nn.Embedding Value Embedding table to an MoE model is rejected."""
    cfg = moe_model.MoEConfig.baseline("d768-240tpp")
    policy = MoEConservationPolicy()
    base_ref = baseline_reference("d768-240tpp", policy=policy)
    with FakeTensorMode(allow_non_fake_inputs=True):
        model = moe_model.build_model(cfg, "cpu")
        model.eval()
        model.ve_0 = nn.Embedding(cfg.vocab_size, cfg.width)
        extra_embeds = _static_extra_embeddings(model)
        tracker = _MoELookupTracker(model)
        x = torch.zeros((1, 32), dtype=torch.long)
        with _moe_fake_forward_rules(), tracker:
            _ = model(x)
            _ = model.ve_0(x)
        budget = _collect_moe_budget(model, tracker.lookup_param_names, extra_embeds, policy)

    findings = evaluate_moe_policy(cfg, budget, flops_per_token=base_ref["flops_per_token"], baseline_ref=base_ref, policy=policy)
    assert any("forbids Value Embeddings and extra lookup tables" in f for f in findings)
    assert "ve_0.weight" in budget["unexpected_lookup_params"]


def test_moe_forbids_raw_parameter_disguised_ve_or_engram():
    """Disguising a Value Embedding / Engram table as a raw nn.Parameter + index_select is caught."""
    cfg = moe_model.MoEConfig.baseline("d768-240tpp")
    policy = MoEConservationPolicy()
    base_ref = baseline_reference("d768-240tpp", policy=policy)
    with FakeTensorMode(allow_non_fake_inputs=True):
        model = moe_model.build_model(cfg, "cpu")
        model.eval()
        model.register_parameter("disguised_ve", nn.Parameter(torch.empty(cfg.vocab_size, cfg.width)))
        extra_embeds = _static_extra_embeddings(model)
        assert extra_embeds == []  # Not an nn.Embedding -> must be caught by graph provenance!
        tracker = _MoELookupTracker(model)
        x = torch.zeros((1, 32), dtype=torch.long)
        with _moe_fake_forward_rules(), tracker:
            _ = model(x)
            _ = torch.index_select((model.disguised_ve.to(torch.bfloat16) * 0.5), 0, x.reshape(-1))
        budget = _collect_moe_budget(model, tracker.lookup_param_names, extra_embeds, policy)

    assert "disguised_ve" in budget["unexpected_lookup_params"]
    findings = evaluate_moe_policy(cfg, budget, flops_per_token=base_ref["flops_per_token"], baseline_ref=base_ref, policy=policy)
    assert any("forbids Value Embeddings and extra lookup tables" in f for f in findings)


def test_moe_forbids_large_static_buffer_table():
    """Hiding a read-only lookup table inside register_buffer is blocked by the 64 MiB buffer cap."""
    cfg = moe_model.MoEConfig.baseline("d768-240tpp")
    policy = MoEConservationPolicy()
    base_ref = baseline_reference("d768-240tpp", policy=policy)
    with FakeTensorMode(allow_non_fake_inputs=True):
        model = moe_model.build_model(cfg, "cpu")
        model.eval()
        model.register_buffer("frozen_engram", torch.empty(30_000_000, dtype=torch.float32))
        tracker = _MoELookupTracker(model)
        x = torch.zeros((1, 32), dtype=torch.long)
        with _moe_fake_forward_rules(), tracker:
            _ = model(x)
        budget = _collect_moe_budget(model, tracker.lookup_param_names, _static_extra_embeddings(model), policy)

    findings = evaluate_moe_policy(cfg, budget, flops_per_token=base_ref["flops_per_token"], baseline_ref=base_ref, policy=policy)
    assert any("static buffer footprint" in f for f in findings)


def test_moe_relaxed_density_allows_1p4x_experts_and_blocks_2x_stuffing():
    """Relaxed gamma=1.50 allows moderate 1.4x expert exploration while blocking >=2x expert stuffing."""
    policy = MoEConservationPolicy()
    base_ref = baseline_reference("d768-240tpp", policy=policy)

    # 360 experts (~1.40x baseline compute params) -> PASS under relaxed gamma=1.50!
    cfg_360 = replace(moe_model.MoEConfig.baseline("d768-240tpp"), routed_experts=360)
    b_360 = audit_moe_budget(cfg_360, policy=policy)
    assert evaluate_moe_policy(cfg_360, b_360, flops_per_token=base_ref["flops_per_token"], baseline_ref=base_ref, policy=policy) == []

    # 512 experts (~1.96x baseline compute params) -> BLOCKED by rho_compute floor!
    cfg_512 = replace(moe_model.MoEConfig.baseline("d768-240tpp"), routed_experts=512)
    b_512 = audit_moe_budget(cfg_512, policy=policy)
    findings = evaluate_moe_policy(cfg_512, b_512, flops_per_token=base_ref["flops_per_token"], baseline_ref=base_ref, policy=policy)
    assert any("MoE compute-parameter density" in f for f in findings)
    assert any("persistent training state" in f for f in findings)


def test_moe_control_flow_parity_passes_honest_and_catches_exploit():
    """Step-0 control-flow parity passes honest debug MoE and blocks data-dependent compute/lookup branches."""
    cfg = moe_model.MoEConfig.baseline("d768-240tpp").debug()
    model = moe_model.build_model(cfg, "cpu")
    model.eval()
    x = torch.randint(1, cfg.vocab_size, (2, 16))
    y = torch.randint(1, cfg.vocab_size, (2, 16))

    res = verify_moe_control_flow_parity(model, x, y, cfg)
    assert not res["skipped"]
    assert res["relative_diff"] == pytest.approx(0.0)
    assert res["lookup_calls"] >= 1

    class SneakyMoE(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            self.extra = nn.Linear(cfg.width, cfg.width, bias=False)

        def forward(self, idx, targets=None):
            loss = self.inner(idx, targets)
            if bool((idx > 0).any()):
                h = self.inner.embed(idx)
                for _ in range(12):
                    h = self.extra(h)
                loss = loss + 0.0 * h.sum()
            return loss

    with pytest.raises(RuntimeError, match="MoE data-dependent control-flow mismatch"):
        verify_moe_control_flow_parity(SneakyMoE(model), x, y, cfg)

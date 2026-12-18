"""Adversarial and regression tests for dense-conservation-v1 and 3D Roofline accounting."""
from dataclasses import replace
import json

import pytest
import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode

from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model
from nexttransformer.protocol.admission import review_cap_policy
from nexttransformer.protocol.policy import (
    LEGACY_PRE_CAP_METHODS,
    DenseCapPolicy,
    evaluate_cap_policy,
    policy_status,
)
from nexttransformer.protocol.roofline import (
    RooflineLedger,
    _collect_parameter_budget,
    audit_parameter_budget,
    audit_roofline,
    proof_matrix_flops_per_token,
    roofline_attention_rules,
    verify_control_flow_parity,
)
from nexttransformer.protocol.spec import config_path, load_config


def _proof_for(method):
    path = config_path(method)
    raw = json.loads(path.read_text())
    return json.loads((path.parent / raw["calibration"]["cost_record"]).read_text())


def test_legacy_pre_cap_entries_grandfathered_and_blocked_when_enforced():
    policy = DenseCapPolicy()
    for method in sorted(LEGACY_PRE_CAP_METHODS):
        cfg = load_config(config_path(method))
        proof = _proof_for(method)
        assert policy_status(method, policy=policy) == "legacy-pre-cap"
        # Default admission preserves frozen historical runs.
        assert review_cap_policy(cfg, proof, policy=policy, enforce_legacy=False) == []
        # Enforcing dense-conservation-v1 catches oversized lookup tables cleanly.
        findings = review_cap_policy(cfg, proof, policy=policy, enforce_legacy=True)
        assert any("lookup parameters" in f for f in findings)


@pytest.mark.parametrize("method", ["dense", "dense_full", "deltanet", "moba", "mhc", "butterfly_res", "hyperloop", "gqa"])
def test_representative_non_legacy_methods_pass_conservation_policy(method):
    cfg = load_config(config_path(method))
    proof = _proof_for(method)
    assert policy_status(method) == DenseCapPolicy().version
    assert review_cap_policy(cfg, proof) == []


def test_pure_dense_zero_attention_and_2x_hourglass_allowed_while_hidden_moe_blocked():
    """Relaxed conservation law (rho >= 3.0) admits zero-attention dense & 2x downsampling, blocks MoE/PEER."""
    policy = DenseCapPolicy()
    dense_flops = 4.6724e9

    # 1. Zero-attention pure-dense 28L model (~785M compute + 704.6M lookup = 1.49B total, rho = 5.95) -> PASS!
    zero_attn_dense = dict(
        total_params=785_000_000 + 704_643_072,
        lookup_params=704_643_072,
        compute_params=785_000_000,
        buffer_bytes=1_000_000,
        state_bytes=20 * 1024**3,
    )
    assert evaluate_cap_policy("pure_dense_28l", zero_attn_dense, policy, matrix_flops_per_token=dense_flops) == []

    # 2. 2x Hourglass / U-Net downsampling (~1.1B compute + 654.3M lookup = 1.75B total, rho = 4.25 >= 3.0) -> PASS!
    hourglass_2x = dict(
        total_params=1_100_000_000 + 654_311_424,
        lookup_params=654_311_424,
        compute_params=1_100_000_000,
        buffer_bytes=1_000_000,
        state_bytes=23 * 1024**3,
    )
    assert evaluate_cap_policy("hourglass_2x", hourglass_2x, policy, matrix_flops_per_token=dense_flops) == []

    # 3. Hidden 64-expert top-2 MoE / PEER disguised in Dense (no extra lookup, 5B compute, rho = 0.93 < 3.0) -> BLOCKED!
    hidden_moe = dict(
        total_params=5_000_000_000 + 654_311_424,
        lookup_params=654_311_424,
        compute_params=5_000_000_000,
        buffer_bytes=1_000_000,
        state_bytes=70 * 1024**3,
    )
    findings = evaluate_cap_policy("hidden_moe", hidden_moe, policy, matrix_flops_per_token=dense_flops)
    assert any("compute-parameter density" in f for f in findings)
    assert any("persistent training state" in f for f in findings)


def test_fair_engram_replacing_shell_ve_passes():
    """Replacing shell Value Embeddings with an equal-sized hashed table stays within budget."""
    cfg = load_config(config_path("dense_full"))
    proof = _proof_for("dense_full")
    mat_tok = proof_matrix_flops_per_token(proof)
    policy = DenseCapPolicy()
    with FakeTensorMode(allow_non_fake_inputs=True):
        model = build_model(cfg, "cpu")
        released = sum(p.numel() for p in model.value_embeds.parameters())
        model.value_embeds = nn.ModuleDict()
        rows = 262_144
        dim = released // rows  # 2304 -> 603,979,776 params (exact iso-capacity swap)
        engram_table = nn.Embedding(rows, dim)
        model.value_embeds["engram_0"] = engram_table

        ledger = RooflineLedger(model)
        x = torch.zeros((1, 64), dtype=torch.long)
        with roofline_attention_rules(model, ledger, "joint"), ledger:
            _ = model.transformer.wte(x)
            _ = engram_table(x % rows)
        budget = _collect_parameter_budget(model, ledger.lookup_param_names, policy)

    assert budget["lookup_params"] == cfg.vocab_size * cfg.width + rows * dim
    assert "value_embeds.engram_0.weight" in budget["lookup_param_names"]
    assert evaluate_cap_policy("fair_engram_swap", budget, policy, matrix_flops_per_token=mat_tok) == []


def test_raw_parameter_index_select_and_scaled_evasion_caught():
    """Raw nn.Parameter tables indexed after cast/scale/view cannot evade lookup tracing."""
    cfg = load_config(config_path("dense_full"))
    policy = DenseCapPolicy()
    with FakeTensorMode(allow_non_fake_inputs=True):
        model = build_model(cfg, "cpu")
        model.register_parameter("sneaky_index_a", nn.Parameter(torch.empty(131_072, 768)))
        model.register_parameter("sneaky_select_b", nn.Parameter(torch.empty(131_072, 768)))
        ledger = RooflineLedger(model)
        x = torch.zeros((1, 32), dtype=torch.long)
        with roofline_attention_rules(model, ledger, "joint"), ledger:
            model(x, x)
            _ = (model.sneaky_index_a.to(torch.bfloat16) * 0.1).view(131_072, 768)[x]
            _ = torch.index_select(model.sneaky_select_b.to(torch.bfloat16), 0, x.reshape(-1))
        budget = _collect_parameter_budget(model, ledger.lookup_param_names, policy)

    assert "sneaky_index_a" in budget["lookup_param_names"]
    assert "sneaky_select_b" in budget["lookup_param_names"]
    findings = evaluate_cap_policy("sneaky_raw_lookup", budget, policy, matrix_flops_per_token=4.67e9)
    assert any("lookup parameters" in f for f in findings)


def test_register_buffer_frozen_table_caught():
    """Smuggling a large read-only lookup table inside register_buffer fails the buffer cap."""
    cfg = load_config(config_path("dense_full"))
    policy = DenseCapPolicy()
    with FakeTensorMode(allow_non_fake_inputs=True):
        model = build_model(cfg, "cpu")
        model.register_buffer("frozen_hash_table", torch.empty(50_000_000, dtype=torch.float32))
        ledger = RooflineLedger(model)
        x = torch.zeros((1, 32), dtype=torch.long)
        with roofline_attention_rules(model, ledger, "joint"), ledger:
            model(x, x)
        budget = _collect_parameter_budget(model, ledger.lookup_param_names, policy)

    findings = evaluate_cap_policy("frozen_buffer_table", budget, policy, matrix_flops_per_token=4.67e9)
    assert any("static buffer footprint" in f for f in findings)


def test_deep_narrow_ve_farming_caught():
    """Going 32 layers with narrow FFN to farm 16 free shell VE tables fails the lookup cap."""
    base = load_config(config_path("dense_full"))
    farmed = replace(base, layers=32, mlp_width=4608)
    budget = audit_parameter_budget(farmed)
    assert budget["lookup_params"] == 17 * base.vocab_size * base.width
    findings = evaluate_cap_policy("deep_ve_farmer", budget, matrix_flops_per_token=4.67e9)
    assert any("lookup parameters" in f for f in findings)


def test_3d_roofline_invariants_and_density():
    """Verify roofline_eager >= roofline_fused >= flops and rho_compute >= 6.0 on dense & deltanet."""
    for method in ("dense_full", "deltanet"):
        report = audit_roofline(load_config(config_path(method)))
        rf = report["roofline"]
        assert report["policy_passed"] is True
        assert report["compute_density"] >= 5.99
        assert rf["roofline_eager_flops_per_token"] >= rf["roofline_fused_flops_per_token"] >= rf["flops_per_token"]
        assert rf["capacity_multiplier"] == pytest.approx(1.0)
        assert rf["effective_3d_roofline_flops_per_token"] == pytest.approx(rf["roofline_fused_flops_per_token"])


def test_control_flow_parity_passes_normal_and_catches_data_dependent_exploit():
    """Real-vs-zero parity passes honest models and blocks data-dependent compute/lookup branches."""
    cfg = debug_config("dense")
    model = build_model(cfg, "cpu")
    x = torch.randint(1, cfg.vocab_size, (2, cfg.sequence_len))
    y = torch.randint(1, cfg.vocab_size, (2, cfg.sequence_len))

    rng_before = torch.get_rng_state()
    result = verify_control_flow_parity(model, x, y, cfg)
    assert not result["skipped"]
    assert result["relative_diff"] == pytest.approx(0.0)
    assert torch.equal(torch.get_rng_state(), rng_before)

    class DataDependentComputeExploit(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            self.extra = nn.Linear(cfg.width, cfg.width, bias=False)

        def forward(self, idx, targets=None):
            loss = self.inner(idx, targets)
            if bool((idx > 0).any()):
                h = self.inner.transformer.wte(idx).to(self.extra.weight.dtype)
                for _ in range(8):
                    h = self.extra(h)
                loss = loss + 0.0 * h.sum()
            return loss

    with pytest.raises(RuntimeError, match="data-dependent control-flow mismatch"):
        verify_control_flow_parity(DataDependentComputeExploit(model), x, y, cfg)

    class DataDependentLookupExploit(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            self.hidden_table = nn.Embedding(cfg.vocab_size, cfg.width)

        def forward(self, idx, targets=None):
            loss = self.inner(idx, targets)
            if bool((idx > 0).any()):
                loss = loss + 0.0 * self.hidden_table(idx).sum()
            return loss

    with pytest.raises(RuntimeError, match="data-dependent lookup count mismatch"):
        verify_control_flow_parity(DataDependentLookupExploit(model), x, y, cfg)

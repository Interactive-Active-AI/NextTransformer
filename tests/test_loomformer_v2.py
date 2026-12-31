from dataclasses import replace
import pytest
import torch
import torch.nn.functional as F

import nanochat.flash_attention as nano_fa
import nexttransformer.methods.loomformer_v2 as loom_mod
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model
from nexttransformer.models.plugins import check_shell
from nexttransformer.protocol.compute import audit_graph
from nexttransformer.protocol.roofline import verify_control_flow_parity
from nexttransformer.training.optimizer import parameter_groups


def _make_cfg(**overrides):
    base = debug_config("loomformer_v2")
    opts = dict(base.options)
    if "options" in overrides:
        opts.update(overrides.pop("options"))
    return replace(base, options=opts, **overrides)


def test_loomformer_v2_shell_and_optimizer_groups():
    cfg = debug_config("loomformer_v2")
    model = build_model(cfg, "cpu")
    check_shell(model)

    groups = parameter_groups(model)
    adam_names = {n for g in groups if g["kind"] == "adamw" for n in g["parameter_names"]}
    muon_names = {n for g in groups if g["kind"] == "muon" for n in g["parameter_names"]}

    # Gates, static read keys, and scalar scales must be in AdamW, never Muon.
    for key in ("W_read_gates", "ffn_W_wg", "W_wg", "q_bar_all", "c_qk", "c_vo"):
        assert any(key in n for n in adam_names), f"expected {key} in AdamW group"
        assert not any(key in n for n in muon_names), f"{key} must not be routed to Muon"

    # Large 2D projections must be in Muon.
    for key in (
        "c_q.weight",
        "c_k.weight",
        "c_v.weight",
        "c_proj.weight",
        "W_r2_q.weight",
        "W_r2_k.weight",
        "W_r2_v.weight",
        "W_r2_o.weight",
        "ffn_m.c_fc.weight",
    ):
        assert any(key in n for n in muon_names), f"expected {key} in Muon group"


@pytest.mark.parametrize("perslot_mnorm,use_ve", [(True, True), (False, True), (True, False)])
def test_loomformer_v2_forward_backward_and_causality(monkeypatch, perslot_mnorm, use_ve):
    monkeypatch.setattr(nano_fa, "USE_FA3", False)
    cfg = _make_cfg(options={"perslot_mnorm": perslot_mnorm, "use_ve": use_ve})
    torch.manual_seed(7)
    model = build_model(cfg, "cpu")
    model.train()
    model.set_training_stage(0)

    x = torch.randint(cfg.vocab_size, (2, cfg.sequence_len))
    y = torch.randint(cfg.vocab_size, (2, cfg.sequence_len))
    loss = model(x, y)
    assert torch.isfinite(loss)
    loss.backward()

    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"missing grad for {name}"
            assert torch.isfinite(p.grad).all(), f"non-finite grad for {name}"

    model.eval()
    with torch.no_grad():
        changed = x.clone()
        changed[:, 6:] = (changed[:, 6:] + 5) % cfg.vocab_size
        torch.testing.assert_close(model(x)[:, :6], model(changed)[:, :6], atol=2e-6, rtol=2e-6)


def test_loomformer_v2_audit_graph_and_control_flow(monkeypatch):
    monkeypatch.setattr(nano_fa, "USE_FA3", False)
    cfg = debug_config("loomformer_v2")
    rep = audit_graph(cfg, sequence_len=cfg.sequence_len, batch=2)
    assert not rep["unknown"], f"uncovered floating ops: {rep['unknown']}"

    model = build_model(cfg, "cpu")
    x = torch.randint(cfg.vocab_size, (2, cfg.sequence_len))
    y = torch.randint(cfg.vocab_size, (2, cfg.sequence_len))
    cf = verify_control_flow_parity(model, x, y, cfg)
    assert cf["relative_diff"] == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity")
@pytest.mark.parametrize("d_k,perslot_mnorm,use_ve", [(48, True, True), (32, True, True), (48, False, False)])
def test_loomformer_v2_cuda_triton_parity(d_k, perslot_mnorm, use_ve):
    cfg = _make_cfg(
        layers=3,
        width=256,
        heads=2,
        mlp_width=512,
        sequence_len=128,
        options={
            "d_k": d_k,
            "d_r": 64,
            "rope_dim": 32,
            "rope_overwrite": True,
            "ffn_m_width": 256,
            "perslot_mnorm": perslot_mnorm,
            "use_ve": use_ve,
        },
    )
    torch.manual_seed(123)
    m_ref = build_model(cfg, "cuda")
    m_tri = build_model(cfg, "cuda")
    m_tri.load_state_dict(m_ref.state_dict())

    x = torch.randint(cfg.vocab_size, (2, cfg.sequence_len), device="cuda")
    y = torch.randint(cfg.vocab_size, (2, cfg.sequence_len), device="cuda")

    orig_can = loom_mod.can_use_loom_triton
    try:
        loom_mod.can_use_loom_triton = lambda *args, **kwargs: False
        logits_ref = m_ref(x)
        loss_ref = F.cross_entropy(logits_ref.view(-1, logits_ref.size(-1)), y.view(-1))
        loss_ref.backward()

        loom_mod.can_use_loom_triton = orig_can
        assert orig_can(torch.empty(1, device="cuda", dtype=torch.bfloat16), cfg.head_dim, d_k)
        logits_tri = m_tri(x)
        loss_tri = F.cross_entropy(logits_tri.view(-1, logits_tri.size(-1)), y.view(-1))
        loss_tri.backward()
    finally:
        loom_mod.can_use_loom_triton = orig_can

    with torch.no_grad():
        max_diff = (logits_ref - logits_tri).abs().max().item()
        p_ref = F.log_softmax(logits_ref.float(), dim=-1)
        p_tri = F.log_softmax(logits_tri.float(), dim=-1)
        kl = F.kl_div(p_tri, p_ref.exp(), reduction="batchmean").item()
        assert max_diff < 5e-3, f"logit diff too high: {max_diff}"
        assert abs(kl) < 1e-3, f"KL too high: {kl}"

        for (name, pr), (_, pt) in zip(m_ref.named_parameters(), m_tri.named_parameters()):
            if not pr.requires_grad:
                continue
            assert pt.grad is not None and torch.isfinite(pt.grad).all(), f"bad grad {name}"
            gr = pr.grad.float().reshape(-1)
            gt = pt.grad.float().reshape(-1)
            if gr.norm() > 1e-4:
                cos = F.cosine_similarity(gr.unsqueeze(0), gt.unsqueeze(0)).item()
                assert cos > 0.99, f"grad cosine mismatch on {name}: {cos}"
            else:
                assert (gr - gt).abs().max().item() < 5e-4, f"small grad mismatch on {name}"


def test_loomformer_v2_long_context_inference_view(monkeypatch):
    """Regression test for uncropped CORE-22 evaluation (lengths 2048, 2049, 5835) via inference_view."""
    from nexttransformer.evaluation.core import inference_view

    monkeypatch.setattr(nano_fa, "USE_FA3", False)
    cfg = _make_cfg(
        layers=2,
        width=64,
        heads=2,
        mlp_width=128,
        sequence_len=2048,
        vocab_size=256,
        window_pattern="L",
        options={
            "d_k": 8,
            "d_r": 16,
            "rope_dim": 8,
            "rope_overwrite": True,
            "ffn_m_width": 64,
            "last_ffn_x_width": 192,
            "perslot_mnorm": True,
            "use_ve": True,
        },
    )
    torch.manual_seed(7)
    model = build_model(cfg, "cpu").eval()
    assert model._loom_cos.shape[0] == cfg.sequence_len * 10
    assert model._loom_sin.shape[0] == cfg.sequence_len * 10

    view = inference_view(model, None)
    with torch.no_grad():
        for length in (2048, 2049, 5835):
            x = torch.randint(cfg.vocab_size, (1, length))
            logits = view(x)
            assert logits.shape == (1, length, cfg.vocab_size)
            assert torch.isfinite(logits).all()

        # Verify dynamic RoPE fallback when input length exceeds cached table size.
        x_over = torch.randint(cfg.vocab_size, (1, 2049))
        ref_logits = view(x_over)
        view._loom_cos = view._loom_cos[:2048]
        view._loom_sin = view._loom_sin[:2048]
        fallback_logits = view(x_over)
        torch.testing.assert_close(fallback_logits, ref_logits, atol=1e-5, rtol=1e-5)

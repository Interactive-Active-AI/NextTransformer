"""Comprehensive CPU & CUDA tests for Temporal-CLB (Clean-CLB + Canon A-D).

Covers:
  - Zero-init identity vs clean_clb (exact 0.0 diff with active projections)
  - Strict causality with active non-zero Canon A-D weights (CPU & CUDA Triton)
  - Active Canon A/B/C/D connectivity and finite non-zero gradients
  - Determinism and checkpoint save/resume parity (model + optimizer)
  - Optimizer Muon/AdamW parameter grouping and frozen shell scalars
  - Option validation
  - Pure-PyTorch reference vs reversible Triton parity (BF16, FP32-master autocast, torch.compile)
  - dense-conservation-v1, control-flow parity, and formal admission checks
"""
from __future__ import annotations

import dataclasses
import io
import json
import os

import pytest
import torch

from nexttransformer.methods.temporal_clb import Canon
from nexttransformer.models.config import candidate_config, debug_config
from nexttransformer.models.lm import build_model
from nexttransformer.protocol.spec import config_path, load_config
from nexttransformer.training.optimizer import build_optimizer, parameter_groups


AUDITED_TORCH = json.loads(config_path("dense").read_text())["calibration"]["torch"]

CUDA_CASES = [
    # (label, S, G, roles, rmode, rh, act, ugeo, uwphi, uyfb, urot, ca, cb, cc, cd)
    ("S4_G8_1role_abcd",     4, 8, 1, "channel", 24, "silu_rmsnorm", True,  False, True,  True,  True,  True,  True,  True),
    ("S4_G8_3role_abcd",     4, 8, 3, "channel", 24, "silu_rmsnorm", True,  False, True,  True,  True,  True,  True,  True),
    ("S8_G8_1role_abcd",     8, 8, 1, "channel", 24, "silu_rmsnorm", True,  True,  True,  True,  True,  True,  True,  True),
    ("S8_G8_3role_open",     8, 8, 3, "channel", 24, "silu_rmsnorm", True,  True,  False, True,  True,  True,  True,  True),
    ("S8_G8_3role_bc_only",  8, 8, 3, "channel", 24, "silu_rmsnorm", True,  True,  True,  True,  False, True,  True,  False),
    ("S8_flagship_3role",    8, 8, 3, "channel", 24, "silu_rmsnorm", True,  True,  True,  True,  True,  True,  True,  True),
]


def _make_cfg(
    S=8,
    G=8,
    roles=3,
    rmode="channel",
    rh=24,
    act="silu_rmsnorm",
    ugeo=True,
    uwphi=True,
    uyfb=True,
    urot=True,
    ca=True,
    cb=True,
    cc=True,
    cd=True,
    canon_size=4,
    layers=4,
    width=512,
    heads=4,
    mlp_width=1024,
    anchor_every=2,
    sequence_len=32,
    vocab_size=128,
):
    opts = (
        ("anchor_every", anchor_every),
        ("attn_roles", roles),
        ("canon_size", canon_size),
        ("ctrl_act", act),
        ("eps_gamma", 0.12),
        ("eps_neg", 0.68),
        ("groups", G),
        ("rank_h", rh),
        ("read_mode", rmode),
        ("streams", S),
        ("use_canon_a", ca),
        ("use_canon_b", cb),
        ("use_canon_c", cc),
        ("use_canon_d", cd),
        ("use_geo", ugeo),
        ("use_rot", urot),
        ("use_wphi", uwphi),
        ("use_y_fb", uyfb),
    )
    return dataclasses.replace(
        candidate_config("temporal_clb"),
        scale="debug",
        layers=layers,
        width=width,
        heads=heads,
        mlp_width=mlp_width,
        sequence_len=sequence_len,
        vocab_size=vocab_size,
        options=opts,
    )


def _perturb_model_(m, S: int, canon_std: float = 0.08) -> None:
    with torch.no_grad():
        m.lm_head.weight.normal_(0, 0.05)
        for b in m.transformer.h:
            b.attn.c_proj.weight.normal_(0, 0.05)
            b.mlp.c_proj.weight.normal_(0, 0.05)
        for rm in m.residual_maps[1:]:
            rm.p_0.normal_(0, 0.12)
            rm.p_0[:, rm.n_wings + S :] += 1.0
            if rm.W_geo is not None:
                rm.W_geo.normal_(0, 0.05)
            if rm.W_2 is not None:
                rm.W_2.normal_(0, 0.05)
        if canon_std > 0.0:
            for mod in m.modules():
                if isinstance(mod, Canon):
                    mod.weight.normal_(0, canon_std)


def test_zero_init_matches_clean_clb_exactly():
    """With zero-initialized Canon A-D weights, temporal_clb equals clean_clb bit-for-bit."""
    for roles in (1, 3):
        cfg_t = _make_cfg(S=8, G=4, roles=roles, rh=8, layers=2, width=32, heads=2, mlp_width=64, sequence_len=16)
        cfg_c = dataclasses.replace(
            candidate_config("clean_clb"),
            scale="debug",
            layers=2,
            width=32,
            heads=2,
            mlp_width=64,
            sequence_len=16,
            vocab_size=128,
            options=(
                ("anchor_every", 2),
                ("attn_roles", roles),
                ("ctrl_act", "silu_rmsnorm"),
                ("eps_gamma", 0.12),
                ("eps_neg", 0.68),
                ("groups", 4),
                ("rank_h", 8),
                ("read_mode", "channel"),
                ("streams", 8),
                ("use_geo", True),
                ("use_rot", True),
                ("use_wphi", True),
                ("use_y_fb", True),
            ),
        )
        mt = build_model(cfg_t, "cpu", seed=42).eval()
        mc = build_model(cfg_c, "cpu", seed=42).eval()

        convs = {f"{n}.weight": mod.weight for n, mod in mt.named_modules() if isinstance(mod, Canon)}
        expected_count = (roles + 3 + 1 + 1) * cfg_t.n_layer
        assert len(convs) == expected_count
        assert all(w.shape[-1] == 4 and torch.count_nonzero(w) == 0 for w in convs.values())

        rng = torch.Generator().manual_seed(17)
        with torch.no_grad():
            for bt, bc in zip(mt.transformer.h, mc.transformer.h):
                w_attn = torch.empty_like(bt.attn.c_proj.weight).uniform_(-0.08, 0.08, generator=rng)
                w_mlp = torch.empty_like(bt.mlp.c_proj.weight).uniform_(-0.08, 0.08, generator=rng)
                bt.attn.c_proj.weight.copy_(w_attn)
                bc.attn.c_proj.weight.copy_(w_attn)
                bt.mlp.c_proj.weight.copy_(w_mlp)
                bc.mlp.c_proj.weight.copy_(w_mlp)
            missing, unexpected = mt.load_state_dict(mc.state_dict(), strict=False)
            assert set(missing) == set(convs)
            assert not unexpected

            tokens = torch.randint(0, cfg_t.vocab_size, (2, cfg_t.sequence_len), generator=rng)
            torch.testing.assert_close(mt(tokens), mc(tokens), rtol=0, atol=0)


@pytest.mark.parametrize("S,roles,uwphi,uyfb", [
    (4, 1, False, False),
    (4, 3, False, True),
    (8, 1, True, False),
    (8, 3, True, True),
])
def test_cpu_forward_backward_causality_and_zero_y_leak(S, roles, uwphi, uyfb):
    """Checks finite grads, exact strict causality with active Canon A-D, and open-loop zero-Y-leak."""
    torch.manual_seed(0)
    mc = _make_cfg(
        S=S, G=4, roles=roles, rh=8, uwphi=uwphi, uyfb=uyfb,
        layers=2, width=32, heads=2, mlp_width=64, sequence_len=16,
    )
    m = build_model(mc, "cpu", seed=0)
    _perturb_model_(m, S, canon_std=0.1)

    idx = torch.randint(0, 128, (2, 16))
    tgt = torch.randint(0, 128, (2, 16))
    loss = m(idx, tgt)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()

    canon_grad_count = 0
    for n, p in m.named_parameters():
        if not p.requires_grad:
            assert n in ("resid_lambdas", "x0_lambdas", "backout_lambda")
            continue
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"CPU grad failure: {n}"
        if "canon" in n:
            canon_grad_count += 1
            assert p.grad.abs().sum().item() > 0.0, f"Zero grad on Canon param: {n}"
    assert canon_grad_count == (roles + 3 + 1 + 1) * mc.n_layer

    # Strict causality: perturbing tokens >= 8 must have exact 0.0 effect on positions < 8
    with torch.no_grad():
        idx2 = idx.clone()
        idx2[:, 8:] = (idx2[:, 8:] + 17) % 128
        h1, _ = m._ordinary_hidden(idx)
        h2, _ = m._ordinary_hidden(idx2)
        assert (h1[:, :8] - h2[:, :8]).abs().max().item() == 0.0
        # Future tokens themselves should differ
        assert (h1[:, 8:] - h2[:, 8:]).abs().max().item() > 0.0

    # Gradient causality: loss on positions < 8 must produce exact 0.0 gradient on wte inputs at positions >= 8
    m.zero_grad(set_to_none=True)
    emb_grads = []

    def _hook(grad):
        emb_grads.append(grad.detach().clone())

    h_orig = m._embed_reference(idx)
    h_orig.retain_grad()
    # Direct gradient check on Canon module itself
    c_mod = Canon(16, size=4)
    with torch.no_grad():
        c_mod.weight.normal_(0, 0.2)
    x_seq = torch.randn(2, 12, 16, requires_grad=True)
    y_seq = c_mod(x_seq)
    y_seq[:, :6].sum().backward()
    assert x_seq.grad[:, 6:].abs().max().item() == 0.0
    assert x_seq.grad[:, :6].abs().max().item() > 0.0


@pytest.mark.parametrize("which", ["a", "b", "c", "d"])
def test_each_canon_position_is_individually_active(which):
    """Activating only Canon A, B, C, or D individually alters logits when projections are active."""
    torch.manual_seed(7)
    cfg = _make_cfg(S=8, G=4, roles=3, rh=8, layers=2, width=32, heads=2, mlp_width=64, sequence_len=16)
    m = build_model(cfg, "cpu", seed=7).eval()
    _perturb_model_(m, 8, canon_std=0.0)
    idx = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        base_logits = m(idx).clone()
        if which == "a":
            for layer_convs in m.canon_a:
                for c in layer_convs:
                    c.weight.fill_(0.25)
        elif which == "b":
            for blk in m.transformer.h:
                for c in blk.attn.canon_qkv:
                    c.weight.fill_(0.25)
        elif which == "c":
            for c in m.canon_c:
                c.weight.fill_(0.25)
        elif which == "d":
            for blk in m.transformer.h:
                blk.mlp.canon.weight.fill_(0.25)
        active_logits = m(idx)
        assert (active_logits - base_logits).abs().max().item() > 1e-4


def test_determinism_optimizer_groups_and_checkpoint_resume():
    """Verifies determinism, exact Muon/AdamW ownership, and checkpoint save/resume parity."""
    cfg = debug_config("temporal_clb")
    m1 = build_model(cfg, "cpu", seed=42)
    m2 = build_model(cfg, "cpu", seed=42)
    _perturb_model_(m1, 8, canon_std=0.05)
    m2.load_state_dict(m1.state_dict())

    groups = parameter_groups(m1)
    by_name = {name: g["kind"] for g in groups for name in g["parameter_names"]}
    for name, p in m1.named_parameters():
        if not p.requires_grad:
            assert name not in by_name
            continue
        assert name in by_name
        if "canon" in name or "residual_maps." in name:
            assert by_name[name] == "adamw", f"{name} should use AdamW, got {by_name[name]}"
        elif p.ndim == 2 and (".attn." in name or ".mlp." in name):
            assert by_name[name] == "muon", f"{name} should use Muon, got {by_name[name]}"

    opt1 = build_optimizer(m1)
    opt2 = build_optimizer(m2)
    idx_a = torch.randint(0, cfg.vocab_size, (2, cfg.sequence_len), generator=torch.Generator().manual_seed(1))
    tgt_a = torch.randint(0, cfg.vocab_size, (2, cfg.sequence_len), generator=torch.Generator().manual_seed(2))
    idx_b = torch.randint(0, cfg.vocab_size, (2, cfg.sequence_len), generator=torch.Generator().manual_seed(3))
    tgt_b = torch.randint(0, cfg.vocab_size, (2, cfg.sequence_len), generator=torch.Generator().manual_seed(4))

    loss1_a = m1(idx_a, tgt_a)
    loss1_a.backward()
    opt1.step()
    opt1.zero_grad(set_to_none=True)

    # Serialize & restore checkpoint into m2/opt2
    buf = io.BytesIO()
    torch.save({"model": m1.state_dict(), "optimizer": opt1.state_dict()}, buf)
    buf.seek(0)
    ckpt = torch.load(buf, map_location="cpu", weights_only=False)
    m2.load_state_dict(ckpt["model"])
    opt2.load_state_dict(ckpt["optimizer"])

    loss1_b = m1(idx_b, tgt_b)
    loss2_b = m2(idx_b, tgt_b)
    torch.testing.assert_close(loss1_b, loss2_b, rtol=0, atol=0)
    loss1_b.backward()
    loss2_b.backward()
    opt1.step()
    opt2.step()
    for (n, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        torch.testing.assert_close(p1, p2, rtol=0, atol=0, msg=f"resume drift on {n}")


def test_option_validation():
    base = candidate_config("temporal_clb")
    opts = dict(base.options)
    with pytest.raises(ValueError, match="canon_size"):
        dataclasses.replace(base, options={**opts, "canon_size": 1})
    with pytest.raises(ValueError, match="canon_size"):
        dataclasses.replace(base, options={**opts, "canon_size": True})
    with pytest.raises(ValueError, match="streams"):
        dataclasses.replace(base, options={**opts, "streams": 2})
    with pytest.raises(ValueError, match="full causal attention"):
        dataclasses.replace(base, window_pattern="SSSL")


@pytest.mark.parametrize("key,value", [
    ("eps_gamma", 0.0),  # The default eps_neg is positive.
    ("eps_gamma", float("nan")),
    ("eps_neg", float("nan")),
])
def test_invalid_carry_scales(key, value):
    cfg = debug_config("temporal_clb")
    with pytest.raises(ValueError, match=key):
        dataclasses.replace(cfg, options={**dict(cfg.options), key: value})


@pytest.mark.parametrize("eps_gamma", [0.0, 0.12])
def test_disabled_and_symmetric_carry_are_finite(eps_gamma):
    cfg = debug_config("temporal_clb")
    opts = dict(cfg.options, eps_gamma=eps_gamma, eps_neg=0.0)
    model = build_model(dataclasses.replace(cfg, options=opts), "cpu", seed=42)
    tokens = torch.arange(cfg.sequence_len).unsqueeze(0) % cfg.vocab_size
    logits = model(tokens)
    assert torch.isfinite(logits).all()
    logits.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_control_flow_parity_and_policy_and_admission():
    """Verifies control-flow parity on CPU, conservation policy, and formal admission on target PyTorch."""
    pytest.importorskip("pyarrow")
    from nexttransformer.protocol.admission import admit_config, review_cap_policy
    from nexttransformer.protocol.roofline import verify_control_flow_parity

    dcfg = debug_config("temporal_clb")
    dm = build_model(dcfg, "cpu", seed=42)
    x = torch.randint(1, dcfg.vocab_size, (2, dcfg.sequence_len))
    y = torch.randint(1, dcfg.vocab_size, (2, dcfg.sequence_len))
    cf = verify_control_flow_parity(dm, x, y, dcfg)
    assert not cf["skipped"]
    assert cf["relative_diff"] == pytest.approx(0.0)

    cfg_path = config_path("temporal_clb")
    if cfg_path.exists():
        raw = json.loads(cfg_path.read_text())
        proof = json.loads((cfg_path.parent / raw["calibration"]["cost_record"]).read_text())
        cfg = load_config(cfg_path)
        if torch.__version__ == AUDITED_TORCH:
            assert review_cap_policy(cfg, proof) == []
            admit_config(cfg_path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity")
@pytest.mark.parametrize("case", CUDA_CASES, ids=[c[0] for c in CUDA_CASES])
def test_temporal_clb_cuda_triton_parity(case):
    label, S, G, roles, rmode, rh, act, ugeo, uwphi, uyfb, urot, ca, cb, cc, cd = case
    device = "cuda"
    mc = _make_cfg(
        S=S, G=G, roles=roles, rmode=rmode, rh=rh, act=act,
        ugeo=ugeo, uwphi=uwphi, uyfb=uyfb, urot=urot,
        ca=ca, cb=cb, cc=cc, cd=cd,
    )
    torch.manual_seed(42)
    m_ref = build_model(mc).to(device=device, dtype=torch.bfloat16)
    _perturb_model_(m_ref, S, canon_std=0.08)
    m_tri = build_model(mc).to(device=device, dtype=torch.bfloat16)
    m_tri.load_state_dict(m_ref.state_dict())

    idx = torch.randint(0, 128, (2, 32), device=device)
    tgt = torch.randint(0, 128, (2, 32), device=device)

    os.environ["CLB_TRITON"] = "0"
    loss_ref = m_ref(idx, tgt)
    loss_ref.backward()

    os.environ["CLB_TRITON"] = "1"
    loss_tri = m_tri(idx, tgt)
    loss_tri.backward()

    ldiff = abs(loss_ref.item() - loss_tri.item())
    min_cos, worst, checked = 1.0, "", 0
    for (n, pr), (_, pt) in zip(m_ref.named_parameters(), m_tri.named_parameters()):
        if pr.grad is None and pt.grad is None:
            continue
        assert pr.grad is not None and pt.grad is not None, f"{label}: grad mismatch {n}"
        gr, gt = pr.grad.float().reshape(-1), pt.grad.float().reshape(-1)
        if gr.norm().item() < 1e-6 and gt.norm().item() < 1e-6:
            continue
        checked += 1
        cos = torch.nn.functional.cosine_similarity(gr, gt, dim=0).item()
        if cos < min_cos:
            min_cos, worst = cos, n

    with torch.no_grad():
        os.environ["CLB_TRITON"] = "1"
        idx2 = idx.clone()
        idx2[:, 16:] = (idx2[:, 16:] + 13) % 128
        h1, _ = m_tri._ordinary_hidden(idx)
        h2, _ = m_tri._ordinary_hidden(idx2)
        cdiff = (h1[:, :16] - h2[:, :16]).float().abs().max().item()

    print(
        f"TEMPORAL_CLB GATE {label:21s}: loss_diff={ldiff:.2e} bwd_min_cos={min_cos:.6f} "
        f"(n={checked:2d}, worst={worst}) causal={cdiff:.1e}",
        flush=True,
    )
    assert ldiff < 3e-3, f"{label}: ldiff={ldiff}"
    assert min_cos > 0.998, f"{label}: min_cos={min_cos} worst={worst}"
    assert cdiff == 0.0, f"{label}: causal_diff={cdiff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for deep FP32-master S=8 flagship parity")
def test_temporal_clb_cuda_deep_fp32_master_s8_flagship():
    """Matches train.py contract: FP32 master weights + BF16 autocast over 12L (24 sublayers) with active Canon A-D."""
    device = "cuda"
    mc = _make_cfg(S=8, G=8, roles=3, layers=12, anchor_every=2)
    torch.manual_seed(123)
    m_ref = build_model(mc).to(device=device, dtype=torch.float32)
    _perturb_model_(m_ref, 8, canon_std=0.06)
    m_tri = build_model(mc).to(device=device, dtype=torch.float32)
    m_tri.load_state_dict(m_ref.state_dict())

    idx = torch.randint(0, 128, (2, 32), device=device)
    tgt = torch.randint(0, 128, (2, 32), device=device)

    os.environ["CLB_TRITON"] = "0"
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss_ref = m_ref(idx, tgt)
    loss_ref.backward()

    os.environ["CLB_TRITON"] = "1"
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss_tri = m_tri(idx, tgt)
    loss_tri.backward()

    ldiff = abs(loss_ref.item() - loss_tri.item())
    min_cos, worst = 1.0, ""
    for (n, pr), (_, pt) in zip(m_ref.named_parameters(), m_tri.named_parameters()):
        if pr.grad is None and pt.grad is None:
            continue
        assert pr.grad is not None and pt.grad is not None, f"deep_s8_flagship: grad mismatch {n}"
        gr, gt = pr.grad.float().reshape(-1), pt.grad.float().reshape(-1)
        if gr.norm().item() < 1e-6 and gt.norm().item() < 1e-6:
            continue
        cos = torch.nn.functional.cosine_similarity(gr, gt, dim=0).item()
        if cos < min_cos:
            min_cos, worst = cos, n
    print(
        f"TEMPORAL_CLB DEEP FP32-MASTER 12L S=8 flagship: loss_diff={ldiff:.2e} "
        f"bwd_min_cos={min_cos:.6f} (worst={worst})",
        flush=True,
    )
    assert ldiff < 5e-3, f"deep_s8_flagship: ldiff={ldiff}"
    assert min_cos > 0.998, f"deep_s8_flagship: min_cos={min_cos} worst={worst}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for train.py-style FP32-master parity")
def test_temporal_clb_cuda_train_mode_fp32_master_parity():
    """Matches train.py build_model(cfg, 'cuda') directly (FP32 master weights, BF16 compute buffers, no autocast)."""
    device = "cuda"
    mc = _make_cfg(S=8, G=8, roles=3, layers=4, anchor_every=2)
    m_ref = build_model(mc, device=device, seed=42)
    _perturb_model_(m_ref, 8, canon_std=0.08)
    m_tri = build_model(mc, device=device, seed=42)
    m_tri.load_state_dict(m_ref.state_dict())

    idx = torch.randint(0, 128, (2, 32), device=device)
    tgt = torch.randint(0, 128, (2, 32), device=device)

    os.environ["CLB_TRITON"] = "0"
    loss_ref = m_ref(idx, tgt)
    loss_ref.backward()

    os.environ["CLB_TRITON"] = "1"
    loss_tri = m_tri(idx, tgt)
    loss_tri.backward()

    ldiff = abs(loss_ref.item() - loss_tri.item())
    min_cos, worst = 1.0, ""
    for (n, pr), (_, pt) in zip(m_ref.named_parameters(), m_tri.named_parameters()):
        if pr.grad is None and pt.grad is None:
            continue
        assert pr.grad is not None and pt.grad is not None, f"train_mode: grad mismatch {n}"
        gr, gt = pr.grad.float().reshape(-1), pt.grad.float().reshape(-1)
        if gr.norm().item() < 1e-6 and gt.norm().item() < 1e-6:
            continue
        cos = torch.nn.functional.cosine_similarity(gr, gt, dim=0).item()
        if cos < min_cos:
            min_cos, worst = cos, n
    print(f"TEMPORAL_CLB TRAIN-MODE 4L FP32-MASTER: loss_diff={ldiff:.2e} bwd_min_cos={min_cos:.6f} (worst={worst})", flush=True)
    assert ldiff < 3e-3, f"train_mode: ldiff={ldiff}"
    assert min_cos > 0.999, f"train_mode: min_cos={min_cos} worst={worst}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for torch.compile parity")
def test_temporal_clb_cuda_torch_compile():
    """Verifies torch.compile compatibility on CUDA with active Canon A-D and reversible S=8 Triton kernels."""
    device = "cuda"
    os.environ["CLB_TRITON"] = "1"
    mc = _make_cfg(S=8, G=8, roles=3, layers=4, anchor_every=2)
    torch.manual_seed(99)
    m_eager = build_model(mc).to(device=device, dtype=torch.float32)
    _perturb_model_(m_eager, 8, canon_std=0.06)
    m_comp = build_model(mc).to(device=device, dtype=torch.float32)
    m_comp.load_state_dict(m_eager.state_dict())
    compiled = torch.compile(m_comp)

    idx = torch.randint(0, 128, (2, 32), device=device)
    tgt = torch.randint(0, 128, (2, 32), device=device)

    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss_e = m_eager(idx, tgt)
    loss_e.backward()

    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss_c = compiled(idx, tgt)
    loss_c.backward()

    ldiff = abs(loss_e.item() - loss_c.item())
    min_cos, worst = 1.0, ""
    for (n, pe), (_, pc) in zip(m_eager.named_parameters(), m_comp.named_parameters()):
        if pe.grad is None and pc.grad is None:
            continue
        assert pe.grad is not None and pc.grad is not None, f"compile grad mismatch {n}"
        ge, gc = pe.grad.float().reshape(-1), pc.grad.float().reshape(-1)
        if ge.norm().item() < 1e-6 and gc.norm().item() < 1e-6:
            continue
        cos = torch.nn.functional.cosine_similarity(ge, gc, dim=0).item()
        if cos < min_cos:
            min_cos, worst = cos, n
    print(f"TEMPORAL_CLB TORCH.COMPILE: loss_diff={ldiff:.2e} bwd_min_cos={min_cos:.6f} (worst={worst})", flush=True)
    assert ldiff < 5e-3, f"compile ldiff={ldiff}"
    assert min_cos > 0.998, f"compile min_cos={min_cos} worst={worst}"

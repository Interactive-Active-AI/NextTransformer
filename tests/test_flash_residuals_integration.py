"""Integration tests for Flash Residuals across Dense (NextTransformer) and MoE tracks."""

from __future__ import annotations

import copy
import json
import logging
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from moe import optim as moe_optim
from moe import plugins as moe_plugins
from moe import speedups as moe_speedups
from moe.model import build_model
from nexttransformer.runtime import speedups as dense_speedups


def _identical(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.dtype == b.dtype and a.shape == b.shape, f"{a.dtype}/{a.shape} != {b.dtype}/{b.shape}"
    view = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[a.dtype]
    assert torch.equal(a.contiguous().view(view), b.contiguous().view(view))


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).norm().item() / max(b.float().norm().item(), 1e-8)


# --- CPU-safe selection & --formal gate tests ---------------------------------------------------------------

def test_moe_speedups_selection_and_formal_gate():
    assert moe_speedups.selection("exact") == set(moe_speedups.EXACT)
    assert moe_speedups.selection("fast") == set(moe_speedups.FAST)
    assert moe_speedups.selection("all") == set(moe_speedups.ALL)
    assert moe_speedups.formal("exact") is True
    assert moe_speedups.formal("hc,mhc") is True
    for bad in ("fast", "all", "simplehc", "mhc_fast", "hc_fast", "ihc", "more", "exact,mhc_fast"):
        assert moe_speedups.formal(bad) is False
    with pytest.raises(ValueError):
        moe_speedups.selection("nonexistent_patch")
    with pytest.raises(ValueError):
        moe_speedups.selection("")


def test_dense_speedups_fast_residuals_selection_and_formal_gate():
    assert dense_speedups.selection("fast_residuals") == set(dense_speedups.FAST_RESIDUALS)
    assert dense_speedups.formal("exact") is True
    assert dense_speedups.selection("all") == set(dense_speedups.ALL)
    assert not dense_speedups.selection("all").intersection(dense_speedups.FAST_RESIDUALS)
    sources = dense_speedups.reviewed_functions(dense_speedups.FAST_RESIDUALS)
    assert set(sources) == set(dense_speedups.REVIEWED)
    for spec in ("exact", "all"):
        shared = dense_speedups.reviewed_functions(dense_speedups.selection(spec))
        assert "lm.ReferenceLM._residual_hidden" not in shared
        assert "lm.ReferenceLM._attention_branch" not in shared
        assert not any(name.startswith("simplehc.") for name in shared)
    for bad in ("simplehc_fast", "mhc_fast", "hc_fast", "fast_residuals", "exact,simplehc_fast"):
        assert dense_speedups.formal(bad) is False
    with pytest.raises(ValueError):
        dense_speedups.selection("nonexistent_dense_patch")


@pytest.mark.parametrize("spec,name", [
    ("hc_fast", "lm.ReferenceLM._residual_hidden"),
    ("mhc_fast", "lm.ReferenceLM._attention_branch"),
    ("simplehc_fast", "simplehc.SimpleHC._sublayer"),
    ("simplehc_fast", "simplehc.GroupGates.forward"),
])
def test_stale_fast_source_refuses_install_before_patching(monkeypatch, spec, name):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "__version__", "2.9.1")
    monkeypatch.setitem(dense_speedups.REVIEWED, name, "stale")
    with pytest.raises(RuntimeError, match="patched sources changed") as error:
        dense_speedups.install(spec)
    assert name in str(error.value)
    assert not dense_speedups.active(spec)


def test_experimental_plugins_are_track_specific():
    root = Path(__file__).resolve().parents[1] / "flash_residuals" / "examples" / "plugins"
    env = dict(os.environ, NEXTTRANSFORMER_METHOD_PATHS=str(root), NEXTT_MOE_METHOD_PATHS=str(root / "moe"),
               CUDA_VISIBLE_DEVICES="", NANOCHAT_DTYPE="float32")
    subprocess.run([sys.executable, "-c", """
import torch
from moe import plugins
from moe.model import build_model as build_moe
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model
from nexttransformer.models.registry import PLUGINS

assert "moe_gated" not in PLUGINS
for name in ("dense_gated", "dense_single_pass_mhc", "moe_gated"):
    if name == "moe_gated":
        cfg = plugins.config_for(name, "d768", debug=True)
        model = build_moe(cfg, "cpu")
    else:
        assert name not in plugins.registry()
        cfg = debug_config(name)
        model = build_model(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, cfg.sequence_len))
    model(idx, idx).backward()
    for key, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and p.grad.isfinite().all(), (name, key)
"""], env=env, check=True)


def test_moe_reinstall_restores_unselected_plugins(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    hc = moe_plugins.module("hc").HyperConnection
    mhc = moe_plugins.module("mhc").ManifoldHyperConnection
    simple = moe_plugins.module("simplehc").SimpleHCBlock
    ihc = moe_plugins.module("ihc")
    more = moe_plugins.module("more")
    original = (hc.read, hc.write, mhc.read, mhc.write, simple.forward, ihc.write, more.write_groups)
    try:
        moe_speedups.install("fast")
        patched = simple.forward
        assert patched is not original[4]
        moe_speedups.install("fast")
        assert simple.forward is patched
        moe_speedups.install("exact")
        assert (simple.forward, ihc.write, more.write_groups) == original[4:]
        assert not any(moe_speedups.active(name) for name in moe_speedups.FAST)
        moe_speedups.install("mhc")
        assert (hc.read, hc.write) == original[:2]
        assert mhc.read is not original[2]
    finally:
        moe_speedups.uninstall()
    assert (hc.read, hc.write, mhc.read, mhc.write, simple.forward, ihc.write, more.write_groups) == original
    assert all(isinstance(vars(cls)["write"], staticmethod) for cls in (hc, mhc))


# --- CUDA kernel & MoE integration tests --------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width", [768, 1024])
def test_simplehc_group_prepare_raw_parity(width: int):
    from flash_residuals.ops.simplehc import simplehc_group_prepare_raw, simplehc_group_write_fused

    torch.manual_seed(7)
    b, t, n, k = 2, 64, 4, 2
    streams = torch.randn(b, t, n, width, device="cuda", dtype=torch.bfloat16)
    proj = (torch.randn(n * width, 2 * k * n, device="cuda", dtype=torch.float32) * 0.02)
    alpha = torch.full((2, k, 1), 0.1, device="cuda", dtype=torch.float32)
    bias = torch.randn(2, k, n, device="cuda", dtype=torch.float32) * 0.1
    w0 = torch.randn(width, width, device="cuda", dtype=torch.bfloat16) * 0.02
    w1 = torch.randn(width, width, device="cuda", dtype=torch.bfloat16) * 0.02
    up = torch.randn_like(streams)

    def run(fused: bool):
        s = streams.clone().detach().requires_grad_(True)
        p = proj.clone().detach().requires_grad_(True)
        a = alpha.clone().detach().requires_grad_(True)
        bi = bias.clone().detach().requires_grad_(True)
        b0, b1, dots, st = simplehc_group_prepare_raw(s, p, a, bi, k, fused=fused)
        o0 = b0 @ w0
        mixed = b1 + dots[:, :, 1, 0].to(o0.dtype)[..., None] * o0
        o1 = mixed @ w1
        out = simplehc_group_write_fused(st, (o0, o1))
        out.backward(up)
        return out.detach(), b0.detach(), b1.detach(), dots.detach(), s.grad.detach(), p.grad.detach(), a.grad.detach(), bi.grad.detach()

    ref = run(False)
    tri = run(True)
    for idx, (tol, name) in enumerate([
        (5e-3, "out"), (5e-3, "b0"), (5e-3, "b1"), (5e-3, "dots"),
        (1e-2, "d_streams"), (2e-2, "d_proj"), (2e-2, "d_alpha"), (2e-2, "d_bias"),
    ]):
        err = _rel_err(tri[idx], ref[idx])
        assert err < tol, f"{name} rel_err={err:.4e} >= {tol}"


def _small_real_width_moe(method: str, layers: int = 2, top_k: int = 2):
    from dataclasses import replace

    cfg = moe_plugins.config_for(method, "d768")
    cfg = replace(cfg, layers=layers, sequence_len=64, vocab_size=512, routed_experts=4, top_k=top_k, expert_width=256, shared_expert_width=256, qb_group_rows=1)
    return cfg


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("method,spec,bit_exact", [
    ("hc", "exact", True),
    ("hc", "hc_fast", False),
    ("mhc", "exact", True),
    ("mhc", "mhc_fast", False),
    ("simplehc", "simplehc", False),
    ("ihc", "ihc", False),
    ("more", "more", False),
])
def test_moe_real_model_speedups_parity_and_invariants(method: str, spec: str, bit_exact: bool):
    torch.manual_seed(123)
    cfg = _small_real_width_moe(method, layers=2, top_k=2)
    device = torch.device("cuda")
    idx = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
    targets = torch.randint(0, cfg.vocab_size, (2, 32), device=device)

    moe_speedups.uninstall()
    # Mirror FSDP2 MixedPrecisionPolicy(param_dtype=torch.bfloat16) used in moe/train.py.
    ref_model = build_model(cfg, device).to(torch.bfloat16).train()
    state_init = copy.deepcopy(ref_model.state_dict())
    ref_groups = {n: moe_optim.group_of(n, p) for n, p in ref_model.named_parameters()}

    def run_step(model):
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model(idx, targets)
        loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        return loss.detach().clone(), grads

    ref_loss, ref_grads = run_step(ref_model)

    try:
        moe_speedups.COUNTS.clear()
        moe_speedups.install(spec)
        fast_model = build_model(cfg, device).to(torch.bfloat16).train()
        fast_model.load_state_dict(state_init)
        fast_groups = {n: moe_optim.group_of(n, p) for n, p in fast_model.named_parameters()}
        assert fast_groups == ref_groups
        assert list(fast_model.state_dict().keys()) == list(state_init.keys())

        fast_loss, fast_grads = run_step(fast_model)
        key = method if spec == "exact" else spec
        assert moe_speedups.COUNTS.get(key, 0) > 0, f"expected speedup {key} to trigger, got {moe_speedups.COUNTS}"
        assert set(fast_grads.keys()) == set(ref_grads.keys())

        if bit_exact:
            _identical(fast_loss, ref_loss)
            for name in ref_grads:
                _identical(fast_grads[name], ref_grads[name])
        else:
            loss_rel = abs(fast_loss.item() - ref_loss.item()) / max(abs(ref_loss.item()), 1e-8)
            assert loss_rel < 1e-3, f"{method}/{spec} loss_rel={loss_rel:.4e}"
            ref_gnorm = sum(g.float().pow(2).sum().item() for g in ref_grads.values()) ** 0.5
            fast_gnorm = sum(g.float().pow(2).sum().item() for g in fast_grads.values()) ** 0.5
            assert abs(fast_gnorm - ref_gnorm) / max(ref_gnorm, 1e-8) < 5e-3
            sig_errs = []
            for n in ref_grads:
                rn = ref_grads[n].float().norm().item()
                if rn < 1e-3:
                    # Near-zero scale-invariant gate grads (e.g. head_mapping before final_norm at init)
                    assert (fast_grads[n].float() - ref_grads[n].float()).abs().max().item() < 1e-4, f"{method}/{spec} {n}"
                else:
                    sig_errs.append(_rel_err(fast_grads[n], ref_grads[n]))
            sig_errs.sort()
            assert sig_errs[len(sig_errs) // 2] < 2e-2, f"{method}/{spec} median_grad_rel={sig_errs[len(sig_errs)//2]:.4e}"
            assert sig_errs[-1] < 2.5e-1, f"{method}/{spec} max_grad_rel={sig_errs[-1]:.4e}"  # sparse MoE top-k router flips (1-2/64 tokens)
    finally:
        moe_speedups.uninstall()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_moe_speedups_graceful_fallback_on_fp32(caplog):
    torch.manual_seed(0)
    cfg = _small_real_width_moe("simplehc", layers=1)
    device = torch.device("cuda")
    idx = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
    targets = torch.randint(0, cfg.vocab_size, (2, 16), device=device)

    moe_speedups.uninstall()
    moe_speedups._fallback_logged.clear()
    model = build_model(cfg, device).train()
    ref_loss = model(idx, targets).detach().clone()

    try:
        moe_speedups.COUNTS.clear()
        moe_speedups.install("simplehc")
        with caplog.at_level(logging.INFO, logger="moe.speedups"):
            fb_loss = model(idx, targets).detach().clone()
        assert moe_speedups.COUNTS.get("simplehc", 0) == 0
        _identical(fb_loss, ref_loss)
        assert any("fallback" in r.message for r in caplog.records)
    finally:
        moe_speedups.uninstall()


# --- Dense real-model integration tests (subprocess-isolated per speedup selection) -------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("method,spec,bit_exact", [
    ("mhc", "exact", True),
    ("hc", "hc_fast", False),
    ("mhc", "mhc_fast", False),
    ("simplehc", "simplehc_fast", False),
    ("simplehc", "exact,simplehc_fast", False),
    ("mhc", "exact,mhc_fast", False),
    ("hc", "exact,hc_fast", False),
])
def test_dense_real_model_speedups_parity(method: str, spec: str, bit_exact: bool):
    script = f"""
import copy, json, torch
from nexttransformer.models import build_model
from nexttransformer.models.config import ModelConfig, frozen_options
from nexttransformer.runtime import speedups

torch.manual_seed(42)
extra = {{"streams": 4, "group": 4, "init_std": 0.02, "alpha_init": 0.01}} if "{method}" == "simplehc" else {{}}
cfg = ModelConfig(
    method="{method}",
    layers=3,
    heads=6,
    width=768,
    mlp_width=3072,
    sequence_len=64,
    vocab_size=512,
    window_pattern="L",
    scale="debug",
    residual_streams=4,
    options=frozen_options(extra),
)
device = torch.device("cuda")
idx = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
targets = torch.randint(0, cfg.vocab_size, (2, 32), device=device)

ref_model = build_model(cfg, device).train()
init_state = copy.deepcopy(ref_model.state_dict())

def step(model):
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss = model(idx, targets)
    loss.backward()
    grads = {{n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}}
    return loss.detach().clone(), grads

ref_loss, ref_grads = step(ref_model)
ref_trace = ref_model.last_trace
ref_model.eval()
with torch.no_grad():
    ref_logits = ref_model(idx)
eval_trace = ref_model.last_trace

speedups.install("{spec}")
speedups.install("{spec}")
try:
    speedups.install("fast_residuals")
except RuntimeError:
    pass
else:
    raise AssertionError("a conflicting selection must be rejected")
fast_model = build_model(cfg, device).train()
fast_model.load_state_dict(init_state)
fast_loss, fast_grads = step(fast_model)
assert ref_grads.keys() == fast_grads.keys()
assert fast_model.last_trace == ref_trace
fast_model.eval()
with torch.no_grad():
    assert torch.equal(fast_model(idx), ref_logits)
    assert fast_model.last_trace == eval_trace
try:
    fast_model(idx, kv_cache=object())
except NotImplementedError:
    pass
else:
    raise AssertionError("the full-sequence model does not support a KV cache")

loss_exact = torch.equal(
    fast_loss.contiguous().view(torch.int32),
    ref_loss.contiguous().view(torch.int32),
)
grad_exact = all(
    torch.equal(
        fast_grads[n].contiguous().view(torch.int16 if fast_grads[n].dtype == torch.bfloat16 else torch.int32),
        ref_grads[n].contiguous().view(torch.int16 if ref_grads[n].dtype == torch.bfloat16 else torch.int32),
    )
    for n in ref_grads
)
loss_rel = abs(fast_loss.item() - ref_loss.item()) / max(abs(ref_loss.item()), 1e-8)
max_grad_rel = max(
    (fast_grads[n].float() - ref_grads[n].float()).norm().item() / max(ref_grads[n].float().norm().item(), 1e-8)
    for n in ref_grads
)
print(json.dumps({{
    "counts": speedups.COUNTS,
    "loss_exact": loss_exact,
    "grad_exact": grad_exact,
    "loss_rel": loss_rel,
    "max_grad_rel": max_grad_rel,
}}))
"""
    proc = subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    if bit_exact:
        assert res["counts"].get("hyper_connection", 0) > 0, res
        assert res["loss_exact"] and res["grad_exact"], res
    else:
        assert res["counts"].get(spec.split(",")[-1], 0) > 0, res
        assert res["loss_rel"] < 5e-3, res
        assert res["max_grad_rel"] < 3e-2, res

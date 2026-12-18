"""RWKV-7 AdamW-recipe variant: equation oracle, official-recipe grouping, clipping, equivalence, cost."""
import math
from dataclasses import replace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

import nexttransformer.methods.rwkv7 as rwkv7_orig
import nexttransformer.methods.rwkv7_adamw as rwkv7
from nexttransformer.models.config import candidate_config, debug_config
from nexttransformer.models.lm import build_model
from nexttransformer.models.registry import FAMILY, METHODS, PLUGIN_METHODS
from nexttransformer.protocol.compute import audit_graph
from nexttransformer.training.optimizer import parameter_groups


@pytest.fixture(autouse=True)
def reproducible():
    torch.manual_seed(42)
    torch.set_num_threads(1)


# --------------------------------------------------------------------------- #
# Independent reference, written straight from the paper's equations (Eqs 3-22).
# --------------------------------------------------------------------------- #
def _shift(x, mu):
    x_prev = F.pad(x[:, :-1], (0, 0, 1, 0))
    return x + mu.to(x.dtype) * (x_prev - x)


def reference_time_mix(x, attn, v_first=None):
    """Loop-per-token RWKV-7 time mixing, independent of the plugin's forward."""
    b, t, d = x.shape
    h, n = attn.n_head, attn.head_dim
    acc = x.dtype if x.dtype in (torch.float64, torch.float32) else torch.float32

    xr = _shift(x, attn.mu_r)
    xw = _shift(x, attn.mu_w)
    xk = _shift(x, attn.mu_k)
    xv = _shift(x, attn.mu_v)
    xa = _shift(x, attn.mu_a)
    xg = _shift(x, attn.mu_g)

    r = F.linear(xr, attn.c_q.weight.to(xr.dtype))
    d_t = F.linear(torch.tanh(F.linear(xw, attn.decay_proj["w1"].weight.to(xw.dtype))),
                   attn.decay_proj["w2"].weight.to(xw.dtype)) + attn.w0
    k = F.linear(xk, attn.c_k.weight.to(xk.dtype))
    vp = F.linear(xv, attn.c_v.weight.to(xv.dtype))
    a = torch.sigmoid(F.linear(F.linear(xa, attn.beta_proj["a1"].weight.to(xa.dtype)),
                               attn.beta_proj["a2"].weight.to(xa.dtype)) + attn.a0)
    g = F.linear(torch.sigmoid(F.linear(xg, attn.output_gate["g1"].weight.to(xg.dtype))),
                 attn.output_gate["g2"].weight.to(xg.dtype))

    if attn.layer == 0:
        v = vp
    else:
        nu = torch.sigmoid(F.linear(F.linear(xv, attn.branch_gate["v1"].weight.to(xv.dtype)),
                                    attn.branch_gate["v2"].weight.to(xv.dtype)) + attn.v0)
        v = vp + (v_first - vp) * nu

    decay = torch.exp(-math.exp(-0.5) * torch.sigmoid(d_t.to(acc)))
    kk = F.normalize((k * attn.k_k).view(b, t, h, n), dim=-1, p=2.0).view(b, t, d)
    k_tilde = k * (1 + (a - 1) * attn.k_a)

    r = r.view(b, t, h, n).to(acc)
    decay = decay.view(b, t, h, n)
    kk = kk.view(b, t, h, n)
    k_tilde = k_tilde.view(b, t, h, n)
    a = a.view(b, t, h, n)
    v = v.view(b, t, h, n)

    S = torch.zeros(b, h, n, n, dtype=acc, device=x.device)
    ys = []
    for i in range(t):
        S = (S * decay[:, i].unsqueeze(-2)
             - torch.einsum('bhn,bhm->bhnm', torch.einsum('bhnm,bhm->bhn', S, kk[:, i]),
                            a[:, i] * kk[:, i])
             + torch.einsum('bhn,bhm->bhnm', v[:, i], k_tilde[:, i]))
        ys.append(torch.einsum('bhnm,bhm->bhn', S, r[:, i]))
    y = torch.stack(ys, dim=1)

    yh = y.reshape(b * t, h, n)
    centered = yh - yh.mean(dim=-1, keepdim=True)
    yh = centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + n * rwkv7.LN_EPS)
    yh = yh * attn.ln_x_w.view(h, n) + attn.ln_x_b.view(h, n)
    y = yh.view(b, t, h, n)
    bonus = (r * k_tilde * attn.r_k.view(h, n).to(acc)).sum(dim=-1, keepdim=True) * v
    y = (y + bonus) * g.to(acc).view(b, t, h, n)
    return F.linear(y.reshape(b, t, d).to(x.dtype), attn.c_proj.weight.to(x.dtype))


def _attn(model, layer, double=True):
    attn = model.transformer.h[layer].attn
    if double:
        attn = attn.double()
        for p in attn.parameters():
            with torch.no_grad():
                p.normal_(std=0.1)
    return attn


@pytest.mark.parametrize("length", [1, 2, 5, 12])
@pytest.mark.parametrize("layer", [0, 1])
def test_mixer_matches_equation_oracle_forward_and_gradients(length, layer):
    config = debug_config("rwkv7_adamw")
    model = build_model(config)
    attn = _attn(model, layer)
    b, d = 3, config.width
    x = torch.randn(b, length, d, dtype=torch.float64, requires_grad=True)
    v_first = None
    if layer > 0:
        v_first = torch.randn(b, length, d, dtype=torch.float64, requires_grad=True)

    actual = attn(x, None, None, None, None, v_first=v_first)
    expected = reference_time_mix(x, attn, v_first=v_first)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)

    probe = torch.randn_like(actual)
    inputs = [x] + ([] if v_first is None else [v_first])
    params = list(attn.parameters())
    ga = torch.autograd.grad((actual * probe).sum(), inputs + params, allow_unused=True)
    ge = torch.autograd.grad((expected * probe).sum(), inputs + params, allow_unused=True)
    for got, want in zip(ga, ge):
        if got is None or want is None:
            assert got is None and want is None
        else:
            torch.testing.assert_close(got, want, atol=1e-9, rtol=1e-9)


def test_mixer_is_causal_and_rows_are_isolated():
    config = debug_config("rwkv7_adamw")
    model = build_model(config)
    attn = _attn(model, 0)
    b, d, t = 2, config.width, 8
    x = torch.randn(b, t, d, dtype=torch.float64)
    cut = 4
    changed = x.clone()
    changed[0, cut:] += 1.0
    changed[1] += 1.0
    out = attn(x, None, None, None, None, v_first=None)
    out_changed = attn(changed, None, None, None, None, v_first=None)
    torch.testing.assert_close(out[0, :cut], out_changed[0, :cut], atol=1e-10, rtol=1e-10)


def test_official_recurrence_equivalence():
    """The official state update (RWKV-v7/rwkv_v7_numpy.py) copied in, versus the plugin's form."""
    b, t, h, n = 2, 7, 3, 24
    torch.manual_seed(0)
    r = torch.randn(b, t, h, n, dtype=torch.float64)
    decay = torch.rand(b, t, h, n, dtype=torch.float64) * 0.4 + 0.6
    kk = F.normalize(torch.randn(b, t, h, n, dtype=torch.float64), dim=-1)
    a = torch.rand(b, t, h, n, dtype=torch.float64)
    k_tilde = torch.randn(b, t, h, n, dtype=torch.float64)
    v = torch.randn(b, t, h, n, dtype=torch.float64)

    S = torch.zeros(b, h, n, n, dtype=torch.float64)
    official = []
    for i in range(t):
        S = (S * decay[:, i].view(b, h, n, 1).mT
             - (S @ kk[:, i].view(b, h, n, 1)) * (kk[:, i] * a[:, i]).view(b, h, n, 1).mT
             + v[:, i].view(b, h, n, 1) * k_tilde[:, i].view(b, h, n, 1).mT)
        official.append((S @ r[:, i].view(b, h, n, 1)).squeeze(-1))
    official = torch.stack(official, 1)

    S2 = torch.zeros(b, h, n, n, dtype=torch.float64)
    mine = []
    for i in range(t):
        S2 = (S2 * decay[:, i].unsqueeze(-2)
              - (S2 @ kk[:, i].unsqueeze(-1)) * (a[:, i] * kk[:, i]).unsqueeze(-2)
              + v[:, i].unsqueeze(-1) * k_tilde[:, i].unsqueeze(-2))
        mine.append((S2 @ r[:, i].unsqueeze(-1)).squeeze(-1))
    mine = torch.stack(mine, 1)
    torch.testing.assert_close(mine, official, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("length,chunk", [(1, 4), (2, 4), (5, 4), (7, 4), (12, 4), (13, 8), (20, 16), (24, 5)])
def test_chunked_matches_per_token_outputs(length, chunk):
    b, h, n = 2, 3, 8
    torch.manual_seed(0)
    r = torch.randn(b, length, h, n, dtype=torch.float64)
    k_tilde = torch.randn(b, length, h, n, dtype=torch.float64)
    v = torch.randn(b, length, h, n, dtype=torch.float64)
    kappa = F.normalize(torch.randn(b, length, h, n, dtype=torch.float64), dim=-1)
    a = torch.rand(b, length, h, n, dtype=torch.float64)
    gk = (torch.rand(b, length, h, n, dtype=torch.float64) * 0.4 + 0.6).log()
    expected = rwkv7.recurrent_wkv7(r, k_tilde, v, kappa, a, gk)
    actual = rwkv7.chunked_wkv7(r, k_tilde, v, kappa, a, gk, chunk)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("length,chunk", [(9, 4), (10, 8)])
def test_chunked_matches_per_token_gradients(length, chunk):
    b, h, n = 2, 2, 8
    torch.manual_seed(1)
    r = torch.randn(b, length, h, n, dtype=torch.float64, requires_grad=True)
    k_tilde = torch.randn(b, length, h, n, dtype=torch.float64, requires_grad=True)
    v = torch.randn(b, length, h, n, dtype=torch.float64, requires_grad=True)
    kappa = F.normalize(torch.randn(b, length, h, n, dtype=torch.float64), dim=-1).requires_grad_(True)
    a = torch.rand(b, length, h, n, dtype=torch.float64, requires_grad=True)
    gk = (torch.rand(b, length, h, n, dtype=torch.float64) * 0.4 + 0.6).log().requires_grad_(True)

    probe = torch.randn(b, length, h, n, dtype=torch.float64)
    for fn in (rwkv7.recurrent_wkv7, lambda *x: rwkv7.chunked_wkv7(*x, chunk)):
        out = fn(r, k_tilde, v, kappa, a, gk)
        g = torch.autograd.grad((out * probe).sum(), (r, k_tilde, v, kappa, a, gk))
        if fn is rwkv7.recurrent_wkv7:
            g_ref = g
        else:
            g_chunk = g
    for got, want in zip(g_chunk, g_ref):
        torch.testing.assert_close(got, want, atol=1e-8, rtol=1e-8)


def test_chunked_and_per_token_paths_agree_through_the_mixer():
    config = debug_config("rwkv7_adamw")
    ref = build_model(replace(config, options=dict(config.options, chunk_size=0)))
    chunked = build_model(config)
    chunked.load_state_dict(ref.state_dict())
    tokens = torch.randint(config.vocab_size, (2, config.sequence_len))
    torch.testing.assert_close(ref(tokens), chunked(tokens), atol=1e-4, rtol=1e-4)


def test_shell_contract_parameter_names_and_no_value_embeddings():
    config = debug_config("rwkv7_adamw")
    model = build_model(config)
    assert isinstance(model, rwkv7.RWKV7LM)
    assert len(model.value_embeds) == 0
    block = model.transformer.h[0]
    for part, names in (("attn", ("c_q", "c_k", "c_v", "c_proj")), ("mlp", ("c_fc", "c_proj"))):
        module = getattr(block, part)
        for name in names:
            assert isinstance(getattr(module, name), nn.Linear), name
    assert block.attn.ve_gate is None
    attn_names = set(dict(block.attn.named_parameters()))
    assert {"mu_r", "mu_w", "mu_k", "mu_v", "mu_a", "mu_g", "w0", "a0", "k_k", "k_a", "r_k",
            "ln_x_w", "ln_x_b"} <= attn_names
    assert {"decay_proj.w1.weight", "decay_proj.w2.weight", "beta_proj.a1.weight", "beta_proj.a2.weight",
            "output_gate.g1.weight", "output_gate.g2.weight"} <= attn_names
    assert block.attn.r_k.dim() == 1 and block.attn.r_k.numel() == config.width
    assert {"mu_k"} <= set(dict(block.mlp.named_parameters()))
    assert "v0" not in attn_names  # first layer has no value residual
    later = set(dict(model.transformer.h[1].attn.named_parameters()))
    assert {"v0", "branch_gate.v1.weight", "branch_gate.v2.weight"} <= later


def test_native_x0_frozen_and_replaced_in_auxiliary_group():
    config = debug_config("rwkv7_adamw")
    model = build_model(config)
    assert not model.x0_lambdas.requires_grad
    replacement = model.transformer.branch_gate["x0_lambdas"]
    assert replacement.requires_grad and replacement.numel() == config.n_layer
    # Initialized to the shell's x0 values.
    for i in range(config.n_layer):
        assert abs(float(replacement[i].detach()) - (0.20 - 0.15 * i / max(config.n_layer - 1, 1))) < 1e-6
    groups = parameter_groups(model)
    owner = {n: g for g in groups for n in g["parameter_names"]}
    assert "x0_lambdas" not in owner  # frozen, no optimizer owner
    g = owner["transformer.branch_gate.x0_lambdas"]
    assert g["kind"] == "adamw" and g["lr"] < 0.01  # small auxiliary lr, not scalar_lr ~0.707


def test_official_recipe_optimizer_grouping():
    """Low-rank auxiliary matrices and r_k train under AdamW; standard matrices stay on Muon."""
    config = debug_config("rwkv7_adamw")
    model = build_model(config)
    groups = parameter_groups(model)
    owner = {n: g for g in groups for n in g["parameter_names"]}
    aux = ["transformer.h.0.attn.decay_proj.w1.weight", "transformer.h.0.attn.decay_proj.w2.weight",
           "transformer.h.0.attn.beta_proj.a1.weight", "transformer.h.0.attn.beta_proj.a2.weight",
           "transformer.h.1.attn.branch_gate.v1.weight", "transformer.h.1.attn.branch_gate.v2.weight",
           "transformer.h.0.attn.output_gate.g1.weight", "transformer.h.0.attn.output_gate.g2.weight",
           "transformer.h.0.attn.r_k", "transformer.h.0.attn.k_a", "transformer.h.0.attn.k_k"]
    for name in aux:
        assert owner[name]["kind"] == "adamw", name
        assert owner[name]["lr"] < 0.01, name
        assert owner[name]["weight_decay"] == 0.0, name
    for name in ["transformer.h.0.attn.c_q.weight", "transformer.h.0.attn.c_k.weight",
                 "transformer.h.0.attn.c_v.weight", "transformer.h.0.attn.c_proj.weight",
                 "transformer.h.0.mlp.c_fc.weight", "transformer.h.0.mlp.c_proj.weight"]:
        assert owner[name]["kind"] == "muon", name
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids))


def test_aux_grad_clip_bounds_the_method_gradients():
    base = debug_config("rwkv7_adamw")
    norms = {}
    for clip in (0.0, 1.0, 0.5):
        cfg = replace(base, options=dict(base.options, aux_grad_clip=clip))
        torch.manual_seed(0)
        model = build_model(cfg)
        model.train()
        model.set_training_stage(0)
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad and p.dim() >= 1:
                    p.normal_(std=0.3)
        tokens = torch.randint(cfg.vocab_size, (2, cfg.sequence_len))
        (1000.0 * model(tokens, tokens)).backward()
        norms[clip] = float(model.transformer.h[0].attn.decay_proj["w2"].weight.grad.norm())
    assert norms[0.0] > 1.0  # the unclipped gradient is large
    assert abs(norms[1.0] - 1.0) < 1e-3
    assert abs(norms[0.5] - 0.5) < 1e-3


def test_forward_matches_the_published_rwkv7_algebra():
    """With corresponding weights, the variant's forward equals the original rwkv7 plugin's."""
    torch.manual_seed(42)
    old = build_model(debug_config("rwkv7"))
    new = build_model(debug_config("rwkv7_adamw"))  # debug aux_grad_clip=0
    rename = {"w1": "decay_proj.w1", "w2": "decay_proj.w2", "a1": "beta_proj.a1", "a2": "beta_proj.a2",
              "v1": "branch_gate.v1", "v2": "branch_gate.v2", "g1": "output_gate.g1", "g2": "output_gate.g2"}
    mapped = {}
    for key, value in old.state_dict().items():
        new_key = key
        if key == "x0_lambdas":
            new_key = "transformer.branch_gate.x0_lambdas"
        else:
            for a, b in rename.items():
                if f".attn.{a}." in key:
                    new_key = key.replace(f".attn.{a}.", f".attn.{b}.")
                    break
        if new_key.endswith(".attn.r_k"):
            value = value.reshape(-1)
        mapped[new_key] = value
    mapped["x0_lambdas"] = old.state_dict()["x0_lambdas"]  # frozen, still present
    new.load_state_dict(mapped, strict=True)
    tokens = torch.randint(old.config.vocab_size, (2, old.config.sequence_len))
    old.eval()
    new.eval()
    with torch.no_grad():
        torch.testing.assert_close(old(tokens), new(tokens), atol=1e-5, rtol=1e-5)


def test_every_trainable_parameter_receives_a_gradient():
    config = debug_config("rwkv7_adamw")
    model = build_model(config)
    model.train()
    model.set_training_stage(0)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad and p.dim() >= 1:
                p.normal_(std=0.05)
    tokens = torch.randint(config.vocab_size, (2, config.sequence_len))
    loss = model(tokens, tokens)
    assert torch.isfinite(loss)
    loss.backward()
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert trainable
    assert "transformer.h.0.attn.v0" not in trainable
    assert "x0_lambdas" not in trainable  # frozen native scalar
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name
    groups = parameter_groups(model)
    names = [name for group in groups for name in group["parameter_names"]]
    assert len(names) == len(set(names))


def test_check_rejects_invalid_options():
    for name in ("w_rank", "a_rank", "v_rank", "g_rank"):
        for value in (0, -1, True, 1.5):
            with pytest.raises(ValueError, match=name):
                replace(candidate_config("rwkv7_adamw"), options={name: value})


def test_check_rejects_invalid_aux_grad_clip():
    base = candidate_config("rwkv7_adamw")
    for value in (-1.0, True, "1.0", float("nan"), float("inf")):
        with pytest.raises(ValueError, match="aux_grad_clip"):
            replace(base, options=dict(base.options, aux_grad_clip=value))


def test_registered_with_linear_family_and_options():
    assert "rwkv7_adamw" in METHODS and "rwkv7_adamw" in PLUGIN_METHODS
    assert FAMILY["rwkv7_adamw"] == "linear"
    config = candidate_config("rwkv7_adamw")
    assert config.option("w_rank") == 96 and config.option("g_rank") == 192
    assert config.option("v_rank") == 64
    assert config.option("aux_grad_clip") == 1.0


def test_cost_audit_counts_every_operator_and_no_unknown():
    config = debug_config("rwkv7_adamw")
    actual = audit_graph(config)
    assert not actual["unknown"], actual["unknown"]
    for phase in ("forward", "backward", "optimizer"):
        assert actual["phases"][phase] > 0


def test_cost_audit_counts_the_clip_hook():
    base = debug_config("rwkv7_adamw")
    clipped = audit_graph(replace(base, options=dict(base.options, aux_grad_clip=1.0)))
    assert not clipped["unknown"], clipped["unknown"]
    assert any(k.startswith("backward/") and "linalg_vector_norm" in k for k in clipped["operators"])


def test_check_rejects_invalid_kernel():
    for value in ("triton", "cuda", "", True, 1):
        with pytest.raises(ValueError, match="kernel"):
            replace(candidate_config("rwkv7_adamw"),
                    options=dict(candidate_config("rwkv7_adamw").options, kernel=value))


def test_cpu_kernel_option_falls_back_to_the_audited_torch_form():
    config = debug_config("rwkv7_adamw")
    torch_cfg = replace(config, options=dict(config.options, kernel="torch"))
    fla_cfg = replace(config, options=dict(config.options, kernel="fla"))
    ref = build_model(torch_cfg)
    other = build_model(fla_cfg)
    other.load_state_dict(ref.state_dict())
    tokens = torch.randint(config.vocab_size, (2, config.sequence_len))
    torch.testing.assert_close(ref(tokens), other(tokens), atol=0, rtol=0)
    assert ref.transformer.h[0].attn.last_stats["kernel"] == "torch"
    assert other.transformer.h[0].attn.last_stats["kernel"] == "torch"


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the FLA WKV7 kernel runs on CUDA")


def _rel_l2(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


@requires_cuda
@pytest.mark.parametrize("length", [256, 200])
def test_fla_kernel_matches_scan_and_chunk(length):
    from nexttransformer.methods.rwkv7_adamw import fla_wkv7
    b, h, n, chunk = 2, 4, 128, 64
    g = torch.Generator(device="cuda").manual_seed(0)
    def normal(*shape): return torch.randn(*shape, generator=g, device="cuda", dtype=torch.float64)
    raw = dict(r=normal(b, length, h, n), k_tilde=normal(b, length, h, n), v=normal(b, length, h, n),
               kappa=F.normalize(normal(b, length, h, n), dim=-1),
               a=torch.rand(b, length, h, n, generator=g, device="cuda", dtype=torch.float64),
               gk=(torch.rand(b, length, h, n, generator=g, device="cuda", dtype=torch.float64) * 0.4 + 0.6).log())
    probe = normal(b, length, h, n)
    names = list(raw)

    def run(cast, fn):
        leaves = {k: raw[k].detach().to(cast).requires_grad_() for k in names}
        if fn is fla_wkv7:
            leaves["gk"] = raw["gk"].detach().float().requires_grad_()
        out = fn(*(leaves[k] for k in names), chunk) if fn is not rwkv7.recurrent_wkv7 else fn(*(leaves[k] for k in names))
        grads = torch.autograd.grad((out.double() * probe).sum(), list(leaves.values()))
        return out.detach().double(), {k: v.double() for k, v in zip(names, grads)}

    oracle_y, oracle_g = run(torch.float64, rwkv7.recurrent_wkv7)
    chunk_y, chunk_g = run(torch.float32, rwkv7.chunked_wkv7)
    fla_y, fla_g = run(torch.bfloat16, fla_wkv7)

    assert _rel_l2(chunk_y, oracle_y) <= 1e-5
    for k in names:
        assert _rel_l2(chunk_g[k], oracle_g[k]) <= 1e-4
    assert _rel_l2(fla_y, oracle_y) <= 1e-2, _rel_l2(fla_y, oracle_y)
    for k in names:
        assert _rel_l2(fla_g[k], oracle_g[k]) <= 3e-2, (k, _rel_l2(fla_g[k], oracle_g[k]))


@requires_cuda
def test_fla_mixer_matches_torch_mixer_forward_and_backward():
    base = replace(debug_config("rwkv7_adamw"), width=128, heads=2, sequence_len=68, mlp_width=512)
    config = replace(base, options=dict(base.options, chunk_size=16))
    torch_model = build_model(replace(config, options=dict(config.options, kernel="torch"))).cuda()
    fla_model = build_model(replace(config, options=dict(config.options, kernel="fla"))).cuda()
    fla_model.load_state_dict(torch_model.state_dict())
    torch_model.to(torch.bfloat16); fla_model.to(torch.bfloat16)
    tokens = torch.randint(config.vocab_size, (2, config.sequence_len), device="cuda")
    yt = torch_model(tokens); yf = fla_model(tokens)
    assert _rel_l2(yf, yt) <= 1e-2
    for layer in (0, config.layers - 1):
        assert fla_model.transformer.h[layer].attn.last_stats["kernel"] == "fla"
        assert torch_model.transformer.h[layer].attn.last_stats["kernel"] == "torch"
    probe = torch.randn_like(yt)
    gt = torch.autograd.grad((yt * probe).sum(), list(torch_model.parameters()))
    gf = torch.autograd.grad((yf * probe).sum(), list(fla_model.parameters()))
    errs = [_rel_l2(a, b) for a, b in zip(gf, gt) if b.norm() > 0]
    assert max(errs) <= 3e-2, max(errs)
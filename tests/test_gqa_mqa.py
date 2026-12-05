"""GQA and MQA plugins: the grouped attention, the shell, the formal structure, the cost and the option checks."""
from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from nexttransformer.models.config import candidate_config, debug_config
from nexttransformer.models.lm import build_model
from nexttransformer.protocol.compute import audit_graph
from nexttransformer.protocol.spec import Protocol, config_path, load_config
from nexttransformer.training.optimizer import parameter_groups

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("gqa", "mqa")
# Layers, FFN width and key/value heads of the published runs (results/runs/<method>.json and the model cards).
FORMAL = {"gqa": (26, 6144, 3), "mqa": (27, 6016, 1)}


@pytest.fixture(autouse=True)
def reproducible():
    torch.manual_seed(42)
    torch.set_num_threads(1)


def activate(model):
    """Zero-initialized output projections would hide every attention gradient."""
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(std=.03)
            block.mlp.c_proj.weight.normal_(std=.03)


def rms(z):
    return z * torch.rsqrt(z.square().mean(-1, keepdim=True) + torch.finfo(z.dtype).eps)


def explicit_attention(attn, x, cos, sin):
    """The native attention per query head: each head reads the key/value head of its group."""
    b, t, _ = x.shape
    h, kv, d = attn.n_head, attn.n_kv_head, attn.head_dim
    q = (x @ attn.c_q.weight.T).view(b, t, h, d)
    k = (x @ attn.c_k.weight.T).view(b, t, kv, d)
    v = (x @ attn.c_v.weight.T).view(b, t, kv, d)
    def rotate(z):  # rotate-half pairs (i, i + d/2) by -theta, the native convention
        z1, z2 = z[..., :d // 2], z[..., d // 2:]
        return torch.cat((z1 * cos + z2 * sin, -z1 * sin + z2 * cos), -1)
    q, k = 1.2 * rms(rotate(q)), 1.2 * rms(rotate(k))
    # Query heads in consecutive groups of h // kv share one key/value head.
    k, v = k.repeat_interleave(h // kv, dim=2), v.repeat_interleave(h // kv, dim=2)
    logits = torch.einsum("bihd,bjhd->bhij", q, k) * d**-.5
    visible = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
    weights = logits.masked_fill(~visible, float("-inf")).softmax(-1)
    heads = torch.einsum("bhij,bjhd->bihd", weights, v)
    return heads.reshape(b, t, h * d) @ attn.c_proj.weight.T


@pytest.mark.parametrize("method,kv_heads", [("gqa", 2), ("mqa", 1)])
def test_attention_matches_explicit_grouped_reference_with_gradients(method, kv_heads):
    # Eight query heads: four per key/value head for GQA, as in the formal 12:3 layout, and one shared head for MQA.
    config = replace(debug_config(method), width=96, heads=8, options=dict(kv_heads=kv_heads))
    model = build_model(config).double()
    activate(model)
    attn = model.transformer.h[0].attn
    assert (attn.n_head, attn.n_kv_head, attn.head_dim) == (8, kv_heads, 12)
    t = config.sequence_len
    cos, sin = model.cos[:, :t], model.sin[:, :t]
    x = torch.randn(2, t, config.width, dtype=torch.float64, requires_grad=True)
    out = attn(x, None, (cos, sin), (t, 0), None)
    expected = explicit_attention(attn, x, cos, sin)
    torch.testing.assert_close(out, expected)
    g = torch.randn_like(out)
    params = [x, *attn.parameters()]
    grads = [torch.autograd.grad(y, params, g, retain_graph=True) for y in (out, expected)]
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b)
    # The shared projections receive the sum of their group's query-head gradients.
    by_name = dict(zip([n for n, _ in attn.named_parameters()], grads[0][1:]))
    assert all(by_name[n].abs().sum() > 0 for n in ("c_q.weight", "c_k.weight", "c_v.weight", "c_proj.weight"))
    with torch.no_grad():
        changed = x.clone()
        changed[:, 5:] += torch.randn_like(changed[:, 5:])
        torch.testing.assert_close(attn(changed, None, (cos, sin), (t, 0), None)[:, :5], out[:, :5])
    with pytest.raises(ValueError, match="Value Embedding"):
        attn(x, x, (cos, sin), (t, 0), None)


@pytest.mark.parametrize("method", METHODS)
def test_shell_has_no_value_embeddings(method):
    config = debug_config(method)
    model = build_model(config)
    assert not model.value_embeds
    # Each plugin package holds its own copy of the class.
    assert all(type(b.attn).__name__ == "GroupedAttention" and b.attn.ve_gate is None for b in model.transformer.h)
    assert all(b.attn.n_kv_head == config.option("kv_heads") and b.attn.n_head == config.heads for b in model.transformer.h)


@pytest.mark.parametrize("method", METHODS)
def test_every_parameter_trains_in_one_stage_with_the_shared_optimizer(method):
    config = debug_config(method)
    model = build_model(config)
    activate(model)
    names = [n for group in parameter_groups(model) for n in group["parameter_names"]]
    assert len(names) == len(set(names)) == sum(p.requires_grad for p in model.parameters())
    assert not any("value_embeds" in n or "ve_gate" in n for n in names)
    for step in (0, 512, 46874):
        assert model.set_training_stage(step) == "joint"
    ids = torch.randint(config.vocab_size, (2, config.sequence_len))
    model(ids, ids).backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert all(p.grad.abs().sum() > 0 for block in model.transformer.h for p in block.attn.parameters())


@pytest.mark.parametrize("method", METHODS)
def test_formal_structure_matches_the_published_runs(method):
    layers, ffn, kv_heads = FORMAL[method]
    config = candidate_config(method)
    model = build_model(config, "meta")
    assert (config.layers, config.mlp_width, config.window_pattern) == (layers, ffn, "L")
    assert config.option("kv_heads") == kv_heads
    card = json.loads((ROOT / "results/methods" / f"{method}.json").read_text())
    assert (card["blocks"], card["ffn"]) == (layers, ffn)
    assert sum(p.numel() for p in model.parameters()) == card["params"]
    assert not model.value_embeds
    attn = model.transformer.h[0].attn
    assert attn.ve_gate is None and (attn.n_head, attn.n_kv_head) == (12, kv_heads)
    assert {n: tuple(p.shape) for n, p in attn.named_parameters()} == {
        "c_q.weight": (1536, 1536), "c_k.weight": (kv_heads * 128, 1536),
        "c_v.weight": (kv_heads * 128, 1536), "c_proj.weight": (1536, 1536)}


@pytest.mark.parametrize("method", METHODS)
def test_training_cost_matches_the_published_run(method):
    layers, ffn, kv_heads = FORMAL[method]
    config = load_config(config_path(method))
    assert (config.layers, config.mlp_width, config.option("kv_heads")) == (layers, ffn, kv_heads)
    run = json.loads((ROOT / "results/runs" / f"{method}.json").read_text())
    published = run["proof"]["cost_proof_gflops_per_token"] * 1e9
    assert run["trainingCompute"]["averageGflopsPerInputToken"] * 1e9 == published
    # The recorded proof, and an independent audit of the calibrated configuration with the shared cost ledger.
    proof = json.loads((config_path(method).parent / json.loads(config_path(method).read_text())["calibration"]["cost_record"]).read_text())
    assert proof["flops_per_token"] == pytest.approx(published, rel=1e-12)
    assert not proof["unknown"]
    report = audit_graph(config, batch=512)
    assert not report["unknown"]
    assert report["total"] / Protocol().global_batch_tokens == pytest.approx(published, rel=1e-12)


def test_both_methods_share_one_implementation():
    sources = {m: (ROOT / "nexttransformer/methods" / m / "__init__.py").read_bytes() for m in METHODS}
    assert sources["gqa"] == sources["mqa"]


@pytest.mark.parametrize("method,changes,message", [
    ("mqa", dict(kv_heads=3), "exactly one"),
    ("gqa", dict(kv_heads=12), "fewer key/value heads"),
    ("gqa", dict(kv_heads=5), "divide"),
    ("gqa", dict(kv_heads=0), "positive"),
    ("gqa", dict(kv_heads=-1), "positive"),
    ("gqa", dict(kv_heads=3.0), "integer"),
    ("gqa", dict(kv_heads=True), "integer"),
])
def test_options_are_checked(method, changes, message):
    config = candidate_config(method)
    with pytest.raises(ValueError, match=message):
        replace(config, options=dict(config.options, **changes))


@pytest.mark.parametrize("method", METHODS)
def test_attention_is_full_causal_in_every_layer(method):
    with pytest.raises(ValueError, match="window_pattern L"):
        replace(candidate_config(method), window_pattern="SSSL")

"""MLA + QK-norm plugins: the attention, its logit bound, the shell, the formal structure and the trained function."""
from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from nexttransformer.models.config import candidate_config, debug_config
from nexttransformer.models.lm import build_model
from nexttransformer.training.optimizer import parameter_groups

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("mla_qknorm", "mla_nope_qknorm")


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
    """DeepSeek-V2 MLA (2405.04434v5 eqs. 9-19) per head, then RMSNorm with gain 1.2 on every query and key."""
    b, t, _ = x.shape
    h, nope, rope, vd, r = attn.heads, attn.nope, attn.rope, attn.v_dim, attn.kv_rank
    q = torch.einsum("btr,hdr->bthd", rms(x @ attn.c_q.weight.T),
                     attn.q_up.weight.view(h, nope + rope, attn.c_q.weight.shape[0]))
    compressed = x @ attn.c_k.weight.T
    up = attn.c_v.weight.view(h, nope + vd, r)
    k = torch.einsum("btr,hdr->bthd", rms(compressed[..., :r]), up[:, :nope])
    v = torch.einsum("btr,hdr->bthd", rms(compressed[..., :r]), up[:, nope:])
    if rope:
        def rotate(z):  # rotate-half pairs (i, i + rope/2) by -theta, the native convention
            z1, z2 = z[..., :rope // 2], z[..., rope // 2:]
            return torch.cat((z1 * cos + z2 * sin, -z1 * sin + z2 * cos), -1)
        q = torch.cat((q[..., :nope], rotate(q[..., nope:])), -1)
        k = torch.cat((k, rotate(compressed[..., r:][:, :, None, :]).expand(b, t, h, rope)), -1)
    q, k = 1.2 * rms(q), 1.2 * rms(k)
    logits = torch.einsum("bihd,bjhd->bhij", q, k) * (nope + rope)**-.5
    visible = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
    weights = logits.masked_fill(~visible, float("-inf")).softmax(-1)
    heads = torch.einsum("bhij,bjhd->bihd", weights, v)
    return heads.reshape(b, t, h * vd) @ attn.c_proj.weight.T, logits


def rope_tables(model, config):
    t = config.sequence_len
    return (model.cos[:, :t], model.sin[:, :t]) if config.option("qk_rope_dim") else (None, None)


@pytest.mark.parametrize("method", METHODS)
def test_attention_matches_explicit_latent_reconstruction_with_qk_norm(method):
    config = debug_config(method)
    model = build_model(config).double()
    activate(model)
    attn = model.transformer.h[0].attn
    t = config.sequence_len
    cos, sin = rope_tables(model, config)
    x = torch.randn(2, t, config.width, dtype=torch.float64, requires_grad=True)
    out = attn(x, None, (cos, sin), (t, 0), None)
    expected, _ = explicit_attention(attn, x, cos, sin)
    torch.testing.assert_close(out, expected)
    g = torch.randn_like(out)
    params = [x, *attn.parameters()]
    for a, b in zip(torch.autograd.grad(out, params, g, retain_graph=True), torch.autograd.grad(expected, params, g)):
        torch.testing.assert_close(a, b)
    with torch.no_grad():
        changed = x.clone()
        changed[:, 5:] += torch.randn_like(changed[:, 5:])
        torch.testing.assert_close(attn(changed, None, (cos, sin), (t, 0), None)[:, :5], out[:, :5])
    with pytest.raises(ValueError, match="Value Embedding"):
        attn(x, x, (cos, sin), (t, 0), None)
    with pytest.raises(NotImplementedError, match="latent KV cache"):
        attn(x, None, (cos, sin), (t, 0), object())


@pytest.mark.parametrize("method", METHODS)
def test_qk_norm_bounds_every_attention_logit(method):
    config = debug_config(method)
    model = build_model(config).double()
    attn = model.transformer.h[0].attn
    with torch.no_grad():
        for p in attn.parameters():
            p.normal_(std=30.)  # weights far larger than training ever reaches
    x = 100 * torch.randn(2, config.sequence_len, config.width, dtype=torch.float64)
    _, logits = explicit_attention(attn, x, *rope_tables(model, config))
    d = attn.nope + attn.rope
    assert logits.abs().max() <= 1.44 * d**.5 * (1 + 1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_shell_has_no_value_embeddings_and_rope_of_the_rotary_dimension(method):
    config = debug_config(method)
    model = build_model(config)
    assert not model.value_embeds
    # Each plugin package holds its own copy of the class.
    assert all(type(b.attn).__name__ == "QKNormMLA" and b.attn.ve_gate is None for b in model.transformer.h)
    rope = config.option("qk_rope_dim")
    if rope:
        cos, sin = model._precompute_rotary_embeddings(model.rotary_seq_len, rope)
        assert model.cos.shape[-1] == rope // 2
        assert torch.equal(model.cos, cos) and torch.equal(model.sin, sin)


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


@pytest.mark.parametrize("method,nope,rope", [("mla_qknorm", 64, 64), ("mla_nope_qknorm", 128, 0)])
def test_formal_structure_matches_the_published_runs(method, nope, rope):
    config = candidate_config(method)
    model = build_model(config, "meta")
    assert (config.layers, config.mlp_width, config.window_pattern) == (26, 6144, "L")
    card = json.loads((ROOT / "results/methods" / f"{method}.json").read_text())
    assert sum(p.numel() for p in model.parameters()) == card["params"]
    attn = model.transformer.h[0].attn
    assert {n: tuple(p.shape) for n, p in attn.named_parameters()} == {
        "c_q.weight": (768, 1536), "q_up.weight": (12 * (nope + rope), 768), "c_k.weight": (256 + rope, 1536),
        "c_v.weight": (12 * (nope + 128), 256), "c_proj.weight": (1536, 1536)}


# Seed-42 initialization and loss of the debug models, computed by the frozen code that trained the published runs.
TRAINED_LOSS = {"mla_qknorm": 4.1605963706970215, "mla_nope_qknorm": 4.159315586090088}


@pytest.mark.parametrize("method", METHODS)
def test_initialization_and_loss_match_the_training_code(method):
    config = debug_config(method)
    model = build_model(config, "cpu", seed=42)
    attn = model.transformer.h[0].attn
    for proj in (attn.q_up, attn.c_v):
        assert proj.weight.abs().max() <= 3**.5 * proj.weight.shape[1]**-.5
    assert not attn.c_proj.weight.any()
    generator = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, config.vocab_size, (2, config.sequence_len + 1), generator=generator)
    model.train()
    loss = model(tokens[:, :-1], tokens[:, 1:])
    torch.testing.assert_close(loss.item(), TRAINED_LOSS[method], rtol=1e-6, atol=0)


def test_both_methods_share_one_implementation():
    sources = {m: (ROOT / "nexttransformer/methods" / m / "__init__.py").read_bytes() for m in METHODS}
    assert sources["mla_qknorm"] == sources["mla_nope_qknorm"]


@pytest.mark.parametrize("method,changes,message", [
    ("mla_qknorm", dict(qk_rope_dim=0), "MLA-NoPE has none"),
    ("mla_nope_qknorm", dict(qk_rope_dim=64), "MLA-NoPE has none"),
    ("mla_qknorm", dict(qk_rope_dim=63), "even"),
    ("mla_qknorm", dict(kv_rank=0), "positive"),
    ("mla_qknorm", dict(q_rank=768.0), "integers"),
])
def test_options_are_checked(method, changes, message):
    config = candidate_config(method)
    with pytest.raises(ValueError, match=message):
        replace(config, options=dict(config.options, **changes))


@pytest.mark.parametrize("method", METHODS)
def test_attention_is_full_causal_in_every_layer(method):
    with pytest.raises(ValueError, match="window_pattern L"):
        replace(candidate_config(method), window_pattern="SSSL")

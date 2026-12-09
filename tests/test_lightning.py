"""Lightning Attention: naive/chunked parity, gradients, shell contract, registration and cost."""
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.lightning import LightningMixer, check
from nexttransformer.methods.lightning.reference import (
    decay_slopes,
    lightning_attention,
    lightning_attention_naive,
)
from nexttransformer.models.backbone import apply_rotary_emb, norm
from nexttransformer.models.config import candidate_config, debug_config
from nexttransformer.models.lm import build_model
from nexttransformer.models.registry import FAMILY, PLUGINS
from nexttransformer.protocol.compute import audit_graph
from nexttransformer.training.optimizer import parameter_groups


@pytest.fixture(autouse=True)
def reproducible():
    torch.manual_seed(42)
    torch.set_num_threads(1)


def rotary_tables(length, head_dim, dtype=torch.float64):
    angles = torch.arange(length, dtype=dtype)[:, None] * 10000 ** (
        -torch.arange(0, head_dim, 2, dtype=dtype) / head_dim)
    return angles.cos()[None, :, None], angles.sin()[None, :, None]


@pytest.mark.parametrize("seq_len,block_size", [(1, 2), (5, 2), (12, 4), (17, 4), (33, 8), (64, 64), (37, 64)])
@pytest.mark.parametrize("heads,head_dim", [(1, 3), (2, 5)])
def test_naive_and_chunked_agree_forward_and_gradients(seq_len, block_size, heads, head_dim):
    q = torch.randn(2, seq_len, heads, head_dim, dtype=torch.float64, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    weight = torch.randn_like(q)
    slope_rate = decay_slopes(heads).double()

    naive = lightning_attention_naive(q, k, v, slope_rate)
    chunked = lightning_attention(q, k, v, block_size, slope_rate)
    torch.testing.assert_close(chunked, naive, atol=1e-12, rtol=1e-12)

    naive_grads = torch.autograd.grad((naive * weight).sum(), (q, k, v))
    chunked_grads = torch.autograd.grad((chunked * weight).sum(), (q, k, v))
    for g_naive, g_chunked in zip(naive_grads, chunked_grads):
        torch.testing.assert_close(g_chunked, g_naive, atol=1e-12, rtol=1e-12)


def test_lightning_attention_is_causal():
    q = torch.randn(1, 6, 1, 4, dtype=torch.float64, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    slope_rate = decay_slopes(1).double()
    out = lightning_attention(q, k, v, 3, slope_rate)
    # Token 2 attends only to tokens 0..2: perturbing keys/values beyond 2 must not move it.
    changed_k = k.clone(); changed_k[:, 3:] += 100.
    changed_v = v.clone(); changed_v[:, 3:] += 100.
    changed = lightning_attention(q, changed_k, changed_v, 3, slope_rate)
    torch.testing.assert_close(changed[:, :3], out[:, :3], atol=0, rtol=0)


def test_decay_is_exp_minus_slope_times_distance():
    # One head, length 4: the oracle must equal the explicit decayed causal sum.
    q = torch.randn(1, 4, 1, 3, dtype=torch.float64)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    slope = torch.tensor([0.37], dtype=torch.float64)
    expected = torch.zeros_like(q)
    for t in range(4):
        for s in range(t + 1):
            weight = torch.exp(-slope[0] * (t - s)) * (q[0, t, 0] @ k[0, s, 0])
            expected[0, t, 0] += weight * v[0, s, 0]
    torch.testing.assert_close(lightning_attention_naive(q, k, v, slope), expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(lightning_attention(q, k, v, 2, slope), expected, atol=1e-12, rtol=1e-12)


def test_kv_state_accumulates_in_fp32():
    # bf16 inputs: the tiled path must stay close to a float64 oracle on the same rounded
    # values, which a bf16-accumulated KV state over 64 blocks would not.
    q = torch.randn(1, 512, 2, 8, dtype=torch.float64)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    slope_rate = decay_slopes(2).double()
    qb, kb, vb = (x.to(torch.bfloat16) for x in (q, k, v))
    oracle = lightning_attention_naive(qb.double(), kb.double(), vb.double(), slope_rate)
    out = lightning_attention(qb, kb, vb, 8, slope_rate)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.double(), oracle, atol=1e-3, rtol=0.01)


def test_mixer_slope_rate_matches_minimax_schedule():
    config = debug_config("lightning")
    mixer = LightningMixer(config, 3)
    expected = decay_slopes(config.heads) * (1 - 3 / (config.n_layer - 1) + 1e-5)
    torch.testing.assert_close(mixer.slope_rate, expected)
    assert "slope_rate" not in dict(mixer.named_parameters())
    # build_model constructs on meta and to_empty leaves buffers unset: reset must fill them.
    model = build_model(config, "cpu", seed=1)
    for i, block in enumerate(model.transformer.h):
        want = decay_slopes(config.heads) * (1 - i / (config.n_layer - 1) + 1e-5)
        torch.testing.assert_close(block.attn.slope_rate, want)


def _forward(mixer, x, ve, cos_sin, attention):
    b, t, d = x.shape
    c = mixer.config
    q = F.linear(x, mixer.c_q.weight).view(b, t, c.heads, c.head_dim)
    k = F.linear(x, mixer.c_k.weight).view(b, t, c.heads, c.head_dim)
    v = F.linear(x, mixer.c_v.weight).view(b, t, c.heads, c.head_dim)
    if ve is not None:
        gate = 3 * torch.sigmoid(F.linear(x[..., :12], mixer.ve_gate.weight))
        v = v + gate.unsqueeze(-1) * ve.view_as(v)
    cos, sin = cos_sin
    q = norm(apply_rotary_emb(q, cos, sin)) * mixer.scale
    k = norm(apply_rotary_emb(k, cos, sin))
    if attention is lightning_attention_naive:
        y = attention(q, k, v, mixer.slope_rate)
    else:
        y = attention(q, k, v, mixer.block_size, mixer.slope_rate)
    y = norm(y.reshape(b, t, d)) * F.silu(F.linear(x, mixer.output_gate.weight))
    return F.linear(y, mixer.c_proj.weight)


@pytest.mark.parametrize("with_ve", [False, True])
def test_mixer_matches_naive_oracle(with_ve):
    config = replace(debug_config("lightning", sequence_len=9), block_size=2)
    config = replace(config, options={"block_size": 2})
    mixer = LightningMixer(config, int(with_ve)).double()
    # c_proj must be nonzero for a visible branch; the model's build zeroes it, direct construction does not.
    x = torch.randn(2, 9, config.width, dtype=torch.float64, requires_grad=True)
    ve = torch.randn(2, 9, config.width, dtype=torch.float64, requires_grad=True) if with_ve else None
    cos, sin = rotary_tables(9, config.head_dim)
    actual = mixer(x, ve, (cos, sin), (9, 0), None)
    expected = _forward(mixer, x, ve, (cos, sin), lightning_attention_naive)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    inputs = (x,) + ((ve,) if with_ve else ()) + tuple(mixer.parameters())
    weights = torch.randn_like(actual)
    actual_grads = torch.autograd.grad((actual * weights).sum(), inputs)
    expected_grads = torch.autograd.grad((expected * weights).sum(), inputs)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-8, rtol=1e-8)
        assert actual_grad.abs().sum() > 0


def test_shell_contract_parameter_names_frozen_and_gradients():
    config = debug_config("lightning")
    model = build_model(config, "cpu", seed=1)
    named = dict(model.named_parameters())
    assert named["transformer.h.0.attn.c_q.weight"].shape == (config.width, config.width)
    for name in ("c_q.weight", "c_k.weight", "c_v.weight", "c_proj.weight", "output_gate.weight"):
        assert f"transformer.h.0.attn.{name}" in named
    # Every trainable parameter receives a gradient through a forward/backward pass.
    model.train(); model.set_training_stage(0)
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(std=.03)
            block.mlp.c_proj.weight.normal_(std=.03)
    ids = torch.randint(config.vocab_size, (2, config.sequence_len))
    loss = model(ids, ids)
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        if name.endswith(("c_q.weight", "c_k.weight", "c_v.weight", "output_gate.weight")):
            assert p.grad.abs().sum() > 0, name


def test_check_rejects_invalid_options():
    with pytest.raises(ValueError, match="block_size"):
        replace(candidate_config("lightning"), options={"block_size": 0})
    with pytest.raises(ValueError, match="block_size"):
        replace(candidate_config("lightning"), options={"block_size": -2})


def test_registration():
    assert "lightning" in PLUGINS
    assert FAMILY["lightning"] == "linear"
    assert PLUGINS["lightning"]["options"] == {"block_size": 64}
    assert candidate_config("lightning").option("block_size") == 64


def test_cost_audit_counts_ledger_operators_only():
    config = debug_config("lightning")
    report = audit_graph(config)
    assert not report["unknown"]
    assert report["phases"]["forward"] > 0 and report["phases"]["backward"] > 0


def test_parameter_ownership_matches_dense_matrix_rule():
    config = debug_config("lightning")
    model = build_model(config, "cpu", seed=1)
    owner = {name: group["kind"] for group in parameter_groups(model) for name in group["parameter_names"]}
    assert owner["transformer.h.0.attn.c_q.weight"] == "muon"
    # Output gates are auxiliary parameters in this repository: AdamW, no weight decay.
    assert owner["transformer.h.0.attn.output_gate.weight"] == "adamw"
    assert set(owner) == {n for n, p in model.named_parameters() if p.requires_grad}

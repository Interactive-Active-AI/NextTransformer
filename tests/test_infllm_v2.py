"""InfLLM-v2: naive/vectorized parity, dense limit, gradients, shell contract, registration and cost."""
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from nexttransformer.methods.infllm_v2 import InfLLMV2Mixer, check
from nexttransformer.methods.infllm_v2.reference import (
    dense_oracle, infllm_v2_attention, infllm_v2_attention_naive,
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


@pytest.mark.parametrize("seq_len,block_size,n_init,n_local,n_topk", [
    (6, 2, 1, 1, 1), (9, 2, 1, 2, 1), (12, 4, 1, 1, 1), (15, 4, 1, 2, 2), (17, 4, 1, 3, 2),
    (6, 64, 1, 2, 4), (16, 64, 1, 2, 4), (32, 64, 1, 2, 4),   # block_size > seq_len: fewer blocks than budget
])
@pytest.mark.parametrize("heads,head_dim", [(1, 5), (2, 4)])
def test_naive_and_vectorized_agree_forward_and_gradients(seq_len, block_size, n_init, n_local, n_topk, heads, head_dim):
    scale = head_dim ** -0.5
    q = torch.randn(2, heads, seq_len, head_dim, dtype=torch.float64, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    weight = torch.randn_like(q)
    args = (block_size, n_init, n_local, n_topk, scale)
    naive = infllm_v2_attention_naive(q, k, v, *args)
    vectorized = infllm_v2_attention(q, k, v, *args)
    torch.testing.assert_close(vectorized, naive, atol=1e-12, rtol=1e-12)
    naive_grads = torch.autograd.grad((naive * weight).sum(), (q, k, v))
    vectorized_grads = torch.autograd.grad((vectorized * weight).sum(), (q, k, v))
    for g_naive, g_vec in zip(naive_grads, vectorized_grads):
        torch.testing.assert_close(g_vec, g_naive, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("seq_len,block_size", [(9, 2), (12, 4), (15, 4)])
def test_full_selection_matches_dense_attention(seq_len, block_size):
    scale = 5 ** -0.5
    q = torch.randn(1, 2, seq_len, 5, dtype=torch.float64)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    sparse = infllm_v2_attention(q, k, v, block_size, 0, 100, 0, scale)
    dense = dense_oracle(q, k, v, scale)
    torch.testing.assert_close(sparse, dense, atol=1e-12, rtol=1e-12)


def test_sparse_selection_is_causal_and_subset_of_dense():
    # No future token may influence an earlier output; selected keys are a subset of the past.
    q = torch.randn(1, 1, 12, 4, dtype=torch.float64, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    out = infllm_v2_attention(q, k, v, 4, 1, 1, 1, 4 ** -0.5)
    changed_k = k.clone(); changed_k[:, :, 5:] += 100.
    changed_v = v.clone(); changed_v[:, :, 5:] += 100.
    changed = infllm_v2_attention(q, changed_k, changed_v, 4, 1, 1, 1, 4 ** -0.5)
    torch.testing.assert_close(changed[:, :, :5], out[:, :, :5], atol=0, rtol=0)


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
    q = norm(apply_rotary_emb(q, cos, sin)) * 1.2
    k = norm(apply_rotary_emb(k, cos, sin)) * 1.2
    q, k, v = (z.transpose(1, 2) for z in (q, k, v))
    y = attention(q, k, v, mixer.block_size, mixer.n_init, mixer.n_local, mixer.n_topk, mixer.scale)
    y = y.transpose(1, 2).reshape(b, t, d)
    if mixer.output_gate is not None:
        y = y * F.silu(F.linear(x, mixer.output_gate.weight))
    return F.linear(y, mixer.c_proj.weight)


@pytest.mark.parametrize("with_ve", [False, True])
def test_mixer_matches_naive_oracle(with_ve):
    config = replace(debug_config("infllm_v2", sequence_len=9), options={"block_size": 2, "n_init": 1, "n_local": 2, "n_topk": 1})
    mixer = InfLLMV2Mixer(config, int(with_ve)).double()
    x = torch.randn(2, 9, config.width, dtype=torch.float64, requires_grad=True)
    ve = torch.randn(2, 9, config.width, dtype=torch.float64, requires_grad=True) if with_ve else None
    cos, sin = rotary_tables(9, config.head_dim)
    actual = mixer(x, ve, (cos, sin), (9, 0), None)
    expected = _forward(mixer, x, ve, (cos, sin), infllm_v2_attention_naive)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    inputs = (x,) + ((ve,) if with_ve else ()) + tuple(mixer.parameters())
    weights = torch.randn_like(actual)
    actual_grads = torch.autograd.grad((actual * weights).sum(), inputs)
    expected_grads = torch.autograd.grad((expected * weights).sum(), inputs)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-8, rtol=1e-8)
        assert actual_grad.abs().sum() > 0


def test_no_extra_parameters_versus_dense():
    config = debug_config("infllm_v2")
    model = build_model(config, "cpu", seed=42)
    dense = build_model(debug_config("dense_full"), "cpu", seed=42)
    assert {n: p.shape for n, p in model.named_parameters()} == {n: p.shape for n, p in dense.named_parameters()}


def test_shell_contract_gradients_reach_every_parameter():
    config = debug_config("infllm_v2")
    model = build_model(config, "cpu", seed=1)
    model.train(); model.set_training_stage(0)
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(std=.03)
            block.mlp.c_proj.weight.normal_(std=.03)
    ids = torch.randint(config.vocab_size, (2, config.sequence_len))
    loss = model(ids, ids)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        if name.endswith(("c_q.weight", "c_k.weight", "c_v.weight")):
            assert p.grad.abs().sum() > 0, name


def test_check_rejects_invalid_options():
    for bad in ({"block_size": 0}, {"n_init": -1}, {"n_local": 0}, {"n_topk": -2}):
        with pytest.raises(ValueError):
            replace(candidate_config("infllm_v2"), options=bad)


def test_registration():
    assert "infllm_v2" in PLUGINS
    assert FAMILY["infllm_v2"] == "sparse"
    assert PLUGINS["infllm_v2"]["options"] == {"block_size": 64, "n_init": 1, "n_local": 4, "n_topk": 4}


def test_cost_audit_counts_ledger_operators_only():
    config = debug_config("infllm_v2")
    report = audit_graph(config)
    assert not report["unknown"]
    assert report["phases"]["forward"] > 0 and report["phases"]["backward"] > 0


def test_parameter_ownership_no_extra_auxiliary_params():
    config = debug_config("infllm_v2")
    model = build_model(config, "cpu", seed=1)
    owner = {name: group["kind"] for group in parameter_groups(model) for name in group["parameter_names"]}
    assert owner["transformer.h.0.attn.c_q.weight"] == "muon"
    assert set(owner) == {n for n, p in model.named_parameters() if p.requires_grad}

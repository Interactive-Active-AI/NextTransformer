"""SALA: per-layer mixer layout, composition from the two plugins, contract and cost."""
from dataclasses import replace

import pytest
import torch

from nexttransformer.methods.sala import mixer as sala_mixer, sala_sparse_layer
from nexttransformer.methods.lightning import LightningMixer
from nexttransformer.methods.infllm_v2 import InfLLMV2Mixer
from nexttransformer.models.config import candidate_config, debug_config
from nexttransformer.models.lm import build_model
from nexttransformer.models.registry import FAMILY, PLUGINS
from nexttransformer.protocol.compute import audit_graph


@pytest.fixture(autouse=True)
def reproducible():
    torch.manual_seed(42)
    torch.set_num_threads(1)


def test_registration_family_and_layer_multiple():
    assert "sala" in PLUGINS
    assert FAMILY["sala"] == "hybrid"
    assert PLUGINS["sala"]["layer_multiple"] == 4
    with pytest.raises(ValueError):
        replace(candidate_config("sala"), layers=22)  # not a multiple of 4


def test_layers_use_intended_mixers_in_intended_order():
    c = replace(debug_config("sala"), layers=8)
    model = build_model(c, "meta")
    kinds = [type(b.attn) for b in model.transformer.h]
    assert kinds == [LightningMixer, LightningMixer, LightningMixer, InfLLMV2Mixer] * 2
    # Sparse layers have no RoPE and carry the SALA output gate; linear layers always gate.
    for i, b in enumerate(model.transformer.h):
        if sala_sparse_layer(i):
            assert isinstance(b.attn, InfLLMV2Mixer)
            assert not b.attn.use_rope and b.attn.output_gate is not None
        else:
            assert isinstance(b.attn, LightningMixer)
            assert b.attn.output_gate is not None


def test_composed_model_equals_plugins_layer_by_layer():
    c = replace(debug_config("sala", sequence_len=9), layers=4)
    model = build_model(c, "cpu", seed=7).double()
    model.eval()
    x = torch.randn(2, 9, c.width, dtype=torch.float64)
    cos, sin = model.cos[:, :9].double(), model.sin[:, :9].double()
    for i, block in enumerate(model.transformer.h):
        ve = model.value_embeds[str(i)](torch.randint(c.vocab_size, (2, 9))) if str(i) in model.value_embeds else None
        ve = ve.double() if ve is not None else None
        window = (9, 0)
        actual = block.attn(x, ve, (cos, sin), window, None)
        if sala_sparse_layer(i):
            pure = InfLLMV2Mixer(c, i, use_rope=False, output_gate=True).double()
        else:
            pure = LightningMixer(c, i).double()
        pure.load_state_dict(block.attn.state_dict())
        expected = pure(x, ve, (cos, sin), window, None)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_shell_contract_gradients_reach_every_parameter():
    c = debug_config("sala")
    model = build_model(c, "cpu", seed=1)
    model.train(); model.set_training_stage(0)
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(std=.03)
            block.mlp.c_proj.weight.normal_(std=.03)
    ids = torch.randint(c.vocab_size, (2, c.sequence_len))
    loss = model(ids, ids)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_sparse_layers_share_the_sparse_hyperparameters():
    c = candidate_config("sala")
    assert c.option("block_size") == 64 and c.option("n_init") == 1 and c.option("n_local") == 4 and c.option("n_topk") == 4


def test_check_rejects_bad_options():
    with pytest.raises(ValueError):
        replace(candidate_config("sala"), options={"block_size": 64, "n_init": 0, "n_local": 4, "n_topk": 4})


def test_cost_audit_counts_ledger_operators_only():
    c = debug_config("sala")
    report = audit_graph(c)
    assert not report["unknown"]
    assert report["phases"]["forward"] > 0 and report["phases"]["backward"] > 0

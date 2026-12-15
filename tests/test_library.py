"""Exercise the same public API from the source tree and from an installed wheel."""

import json

import pytest
import torch

from nexttransformer import library as nt
from nexttransformer.library.config import plugins
from nexttransformer.models import METHODS, build_model
from nexttransformer.models.config import debug_config


def test_registry_is_namespaced_and_complete():
    dense = {f"dense/{m}" for m in METHODS}
    moe = {f"moe/{m}" for m in plugins.methods()}
    assert set(nt.list_models("dense")) == dense
    assert set(nt.list_models("moe")) == moe
    assert set(nt.list_models()) == dense | moe
    assert {"dense/mhc", "moe/mhc", "moe/more", "dense/dense_full"} <= dense | moe
    with pytest.raises(ValueError, match="qualified"):
        nt.create_model("mhc")


def roundtrip(config):
    restored = nt.config_from_dict(json.loads(json.dumps(config.to_dict())))
    assert restored == config
    assert restored.fingerprint == config.fingerprint
    return restored


def check_step(model):
    ids = torch.arange(1, min(model.config.sequence_len, 16) + 2).unsqueeze(0)
    x, targets = ids[:, :-1], ids[:, 1:]
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (*x.shape, model.config.vocab_size)
    assert torch.isfinite(logits).all()
    loss = model(x, targets=targets)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    grads = {k: p.grad for k, p in model.named_parameters() if p.requires_grad}
    assert grads
    for key, grad in grads.items():
        assert grad is not None and torch.isfinite(grad).all(), key
    return logits, loss.detach(), grads


@pytest.mark.parametrize("name", nt.list_models())
def test_each_method_initializes_and_trains_offline(name):
    cfg = roundtrip(nt.create_config(name))
    model = nt.create_model(cfg)
    assert model.library_config == cfg
    if name.startswith("dense/"):
        assert not model.config.value_embeddings
        assert not any(k.isdigit() for k in model.value_embeds)
        assert not any(".ve_gate." in k for k in model.state_dict())
    check_step(model)


@pytest.mark.parametrize("name", nt.list_models("dense"))
def test_native_policy_and_memory_tables(name):
    native = nt.create_model(roundtrip(nt.create_config(name, value_embeddings="native")))
    check_step(native)
    light = nt.create_model(name)
    expected = {k: v.shape for k, v in native.state_dict().items()
                if not (k.startswith("value_embeds.") and k.split(".")[1].isdigit())
                and ".ve_gate." not in k}
    assert {k: v.shape for k, v in light.state_dict().items()} == expected
    if name in {"dense/hydra", "dense/ngram_canon_attnres"}:
        assert any(k.startswith("ngram") for k in light.value_embeds)


@pytest.mark.parametrize("name", nt.list_models())
def test_reference_configs_build_on_meta(name):
    tracks = nt.reference_tracks(name) if name.startswith("moe/") else [None]
    assert tracks
    for track in tracks:
        cfg = roundtrip(nt.reference_config(name, track=track))
        model = nt.create_model(cfg, device="meta")
        assert all(p.is_meta for p in model.parameters())
        assert model.config.method == name.split("/")[1]
        assert model.config.fingerprint == cfg.model.fingerprint
        if name == "moe/more" and track in {"d768-240tpp", "d1024-240tpp"}:
            assert cfg.model.option("groups") == {"d768-240tpp": 64, "d1024-240tpp": 16}[track]
        if name == "dense/dense_full":
            assert model.config.value_embeddings and len(model.value_embeds) == 12


def test_dense_isolation_and_equivalence_to_no_ve_control():
    cfg = debug_config("dense_full")
    original = build_model(cfg)
    assert cfg.value_embeddings and original.value_embeds
    rng = torch.get_rng_state()
    light = nt.create_model("dense/dense_full")
    native = nt.create_model("dense/dense_full", value_embeddings="native")
    assert torch.equal(torch.get_rng_state(), rng)
    assert cfg == native.config and native.config.fingerprint == cfg.fingerprint
    assert light.config.fingerprint != cfg.fingerprint
    assert light.library_config.fingerprint != native.library_config.fingerprint
    assert light.config.serialized()["value_embeddings"] is False
    assert cfg.value_embeddings and original.value_embeds and not light.value_embeds
    for left, right in [(original, native), (build_model(debug_config("mha_no_ve")), light)]:
        torch.testing.assert_close(left.state_dict(), right.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(check_step(left), check_step(right), atol=0, rtol=0)


def test_custom_sizes_and_options():
    dense = nt.create_model("dense/gqa", width=96, layers=3, heads=4, options={"kv_heads": 2})
    assert dense.config.mlp_width == 384 and dense.config.option("kv_heads") == 2
    check_step(dense)
    moe = nt.create_model("moe/baseline", width=128, routed_experts=12, top_k=3, seed=17)
    assert moe.config.width == 128 and moe.config.top_k == 3
    check_step(moe)
    clone = nt.create_model(roundtrip(moe.library_config))
    # Router statistics are mutable during a forward pass. Compare parameters only.
    torch.testing.assert_close(dict(clone.named_parameters()), dict(moe.named_parameters()), atol=0, rtol=0)


@pytest.mark.parametrize("name,kwargs", [
    ("dense/unknown", {}), ("dense/mhc", {"size": "unknown"}),
    ("dense/mhc", {"track": "d768"}), ("dense/mhc", {"scale": "formal"}),
    ("dense/mhc", {"width": None}), ("moe/more", {"options": 0}),
    ("dense/mhc", {"seed": 2**64}), ("moe/hc", {"seed": 1.2}),
    ("dense/mhc", {"heads": 0}), ("dense/huginn", {"layers": 3}),
    ("dense/hc", {"value_embeddings": "yes"}), ("moe/mhc", {"value_embeddings": False}),
    ("moe/more", {"options": {"groupz": 2}}), ("moe/more", {"top_k": 8}),
    ("moe/more", {"size": "reference", "track": "d768"}),
    ("dense/dense_full", {"size": "reference", "value_embeddings": False}),
])
def test_invalid_requests_fail_early(name, kwargs):
    with pytest.raises(ValueError):
        nt.create_config(name, **kwargs)


def test_reference_cannot_be_modified_in_place_or_passed_off_as_another_preset():
    cfg = nt.reference_config("dense/dense_full")
    with pytest.raises(TypeError):
        nt.create_model(cfg, layers=1)
    raw = cfg.to_dict()
    raw["model"]["layers"] = 1
    with pytest.raises(ValueError, match="differs"):
        nt.config_from_dict(raw)
    assert cfg.model.layers == 23

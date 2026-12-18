"""Same offline checks from a checkout or a standalone wheel with the transformers extra."""

import json
import math

import pytest
import torch

from nexttransformer import library as nt

tf = pytest.importorskip("transformers")
from nexttransformer.hf import NextTransformerCallback, NextTransformerConfig


def build(name, **options):
    config = NextTransformerConfig.from_method(name, **options)
    return tf.AutoModelForCausalLM.from_config(config)


def same(left, right):
    torch.testing.assert_close(left, right, atol=0, rtol=0)


def tokens():
    # Include an interior MoE document separator and different histories in the two rows.
    return torch.tensor([[2, 3, 5, 0, 7, 8, 9, 11], [12, 6, 14, 0, 4, 10, 2, 1]])


def gradients(module):
    return {name: p.grad for name, p in module.named_parameters() if p.requires_grad}


@pytest.mark.parametrize("name", nt.list_models())
def test_causal_lm_matches_native_training_and_eval(name):
    ref = nt.create_model(name)
    state = torch.random.get_rng_state()
    model = build(name)
    same(state, torch.random.get_rng_state())
    same(ref.state_dict(), model.native.state_dict())
    if name.startswith("dense/"):
        assert not model.native.config.value_embeddings
    x = tokens()
    labels = x.clone()
    labels[0, 2] = -100
    targets = torch.full_like(labels, -1)
    targets[:, :-1] = x[:, 1:]
    targets[0, 1] = -1
    expected = ref(x, targets=targets)
    if name.startswith("moe/") and getattr(ref, "last_aux", None) is not None:
        expected = expected + ref.last_aux
    actual = model(input_ids=x, labels=labels, attention_mask=torch.ones_like(x))
    same(actual.loss, expected)
    same(actual.logits, nt.create_model(name)(x))
    same(ref.state_dict(), model.native.state_dict())
    expected.backward()
    actual.loss.backward()
    same(gradients(ref), gradients(model.native))
    assert all(g is not None and g.isfinite().all() for g in gradients(model).values())
    model.eval()
    ref.eval()
    with torch.no_grad():
        loss, logits = model(x, labels=labels, return_dict=False)
        same(loss, ref(x, targets=targets))
        same(logits, ref(x))
        assert model(x).loss is None
        same(model(x, labels=torch.full_like(x, -100)).loss, torch.zeros(()))


@pytest.mark.parametrize("name", nt.list_models())
def test_features_reproduce_native_logits(name):
    config = tf.AutoConfig.for_model("nexttransformer", method=name)
    base = tf.AutoModel.from_config(config).eval()
    lm = tf.AutoModelForCausalLM.from_config(config).eval()
    x = tokens()
    with torch.no_grad():
        features = base(x).last_hidden_state
        assert features.shape == (*x.shape, config.hidden_size)
        logits = lm.get_output_embeddings()(features).float()
        if name.startswith("dense/"):
            logits = 15 * torch.tanh(logits[..., : config.vocab_size] / 15)
        torch.testing.assert_close(logits, lm(x).logits)
        assert not base._head()._forward_pre_hooks


@pytest.mark.parametrize("name", nt.list_models())
def test_config_round_trip_and_reference_shapes(name):
    tracks = nt.reference_tracks(name) if name.startswith("moe/") else [None]
    for track in tracks:
        config = NextTransformerConfig.from_method(name, size="reference", track=track)
        restored = NextTransformerConfig.from_dict(json.loads(config.to_json_string()))
        recipe = nt.reference_config(name, track=track)
        assert restored.to_library_config() == recipe
        model = tf.AutoModelForCausalLM.from_config(restored, device="meta")
        assert all(p.is_meta for p in model.parameters())
        assert model.native.library_config.fingerprint == recipe.fingerprint


@pytest.mark.parametrize("name", nt.list_models())
def test_padding_matches_individually_unpadded_rows(name):
    x = tokens()
    labels = x.clone()
    labels[0, 2] = -100
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0], [0, 1, 1, 1, 1, 1, 1, 1]])
    model = build(name)
    out = model(x, labels=labels, attention_mask=mask)
    first = build(name)(x[:1, :6], labels=labels[:1, :6])
    second_model = build(name)
    if name == "dense/huginn":
        second_model.native.set_row_offset(1)
    second = second_model(x[1:, 1:], labels=labels[1:, 1:])
    same(out.logits[0, :6], first.logits[0])
    same(out.logits[1, 1:], second.logits[0])
    assert not out.logits[mask == 0].any()
    same(out.loss, (4 * first.loss + 6 * second.loss) / 10)
    out.loss.backward()
    assert all(g is not None and g.isfinite().all() for g in gradients(model).values())


@pytest.mark.parametrize("name", nt.list_models())
def test_trainer_with_accumulation(name, tmp_path):
    pytest.importorskip("accelerate")
    model = build(name)
    before = model.get_output_embeddings().weight.detach().clone()
    rows = [{"input_ids": row, "labels": row} for row in tokens()]
    args = tf.TrainingArguments(
        output_dir=str(tmp_path),
        use_cpu=True,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        max_steps=1,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
        dataloader_pin_memory=False,
        optim="adamw_torch",
    )
    trainer = tf.Trainer(model=model, args=args, train_dataset=rows, callbacks=[NextTransformerCallback()])
    result = trainer.train()
    assert result.global_step == 1 and math.isfinite(result.training_loss) and result.training_loss > 0
    assert not torch.equal(before, model.get_output_embeddings().weight)
    if name.startswith("moe/"):
        for router in model.native.routers():
            assert router.beta_count == 0 and not router.load.any()
            assert router.last_load.sum() > 0
        if name == "moe/mor":
            assert model.native.pending_edges == 0
    assert not list(tmp_path.rglob("*.safetensors"))


def test_save_configuration_only(tmp_path):
    cfg = NextTransformerConfig.from_method("dense/mhc", seed=9, width=96, heads=4, value_embeddings="native")
    cfg.save_pretrained(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["config.json"]
    restored = tf.AutoConfig.from_pretrained(tmp_path, local_files_only=True)
    assert restored.to_library_config() == cfg.to_library_config()
    assert tf.AutoModelForCausalLM.from_config(restored).native.value_embeds
    with pytest.raises(ValueError, match="from_method"):
        tf.AutoConfig.for_model("nexttransformer", method="dense/mhc", width=96)
    restored.hidden_size *= 2
    with pytest.raises(ValueError, match="dimensions"):
        tf.AutoModelForCausalLM.from_config(restored)


def test_documents_are_not_treated_as_padding():
    model = build("moe/baseline").eval()
    x = tokens()
    x[1, 3:] = x[0, 3:]
    logits = model(x).logits
    same(logits[0, 3:], logits[1, 3:])
    assert model.native.config.document_token == 0


def test_reject_incompatible_inputs_before_router_updates():
    model = build("moe/mhc")
    x = tokens()
    for mask in (
        torch.tensor([[1, 0, 1, 1, 1, 1, 1, 1]]).expand_as(x),
        torch.zeros_like(x),
        torch.full_like(x, 2),
        torch.ones(8),
    ):
        with pytest.raises(ValueError, match="attention_mask"):
            model(x, attention_mask=mask)
    with pytest.raises(ValueError, match="labels"):
        model(x, labels=x - 1)
    with pytest.raises(ValueError, match="context"):
        model(x.repeat(1, 10))
    with pytest.raises(ValueError, match="caching"):
        model(x, use_cache=True)
    assert all(r.beta_count == 0 for r in model.native.routers())


@pytest.mark.parametrize("name", nt.list_models("dense"))
def test_native_ve_is_opt_in(name):
    config = NextTransformerConfig.from_method(name, value_embeddings="native")
    model = tf.AutoModelForCausalLM.from_config(config)
    ref = nt.create_model(name, value_embeddings="native")
    same(ref.state_dict(), model.native.state_dict())
    same(ref(tokens()), model(tokens()).logits)


def test_step_state_and_router_balancing():
    from types import SimpleNamespace

    callback = NextTransformerCallback()
    sparse = build("dense/dsa")
    callback.on_step_begin(None, SimpleNamespace(global_step=513), None, sparse)
    assert sparse.native.optimizer_step == 513
    assert not sparse.native.transformer.h[0].attn.in_burnin
    moe = build("moe/baseline")
    x = tokens()
    for row in x.split(1):
        moe(row, labels=row).loss.backward()
    routers = moe.native.routers()
    assert routers
    for r in routers:
        assert r.beta_count > 0
    values = [r.beta_sum / r.beta_count for r in routers]
    callback.on_pre_optimizer_step(None, None, None, moe)
    for r, v in zip(routers, values):
        same(r.bias, -v + v.mean())
        assert not r.load.any() and not r.beta_sum.any() and r.beta_count == 0


def test_hub_discovery_never_installs_or_imports_methods(monkeypatch, tmp_path):
    import huggingface_hub

    seen = []
    path = tmp_path / "catalog.json"
    payload = {"schema": 1, "version": "9.0.0", "methods": {"dense/future": {}, "moe/new": {}}}
    path.write_text(json.dumps(payload))

    def get_file(**kwargs):
        seen.append(kwargs)
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", get_file)
    local = nt.list_models()
    assert not seen
    assert nt.list_models("dense", source="hub") == ["dense/future"]
    assert seen[0]["filename"] == "methods.json" and seen[0]["token"] is False
    assert nt.hub_catalog(version="9.0.0", local_files_only=True) == payload
    assert seen[1]["filename"] == "versions/9.0.0.json" and seen[1]["local_files_only"]
    with pytest.raises(ValueError):
        nt.hub_catalog(version="../unknown")
    with pytest.raises(ValueError):
        nt.hub_catalog(version="1.0.0")
    with pytest.raises(ValueError):
        nt.list_models(source="anything")
    with pytest.raises(ValueError, match="unknown model"):
        nt.create_model("dense/future")
    assert local == nt.list_models() and len(seen) == 3

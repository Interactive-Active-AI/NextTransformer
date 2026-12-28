"""The public long-budget profiles, their admissions, and the first d768 run schema."""
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from moe import audit, compute, data, plugins, spec, train
from moe.budgets import ACTIVE_TRUNK_PARAMS, D768_LAUNCH_PROTOCOL
from moe.model import build_model


@pytest.mark.parametrize("name,steps,tokens,warmup,core", [
    ("d768", 53_686, 14_073_462_784, 536, (12_726, 25_451, 38_177, 53_686)),
    ("d1024", 64_973, 34_064_564_224, 649, (16_162, 32_325, 48_487, 64_973)),
])
def test_240tpp_budgets(name, steps, tokens, warmup, core):
    parent, track = spec.track(name), spec.track(name + "-240tpp")
    params = compute.parameters(plugins.config_for("baseline", track.name))["active_non_embedding"]
    assert params == ACTIVE_TRUNK_PARAMS[name]
    assert abs(track.total_tokens - 240 * params) <= track.tokens_per_update // 2
    assert (track.updates, track.total_tokens, track.warmup_steps, track.core_steps) == (steps, tokens, warmup, core)
    assert data.needed_tokens([track.name]) == tokens + 1
    assert track.marin_budget_flops is None and track.marin_tokens_per_second is None
    changed = {k for k, v in asdict(parent).items() if asdict(track)[k] != v}
    assert changed == {"name", "marin_run", "updates", "core_steps", "marin_budget_flops", "marin_tokens_per_second"}


@pytest.mark.parametrize("track_name,method", [
    ("d768-240tpp", "baseline"), ("d768-240tpp", "hc"), ("d768-240tpp", "mhc"),
    ("d768-240tpp", "simplehc"), ("d768-240tpp", "ihc"),
    ("d1024-240tpp", "baseline"), ("d1024-240tpp", "hc"), ("d1024-240tpp", "mhc"),
    ("d1024-240tpp", "simplehc"), ("d1024-240tpp", "ihc"),
])
def test_240tpp_config_is_admitted(track_name, method):
    track = spec.track(track_name)
    config, calibration = spec.load_config(spec.config_path(method, track_name))
    assert config == plugins.config_for(method, track_name)
    record = train.formal_checks(config, calibration, None, SimpleNamespace(smoke_steps=None), 8, track)
    assert (record["model_hash"], record["track"], record["method"]) == (config.fingerprint, track_name, method)
    assert calibration["source_sha256"] == record["source"]["sha256"]
    assert record["training_flops"] == calibration["flops_per_token"] * track.total_tokens
    assert abs(calibration["relative_gap"]) <= spec.PROTOCOL.preflight_tolerance


@pytest.mark.parametrize("track_name", ["d768-240tpp", "d1024-240tpp"])
@pytest.mark.parametrize("method,parameter", [
    ("hc", "attn_connection.dynamic_alpha"),
    ("mhc", "attn_connection.projection"),
    ("simplehc", "gates.projection"),
    ("ihc", "attn_mapping.projection"),
    ("more", "attn_mapping.correction.v_read"),
])
def test_residual_plugins_train(track_name, method, parameter):
    config = plugins.config_for(method, track_name, debug=True)
    model = build_model(config, "cpu")
    tokens = torch.randint(0, config.vocab_size, (config.qb_group_rows, 16))
    loss = model(tokens, tokens.roll(-1, dims=1))
    loss.backward()
    assert torch.isfinite(loss)
    weights = model.blocks[0].get_parameter(parameter)
    assert weights.grad is not None and torch.isfinite(weights.grad).all() and torch.count_nonzero(weights.grad)


def test_audit_preserves_the_initial_d768_run_identity(tmp_path):
    track = spec.track("d768-240tpp")
    launch_hash = "c2d1a34d01c39433efcc5cc0cd8e9003854abe425920d91be218504ec286678e"
    assert D768_LAUNCH_PROTOCOL.fingerprint == launch_hash
    run = dict(track=track.name, track_hash=track.fingerprint, protocol_hash=launch_hash, formal=True)
    (tmp_path / "run.json").write_text(json.dumps(run))
    (tmp_path / "metrics.jsonl").write_text("")
    problems, summary = audit.audit(tmp_path)
    assert summary["protocol_hash"] == launch_hash
    assert not any("fingerprint" in p for p in problems)
    assert not summary["passed"]  # The run has no evaluation or ledger.
    (tmp_path / "run-0001.json").write_text(json.dumps(dict(run, protocol_hash=spec.PROTOCOL.fingerprint)))
    assert any("protocol fingerprint" in p for p in audit.audit(tmp_path)[0])
    (tmp_path / "run-0001.json").unlink()
    other = spec.track("d1024-240tpp")
    (tmp_path / "run.json").write_text(json.dumps(dict(run, track=other.name, track_hash=other.fingerprint)))
    assert any("protocol fingerprint" in p for p in audit.audit(tmp_path)[0])


def test_published_moe_result_requires_matching_audit_and_complete_final_scores(tmp_path, monkeypatch):
    track_file = "d768-240tpp/baseline.json"
    config = json.loads((audit.HERE / "configs" / track_file).read_text())
    active_cost = Path(config["calibration"]["cost_record"]).relative_to("moe")
    files = [Path(section) / track_file for section in ("configs", "evidence/costs", "evidence/audits", "results")]
    for relative in {*files, active_cost}:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((audit.HERE / relative).read_bytes())
    monkeypatch.setattr(audit, "HERE", tmp_path)
    monkeypatch.setattr(audit, "AUDITS", tmp_path / "evidence/audits")
    result = tmp_path / "results" / track_file
    assert audit.check_record(result) == []

    # A new ledger fingerprint cannot certify a change in the published operator counts.
    cost_path = tmp_path / active_cost
    original_cost = cost_path.read_text()
    cost = json.loads(original_cost)
    cost["matmul_per_token"] += 1
    cost_path.write_text(json.dumps(cost))
    assert "re-audited cost proof differs from the published proof" in audit.check_record(result)
    cost_path.write_text(original_cost)

    evidence = audit.AUDITS / track_file
    original_audit = evidence.read_text()
    evidence.write_text(json.dumps({**json.loads(original_audit), "method": "hc"}))
    assert "no matching passing audit for the complete budget" in audit.check_record(result)

    evidence.write_text(original_audit)
    data = json.loads(result.read_text())
    data["final"]["centered"].pop(next(iter(data["final"]["centered"])))
    result.write_text(json.dumps(data))
    assert "invalid final MoE-CORE or full macro BPB" in audit.check_record(result)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="checks pinned host storage and CUDA streams")
def test_activation_offload_preserves_values_strides_and_gradients():
    from moe.offload import _pack, _unpack, activation_storage

    x = torch.randn(4096, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    stream = torch.cuda.Stream()
    saved = _pack(x)
    assert saved[1].is_pinned()
    with torch.cuda.stream(stream):
        restored = _unpack(saved)
    torch.cuda.current_stream().wait_stream(stream)
    assert torch.equal(restored, x) and restored.stride() == x.stride()

    view = x.transpose(0, 1)
    restored_view = _unpack(_pack(view))
    assert torch.equal(restored_view, view) and restored_view.stride() == view.stride()
    with activation_storage(True):
        loss = (x * x).float().sum()
    loss.backward()
    assert torch.equal(x.grad, x.detach() * 2)


@pytest.mark.parametrize("track_name", ["d768-240tpp", "d1024-240tpp"])
def test_curve_audit_checks_sampled_rows_and_terminal_tasks(track_name):
    track = spec.track(track_name)
    record = json.loads((audit.RESULTS / track_name / "ihc.json").read_text())
    final = record["final"]
    sources = final["val_sources"]
    samples = {name: dict(rows=128, bpb=0.75, indices=[i * src["rows"] // 128 for i in range(128)])
               for name, src in sources.items()}
    ev = {("eval" if step in track.core_steps else "val", step): dict(val=dict(sources=samples, macro_bpb=0.75))
          for step in set(track.validation_steps) | set(track.core_steps)}
    last = ev["eval", track.updates]
    last["score"] = audit.mid_core_from_centered(final["centered"])
    terminal = dict(score=final, val=dict(sources=sources))
    assert audit.check_curve_events(track, ev, terminal) == []
    ev["val", 0]["val"]["macro_bpb"] = 0.70
    assert any("mean of all six sources" in p for p in audit.check_curve_events(track, ev, terminal))
    ev["val", 0]["val"]["macro_bpb"] = 0.75
    for key in [("val", 0), ("eval", track.core_steps[0])]:
        prefix = dict(rows=128, bpb=0.75, indices=list(range(128)))
        ev[key]["val"]["sources"] = {**samples, "common_crawl": prefix}
        assert any(f"common_crawl at step {key[1]}:" in p for p in audit.check_curve_events(track, ev, terminal))
        ev[key]["val"]["sources"] = samples
    last["score"] = record["evaluations"][-1]
    assert any("terminal Mid CORE" in p for p in audit.check_curve_events(track, ev, terminal))


@pytest.mark.parametrize("track_name", ["d768-240tpp", "d1024-240tpp"])
def test_only_unchanged_historical_records_are_exempt(track_name, tmp_path, monkeypatch):
    suffix = Path(track_name) / "ihc.json"
    result = tmp_path / suffix
    result.parent.mkdir()
    result.write_bytes((audit.RESULTS / suffix).read_bytes())
    assert audit.check_record(result) == []

    evidence = tmp_path / "audits" / suffix
    evidence.parent.mkdir(parents=True)
    summary = json.loads((audit.AUDITS / suffix).read_text())
    monkeypatch.setattr(audit, "AUDITS", tmp_path / "audits")
    record = json.loads(result.read_text())
    record["validation"][0][1] += 0.01
    result.write_text(json.dumps(record))
    evidence.write_text(json.dumps(summary))
    assert any("must use" in p for p in audit.check_record(result))

    record["curve_protocol"] = summary["curve_protocol"] = audit.CURVE_PROTOCOL
    result.write_text(json.dumps(record))
    evidence.write_text(json.dumps(summary))
    assert any("terminal Mid CORE" in p for p in audit.check_record(result))
    record["evaluations"][-1].update(audit.mid_core_from_centered(record["final"]["centered"]))
    summary["curve_sha256"] = audit.curve_digest(record["validation"], record["evaluations"])
    result.write_text(json.dumps(record))
    evidence.write_text(json.dumps(summary))
    assert audit.check_record(result) == []

    record["validation"][1][1] += 0.01
    result.write_text(json.dumps(record))
    assert "training curves differ from the audited run" in audit.check_record(result)

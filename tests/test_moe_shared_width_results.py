import hashlib
import json
from pathlib import Path

import pytest

from moe import audit, compute, plugins
from moe.model import MoEConfig
from moe.spec import PROTOCOL, TRACKS


ROOT = Path(__file__).resolve().parents[1]
ACTIVE = ROOT / "moe"
ARCHIVE = ACTIVE / "experiments/routed-width-pr117/moe"
TRACK = "d768-240tpp"
METHODS = {"gated_deltanet": 1024, "gdn2": 576, "kda_plus": 576, "mamba3_siso": 512}


def load_json(path):
    return json.loads(path.read_text())


def test_previous_routed_width_archive_is_complete(monkeypatch):
    expected_names = {f"{method}.json" for method in METHODS}
    for category in ("configs", "evidence/costs", "evidence/audits", "results"):
        assert {path.name for path in (ARCHIVE / category / TRACK).glob("*.json")} == expected_names
    assert len(list(ARCHIVE.rglob("*.json"))) == 16
    monkeypatch.setattr(audit, "HERE", ARCHIVE)
    monkeypatch.setattr(audit, "AUDITS", ARCHIVE / "evidence/audits")
    monkeypatch.setattr(audit, "RESULTS", ARCHIVE / "results")
    assert audit.check() == []


@pytest.mark.parametrize("method,shared_width", METHODS.items())
def test_shared_width_record_preserves_identity_and_budget(method, shared_width):
    suffix = Path(TRACK) / f"{method}.json"
    record_path = ACTIVE / "results" / suffix
    record = load_json(record_path)
    config = load_json(ACTIVE / "configs" / suffix)
    cost = load_json(ACTIVE / "evidence/costs" / suffix)
    run_audit = load_json(ACTIVE / "evidence/audits" / suffix)
    previous = load_json(ARCHIVE / "results" / suffix)
    track = TRACKS[TRACK]

    assert cost["knob"] == plugins.declaration(method)["calibrate"] == "shared_expert_width"
    assert previous["model"]["shared_expert_width"] == track.shared_expert_width
    assert previous["model"]["expert_width"] != track.expert_width
    assert record["model"] == dict(previous["model"], expert_width=track.expert_width, shared_expert_width=shared_width)
    assert audit.check_record(record_path) == []
    assert record["model"]["method"] == record["method"] == cost["method"] == method
    assert record["model"]["expert_width"] == 384
    assert record["model"]["shared_expert_width"] == shared_width
    assert MoEConfig(**record["model"]).fingerprint == record["model_hash"]
    assert record["model_hash"] != previous["model_hash"]
    assert record["flops_per_token"] == cost["flops_per_token"] == config["calibration"]["flops_per_token"]
    assert record["tokens"] == run_audit["input_tokens"] == track.total_tokens
    assert run_audit["updates"] == track.updates
    assert abs(cost["flops_per_token"] / compute.anchor(TRACK) - 1) <= PROTOCOL.preflight_tolerance
    assert abs(run_audit["cumulative_gap"]) <= PROTOCOL.cumulative_tolerance
    source_hash = hashlib.sha256(json.dumps(cost["source"]["files"], sort_keys=True).encode()).hexdigest()
    assert source_hash == cost["source"]["sha256"] == config["calibration"]["source_sha256"]

    throughput = record["throughput"]["harness"]
    assert throughput["world_size"] == 8
    assert throughput["micro_batch"] == 4
    assert throughput["offload_activations"] is False
    assert throughput["tokens_per_second"] > 0
    assert throughput["relative_throughput"] > 0
    assert throughput["peak_memory_gib"] > 0

"""The expert-family trainer on four CPU ranks with expert parallelism: smoke run, stop and resume bitwise."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import socket

import pytest
import torch
import torch.multiprocessing as mp

from nexttransformer.scaling.expert_model import build_expert_model, load_architecture
from tests.test_data_layout import Tokenizer, shards

WORLD = 4
# Both Hybrid stages within six updates; experts split two per rank.
ARCH = load_architecture("kda-dsa-T3-L20").debug(vocab_size=64, sequence_len=16, routed_experts=8, top_k=2,
                                                burnin_steps=2)
TRAIN = dict(protocol="test", total_tokens=8 * 128, global_batch_tokens=128, val_every=2, val_tokens=64,
             final_bpb_tokens=64, checkpoint_every=2, milestone_every=4, core_every=4)


def _write_config(root):
    (root / "config.json").write_text(json.dumps({"model": asdict(ARCH), "train": TRAIN, "cost_proof": ""}))


def _rank(rank, port, root, run, argv):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(WORLD), LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE=str(WORLD),
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), CUDA_VISIBLE_DEVICES="",
                      NANOCHAT_DTYPE="float32", TORCH_COMPILE_DISABLE="1")
    torch.set_num_threads(1)
    from nexttransformer.scaling import expert_train
    expert_train.verify_resources = lambda resources, data_dir: (dict(
        data_revision="r", data_inventory_sha256="i", validation_sha256="v", tokenizer_sha256="t"), "manifest")
    expert_train.RustBPETokenizer.from_directory = staticmethod(lambda path: Tokenizer())
    expert_train.evaluate_bpb = lambda *a, **k: dict(val_bpb=1.0, forward_flops_estimate=0.0, seconds=0.0)
    # CORE sees the consolidated one-rank model: report a quantity that needs every rank's experts.
    expert_train.evaluate_core = lambda model, *a, **k: dict(
        core_metric=float(model.transformer.h[1].mlp.expert_fc.double().sum()),
        experts=model.transformer.h[1].mlp.expert_fc.shape[0], parallel=model.transformer.h[1].mlp.parallel)
    expert_train.main(["--config", str(root / "config.json"), "--output", str(root / run), "--runtime-dir",
                       str(root / "runtime"), "--resources", str(root), "--data-dir", str(root), "--micro-batch", "1",
                       "--log-every", "1", "--wandb-mode", "disabled",
                       *([] if "--core-only" in argv else ["--smoke-steps", "6"]), *argv])


def _run(root, run, *argv):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.start_processes(_rank, args=(port, root, run, argv), nprocs=WORLD, start_method="spawn")


def _events(root, run):
    lines = (root / run / "metrics.jsonl").read_text().splitlines()
    return {e["step"]: e for e in map(json.loads, lines) if e["event"] == "train"}


def _weights(root, run, step):
    directory = root / run / f"checkpoint_{step:08d}" / "node_000"
    model = torch.load(directory / "model.pt", weights_only=False)["model"]
    shards_ = [torch.load(directory / f"rank_{r:04d}.pt", weights_only=False) for r in range(WORLD)]
    return model, shards_


@pytest.mark.slow
def test_expert_parallel_run_resumes_bitwise_and_consolidates(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    shards(tmp_path)
    _write_config(tmp_path)
    _run(tmp_path, "continuous")
    _run(tmp_path, "segmented", "--stop-after", "3")
    assert json.loads((tmp_path / "segmented/run_status.json").read_text())["phase"] == "stopped"
    _run(tmp_path, "segmented", "--resume", "auto")
    assert (tmp_path / "segmented/resume_00000003.json").exists()
    expected, resumed = _events(tmp_path, "continuous"), _events(tmp_path, "segmented")
    assert expected[1]["lm_loss"] != expected[6]["lm_loss"]
    assert sorted(expected) == sorted(resumed) == [1, 2, 3, 4, 5, 6]
    assert [expected[s]["stage"] for s in range(1, 7)] == ["burnin"] * 2 + ["sparse"] * 4
    for step in expected:
        for key in ("lm_loss", "loss", "router_balance_loss", "router_z_loss", "index_loss", "grad_norm",
                    "max_violation_per_layer", "training_flops_estimate"):
            assert expected[step][key] == resumed[step][key], (step, key)
    assert all(e["index_loss"] > 0 and e["router_balance_loss"] > 0 for e in expected.values())
    a, b = _weights(tmp_path, "continuous", 6), _weights(tmp_path, "segmented", 6)
    for name in a[0]:
        assert torch.equal(a[0][name], b[0][name]), name
    for ra, rb in zip(a[1], b[1]):
        for name in ra["experts"]:
            assert torch.equal(ra["experts"][name], rb["experts"][name]), name
        assert ra["data"] == rb["data"]
    # Each rank holds its own experts; together they form the one-rank model.
    banks = [s["experts"]["transformer.h.1.mlp.expert_fc"] for s in a[1]]
    assert all(bank.shape[0] == 2 for bank in banks) and not torch.equal(banks[0], banks[1])
    # CORE after the run, from the step-4 checkpoint, on every rank's consolidated model.
    _run(tmp_path, "continuous", "--core-only")
    core = json.loads((tmp_path / "continuous/core_00000004.json").read_text())
    shards4 = _weights(tmp_path, "continuous", 4)[1]
    total = sum(float(s["experts"]["transformer.h.1.mlp.expert_fc"].double().sum()) for s in shards4)
    assert core["experts"] == ARCH.routed_experts and core["parallel"] == 1
    assert abs(core["core_metric"] - total) < 1e-9
    # Two expert groups of two ranks: resumes bitwise, and trains the same model as one group of four.
    _run(tmp_path, "pairs", "--expert-parallel", "2")
    _run(tmp_path, "pairs-segmented", "--expert-parallel", "2", "--stop-after", "3")
    _run(tmp_path, "pairs-segmented", "--expert-parallel", "2", "--resume", "auto")
    pairs, pairs_resumed = _events(tmp_path, "pairs"), _events(tmp_path, "pairs-segmented")
    for step in pairs:
        assert pairs[step]["lm_loss"] == pairs_resumed[step]["lm_loss"]
        assert pairs[step]["grad_norm"] == pairs_resumed[step]["grad_norm"]
        assert abs(pairs[step]["lm_loss"] - expected[step]["lm_loss"]) < 1e-5
    from nexttransformer.scaling.expert_checkpoint import consolidated_state
    pair_shards = _weights(tmp_path, "pairs", 6)[1]
    assert [s["experts"] is None for s in pair_shards] == [False, False, True, True]   # replicas write no banks
    paired, _ = consolidated_state(tmp_path / "pairs/checkpoint_00000006/node_000")
    for name, value in paired.items():
        if name.endswith(".expert_fc"):
            assert value.shape[0] == ARCH.routed_experts
    state, saved = consolidated_state(tmp_path / "continuous/checkpoint_00000006/node_000")
    model = build_expert_model(ARCH)
    model.load_state_dict(state, strict=True)
    assert saved["state"]["step"] == 6 and saved["expert_parallel_size"] == WORLD
    assert torch.equal(model.transformer.h[1].mlp.expert_fc[2:4], banks[1])


@pytest.mark.parametrize("family", ["kda_dsa", "looped"])
@pytest.mark.parametrize("depth", [16, 20, 28, 32])
def test_cell_configs_train_the_manifest_cell_on_its_proven_budget(family, depth):
    from nexttransformer.scaling.expert_train import check_cell, load_expert_config
    root = Path(__file__).resolve().parents[1]
    arch, train, proof_path = load_expert_config(root / f"configs/scaling/t3_{family}_l{depth}.json")
    assert arch == load_architecture(arch.cell_id)
    dense = json.loads((root / "configs/scaling/t3_dense_l20.json").read_text())["train"]
    assert {k: v for k, v in asdict(train).items() if k != "total_tokens"} == \
        {k: v for k, v in dense.items() if k != "total_tokens"}
    proof, _ = check_cell(arch, train, proof_path)
    assert proof["plan"]["tokens"] == train.total_tokens and abs(proof["plan"]["relative_error"]) < 1e-4

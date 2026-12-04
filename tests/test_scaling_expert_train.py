"""The expert-family trainer on four CPU ranks with expert parallelism: smoke run, stop and resume bitwise."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import socket
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp

from nexttransformer.scaling.expert_model import build_expert_model, load_architecture
from tests.test_data_layout import Tokenizer, same_state, shards

WORLD = 4
# Both Hybrid stages within six updates; experts split two per rank.
ARCH = load_architecture("kda-dsa-T3-L20").debug(vocab_size=64, sequence_len=16, routed_experts=8, top_k=2,
                                                burnin_steps=2)
TRAIN = dict(protocol="test", total_tokens=8 * 128, global_batch_tokens=128, val_every=2, val_tokens=64,
             final_bpb_tokens=64, checkpoint_every=2, milestone_every=4, core_every=4)


def _write_config(root):
    (root / "config.json").write_text(json.dumps({"model": asdict(ARCH), "train": TRAIN, "cost_proof": ""}))


def _rank(rank, port, root, run, argv, local_world=WORLD):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(WORLD), LOCAL_RANK=str(rank % local_world),
                      LOCAL_WORLD_SIZE=str(local_world), NODE_RANK=str(rank // local_world),
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), CUDA_VISIBLE_DEVICES="",
                      NANOCHAT_DTYPE="float32", TORCH_COMPILE_DISABLE="1")
    torch.set_num_threads(1)
    from nexttransformer.scaling import expert_train
    expert_train.verify_resources = lambda resources, data_dir: (dict(
        data_revision="r", data_inventory_sha256="i", validation_sha256="v", tokenizer_sha256="t"), "manifest")
    expert_train.RustBPETokenizer.from_directory = staticmethod(lambda path: Tokenizer())
    expert_train.evaluate_bpb_streams = lambda *a, **k: dict(val_bpb=1.0, forward_flops_estimate=0.0, seconds=0.0)
    # CORE sees the consolidated one-rank model: report a quantity that needs every rank's experts.
    expert_train.evaluate_core = lambda model, *a, **k: dict(
        core_metric=float(model.transformer.h[1].mlp.expert_fc.double().sum()),
        experts=model.transformer.h[1].mlp.expert_fc.shape[0], parallel=model.transformer.h[1].mlp.parallel)
    expert_train.main(["--config", str(root / "config.json"), "--output", str(root / run), "--runtime-dir",
                       str(root / "runtime"), "--resources", str(root), "--data-dir", str(root), "--micro-batch", "1",
                       "--log-every", "1", "--wandb-mode", "disabled",
                       *([] if "--core-only" in argv else ["--smoke-steps", "6"]), *argv])


def _run(root, run, *argv, local_world=WORLD):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.start_processes(_rank, args=(port, root, run, argv, local_world), nprocs=WORLD, start_method="spawn")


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
        same_state(ra["data"], rb["data"])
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


@pytest.mark.slow
def test_multinode_sharded_streams_resume_and_consolidate(tmp_path, monkeypatch):
    """Two simulated nodes x 2 ranks (EP=2 inside each node, 2 logical streams sharded across 4 ranks)."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    shards(tmp_path)
    _write_config(tmp_path)
    _run(tmp_path, "mn-cont", "--expert-parallel", "2", "--stream-world", "2", local_world=2)
    _run(tmp_path, "mn-seg", "--expert-parallel", "2", "--stream-world", "2", "--stop-after", "3", local_world=2)
    _run(tmp_path, "mn-seg", "--expert-parallel", "2", "--stream-world", "2", "--resume", "auto", local_world=2)
    cont, seg = _events(tmp_path, "mn-cont"), _events(tmp_path, "mn-seg")
    assert sorted(cont) == sorted(seg) == [1, 2, 3, 4, 5, 6]
    for step in cont:
        assert cont[step]["lm_loss"] == seg[step]["lm_loss"]
        assert cont[step]["grad_norm"] == seg[step]["grad_norm"]
    # Both node_000 and node_001 hold a complete copy of all experts and consolidate identically.
    from nexttransformer.scaling.expert_checkpoint import consolidated_state
    s0, _ = consolidated_state(tmp_path / "mn-cont/checkpoint_00000006/node_000")
    s1, _ = consolidated_state(tmp_path / "mn-cont/checkpoint_00000006/node_001")
    for name in s0:
        assert torch.equal(s0[name], s1[name]), name
    _run(tmp_path, "mn-cont", "--expert-parallel", "2", "--stream-world", "2", "--core-only", local_world=2)
    assert (tmp_path / "mn-cont/core_00000004.json").exists()


def _recover_core_rank(rank, port, root):
    from nexttransformer.scaling import expert_train as trainer
    from nexttransformer.scaling.config import ScalingTrainConfig
    import torch.distributed as dist

    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK="0", LOCAL_WORLD_SIZE="1",
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=2)
    tc, device = ScalingTrainConfig(**TRAIN), torch.device("cpu")
    output = root / f"host{rank}"
    final_marker = output / f"checkpoint_{tc.steps:08d}" / f"node_{rank:03d}" / "complete.json"
    for step in tc.core_steps():
        checkpoint = output / f"checkpoint_{step:08d}" / f"node_{rank:03d}"
        checkpoint.mkdir(parents=True)
        (checkpoint / "complete.json").write_text("{}")
    node_status = output / f"status.node{rank:03d}.json"
    trainer.write_run_status(output, {"phase": "training_complete", "step": tc.steps}, rank)
    if rank == 0:
        done = {"event": "core", "step": 4, "core_metric": .25}
        (output / "core_00000004.json").write_text(json.dumps(done))
        (output / "metrics.jsonl").write_text(json.dumps(done) + "\n")
        # The last result was written, but its event was interrupted.
        (output / "core_final.json").write_text("{}")

    evaluated = []
    def load_model(arch, config, directory, device):
        step = int(directory.parent.name.removeprefix("checkpoint_"))
        return SimpleNamespace(step=step), {"step": step, "core_max_tokens": 2048}

    def score(model, tokenizer, resources, device, max_per_task, *, core_max_tokens):
        assert trainer.gather(model.step) == [8, 8]
        assert core_max_tokens == 2048
        assert json.loads(node_status.read_text())["phase"] == "evaluating_core"
        evaluated.append(model.step)
        if len(evaluated) == 1:
            raise RuntimeError("interrupted CORE")
        return {"core_metric": .5}

    args = SimpleNamespace(core_max_tokens=None, resources=root)
    def run(through=tc.steps):
        trainer.evaluate_pending_core(args, ARCH, output, rank, device, None, through, tc, rank)

    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(trainer, "evaluation_model", load_model)
            patch.setattr(trainer, "evaluate_core", score)
            if rank == 1:
                final_marker.unlink()
            with pytest.raises(ValueError, match="missing on one or more nodes"):
                run(4)  # Only the earlier checkpoint exists on both nodes.
            assert json.loads(node_status.read_text())["phase"] == "evaluating_core"
            if rank == 1:
                final_marker.write_text("{}")
            with pytest.raises(RuntimeError, match="interrupted CORE"):
                run()
            assert json.loads(node_status.read_text())["phase"] == "evaluating_core"
            args.core_max_tokens = 1024
            with pytest.raises(ValueError, match="CORE length policy differs"):
                run()
            args.core_max_tokens = None
            run()
            run()
            assert evaluated == [8, 8]
            assert json.loads(node_status.read_text())["phase"] == "training_complete"
            if rank == 0:
                assert json.loads((output / "run_status.json").read_text())["phase"] == "training_complete"
                history = (output / "metrics.jsonl").read_text().splitlines()
                assert [e["step"] for e in map(json.loads, history)] == [4, 8]
    finally:
        dist.destroy_process_group()


@pytest.mark.slow
def test_partial_core_recovery_on_separate_node_disks(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_recover_core_rank, args=(port, tmp_path), nprocs=2)


def test_sharded_best_fit_stream_matches_unsharded_union_and_resumes(tmp_path):
    from nexttransformer.runtime.data import BestFitStream
    from nexttransformer.scaling.expert_train import ShardedBestFitStream
    shards(tmp_path)
    tok, dev = Tokenizer(), torch.device("cpu")
    ref = [BestFitStream(tmp_path, tok, "train", r, 2, 16) for r in range(2)]
    sharded = [ShardedBestFitStream(tmp_path, tok, "train", r, 4, 16, stream_world=2) for r in range(4)]
    for _ in range(3):
        # Each unsharded rank draws 4 rows (8 total); each sharded rank draws 2 rows (8 total).
        ref_x = [s.batch(4, dev)[0] for s in ref]
        sh_x = [s.batch(2, dev)[0] for s in sharded]
        assert torch.equal(torch.cat([sh_x[0], sh_x[2]]), ref_x[0])
        assert torch.equal(torch.cat([sh_x[1], sh_x[3]]), ref_x[1])
        assert all(s.rows == ref[0].rows // 2 for s in sharded)
    saved = [s.state_dict() for s in sharded]
    rebuilt = [ShardedBestFitStream(tmp_path, tok, "train", r, 4, 16, stream_world=2) for r in range(4)]
    for s, st in zip(rebuilt, saved):
        s.load_state_dict(st)
    for a, b in zip(sharded, rebuilt):
        xa, ya = a.batch(2, dev)
        xb, yb = b.batch(2, dev)
        assert torch.equal(xa, xb) and torch.equal(ya, yb) and a.rows == b.rows


@pytest.mark.parametrize("family", ["kda_dsa"])
@pytest.mark.parametrize("depth", [16, 20, 28, 32])
def test_cell_configs_train_the_manifest_cell_on_its_proven_budget(family, depth):
    from nexttransformer.scaling.expert_train import check_cell, config_hash, load_expert_config
    root = Path(__file__).resolve().parents[1]
    arch, train, proof_path = load_expert_config(root / f"configs/scaling/t3_{family}_l{depth}.json")
    assert arch == load_architecture(arch.cell_id)
    dense = json.loads((root / "configs/scaling/t3_dense_l20.json").read_text())["train"]
    assert {k: v for k, v in asdict(train).items() if k != "total_tokens"} == \
        {k: v for k, v in dense.items() if k != "total_tokens"}
    proof, _ = check_cell(arch, train, proof_path)
    assert proof["plan"]["tokens"] == train.total_tokens and abs(proof["plan"]["relative_error"]) < 1e-4
    published = json.loads((root / f"results/scaling/runs/{arch.cell_id}.json").read_text())
    assert published["configSha256"] == config_hash(arch, train)
    assert published["training"]["steps"] == train.steps
    assert published["training"]["inputTokens"] == train.total_tokens
    assert [p["step"] for p in published["val"]] == train.validation_steps()
    assert [p["step"] for p in published["core"]] == train.core_steps()

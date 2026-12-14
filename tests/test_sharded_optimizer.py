"""Focused unit tests for ExperimentOptimizer intra-node sharding and zero-copy Muon staging."""
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from nexttransformer.training import sharded
from nexttransformer.training.sharded import ExperimentOptimizer, _intra_node_shard_info


def _mock_all_gather(entries):
    def _fn(out, obj, group=None):
        out[:] = list(entries)
    return _fn


def test_intra_node_shard_info_fallbacks(monkeypatch):
    # Without process group initialized -> (None, 0, 1)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    assert _intra_node_shard_info(32) == (None, 0, 1)

    # Gloo backend -> falls back to default world group and caches decision
    monkeypatch.setattr(sharded, "_LOCAL_GROUP_CACHE", None)
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=object()))
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 5)
    monkeypatch.setattr(dist, "get_backend", lambda: "gloo")
    assert _intra_node_shard_info(16) == (None, 5, 16)

    # Single-node NCCL (local_world == world_size) -> default world group
    monkeypatch.setattr(sharded, "_LOCAL_GROUP_CACHE", None)
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=object()))
    monkeypatch.setattr(dist, "get_backend", lambda: "nccl")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "5")
    monkeypatch.setattr(dist, "all_gather_object", _mock_all_gather([(8, r) for r in range(8)]))
    assert _intra_node_shard_info(8) == (None, 5, 8)

    # Multi-node NCCL (world=32, local_world=8) -> creates 4 intra-node subgroups and caches them
    created = []
    gather_calls = []
    world_sentinel = object()
    monkeypatch.setattr(sharded, "_LOCAL_GROUP_CACHE", None)
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=world_sentinel))
    monkeypatch.setattr(dist, "get_rank", lambda: 11)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out, obj, group=None: (gather_calls.append(obj), out.__setitem__(slice(None), [(8, r % 8) for r in range(32)])),
    )
    monkeypatch.setattr(dist, "new_group", lambda ranks: created.append(list(ranks)) or f"pg_{ranks[0]}")

    pg, srank, sworld = _intra_node_shard_info(32)
    assert (pg, srank, sworld) == ("pg_8", 3, 8)
    assert created == [list(range(0, 8)), list(range(8, 16)), list(range(16, 24)), list(range(24, 32))]
    assert len(gather_calls) == 1

    # Second call hits cache without repeating all_gather or recreating groups
    assert _intra_node_shard_info(32) == ("pg_8", 3, 8)
    assert len(created) == 4
    assert len(gather_calls) == 1


def test_intra_node_shard_info_interleaved_local_ranks_consensus_fallback(monkeypatch):
    """Every rank (including ranks 0 and 7 whose local check would pass) must fall back together."""
    interleaved = [(4, lr) for lr in (0, 0, 1, 1, 2, 2, 3, 3)]
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda: "nccl")

    for rank, (lw, lr) in enumerate(interleaved):
        created = []
        gather_calls = []
        monkeypatch.setattr(sharded, "_LOCAL_GROUP_CACHE", None)
        monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=object()))
        monkeypatch.setattr(dist, "get_rank", lambda r=rank: r)
        monkeypatch.setenv("LOCAL_WORLD_SIZE", str(lw))
        monkeypatch.setenv("LOCAL_RANK", str(lr))
        monkeypatch.setattr(
            dist,
            "all_gather_object",
            lambda out, obj, group=None: (gather_calls.append(obj), out.__setitem__(slice(None), list(interleaved))),
        )
        monkeypatch.setattr(dist, "new_group", lambda ranks: created.append(list(ranks)))

        assert _intra_node_shard_info(8) == (None, rank, 8)
        assert created == []
        assert len(gather_calls) == 1
        # Fallback decision is cached too, so subsequent calls do not re-run the collective.
        assert _intra_node_shard_info(8) == (None, rank, 8)
        assert len(gather_calls) == 1


def test_intra_node_shard_info_inconsistent_local_world_consensus_fallback(monkeypatch):
    """Mismatched LOCAL_WORLD_SIZE across ranks forces all ranks onto the WORLD fallback."""
    entries = [(4, 0), (4, 1), (4, 2), (4, 3), (8, 4), (8, 5), (8, 6), (8, 7)]
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda: "nccl")

    for rank, (lw, lr) in enumerate(entries):
        created = []
        monkeypatch.setattr(sharded, "_LOCAL_GROUP_CACHE", None)
        monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=object()))
        monkeypatch.setattr(dist, "get_rank", lambda r=rank: r)
        monkeypatch.setenv("LOCAL_WORLD_SIZE", str(lw))
        monkeypatch.setenv("LOCAL_RANK", str(lr))
        monkeypatch.setattr(dist, "all_gather_object", _mock_all_gather(entries))
        monkeypatch.setattr(dist, "new_group", lambda ranks: created.append(list(ranks)))

        assert _intra_node_shard_info(8) == (None, rank, 8)
        assert created == []


def test_checkpoint_load_rejects_mismatched_sharding_layout_same_world(monkeypatch):
    """Same world_size with changed subgroup layout (e.g. 2x4 -> 1x8 or 1x8 -> 2x4) fails fast on load."""
    def make_opt(shard_info_tuple):
        p_adam = torch.nn.Parameter(torch.randn(128, 64))
        p_muon = [torch.nn.Parameter(torch.randn(8, 8)) for _ in range(5)]
        groups = [
            dict(kind="adamw", params=[p_adam], lr=0.01, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.01),
            dict(kind="muon", params=p_muon, lr=0.02, momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.0),
        ]
        opt = ExperimentOptimizer(groups)
        monkeypatch.setattr(opt, "_current_world_size", lambda: 8)
        monkeypatch.setattr(opt, "_shard_info", lambda ws: shard_info_tuple)
        return opt, p_adam, p_muon

    # Simulate one step saved on 2x4 (intra-node subgroup of 4 -> AdamW replicated [128, 64], Muon chunk_size=2).
    opt_2x4, p_adam_2x4, p_muon_2x4 = make_opt(("pg_0", 0, 4))
    opt_2x4.state[p_adam_2x4] = dict(
        step=1, exp_avg=torch.zeros(128, 64), exp_avg_sq=torch.zeros(128, 64)
    )
    opt_2x4.state[p_muon_2x4[0]] = dict(
        momentum_buffer=torch.zeros(2, 8, 8), second_momentum_buffer=torch.zeros(2, 8, 1)
    )
    sd_2x4 = opt_2x4.state_dict()
    assert sd_2x4["sharding_layout"] == dict(
        intra_node=True, world_size=8, shard_world=4, shard_rank=0,
        replicated_adamw_max_bytes=sharded._REPLICATED_ADAMW_MAX_BYTES,
    )

    # Restoring with the same 2x4 layout succeeds and preserves state shapes.
    opt_2x4_resume, p_adam_r, p_muon_r = make_opt(("pg_0", 0, 4))
    opt_2x4_resume.load_state_dict(sd_2x4)
    assert opt_2x4_resume.state[p_adam_r]["exp_avg"].shape == (128, 64)
    assert opt_2x4_resume.state[p_muon_r[0]]["momentum_buffer"].shape == (2, 8, 8)
    # Caller's state_dict was not mutated.
    assert "sharding_layout" in sd_2x4

    # Restoring the same-world 2x4 checkpoint on 1x8 (default WORLD) raises ValueError before mutating state.
    opt_1x8, p_adam_1x8, _ = make_opt((None, 0, 8))
    with pytest.raises(ValueError, match="sharding layout"):
        opt_1x8.load_state_dict(sd_2x4)
    assert opt_1x8.state == {}

    # Restoring on 4x2 (intra-node subgroup of 2) also raises ValueError.
    opt_4x2, _, _ = make_opt(("pg_0", 0, 2))
    with pytest.raises(ValueError, match="sharding layout"):
        opt_4x2.load_state_dict(sd_2x4)

    # Reverse direction: 1x8 checkpoint omits sharding_layout (upstream-compatible schema), and 2x4 rejects it.
    opt_1x8.state[p_adam_1x8] = dict(step=1, exp_avg=torch.zeros(16, 64), exp_avg_sq=torch.zeros(16, 64))
    sd_1x8 = opt_1x8.state_dict()
    assert "sharding_layout" not in sd_1x8
    with pytest.raises(ValueError, match="sharding layout"):
        opt_2x4_resume.load_state_dict(sd_1x8)

    # Even without sharding_layout metadata (e.g. a legacy checkpoint), shape mismatches fail fast on load.
    legacy_bad = {k: v for k, v in sd_2x4.items() if k != "sharding_layout"}
    opt_1x8_fresh, _, _ = make_opt((None, 0, 8))
    with pytest.raises(ValueError, match="AdamW exp_avg shape"):
        opt_1x8_fresh.load_state_dict(legacy_bad)

    # Legacy Muon chunk_size mismatch (2 vs 1) with valid AdamW state also fails fast on load.
    legacy_muon_bad = {
        "param_groups": sd_2x4["param_groups"],
        "state": {
            0: {"step": 1, "exp_avg": torch.zeros(16, 64), "exp_avg_sq": torch.zeros(16, 64)},
            1: sd_2x4["state"][1],
        },
    }
    with pytest.raises(ValueError, match="Muon momentum_buffer shape"):
        opt_1x8_fresh.load_state_dict(legacy_muon_bad)


def test_compute_muon_aligns_subbatches_to_world_chunk(monkeypatch):
    """Intra-node Muon splits owned params into exact upstream world_chunk sub-batches."""
    class FakeWork:
        def get_future(self):
            return self

        def wait(self):
            pass

    monkeypatch.setattr(dist, "all_gather_into_tensor", lambda *args, **kwargs: FakeWork())

    for n_params, world_size, shard_world, rank_to_expected in [
        (23, 32, 8, {0: [1, 1, 1], 7: [1, 1]}),
        (92, 32, 8, {0: [3, 3, 3, 3], 7: [3, 3, 2]}),
        (10, 8, 4, {0: [2, 2], 2: [2], 3: []}),
    ]:
        params = [torch.nn.Parameter(torch.randn(8, 8)) for _ in range(n_params)]
        for i, p in enumerate(params):
            p.grad = torch.full_like(p, float(i + 1))
        group = dict(kind="muon", params=params, lr=0.02, momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.0)
        for srank, expected_batches in rank_to_expected.items():
            opt = ExperimentOptimizer([group])
            monkeypatch.setattr(opt, "_shard_info", lambda ws, sr=srank, sw=shard_world: ("pg_0", sr, sw))
            seen = []
            monkeypatch.setattr(sharded, "muon_step_fused", lambda g, p, m, v, *a: seen.append(g.shape[0]))
            info = opt._reduce_muon(group, world_size)
            gathers = []
            opt._compute_muon(group, info, gathers, srank)
            assert seen == expected_batches, (n_params, world_size, shard_world, srank, seen, expected_batches)


def test_reduce_muon_slices_owned_and_checks_missing_grad(monkeypatch):
    params = [torch.nn.Parameter(torch.randn(8, 8)) for _ in range(5)]
    for i, p in enumerate(params):
        p.grad = torch.full_like(p, float(i + 1))
    group = dict(kind="muon", params=params, lr=0.02, momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.0)
    opt = ExperimentOptimizer([group])

    # Rank 1 of 4 owns param index [2, 3] (chunk_size = ceil(5/4) = 2)
    monkeypatch.setattr(opt, "_shard_info", lambda ws: ("pg", 1, 4))
    info = opt._reduce_muon(group, 32)
    assert info["chunk_size"] == 2
    assert info["shard_group"] == "pg"
    assert info["shard_rank"] == 1
    assert info["shard_world"] == 4
    assert info["grad_chunk"].shape == (2, 8, 8)
    assert torch.equal(info["grad_chunk"][0], params[2].grad)
    assert torch.equal(info["grad_chunk"][1], params[3].grad)

    # Rank 3 of 4 owns 0 params (5 < 6)
    monkeypatch.setattr(opt, "_shard_info", lambda ws: ("pg", 3, 4))
    info3 = opt._reduce_muon(group, 32)
    assert info3["grad_chunk"] is None

    # Missing grad raises RuntimeError
    params[2].grad = None
    monkeypatch.setattr(opt, "_shard_info", lambda ws: ("pg", 1, 4))
    with pytest.raises(RuntimeError, match="missing gradient"):
        opt._reduce_muon(group, 32)


def test_replicated_adamw_skips_allgather_under_threshold(monkeypatch):
    p_small = torch.nn.Parameter(torch.randn(16, 128))  # replicated on intra-node group
    p_huge = torch.nn.Parameter(torch.randn(16, 256))   # > custom cap -> sharded + all_gather
    p_small.grad = torch.ones_like(p_small)
    p_huge.grad = torch.full_like(p_huge, 2.0)
    group = dict(kind="adamw", params=[p_small, p_huge], lr=0.01, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.01)
    opt = ExperimentOptimizer([group])

    monkeypatch.setattr(sharded, "_REPLICATED_ADAMW_MAX_BYTES", p_small.numel() * p_small.element_size())
    monkeypatch.setattr(opt, "_shard_info", lambda ws: ("pg_0", 1, 8))

    info = opt._reduce_adamw(group, 32)
    assert info["param_infos"][p_small]["is_small"] is True
    assert info["param_infos"][p_small]["grad_slice"] is p_small.grad
    assert info["param_infos"][p_huge]["is_small"] is False
    assert info["param_infos"][p_huge]["grad_slice"].shape == (2, 256)

    order = []

    class FakeWork:
        def __init__(self, tag):
            self.tag = tag

        def get_future(self):
            return self

        def wait(self):
            order.append(f"wait:{self.tag}")

    monkeypatch.setattr(sharded, "adamw_step_fused", lambda p_slice, *args: order.append(f"adamw:{tuple(p_slice.shape)}"))
    monkeypatch.setattr(dist, "all_gather_into_tensor",
                        lambda out, inp, group=None, async_op=False: order.append(f"ag:{tuple(out.shape)}") or FakeWork("huge"))

    gathers = []
    opt._compute_adamw(group, info, gathers, 1, 32)
    # Replicated param runs immediately before Muon with zero all_gather; oversized param shards + all_gathers.
    assert order == ["adamw:(16, 128)", "adamw:(2, 256)", "ag:(16, 256)"]
    assert len(gathers) == 1
    opt._finish_gathers(gathers)
    assert order == ["adamw:(16, 128)", "adamw:(2, 256)", "ag:(16, 256)", "wait:huge"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="optimizer fused kernels run on CUDA")
def test_experiment_optimizer_single_gpu_matches_muon_adamw_bitwise():
    from nanochat.optim import MuonAdamW

    torch.manual_seed(0)
    device = torch.device("cuda", 0)
    shapes = [(64, 32), (32, 64), (32, 32)]
    p_ref = [torch.nn.Parameter(torch.randn(1024, 16, device=device, dtype=torch.bfloat16))]
    p_ref += [torch.nn.Parameter(torch.randn(s, device=device, dtype=torch.float32)) for s in shapes]
    p_cand = [torch.nn.Parameter(p.detach().clone()) for p in p_ref]

    def mk_groups(ps):
        return [
            dict(kind="adamw", params=[ps[0]], lr=0.01, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.01),
            dict(kind="muon", params=[ps[1]], lr=0.02, momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.01),
            dict(kind="muon", params=[ps[2]], lr=0.02, momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.01),
            dict(kind="muon", params=[ps[3]], lr=0.02, momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.01),
        ]

    opt_ref = MuonAdamW(mk_groups(p_ref))
    opt_cand = ExperimentOptimizer(mk_groups(p_cand))
    for step in range(3):
        gen = torch.Generator(device=device).manual_seed(100 + step)
        for pr, pc in zip(p_ref, p_cand):
            g = torch.randn(pr.shape, generator=gen, device=device, dtype=pr.dtype) * 0.05
            pr.grad = g.clone()
            pc.grad = g.clone()
        with torch._dynamo.config.patch(recompile_limit=64), torch._inductor.config.patch(
                {"triton.autotune_pointwise": False, "triton.coalesce_tiling_analysis": False,
                 "dynamic_scale_rblock": False}):
            opt_ref.step()
        opt_cand.step()
    for pr, pc in zip(p_ref, p_cand):
        assert torch.equal(pr, pc)


def test_init_resolves_layout_once_so_state_dict_is_local(monkeypatch):
    """ExperimentOptimizer.__init__ caches the subgroup decision so state_dict/load_state_dict do no collective."""
    gather_calls = []
    world_sentinel = object()
    monkeypatch.setattr(sharded, "_LOCAL_GROUP_CACHE", None)
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=world_sentinel))
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(dist, "get_rank", lambda: 2)
    monkeypatch.setattr(dist, "get_backend", lambda: "nccl")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_RANK", "2")
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out, obj, group=None: (
            gather_calls.append(obj),
            out.__setitem__(slice(None), [(4, r % 4) for r in range(8)]),
        ),
    )
    monkeypatch.setattr(dist, "new_group", lambda ranks: f"pg_{ranks[0]}")

    p = torch.nn.Parameter(torch.randn(16, 16))
    group = dict(kind="adamw", params=[p], lr=0.01, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.0)
    opt = ExperimentOptimizer([group])
    assert len(gather_calls) == 1

    # Fail if state_dict() or load_state_dict() ever attempts a collective again.
    monkeypatch.setattr(
        dist, "all_gather_object",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected collective in state_dict/load_state_dict")),
    )
    sd = opt.state_dict()
    assert sd["sharding_layout"]["shard_world"] == 4
    opt.load_state_dict(sd)


def test_checkpoint_load_rejects_incomplete_or_malformed_state(monkeypatch):
    """Missing moment keys, non-tensors, mismatched group metadata, and orphan state PIDs fail fast."""
    p_adam = torch.nn.Parameter(torch.randn(128, 64))
    p_muon = [torch.nn.Parameter(torch.randn(8, 8)) for _ in range(4)]
    groups = [
        dict(kind="adamw", params=[p_adam], parameter_names=["wte"], lr=0.01, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.0),
        dict(kind="muon", params=p_muon, parameter_names=[f"m{i}" for i in range(4)], lr=0.02, momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.0),
    ]
    opt = ExperimentOptimizer(groups)
    monkeypatch.setattr(opt, "_current_world_size", lambda: 1)
    monkeypatch.setattr(opt, "_shard_info", lambda ws: (None, 0, 1))
    opt.state[p_adam] = dict(step=1, exp_avg=torch.zeros(128, 64), exp_avg_sq=torch.zeros(128, 64))
    opt.state[p_muon[0]] = dict(momentum_buffer=torch.zeros(4, 8, 8), second_momentum_buffer=torch.zeros(4, 8, 1))
    valid_sd = opt.state_dict()

    def fresh_opt():
        o = ExperimentOptimizer(groups)
        monkeypatch.setattr(o, "_current_world_size", lambda: 1)
        monkeypatch.setattr(o, "_shard_info", lambda ws: (None, 0, 1))
        return o

    # Missing Muon second_momentum_buffer must fail instead of silently re-initializing to zero.
    missing_v = {
        "param_groups": valid_sd["param_groups"],
        "state": {0: valid_sd["state"][0], 1: {"momentum_buffer": torch.zeros(4, 8, 8)}},
    }
    with pytest.raises(ValueError, match="second_momentum_buffer"):
        fresh_opt().load_state_dict(missing_v)

    # Missing AdamW exp_avg_sq or non-tensor value must fail.
    missing_sq = {
        "param_groups": valid_sd["param_groups"],
        "state": {0: {"step": 1, "exp_avg": torch.zeros(128, 64), "exp_avg_sq": "not-a-tensor"}, 1: valid_sd["state"][1]},
    }
    with pytest.raises(ValueError, match="exp_avg_sq"):
        fresh_opt().load_state_dict(missing_sq)

    # Missing or invalid AdamW step must fail before load.
    for bad_step_st in [
        {"exp_avg": torch.zeros(128, 64), "exp_avg_sq": torch.zeros(128, 64)},
        {"step": True, "exp_avg": torch.zeros(128, 64), "exp_avg_sq": torch.zeros(128, 64)},
        {"step": -1, "exp_avg": torch.zeros(128, 64), "exp_avg_sq": torch.zeros(128, 64)},
    ]:
        with pytest.raises(ValueError, match="AdamW step"):
            fresh_opt().load_state_dict({"param_groups": valid_sd["param_groups"], "state": {0: bad_step_st, 1: valid_sd["state"][1]}})

    # Partial PID omission (missing Muon PID or missing AdamW PID) and extra orphan PID mixed with valid state must fail.
    with pytest.raises(ValueError, match="state PIDs do not match"):
        fresh_opt().load_state_dict({"param_groups": valid_sd["param_groups"], "state": {0: valid_sd["state"][0]}})
    with pytest.raises(ValueError, match="state PIDs do not match"):
        fresh_opt().load_state_dict({"param_groups": valid_sd["param_groups"], "state": {1: valid_sd["state"][1]}})
    with pytest.raises(ValueError, match="state PIDs do not match"):
        fresh_opt().load_state_dict({"param_groups": valid_sd["param_groups"], "state": {0: valid_sd["state"][0], 1: valid_sd["state"][1], 999: {"step": 1}}})

    # Mismatched or omitted parameter_names, omitted/wrong kind, flipped expert flag, and duplicate PIDs must fail.
    bad_names = {
        "param_groups": [dict(valid_sd["param_groups"][0], parameter_names=["lm_head"]), valid_sd["param_groups"][1]],
        "state": valid_sd["state"],
    }
    with pytest.raises(ValueError, match="parameter_names"):
        fresh_opt().load_state_dict(bad_names)

    missing_names = {
        "param_groups": [{k: v for k, v in valid_sd["param_groups"][0].items() if k != "parameter_names"}, valid_sd["param_groups"][1]],
        "state": valid_sd["state"],
    }
    with pytest.raises(ValueError, match="parameter_names"):
        fresh_opt().load_state_dict(missing_names)

    bad_kind = {
        "param_groups": [dict(valid_sd["param_groups"][0], kind="muon"), valid_sd["param_groups"][1]],
        "state": valid_sd["state"],
    }
    with pytest.raises(ValueError, match="kind"):
        fresh_opt().load_state_dict(bad_kind)

    missing_kind = {
        "param_groups": [{k: v for k, v in valid_sd["param_groups"][0].items() if k != "kind"}, valid_sd["param_groups"][1]],
        "state": valid_sd["state"],
    }
    with pytest.raises(ValueError, match="kind"):
        fresh_opt().load_state_dict(missing_kind)

    bad_expert = {
        "param_groups": [valid_sd["param_groups"][0], dict(valid_sd["param_groups"][1], expert=True)],
        "state": valid_sd["state"],
    }
    with pytest.raises(ValueError, match="expert flag"):
        fresh_opt().load_state_dict(bad_expert)

    dup_pids = {
        "param_groups": [dict(valid_sd["param_groups"][0], params=[0]), dict(valid_sd["param_groups"][1], params=[0, 2, 3, 4])],
        "state": valid_sd["state"],
    }
    with pytest.raises(ValueError, match="duplicate parameter IDs"):
        fresh_opt().load_state_dict(dup_pids)

    # Non-empty state with bogus PIDs not matching any group must fail.
    orphan = {"param_groups": valid_sd["param_groups"], "state": {999: {"step": 1}}}
    with pytest.raises(ValueError, match="do not match"):
        fresh_opt().load_state_dict(orphan)


def test_expert_optimizer_checkpoint_round_trip_and_replica_mismatch(monkeypatch):
    """ExpertOptimizer 3D expert banks validate against flattened (chunk, m, n) shapes and reject replica mismatches."""
    from nexttransformer.scaling.expert_optimizer import ExpertOptimizer

    banks = [torch.nn.Parameter(torch.randn(4, 6, 10)) for _ in range(3)]
    group = dict(kind="muon", expert=True, params=banks, lr=0.02, initial_lr=0.02,
                 momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.1, initial_weight_decay=0.1)
    opt = ExpertOptimizer([group])
    for b in banks:
        b.grad = torch.randn_like(b)
    opt.step()
    sd = opt.state_dict()
    assert sd["state"][0]["momentum_buffer"].shape == (12, 6, 10)
    assert sd["state"][0]["second_momentum_buffer"].shape == (12, 1, 10)

    # Single-replica round-trip succeeds cleanly.
    restored = ExpertOptimizer([dict(group, params=[torch.nn.Parameter(b.detach().clone()) for b in banks])])
    restored.load_state_dict(sd)
    assert torch.equal(restored.state[restored.param_groups[0]["params"][0]]["momentum_buffer"],
                       sd["state"][0]["momentum_buffer"])

    # Loading a 1-replica checkpoint (chunk=12) onto a 2-replica ExpertOptimizer (chunk=6) fails fast.
    fake_rg = object()
    monkeypatch.setattr(dist, "get_world_size", lambda g=None: 2 if g is fake_rg else 1)
    monkeypatch.setattr(dist, "get_rank", lambda g=None: 0)
    opt_2rep = ExpertOptimizer([dict(group, params=[torch.nn.Parameter(b.detach().clone()) for b in banks])],
                               replica_group=fake_rg)
    with pytest.raises(ValueError, match="Muon momentum_buffer shape"):
        opt_2rep.load_state_dict(sd)
    assert opt_2rep.state == {}

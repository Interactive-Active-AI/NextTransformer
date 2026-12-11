"""Focused unit tests for ExperimentOptimizer intra-node sharding and zero-copy Muon staging."""
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from nexttransformer.training import sharded
from nexttransformer.training.sharded import ExperimentOptimizer, _intra_node_shard_info


def test_intra_node_shard_info_fallbacks(monkeypatch):
    # Without process group initialized -> (None, 0, 1)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    assert _intra_node_shard_info(32) == (None, 0, 1)

    # Gloo backend -> falls back to default world group
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 5)
    monkeypatch.setattr(dist, "get_backend", lambda: "gloo")
    assert _intra_node_shard_info(16) == (None, 5, 16)

    # Single-node NCCL (local_world == world_size) -> default world group
    monkeypatch.setattr(dist, "get_backend", lambda: "nccl")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "5")
    assert _intra_node_shard_info(8) == (None, 5, 8)

    # Multi-node NCCL (world=32, local_world=8) -> creates 4 intra-node subgroups and caches them
    created = []
    world_sentinel = object()
    monkeypatch.setattr(sharded, "_LOCAL_GROUP_CACHE", None)
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=world_sentinel))
    monkeypatch.setattr(dist, "get_rank", lambda: 11)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setattr(dist, "new_group", lambda ranks: created.append(list(ranks)) or f"pg_{ranks[0]}")

    pg, srank, sworld = _intra_node_shard_info(32)
    assert (pg, srank, sworld) == ("pg_8", 3, 8)
    assert created == [list(range(0, 8)), list(range(8, 16)), list(range(16, 24)), list(range(24, 32))]

    # Second call hits cache without recreating groups
    assert _intra_node_shard_info(32) == ("pg_8", 3, 8)
    assert len(created) == 4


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


def test_replicated_deferred_adamw_overlaps_muon_gathers(monkeypatch):
    p_small = torch.nn.Parameter(torch.randn(16, 128))  # 8 KB -> replicated on intra-node group
    p_huge = torch.nn.Parameter(torch.randn(16, 256))   # > custom cap -> sharded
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
    monkeypatch.setattr(dist, "all_gather_into_tensor", lambda out, inp, group=None, async_op=False: FakeWork("huge"))

    gathers = []
    opt._compute_adamw(group, info, gathers, 1, 32)
    # Only the sharded param ran during _compute_adamw; the replicated param is deferred to _finish_gathers.
    assert order == ["adamw:(2, 256)"]
    # Simulate an in-flight Muon gather appended after _compute_adamw.
    gathers.append(dict(future=FakeWork("muon"), params=None))

    opt._finish_gathers(gathers)
    # Deferred replicated AdamW runs BEFORE waiting on any gather futures.
    assert order == ["adamw:(2, 256)", "adamw:(16, 128)", "wait:huge", "wait:muon"]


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

"""Expert parallelism on CPU: four Gloo ranks, each holding a quarter of the experts, against one rank holding all."""
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 4


def _spawn(target, *args):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.start_processes(target, args=(port, *args), nprocs=WORLD, start_method="spawn")


def _init(rank, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), CUDA_VISIBLE_DEVICES="",
                      NANOCHAT_DTYPE="float32", TORCH_COMPILE_DISABLE="1")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    return dist.new_group(list(range(WORLD)))


def _layer_rank(rank, port, path):
    from nexttransformer.scaling.expert_model import ExpertArchitecture, RoutedExperts
    group = _init(rank, port)
    arch = ExpertArchitecture(family="moe", layers=3, width=32, heads=2, routed_experts=16, top_k=4, expert_width=8)
    full, parallel = RoutedExperts(arch, 2), RoutedExperts(arch, 2, group)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in full.parameters():
            p.copy_(torch.randn(p.shape, generator=generator) * .3)
        for name, p in parallel.named_parameters():
            source = dict(full.named_parameters())[name]
            p.copy_(source[parallel.first:parallel.first + parallel.local] if name.startswith("expert_") else source)
    # Rank 3 holds a single token, so some experts receive nothing and some exchanges are empty.
    sizes = [7, 5, 6, 1]
    inputs = [torch.randn(1, n, arch.width, generator=generator) for n in sizes]
    upstream = [torch.randn(1, n, arch.width, generator=generator) for n in sizes]
    reference_in = torch.cat(inputs, 1).requires_grad_()
    expected = full(reference_in)
    (expected * torch.cat(upstream, 1)).sum().backward()
    mine = inputs[rank].clone().requires_grad_()
    out = parallel(mine)
    (out * upstream[rank]).sum().backward()
    start = sum(sizes[:rank])
    # Errors relative to the reference's magnitude: sums over ranks and experts round differently.
    relative = lambda a, b: ((a - b).abs().max() / b.abs().max().clamp_min(1.)).detach()
    errors = dict(output=relative(out, expected[:, start:start + sizes[rank]]),
                  input=relative(mine.grad, reference_in.grad[:, start:start + sizes[rank]]))
    for name in ("expert_fc", "expert_proj"):
        mine_grad = getattr(parallel, name).grad
        ref = getattr(full, name).grad[parallel.first:parallel.first + parallel.local]
        errors[name] = relative(mine_grad, ref)
    for name, p in parallel.named_parameters():
        if not name.startswith("expert_"):
            total = p.grad.clone()
            dist.all_reduce(total)
            errors[name] = relative(total, dict(full.named_parameters())[name].grad)
    load = parallel.last_load.clone()
    dist.all_reduce(load)
    errors["load"] = (load - torch.bincount(full.route(reference_in.flatten(0, 1))[2].flatten(), minlength=16)).abs().max()
    if rank == 0:
        torch.save({k: float(v) for k, v in errors.items()}, path)
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.slow
def test_expert_parallel_layer_matches_one_rank_with_every_expert(tmp_path):
    _spawn(_layer_rank, str(tmp_path / "errors.pt"))
    errors = torch.load(tmp_path / "errors.pt")
    assert errors and all(v < 1e-5 for v in errors.values()), errors


def _model_rank(rank, port, path):
    from nexttransformer.scaling.expert_model import build_expert_model, load_architecture, parameter_counts
    group = _init(rank, port)
    arch = load_architecture("kda-dsa-T3-L20").debug(routed_experts=8, top_k=2)
    full, parallel = build_expert_model(arch), build_expert_model(arch, expert_group=group)
    errors = {}
    full_params = dict(full.named_parameters())
    for name, p in parallel.named_parameters():
        ref = full_params[name]
        if name.endswith((".expert_fc", ".expert_proj")):
            module = parallel.get_submodule(name.rsplit(".", 1)[0])
            ref = ref[module.first:module.first + module.local]
        errors["init/" + name] = (p - ref).abs().max()
    errors["counts"] = float(parameter_counts(parallel) != parameter_counts(full))
    generator = torch.Generator().manual_seed(100 + rank)
    tokens = torch.randint(arch.vocab_size, (2, arch.sequence_len + 1), generator=generator)
    for step in (0, arch.burnin_steps):
        for model in (full, parallel):
            model.zero_grad(set_to_none=True)
            model.set_step(step)
            model(tokens[:, :-1], tokens[:, 1:]).backward()
        losses = torch.stack([full.last_terms["lm_loss"], parallel.last_terms["lm_loss"]])
        errors[f"loss/{step}"] = (losses[0] - losses[1]).abs()
        # The trainer averages replicated gradients and divides expert gradients by the group size.
        for name, p in parallel.named_parameters():
            ref = full_params[name].grad.clone()
            dist.all_reduce(ref)
            ref /= WORLD
            if name.endswith((".expert_fc", ".expert_proj")):
                module = parallel.get_submodule(name.rsplit(".", 1)[0])
                errors[f"grad/{step}/{name}"] = (p.grad / WORLD - ref[module.first:module.first + module.local]).abs().max()
            else:
                mine = p.grad.clone()
                dist.all_reduce(mine)
                errors[f"grad/{step}/{name}"] = (mine / WORLD - ref).abs().max()
    gathered = [None] * WORLD
    dist.all_gather_object(gathered, {k: float(v) for k, v in errors.items()})
    if rank == 0:
        torch.save(gathered, path)
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.slow
def test_expert_parallel_hybrid_model_matches_one_rank_in_both_dsa_stages(tmp_path):
    _spawn(_model_rank, str(tmp_path / "errors.pt"))
    for rank, errors in enumerate(torch.load(tmp_path / "errors.pt")):
        assert all(v == 0 for k, v in errors.items() if k.startswith("init/") or k == "counts"), rank
        bad = {k: v for k, v in errors.items() if v > 2e-5}
        assert not bad, (rank, bad)


def _replica_rank(rank, port, path):
    from nexttransformer.scaling.expert_model import build_expert_model, load_architecture
    from nexttransformer.scaling.expert_optimizer import synchronize_gradients
    _init(rank, port)
    # Two expert groups of two ranks each; ranks r and r+2 hold the same experts.
    groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
    replicas = [dist.new_group([0, 2]), dist.new_group([1, 3])]
    arch = load_architecture("looped-T3-L20").debug(routed_experts=8, top_k=2)
    full, parallel = build_expert_model(arch), build_expert_model(arch, expert_group=groups[rank // 2])
    tokens = torch.randint(arch.vocab_size, (2, arch.sequence_len + 1), generator=torch.Generator().manual_seed(rank))
    for model in (full, parallel):
        model(tokens[:, :-1], tokens[:, 1:]).backward()
    synchronize_gradients(full, None, None, dist.group.WORLD)        # every rank holds every expert
    synchronize_gradients(parallel, None, groups[rank // 2], replicas[rank % 2])
    reference = dict(full.named_parameters())
    errors = {}
    for name, p in parallel.named_parameters():
        ref = reference[name].grad
        if name.endswith((".expert_fc", ".expert_proj")):
            module = parallel.get_submodule(name.rsplit(".", 1)[0])
            ref = ref[module.first:module.first + module.local]
        errors[name] = float((p.grad - ref).abs().max() / ref.abs().max().clamp_min(1e-12))
    gathered = [None] * WORLD
    dist.all_gather_object(gathered, errors)
    if rank == 0:
        torch.save(gathered, path)
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.slow
def test_replicated_expert_groups_give_the_gradient_of_the_mean_loss(tmp_path):
    _spawn(_replica_rank, str(tmp_path / "errors.pt"))
    for rank, errors in enumerate(torch.load(tmp_path / "errors.pt")):
        bad = {k: v for k, v in errors.items() if v > 1e-5}
        assert not bad, (rank, bad)


def _sharded_muon_rank(rank, port, path):
    from nexttransformer.scaling.expert_optimizer import ExpertOptimizer
    _init(rank, port)
    group = dict(kind="muon", lr=.02, initial_lr=.02, momentum=.95, ns_steps=5, beta2=.9, weight_decay=.1,
                 initial_weight_decay=.1)
    # Three banks of five matrices: 15 matrices over four replicas, so the last share is short.
    generator = torch.Generator().manual_seed(0)
    start = [torch.randn(5, 6, 10, generator=generator) for _ in range(3)]
    grads = [[torch.randn(5, 6, 10, generator=generator) for _ in range(3)] for _ in range(3)]
    sharded = [torch.nn.Parameter(t.clone()) for t in start]
    single = [torch.nn.Parameter(t.clone()) for t in start]
    optimizers = (ExpertOptimizer([dict(group, params=sharded, expert=True)], dist.group.WORLD),
                  ExpertOptimizer([dict(group, params=single, expert=True)]))
    for step in grads:
        for params, optimizer in zip((sharded, single), optimizers):
            for p, g in zip(params, step):
                p.grad = g.clone()
            optimizer.step()
    equal = all(torch.equal(a, b) for a, b in zip(sharded, single))
    state = optimizers[0].state[sharded[0]]["momentum_buffer"].shape[0]
    gathered = [None] * WORLD
    dist.all_gather_object(gathered, (equal, state))
    if rank == 0:
        torch.save(gathered, path)
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.slow
def test_replicas_share_the_expert_muon_update(tmp_path):
    _spawn(_sharded_muon_rank, str(tmp_path / "result.pt"))
    results = torch.load(tmp_path / "result.pt")
    assert all(equal for equal, _ in results)
    assert all(size == 4 for _, size in results)     # ceil(15 / 4) matrices of state per replica

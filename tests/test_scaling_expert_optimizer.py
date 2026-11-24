"""Optimizer groups of the T3 expert-family models, and Muon on expert banks."""
import math

import pytest
import torch

from nanochat.optim import MuonAdamW
from nexttransformer.native.optimizer import D12_SCALING_PARAMS
from nexttransformer.scaling.config import ScalingTrainConfig
from nexttransformer.scaling.expert_model import build_expert_model, load_architecture, parameter_counts
from nexttransformer.scaling.expert_optimizer import (ExpertOptimizer, build_optimizer, logical_parameters,
                                                      parameter_groups)

CONFIG = ScalingTrainConfig(protocol="test", total_tokens=4 * 1048576, global_batch_tokens=1048576)


def owner(groups, name):
    return next(g for g in groups if name in g["parameter_names"])


@pytest.mark.parametrize("cell", ["moe-T3-L20", "looped-T3-L20", "kda-dsa-T3-L20"])
def test_every_parameter_has_one_group_of_the_right_kind(cell):
    model = build_expert_model(load_architecture(cell).debug())
    groups = parameter_groups(model, CONFIG)
    names = [n for g in groups for n in g["parameter_names"]]
    assert sorted(names) == sorted(n for n, _ in model.named_parameters())
    for name, p in model.named_parameters():
        group = owner(groups, name)
        if ".router." in name or ".index_" in name or name.endswith(("log_decay", "dt_bias")) \
                or any(k in name for k in (".beta_proj.", ".gate_down.", ".gate_up.", ".output_gate.")):
            assert group["kind"] == "adamw" and group["weight_decay"] == 0, name
        elif name.endswith((".expert_fc", ".expert_proj")):
            assert group["kind"] == "muon" and group["expert"], name
        elif name.startswith("transformer.h.") and p.ndim == 2:
            assert group["kind"] == "muon" and not group["expert"], name
        else:
            assert group["kind"] == "adamw", name
    decay = CONFIG.weight_decay * math.sqrt(CONFIG.global_batch_tokens / 524288) * D12_SCALING_PARAMS
    muon = [g for g in groups if g["kind"] == "muon"]
    assert all(g["weight_decay"] == g["initial_weight_decay"] == decay / logical_parameters(model) for g in muon)


def test_weight_decay_counts_stored_weights_once():
    """Looped stores its core once; capacity and the decay rule count stored weights."""
    looped = build_expert_model(load_architecture("looped-T3-L20").debug(), "meta")
    stored = sum(p.numel() for p in looped.transformer.h.parameters())
    assert logical_parameters(looped) == stored + looped.lm_head.weight.numel()
    assert parameter_counts(looped)["executed_block_active"] > 0


def test_bank_muon_equals_muon_on_each_expert_matrix():
    """A bank is a stack of independent matrices: same update as separate 2D parameters."""
    torch.manual_seed(0)
    banks = [torch.nn.Parameter(torch.randn(4, 6, 10)) for _ in range(3)]
    singles = [torch.nn.Parameter(m.detach().clone()) for bank in banks for m in bank]
    group = dict(kind="muon", lr=.02, initial_lr=.02, momentum=.95, ns_steps=5, beta2=.9, weight_decay=.1,
                 initial_weight_decay=.1)
    mine = ExpertOptimizer([dict(group, params=banks, expert=True)])
    reference = MuonAdamW([dict(group, params=singles)])
    for step in range(3):
        grads = [torch.randn(4, 6, 10) for _ in banks]
        for bank, grad in zip(banks, grads):
            bank.grad = grad.clone()
        for single, grad in zip(singles, [m for g in grads for m in g]):
            single.grad = grad.clone()
        mine.step()
        reference.step()
        torch.testing.assert_close(torch.cat([b.detach() for b in banks]), torch.stack([s.detach() for s in singles]),
                                   rtol=0, atol=0)


def test_optimizer_steps_a_hybrid_model_and_round_trips_its_state():
    arch = load_architecture("kda-dsa-T3-L20").debug()
    model = build_expert_model(arch)
    optimizer = build_optimizer(model, CONFIG)
    tokens = torch.randint(arch.vocab_size, (2, arch.sequence_len + 1), generator=torch.Generator().manual_seed(0))
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    model(tokens[:, :-1], tokens[:, 1:]).backward()
    optimizer.step()
    moved = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    # Zero-initialized output matrices see zero gradients at step 0 and keep their value; the rest move.
    assert {n for n in before if n.endswith(".expert_fc")} <= moved
    assert any(n.endswith(".router.weight") for n in moved)
    restored = build_optimizer(model, CONFIG)
    restored.load_state_dict(optimizer.state_dict())
    for (a, b) in zip(optimizer.state.values(), restored.state.values()):
        for key in a:
            assert torch.equal(a[key], b[key]) if torch.is_tensor(a[key]) else a[key] == b[key]

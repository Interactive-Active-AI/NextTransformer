"""Regression checks for shared blocks and logical attention depth."""
from contextlib import ExitStack
from dataclasses import replace

import torch

from moe.loop_probe import route_overlap
from moe.model import build_model
from moe.plugins import config_for


def tiny(method):
    return replace(config_for(method, "d768-240tpp", debug=True), layers=8)


def test_shared_gradients_match_eight_untied_layers():
    c = tiny("looped_moe")
    shared = build_model(c)
    full = build_model(tiny("baseline"))
    weights = shared.state_dict()
    for i, b in enumerate(full.blocks):
        b.load_state_dict(shared.blocks[i % 4].state_dict())
    full.load_state_dict({k: v for k, v in weights.items() if not k.startswith("blocks.")}, strict=False)
    ids = torch.randint(0, c.vocab_size, (1, 19))
    torch.testing.assert_close(shared(ids), full(ids))
    for m in (shared, full):
        m(ids, ids).backward()
    torch.testing.assert_close(shared.blocks[0].attn.q.weight.grad,
                               full.blocks[0].attn.q.weight.grad + full.blocks[4].attn.q.weight.grad)
    assert len(shared.routers()) == 4
    assert all(r.beta_count.item() == 4 for r in shared.routers())  # two forwards, two passes each
    calls = []
    with ExitStack() as hooks:
        for b in shared.blocks:
            handle = b.attn.register_forward_hook(lambda module, args, output: calls.append(module.long))
            hooks.callback(handle.remove)
        shared(ids)
    assert calls == [False, False, False, True] * 2


def test_checkpoint_and_routing_probe():
    c = tiny("looped_moe")
    model = build_model(c).eval()
    ids = torch.randint(0, c.vocab_size, (1, 25))
    stats = route_overlap(model, ids)
    assert len(stats["counts_by_shared_experts"]) == 4
    assert all(len(hist) == c.top_k + 1 and sum(hist) == ids.numel()
               for hist in stats["counts_by_shared_experts"])
    assert all(r.beta_count.item() == 0 for r in model.routers())
    restored = build_model(c, initialize=False).eval()
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(model(ids), restored(ids))

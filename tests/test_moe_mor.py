from dataclasses import replace

import torch

from moe import compute
from moe.model import build_model
from moe.plugins import config_for, module


def tiny():
    return replace(config_for("mor", "d768-240tpp", debug=True), layers=8)


def test_actual_visits_cost_gradient_and_resume():
    torch.manual_seed(42)
    c = tiny()
    lm = build_model(c)
    visits = []
    handle = lm.blocks[2].register_forward_pre_hook(lambda m, args: visits.append(args[0].size(1)))
    ids = torch.randint(0, c.vocab_size, (2, c.sequence_len))
    with compute.charged_attention():
        def objective():
            loss = lm(ids, ids)
            (loss + lm.last_aux).backward()
        actual = compute._count(objective) / ids.numel()
    handle.remove()
    assert visits == [64, 43, 21]
    assert all(g.router.weight.grad.abs().sum() > 0 for g in lm.depth_gates)
    assert lm.blocks[2].ffn.router.beta_count == 6
    cost = lm.measure_cost(c, tokens=8, seed=0)
    assert actual == cost["matmul_per_token"]
    assert lm.pending_edges > 0
    lm.finish_compute_update(1)
    average = lm.cumulative_flops(ids.numel(), cost) / ids.numel()
    assert cost["minimum_flops_per_token"] <= average <= cost["flops_per_token"]
    replica = build_model(c)
    replica.load_state_dict(lm.state_dict())
    assert replica.training_edges == lm.training_edges and replica.pending_edges == 0


def test_prefix_and_document_independence_at_eval():
    torch.manual_seed(42)
    c = tiny()
    lm = build_model(c).eval()
    ids = torch.randint(1, c.vocab_size, (2, 32))
    ids[:, 13] = 0
    with torch.no_grad():
        logits = lm(ids)
        # Re-scoring a prefix cannot change the routing decision of an earlier token.
        torch.testing.assert_close(logits[:, :17], lm(ids[:, :17]), atol=2e-6, rtol=1e-5)
        changed = ids.clone()
        changed[:, :13] = torch.randint(1, c.vocab_size, (2, 13))
        torch.testing.assert_close(lm(changed)[:, 13:], logits[:, 13:], atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(lm(ids[:1]), logits[:1])
        assert lm.last_aux is None and lm.pending_edges == 0


def test_window_positions_edge_count_and_empty_exit():
    c = tiny()
    plugin = module("mor")
    positions = torch.tensor([[1, 2, 18, 19, 22, 38]])
    docs = torch.zeros((1, 39), dtype=torch.long)
    masks = plugin.ActiveMasks(docs, positions, c)
    dist = positions[:, :, None] - positions[:, None, :]
    mask = (dist >= 0) & (dist < c.sliding_window)
    assert torch.equal(masks.get(c.sliding_window-1)[:, 0], mask)
    assert torch.equal(masks.starts, torch.tensor([[True, False, True, False, True, True]]))
    assert plugin.cost.variable_edges(c, positions).item() == mask.sum().item()
    lm = build_model(c).eval()
    counts = []
    lm.blocks[2].register_forward_pre_hook(lambda m, args: counts.append(args[0].size(1)))
    handle = lm.depth_gates[1].router.register_forward_hook(lambda m, args, out: -torch.ones_like(out))
    x = torch.ones((1, 5), dtype=torch.long)
    assert torch.isfinite(lm(x)).all()
    handle.remove()
    assert counts == [5]


def test_training_entrypoint_ledger_and_validation(tmp_path):
    import json
    from moe import train
    from tests.test_moe_track import fake_resources

    resources = fake_resources(tmp_path / "res")
    output = tmp_path / "run"
    train.main(["--method", "mor", "--track", "d768-240tpp", "--debug", "--resources", str(resources),
                "--output", str(output), "--micro-batch", "2", "--smoke-steps", "2", "--no-eval"])
    ledger = json.loads((output / "ledger.json").read_text())
    events = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    val = next(e["val"] for e in events if e["event"] == "val" and e["step"] == 2)
    first, second, third = val["recursion_token_counts"]
    assert first > 0 and first >= second >= third
    c = config_for("mor", "d768-240tpp", debug=True)
    proof = module("mor").measure(c, tokens=8, seed=0)
    assert proof["minimum_flops_per_token"] <= ledger["flops_per_token"] <= proof["flops_per_token"]
    assert ledger["input_tokens"] == 2 * 4 * c.sequence_len

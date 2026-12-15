"""Hyperloop plugin: looped hyper-connection algebra, begin/middle/end layout, causality, ownership and per-pass cost."""
import warnings
from dataclasses import replace

import pytest
import torch

from nexttransformer.methods.hyperloop import Hyperloop
from nexttransformer.models.config import candidate_config, debug_config
from nexttransformer.models.lm import build_model
from nexttransformer.protocol.compute import audit_graph
from nexttransformer.training.optimizer import parameter_groups


def build(loops=3, streams=4, begin=1, end=1, layers=5, seed=1, perturb=True):
    c = debug_config("hyperloop")
    c = replace(c, layers=layers, options=dict(c.options, loops=loops, streams=streams,
                                              begin_layers=begin, end_layers=end))
    model = build_model(c, "cpu", seed=seed)
    if perturb:
        # Output projections start at zero, which would hide the loop mechanism; move every weight off its init.
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.2 * torch.randn(p.shape, generator=generator, dtype=p.dtype))
    return model


def sequential_hidden(model, idx):
    """Loop-by-loop execution with explicit per-stream reads and writes, materializing every intermediate state."""
    c = model.config
    begin, end = c.option("begin_layers"), c.option("end_layers")
    loops, n = c.option("loops"), c.option("streams")
    middle = c.n_layer - begin - end
    total = begin + loops * middle + end
    x = model._embed_reference(idx)
    x0 = x
    virtual = 0
    for layer in range(begin):
        x = model._block(x, x0, idx, layer, virtual, total)
        virtual += 1
    streams = torch.stack([x.clone() for _ in range(n)], dim=2)
    for hc in model.residual_maps:
        pre, post, res = hc.maps(streams)
        h = torch.zeros_like(x)
        for i in range(n):
            h = h + pre[:, :, i:i + 1].to(streams.dtype) * streams[:, :, i]
        for j in range(middle):
            h = model._block(h, x0, idx, begin + j, virtual, total)
            virtual += 1
        h = h + hc.position.to(h.dtype)
        streams = torch.stack([res[:, :, i:i + 1].to(streams.dtype) * streams[:, :, i]
                               + post[:, :, i:i + 1].to(streams.dtype) * h for i in range(n)], dim=2)
    x = streams.mean(2)
    for j in range(end):
        x = model._block(x, x0, idx, begin + middle + j, virtual, total)
        virtual += 1
    return x


@pytest.mark.parametrize("loops,streams", [(1, 1), (2, 4), (3, 4), (3, 2)])
def test_loop_execution_equals_sequential_execution(loops, streams):
    model = build(loops=loops, streams=streams).eval()
    idx = torch.randint(model.config.vocab_size, (2, model.config.sequence_len),
                        generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        hidden, backout = model._ordinary_hidden(idx)
        reference = sequential_hidden(model, idx)
    assert backout is None
    assert len(model.residual_maps) == loops
    torch.testing.assert_close(hidden, reference, rtol=1e-5, atol=2e-6 * float(reference.abs().max()))


def test_gradient_parity_with_sequential_oracle():
    model = build().train()
    model.set_training_stage(0)
    c = model.config
    idx = torch.randint(c.vocab_size, (2, c.sequence_len), generator=torch.Generator().manual_seed(17))
    loss = model(idx, idx)
    loss.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    assert set(grads) == {name for name, p in model.named_parameters() if p.requires_grad}
    model.zero_grad(set_to_none=True)
    logits = model._readout(sequential_hidden(model, idx), None)
    oracle_loss = model._token_loss(logits, idx).mean()
    oracle_loss.backward()
    torch.testing.assert_close(oracle_loss, loss, rtol=1e-4, atol=1e-5)
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, name
            torch.testing.assert_close(p.grad, grads[name], rtol=1e-4, atol=1e-5)


def test_initial_gates_match_the_source():
    model = build(perturb=False)
    n = model.config.option("streams")
    for hc in model.residual_maps:
        assert torch.all(hc.bias[:n] == 1.0 / n)          # PreMapping bias
        assert torch.all(hc.bias[n:2 * n] == 0)            # PostMapping bias
        assert torch.all(hc.bias[2 * n:] == 1)             # DiagonalGateResMapping bias
        assert torch.all(hc.gates == 0.01)
        assert abs(float(hc.projection.detach().std()) - 0.006) < 0.002
    streams = torch.randn(2, 5, n, model.config.width)
    pre, post, res = model.residual_maps[0].maps(streams)
    torch.testing.assert_close(pre, torch.full_like(pre, float(torch.sigmoid(torch.tensor(1.0 / n)))), rtol=0, atol=1e-3)
    torch.testing.assert_close(post, torch.ones_like(post), rtol=0, atol=2e-3)
    torch.testing.assert_close(res, torch.full_like(res, float(torch.sigmoid(torch.tensor(1.0)))), rtol=0, atol=1e-3)


def test_causal_and_every_parameter_trains():
    model = build().train()
    model.set_training_stage(0)
    c = model.config
    idx = torch.randint(c.vocab_size, (2, c.sequence_len), generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        before = model(idx)
        changed = idx.clone()
        changed[:, -1] = (changed[:, -1] + 1) % c.vocab_size
        after = model(changed)
    torch.testing.assert_close(before[:, :-1], after[:, :-1])
    loss = model(idx, idx)
    loss.backward()
    assert torch.isfinite(loss)
    missing = [name for name, p in model.named_parameters() if p.requires_grad and (p.grad is None or not p.grad.any())]
    assert not missing
    frozen = {name for name, p in model.named_parameters() if not p.requires_grad}
    assert frozen == {"backout_lambda"}


def test_gate_parameters_belong_to_adamw_without_decay():
    model = build(perturb=False)
    model.set_training_stage(0)
    owners = {name: group for group in parameter_groups(model) for name in group["parameter_names"]}
    gates = [name for name in owners if name.startswith("residual_maps.")]
    assert gates and all(owners[name]["kind"] == "adamw" and owners[name]["weight_decay"] == 0 for name in gates)


@pytest.mark.parametrize("option,value", [("loops", 0), ("streams", 0), ("loops", 2.5), ("begin_layers", -1),
                                          ("end_layers", -1), ("init_std", 0), ("alpha_init", -1.)])
def test_invalid_options_are_rejected(option, value):
    c = debug_config("hyperloop")
    with pytest.raises(ValueError, match=option):
        replace(c, options=dict(c.options, **{option: value}))


def test_begin_end_must_leave_a_middle_block():
    c = debug_config("hyperloop")  # debug layers=2, begin=end=0
    with pytest.raises(ValueError, match="middle"):
        replace(c, options=dict(c.options, begin_layers=1, end_layers=1))


def test_window_alignment_warning():
    c = candidate_config("hyperloop")  # formal begin=6/end=6: middle 4 aligns with SSSL
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        replace(c, layers=16)
    with pytest.warns(UserWarning, match="window_pattern"):
        replace(c, layers=15)  # middle 3 is not a multiple of the pattern length 4
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        debug_config("hyperloop")  # tiny debug smoke layouts are exempt


def test_virtual_depth_enumerates_the_unrolled_stack():
    model = build(begin=1, end=1, layers=5, loops=3).eval()
    middle = model.config.n_layer - 2
    idx = torch.randint(model.config.vocab_size, (1, model.config.sequence_len),
                        generator=torch.Generator().manual_seed(13))
    with torch.no_grad():
        model(idx)
    blocks = [r for r in model.last_trace if r["kind"] == "block"]
    assert [r["virtual"] for r in blocks] == list(range(1 + 3 * middle + 1))
    assert [r["physical"] for r in blocks] == [0] + [1, 2, 3] * 3 + [4]


def test_every_pass_is_executed_and_charged():
    model = build().eval()
    c = model.config
    begin, end = c.option("begin_layers"), c.option("end_layers")
    middle = c.n_layer - begin - end
    total = begin + c.option("loops") * middle + end
    idx = torch.randint(c.vocab_size, (2, c.sequence_len), generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        model(idx)
    blocks = [r for r in model.last_trace if r["kind"] == "block"]
    maps = [r for r in model.last_trace if r["kind"] == "residual_map"]
    assert len(blocks) == total
    assert len(maps) == c.option("loops")
    # The audited graph charges exactly one attention per unrolled begin/middle/end pass.
    report = audit_graph(c)
    assert not report["unknown"]
    assert report["operators"]["forward/native_attention"]["calls"] == total


def test_cached_inference_is_outside_the_reference_contract():
    # ReferenceLM.forward refuses kv_cache for every reference method (full-sequence train/eval only),
    # so cached-inference parity does not apply; full-sequence train/eval logits must agree instead.
    model = build().eval()
    c = model.config
    idx = torch.randint(c.vocab_size, (1, c.sequence_len), generator=torch.Generator().manual_seed(11))
    with pytest.raises(NotImplementedError):
        model(idx, kv_cache=object())
    with torch.no_grad():
        eval_logits = model(idx)
    model.train()
    with torch.no_grad():
        train_logits = model(idx)
    torch.testing.assert_close(eval_logits, train_logits)


def test_bf16_smoke(monkeypatch):
    # The formal protocol trains in bf16; patch the compute dtype the shell reads at build time.
    monkeypatch.setattr("nexttransformer.models.lm.COMPUTE_DTYPE", torch.bfloat16)
    monkeypatch.setattr("nexttransformer.models.backbone.COMPUTE_DTYPE", torch.bfloat16)
    model = build().train()
    model.set_training_stage(0)
    c = model.config
    idx = torch.randint(c.vocab_size, (2, c.sequence_len), generator=torch.Generator().manual_seed(19))
    loss = model(idx, idx)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    streams = torch.randn(2, 5, c.option("streams"), c.width, dtype=torch.bfloat16)
    for hc in model.residual_maps:
        assert all(coefficient.dtype == torch.float32 for coefficient in hc.maps(streams))
    model.eval()
    with torch.no_grad():
        before = model(idx)
        changed = idx.clone()
        changed[:, -1] = (changed[:, -1] + 1) % c.vocab_size
        after = model(changed)
    torch.testing.assert_close(before[:, :-1], after[:, :-1], rtol=0, atol=0)
    direct = Hyperloop(c)
    direct.init_weights()
    assert all(torch.isfinite(p).all() for p in direct.parameters())
    with torch.no_grad():
        assert torch.isfinite(direct(idx)).all()


def test_repeated_forward_and_resume_are_bitwise():
    model = build().eval()
    c = model.config
    idx = torch.randint(c.vocab_size, (2, c.sequence_len), generator=torch.Generator().manual_seed(23))
    with torch.no_grad():
        first = model(idx)
        second = model(idx)
    assert torch.equal(first, second)
    state = model.state_dict()
    assert any(name.startswith("residual_maps.") for name in state)
    restored = build(seed=99, perturb=False).eval()
    restored.load_state_dict(state)
    with torch.no_grad():
        resumed = restored(idx)
    assert torch.equal(first, resumed)
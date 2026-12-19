"""Parcae plugin: diagonal-injection algebra, spectral contraction, truncated-backprop parity,
begin/middle/end layout, optimizer ownership and per-pass cost."""
import warnings
from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch

from nexttransformer.methods.parcae import ParcaeLM, _poisson
from nexttransformer.models.backbone import norm
from nexttransformer.models.config import candidate_config, debug_config
from nexttransformer.models.lm import build_model
from nexttransformer.models.plugins import check_shell
from nexttransformer.models.registry import PLUGIN_METHODS
from nexttransformer.protocol.compute import audit_graph
from nexttransformer.training.optimizer import parameter_groups


def build(loops=2, bwd=1, begin=0, end=0, layers=4, seed=1, perturb=True, sampling="fixed"):
    c = debug_config("parcae")
    c = replace(c, layers=layers, options=dict(c.options, loops=loops, backprop_loops=bwd,
                                              begin_layers=begin, end_layers=end, sampling=sampling))
    model = build_model(c, "cpu", seed=seed)
    if perturb:
        # Output projections start at zero, which would hide the loop mechanism; move every weight off init.
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.2 * torch.randn(p.shape, generator=generator, dtype=p.dtype))
    return model


def sequential_hidden(model, idx):
    """Loop-by-loop execution with the same fixed-grid truncated backprop, materializing each state.

    With sampling='fixed' every row is active on every pass, so the plugin's torch.where row masks are
    the identity and this explicit recurrence reproduces it exactly (forward and gradient)."""
    c = model.config
    begin, end = c.option("begin_layers"), c.option("end_layers")
    loops, bwd = c.option("loops"), c.option("backprop_loops")
    core = c.n_layer - begin - end
    total = begin + loops * core + end
    x = model._embed_reference(idx)
    x0 = x
    virtual = 0
    for layer in range(begin):
        x = model._block(x, x0, idx, layer, virtual, total)
        virtual += 1
    e = norm(x) if c.option("prelude_norm") else x
    h = model._initialize_state(e)
    for r in range(loops):
        guard = torch.no_grad() if r < loops - bwd else nullcontext()
        with guard:
            h = model.transformer.adapter(h, e)
            for j in range(core):
                h = model._block(h, e, idx, begin + j, begin + r * core + j, total)
    x = model.transformer.readout(h)
    for j in range(end):
        x = model._block(x, x0, idx, begin + core + j, begin + loops * core + j, total)
    return x


def poisson_sequential_hidden(model, idx):
    """Per-row oracle for Poisson sampling: row i runs its own n_i no-grad then k_i with-grad core
    passes, at the same virtual depths the fixed grid assigns to those active steps (the attention
    window keys off the virtual depth, so the indices must match the plugin's, not a packed 0..T_i)."""
    c = model.config
    begin, end = c.option("begin_layers"), c.option("end_layers")
    loops, bwd = c.option("loops"), c.option("backprop_loops")
    core = c.n_layer - begin - end
    total = begin + loops * core + end
    x = model._embed_reference(idx)
    x0 = x
    virtual = 0
    for layer in range(begin):
        x = model._block(x, x0, idx, layer, virtual, total)
        virtual += 1
    e = norm(x) if c.option("prelude_norm") else x
    h0 = model._initialize_state(e)
    n_per, k_per = model._depths(idx.shape[0], idx.device)
    rows = []
    for i in range(idx.shape[0]):
        e_i, h, idx_i = e[i:i + 1], h0[i:i + 1], idx[i:i + 1]
        with torch.no_grad():
            for s in range(int(n_per[i])):
                h = model.transformer.adapter(h, e_i)
                for j in range(core):
                    h = model._block(h, e_i, idx_i, begin + j, begin + s * core + j, total)
        for s in range(int(k_per[i])):
            r = loops - bwd + s
            h = model.transformer.adapter(h, e_i)
            for j in range(core):
                h = model._block(h, e_i, idx_i, begin + j, begin + r * core + j, total)
        rows.append(h)
    x = model.transformer.readout(torch.cat(rows, 0))
    for j in range(end):
        x = model._block(x, x0, idx, begin + core + j, begin + loops * core + j, total)
    return x


@pytest.mark.parametrize("loops,bwd", [(1, 1), (2, 1), (3, 2), (4, 2)])
def test_loop_execution_equals_sequential_execution(loops, bwd):
    model = build(loops=loops, bwd=bwd).eval()
    idx = torch.randint(model.config.vocab_size, (2, model.config.sequence_len),
                        generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        hidden, backout = model._ordinary_hidden(idx)
        reference = sequential_hidden(model, idx)
    assert backout is None
    torch.testing.assert_close(hidden, reference, rtol=1e-5, atol=2e-6 * float(reference.abs().max()))


def test_gradient_parity_with_sequential_oracle():
    model = build(loops=3, bwd=2).train()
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


@pytest.mark.parametrize("loops,bwd", [(3, 2), (4, 2), (2, 1), (1, 1)])
def test_poisson_sampling_matches_per_row_sequential_oracle(loops, bwd):
    model = build(loops=loops, bwd=bwd, sampling="poisson-truncated-full").train()
    model.set_training_stage(0)
    c = model.config
    idx = torch.randint(c.vocab_size, (8, c.sequence_len), generator=torch.Generator().manual_seed(23))
    n_per, k_per = model._depths(idx.shape[0], idx.device)
    totals = n_per + k_per
    assert torch.all(totals >= 1) and torch.all(totals <= loops)
    if loops == 1:
        assert torch.all(totals == 1)  # clamp(Poisson, 1, 1): every row at depth one
    else:
        assert totals.unique().numel() > 1  # varying per-row depths exercise the torch.where masks
    with torch.no_grad():
        hidden, backout = model._ordinary_hidden(idx)
        reference = poisson_sequential_hidden(model, idx)
    assert backout is None
    torch.testing.assert_close(hidden, reference, rtol=1e-5, atol=2e-6 * float(reference.abs().max()))
    loss = model(idx, idx)
    loss.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    assert set(grads) == {name for name, p in model.named_parameters() if p.requires_grad}
    if loops == 1:
        assert all(g.any() for g in grads.values())  # all-T=1 still trains every parameter
    model.zero_grad(set_to_none=True)
    logits = model._readout(poisson_sequential_hidden(model, idx), None)
    oracle_loss = model._token_loss(logits, idx).mean()
    oracle_loss.backward()
    torch.testing.assert_close(oracle_loss, loss, rtol=1e-4, atol=1e-5)
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, name
            torch.testing.assert_close(p.grad, grads[name], rtol=1e-4, atol=1e-5)


def test_constrained_injection_matches_explicit_and_is_contractive():
    model = build(perturb=False)
    adapter = model.transformer.adapter
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        adapter.A_log.copy_(torch.randn(adapter.A_log.shape, generator=generator))
        adapter.dt_bias.copy_(torch.randn(adapter.dt_bias.shape, generator=generator))
        adapter.gate_up.weight.copy_(torch.randn(adapter.gate_up.weight.shape, generator=generator))
    h = torch.randn(2, 5, model.config.width, generator=generator)
    e = torch.randn(2, 5, model.config.width, generator=generator)
    dt = torch.nn.functional.softplus(adapter.dt_bias)
    explicit_decay = torch.exp(-dt * torch.exp(adapter.A_log))
    torch.testing.assert_close(adapter.decay(), explicit_decay, rtol=1e-6, atol=1e-7)
    # rho(bar-A) < 1 by construction for ANY parameter values: every channel decay lies in (0, 1).
    assert torch.all(explicit_decay > 0) and torch.all(explicit_decay < 1)
    expected = h * explicit_decay + dt * (e @ adapter.gate_up.weight.T)
    torch.testing.assert_close(adapter(h, e), expected, rtol=1e-5, atol=1e-6)


def test_state_norm_bounded_across_many_loops():
    model = build(perturb=False)
    adapter = model.transformer.adapter
    e = torch.randn(1, 4, model.config.width, generator=torch.Generator().manual_seed(11))
    h = model._initialize_state(e)
    norms = [float(h.norm())]
    with torch.no_grad():
        for _ in range(200):
            h = adapter(h, e)
            norms.append(float(h.norm()))
    assert max(norms) < 10 * norms[0] + 1e3  # contractive map: no blow-up over 200 loops
    assert abs(norms[-1] - norms[-2]) < 1e-3 * (norms[-1] + 1)  # converges to a fixed point


def test_initial_injection_matches_source():
    model = build(perturb=False)
    adapter = model.transformer.adapter
    assert torch.all(adapter.A_log == 0)                       # A = 1
    assert torch.all(adapter.gate_up.weight == torch.eye(model.config.width))  # B identity
    decay = adapter.decay()
    torch.testing.assert_close(decay, torch.full_like(decay, float(model.config.option("decay_init"))),
                               rtol=1e-5, atol=1e-6)
    # C orthogonal with singular values sqrt(2/5).
    singular = torch.linalg.svdvals(model.transformer.readout.gate_down.weight)
    torch.testing.assert_close(singular, torch.full_like(singular, (2.0 / 5.0) ** 0.5), rtol=1e-4, atol=1e-5)


def test_registration_and_shell_contract():
    assert "parcae" in PLUGIN_METHODS
    model = build()
    check_shell(model)
    assert isinstance(model, ParcaeLM)


def test_native_mixing_frozen_to_identity():
    model = build(perturb=False)
    assert torch.all(model.resid_lambdas == 1.0)
    assert torch.all(model.x0_lambdas == 0.0)
    frozen = {name for name, p in model.named_parameters() if not p.requires_grad}
    assert frozen == {"resid_lambdas", "x0_lambdas", "backout_lambda"}


def test_causal_and_every_parameter_trains():
    model = build(loops=3, bwd=2).train()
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


def test_injection_and_readout_belong_to_adamw_without_decay():
    model = build(perturb=False)
    model.set_training_stage(0)
    owners = {name: group for group in parameter_groups(model) for name in group["parameter_names"]}
    aux = [name for name in owners if name.startswith(("transformer.adapter.", "transformer.readout."))]
    assert aux and all(owners[name]["kind"] == "adamw" and owners[name]["weight_decay"] == 0 for name in aux)


def test_every_trainable_parameter_has_exactly_one_owner():
    model = build()
    model.set_training_stage(0)
    groups = parameter_groups(model)
    seen = [name for group in groups for name in group["parameter_names"]]
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert len(seen) == len(set(seen))
    assert set(seen) == trainable


@pytest.mark.parametrize("option,value", [("loops", 0), ("loops", 2.5), ("backprop_loops", 0),
                                          ("backprop_loops", 3), ("begin_layers", -1), ("end_layers", -1),
                                          ("decay_init", 0.0), ("decay_init", 1.0), ("sampling", "bogus"),
                                          ("prelude_norm", 1)])
def test_invalid_options_are_rejected(option, value):
    c = debug_config("parcae")
    with pytest.raises(ValueError, match=option):
        replace(c, options=dict(c.options, **{option: value}))


def test_begin_end_must_leave_a_middle_block():
    c = debug_config("parcae")  # debug layers=4
    with pytest.raises(ValueError, match="middle"):
        replace(c, options=dict(c.options, begin_layers=2, end_layers=2))


def test_window_alignment_warning():
    c = candidate_config("parcae")  # formal begin=6/end=6, layers=16: middle 4 aligns with SSSL
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        replace(c, layers=16)
    with pytest.warns(UserWarning, match="window_pattern"):
        replace(c, options=dict(c.options, begin_layers=5))  # middle 5 is not a multiple of 4
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        debug_config("parcae")  # tiny debug smoke layouts are exempt


def test_virtual_depth_enumerates_the_unrolled_stack():
    model = build(begin=1, end=1, layers=4, loops=3, bwd=2).eval()
    core = model.config.n_layer - 2
    idx = torch.randint(model.config.vocab_size, (1, model.config.sequence_len),
                        generator=torch.Generator().manual_seed(13))
    with torch.no_grad():
        model(idx)
    blocks = [r for r in model.last_trace if r["kind"] == "block"]
    assert [r["virtual"] for r in blocks] == list(range(1 + 3 * core + 1))
    assert [r["physical"] for r in blocks] == [0] + [1, 2] * 3 + [3]
    assert len([r for r in model.last_trace if r["kind"] == "injection"]) == 3


def test_every_pass_is_executed_and_charged():
    model = build(begin=1, end=1, layers=4, loops=3, bwd=2).eval()
    c = model.config
    begin, end = c.option("begin_layers"), c.option("end_layers")
    core = c.n_layer - begin - end
    total = begin + c.option("loops") * core + end
    idx = torch.randint(c.vocab_size, (2, c.sequence_len), generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        model(idx)
    blocks = [r for r in model.last_trace if r["kind"] == "block"]
    assert len(blocks) == total
    report = audit_graph(c)
    assert not report["unknown"]
    assert report["operators"]["forward/native_attention"]["calls"] == total


def test_poisson_depths_are_bounded_and_row_keyed():
    model = build(loops=4, bwd=2, sampling="poisson-truncated-full").train()
    model.set_row_offset(100)
    n_per, k_per = model._depths(64, torch.device("cpu"))
    assert torch.all(n_per >= 0) and torch.all(n_per <= 4 - 2)
    assert torch.all(k_per >= 1) and torch.all(k_per <= 2)
    assert torch.all(n_per + k_per >= 1) and torch.all(n_per + k_per <= 4)
    # Row-keyed: the same global row reproduces the same depth across calls / microbatch splits.
    again_n, again_k = model._depths(64, torch.device("cpu"))
    assert torch.equal(n_per, again_n) and torch.equal(k_per, again_k)


def test_fixed_sampling_train_eval_logits_agree():
    model = build(sampling="fixed").eval()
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
    monkeypatch.setattr("nexttransformer.models.lm.COMPUTE_DTYPE", torch.bfloat16)
    monkeypatch.setattr("nexttransformer.models.backbone.COMPUTE_DTYPE", torch.bfloat16)
    model = build(loops=3, bwd=2).train()
    model.set_training_stage(0)
    c = model.config
    idx = torch.randint(c.vocab_size, (2, c.sequence_len), generator=torch.Generator().manual_seed(19))
    loss = model(idx, idx)
    loss.backward()
    assert torch.isfinite(loss)
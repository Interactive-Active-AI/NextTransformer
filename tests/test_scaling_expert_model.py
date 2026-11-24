"""CPU parity of the T3 expert-family models with the reference blocks and the 49B reference shell."""
from dataclasses import replace
import json
import math
from pathlib import Path

import pytest
import torch
from torch import nn

from nexttransformer.models import build_model
from nexttransformer.models.backbone import MLP
from nexttransformer.models.config import debug_config
from nexttransformer.models.linear import LinearMixer
from nexttransformer.models.sparse import SparseMixer
from nexttransformer.scaling.expert_model import (ExpertArchitecture, RoutedExperts, _input_init,
                                                  build_expert_model, load_architecture, parameter_counts)
from nexttransformer.scaling.moe_recipe import load_t3_recipe
from nexttransformer.scaling.reference_blocks import KdaDsaGroup, RoutedFFN

MANIFEST = json.loads((Path(__file__).resolve().parents[1] / "configs/scaling/t3.json").read_text())
EXPERT_CELLS = [c["id"] for c in MANIFEST["cells"] if c["family"] != "dense"]
FAMILY_CELL = {"moe": "moe-T3-L20", "looped": "looped-T3-L20", "kda-dsa": "kda-dsa-T3-L20"}


def randomize_outputs(model, generator):
    """Zero-initialized output matrices would make parity trivial; give every one random values."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("c_proj.weight", "expert_proj")) or name == "smear_lambda":
                p.copy_(torch.randn(p.shape, generator=generator) * .2)


def reference_routed(module):
    """The reference RoutedFFN holding the same weights as a RoutedExperts module."""
    e, h, d = module.expert_fc.shape
    config = type("C", (), dict(width=d))()
    ref = RoutedFFN(config, num_experts=e, top_k=module.top_k, expert_width=h)
    with torch.no_grad():
        ref.router.weight.copy_(module.router.weight)
        ref.shared.c_fc.weight.copy_(module.shared.c_fc.weight)
        ref.shared.c_proj.weight.copy_(module.shared.c_proj.weight)
        for i, expert in enumerate(ref.experts):
            expert.c_fc.weight.copy_(module.expert_fc[i])
            expert.c_proj.weight.copy_(module.expert_proj[i])
    return ref


def grads_of_routed(module):
    if isinstance(module, RoutedExperts):
        return dict(router=module.router.weight.grad, shared_fc=module.shared.c_fc.weight.grad,
                    shared_proj=module.shared.c_proj.weight.grad, fc=module.expert_fc.grad,
                    proj=module.expert_proj.grad)
    return dict(router=module.router.weight.grad, shared_fc=module.shared.c_fc.weight.grad,
                shared_proj=module.shared.c_proj.weight.grad,
                fc=torch.stack([zero_if_unused(e.c_fc.weight) for e in module.experts]),
                proj=torch.stack([zero_if_unused(e.c_proj.weight) for e in module.experts]))


def zero_if_unused(p):
    """A reference expert that received no token is absent from the graph."""
    return torch.zeros_like(p) if p.grad is None else p.grad


@pytest.mark.parametrize("experts, top_k, tokens", [(256, 8, 96), (8, 2, 3)])
def test_routed_experts_match_the_reference_mixture(experts, top_k, tokens):
    """256/top-8 as in T3, and a small case where most experts receive no token."""
    torch.manual_seed(42)
    arch = ExpertArchitecture(family="moe", layers=3, width=32, heads=2, routed_experts=experts, top_k=top_k,
                              expert_width=8)
    module = RoutedExperts(arch, 1)
    for p in module.parameters():
        nn.init.normal_(p, std=.3)
    ref = reference_routed(module)
    hidden = torch.randn(1, tokens, arch.width)
    mine_in, ref_in = hidden.clone().requires_grad_(), hidden.clone().requires_grad_()
    out, expected = module(mine_in), ref(ref_in)
    # Routing weights scale the activation before the second matrix (as Megatron-Core does), the
    # reference scales the output after it: equal algebra, different FP32 rounding.
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)
    upstream = torch.randn_like(out)
    (out * upstream).sum().backward()
    (expected * upstream).sum().backward()
    torch.testing.assert_close(mine_in.grad, ref_in.grad, rtol=1e-5, atol=1e-5)
    mine, expected_grads = grads_of_routed(module), grads_of_routed(ref)
    for name in mine:
        torch.testing.assert_close(mine[name], expected_grads[name], rtol=1e-5, atol=1e-5, msg=name)
    if tokens * top_k < experts:
        assert (module.last_load == 0).any() and (module.expert_fc.grad[module.last_load == 0] == 0).all()


def test_routing_regularizers_are_the_megatron_switch_and_z_losses():
    torch.manual_seed(42)
    arch = ExpertArchitecture(family="moe", layers=3, width=32, heads=2, routed_experts=16, top_k=4,
                              expert_width=8, aux_loss_coeff=.01, z_loss_coeff=.001)
    module = RoutedExperts(arch, 1)
    for p in module.parameters():
        nn.init.normal_(p, std=.3)
    rows = torch.randn(40, arch.width)
    module(rows[None])
    logits = rows @ module.router.weight.T
    chosen = torch.zeros_like(logits).scatter(1, logits.topk(4).indices, 1.)
    tokens_per_expert = chosen.sum(0)
    balance = (logits.softmax(-1).sum(0) * tokens_per_expert).sum() * 16 * .01 / (4 * 40 * 40)
    z = torch.logsumexp(logits, -1).square().mean() * .001
    torch.testing.assert_close(module.last_terms[0], balance)
    torch.testing.assert_close(module.last_terms[1], z)
    torch.testing.assert_close(module.last_load.float(), tokens_per_expert)


def test_expert_initialization_is_keyed_by_layer_and_global_expert_id():
    """The Megatron-Core adapter seeds each expert separately; local shards must not change values."""
    arch = ExpertArchitecture(family="moe", layers=3, width=32, heads=2, routed_experts=4, top_k=2, expert_width=8)
    module = RoutedExperts(arch, 2)
    module.reset_experts()
    base = arch.seed + 100003 * 3
    for expert in range(4):
        torch.manual_seed(base + expert)
        expected = _input_init(torch.empty(8, 32))
        torch.testing.assert_close(module.expert_fc[expert], expected, rtol=0, atol=0)
        assert not module.expert_proj[expert].any()
    torch.manual_seed(base + 5)
    torch.testing.assert_close(module.router.weight, torch.empty(4, 32).normal_(std=.02), rtol=0, atol=0)


def reference_model(arch):
    """The 49B reference shell assembled from reference parts for one expert family.

    Vanilla MoE is the no-VE full-attention row, Looped the fixed recursive row; Hybrid is the DSA
    row with KDA mixers placed at the KDA positions. Every FFN above layer zero is the reference
    RoutedFFN, and value embeddings are removed where the 49B row has them.
    """
    method = {"moe": "mha_no_ve", "looped": "fixed_recursive", "kda-dsa": "dsa"}[arch.family]
    config = replace(debug_config(method, width=arch.width, sequence_len=arch.sequence_len),
                     heads=arch.heads, vocab_size=arch.vocab_size, mlp_width=4 * arch.width, layers=arch.n_layer,
                     window_pattern="L", sparse_topk=arch.sparse_topk, index_heads=arch.index_heads,
                     index_dim=arch.index_dim, index_rope_dim=arch.index_rope_dim, gate_rank=arch.gate_rank,
                     reference_chunk=arch.reference_chunk,
                     **(dict(pre_layers=arch.pre_layers, core_layers=arch.core_layers, post_layers=arch.post_layers,
                             loops=arch.loops) if arch.family == "looped" else {}))
    model = build_model(config)
    model.value_embeds = nn.ModuleDict()
    for i, (block, kind) in enumerate(zip(model.transformer.h, arch.layout)):
        if kind == "kda":
            block.attn = LinearMixer(config, i, kind="kda")
        block.attn.ve_gate = None
        if i:
            block.mlp = RoutedFFN(config, arch.routed_experts, arch.top_k, arch.expert_width)
    assert model.config.n_layer == arch.n_layer and model.config.maximum_depth == arch.layers
    return model


def load_reference(reference, model):
    """Copy every T3 parameter into the reference model; return the reference name of each."""
    source = dict(model.named_parameters())
    target = dict(reference.named_parameters())
    names = {}
    for name, p in source.items():
        parts = name.split(".")
        if parts[-1] in ("expert_fc", "expert_proj"):
            prefix = ".".join(parts[:-1])
            leaf = "c_fc" if parts[-1] == "expert_fc" else "c_proj"
            names[name] = [f"{prefix}.experts.{e}.{leaf}.weight" for e in range(p.shape[0])]
        else:
            names[name] = [name]
    used = [n for group in names.values() for n in group]
    assert sorted(used) == sorted(target), set(used) ^ set(target)
    with torch.no_grad():
        for name, group in names.items():
            values = source[name] if len(group) == 1 else source[name].unbind(0)
            for ref_name, value in zip(group, [values] if len(group) == 1 else values):
                target[ref_name].copy_(value)
    return names


def assert_same_training_step(model, reference, names, tokens, step, rtol=1e-5, atol=1e-6):
    model.zero_grad(set_to_none=True)
    reference.zero_grad(set_to_none=True)
    model.train(), reference.train()
    model.set_step(step)
    reference.set_step(step)
    loss = model(tokens[:, :-1], tokens[:, 1:])
    expected = reference(tokens[:, :-1], targets=tokens[:, 1:])
    torch.testing.assert_close(loss, expected, rtol=rtol, atol=atol)
    loss.backward()
    expected.backward()
    target = dict(reference.named_parameters())
    for name, p in model.named_parameters():
        ref = [zero_if_unused(target[n]) for n in names[name]]
        ref = ref[0] if len(ref) == 1 else torch.stack(ref)
        torch.testing.assert_close(p.grad, ref, rtol=rtol, atol=atol, msg=name)
    return loss


@pytest.mark.parametrize("family", ["moe", "looped", "kda-dsa"])
def test_full_model_matches_the_reference_shell(family):
    """Same loss and the same gradient for every parameter, on both sides of the DSA burn-in."""
    generator = torch.Generator().manual_seed(7)
    # The reference stack has no routing regularizers; they are tested separately above.
    arch = load_architecture(FAMILY_CELL[family]).debug(backend="reference", aux_loss_coeff=0., z_loss_coeff=0.)
    model = build_expert_model(arch)
    randomize_outputs(model, generator)
    reference = reference_model(arch)
    names = load_reference(reference, model)
    tokens = torch.randint(arch.vocab_size, (2, arch.sequence_len + 1), generator=generator)
    for step in (0, arch.burnin_steps) if family == "kda-dsa" else (0,):
        assert_same_training_step(model, reference, names, tokens, step)
    model.eval(), reference.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(tokens[:, :-1]), reference(tokens[:, :-1]), rtol=1e-5, atol=1e-5)


def test_hybrid_trunk_is_a_stack_of_reference_groups():
    """With neutral residual scalars the Hybrid trunk is KdaDsaGroup repeated with a dense bottom layer."""
    generator = torch.Generator().manual_seed(3)
    arch = load_architecture("kda-dsa-T3-L20").debug(backend="reference", layers=8, aux_loss_coeff=0.,
                                                     z_loss_coeff=0.)
    model = build_expert_model(arch)
    randomize_outputs(model, generator)
    with torch.no_grad():
        model.resid_lambdas.fill_(1.), model.x0_lambdas.zero_()
    config = debug_config("dsa", width=arch.width, sequence_len=arch.sequence_len)
    config = replace(config, heads=arch.heads, sparse_topk=arch.sparse_topk, index_heads=arch.index_heads,
                     index_dim=arch.index_dim, index_rope_dim=arch.index_rope_dim, gate_rank=arch.gate_rank,
                     reference_chunk=arch.reference_chunk)
    groups = []
    for g in range(arch.layers // 4):
        group = KdaDsaGroup(config, lambda layer: nn.Identity(), first_layer=4 * g)
        for i in range(4):
            group.mixers[i].load_state_dict(model.transformer.h[4 * g + i].attn.state_dict())
            group.ffns[i] = model.transformer.h[4 * g + i].mlp
        groups.append(group)
    assert isinstance(groups[0].ffns[0], MLP) and all(isinstance(f, RoutedExperts) for f in groups[0].ffns[1:])
    hidden = torch.randn(2, arch.sequence_len, arch.width, generator=generator)
    for step in (0, arch.burnin_steps):
        model.train(), model.set_step(step)
        x, expected_index = hidden, 0.
        for group in groups:
            x, loss = group(x, (model.cos[:, :arch.sequence_len], model.sin[:, :arch.sequence_len]), step)
            expected_index = expected_index + loss
        y, index = hidden, 0.
        for block in model.transformer.h:
            y = block(y, None, (model.cos[:, :arch.sequence_len], model.sin[:, :arch.sequence_len]),
                      (arch.sequence_len, 0), None)
            if isinstance(block.attn, SparseMixer):
                index = index + block.attn.last_aux
        torch.testing.assert_close(y, x, rtol=0, atol=0)
        torch.testing.assert_close(index, expected_index, rtol=0, atol=0)


def test_chunked_kda_training_algorithm_matches_the_recurrent_reference():
    """T3 trains KDA with the registered 64-token chunk algorithm; compare over several chunks."""
    generator = torch.Generator().manual_seed(5)
    chunked = load_architecture("kda-dsa-T3-L20").debug(sequence_len=150, aux_loss_coeff=0., z_loss_coeff=0.)
    model = build_expert_model(chunked)
    randomize_outputs(model, generator)
    recurrent = build_expert_model(replace(chunked, backend="reference"))
    recurrent.load_state_dict(model.state_dict())
    tokens = torch.randint(chunked.vocab_size, (2, chunked.sequence_len + 1), generator=generator)
    for step in (0, chunked.burnin_steps):
        losses = []
        for m in (model, recurrent):
            m.zero_grad(set_to_none=True), m.train(), m.set_step(step)
            loss = m(tokens[:, :-1], tokens[:, 1:])
            loss.backward()
            losses.append(loss)
        torch.testing.assert_close(losses[0], losses[1], rtol=1e-5, atol=1e-5)
        for (name, a), b in zip(model.named_parameters(), recurrent.parameters()):
            torch.testing.assert_close(a.grad, b.grad, rtol=1e-4, atol=1e-5, msg=name)


@pytest.mark.parametrize("family", ["looped", "kda-dsa"])
def test_models_are_causal_in_both_dsa_stages(family):
    generator = torch.Generator().manual_seed(11)
    arch = load_architecture(FAMILY_CELL[family]).debug()
    model = build_expert_model(arch)
    randomize_outputs(model, generator)
    tokens = torch.randint(arch.vocab_size, (1, arch.sequence_len), generator=generator)
    changed = tokens.clone()
    changed[:, -3:] = (changed[:, -3:] + 1) % arch.vocab_size
    for step in (0, arch.burnin_steps):
        model.set_step(step)
        with torch.no_grad():
            a, b = model(tokens), model(changed)
        # Expert segments change size with later tokens, so BLAS may round earlier rows differently;
        # a leak would move them by far more than rounding.
        torch.testing.assert_close(a[:, :-3], b[:, :-3], rtol=1e-5, atol=1e-6)
        assert (a[:, -3:] - b[:, -3:]).abs().max() > 1e-3


def test_both_passes_backpropagate_into_the_shared_core_experts():
    generator = torch.Generator().manual_seed(13)
    arch = load_architecture("looped-T3-L20").debug()
    model = build_expert_model(arch)
    randomize_outputs(model, generator)
    core = model.transformer.h[arch.pre_layers].mlp
    outputs = []

    def keep(module, args, out):
        out.retain_grad()
        outputs.append(out)
    handle = core.register_forward_hook(keep)
    tokens = torch.randint(arch.vocab_size, (2, arch.sequence_len + 1), generator=generator)
    model.train()
    model(tokens[:, :-1], tokens[:, 1:]).backward()
    handle.remove()
    assert len(outputs) == arch.loops == 2
    assert all(out.grad is not None and out.grad.abs().sum() > 0 for out in outputs)
    assert core.expert_fc.grad.abs().sum() > 0 and core.router.weight.grad.abs().sum() > 0
    assert len({id(block.mlp) for block in model.transformer.h}) == arch.n_layer


@pytest.mark.parametrize("cell", EXPERT_CELLS)
def test_architectures_follow_the_manifest(cell):
    arch = load_architecture(cell)
    row = next(c for c in MANIFEST["cells"] if c["id"] == cell)
    model = build_expert_model(arch, "meta")
    assert len(arch.execution_order) == row["layers"] and arch.width == 64 * row["layers"]
    assert arch.head_dim == 128 and arch.expert_width == arch.width // 4 and len(model.value_embeds) == 0
    assert all(block.attn.ve_gate is None for block in model.transformer.h)
    assert isinstance(model.transformer.h[0].mlp, MLP)
    assert all(isinstance(block.mlp, RoutedExperts) for block in model.transformer.h[1:])
    counts = parameter_counts(model)
    if arch.family == "moe":
        recipe = load_t3_recipe(cell).counts()
        assert counts["blocks"] == recipe["block_total"] and counts["executed_block_active"] == recipe["block_active"]
    if arch.family == "looped":
        p, c = row["preLayers"], row["coreLayers"]
        assert arch.execution_order == (*range(p), *range(p, p + c), *range(p, p + c), *range(p + c, p + c + p))
        d, e, h = arch.width, arch.routed_experts, arch.expert_width
        unique = row["uniqueLayers"]
        assert counts["blocks"] == unique * 4 * d * d + 8 * d * d + (unique - 1) * ((e + 1) * 2 * d * h + d * e)
        moe = load_t3_recipe(cell.replace("looped", "moe")).counts()
        assert counts["executed_block_active"] == moe["block_active"]
    if arch.family == "kda-dsa":
        assert arch.layout.count("kda") == row["kdaLayers"] and arch.layout.count("dsa") == row["dsaLayers"]
        assert all(kind == ("dsa" if i % 4 == 3 else "kda") for i, kind in enumerate(arch.layout))
        assert arch.backend == "fla_chunk64" and arch.burnin_steps == 512 and arch.sparse_topk == 256


def test_dsa_switches_from_dense_burn_in_at_update_512():
    model = build_expert_model(load_architecture("kda-dsa-T3-L20").debug())
    mixers = [b.attn for b in model.transformer.h if isinstance(b.attn, SparseMixer)]
    for step, burnin in ((0, True), (511, True), (512, False), (80000, False)):
        model.set_step(step)
        assert all(m.in_burnin is burnin for m in mixers)


def test_repeated_steps_are_bitwise_identical():
    arch = load_architecture("kda-dsa-T3-L20").debug()
    tokens = torch.randint(arch.vocab_size, (2, arch.sequence_len + 1), generator=torch.Generator().manual_seed(1))
    results = []
    for _ in range(2):
        model = build_expert_model(arch)
        model.train()
        loss = model(tokens[:, :-1], tokens[:, 1:])
        loss.backward()
        results.append([loss.detach()] + [p.grad.clone() for p in model.parameters() if p.grad is not None])
    assert all(torch.equal(a, b) for a, b in zip(*results))


def test_router_stays_fp32_under_bf16_autocast():
    """Rounding router scores to BF16 can change which experts top-k selects."""
    torch.manual_seed(0)
    arch = ExpertArchitecture(family="moe", layers=3, width=32, heads=2, routed_experts=16, top_k=4, expert_width=8)
    module = RoutedExperts(arch, 1)
    for p in module.parameters():
        nn.init.normal_(p, std=.3)
    rows = torch.randn(64, arch.width).bfloat16()
    expected = rows.float() @ module.router.weight.T
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits, gates, index = module.route(rows)
    assert logits.dtype == gates.dtype == torch.float32
    torch.testing.assert_close(logits, expected, rtol=1e-6, atol=1e-6)


def test_evaluation_accepts_prompts_beyond_the_training_context():
    """Full CORE prompts reach 5,835 tokens at a 2,048-token training context."""
    arch = load_architecture("kda-dsa-T3-L20").debug()
    model = build_expert_model(arch)
    tokens = torch.randint(arch.vocab_size, (1, 3 * arch.sequence_len))
    with pytest.raises(ValueError):
        model(tokens, tokens)
    model.eval()
    with torch.no_grad():
        logits = model(tokens)
    assert logits.shape == (1, 3 * arch.sequence_len, arch.vocab_size) and torch.isfinite(logits).all()

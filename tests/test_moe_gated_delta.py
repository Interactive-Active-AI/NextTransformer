"""Hybrid MoE integration and isolated, packed recurrence checks."""
import io
from dataclasses import replace

import pytest
import torch

from moe import compute
from moe.model import Attention, Masks, build_model
from moe.optim import build as optimizer
from moe.plugins import config_for, hooks_for
from moe.spec import track
from moe.methods.gdn2 import packed_offsets, reference_scan
from moe.methods.gdn2.research_cost import estimate

METHODS = ("gated_deltanet", "gdn2", "kda_plus")


@pytest.mark.parametrize("method", METHODS)
def test_registered_layout_and_cost(method):
    config = config_for(method, "d768-240tpp")
    with torch.device("meta"):
        model = build_model(config, "meta")
    assert [i + 1 for i, b in enumerate(model.blocks) if isinstance(b.attn, Attention)] == [4, 8]
    assert all(b.ffn.router.weight.shape == (256, 768) and b.ffn.shared for b in model.blocks)
    cost = estimate(config)
    all_long = replace(config, long_layer_every=1)
    assert estimate(all_long)["research_flops_per_token"] == compute.analytic(all_long)["total"]
    assert cost["delta_recurrence"] == 6 * 18 * 6 * 128 ** 2
    assert cost["retained_softmax"] < compute.attention_flops(config)


def test_scalar_rule_is_the_tied_channel_limit():
    # Independent ordinary delta equation, compared to the channelwise rule
    # with one shared erase/write strength and one decay per head.
    torch.manual_seed(7)
    shape = (1, 9, 2, 4)
    q, k, v = (torch.randn(shape) for _ in range(3))
    decay = -torch.rand(1, 9, 2, 1)
    beta = torch.rand_like(decay)
    bounds = torch.tensor([0, 4, 9])
    out = reference_scan(q, k, v, decay.expand_as(k), beta.expand_as(k), beta.expand_as(v), bounds)
    expected = []
    for start, end in [(0, 4), (4, 9)]:
        state = torch.zeros(2, 4, 4)
        for i in range(start, end):
            old = state * decay[0, i].exp().unsqueeze(-1)
            key = k[0, i]
            pred = torch.einsum("hk,hkv->hv", key, old)
            state = old + torch.einsum("hk,hv->hkv", key, beta[0, i] * (v[0, i] - pred))
            expected.append(torch.einsum("hk,hkv->hv", q[0, i], state) / 2)
    torch.testing.assert_close(out[0], torch.stack(expected))


def test_channelwise_rule_matches_explicit_transition():
    torch.manual_seed(13)
    shape = (1, 7, 2, 4)
    q, k, v = (torch.randn(shape) for _ in range(3))
    g, b, w = -torch.rand(shape), torch.rand(shape), torch.rand(shape)
    out = reference_scan(q, k, v, g, b, w, torch.tensor([0, 7]))
    state = torch.zeros(2, 4, 4)
    expected = []
    for i in range(7):
        key = k[0, i]
        transition = torch.eye(4) - torch.einsum("hi,hj->hij", key, key * b[0, i])
        state = transition @ torch.diag_embed(g[0, i].exp()) @ state
        state += torch.einsum("hi,hj->hij", key, w[0, i] * v[0, i])
        expected.append(torch.einsum("hi,hij->hj", q[0, i], state) / 2)
    torch.testing.assert_close(out[0], torch.stack(expected), atol=3e-6, rtol=1e-5)


@pytest.mark.parametrize("method", METHODS)
def test_packed_matches_separate_documents_and_gradients(method):
    torch.manual_seed(3)
    config = config_for(method, "d768", debug=True)
    model = build_model(config, "cpu")
    mixer = model.blocks[0].attn
    x = torch.randn(2, 7, config.width, requires_grad=True)
    # Row 2 starts a new stream even when it has no separator. Single-token
    # documents exercise the short convolution's left boundary as well.
    masks = Masks(torch.tensor([[0, 0, 1, 2, 2, 2, 2], [0, 0, 0, 1, 1, 2, 2]]), config)
    offsets = packed_offsets(masks).tolist()
    assert offsets == [0, 2, 3, 7, 10, 12, 14]
    output = mixer(x, None, masks)
    flat = x.flatten(0, 1)
    docs = []
    for start, end in zip(offsets, offsets[1:]):
        doc = flat[None, start:end]
        one_mask = Masks(torch.zeros(1, end - start, dtype=torch.long), config)
        docs.append(mixer(doc, None, one_mask))
    separate = torch.cat(docs, 1).reshape_as(output)
    torch.testing.assert_close(output, separate, atol=3e-6, rtol=1e-4)
    weight = torch.randn_like(output)
    params = (x, *mixer.parameters())
    packed_grads = torch.autograd.grad((output * weight).sum(), params, retain_graph=True)
    single_grads = torch.autograd.grad((separate * weight).sum(), params)
    for actual, expected in zip(packed_grads, single_grads):
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=3e-4)
    # A loss at the second token of the last document in row 0 cannot
    # backpropagate to another document, another row, or a future token.
    grad, = torch.autograd.grad(output[0, 4].sum(), x)
    assert grad[0, 3:5].abs().sum() > 0
    assert grad[0, :3].count_nonzero() == grad[0, 5:].count_nonzero() == grad[1].count_nonzero() == 0


@pytest.mark.parametrize("method", METHODS)
def test_moe_optimizer_and_checkpoint_roundtrip(method):
    torch.manual_seed(5)
    config = config_for(method, "d768", debug=True)
    model = build_model(config)
    opt = optimizer(model, track("d768"))
    tokens = torch.randint(1, config.vocab_size, (2, 11))
    tokens[:, 5] = config.document_token
    loss = model(tokens[:, :-1], tokens[:, 1:])
    loss.backward()
    before = model.blocks[0].attn.erase.weight.detach().clone()
    opt.step()
    assert torch.isfinite(loss) and not torch.equal(before, model.blocks[0].attn.erase.weight)
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)
    replica = build_model(config, initialize=False)
    replica.load_state_dict(torch.load(buf, weights_only=True))
    with torch.no_grad():
        torch.testing.assert_close(replica.eval()(tokens), model.eval()(tokens))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/FLA required for fused backend parity")
@pytest.mark.parametrize("method", METHODS)
def test_cuda_fla_matches_cpu_forward_and_backward(method):
    torch.manual_seed(42)
    config = replace(config_for(method, "d768", debug=True), heads=2, head_dim=128, width=256)
    cpu = build_model(config).blocks[0].attn
    gpu = hooks_for(method).mixer(config, 0).cuda()
    gpu.load_state_dict(cpu.state_dict())
    seg = torch.zeros(2, 93, dtype=torch.long)
    seg[:, 1:] = 1
    seg[0, 76:] = 2
    x = torch.randn(2, 93, config.width, requires_grad=True)
    x_gpu = x.detach().cuda().requires_grad_()
    weights = torch.randn_like(x)
    ref = cpu(x, None, Masks(seg, config))
    (ref * weights).sum().backward()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = gpu(x_gpu, None, Masks(seg.cuda(), config))
    (out.float() * weights.cuda()).sum().backward()

    def compare(actual, expected):
        difference = actual.detach().float().cpu() - expected.detach()
        assert difference.norm() <= 0.06 * expected.norm() + 1e-5

    compare(out, ref)
    compare(x_gpu.grad, x.grad)
    for name, weight in gpu.named_parameters():
        compare(weight.grad, dict(cpu.named_parameters())[name].grad)


@pytest.mark.parametrize("residual", [False, True])
def test_kda_plus_kernel_operands_match_paper_transition(residual):
    from moe.methods.gdn2 import dplr_inputs, symmetric_keys

    torch.manual_seed(41)
    shape = (1, 11, 2, 5)
    query, key, value, decay_raw, erase_raw, write_raw = [
        torch.randn(shape, requires_grad=True) for _ in range(6)]
    key = torch.nn.functional.normalize(key, dim=-1)
    log_decay = -torch.nn.functional.softplus(decay_raw)
    erase, write = erase_raw.sigmoid(), write_raw.sigmoid()
    u, injection = symmetric_keys(key, log_decay, erase, residual)
    args = dplr_inputs(query, u, injection, write * value, log_decay)
    actual, expected = [], []
    identity = torch.eye(shape[-1])
    for start, stop in ((0, 1), (1, 7), (7, 11)):
        dplr = query.new_zeros(shape[2], shape[3], shape[3])
        paper = torch.zeros_like(dplr)
        for i in range(start, stop):
            q, k, v, a, b, g = (args[name][0, i] for name in ("q","k","v","a","b","gk"))
            dplr = (g.exp().unsqueeze(-1) * dplr + b.unsqueeze(-1) @ (a.unsqueeze(-2) @ dplr)
                    + k.unsqueeze(-1) @ v.unsqueeze(-2))
            sym = (erase[0,i].sqrt() * key[0,i]).unsqueeze(-1)
            retention = log_decay[0,i].exp()
            direction = sym
            if residual:
                direction = sym + (1-retention.square()).sqrt().unsqueeze(-1) * (key[0,i].unsqueeze(-1)-sym)
            paper = ((identity - sym @ sym.transpose(-1,-2)) @ torch.diag_embed(retention) @ paper
                     + direction @ (write[0,i] * value[0,i]).unsqueeze(-2))
            actual.append(q.unsqueeze(-2) @ dplr)
            expected.append(q.unsqueeze(-2) @ paper)
    left, right = map(torch.stack, (actual, expected))
    torch.testing.assert_close(left, right)
    inputs = (query,key,value,decay_raw,erase_raw,write_raw)
    weight = torch.randn_like(left)
    for x,y in zip(torch.autograd.grad((left*weight).sum(),inputs,retain_graph=True),
                   torch.autograd.grad((right*weight).sum(),inputs)):
        torch.testing.assert_close(x, y, atol=2e-6, rtol=2e-5)

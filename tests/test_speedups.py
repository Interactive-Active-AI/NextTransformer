"""GPU bit-identity of the fused kernels against the eager operations they replace.

Skipped without CUDA. A difference here means a patched run no longer reproduces the reference path.
"""
from pathlib import Path
import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="speedups run on CUDA")
if torch.cuda.is_available():
    from nexttransformer.models.backbone import apply_rotary_emb
    from nexttransformer.runtime.speedups import embed, kernels as K


def identical(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    view = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[a.dtype]
    assert torch.equal(a.contiguous().view(view), b.contiguous().view(view))


def grads(function, *inputs, upstream):
    for tensor in inputs: tensor.grad = None
    out = function(*inputs)
    out.backward(upstream)
    result = [out.detach().clone(), *(tensor.grad.clone() for tensor in inputs)]
    for tensor in inputs: tensor.grad = None
    return result


@pytest.mark.parametrize("shape", [(4, 256, 1536), (4, 256, 12, 128), (4, 256, 6144), (4, 256, 768), (4, 256, 256), (4, 256, 8, 64)])
@pytest.mark.parametrize("scale", [1., 30., 1e-3])
def test_rms_norm(shape, scale):
    torch.manual_seed(0)
    x = (torch.randn(shape, device="cuda")*scale).bfloat16().requires_grad_()
    g = torch.randn(shape, device="cuda").bfloat16()
    for a, b in zip(grads(lambda t: F.rms_norm(t, (shape[-1],)), x, upstream=g), grads(K.RMSNorm.apply, x, upstream=g)):
        identical(a, b)


def rotary_table(t, d=128):
    angles = torch.outer(torch.arange(t, device="cuda").float(), 1/(100000**(torch.arange(0, d, 2, device="cuda").float()/d)))
    return angles.cos().bfloat16()[None, :, None, :], angles.sin().bfloat16()[None, :, None, :]


@pytest.mark.parametrize("scale", [1., 5.])
def test_rope_norm_scale(scale):
    torch.manual_seed(0)
    cos, sin = rotary_table(512)
    x = (torch.randn(2, 512, 12, 128, device="cuda")*scale).bfloat16().requires_grad_()
    g = torch.randn_like(x)
    eager = grads(lambda t: F.rms_norm(apply_rotary_emb(t, cos, sin), (128,))*1.2, x, upstream=g)
    for a, b in zip(eager, grads(lambda t: K.RopeNormScale.apply(t, cos, sin, 1.2), x, upstream=g)): identical(a, b)


def test_relu_square():
    torch.manual_seed(0)
    h = torch.randn(4, 256, 6144, device="cuda").bfloat16().requires_grad_()
    g = torch.randn_like(h)
    for a, b in zip(grads(lambda t: F.relu(t).square(), h, upstream=g), grads(K.ReluSquare.apply, h, upstream=g)): identical(a, b)


def test_residual_mix():
    torch.manual_seed(0)
    x, x0 = (torch.randn(4, 256, 1536, device="cuda").bfloat16().requires_grad_() for _ in range(2))
    p, q = torch.tensor([1.1234, .9], device="cuda", requires_grad=True), torch.tensor([.1877, .05], device="cuda", requires_grad=True)
    g = torch.randn_like(x)
    eager = grads(lambda a, b, c, d: a[0]*c+b[0]*d, p, q, x, x0, upstream=g)
    fused = grads(lambda a, b, c, d: K.ResidualMix.apply(b[0], d, a[0], c), p, q, x, x0, upstream=g)
    for a, b in zip(eager, fused): identical(a, b)


def test_value_residual():
    torch.manual_seed(0)
    v, e = (torch.randn(4, 256, 12, 128, device="cuda").bfloat16().requires_grad_() for _ in range(2))
    gate = (3*torch.rand(4, 256, 12, device="cuda")).bfloat16().requires_grad_()
    g = torch.randn_like(v)
    eager = grads(lambda a, b, c: a+b.unsqueeze(-1)*c, v, gate, e, upstream=g)
    for a, b in zip(eager, grads(K.ValueResidual.apply, v, gate, e, upstream=g)): identical(a, b)


def test_soft_cap_exhaustive():
    values = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    values = values[torch.isfinite(values.float())]
    capped = torch.empty(values.shape, device="cuda")
    K._cap_fwd[(triton_blocks(values.numel()),)](values, capped, values.numel(), K.INV_CAP, B=1024, num_warps=4)
    identical(15*torch.tanh(values.float()/15), capped)


def triton_blocks(n): return -(-n//1024)


def pair_grads(function, inputs, upstream):
    outs = function(*inputs)
    gs = torch.autograd.grad(outs, inputs, upstream)
    return [o.detach().clone() for o in outs]+list(gs)


@pytest.mark.parametrize("scale", [1., 30., 1e-3])
def test_add_norm(scale):
    torch.manual_seed(0)
    x, d = ((torch.randn(4, 256, 1536, device="cuda")*scale).bfloat16().requires_grad_() for _ in range(2))
    up = [torch.randn_like(x) for _ in range(2)]
    def eager(a, b):
        s = a+b
        return s, F.rms_norm(s, (1536,))
    for p, q in zip(pair_grads(eager, (x, d), up), pair_grads(K.AddNorm.apply, (x, d), up)): identical(p, q)


@pytest.mark.parametrize("same", [False, True])
def test_mix_norm(same):
    torch.manual_seed(0)
    x, x0 = (torch.randn(4, 256, 1536, device="cuda").bfloat16().requires_grad_() for _ in range(2))
    if same: x0 = x
    p, q = torch.tensor([1.1234, .9], device="cuda", requires_grad=True), torch.tensor([.1877, .05], device="cuda", requires_grad=True)
    up = [torch.randn_like(x) for _ in range(2)]
    inputs = (p, q, x) if same else (p, q, x, x0)
    def eager(a, b, c, d=None):
        s = a[0]*c+b[0]*(c if d is None else d)
        return s, F.rms_norm(s, (1536,))
    fused = lambda a, b, c, d=None: K.MixNorm.apply(b[0], c if d is None else d, a[0], c)
    for u, v in zip(pair_grads(eager, inputs, up), pair_grads(fused, inputs, up)): identical(u, v)


@pytest.mark.parametrize("value", [False, True])
def test_attention_layer_gradient(value):
    """The projections add their gradients in the order autograd receives them."""
    from nexttransformer.models.backbone import CausalSelfAttention, GPTConfig
    from nexttransformer.runtime.speedups import patches
    torch.manual_seed(0)
    config = GPTConfig(sequence_len=256, vocab_size=512, n_layer=2, n_head=4, n_kv_head=4, n_embd=512)
    layer = CausalSelfAttention(config, 1 if value else 0).cuda().train()
    assert (layer.ve_gate is not None) == value
    for p in layer.parameters(): torch.nn.init.normal_(p, std=.05)
    x = torch.randn(2, 256, 512, device="cuda").bfloat16().requires_grad_()
    ve = torch.randn(2, 256, 512, device="cuda").bfloat16() if value else None
    cos, sin = rotary_table(256)
    up = torch.randn_like(x)
    def run(forward):
        layer.zero_grad(); x.grad = None
        forward(layer, x, ve, (cos, sin), (-1, 0), None).backward(up)
        return [x.grad.clone()]+[p.grad.clone() for p in layer.parameters()]
    previous = torch.backends.cuda.flash_sdp_enabled()
    torch.backends.cuda.enable_flash_sdp(False)
    try:
        for a, b in zip(run(CausalSelfAttention.forward), run(patches.attention_forward)): identical(a, b)
    finally:
        torch.backends.cuda.enable_flash_sdp(previous)


def test_mix_norm_shared_x0():
    """Three blocks over one x0, the first with x0 as its input too, as the model uses them."""
    torch.manual_seed(0)
    root = torch.randn(2, 128, 1536, device="cuda").bfloat16().requires_grad_()
    a = torch.tensor([1.1234, .9, 1.3], device="cuda", requires_grad=True)
    b = torch.tensor([.1877, .05, .3], device="cuda", requires_grad=True)
    up = torch.randn_like(root)
    def run(mix):
        x = x0 = root*1
        for i in range(3):
            s, y = mix(i, x, x0)
            x = s+y.square()
        return torch.autograd.grad(x, (root, a, b), up)
    def eager(i, x, x0):
        s = a[i]*x+b[i]*x0
        return s, F.rms_norm(s, (1536,))
    def fused(i, x, x0):
        if not hasattr(x0, "grad_sum"): x0.grad_sum = K.GradSum()
        return K.MixNorm.apply(b[i], x0, a[i], x, x0.grad_sum)
    for p, q in zip(run(eager), run(fused)): identical(p, q)


def test_value_gate_sum_wide_range():
    """ATen's order only shows on values of very different size."""
    torch.manual_seed(0)
    shape = (8, 256, 12, 128)
    scale = torch.exp2(torch.randint(-8, 9, shape, device="cuda").float())
    v, e = ((torch.randn(shape, device="cuda")*scale).bfloat16().requires_grad_() for _ in range(2))
    gate = torch.rand(shape[:3], device="cuda").bfloat16().requires_grad_()
    g = (torch.randn(shape, device="cuda")*scale).bfloat16()
    eager = grads(lambda a, b, c: a+b.unsqueeze(-1)*c, v, gate, e, upstream=g)
    for a, b in zip(eager, grads(K.ValueResidual.apply, v, gate, e, upstream=g)): identical(a, b)


def test_merged_block_is_close():
    """`merge` rounds differently: same gradients up to BF16 noise, and the in-place residual stays legal."""
    from nexttransformer.models.backbone import Block, GPTConfig
    from nexttransformer.runtime.speedups import patches
    torch.manual_seed(0)
    config = GPTConfig(sequence_len=256, vocab_size=512, n_layer=2, n_head=4, n_kv_head=4, n_embd=512)
    block = Block(config, 1).cuda().train()
    for p in block.parameters(): torch.nn.init.normal_(p, std=.05)
    x = torch.randn(2, 256, 512, device="cuda").bfloat16().requires_grad_()
    ve = torch.randn(2, 256, 512, device="cuda").bfloat16()
    cos, sin = rotary_table(256)
    up = torch.randn_like(x)
    def run(forward):
        block.zero_grad(); x.grad = None
        (forward(block, x*1, ve, (cos, sin), (-1, 0), None)).backward(up)
        return [x.grad.float()]+[p.grad.float().clone() for p in block.parameters()]
    reference = run(Block.forward)
    linear = patches.backbone.Linear.forward
    try:
        patches.ORIGINAL["linear"] = linear
        patches.backbone.Linear.forward = patches.linear_forward
        patches.MERGE[0] = True; K.RopeNormScale.exact = False; K.AddNorm.keep_output = True
        patches.UPDATE[0] += 1
        merged = run(patches.block_forward)
    finally:
        patches.backbone.Linear.forward = linear
        patches.ORIGINAL.pop("linear")
        patches.MERGE[0] = False; K.RopeNormScale.exact = True; K.AddNorm.keep_output = False
    for a, b in zip(reference, merged):
        assert (a-b).norm()/a.norm().clamp_min(1e-12) < 3e-2


def test_weight_cast_reused():
    torch.manual_seed(0)
    w = torch.randn(256, 512, device="cuda", requires_grad=True)
    xs = [torch.randn(64, 512, device="cuda").bfloat16() for _ in range(3)]
    def run(weight):
        w.grad = None
        for x in xs:  # a shared weight used twice in one backward, then accumulated
            (F.linear(F.linear(x, weight()), weight().T)).float().pow(2).sum().backward()
        return w.grad.clone()
    cast = w.detach().bfloat16()
    identical(run(lambda: w.to(torch.bfloat16)), run(lambda: K.WeightCast.apply(w, cast)))


def test_soft_cap_monotone():
    """_ce_fwd takes the capped maximum as the cap of the maximum."""
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16)
    v = bits.view(torch.bfloat16).float()
    v = v[v.isfinite()].sort().values
    c = 15*torch.tanh(v/15)
    assert (c[1:] >= c[:-1]).all()


@pytest.mark.parametrize("mean", [False, True])
def test_capped_cross_entropy(mean):
    torch.manual_seed(0)
    n, v = 1024, 32768
    logits = (torch.randn(n, v, device="cuda")*12).bfloat16().requires_grad_()
    targets = torch.randint(0, v, (n,), device="cuda"); targets[5] = -1
    reduction = "mean" if mean else "none"
    upstream = torch.rand((), device="cuda") if mean else torch.rand(n, device="cuda")/n
    eager = grads(lambda t: F.cross_entropy(15*torch.tanh(t.float()/15), targets, ignore_index=-1, reduction=reduction), logits, upstream=upstream)
    for a, b in zip(eager, grads(lambda t: K.CappedCrossEntropy.apply(t, targets, mean), logits, upstream=upstream)): identical(a, b)


OWN_LOSS = """
from dataclasses import replace
import torch, torch.nn.functional as F
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import ReferenceLM, build_model
from nexttransformer.runtime import speedups

class OwnLoss(ReferenceLM):
    @staticmethod
    def _token_loss(logits, targets):
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-1, reduction="none").reshape_as(targets)

config = replace(debug_config("dense_full", width=256, sequence_len=256), heads=2, vocab_size=32768)
models = []
for cls in (ReferenceLM, OwnLoss):
    model = build_model(config, "cuda", seed=0)
    with torch.no_grad(): model.lm_head.weight.mul_(400)  # logits well inside the soft cap's range
    model.__class__ = cls
    models.append(model.train())
torch.manual_seed(0)
idx = torch.randint(0, config.vocab_size, (8, config.sequence_len), device="cuda")
targets = torch.roll(idx, -1, 1)
before = [float(m(idx, targets).detach()) for m in models]
speedups.install("readout")
after = [float(m(idx, targets).detach()) for m in models]
assert before == after and speedups.COUNTS == {"readout": 1}, (before, after, speedups.COUNTS)
"""


def test_readout_keeps_a_model_class_with_its_own_token_loss():
    """`install` patches the process, so this runs in its own interpreter."""
    out = subprocess.run([sys.executable, "-c", OWN_LOSS], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-3000:]


OVERRIDE = """
import torch
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model
from nexttransformer.runtime import speedups

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_cudnn_sdp(False)
torch.use_deterministic_algorithms(True)

config = debug_config("dense", width=64, sequence_len=32)
model = build_model(config, "cuda", seed=0).eval()
torch.manual_seed(0)
idx = torch.randint(0, config.vocab_size, (2, config.sequence_len), device="cuda")
mask = torch.zeros(idx.shape, dtype=torch.bool, device="cuda"); mask[0, [1, 4, 7]] = True; mask[1, [2, 5]] = True
values = torch.randn((int(mask.sum()), config.width), device="cuda", dtype=model.transformer.wte.weight.dtype)
targets = torch.roll(idx, -1, 1)
with torch.no_grad():
    plain = model(idx)
    ordinary = model(idx, embed_override=(mask, values))
    assert not torch.equal(ordinary, plain), "the override did not change the output"

def training_run():
    model.zero_grad(set_to_none=True)
    rows = values.detach().clone().requires_grad_()
    loss = model(idx, targets, embed_override=(mask, rows))
    loss.backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return loss.detach().clone(), rows.grad.detach().clone(), grads

model.train()
ordinary_loss, ordinary_rows_grad, ordinary_grads = training_run()
speedups.install("readout")
model.eval()
with torch.no_grad():
    accelerated = model(idx, embed_override=(mask, values))
    accelerated_plain = model(idx)
assert torch.equal(accelerated, ordinary), "the accelerated override differs from the ordinary one"
assert torch.equal(accelerated_plain, plain), "the accelerated plain call changed"
model.train()
accelerated_loss, accelerated_rows_grad, accelerated_grads = training_run()
assert speedups.COUNTS.get("readout", 0) > 0, "the fused readout did not run"
assert torch.equal(accelerated_loss, ordinary_loss), "the accelerated training loss differs from the ordinary one"
assert torch.equal(accelerated_rows_grad, ordinary_rows_grad), "the accelerated gradient into values differs"
assert accelerated_grads.keys() == ordinary_grads.keys(), "the accelerated backward reached other parameters"
for name, grad in ordinary_grads.items():
    assert torch.equal(accelerated_grads[name], grad), f"the accelerated gradient of {name} differs"
"""


def test_readout_forward_applies_the_override():
    """`readout` replaces `ReferenceLM.forward`; an accelerated call still applies the override bit for bit,
    in eval and in a training forward with targets and backward."""
    out = subprocess.run([sys.executable, "-c", OVERRIDE], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
                         env={**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
    assert out.returncode == 0, out.stderr[-3000:]


@pytest.mark.parametrize("kind", ["zipf", "uniform", "one"])
def test_embedding_gradient(kind):
    torch.manual_seed(0)
    v, d, n = 32768, 1536, 8192
    probabilities = 1/torch.arange(1, v+1, device="cuda", dtype=torch.float64)
    indices = {"zipf": lambda: torch.multinomial(probabilities, n, replacement=True), "uniform": lambda: torch.randint(0, v, (n,), device="cuda"),
               "one": lambda: torch.full((n,), 7, device="cuda")}[kind]().view(4, -1)
    g = torch.randn(*indices.shape, d, device="cuda").bfloat16()
    identical(torch.ops.aten.embedding_dense_backward(g, indices, v, -1, False), embed.dense_gradient(g, embed.Plan(indices), v))


DEPTH_CASES = (
    [(1536, s, scale) for s in (1, 2, 3, 5, 8, 9, 12, 16) for scale in (1e-3, 1., 10., 30.)]
    +[(768, s, scale) for s in (1, 2, 3, 5, 8, 9, 12, 16) for scale in (1., 30.)]
    +[(d, s, scale) for d in (320, 1024, 2048) for s in (1, 5, 9, 16) for scale in (1., 30.)]
)


@pytest.mark.parametrize("d,s,scale", DEPTH_CASES)
def test_depth_attention(d, s, scale):
    from nexttransformer.models.residual import depth_attention
    torch.manual_seed(d+s*31)
    q = (torch.randn(d, device="cuda")*scale).float().requires_grad_()
    srcs = [(torch.randn(2, 64, d, device="cuda")*scale).bfloat16().requires_grad_() for _ in range(s)]
    keys = [(torch.randn(2, 64, d, device="cuda")*scale).bfloat16().requires_grad_() for _ in range(s)]
    g = (torch.randn(2, 64, d, device="cuda")*scale).bfloat16()
    eager = grads(lambda q_, *rest: depth_attention(q_, list(rest[:s]), list(rest[s:])), q, *srcs, *keys, upstream=g)
    fused = grads(lambda q_, *rest: K.DepthMix.apply(K.DepthWeights.apply(q_, *rest[s:]), *rest[:s]),
                  q, *srcs, *keys, upstream=g)
    for a, b in zip(eager, fused): identical(a, b)


def test_depth_attention_wide_range_and_many_sources():
    """Wide dynamic range pins ATen's vec4 sum(-1) order and cuBLAS K=1 subnormal sign semantics; S=24 covers full AttnRes."""
    from nexttransformer.models.residual import depth_attention
    torch.manual_seed(7)
    b, t, d, s = 2, 64, 1536, 24
    scale = torch.exp2(torch.randint(-12, 13, (b, t, d), device="cuda").float())
    q = (torch.randn(d, device="cuda")*torch.exp2(torch.randint(-8, 9, (d,), device="cuda").float())).float().requires_grad_()
    srcs = [(torch.randn(b, t, d, device="cuda")*scale).bfloat16().requires_grad_() for _ in range(s)]
    keys = [(torch.randn(b, t, d, device="cuda")*scale).bfloat16().requires_grad_() for _ in range(s)]
    g = (torch.randn(b, t, d, device="cuda")*scale).bfloat16()
    eager = grads(lambda q_, *rest: depth_attention(q_, list(rest[:s]), list(rest[s:])), q, *srcs, *keys, upstream=g)
    fused = grads(lambda q_, *rest: K.DepthMix.apply(K.DepthWeights.apply(q_, *rest[s:]), *rest[:s]),
                  q, *srcs, *keys, upstream=g)
    for a, b in zip(eager, fused): identical(a, b)


def test_depth_attention_shared_inputs():
    """Multiple depth reads share blocks and keys and can traverse the same graph twice."""
    from nexttransformer.models.residual import depth_attention
    torch.manual_seed(123)
    b, t, d, calls = 2, 128, 1536, 12
    x0 = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    qs = [torch.randn(d, device="cuda", dtype=torch.float32, requires_grad=True) for _ in range(calls)]
    up = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16)

    def run(fused):
        blocks, keys, partial = [], [], x0*1.
        for k in range(calls):
            key = F.rms_norm(partial, (d,))
            is_start = k % 3 == 0
            if fused:
                h = K.DepthMix.apply(K.DepthWeights.apply(qs[k], *keys, key), *blocks, partial)
            else:
                h = depth_attention(qs[k], blocks+[partial], keys+[key])
            if is_start:
                blocks.append(partial)
                keys.append(key)
                partial = None
            out = h*.5
            partial = out if partial is None else partial+out
        first = torch.autograd.grad(h, (x0, *qs), up, retain_graph=True)
        second = torch.autograd.grad(h, (x0, *qs), -up)
        return (h.detach().clone(), *first, *second)

    for a, b in zip(run(False), run(True)): identical(a, b)


def test_depth_attention_async_tables_own_their_staging_memory(monkeypatch):
    """An outstanding host table must remain independently owned on each CUDA stream."""
    class Marker(int):
        def data_ptr(self):
            return int(self)

    device = torch.device("cuda", torch.cuda.current_device())
    streams = [torch.cuda.Stream() for _ in range(2)]
    staging = []
    copy_to = torch.Tensor.to

    def observe_copy(host, target, *, non_blocking):
        assert host.is_pinned() and non_blocking
        staging.append(host)
        return copy_to(host, target, non_blocking=True)

    tables = []
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "to", observe_copy)
        for i in range(8):
            stream = streams[i % len(streams)]
            values = [Marker(i), Marker(i + 100)]
            with torch.cuda.stream(stream):
                tables.append((stream, K._ptr_tensor(values, device), values))
    assert len({host.untyped_storage().data_ptr() for host in staging}) == len(tables)
    for stream, table, values in tables:
        stream.synchronize()
        assert table.tolist() == values


def test_depth_attention_restored_saved_tensors():
    """A backward pass uses the values and layout returned by saved-tensor hooks."""
    from nexttransformer.models.residual import depth_attention
    from nexttransformer.runtime.speedups.patches import fast_depth_attention

    def restore(packed):
        value = packed.cuda()
        if value.ndim < 2:
            return value
        return value.transpose(-2, -1).contiguous().transpose(-2, -1)

    torch.manual_seed(22)
    query = torch.randn(256, device="cuda", requires_grad=True)
    source, key = [torch.randn(2, 16, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                   for _ in range(2)]
    other = torch.randn_like(source)
    upstream = torch.randn_like(source)

    def run(read):
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach().cpu(), restore):
            output = read(query, [source, other], [key, other])
        return torch.autograd.grad(output, (query, source, key), upstream)

    for expected, actual in zip(run(depth_attention), run(fast_depth_attention)):
        identical(expected, actual)


def test_depth_attention_partial_backward(monkeypatch):
    """Two separate outputs can differentiate the same source independently."""
    from nexttransformer.models.residual import depth_attention
    from nexttransformer.runtime.speedups import patches

    torch.manual_seed(19)
    width = 256
    source = torch.randn(2, 16, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    other = torch.randn_like(source)
    queries = [torch.randn(width, device="cuda", requires_grad=True) for _ in range(2)]
    upstream = torch.randn_like(source)
    monkeypatch.setattr(patches, "MERGE", [True])

    def run(read):
        value = source * 1.
        key = F.rms_norm(value, (width,))
        outputs = [read(q, [value, other], [key, other]) for q in queries]
        first = torch.autograd.grad(outputs[0], (source, queries[0]), upstream, retain_graph=True)
        second = torch.autograd.grad(outputs[1], (source, queries[1]), -upstream)
        return (*first, *second)

    for expected, actual in zip(run(depth_attention), run(patches.fast_depth_attention)):
        identical(expected, actual)


def test_depth_attention_fallbacks():
    """Unsupported dtypes, devices, layouts, narrow widths, duplicates and no_grad fall back cleanly."""
    from nexttransformer.models.residual import depth_attention
    from nexttransformer.runtime import speedups
    from nexttransformer.runtime.speedups import patches
    saved = patches.ORIGINAL.get("depth_attention")
    patches.ORIGINAL["depth_attention"] = depth_attention
    try:
        before = speedups.COUNTS.get("depth_attention", 0)
        # CPU
        q_cpu = torch.randn(256, requires_grad=True)
        s_cpu = [torch.randn(2, 16, 256, dtype=torch.bfloat16, requires_grad=True) for _ in range(2)]
        k_cpu = [torch.randn(2, 16, 256, dtype=torch.bfloat16, requires_grad=True) for _ in range(2)]
        assert torch.equal(patches.fast_depth_attention(q_cpu, s_cpu, k_cpu), depth_attention(q_cpu, s_cpu, k_cpu))
        # FP32 and FP64 on CUDA
        for dtype in (torch.float32, torch.float64):
            q = torch.randn(256, device="cuda", dtype=dtype, requires_grad=True)
            srcs = [torch.randn(2, 16, 256, device="cuda", dtype=dtype, requires_grad=True) for _ in range(2)]
            keys = [torch.randn(2, 16, 256, device="cuda", dtype=dtype, requires_grad=True) for _ in range(2)]
            assert torch.equal(patches.fast_depth_attention(q, srcs, keys), depth_attention(q, srcs, keys))
        # Non-contiguous
        q = torch.randn(256, device="cuda", requires_grad=True)
        nc = torch.randn(16, 2, 256, device="cuda", dtype=torch.bfloat16).transpose(0, 1).requires_grad_()
        k_ok = torch.randn(2, 16, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        identical(patches.fast_depth_attention(q, [nc, k_ok], [k_ok, nc]), depth_attention(q, [nc, k_ok], [k_ok, nc]))
        # Unaligned pointer (shifted by 1 BF16 element -> data_ptr % 16 == 2)
        base = torch.randn(2*16*256+1, device="cuda", dtype=torch.bfloat16)
        unaligned = base[1:].view(2, 16, 256).requires_grad_()
        assert unaligned.data_ptr() % 16 != 0
        identical(patches.fast_depth_attention(q, [unaligned], [k_ok]), depth_attention(q, [unaligned], [k_ok]))
        # Narrow width (D=128) and tiny batch (M=8 < 16)
        q128 = torch.randn(128, device="cuda", requires_grad=True)
        s128 = [torch.randn(2, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)]
        identical(patches.fast_depth_attention(q128, s128, s128), depth_attention(q128, s128, s128))
        s_tiny = [torch.randn(1, 8, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)]
        identical(patches.fast_depth_attention(q, s_tiny, s_tiny), depth_attention(q, s_tiny, s_tiny))
        # Duplicate sources and no_grad
        s_ok = torch.randn(2, 16, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        identical(patches.fast_depth_attention(q, [s_ok, s_ok], [k_ok, s_ok]), depth_attention(q, [s_ok, s_ok], [k_ok, s_ok]))
        with torch.no_grad():
            identical(patches.fast_depth_attention(q, [s_ok], [k_ok]), depth_attention(q, [s_ok], [k_ok]))
        assert speedups.COUNTS.get("depth_attention", 0) == before
    finally:
        if saved is None: patches.ORIGINAL.pop("depth_attention", None)
        else: patches.ORIGINAL["depth_attention"] = saved


def _check_depth_model_gradients(directory, optimized):
    from dataclasses import replace
    from nexttransformer.models.config import debug_config
    from nexttransformer.models.lm import build_model
    from nexttransformer.models.plugins import load
    from nexttransformer.runtime import speedups

    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.use_deterministic_algorithms(True)
    if optimized:
        load("hydra")  # Exercise both existing module aliases and plugins loaded after install.
        speedups.install("exact")

    def bits(tensor):
        view = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[tensor.dtype]
        return tensor.detach().cpu().contiguous().view(view)

    def check(expected, actual, method):
        assert actual.keys() == expected.keys(), method
        for name, value in actual.items():
            assert expected[name].dtype == value.dtype and torch.equal(expected[name], value), (method, name)

    for method in ("attnres", "hydra", "attnres_full_canon_abcd", "canon_depth_lab", "ngram_canon_attnres"):
        config = debug_config(method, sequence_len=64)
        options = dict(config.options)
        if method == "ngram_canon_attnres":
            options["ngram_dim"] = 128  # Its two unprojected lookups span the 256-wide model.
        config = replace(config, width=256, mlp_width=1024, heads=2, layers=4, options=options)
        model = build_model(config, "cuda", seed=0).train()
        torch.manual_seed(21)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "depth_quer" in name:
                    parameter.normal_(0, 0.025)
        idx = torch.randint(0, config.vocab_size, (2, config.sequence_len), device="cuda")
        speedups.COUNTS.clear()
        loss = model(idx, torch.roll(idx, -1, 1))
        if optimized:
            assert speedups.COUNTS.get("depth_attention", 0) > 0, method
        for retain in (True, False):
            model.zero_grad(set_to_none=True)
            loss.backward(retain_graph=retain)
            gradients = {name: bits(p.grad) for name, p in model.named_parameters() if p.grad is not None}
            if retain:
                first = gradients
            else:
                check(first, gradients, method)
        result = {"loss": bits(loss), **first}
        path = Path(directory) / f"{method}.pt"
        if optimized:
            check(torch.load(path, weights_only=True), result, method)
        else:
            torch.save(result, path)


def test_depth_attention_install_covers_builtin_and_plugins(tmp_path):
    """Compare loss and both backward passes bitwise for every depth-attention model."""
    script = ("import sys\nfrom tests.test_speedups import _check_depth_model_gradients\n"
              "_check_depth_model_gradients(sys.argv[1], sys.argv[2] == 'exact')")
    for mode in ("eager", "exact"):
        run = subprocess.run([sys.executable, "-c", script, str(tmp_path), mode],
                             cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
                             env={**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
        assert run.returncode == 0, run.stderr[-3000:]

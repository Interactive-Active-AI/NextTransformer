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


@pytest.mark.parametrize("scale", [1., 30., 1e-3])
def test_add_mix_norm(scale):
    torch.manual_seed(0)
    u, d, x0 = ((torch.randn(4, 256, 1536, device="cuda")*scale).bfloat16().requires_grad_() for _ in range(3))
    p, q = torch.tensor([1.1234, .9], device="cuda", requires_grad=True), torch.tensor([.1877, .05], device="cuda", requires_grad=True)
    up = [torch.randn_like(u) for _ in range(2)]
    def eager(a, b, uu, dd, xx0):
        x = uu+dd
        s = a[0]*x+b[0]*xx0
        return s, F.rms_norm(s, (1536,))
    fused = lambda a, b, uu, dd, xx0: K.AddMixNorm.apply(b[0], xx0, a[0], uu, dd)
    for r, t in zip(pair_grads(eager, (p, q, u, d, x0), up), pair_grads(fused, (p, q, u, d, x0), up)): identical(r, t)


def test_add_mix_norm_shared_x0():
    """Layer 0 uses MixNorm over x0, subsequent layers fuse previous residual add via AddMixNorm with shared GradSum."""
    torch.manual_seed(0)
    root = torch.randn(2, 128, 1536, device="cuda").bfloat16().requires_grad_()
    a = torch.tensor([1.1234, .9, 1.3], device="cuda", requires_grad=True)
    b = torch.tensor([.1877, .05, .3], device="cuda", requires_grad=True)
    up = torch.randn_like(root)
    def run_eager():
        x = x0 = root*1
        for i in range(3):
            s = a[i]*x+b[i]*x0
            y = F.rms_norm(s, (1536,))
            x = s+y.square()
        return torch.autograd.grad(x, (root, a, b), up)
    def run_fused():
        x = x0 = root*1
        x0.grad_sum = K.GradSum()
        pending = None
        for i in range(3):
            if pending is None:
                s, y = K.MixNorm.apply(b[i], x0, a[i], x, x0.grad_sum)
            else:
                s, y = K.AddMixNorm.apply(b[i], x0, a[i], pending[0], pending[1], x0.grad_sum)
            m = y.square()
            if i < 2:
                pending = (s, m)
            else:
                x = s+m
        return torch.autograd.grad(x, (root, a, b), up)
    for r, t in zip(run_eager(), run_fused()): identical(r, t)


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


@pytest.mark.parametrize("n", [2, 4, 8])
@pytest.mark.parametrize("iterations", [1, 5, 20])
@pytest.mark.parametrize("scale", [1e-3, 1., 10., 30.])
def test_sinkhorn_knopp(n, iterations, scale):
    from nexttransformer.models.residual import sinkhorn_knopp
    from nexttransformer.runtime.speedups import hyper as H
    torch.manual_seed(n * 100 + iterations * 7)
    x = (torch.randn(2, 64, n, n, device="cuda", dtype=torch.float32) * scale).requires_grad_()
    g = torch.randn_like(x)
    eager = grads(lambda t: sinkhorn_knopp(t, iterations), x, upstream=g)
    fused = grads(lambda t: H.SinkhornKnopp.apply(t, iterations), x, upstream=g)
    for a, b in zip(eager, fused): identical(a, b)


@pytest.mark.parametrize("n", [2, 4, 8])
def test_sinkhorn_knopp_extreme_logit_spread(n):
    """Column/row logit spreads > 104 must match log-domain eager bit for bit without NaN or underflow."""
    from nexttransformer.models.residual import sinkhorn_knopp
    from nexttransformer.runtime.speedups import hyper as H
    torch.manual_seed(77 + n)
    x = torch.randn(4, 32, n, n, device="cuda", dtype=torch.float32) * 140.
    x[:, :, 0, :] += 200.
    x = x.requires_grad_()
    g = torch.randn_like(x)
    eager = grads(lambda t: sinkhorn_knopp(t, 20), x, upstream=g)
    fused = grads(lambda t: H.SinkhornKnopp.apply(t, 20), x, upstream=g)
    for a, b in zip(eager, fused):
        assert torch.isfinite(a).all()
        identical(a, b)


@pytest.mark.parametrize("n", [2, 4, 8])
@pytest.mark.parametrize("d", [256, 768, 1024, 1536])
@pytest.mark.parametrize("transposed", [False, True])
def test_hyper_write(n, d, transposed):
    from nexttransformer.models.residual import HyperConnection
    from nexttransformer.runtime.speedups import hyper as H
    torch.manual_seed(n * 13 + d)
    b, t = 2, 64
    scale = torch.exp2(torch.randint(-10, 11, (b, t, n, d), device="cuda").float())
    res_base = (torch.randn(b, t, n, d, device="cuda") * scale).bfloat16()
    if transposed:
        res = res_base.view(b * t, n, d).transpose(1, 2).contiguous().transpose(1, 2).view(b, t, n, d).detach().requires_grad_()
    else:
        res = res_base.detach().requires_grad_()
    out = (torch.randn(b, t, d, device="cuda") * scale[:, :, 0, :]).bfloat16().requires_grad_()
    w = (torch.randn(b, t, n, device="cuda") * torch.exp2(torch.randint(-6, 7, (b, t, n), device="cuda").float())).float().requires_grad_()
    g = (torch.randn(b, t, n, d, device="cuda") * scale).bfloat16()
    eager = grads(HyperConnection.write, res, out, w, upstream=g)
    fused = grads(H.HyperWrite.apply, res, out, w, upstream=g)
    for a, b_ in zip(eager, fused): identical(a, b_)


@pytest.mark.parametrize("n,d,iterations,scale", [
    (2, 256, 5, 1.), (4, 256, 20, 1e-3), (4, 768, 20, 1.), (4, 1024, 5, 10.),
    (4, 1536, 20, 1.), (4, 1536, 20, 30.), (8, 256, 5, 1.), (8, 768, 20, 1.),
])
def test_manifold_hyper_connection_read_write(n, d, iterations, scale):
    from nexttransformer.models.residual import ManifoldHyperConnection
    from nexttransformer.runtime.speedups import patches
    torch.manual_seed(n * 31 + d + iterations)
    b, t = 2, 64
    mod = ManifoldHyperConnection(d, n, 0, 0.01, iterations).cuda().train()
    mod.reset_parameters()
    with torch.no_grad():
        mod.projection.normal_(0, 0.05)
        mod.bias.normal_(0, 0.5)
        mod.gates.fill_(0.25)
    streams = (torch.randn(b, t, n, d, device="cuda") * scale).bfloat16().requires_grad_()
    branch_w = (torch.randn(d, d, device="cuda") * 0.02).bfloat16()
    up = torch.randn_like(streams)

    def run(read_fn, write_fn):
        mod.zero_grad(set_to_none=True); streams.grad = None
        h, mixed, post = read_fn(mod, streams)
        out = h @ branch_w
        y = write_fn(mixed, out, post)
        y.backward(up)
        return [y.detach().clone(), streams.grad.clone(), *(p.grad.clone() for p in mod.parameters())]

    eager = run(ManifoldHyperConnection.read, ManifoldHyperConnection.write)
    saved_maps = ManifoldHyperConnection.maps
    try:
        ManifoldHyperConnection.maps = patches.fast_mhc_maps
        fused = run(patches.fast_mhc_read, patches.fast_hc_write)
    finally:
        ManifoldHyperConnection.maps = saved_maps
    for a, b_ in zip(eager, fused): identical(a, b_)


@pytest.mark.parametrize("n,d,scale", [(2, 256, 1.), (4, 768, 1.), (4, 1536, 1.), (4, 1536, 10.), (8, 256, 1.)])
def test_hyper_connection_read_write(n, d, scale):
    from nexttransformer.models.residual import HyperConnection
    from nexttransformer.runtime.speedups import patches
    torch.manual_seed(n * 19 + d)
    b, t = 2, 64
    mod = HyperConnection(d, n, 0, 0.01).cuda().train()
    mod.reset_parameters()
    with torch.no_grad():
        mod.dynamic_alpha.normal_(0, 0.05)
        mod.dynamic_beta.normal_(0, 0.05)
        mod.alpha_scale.fill_(0.2)
        mod.beta_scale.fill_(0.2)
    streams = (torch.randn(b, t, n, d, device="cuda") * scale).bfloat16().requires_grad_()
    branch_w = (torch.randn(d, d, device="cuda") * 0.02).bfloat16()
    up = torch.randn_like(streams)

    def run(read_fn, write_fn):
        mod.zero_grad(set_to_none=True); streams.grad = None
        h, mixed, beta = read_fn(mod, streams)
        out = h @ branch_w
        y = write_fn(mixed, out, beta)
        y.backward(up)
        return [y.detach().clone(), streams.grad.clone(), *(p.grad.clone() for p in mod.parameters())]

    eager = run(HyperConnection.read, HyperConnection.write)
    fused = run(patches.fast_hc_read, patches.fast_hc_write)
    for a, b_ in zip(eager, fused): identical(a, b_)


def test_hyper_connection_restored_saved_tensors_and_partial_backward():
    """Backward uses saved-tensor hooks' restored layout and handles retain_graph / partial outputs."""
    from nexttransformer.models.residual import ManifoldHyperConnection
    from nexttransformer.runtime.speedups import patches

    def restore(packed):
        value = packed.cuda()
        if value.ndim < 2:
            return value
        return value.transpose(-2, -1).contiguous().transpose(-2, -1)

    torch.manual_seed(41)
    mod = ManifoldHyperConnection(256, 4, 0, 0.01, 5).cuda().train()
    mod.reset_parameters()
    with torch.no_grad():
        mod.projection.normal_(0, 0.05)
        mod.bias.normal_(0, 0.2)
    streams = torch.randn(2, 16, 4, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    up_h = torch.randn(2, 16, 256, device="cuda", dtype=torch.bfloat16)
    up_m = torch.randn_like(streams)

    def run(use_fast):
        saved_maps = ManifoldHyperConnection.maps
        try:
            if use_fast:
                ManifoldHyperConnection.maps = patches.fast_mhc_maps
            read_fn = patches.fast_mhc_read if use_fast else ManifoldHyperConnection.read
            with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach().cpu(), restore):
                h, mixed, _ = read_fn(mod, streams)
            g1 = torch.autograd.grad(h, (streams, *mod.parameters()), up_h, retain_graph=True, allow_unused=True)
            g2 = torch.autograd.grad(mixed, (streams, *mod.parameters()), up_m, allow_unused=True)
            return [t for t in (*g1, *g2) if t is not None]
        finally:
            ManifoldHyperConnection.maps = saved_maps

    for a, b_ in zip(run(False), run(True)): identical(a, b_)


def test_hyper_connection_fallbacks():
    """Unsupported dtypes, devices, layouts, stream counts, eval and no_grad fall back cleanly."""
    from nexttransformer.models.residual import HyperConnection, ManifoldHyperConnection, sinkhorn_knopp
    from nexttransformer.runtime import speedups
    from nexttransformer.runtime.speedups import patches

    saved = {k: patches.ORIGINAL.get(k) for k in ("sinkhorn_knopp", "hc_read", "hc_write", "mhc_maps", "mhc_read")}
    patches.ORIGINAL.update(sinkhorn_knopp=sinkhorn_knopp, hc_read=HyperConnection.read,
                            hc_write=HyperConnection.write, mhc_maps=ManifoldHyperConnection.maps,
                            mhc_read=ManifoldHyperConnection.read)
    try:
        before = speedups.COUNTS.get("hyper_connection", 0)
        # CPU & FP64 & n=3 & non-contiguous & no_grad for sinkhorn_knopp
        x_cpu = torch.randn(2, 16, 4, 4, requires_grad=True)
        assert torch.equal(patches.fast_sinkhorn_knopp(x_cpu, 5), sinkhorn_knopp(x_cpu, 5))
        x_f64 = torch.randn(2, 16, 4, 4, device="cuda", dtype=torch.float64, requires_grad=True)
        assert torch.equal(patches.fast_sinkhorn_knopp(x_f64, 5), sinkhorn_knopp(x_f64, 5))
        x_n3 = torch.randn(2, 16, 3, 3, device="cuda", dtype=torch.float32, requires_grad=True)
        identical(patches.fast_sinkhorn_knopp(x_n3, 5), sinkhorn_knopp(x_n3, 5))
        x_nc = torch.randn(2, 16, 4, 4, device="cuda", dtype=torch.float32).transpose(-1, -2).requires_grad_()
        identical(patches.fast_sinkhorn_knopp(x_nc, 5), sinkhorn_knopp(x_nc, 5))
        x_ok = torch.randn(2, 16, 4, 4, device="cuda", dtype=torch.float32)
        with torch.no_grad():
            identical(patches.fast_sinkhorn_knopp(x_ok, 5), sinkhorn_knopp(x_ok, 5))
        # Fallbacks for HyperConnection.write (narrow D=128, tiny M=8, unaligned, FP64, no_grad)
        r128 = torch.randn(2, 16, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        o128 = torch.randn(2, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w128 = torch.randn(2, 16, 4, device="cuda", dtype=torch.float32, requires_grad=True)
        identical(patches.fast_hc_write(r128, o128, w128), HyperConnection.write(r128, o128, w128))
        rtiny = torch.randn(1, 8, 4, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        otiny = torch.randn(1, 8, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        wtiny = torch.randn(1, 8, 4, device="cuda", dtype=torch.float32, requires_grad=True)
        identical(patches.fast_hc_write(rtiny, otiny, wtiny), HyperConnection.write(rtiny, otiny, wtiny))
        base = torch.randn(2 * 16 * 256 + 1, device="cuda", dtype=torch.bfloat16)
        o_un = base[1:].view(2, 16, 256).requires_grad_()
        r_ok = torch.randn(2, 16, 4, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w_ok = torch.randn(2, 16, 4, device="cuda", dtype=torch.float32, requires_grad=True)
        identical(patches.fast_hc_write(r_ok, o_un, w_ok), HyperConnection.write(r_ok, o_un, w_ok))
        with torch.no_grad():
            identical(patches.fast_hc_write(r_ok, r_ok[:, :, 0], w_ok), HyperConnection.write(r_ok, r_ok[:, :, 0], w_ok))
        # Eval mode fallback for mhc / hc
        mhc_ev = ManifoldHyperConnection(256, 4, 0, 0.01, 5).cuda().eval()
        mhc_ev.reset_parameters()
        s_ev = torch.randn(2, 16, 4, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for a, b_ in zip(patches.fast_mhc_maps(mhc_ev, s_ev), ManifoldHyperConnection.maps(mhc_ev, s_ev)): identical(a, b_)
        hc_ev = HyperConnection(256, 4, 0, 0.01).cuda().eval()
        hc_ev.reset_parameters()
        for a, b_ in zip(patches.fast_hc_read(hc_ev, s_ev), HyperConnection.read(hc_ev, s_ev)): identical(a, b_)
        assert speedups.COUNTS.get("hyper_connection", 0) == before
    finally:
        for k, v in saved.items():
            if v is None: patches.ORIGINAL.pop(k, None)
            else: patches.ORIGINAL[k] = v


def _check_hyper_model_gradients(directory, optimized):
    from dataclasses import replace
    from nexttransformer.models.config import debug_config
    from nexttransformer.models.lm import build_model
    from nexttransformer.runtime import speedups

    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.use_deterministic_algorithms(True)
    if optimized:
        speedups.install("exact")

    def bits(tensor):
        view = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[tensor.dtype]
        return tensor.detach().cpu().contiguous().view(view)

    def check(expected, actual, method):
        assert actual.keys() == expected.keys(), method
        for name, value in actual.items():
            assert expected[name].dtype == value.dtype and torch.equal(expected[name], value), (method, name)

    for method in ("mhc", "hc"):
        config = replace(debug_config(method, sequence_len=64), width=256, mlp_width=1024, heads=2, layers=4)
        model = build_model(config, "cuda", seed=0).train()
        torch.manual_seed(29)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "residual_maps" in name and p.ndim >= 2:
                    p.normal_(0, 0.025)
        idx = torch.randint(0, config.vocab_size, (2, config.sequence_len), device="cuda")
        speedups.COUNTS.clear()
        loss = model(idx, torch.roll(idx, -1, 1))
        if optimized:
            assert speedups.COUNTS.get("hyper_connection", 0) > 0, method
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


def test_hyper_connection_install_covers_mhc_and_hc(tmp_path):
    """Compare loss and both backward passes bitwise for mhc and hc."""
    script = ("import sys\nfrom tests.test_speedups import _check_hyper_model_gradients\n"
              "_check_hyper_model_gradients(sys.argv[1], sys.argv[2] == 'exact')")
    for mode in ("eager", "exact"):
        run = subprocess.run([sys.executable, "-c", script, str(tmp_path), mode],
                             cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
                             env={**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
        assert run.returncode == 0, run.stderr[-3000:]


@pytest.mark.parametrize("t", [16, 512])
def test_hyper_connection_probes_prewarm_and_oom_fallback(monkeypatch, t):
    """Forward pre-warms backward probes before activation peaks, and probe OOM falls back bitwise."""
    from nexttransformer.runtime.speedups import hyper as H

    caches = (H._PRE_FWD_SEQ, H._K1_CANON0, H._RES_TRANS_OK,
              H._HC_FWD_SIMT, H._HC_BWD_SIMT, H._HC_BWD_TRANS_OK)
    saved = [dict(c) for c in caches]
    b, n, d = 2, 4, 256
    m = b * t
    dev = torch.device("cuda", torch.cuda.current_device())
    key = (m, n, d, dev)

    torch.manual_seed(91)
    streams = torch.randn(b, t, n, d, device=dev, dtype=torch.bfloat16, requires_grad=True)
    pre = torch.randn(b, t, n, device=dev, dtype=torch.float32, requires_grad=True)
    res = torch.randn(b, t, n, n, device=dev, dtype=torch.float32, requires_grad=True)
    alpha = torch.randn(b, t, n, n + 1, device=dev, dtype=torch.float32, requires_grad=True)
    gh = torch.randn(b, t, d, device=dev, dtype=torch.bfloat16)
    gm = torch.randn(b, t, n, d, device=dev, dtype=torch.bfloat16)

    def mhc_eager(s, p, r):
        return (torch.einsum("btj,btjd->btd", p.to(s.dtype), s),
                torch.einsum("btij,btjd->btid", r.to(s.dtype), s))

    def hc_eager(s, a):
        mixed = torch.einsum("btjk,btjd->btkd", a.to(s.dtype), s)
        return mixed[:, :, 0], mixed[:, :, 1:]

    try:
        # 1. Pre-warm check: backward probe caches are populated during forward, before backward runs.
        for c in caches:
            c.clear()
        H.MhcReadMix.apply(streams, pre, res)
        assert key in H._PRE_FWD_SEQ and key in H._RES_TRANS_OK and key in H._K1_CANON0
        H.HcReadMix.apply(streams, alpha)
        # Small batches intentionally stay on native BMM without SIMT probes.
        if m < 1024:
            assert key not in H._HC_FWD_SIMT and key not in H._HC_BWD_SIMT
        else:
            assert key in H._HC_FWD_SIMT and key in H._HC_BWD_SIMT
        if not H._HC_BWD_SIMT.get(key, False):
            assert key in H._HC_BWD_TRANS_OK

        # 2. OOM fallback check: probe OOM caches safe fallback values without crashing and stays bit-exact.
        for c in caches:
            c.clear()
        orig_wide = H._wide_bf16
        orig_zeros = torch.zeros
        def oom_wide(*args, **kwargs):
            raise torch.cuda.OutOfMemoryError("simulated probe OOM")
        def oom_zeros(shape, *args, **kwargs):
            if shape == (m, n, 1):
                raise torch.cuda.OutOfMemoryError("simulated k1 probe OOM")
            return orig_zeros(shape, *args, **kwargs)

        monkeypatch.setattr(H, "_wide_bf16", oom_wide)
        monkeypatch.setattr(torch, "zeros", oom_zeros)
        h_mhc, mix_mhc = H.MhcReadMix.apply(streams, pre, res)
        h_hc, mix_hc = H.HcReadMix.apply(streams, alpha)
        monkeypatch.setattr(H, "_wide_bf16", orig_wide)
        monkeypatch.setattr(torch, "zeros", orig_zeros)

        assert H._PRE_FWD_SEQ[key] is False
        assert H._K1_CANON0[key] is None
        if m < 1024:
            assert key not in H._HC_FWD_SIMT and key not in H._HC_BWD_SIMT
        else:
            assert H._HC_FWD_SIMT[key] is False
            assert H._HC_BWD_SIMT[key] is False

        g_mhc_fused = torch.autograd.grad((h_mhc, mix_mhc), (streams, pre, res), (gh, gm))
        e_h, e_mix = mhc_eager(streams, pre, res)
        g_mhc_eager = torch.autograd.grad((e_h, e_mix), (streams, pre, res), (gh, gm))
        for a, b_ in zip((e_h, e_mix, *g_mhc_eager), (h_mhc, mix_mhc, *g_mhc_fused)):
            identical(a, b_)

        g_hc_fused = torch.autograd.grad((h_hc, mix_hc), (streams, alpha), (gh, gm))
        e_h2, e_mix2 = hc_eager(streams, alpha)
        g_hc_eager = torch.autograd.grad((e_h2, e_mix2), (streams, alpha), (gh, gm))
        for a, b_ in zip((e_h2, e_mix2, *g_hc_eager), (h_hc, mix_hc, *g_hc_fused)):
            identical(a, b_)
    finally:
        for c, s in zip(caches, saved):
            c.clear()
            c.update(s)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GradSum backward runs on CUDA")
def test_grad_sum_double_backward_raises():
    """Calling backward twice on a shared GradSum raises BEFORE mutating shared.total, even when pending > 0."""
    from nexttransformer.runtime.speedups.kernels import AddMixNorm, GradSum

    dev = torch.device("cuda")
    b = torch.tensor(0.3, device=dev, dtype=torch.float32, requires_grad=True)
    a = torch.tensor(0.7, device=dev, dtype=torch.float32, requires_grad=True)
    x0 = torch.randn(2, 8, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    u = torch.randn(2, 8, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    d = torch.randn(2, 8, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)

    # Case 1: single forward -> second backward hits pending == 0 and leaves shared.total untouched.
    shared = GradSum()
    s, y = AddMixNorm.apply(b, x0, a, u, d, shared)
    loss = (s.float().sum() + y.float().sum())
    loss.backward(retain_graph=True)
    assert shared.pending == 0
    total_before = shared.total.detach().clone()
    with pytest.raises(RuntimeError, match="GradSum backward called more times than forward"):
        loss.backward()
    assert torch.equal(shared.total.view(torch.uint8), total_before.view(torch.uint8))

    # Case 2: two forwards share one GradSum (pending == 2) -> repeating backward on the same branch raises before mutating.
    shared2 = GradSum()
    s1, y1 = AddMixNorm.apply(b, x0, a, u, d, shared2)
    s2, y2 = AddMixNorm.apply(b, x0, a, u, d, shared2)
    loss1 = (s1.float().sum() + y1.float().sum())
    loss1.backward(retain_graph=True)
    assert shared2.pending == 1
    total2_before = shared2.total.detach().clone()
    with pytest.raises(RuntimeError, match="GradSum backward called more times than forward"):
        loss1.backward()
    assert shared2.pending == 1
    assert torch.equal(shared2.total.view(torch.uint8), total2_before.view(torch.uint8))

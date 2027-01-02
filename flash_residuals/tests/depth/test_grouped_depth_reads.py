"""Gradient and replay tests for the standalone grouped depth reads."""

import pytest
import torch
import torch.nn.functional as F

from flash_residuals.benchmarks.verify_parity import PARITY_PAIRS
from flash_residuals.modules.attnres import AttentionResidualRead
from flash_residuals.modules.msar import DepthRead
from flash_residuals.ops.msar import (
    completed_read_fused,
    completed_read_ref,
    merge_partial,
    source_key,
    temporal,
)
from flash_residuals.utils.precision import HAS_TRITON

cuda = pytest.mark.skipif(not HAS_TRITON or not torch.cuda.is_available(), reason="needs CUDA Triton")


@pytest.mark.parametrize("name", ["attnres", "msar"])
def test_registered_training_gate(name):
    assert PARITY_PAIRS[name] == (name + "_torch", name + "_fast")


def _leaf(*shape, fp32=False):
    return torch.randn(
        *shape, device="cuda", dtype=torch.float32 if fp32 else torch.bfloat16, requires_grad=True
    )


def _close(actual, expected, limit):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    error = (actual.float() - expected.float()).norm()
    assert error <= limit * expected.float().norm() + 1e-6, (error, expected.float().norm())


def _compare(fn, params, upstream, *, replay=False):
    # Create the leaf gradient accumulators on the capture stream too.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _compare_on_stream(fn, params, upstream, replay, stream)
    torch.cuda.current_stream().wait_stream(stream)


def _compare_on_stream(fn, params, upstream, replay, stream):
    def run(fast):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = fn(fast)
        return (*out, *torch.autograd.grad(out, params, upstream))

    expected = run(False)
    actual = run(True)

    def check(a, b):
        for i, (u, v) in enumerate(zip(a, b, strict=True)):
            _close(u, v, 0.005 if i < len(upstream) else 0.015)

    check(actual, expected)
    if replay:
        for _ in range(3):
            run(True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = run(True)
        for _ in range(2):
            with torch.no_grad():
                params[0].mul_(0.875)
            graph.replay()
            check(captured, run(False))


@cuda
@pytest.mark.parametrize("layers,width", [(1, 256), (3, 512), (7, 1536), (4, 3072)])
def test_attnres_history_adjoint(layers, width):
    from flash_residuals.ops.attnres.fast import apply_groups

    torch.manual_seed(44)
    x = _leaf(2, 33, width)
    deltas = [_leaf(*x.shape) for _ in range(2 * layers)]
    reads = [AttentionResidualRead(width).cuda() for _ in range(2 * layers + 1)]
    with torch.no_grad():
        for read in reads:
            read.query.normal_(std=0.02)

    def norm(v):
        return F.rms_norm(v, (width,))

    def sublayer(h, k, *, prenormed):
        return (h if prenormed else norm(h)) * 0.125 + deltas[k]

    def run(fast):
        if fast:
            return (apply_groups(x, layers, reads, sublayer),)
        history, keys = [x], [norm(x)]
        partial = None
        for i, read in enumerate(reads[:-1]):
            v = history if partial is None else [*history, partial]
            k = keys if partial is None else [*keys, norm(partial)]
            delta = sublayer(read(v, k, fused=False), i, prenormed=False)
            partial = delta if partial is None else partial + delta
            if i % 6 == 5 or i == 2 * layers - 1:
                history.append(partial)
                keys.append(norm(partial))
                partial = None
        return (reads[-1](history, keys, fused=False),)

    params = [x, *deltas, *(r.query for r in reads)]
    _compare(run, params, (torch.randn_like(x),), replay=layers == 7)


@cuda
@pytest.mark.parametrize("c,q", [(1, 5), (3, 6), (8, 4), (8, 8), (9, 1)])
def test_completed_read_gradients(c, q):
    torch.manual_seed(48)
    d = 256
    if q == 8:
        values = [_leaf(1, 35, 1, d).expand(-1, -1, 4, -1) for _ in range(c)]
    else:
        values = [_leaf(1, 35, 4, d) for _ in range(c)]
    queries = _leaf(q, 4, d, fp32=True)
    with torch.no_grad():
        queries.mul_(0.02)

    def run(fast):
        if fast:
            out, lse = completed_read_fused(queries, values)
            if c == 1:
                assert out.stride(0) == 0 and out.data_ptr() == values[0].data_ptr()
            return out, lse
        return completed_read_ref(queries, values, [source_key(v) for v in values])

    dy = torch.randn(q, 1, 35, 4, d, device="cuda", dtype=torch.bfloat16)
    dlse = torch.randn(q, 1, 35, 4, device="cuda")
    _compare(run, [*values, queries], (dy, dlse), replay=c in (1, 3))


@cuda
@pytest.mark.parametrize(
    "live,final,zero", [(False, False, False), (True, True, False), (True, False, True)]
)
def test_merge_hpre_prenorm(live, final, zero):
    from flash_residuals.ops.msar.fused import hpre_norm

    torch.manual_seed(51)
    d = 1536
    cv = _leaf(2, 33, 4, d)
    layer = DepthRead(d, fused=False).cuda()
    partial = _leaf(2, 33, d) if live else None
    lse = _leaf(2, 33, 4, fp32=True) if live else None
    with torch.no_grad():
        layer.query.normal_(std=0.02)
        layer.alpha_pre.fill_(0.2)
        layer.bias_pre.normal_(std=0.1)
        if zero:
            cv.zero_()
            partial.zero_()

    def run(fast):
        if fast:
            y, h = hpre_norm(layer, cv, final, lse=lse, partial=partial)
        else:
            streams = cv
            if live:
                p = partial.unsqueeze(-2).expand_as(cv)
                streams = merge_partial(cv, lse, p, source_key(p), layer.query)
            h = layer(streams)
            y = F.rms_norm(h, (d,))
        return (y, h) if final else (y,)

    params = [cv, layer.proj_pre, layer.alpha_pre, layer.bias_pre]
    if live:
        params.extend((layer.query, partial, lse))
    _compare(
        run, params, tuple(torch.randn(2, 33, d, device="cuda") for _ in range(1 + final)), replay=final
    )


@cuda
@pytest.mark.parametrize("length,width", [(7, 128), (1031, 256)])
def test_temporal_gradients(length, width):
    torch.manual_seed(53)
    x = _leaf(2, length, width)
    taps = [_leaf(width, 1, k, fp32=True) for k in (4, 8, 12)]
    with torch.no_grad():
        for w in taps:
            w.mul_(0.1)

    def run(fast):
        return (temporal(x, taps, fused=fast),)

    grad = torch.randn(2, length, 4, width, device="cuda", dtype=x.dtype)
    _compare(run, [x, *taps], (grad,), replay=length == 7)


@cuda
def test_single_source_saved_input_version():
    x = _leaf(1, 7, 4, 128)
    queries = _leaf(5, 4, 128, fp32=True)
    y, _ = completed_read_fused(queries, [x])
    dx, dq = torch.autograd.grad(y, (x, queries), torch.ones_like(y))
    assert torch.equal(dx, torch.full_like(dx, 5))
    assert torch.count_nonzero(dq) == 0
    y, _ = completed_read_fused(queries, [x])
    with torch.no_grad():
        x.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        y.sum().backward()


def test_recompute_uses_msar_oracle():
    assert PARITY_PAIRS["msar_recompute"] == ("msar_torch", "msar_recompute_fast")


@cuda
@pytest.mark.parametrize("c,q,d", [(2, 6, 1536), (8, 4, 256)])
def test_recompute_reads_and_gradients(c, q, d):
    from flash_residuals.ops.msar.fast_read import _read_for_hpre
    from flash_residuals.ops.msar.fused import hpre_norm

    torch.manual_seed(451)
    b, t = 2, 19
    sources = [_leaf(b, t, 4, d) for _ in range(c)]
    reads = [DepthRead(d).cuda() for _ in range(q)]
    with torch.no_grad():
        for layer in reads:
            layer.query.normal_(std=0.02)
            layer.alpha_pre.fill_(0.2)
            layer.bias_pre.normal_(std=0.1)
    partials = [_leaf(b, t, d) for _ in range(q - 1)]

    def run(recompute):
        qs = torch.stack([layer.query for layer in reads])
        v, z, recipes = _read_for_hpre(qs, sources, recompute=recompute)
        assert (recipes is not None) == recompute
        outputs = []
        for i, (cv, cl) in enumerate(zip(v.unbind(0), z.unbind(0))):
            y, h = hpre_norm(
                reads[i],
                cv,
                i == q - 1,
                lse=cl,
                partial=partials[i - 1] if i else None,
                _recipe=recipes[i] if recompute else None,
            )
            outputs.append(y)
            if h is not None:
                outputs.append(h)
        return tuple(outputs)

    params = [*sources, *partials, *(p for layer in reads for p in layer.parameters())]
    upstream = tuple(torch.randn(b, t, d, device="cuda") for _ in range(q + 1))
    _compare(run, params, upstream, replay=c == 2)

    def gradients(recompute):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = run(recompute)
        return torch.autograd.grad(outputs, params, upstream)

    for saved, rebuilt in zip(gradients(False), gradients(True), strict=True):
        assert torch.equal(saved, rebuilt)


@cuda
def test_recompute_storage_and_version_check():
    from flash_residuals.ops.msar.fast_read import _read_for_hpre
    from flash_residuals.ops.msar.fused import hpre_norm

    d = 256
    q = _leaf(2, 4, d, fp32=True)
    sources = [_leaf(1, 11, 4, d) for _ in range(3)]
    layer = DepthRead(d).cuda()
    for c in (1, 9):
        _, _, recipes = _read_for_hpre(q, sources[:1] * c, recompute=True)
        assert recipes is None
    v, _, recipes = _read_for_hpre(q, sources, recompute=True)
    assert not recipes[0][0].requires_grad
    with pytest.raises(ValueError, match="matching MSAR sources"):
        hpre_norm(layer, v[0], _recipe=recipes[0][:-1])
    y, _ = hpre_norm(layer, v.unbind(0)[0], _recipe=recipes[0])
    storage = v.untyped_storage().data_ptr()
    assert all(s.untyped_storage().data_ptr() != storage for s in y.grad_fn.saved_tensors)
    with torch.no_grad():
        sources[-1].zero_()
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        y.sum().backward()


@cuda
@pytest.mark.parametrize("use_lse", [True, False])
def test_recompute_handles_unused_outputs(use_lse):
    from flash_residuals.ops.msar.fast_read import _read_for_hpre

    q = _leaf(2, 4, 128, fp32=True)
    sources = [_leaf(1, 9, 4, 128) for _ in range(3)]

    def run(recompute):
        v, z, _ = _read_for_hpre(q, sources, recompute=recompute)
        return torch.autograd.grad(z.sum() if use_lse else v.sum(), [q, *sources])

    for saved, rebuilt in zip(run(False), run(True), strict=True):
        assert torch.equal(saved, rebuilt)


def test_msar_prefix_is_expanded_before_the_next_read():
    from flash_residuals.benchmarks.model import BenchmarkTransformerLM

    model = BenchmarkTransformerLM(method="msar_torch", width=2, heads=1, layers=1, vocab_size=2)
    delta = torch.tensor([[[2.0, 0.0], [0.0, 6.0]]])
    model._run_sublayer = lambda h, k, prenormed: delta if k == 0 else torch.zeros_like(h)
    with torch.no_grad():
        model.msar_writes[0].taps[0][:, 0, -2] = 1  # K4 copies the previous token.
        model.residual_maps[0].proj_pre.zero_()
        actual = model._msar_hidden(torch.zeros_like(delta))
    # Both the partial's attention weight and the HPre gate are 1/2.
    # A broadcast partial would give [0, 6] at the second token.
    torch.testing.assert_close(actual, torch.tensor([[[0.5, 0.0], [0.5, 1.5]]]), atol=0, rtol=0)


@cuda
@pytest.mark.parametrize(
    "count,queries,width",
    [(1, 5, 256), (3, 6, 1536), (8, 4, 1536), (2, 2, 64), (8, 4, 3072), (6, 2, 4096), (16, 6, 1536)],
)
@pytest.mark.parametrize("recompute", [False, True])
def test_msar_writer_read_and_all_gradients(count, queries, width, recompute):
    from flash_residuals.ops.msar import temporal_ref
    from flash_residuals.ops.msar.fast_read import ordered_key, ordered_read, temporal_ordered
    from flash_residuals.ops.msar.fused import live

    torch.manual_seed(451)
    shape = (2, 19, width)
    sources = [_leaf(2, 19, 4, width) for _ in range(count)]
    raw = _leaf(*shape)
    taps = [_leaf(width, 1, k, fp32=True) for k in (4, 8, 12)]
    # Only the reference branch calls these modules. The optimized path calls live directly.
    reads = [DepthRead(width, fused=False).cuda() for _ in range(queries)]
    with torch.no_grad():
        for tap in taps:
            tap.mul_(0.1)
        for read in reads:
            read.query.normal_(std=0.02)
            read.alpha_pre.fill_(0.2)
            read.bias_pre.normal_(std=0.1)

    def run(fast):
        q = torch.stack([layer.query for layer in reads])
        keys = [(ordered_key if fast else source_key)(source) for source in sources]
        if fast:
            values, lse, recipes = ordered_read(q, sources, keys, recompute=recompute)
        else:
            values, lse = completed_read_ref(q, sources, keys)
        out = []
        for i, (read, v, l) in enumerate(zip(reads, values.unbind(), lse.unbind(), strict=True)):
            # The first read of a new block has no partial.
            p = (temporal_ordered if fast else temporal_ref)(raw, taps) if i else None
            if fast:
                out.append(
                    live(
                        read,
                        v,
                        l,
                        p,
                        history=recipes[i] if recompute else None,
                        raw=raw,
                        taps=taps if i else None,
                    )
                )
            else:
                out.append(read(merge_partial(v, l, p, source_key(p), read.query) if i else v))
        return tuple(out)

    params = [*sources, raw, *taps, *(p for read in reads for p in read.parameters())]
    grads = tuple(torch.randn(*shape, device="cuda") for _ in reads)
    _compare(run, params, grads, replay=count == 3)


@cuda
@pytest.mark.parametrize("recompute", [False, True])
def test_msar_zero_partial_and_empty_prefix_are_distinct(recompute):
    from flash_residuals.ops.msar.fast_read import ordered_key, ordered_read, temporal_ordered
    from flash_residuals.ops.msar.fused import live

    torch.manual_seed(48)
    d = 256
    query = DepthRead(d, fused=False).cuda()
    x = torch.ones(1, 3, 4, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    raw = torch.zeros_like(x[:, :, 0], requires_grad=True)
    taps = [_leaf(d, 1, k, fp32=True) for k in (4, 8, 12)]
    with torch.no_grad():
        query.proj_pre.zero_()

    def run(fast):
        qs = query.query.unsqueeze(0)
        if fast:
            values, lse, recipes = ordered_read(qs, [x], [ordered_key(x)], recompute=recompute)
            p = temporal_ordered(raw, taps)
            recipe = recipes[0] if recompute else None
            empty = live(query, values[0], lse[0], None, history=recipe)
            zero = live(query, values[0], lse[0], p, history=recipe, raw=raw, taps=taps)
        else:
            values, lse = completed_read_ref(qs, [x], [source_key(x)])
            p = temporal(raw, taps, fused=False)
            empty = query(values[0])
            zero = query(merge_partial(values[0], lse[0], p, source_key(p), query.query))
        torch.testing.assert_close(empty, torch.full_like(empty, 2.0), rtol=0, atol=0)
        torch.testing.assert_close(zero, torch.ones_like(zero), rtol=0, atol=0)
        return empty, zero

    grads = tuple(torch.randn(1, 3, d, device="cuda") for _ in range(2))
    _compare(run, [x, raw, *taps, *query.parameters()], grads)


@cuda
@pytest.mark.parametrize("length,width", [(1, 64), (7, 160), (65, 192), (129, 1536)])
def test_ordered_writer_strided_gradients(length, width):
    from flash_residuals.ops.msar import temporal_ref
    from flash_residuals.ops.msar.fast_read import temporal_ordered

    torch.manual_seed(89)
    x = _leaf(2, length, width)
    taps = [_leaf(width, 1, k, fp32=True) for k in (4, 8, 12)]
    upstream = torch.randn(2, 4, length, width, device="cuda", dtype=x.dtype).transpose(1, 2)

    def run(fast):
        return ((temporal_ordered if fast else temporal_ref)(x, taps),)

    _compare(run, [x, *taps], (upstream,))


@cuda
@pytest.mark.parametrize("d", [128, 256, 1536, 2048, 3072, 4096])
def test_partial_rms_and_merged_mean_square(d):
    from flash_residuals.ops.msar.fused import _merge_and_rms, _partial_dr

    torch.manual_seed(114)
    with torch.no_grad():
        x, p = (_leaf(2, 17, 4, d) for _ in range(2))
        q = _leaf(4, d, fp32=True)
        ds = _leaf(2, 17, 4, fp32=True)
        dk = (ds.reshape(-1, 4).T[:, None, :] * q[:, :, None]).permute(2, 0, 1).view_as(p)
        dr = (dk * p).sum(-1)
        torch.testing.assert_close(_partial_dr(p, q, ds), dr, rtol=0, atol=0)
        prob = _leaf(2, 2, 17, 4, fp32=True).softmax(0)
        actual, square = _merge_and_rms(x, p, prob)
        a, b = prob.bfloat16().unbind()
        expected = a.unsqueeze(-1) * x + b.unsqueeze(-1) * p
        mean_square = expected.view(-1, 4 * d).float().square().mean(-1, keepdim=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(square, mean_square, rtol=0, atol=0)
        _, initial_square = _merge_and_rms(x, None, None)
        expected_initial = x.view(-1, 4 * d).float().square().mean(-1, keepdim=True)
        torch.testing.assert_close(initial_square, expected_initial, rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("recompute", [False, True])
@pytest.mark.parametrize("length,width", [(21, 128), (2048, 1536)])
def test_msar_split_read_cross_block_gradients(recompute, length, width):
    """Compare all leaf gradients when only some sublayer outputs have consumers."""
    from flash_residuals.ops.msar.fast_read import KeyBank, ordered_read

    torch.manual_seed(138)
    counts = (5, 6, 4)
    sources = [_leaf(1, length, 4, width) for _ in counts]
    queries = [_leaf(count, 4, width, fp32=True) for count in counts]
    with torch.no_grad():
        for q in queries:
            q.mul_(0.02)

    def run(fast):
        keys = KeyBank(len(counts)) if fast else []
        outputs = []
        for i, (src, q) in enumerate(zip(sources, queries, strict=True)):
            keys.append(src if fast else source_key(src))
            prefix = sources[: i + 1]
            if fast:
                values, lse, _ = ordered_read(q, prefix, keys, recompute=recompute, split=True)
            else:
                values, lse = completed_read_ref(q, prefix, keys)
            # The middle block is used only via its final retrieval and LSE.
            outputs.extend((values[-1], lse[0]))
        return tuple(outputs)

    upstream = tuple(
        g for src in sources for g in (torch.randn_like(src), torch.randn(1, length, 4, device="cuda"))
    )
    _compare(run, [*sources, *queries], upstream, replay=width == 128)


@cuda
@pytest.mark.parametrize("batch", [1, 2])
def test_msar_fused_live_stream_gradients(batch):
    """Exercise both GEMV lane orders with nonzero gates and a strided LSE."""
    from flash_residuals.ops.msar.fused import live

    torch.manual_seed(815)
    t, d = 2048, 1536
    read = DepthRead(d, fused=False).cuda()
    with torch.no_grad():
        read.query.normal_(std=0.02)
        read.alpha_pre.fill_(0.1)
        read.bias_pre.normal_(std=0.1)
    v, p = [_leaf(batch, t, 4, d) for _ in range(2)]
    lse = _leaf(4, 3, batch, t, fp32=True)[:, 1].permute(1, 2, 0)

    def run(fast):
        if fast:
            return (live(read, v, lse, p),)
        return (read(merge_partial(v, lse, p, source_key(p), read.query)),)

    upstream = (torch.randn(batch, t, d, device="cuda"),)
    _compare(run, [v, lse, p, *read.parameters()], upstream)


@cuda
@pytest.mark.parametrize("batch", [1, 2, 4, 6, 8])
def test_msar_causal_filter_gradients(batch):
    """Check time and image reductions separately from the shared raw gradient."""
    from flash_residuals.ops.msar import temporal_ref
    from flash_residuals.ops.msar.fast_read import temporal_ordered

    torch.manual_seed(675)
    length, width = 2048, 128
    raw = _leaf(batch, length, width)
    taps = [_leaf(width, 1, k, fp32=True) for k in (4, 8, 12)]
    g = torch.randn(batch, 4, length, width, device="cuda", dtype=raw.dtype).transpose(1, 2)
    expected = torch.autograd.grad(temporal_ref(raw, taps), taps, g)
    actual = torch.autograd.grad(temporal_ordered(raw, taps), taps, g)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("use_partial", [False, True])
def test_msar_prenorm_rebuild(use_partial):
    """The fused reader must match a BF16 consumer after the FP32 residual norm."""
    from flash_residuals.ops.msar.fused import live

    torch.manual_seed(197)
    b, t, d = 1, 2048, 1536
    read = DepthRead(d).cuda()
    with torch.no_grad():
        read.query.normal_(std=0.02)
        read.alpha_pre.fill_(0.1)
        read.bias_pre.normal_(std=0.1)
    v = _leaf(b, t, 4, d)
    p = _leaf(b, t, 4, d) if use_partial else None
    lse = _leaf(b, t, 4, fp32=True)
    params = [v, read.proj_pre, read.alpha_pre, read.bias_pre]
    if use_partial:
        params.extend([p, lse, read.query])
    dy = torch.randn(b, t, d, device="cuda", dtype=v.dtype)

    def evaluate(fused):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = live(read, v, lse, p, prenorm=fused)
            if not fused:
                h = F.rms_norm(h, (d,)).bfloat16()
        assert h.dtype == dy.dtype
        return h, *torch.autograd.grad(h, params, dy)

    for actual, expected in zip(evaluate(True), evaluate(False), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("length", [65, 128])
@pytest.mark.parametrize("carry_only", [False, True])
def test_msar_raw_carry(length, carry_only):
    """Exercise the shared prefix, strided upstream gradient and an unused expansion."""
    from flash_residuals.ops.msar.fast_read import temporal_ordered

    torch.manual_seed(591)
    x = _leaf(2, length, 128)
    taps = [_leaf(128, 1, k, fp32=True) for k in (4, 8, 12)]
    g = torch.randn(2, 4, length, 128, device="cuda", dtype=x.dtype).transpose(1, 2)
    dc = torch.randn_like(x)
    y, carry = temporal_ordered(x, taps, keep_output=True, return_carry=True)
    torch.testing.assert_close(carry, x, rtol=0, atol=0)
    if carry_only:
        torch.testing.assert_close(torch.autograd.grad(carry, x, dc)[0], dc, rtol=0, atol=0)
        return
    actual = torch.autograd.grad((y, carry), [x, *taps], (g, dc))
    ref = temporal_ordered(x, taps)
    expected = torch.autograd.grad((ref, x + 0), [x, *taps], (g, dc))
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("recompute", [False, True])
def test_msar_deferred_key_schedule(recompute):
    """Leave an intermediate score block unused and replay with a changed source."""
    from flash_residuals.ops.msar.fast_read import KeyBank, ordered_read

    torch.manual_seed(471)
    counts = (5, 6, 4)
    sources = [_leaf(1, 64, 4, 1536) for _ in counts]
    queries = [_leaf(n, 4, 1536, fp32=True) for n in counts]
    with torch.no_grad():
        for q in queries:
            q.mul_(0.02)

    def run(defer):
        bank = KeyBank(len(counts), queries if defer else ())
        results = []
        for i, (s, q) in enumerate(zip(sources, queries, strict=True)):
            bank.append(s)
            _, lse, _ = ordered_read(q, sources[: i + 1], bank, recompute=recompute, split=True)
            if i != 1:
                results.append(lse[0])
        return tuple(results)

    grads = tuple(torch.randn(1, 64, 4, device="cuda") for _ in range(2))
    _compare(run, [*sources, queries[0], queries[2]], grads, replay=True)
    bank = KeyBank(len(counts), queries)
    bank.append(sources[0])
    with pytest.raises(ValueError, match="scheduled block query"):
        ordered_read(queries[0].clone(), sources[:1], bank)


@cuda
def test_msar_projection_tensor_core_matches_gemm():
    from flash_residuals.benchmarks.profiling.check_msar_projection import projection

    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("BF16 mma.sync requires an Ampere or later GPU")
    torch.manual_seed(794)
    x = torch.randn(2048, 4, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(6144, 4, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(projection(x, w.float()), x @ w.T, rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("count", range(1, 9))
def test_msar_score_norm_and_unused_outputs(count):
    from flash_residuals.ops.msar.fast_read import _ScoreNorm

    torch.manual_seed(641 + count)
    # The score GEMM puts the stream dimension first in physical memory.
    x = _leaf(4, 6, count, 2, 1024, fp32=True).permute(1, 2, 3, 4, 0)
    maximum = x.amax(1, keepdim=True).detach()
    exp = (x - maximum).exp()
    total = exp.sum(1, keepdim=True)
    expected = ((exp / total).bfloat16().contiguous(), (maximum + total.log()).squeeze(1))
    actual = _ScoreNorm.apply(x)
    for v, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(v, ref, rtol=0, atol=0)
    grads = tuple(torch.randn_like(t) for t in expected)
    for keep in [(0,), (1,), (0, 1)]:

        def grad(outputs):
            selected = tuple(outputs[i] for i in keep)
            upstream = tuple(grads[i] for i in keep)
            return torch.autograd.grad(selected, x, upstream, retain_graph=True)[0]

        torch.testing.assert_close(grad(actual), grad(expected), rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("groups", [1, 4, 8])
def test_msar_source_adjoint_full_prefix(groups):
    from flash_residuals.ops.msar.fast_read import _source_adjoint_grad
    from flash_residuals.ops.msar.fused import _dot

    torch.manual_seed(741)
    b, t, d = 1, 2048, 1536
    p = _leaf(b, t, 4, d)
    r = _dot(p, mode=2)
    counts = (5, 6, 6, 6, 6, 6, 6, 4)[-groups:]
    qs = [_leaf(n, 4, d, fp32=True) for n in counts]
    ds = [_leaf(4, n, b, t, fp32=True).permute(1, 2, 3, 0) for n in counts]
    with torch.no_grad():
        dk = None
        for q, g in reversed(list(zip(qs, ds, strict=True))):
            block = torch.bmm(q.permute(1, 2, 0), g.permute(3, 0, 1, 2).flatten(2))
            dk = block if dk is None else dk + block
        dk = dk.view(4, d, b, t).permute(2, 3, 0, 1)
        dm = (-0.5 * (dk * p).sum(-1) * r.pow(3)) / d
        expected = (dk * r.unsqueeze(-1) + 2.0 * p.float() * dm.unsqueeze(-1)).bfloat16()
        actual = _source_adjoint_grad(p, r, qs, ds)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("count", [7, 8])
def test_long_query_group_uses_full_key_chain(count):
    from flash_residuals.ops.msar.fast_read import KeyBank, ordered_read

    q = _leaf(count, 4, 1536, fp32=True)
    v = _leaf(1, 64, 4, 1536)
    bank = KeyBank(1, [q])
    bank.append(v)
    values, lse, _ = ordered_read(q, [v], bank)
    assert values.size(0) == count
    grad = torch.autograd.grad(lse[-1].sum(), q)[0]
    assert torch.count_nonzero(grad[-1]) > 0


@cuda
@pytest.mark.parametrize("recompute", [False, True])
def test_sm80_msar_query_gradients(recompute):
    """Catch reduction-order drift before it accumulates across AdamW steps."""
    from flash_residuals.ops.msar.fast_read import KeyBank, ordered_read
    from flash_residuals.ops.msar.fused import live

    if torch.cuda.get_device_capability() != (8, 0):
        pytest.skip("checks the SM80 cuBLAS reduction order")
    torch.manual_seed(42)
    sources = [torch.randn(2, 1024, 4, 1536, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    query = torch.zeros(4, 4, 1536, device="cuda", requires_grad=True)
    bank = KeyBank(len(sources))
    for source in sources:
        bank.append(source)
    _, lse, _ = ordered_read(query, sources, bank, recompute=recompute, split=True)
    _, ref_lse = completed_read_ref(query, sources, [source_key(s) for s in sources])
    upstream = torch.randn_like(ref_lse)
    actual = torch.autograd.grad(lse, query, upstream)[0]
    expected = torch.autograd.grad(ref_lse, query, upstream)[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    reader = DepthRead(1536, fused=False).cuda()
    v, partial = sources[:2]
    normalizer = lse[0].detach()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = live(reader, v, normalizer, partial)
        ref = reader(merge_partial(v, normalizer, partial, source_key(partial), reader.query))
    grad = torch.randn_like(ref)
    actual = torch.autograd.grad(h, reader.query, grad)[0]
    expected = torch.autograd.grad(ref, reader.query, grad)[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

"""Exact checks for the SM90 Block MSAR read, writer carry and score schedules."""

import pytest
import torch

from flash_residuals.modules.msar import DepthRead
from flash_residuals.utils.precision import HAS_TRITON

pytestmark = pytest.mark.skipif(not HAS_TRITON or not torch.cuda.is_available(), reason="needs CUDA Triton")


def _setup(batch):
    from flash_residuals.ops.msar.fast_read import supported

    torch.manual_seed(713)
    reader = DepthRead(1536).cuda()
    with torch.no_grad():
        reader.query.normal_(std=0.025)
        reader.bias_pre.normal_()
        reader.alpha_pre.fill_(0.04)
    raw = torch.randn(batch, 2048, 1536, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    if not supported(raw, reader):
        pytest.skip("the online SM90 reduction schedule is disabled on this stack")
    return raw, reader


@pytest.mark.parametrize("batch", [1, 2, 4, 6, 8])
@pytest.mark.parametrize("replay", [False, True])
def test_online_read_and_carry(batch, replay):
    from flash_residuals.ops.msar.fast_read import online_read, temporal_ordered
    from flash_residuals.ops.msar.fused import _rebuild_value, live

    raw, reader = _setup(batch)
    taps = tuple((torch.randn(1536, 1, k, device="cuda") * 0.05).requires_grad_() for k in (4, 8, 12))
    # A non-contiguous LSE distinguishes stream stride from sublayer stride.
    lse = torch.randn(4, batch, 2048, device="cuda").permute(1, 2, 0).requires_grad_()
    sources = tuple(torch.randn(batch, 2048, 4, 1536, device="cuda", dtype=raw.dtype) for _ in range(2))
    weights = torch.randn(2, batch, 2048, 4, device="cuda").softmax(0).bfloat16()
    v = _rebuild_value(weights, sources).requires_grad_()
    history = (weights, *sources) if replay else None
    dy, future = torch.randn_like(raw), torch.randn_like(raw)
    inputs = (v, lse, raw, *taps, *reader.parameters())

    def run(online):
        if online:
            h, carry = online_read(reader, v, lse, raw, taps, history)
        else:
            p, carry = temporal_ordered(raw, taps, keep_output=not replay, return_carry=True)
            h = live(
                reader, v, lse, p, history=history, raw=raw, taps=taps if replay else None, prenorm=True
            )
        grads = torch.autograd.grad((h, carry), inputs, (dy, future))
        return h.detach(), carry.detach(), *grads

    expected = run(False)
    for result, ref in zip(run(True), expected, strict=True):
        torch.testing.assert_close(result, ref, atol=0, rtol=0)


@pytest.mark.parametrize("batch", [1, 2, 4, 6, 8])
def test_future_scores_match_prefix_gemm(batch):
    from flash_residuals.ops.msar.fast_read import KeyBank, _score

    raw, _ = _setup(batch)
    sizes = (5, 6, 6, 6, 6, 6, 6, 4)
    queries = [torch.randn(n, 4, 1536, device="cuda") for n in sizes]
    reference = KeyBank(8, queries)
    bank = KeyBank(8, queries, online=True)
    for c, q in enumerate(queries):
        v = torch.randn(batch, 2048, 4, 1536, device="cuda", dtype=raw.dtype)
        reference.append(v)
        bank.append(v)
        assert bank.storage is None
        logits = torch.stack([edge[c - i] for i, edge in enumerate(bank.keys)], dim=1)
        torch.testing.assert_close(logits, _score(q, prefix=reference.prefix()), atol=0, rtol=0)


def test_online_shape_fallback():
    from flash_residuals.ops.msar.fast_read import supported

    reader = DepthRead(1536).cuda()
    x = torch.empty(3, 2048, 1536, device="cuda", dtype=torch.bfloat16)
    assert not supported(x, reader)
    assert not supported(x[:2], reader.bfloat16())


@pytest.mark.parametrize(
    "batch,replay", [(1, False), (1, True), (4, False), (4, True), (6, False), (8, False)]
)
def test_online_graph_replay(replay, batch):
    """Capture on a side stream, then change the input before replay."""
    from flash_residuals.ops.msar.fast_read import online_read, temporal_ordered
    from flash_residuals.ops.msar.fused import live

    x, reader = _setup(batch)
    taps = tuple((torch.randn(1536, 1, k, device="cuda") * 0.04).requires_grad_() for k in (4, 8, 12))
    v = torch.randn(batch, 2048, 4, 1536, device="cuda", dtype=x.dtype)
    lse = torch.randn(batch, 2048, 4, device="cuda")
    history = (torch.ones_like(lse, dtype=x.dtype).unsqueeze(0), v) if replay else None
    dy = torch.randn_like(x)

    def evaluate(fused):
        if fused:
            y, _ = online_read(reader, v, lse, x, taps, history)
        else:
            p, _ = temporal_ordered(x, taps, return_carry=True)
            y = live(reader, v, lse, p, prenorm=True)
        return y.detach(), *torch.autograd.grad(y, (x, *taps, *reader.parameters()), dy)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        evaluate(True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = evaluate(True)
    torch.cuda.current_stream().wait_stream(stream)
    for _ in range(3):
        with torch.no_grad():
            x.normal_()
            dy.normal_()
            v.normal_()
        graph.replay()
        for value, expected in zip(actual, evaluate(False), strict=True):
            torch.testing.assert_close(value, expected, atol=0, rtol=0)


@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("carry", [False, True])
def test_writer_tap_tree_and_causal_tail(strided, carry):
    from flash_residuals.ops.msar.fast_read import _expand_grad, _pack, _writer_backward

    raw, reader = _setup(4)
    shape = (4, 1024, 4, 1536)
    x = torch.randn(*shape, device="cuda", dtype=raw.dtype)[:, :, 0]
    if not strided:
        x = x.contiguous()
    dp = torch.randn(*shape, device="cuda", dtype=x.dtype)
    future = torch.randn_like(x) if carry else None
    taps = tuple(torch.randn(1536, 1, k, device="cuda") for k in (4, 8, 12))
    _, _, transposed = _pack(reader.proj_pre, taps)
    rounded = tuple(w.bfloat16() for w in taps)
    expected = _expand_grad(x, dp, taps, rounded, future, True)
    actual = _writer_backward(x, dp, taps, transposed, future)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("count,queries", [(1, 5), (2, 6), (6, 6), (8, 4)])
def test_paired_history_matches_ordered_chain(count, queries):
    from flash_residuals.ops.msar.fast_read import _Values

    raw, _ = _setup(1)
    shape = (1, 2048, 4, 1536)
    sources = [
        torch.randn(*shape, device="cuda", dtype=raw.dtype, requires_grad=True) for _ in range(count)
    ]
    w = torch.randn(queries, count, *shape[:-1], device="cuda", dtype=raw.dtype, requires_grad=True)
    cotangents = [torch.randn_like(sources[0]) for _ in range(queries + count)]

    def run(packed):
        out = _Values.apply(w, True, packed, None, *sources)
        grads = torch.autograd.grad(out, (w, *sources), cotangents)
        return *(v.detach() for v in out[:queries]), *grads

    torch.testing.assert_close(run(True), run(False), atol=0, rtol=0)


@pytest.mark.parametrize("path", ["value", "score", "both"])
def test_history_adjoint_edges(path):
    from flash_residuals.ops.msar.fast_read import KeyBank, _source_adjoint_grad

    raw, _ = _setup(1)
    p = torch.randn(1, 2048, 4, 1536, device="cuda", dtype=raw.dtype, requires_grad=True)
    queries = tuple(torch.randn(n, 4, 1536, device="cuda") for n in (5, 6, 6, 6, 6, 6, 6, 4))
    bank = KeyBank(8, queries, online=True)
    bank.append(p)
    assert bank.values[0].data_ptr() == p.data_ptr()
    outputs, gradients = [], []
    expected = torch.zeros_like(p)
    if path != "value":
        scores = bank.keys[0]
        ds = tuple(torch.randn_like(score) for score in scores)
        outputs.extend(scores)
        gradients.extend(ds)
        expected = _source_adjoint_grad(p, bank.scales[0], queries, ds)
    if path != "score":
        outputs.append(bank.values[0])
        gradients.append(torch.randn_like(p))
        expected = expected + gradients[-1]
    (actual,) = torch.autograd.grad(outputs, p, gradients)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_shared_replay_releases_partial_and_retained_graph(monkeypatch):
    from flash_residuals.ops.msar import fused
    from flash_residuals.ops.msar.fast_read import online_read

    raw, reader = _setup(1)
    shape = (1, 2048, 4, 1536)
    sources = tuple(torch.randn(*shape, device="cuda", dtype=raw.dtype) for _ in range(2))
    weights = torch.randn(3, 2, *shape[:-1], device="cuda").softmax(1).bfloat16()
    taps = tuple(torch.randn(1536, 1, k, device="cuda") * 0.04 for k in (4, 8, 12))
    lse = torch.randn(*shape[:-1], device="cuda")
    dy = torch.randn_like(raw)
    cache = {}
    values = fused._paired_values(sources, weights)
    calls = []
    original = fused._paired_values

    def count(values, weights):
        calls.append(1)
        return original(values, weights)

    monkeypatch.setattr(fused, "_paired_values", count)
    outputs, refs = [], []
    for index, v in enumerate(values):
        grouped = fused._BlockReplay((weights, *sources), index, cache)
        recipe = (weights[index], *sources)
        outputs.append(online_read(reader, v, lse, raw, taps, grouped)[0])
        refs.append(online_read(reader, v, lse, raw, taps, recipe)[0])
    for k in (2, 3, 1):
        before = len(calls)
        got = torch.autograd.grad(outputs[:k], raw, [dy] * k, retain_graph=True)
        ref = torch.autograd.grad(refs[:k], raw, [dy] * k, retain_graph=True)
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
        assert len(calls) == before + 1
        assert not cache


@pytest.mark.parametrize("batch", [1, 2, 4, 6, 8])
@pytest.mark.parametrize("replay", [False, True])
def test_prefix_add_before_window(batch, replay):
    from flash_residuals.ops.msar.fast_read import online_read
    from flash_residuals.ops.msar.fused import _rebuild_value

    raw, reader = _setup(batch)
    taps = tuple((torch.randn(1536, 1, k, device="cuda") * 0.05).requires_grad_() for k in (4, 8, 12))
    prev = torch.randn(batch, 2048, 4, 1536, device="cuda", dtype=raw.dtype)[:, :, 0].requires_grad_()
    sources = tuple(torch.randn(batch, 2048, 4, 1536, device="cuda", dtype=raw.dtype) for _ in range(2))
    weights = torch.randn(2, batch, 2048, 4, device="cuda").softmax(0).bfloat16()
    v = _rebuild_value(weights, sources).requires_grad_()
    lse = torch.randn(batch, 2048, 4, device="cuda", requires_grad=True)
    history = (weights, *sources) if replay else None
    dy, future = torch.randn_like(raw), torch.randn_like(raw)
    inputs = (v, lse, prev, raw, *taps, *reader.parameters())

    def run(fused):
        if fused:
            h, carry = online_read(reader, v, lse, raw, taps, history, prev)
        else:
            h, carry = online_read(reader, v, lse, prev + raw, taps, history)
        grads = torch.autograd.grad((h, carry), inputs, (dy, future))
        return h.detach(), carry.detach(), *grads

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)


@pytest.mark.parametrize("path", ["both", "last", "early", "sparse"])
def test_tail_values_match_separate_reads(path):
    from flash_residuals.ops.msar.fast_read import _TailValues, _Values

    raw, _ = _setup(1)

    def new(*shape):
        return torch.randn(*shape, device="cuda", dtype=raw.dtype, requires_grad=True)

    shape = (1, 128, 4)
    sources = tuple(new(*shape, 1536) for _ in range(8))
    w1, w2 = new(6, 7, *shape), new(4, 8, *shape)
    inputs = (w1, w2, *sources)
    a = _Values.apply(w1, True, True, None, *sources[:7])
    b = _Values.apply(w2, True, True, None, *a[6:], sources[-1])
    r = _TailValues.apply(w1, None, *sources[:7])
    s = _TailValues.apply(w2, None, *sources, *r[6:])
    ref = a[:6] + b[:4]
    out = r[:6] + s
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    idx = {"both": range(10), "last": range(6, 10), "early": range(6), "sparse": [0, 3, 7, 9]}[path]
    for _ in range(2):
        # Offset storage probes the alignment fallback of the async copies.
        d = [
            torch.randn(sources[0].numel() + 1, device="cuda", dtype=raw.dtype)[1:].view_as(sources[0])
            for i in idx
        ]

        def backward(y):
            return torch.autograd.grad([y[i] for i in idx], inputs, d, allow_unused=True, retain_graph=True)

        torch.testing.assert_close(backward(out), backward(ref), rtol=0, atol=0)


@pytest.mark.parametrize(
    "batch, count", [(1, 2), (1, 7), (2, 3), (2, 6), (4, 4), (4, 7), (6, 5), (8, 6), (8, 7), (8, 8)]
)
@pytest.mark.parametrize("replay", [False, True])
def test_history_mix_projects_first_reader(batch, count, replay):
    from flash_residuals.ops.msar.fast_read import GroupHead, _Values, history_read
    from flash_residuals.ops.msar.fused import _BlockReplay

    raw, reader = _setup(batch)
    shape = (batch, 2048, 4)
    q = 4 if count == 8 else 6
    sources = tuple(
        torch.randn(*shape, 1536, device="cuda", dtype=raw.dtype, requires_grad=True) for _ in range(count)
    )
    weights = torch.randn(q, count, *shape, device="cuda").softmax(1).to(raw.dtype).requires_grad_()
    inputs = (weights, *sources, reader.proj_pre, reader.alpha_pre, reader.bias_pre)
    dy = torch.randn_like(raw)

    def run(fused):
        head = GroupHead(reader, replay=replay) if fused else None
        values = _Values.apply(weights, True, True, head, *sources)[:q]
        if head is None:
            h = history_read(reader, values[0], None)
        else:
            assert head.prepared is not None
            if replay:
                assert values[0].stride() == (0, 0, 0, 0)
            recipe = _BlockReplay((weights, *sources), 0, {}) if replay else None
            h = head.read(values[0], recipe)
            assert head.prepared is None
        grads = torch.autograd.grad(h, inputs, dy)
        return h.detach(), *(v.detach() for v in values[int(replay) :]), *grads

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)


@pytest.mark.parametrize("cached", [False, True])
def test_online_kernel_on_fresh_thread(cached):
    from concurrent.futures import ThreadPoolExecutor

    from flash_residuals.ops.msar.fast_read import _compile

    raw, _ = _setup(1)
    device = raw.device
    if device.index != 0:
        pytest.skip("The new worker starts on logical device zero")
    shape = (1, 4, 4, 1536)
    xs = [torch.zeros(shape, device=device, dtype=raw.dtype) for _ in range(12)]
    w = torch.zeros((4, 8, 1, 4, 4), device=device, dtype=raw.dtype)
    dw = torch.full_like(w, float("nan"))
    dv = torch.full_like(xs[0], float("nan"))
    args = [w, dw, *xs[:7], *xs[8:], xs[7], dv]

    def build():
        return _compile(device, "TAIL", "tail_value_grad", {"MIDDLE": 0, "LAST": 1})

    kernel = build() if cached else None
    torch.cuda.synchronize()

    def run():
        (kernel or build())(grid=(16, 1, 1), block=(384, 1, 1), args=args)

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(run).result()
    torch.cuda.synchronize()
    assert torch.count_nonzero(dv) == torch.count_nonzero(dw) == 0


@pytest.mark.parametrize("path", ["all", "first", "second", "third", "last", "sparse"])
def test_two_paired_reads_with_incoming_gradients(path):
    from flash_residuals.ops.msar.fast_read import _TailValues, _Values

    raw, _ = _setup(1)
    shape = (1, 128, 4)

    def new(*dims):
        return torch.randn(*dims, device="cuda", dtype=raw.dtype, requires_grad=True)

    sources = tuple(new(*shape, 1536) for _ in range(8))
    weights = tuple(new(4 if c == 8 else 6, c, *shape) for c in range(5, 9))
    inputs = (*weights, *sources)

    def forward(paired):
        values = sources[:4]
        edges = ()
        outputs = ()
        for i, w in enumerate(weights):
            q, c = w.shape[:2]
            values = (*values, sources[c - 1])
            if paired:
                block = _TailValues.apply(w, None, *values, *edges)
                if c <= 6:
                    values = block[q : q + c]
                    edges = block[q + c :]
                else:
                    edges = block[q:]
            else:
                block = _Values.apply(w, True, True, None, *values)
                values = block[q:]
            outputs += block[:q]
        return outputs

    ref, test = forward(False), forward(True)
    torch.testing.assert_close(test, ref, rtol=0, atol=0)
    idx = {
        "all": range(22),
        "first": range(6),
        "second": range(6, 12),
        "third": range(12, 18),
        "last": range(18, 22),
        "sparse": [1, 7, 12, 21],
    }[path]
    for offset in (0, 1):
        grads = [
            torch.randn(sources[0].numel() + offset, device="cuda", dtype=raw.dtype)[offset:].view_as(
                sources[0]
            )
            for _ in idx
        ]

        def backward(ys):
            return torch.autograd.grad(
                [ys[i] for i in idx], inputs, grads, allow_unused=True, retain_graph=True
            )

        torch.testing.assert_close(backward(test), backward(ref), rtol=0, atol=0)


@pytest.mark.parametrize("layout", ["first", "strided", "dense", "unaligned"])
@pytest.mark.parametrize("upstream", ["dense", "strided"])
def test_completed_source_and_scale(layout, upstream):
    from flash_residuals.ops.msar.fast_read import completed_source, temporal_ordered
    from flash_residuals.ops.msar.fused import _dot

    raw, _ = _setup(2)
    b, t, d = raw.shape
    kw = dict(device=raw.device, dtype=raw.dtype, requires_grad=True)
    taps = tuple((torch.randn(d, 1, k, device=raw.device) * 0.03).requires_grad_() for k in (4, 8, 12))
    prev = None
    if layout == "strided":
        prev = torch.randn(b, t, 4, d, **kw)[:, :, 0]
    elif layout == "dense":
        prev = torch.randn(b, t, d, **kw)
    elif layout == "unaligned":
        prev = torch.randn(raw.numel() + 1, **kw)[1:].view_as(raw)
    y, r = completed_source(raw, taps, prev)
    ref = temporal_ordered(
        raw if prev is None else prev + raw, taps, keep_output=True, return_carry=prev is not None
    )
    if prev is not None:
        ref = ref[0]
    torch.testing.assert_close(y, ref, rtol=0, atol=0)
    assert not r.requires_grad
    torch.testing.assert_close(r, _dot(ref.detach(), mode=2), rtol=0, atol=0)
    inputs = (raw, *taps) if prev is None else (raw, prev, *taps)
    grad = (
        torch.randn_like(y)
        if upstream == "dense"
        else torch.randn(b, t, d, 4, device=y.device, dtype=y.dtype).transpose(-2, -1)
    )
    torch.testing.assert_close(
        torch.autograd.grad(y, inputs, grad), torch.autograd.grad(ref, inputs, grad), rtol=0, atol=0
    )


@pytest.mark.parametrize("tokens,first", [(2048, 2), (4096, 1), (8192, 0), (16384, 0)])
def test_source_grouped_query_partials(tokens, first):
    from flash_residuals.ops.msar.fast_read import _query_grad, _QueryTiles, _source_queries

    raw, _ = _setup(1)
    widths = (5, 6, 6, 6, 6, 6, 6, 4)
    shape = (tokens // 2048, 2048, 4)
    qs = [torch.randn(q, 4, 1536, device="cuda", requires_grad=True) for q in widths]
    ps = [torch.randn(*shape, 1536, dtype=raw.dtype, device="cuda") for _ in widths]
    scales = [torch.randn(*shape, device="cuda") for _ in widths]
    ds = [torch.randn(4, q, (j + 1) * tokens, device="cuda") for j, q in enumerate(widths)]
    edges = [_QueryTiles.apply(q, j + 1, tokens) for j, q in enumerate(qs)]
    targets, grads = [], []
    for i, (p, r) in enumerate(zip(ps, scales, strict=True)):
        start = max(i, first)
        scores = [
            s[..., i * tokens : (i + 1) * tokens].reshape(4, -1, *shape[:2]).permute(1, 2, 3, 0)
            for s in ds[start:]
        ]
        parts = _source_queries(p, r, qs[start:], scores)
        targets.extend(edge[i] for edge in edges[start:])
        grads.extend(parts)
    got = torch.autograd.grad(targets, qs[first:], grads)
    for j, dq in enumerate(got, first):
        ref = _query_grad(ds[j], ps[: j + 1], scales[: j + 1])
        torch.testing.assert_close(dq, ref, atol=0, rtol=0)


@pytest.mark.parametrize("nq", [4, 5, 10, 16, 17, 35])
def test_segmented_score_columns(nq):
    from flash_residuals.ops.msar.fast_read import _seg, _tile_scores

    x, _ = _setup(1)
    p = torch.randn(1, 2048, 4, 1536, dtype=x.dtype, device=x.device)
    q = torch.randn(nq, 4, 1536, device=x.device)
    r = torch.randn(*p.shape[:3], device=x.device)
    ref = q.new_empty(4, nq, 1, 2048)
    got = torch.empty_like(ref)
    _seg[(128, 4, (nq + 7) // 8)](p, r, q, ref, 2048, nq, 16, 8, num_warps=4, enable_fp_fusion=False)
    assert _tile_scores(p, r, q, got, 2048)
    torch.testing.assert_close(got, ref, rtol=0, atol=0)


@pytest.mark.parametrize("batch", [1, 2, 4, 6, 8])
@pytest.mark.parametrize("replay", [False, True])
def test_history_only_read_with_prenorm(batch, replay):
    from flash_residuals.ops.msar.fast_read import history_read
    from flash_residuals.ops.msar.fused import _BlockReplay, _paired_values, live

    x, reader = _setup(batch)
    s = tuple(torch.randn(batch, 2048, 4, 1536, dtype=x.dtype, device=x.device) for _ in range(2))
    lse = torch.randn(*s[0].shape[:-1], device=x.device)
    w = torch.randn(1, 2, *s[0].shape[:-1], device=x.device).softmax(1).bfloat16()
    v = _paired_values(s, w)[0].requires_grad_()
    history = _BlockReplay((w, *s), 0, {}) if replay else None
    ref = live(reader, v, lse, None, prenorm=True)
    actual = history_read(reader, v, history)
    torch.testing.assert_close(actual, ref, atol=0, rtol=0)
    dy = torch.randn_like(ref)
    inputs = (v, reader.proj_pre, reader.alpha_pre, reader.bias_pre)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, dy), torch.autograd.grad(ref, inputs, dy), atol=0, rtol=0
    )


@pytest.mark.parametrize("batch", [1, 2, 4, 6, 8])
@pytest.mark.parametrize("replay", [False, True])
def test_terminal_skip(batch, replay):
    from flash_residuals.ops.msar.fast_read import online_read, temporal_ordered
    from flash_residuals.ops.msar.fused import _rebuild_value, live

    raw, reader = _setup(batch)
    prev = torch.randn_like(raw, requires_grad=True)
    taps = tuple((torch.randn(1536, 1, k, device="cuda") * 0.05).requires_grad_() for k in (4, 8, 12))
    lse = torch.randn(4, batch, 2048, device="cuda").permute(1, 2, 0).requires_grad_()
    sources = tuple(torch.randn(batch, 2048, 4, 1536, device="cuda", dtype=raw.dtype) for _ in range(2))
    weights = torch.randn(2, batch, 2048, 4, device="cuda").softmax(0).bfloat16()
    v = _rebuild_value(weights, sources).requires_grad_()
    history = (weights, *sources) if replay else None
    dy, ds = torch.randn_like(raw), torch.randn_like(raw, dtype=torch.float32)
    inputs = (v, lse, raw, prev, *taps, *reader.parameters())

    def run(online, skip_only=False):
        if online:
            out, _, skip = online_read(reader, v, lse, raw, taps, history, prev, terminal=True)
        else:
            prefix = prev + raw
            p, carry = temporal_ordered(prefix, taps, keep_output=not replay, return_carry=True)
            skip = live(
                reader, v, lse, p, history=history, raw=carry, taps=taps if replay else None, prenorm=False
            )
            out = torch.nn.functional.rms_norm(skip, (1536,)).bfloat16()
        if skip_only:
            grads = torch.autograd.grad(skip, inputs, ds)
        else:
            grads = torch.autograd.grad((out, skip), inputs, (dy, ds))
        return out.detach(), skip.detach(), *grads

    for skip_only in [False, True] if batch == 1 else [False]:
        expected = run(False, skip_only)
        for result, ref in zip(run(True, skip_only), expected, strict=True):
            torch.testing.assert_close(result, ref, atol=0, rtol=0)


@pytest.mark.parametrize("channels", [8, 16])
def test_packed_launch_uses_current_stream(channels):
    """One compiled entry point can be captured and replayed with new inputs."""
    from flash_residuals.ops.msar.fast_read import _Launch, _writer_kernel

    raw, _ = _setup(1)
    launch = _writer_kernel(raw.device, channels)

    if not isinstance(launch, _Launch):
        pytest.skip("the packed argument launcher is unavailable")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        x = raw.detach()
        grad = torch.randn(1, 2048, 4, 1536, dtype=raw.dtype, device=raw.device)
        taps = torch.randn(24, 1536, dtype=raw.dtype, device=raw.device)

        def outputs():
            return torch.empty_like(x), torch.empty(1, 24, 1536, device=x.device)

        got, ref = outputs(), outputs()
        inputs = [x, grad, taps, x]

        def run(k, out):
            k(
                grid=(1536 // channels, 1, 1),
                block=(16 * channels, 1, 1),
                args=[*inputs, *out, 2048, 1536, 1],
            )

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run(launch, got)
        for _ in range(2):
            x.normal_()
            graph.replay()
            run(launch.kernel, ref)
            for a, b in zip(got, ref, strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize("batch", [1, 2, 4, 6, 8])
def test_gate_reduction_order(batch):
    """Both gate reductions must follow their PyTorch FP32 trees before conversion."""
    from flash_residuals.ops.msar.fast_read import _finish_writer, _history_gate_parts

    x, _ = _setup(batch)
    m = 2048 * batch
    splits = 11 if m > 8192 else 5

    def fp(*shape):
        return torch.randn(*shape, device=x.device)

    a, b = fp(m, 4), fp(m, 4)
    parts = fp(2, 512, 4)
    ga, gb = fp(1), fp(4)
    pw = fp(splits, 6144, 4)
    pq = fp(8, 6144)
    _history_gate_parts[(32,)](a, b, parts, m, num_warps=2)
    weights = tuple(fp(1536, k) for k in (4, 8, 12))
    w, q = fp(6144, 4), fp(4, 1536)
    _finish_writer[(33, 12)](
        fp(batch, 24, 1536),
        *weights,
        parts,
        ga,
        gb,
        pw,
        pq,
        w,
        q,
        batch,
        splits,
        64,
        num_warps=4,
        enable_fp_fusion=False,
    )
    target = torch.zeros_like(w)
    for piece in pw:
        target += piece
    torch.testing.assert_close(w, target.bfloat16().float(), atol=0, rtol=0)
    for span in (4, 2, 1):
        pq = pq[:span] + pq[span:]
    torch.testing.assert_close(q, pq.view_as(q), atol=0, rtol=0)
    for u, ref in zip(parts, (a, b), strict=True):
        acc = torch.zeros_like(u)
        for piece in ref.view(-1, 512, 4):
            acc += piece
        torch.testing.assert_close(u, acc, atol=0, rtol=0)
    torch.testing.assert_close(ga, a.sum().reshape(1).bfloat16().float(), atol=0, rtol=0)
    torch.testing.assert_close(gb, b.sum(0).bfloat16().float(), atol=0, rtol=0)


@pytest.mark.parametrize(
    "batch,replay_time",
    [(b, None) for b in (1, 2, 4, 6, 8)]
    + [(b, 2048) for b in (1, 2, 4, 6, 8)]
    + [(b, 1024) for b in (1, 2, 4)],
)
def test_cross_token_reductions(batch, replay_time):
    """Check the actual TMA entry and both reduction trees against the unfused path."""
    from flash_residuals.ops.msar.fast_read import (
        _fused_weight_query,
        _pack,
        contraction,
        replay_contraction,
        temporal_ordered,
    )

    x, _ = _setup(batch)
    m = batch * 2048
    kernel = (
        contraction(x.device, m) if replay_time is None else replay_contraction(x.device, m, replay_time)
    )
    if kernel is None:
        pytest.skip("TMA tensor map encoding unavailable")

    def sample(*shape, dtype=torch.float32):
        return torch.randn(*shape, device=x.device, dtype=dtype)

    v = sample(m, 4, 1536, dtype=x.dtype)
    if replay_time is None:
        p = sample(m, 4, 1536, dtype=x.dtype)
    else:
        raw = x.detach().view(-1, replay_time, 1536)
        raw[:, -11:].mul_(8)
        taps = tuple(sample(1536, 1, k) * 0.05 for k in (4, 8, 12))
        p = temporal_ordered(raw, taps).view(m, 4, 1536)
        _, _, transposed = _pack(sample(6144, 4), taps)
    a = sample(2, m, 4).softmax(0)
    y = sample(m, 4, dtype=x.dtype)
    r, ds = (sample(m, 4) for _ in range(2))
    split = 11 if m > 8192 else 5
    span = ((m + 8 * split - 1) // (8 * split)) * 8
    pw = v.new_empty((split, 6144, 4), dtype=torch.float32 if m == 4096 else torch.bfloat16)
    pq = r.new_empty((8, 6144))
    ref = pw, pq
    _fused_weight_query[(96 * (split + 8),)](
        v,
        p,
        a,
        y,
        r,
        ds,
        pw,
        pq,
        m,
        split,
        span,
        64,
        16,
        16,
        num_warps=1,
        num_stages=2,
        enable_fp_fusion=False,
    )
    # Leave nonzero padding. TMA may stage it but no MMA should consume it.
    aux = sample(12 * (m + 8) + 16 * m, dtype=x.dtype)
    weights, proj, meta = aux.split((8 * (m + 8), 4 * (m + 8), 16 * m))
    weights.view(4, -1, 2, 2)[:, 4:] = a.view(2, -1, 2, 4).permute(3, 1, 0, 2)
    proj.view(-1, 4, 2)[4:] = y.view(-1, 2, 4).transpose(1, 2)
    meta.view(torch.float32).view(4, m, 2).copy_(torch.stack((r.T, ds.T), -1))
    actual = (torch.empty_like(pw), torch.empty_like(pq))
    da, db = sample(m, 4), sample(m, 4)
    gate = sample(2, 512, 4)
    if replay_time is None:
        kernel(v, p, aux, *actual, da, db, gate)
    else:
        kernel(v, raw, aux, *actual, transposed, da, db, gate)
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    for part, source in zip(gate, (da, db), strict=True):
        expected = torch.zeros_like(part)
        for chunk in source.view(-1, 512, 4):
            expected += chunk
        torch.testing.assert_close(part, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "b,time,overlap",
    [(4, 1024, False), (4, 2048, False), (6, 2048, False), (8, 2048, False), (8, 2048, True)],
)
@pytest.mark.parametrize("stride,carry", [(1, False), (4, False), (1, True), (4, True)])
def test_writer_window_batch_boundaries(b, time, overlap, stride, carry):
    from flash_residuals.ops.msar.fast_read import _writer_kernel, writer_tiles

    raw, _ = _setup(1)
    d = 1536

    def bf(*shape):
        return torch.randn(*shape, device=raw.device, dtype=raw.dtype)

    x = bf(b, time, stride, d)[:, :, 0]
    w = bf(24, d)
    grad = bf(b, time, 4, d)
    prev = bf(b, time, d)
    window = writer_tiles(x.device, b, time, x.stride(1), overlap=overlap)
    if window is None:
        pytest.skip("TMA tensor maps unavailable")

    def out():
        return torch.empty_like(prev), torch.empty(b, 24, d, device=x.device)

    ref, actual = out(), out()
    assert window.shared >= 24 * 32 * (d // window.grid[0]) * 4
    reference = _writer_kernel(x.device, 16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            window(x, grad, prev, w, *actual, time, int(carry))
        for _ in range(2):
            grad.normal_()
            x.normal_()
            graph.replay()
            reference(
                grid=(96, b, 1),
                block=(256, 1, 1),
                args=[x, grad, w, prev, *ref, time, x.stride(1), int(carry)],
            )
            torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    torch.cuda.current_stream().wait_stream(stream)


def test_forward_tap_vectors_match_backward_layout():
    from flash_residuals.ops.msar.fast_read import _pack

    raw, reader = _setup(1)
    taps = tuple(torch.randn((1536, 1, k), device=raw.device) for k in (4, 8, 12))
    vectors = raw.new_empty((6, 768, 4, 2))
    _, _, transposed = _pack(reader.proj_pre, taps, vectors)
    ref = torch.cat([tap[:, 0].T for tap in taps]).bfloat16()
    assert torch.equal(transposed, ref)
    assert torch.equal(vectors, ref.view(6, 4, 768, 2).transpose(1, 2))


def test_projection_vector_layouts():
    from flash_residuals.ops.msar.fast_read import _pack

    _, reader = _setup(1)
    w = torch.randn_like(reader.proj_pre)
    full, packed, taps = _pack(w, None)
    assert taps is None
    ref = w.bfloat16()
    # Two consecutive K tiles form one forward vector per gate and lane.
    fwd = ref.view(-1, 2, 2, 4, 2, 4).permute(0, 5, 3, 1, 2, 4)
    # The transpose groups the four MMA registers in one 16-byte vector.
    bwd = ref.view(-1, 8, 2, 2, 2, 2, 2, 2).permute(0, 4, 1, 3, 6, 2, 5, 7)
    assert torch.equal(full.reshape(fwd.shape), fwd)
    assert torch.equal(packed.view(torch.bfloat16).reshape(bwd.shape), bwd)


@pytest.mark.parametrize("groups", range(1, 9))
def test_four_token_source_adjoint(groups, monkeypatch):
    from flash_residuals.ops.msar import fast_read

    raw, _ = _setup(1)
    widths = (5, 6, 6, 6, 6, 6, 6, 4)[-groups:]
    p = torch.randn(1, 2048, 4, 1536, device="cuda", dtype=raw.dtype)
    r = torch.randn(*p.shape[:-1], device="cuda")
    dv = torch.randn_like(p)
    queries = [torch.randn(q, 4, 1536, device="cuda") for q in widths]
    scores = [torch.randn(4, q, 1, 2048, device="cuda").permute(1, 2, 3, 0) for q in widths]
    run = fast_read._source_adjoint_grad
    with monkeypatch.context() as patch:
        patch.setattr(fast_read, "_source_adjoint", None)
        got = run(p, r, queries, scores, dv)
    with monkeypatch.context() as patch:
        patch.setattr("flash_residuals.ops.msar.fast_read._supported_shape", lambda _: False)
        ref = run(p, r, queries, scores, dv)
    torch.testing.assert_close(got, ref, atol=0, rtol=0)
    if groups == 8:
        unaligned = dv.new_empty(dv.numel() + 1)[1:].reshape_as(dv)
        unaligned.copy_(dv)
        with monkeypatch.context() as patch:
            patch.setattr(fast_read, "_source_kernel", None)
            torch.testing.assert_close(run(p, r, queries, scores, unaligned), ref, atol=0, rtol=0)


@pytest.mark.parametrize("n", [1, 4, 6, 10, 12, 16, 18, 22, 24, 28, 29, 30, 34, 36, 40])
def test_serial_source_scores(n):
    """Replaying a graph must read the current queries and the current BF16 source."""
    from flash_residuals.ops.msar.fast_read import _serial, _serial_scores

    x, _ = _setup(1)
    m = x.size(1)
    p = torch.randn(1, m, 4, 1536, device=x.device, dtype=x.dtype)
    r = torch.randn(1, m, 4, device=x.device)
    q = torch.randn(n, 4, 1536, device=x.device)
    actual = q.new_empty((4, n, m))
    ref = torch.empty_like(actual)
    if not _serial_scores(p, r, q, actual, m):
        pytest.skip("TMA tensor maps unavailable")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            assert _serial_scores(p, r, q, actual, m)
        p.normal_()
        q.normal_()
        graph.replay()
        bq = 16 if n <= 16 else 32
        _serial[(m // 128, 4, (n + bq - 1) // bq)](
            p, r, q, ref, m, n, 128, bq, 16, num_warps=bq // 16, enable_fp_fusion=False
        )
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    torch.cuda.current_stream().wait_stream(stream)
    offset = q.new_empty(q.numel() + 1)[1:].reshape_as(q)
    assert not _serial_scores(p, r, offset, actual, m)


@pytest.mark.parametrize("widths", [(5, 4), (6, 4), (6, 6), (6, 6, 4)])
def test_segmented_packed_source_scores(widths):
    """The packed schedule must follow changes to every group in the captured graph."""
    from flash_residuals.ops.msar.fast_read import _packed_scores, _tile_scores

    x, _ = _setup(1)
    m = x.size(1)
    p = torch.randn(1, m, 4, 1536, device=x.device, dtype=x.dtype)
    r = torch.randn(1, m, 4, device=x.device)
    queries = tuple(torch.randn(w, 4, 1536, device=x.device) for w in widths)
    actual = r.new_empty((4, sum(widths), m))
    ref = torch.empty_like(actual)
    assert _packed_scores(p, r, queries, actual, m)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            assert _packed_scores(p, r, queries, actual, m)
        for q in queries:
            q.normal_()
        graph.replay()
        assert _tile_scores(p, r, torch.cat(queries), ref, m)
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    torch.cuda.current_stream().wait_stream(stream)
    noncontiguous = torch.empty(widths[0], 1536, 4, device=x.device).transpose(1, 2)
    assert not _packed_scores(p, r, (noncontiguous, *queries[1:]), actual, m)


@pytest.mark.parametrize("groups", range(1, 9))
def test_joint_source_and_query_gradients(groups):
    """Exercise all suffixes and compare every 256-token partial before its final sum."""
    from flash_residuals.ops.msar import fast_read

    raw, _ = _setup(1)
    widths = (5, 6, 6, 6, 6, 6, 6, 4)[-groups:]
    p = torch.randn(1, 2048, 4, 1536, device=raw.device, dtype=raw.dtype)
    r = torch.randn(*p.shape[:-1], device=raw.device)
    dv = torch.randn_like(p)
    qs = [torch.randn(n, 4, 1536, device=raw.device) for n in widths]
    ds = [torch.randn(4, n, 1, 2048, device=raw.device).permute(1, 2, 3, 0) for n in widths]
    run = fast_read._source_products
    dp, parts = run(p, r, qs, ds, dv, groups)
    assert parts is not None
    torch.testing.assert_close(dp, fast_read._source_adjoint_grad(p, r, qs, ds, dv), atol=0, rtol=0)
    ref = fast_read._source_queries(p, r, qs, ds)
    assert len(parts) == len(ref) == groups
    assert all(v.untyped_storage().data_ptr() == parts[0].untyped_storage().data_ptr() for v in parts)
    torch.testing.assert_close(parts, ref, rtol=0, atol=0)
    if groups == 8:
        partial = [None, *ds[1:]]
        dp, parts = run(p, r, qs, partial, dv, groups)
        assert parts is None
        torch.testing.assert_close(dp, fast_read._source_adjoint_grad(p, r, qs, partial, dv), rtol=0, atol=0)
        unaligned = p.new_empty(p.numel() + 4)[4:].reshape_as(p)
        unaligned.copy_(p)
        assert run(unaligned, r, qs, ds, dv, groups)[1] is None
        assert run(p, r, qs, ds, dv, groups - 1)[1] is None


@pytest.mark.parametrize("fallback", ["no_support", "occupancy", "no_launch"])
def test_joint_adjoint_fallback(monkeypatch, fallback):
    """Never schedule a polling grid without a cooperative residency guarantee."""
    from types import SimpleNamespace

    from flash_residuals.ops.msar import fast_read

    x, _ = _setup(4)

    def capability(out, attr, device):
        out._obj.value = int(fallback != "no_support")
        return 0

    def occupancy(out, fn, threads, shared):
        out._obj.value = 2 if threads == 256 else 4
        return 0

    driver = SimpleNamespace(
        cuDeviceGetAttribute=capability,
        cuOccupancyMaxActiveBlocksPerMultiprocessor=occupancy,
        cuLaunchCooperativeKernel=None if fallback == "no_launch" else object(),
        cuMemsetD32Async=object(),
    )

    def fake(*args):
        assert fallback == "occupancy"
        return SimpleNamespace(fn=SimpleNamespace(kernel=SimpleNamespace(func=None)), threads=args[-2])

    monkeypatch.setattr(fast_read, "_mapped", fake)
    monkeypatch.setattr(torch.cuda._utils, "_get_cuda_library", lambda: driver)
    # Bypass the process cache so a simulated device cannot affect a later test.
    assert fast_read.joint_contraction.__wrapped__(x.device, 8192) is None
    assert fast_read.history_contraction.__wrapped__(x.device, 8192) is None
    assert fast_read.group_contraction.__wrapped__(x.device, 8192) is None


@pytest.mark.parametrize("count", [2, 3, 4])
@pytest.mark.parametrize("replay", [False, True])
def test_history_values_joint_and_partial(count, replay, monkeypatch):
    # Exercise the full original producer in addition to the ring test below.
    from flash_residuals.ops.msar import fast_read

    monkeypatch.setattr(fast_read, "group_contraction", lambda *_: None)
    from flash_residuals.ops.msar.fast_read import (
        _HeadValues,
        _history_values_kernel,
        _Values,
        history_read,
    )
    from flash_residuals.ops.msar.fused import _BlockReplay

    raw, reader = _setup(1)
    shape = (1, 2048, 4)
    sources = tuple(
        torch.randn(*shape, 1536, device="cuda", dtype=raw.dtype, requires_grad=True) for _ in range(count)
    )
    weights = torch.randn(6, count, *shape, device="cuda").softmax(1).to(raw.dtype).requires_grad_()
    params = (reader.proj_pre, reader.alpha_pre, reader.bias_pre)
    inputs = (weights, *params, *sources)
    cache = {}
    recipe = _BlockReplay((weights, *sources), 0, cache) if replay else None
    actual = _HeadValues.apply(weights, *params, recipe, *sources)
    values = _Values.apply(weights, True, True, None, *sources)
    ref = (history_read(reader, values[0], None), *values[1:])
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    incoming = [torch.randn_like(x) for x in ref]

    def backward(outputs, indices):
        return torch.autograd.grad(
            [outputs[i] for i in indices],
            inputs,
            [incoming[i] for i in indices],
            retain_graph=True,
            allow_unused=True,
        )

    for indices in [range(len(ref)), [0], [1, 4], [0, 3, 6], range(len(ref))]:
        misses = _history_values_kernel.cache_info()
        got = backward(actual, indices)
        after = _history_values_kernel.cache_info()
        assert (after.hits + after.misses) - (misses.hits + misses.misses) == int(len(indices) == len(ref))
        assert not cache
        torch.testing.assert_close(got, backward(ref, indices), rtol=0, atol=0)
    # A strided gradient must take the ordinary reduction.
    incoming[2] = torch.randn(1, 2048, 1536, 4, device="cuda", dtype=raw.dtype).transpose(2, 3)
    torch.testing.assert_close(
        backward(actual, range(len(ref))), backward(ref, range(len(ref))), rtol=0, atol=0
    )
    assert not cache


@pytest.mark.parametrize("batch", [4, 6, 8])
def test_writer_scores_match_all_readers(batch):
    """The first and last groups can use segmented scores in the same read."""
    from flash_residuals.ops.msar.fast_read import KeyBank, completed_source

    raw, _ = _setup(batch)
    queries = [torch.randn(n, 4, 1536, device="cuda") for n in (5, 6, 6, 6, 6, 6, 6, 4)]
    taps = tuple(torch.randn(1536, 1, k, device="cuda") * 0.08 for k in (4, 8, 12))
    bank = KeyBank(8, queries, online=True)
    reference = KeyBank(8, queries, online=True)
    with torch.no_grad():
        prev = None
        for i in range(8):
            y, r = completed_source(raw, taps, prev)
            reference.append(y, r)
            result = bank.complete(raw, taps, prev)
            torch.testing.assert_close(result, y, rtol=0, atol=0)
            torch.testing.assert_close(bank.scales[i], r, rtol=0, atol=0)
            for got, ref in zip(bank.keys[i], reference.keys[i], strict=True):
                torch.testing.assert_close(got, ref, rtol=0, atol=0)
            prev = result[:, :, 0]


@pytest.mark.parametrize("batch", [6, 8])
def test_initial_writer_score_gradients(batch):
    """Restore the score edges once, with both query and value contributions."""
    from flash_residuals.ops.msar.fast_read import KeyBank, completed_source

    raw, _ = _setup(batch)
    taps = tuple((torch.randn(1536, 1, k, device="cuda") * 0.08).requires_grad_() for k in (4, 8, 12))
    queries = [torch.randn(n, 4, 1536, device="cuda", requires_grad=True) for n in (5, 6, 6, 6, 6, 6, 6, 4)]
    inputs = (raw, *taps, *queries)
    dv = torch.randn(batch, 2048, 4, 1536, device="cuda", dtype=raw.dtype)
    ds = [torch.randn(len(q), batch, 2048, 4, device="cuda") for q in queries]

    def run(fused):
        bank = KeyBank(8, queries, online=True, group_queries=True)
        if fused:
            bank.complete(raw, taps)
        else:
            bank.append(*completed_source(raw, taps))
        assert not bank.scales[0].requires_grad
        return torch.autograd.grad((bank.values[0], *bank.keys[0]), inputs, (dv, *ds), allow_unused=True)

    grad = run(True)
    ref = run(False)
    assert any(v is not None for v in ref[4:])
    for got, want in zip(grad, ref, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("count", range(1, 9))
def test_direct_reader_scores_match_stacked_sources(count):
    from flash_residuals.ops.msar.fast_read import _ScoreNorm

    torch.manual_seed(1028 + count)
    q = 5 if count == 1 else 4 if count == 8 else 6
    # Each source was written by a different group. Use nonzero offsets
    # and a different leading pitch for every stream plane.
    slices = tuple(
        torch.randn(4, q + i + 1, 2, 1024, device="cuda")[:, -q:].permute(1, 2, 3, 0).requires_grad_()
        for i in range(count)
    )
    scores = torch.stack([x.permute(3, 0, 1, 2) for x in slices], 2).permute(1, 2, 3, 4, 0)
    actual = _ScoreNorm.apply(*slices)
    expected = _ScoreNorm.apply(scores)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grads = tuple(torch.randn_like(x) for x in expected)

    def backward(values, indices):
        return torch.autograd.grad(
            tuple(values[i] for i in indices),
            slices,
            tuple(grads[i] for i in indices),
            retain_graph=True,
        )

    for use in [(0,), (1,), (0, 1)]:
        torch.testing.assert_close(backward(actual, use), backward(expected, use), rtol=0, atol=0)


@pytest.mark.parametrize("batch", [4, 6, 8])
def test_joint_split_fragments_and_progress(batch, monkeypatch):
    """Cover aligned and half-MMA splits and verify the two private counter ranges."""
    from flash_residuals.ops.msar import fast_read
    from flash_residuals.ops.msar.fast_read import joint_contraction

    raw, reader = _setup(batch)
    m = batch * 2048
    op = joint_contraction(raw.device, m)
    if op is None:
        pytest.skip("cooperative launch unavailable")
    progress = []

    def capture(*args):
        counts = args[-1]
        counts.fill_(-1)
        op(*args)
        progress.append(counts.clone())

    monkeypatch.setattr(fast_read, "joint_contraction", lambda *_: capture)
    v = torch.randn(batch, 2048, 4, 1536, device=raw.device, dtype=raw.dtype, requires_grad=True)
    taps = tuple((torch.randn(1536, 1, k, device=raw.device) * 0.04).requires_grad_() for k in (4, 8, 12))
    lse = torch.randn(batch, 2048, 4, device=raw.device, requires_grad=True)
    previous, dy = torch.randn_like(raw).requires_grad_(), torch.randn_like(raw)
    params = (raw, previous, lse, v, *taps, *reader.parameters())

    def gradients(joint):
        out, _ = fast_read.online_read(reader, v, lse, raw, taps, None, previous, cooperative=joint)
        return torch.autograd.grad(out, params, dy)

    for ref, got in zip(gradients(False), gradients(True), strict=True):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
    (counts,) = progress
    published, ticket, consumed = counts.split((m // 64, 1, m // 64))
    assert ticket.item() == m
    assert published.eq(64).all().item()
    assert consumed.eq(6).all().item()


@pytest.mark.parametrize("groups,tile", [(1, 16), (2, 16), (6, 8), (8, 8)])
def test_query_prefetch_edges(groups, tile):
    """Probe the first, last and adjacent prefetch positions in distinct 256-token slabs."""
    from flash_residuals.ops.msar import fast_read

    raw, _ = _setup(2)
    widths = (5, 6, 6, 6, 6, 6, 6, 4)[-groups:]
    p = torch.randn(2, 2048, 4, 1536, device=raw.device, dtype=raw.dtype)
    r = torch.randn(*p.shape[:-1], device=raw.device)
    q = [torch.randn(n, 4, 1536, device=raw.device) for n in widths]
    positions = [
        0,
        1,
        tile - 1,
        tile,
        tile + 1,
        127,
        128,
        255,
        256 - tile - 1,
        256 - tile,
        254,
        255,
        1,
        0,
        tile,
        255,
    ]
    index = torch.arange(16, device=raw.device) * 256 + torch.tensor(positions, device=raw.device)
    scores = r.new_zeros((4, sum(widths), 4096))
    pulse = torch.randn(4, sum(widths), 16, device=raw.device)
    scores[:, :, index] = pulse
    ds = [
        part.view(4, n, 2, 2048).permute(1, 2, 3, 0)
        for n, part in zip(widths, scores.split(widths, dim=1), strict=True)
    ]
    _, parts = fast_read._source_products(p, r, q, ds, torch.randn_like(p), groups)
    scaled = p.view(-1, 4, 1536)[index].float() * r.view(-1, 4, 1)[index]
    expected = pulse.permute(2, 0, 1).unsqueeze(-1) * scaled.unsqueeze(2)
    torch.testing.assert_close(torch.cat(parts, dim=2), expected, rtol=0, atol=0)


@pytest.mark.parametrize("time", [1024, 2048])
@pytest.mark.parametrize("add", [False, True])
@pytest.mark.parametrize("replay", [False, True])
def test_live_causal_halo_and_first_interior_tile(time, add, replay):
    """The first four tiles straddle the transition from masked to full loads."""
    from flash_residuals.ops.msar.fast_read import online_read, temporal_ordered
    from flash_residuals.ops.msar.fused import live

    raw, reader = _setup(2)
    batch = raw.numel() // (time * 1536)
    x = raw.detach().view(batch, time, 1536)
    prev = torch.randn(batch, time, 4, 1536, device=x.device, dtype=x.dtype)[:, :, 0] if add else None
    x[:, -11:].fill_(32)
    x[:, :16].zero_()
    x[:, [0, 3, 4, 7, 8, 10, 11, 12, 15]] = 1
    taps = tuple(torch.randn(1536, 1, size, device=x.device) * 0.04 for size in (4, 8, 12))
    v = torch.randn(batch, time, 4, 1536, device=x.device, dtype=x.dtype)
    lse = torch.randn(4, batch, time, device=x.device).permute(1, 2, 0)
    weights = torch.ones(1, batch, time, 4, dtype=x.dtype, device=x.device)
    history = (weights, v) if replay else None
    with torch.no_grad():
        y, carry = online_read(reader, v, lse, x, taps, history, prev)
        prefix = x if prev is None else x + prev
        p = temporal_ordered(prefix, taps, keep_output=True)
        ref = live(reader, v, lse, p, history=None, raw=prefix, taps=None, prenorm=True)
    torch.testing.assert_close(y, ref, rtol=0, atol=0)
    torch.testing.assert_close(carry, prefix, rtol=0, atol=0)


@pytest.mark.parametrize("batch", [1, 2, 4, 6, 8])
def test_history_projection_joint_and_fallback(batch, monkeypatch):
    """Check the exact split-K result and reinitialize the private counters each time."""
    from flash_residuals.ops.msar import fast_read
    from flash_residuals.ops.msar.fast_read import history_contraction

    raw, reader = _setup(batch)
    m = batch * 2048
    op = history_contraction(raw.device, m)
    if op is None:
        pytest.skip("cooperative launch unavailable")
    v = torch.randn(batch, 2048, 4, 1536, dtype=raw.dtype, device=raw.device, requires_grad=True)
    params = (v, reader.proj_pre, reader.alpha_pre, reader.bias_pre)
    counts = []

    def capture(*args):
        args[-1].fill_(-1)
        op(*args)
        counts.append(args[-1].clone())

    out = fast_read.history_read(reader, v, None)
    for dy in (torch.randn_like(out), torch.randn_like(out.transpose(1, 2)).contiguous().transpose(1, 2)):
        monkeypatch.setattr(fast_read, "history_contraction", lambda *_: None)
        reference = torch.autograd.grad(out, params, dy, retain_graph=True)
        monkeypatch.setattr(fast_read, "history_contraction", lambda *_: capture)
        actual = torch.autograd.grad(out, params, dy, retain_graph=True)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert len(counts) == 2
    for row in counts:
        published, ticket, consumed = row.split((m // 128, 1, m // 128))
        assert ticket.item() == m
        assert published.eq(128).all().item()
        assert consumed.eq(6).all().item()


@pytest.mark.parametrize("batch", [1, 8])
def test_history_projection_unaligned_map(batch, monkeypatch):
    """A four-element offset permits the ordinary Quad access but cannot back a tensor map."""
    from flash_residuals.ops.msar import fast_read

    raw, reader = _setup(batch)
    size = raw.numel() * 4
    v = torch.randn(size + 4, device=raw.device, dtype=raw.dtype)[4:].view(batch, 2048, 4, 1536)
    v.requires_grad_()
    params = (reader.proj_pre, reader.alpha_pre, reader.bias_pre)
    dy = torch.randn_like(raw)

    from flash_residuals.ops.msar.fused import _BlockReplay

    def gradients(value):
        weights = value.new_ones((1, 1, batch, 2048, 4))
        # A one-source replay returns the source view itself in backward.
        recipe = _BlockReplay((weights, value), 0, {})
        out = fast_read.history_read(reader, value, recipe)
        return torch.autograd.grad(out, (value, *params), dy)

    expected = gradients(v.detach().clone().requires_grad_())

    def unsupported(*_):
        pytest.fail("an unaligned history cannot be bound to TMA")

    monkeypatch.setattr(fast_read, "history_contraction", unsupported)
    torch.testing.assert_close(gradients(v), expected, rtol=0, atol=0)


@pytest.mark.parametrize("batch", [1, 2, 4, 6, 8])
def test_group_history_ring(batch, monkeypatch):
    """Every consumer must finish each row tile, even on the second backward."""
    from flash_residuals.ops.msar import fast_read
    from flash_residuals.ops.msar.fast_read import _GROUP_ROWS, _GROUP_TILE, group_contraction

    raw, reader = _setup(batch)
    m = batch * 2048
    fn = group_contraction(raw.device, m)
    if fn is None:
        pytest.skip("needs cooperative launch with a full resident grid")
    shape = (batch, 2048, 4)
    sources = tuple(
        torch.randn(*shape, 1536, device=raw.device, dtype=raw.dtype, requires_grad=True) for _ in range(2)
    )
    w = torch.randn(6, 2, *shape, device=raw.device).softmax(1).to(raw.dtype).requires_grad_()
    params = (reader.proj_pre, reader.alpha_pre, reader.bias_pre)
    inputs = (w, *params, *sources)

    def apply(op):
        monkeypatch.setattr(fast_read, "group_contraction", lambda *_: op)
        return fast_read._HeadValues.apply(w, *params, None, *sources)

    counts = []

    def capture(*args):
        ring = args[0]
        assert ring.numel() == _GROUP_ROWS * 6144 and ring.data_ptr() == args[1].data_ptr()
        args[-1].fill_(-1)
        fn(*args)
        counts.append(args[-1].clone())

    ref = apply(None)
    got = apply(capture)
    torch.testing.assert_close(got, ref, rtol=0, atol=0)
    for ids in (range(8), [0], [0, 2, 6], range(8)):
        incoming = [torch.randn_like(ref[i]) for i in ids]

        def gradients(outputs, op):
            monkeypatch.setattr(fast_read, "group_contraction", lambda *_: op)
            return torch.autograd.grad(
                [outputs[i] for i in ids], inputs, incoming, retain_graph=True, allow_unused=True
            )

        torch.testing.assert_close(gradients(got, capture), gradients(ref, None), rtol=0, atol=0)
    assert len(counts) == 2
    n = m // _GROUP_TILE
    for row in counts:
        published, ticket, consumed = row.split((n, 1, n))
        assert ticket.item() == m
        assert published.eq(_GROUP_TILE).all().item()
        assert consumed.eq(32).all().item()


@pytest.mark.parametrize("b,time", [(1, 2048), (2, 2048), (4, 1024), (4, 2048), (6, 2048), (8, 2048)])
def test_embedding_writer_excludes_direct_stream(b, time):
    """A nonzero direct path goes to the embedding on its own edge."""
    from flash_residuals.ops.msar.fast_read import _expand_grad, _supported_shape, _writer_backward
    from flash_residuals.ops.msar.fused import _tap_weights

    device = "cuda"
    torch.manual_seed(1234 + b)
    x = torch.randn((b, time, 4, 1536), device=device, dtype=torch.bfloat16)[:, :, 0]
    if not _supported_shape(x):
        pytest.skip("the online SM90 reduction schedule is disabled on this stack")
    grad = torch.randn((b, time, 4, 1536), device=device, dtype=x.dtype)
    taps = tuple(torch.randn(1536, 1, k, device=device) * 0.08 for k in (4, 8, 12))
    tr = x.new_empty(24, 1536)
    rounded = _tap_weights(x, taps, tr)
    expected = _expand_grad(x, grad, taps, rounded, None, False)
    for _ in range(2):
        grad[:, :, 0].normal_(0.0, 3.0)
        actual = _writer_backward(x, grad, taps, tr, None, initial=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_boundary_weights_match_replay_vectors():
    """The scored boundary and raw prefix replay consume the live forward tap order."""
    from flash_residuals.ops.msar.fast_read import _pack
    from flash_residuals.ops.msar.fused import _tap_weights

    x, reader = _setup(1)
    taps = tuple(torch.randn(1536, 1, k, device=x.device) for k in (4, 8, 12))
    transposed = x.new_empty((24, 1536))
    vectors = x.new_empty((6, 768, 4, 2))
    rounded = _tap_weights(x, taps, transposed, vectors)
    live = torch.empty_like(vectors)
    _, _, temporal = _pack(reader.proj_pre, taps, live)
    assert torch.equal(temporal, transposed)
    assert torch.equal(vectors, live)
    for ref, got in zip(taps, rounded, strict=True):
        assert torch.equal(ref.bfloat16(), got)

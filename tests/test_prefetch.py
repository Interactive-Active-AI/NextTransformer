"""Focused tests for BestFitStream packing fast paths and shared-stream PrefetchedStream."""
import queue
import subprocess
import sys
import threading
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from nexttransformer.protocol.admission import data_layout, share_batches
from nexttransformer.runtime.data import BestFitStream, pack_buffer
from nexttransformer.runtime.speedups.prefetch import PrefetchedStream, _produce


class _Tokenizer:
    def get_vocab_size(self): return 64
    def get_bos_token_id(self): return 63
    def encode(self, texts, prepend=None, num_threads=4):
        out = []
        for s in texts:
            toks = [ord(x) % 60 for x in s]
            if prepend is not None:
                toks = [prepend] + toks
            out.append(toks)
        return out


class _EmptyAwareTokenizer:
    """Produces empty, tied, exact-fit, and oversized docs to stress best-fit tie order."""
    def get_vocab_size(self): return 64
    def get_bos_token_id(self): return 63
    def encode(self, texts, prepend=None, num_threads=4):
        out = []
        for s in texts:
            if s == "EMPTY":
                out.append([])
            else:
                out.append([prepend] + [ord(c) % 60 for c in s])
        return out


def _write_shards(path, empty_docs=False):
    for n, name in enumerate(("shard_00000.parquet", "shard_00001.parquet", "shard_06542.parquet")):
        docs = []
        for i in range(120):
            if empty_docs and i % 19 == 0:
                docs.append("EMPTY")
            else:
                docs.append(f"{n}:{i:03d}|" + "abcdefg"[i % 7] * (1 + (i * 3) % 23))
        pq.write_table(pa.table({"text": docs}), path / name, row_group_size=10)


def _reference_row(stream):
    capacity = stream.sequence_len + 1
    row = []
    while len(row) < capacity:
        while len(stream.buffer) < stream.buffer_size:
            stream.buffer.extend(
                stream.tokenizer.encode(
                    stream._documents(),
                    prepend=stream.tokenizer.get_bos_token_id(),
                    num_threads=stream.tokenizer_threads,
                )
            )
        remaining = capacity - len(row)
        best_idx, best_len = -1, 0
        for i, doc in enumerate(stream.buffer):
            if best_len < len(doc) <= remaining:
                best_idx, best_len = i, len(doc)
        if best_idx < 0:
            best_idx = min(range(len(stream.buffer)), key=lambda i: len(stream.buffer[i]))
        row.extend(stream.buffer.pop(best_idx)[:remaining])
    stream.rows += 1
    return row


def _same_state(left, right):
    left, right = dict(left), dict(right)
    torch.testing.assert_close(left.pop("buffer"), right.pop("buffer"), rtol=0, atol=0)
    assert left == right


@pytest.mark.parametrize("empty_docs", [False, True])
def test_bestfit_numpy_and_skip_rows_match_reference(tmp_path, empty_docs):
    _write_shards(tmp_path, empty_docs=empty_docs)
    tok = _EmptyAwareTokenizer() if empty_docs else _Tokenizer()
    ref = BestFitStream(tmp_path, tok, "train", 0, 2, 16, buffer_size=12, tokenizer_batch_size=5)
    fast = BestFitStream(tmp_path, tok, "train", 0, 2, 16, buffer_size=12, tokenizer_batch_size=5)
    skipped = BestFitStream(tmp_path, tok, "train", 0, 2, 16, buffer_size=12, tokenizer_batch_size=5)

    for _ in range(5):
        ref_rows = torch.tensor([_reference_row(ref) for _ in range(4)], dtype=torch.long)
        rx, ry = ref_rows[:, :-1].contiguous(), ref_rows[:, 1:].contiguous()
        fx, fy = fast.batch(4, torch.device("cpu"))
        skipped.skip_rows(4)
        assert torch.equal(rx, fx) and torch.equal(ry, fy)
        _same_state(ref.state_dict(), fast.state_dict())
        _same_state(ref.state_dict(), skipped.state_dict())

    # Resume round-trip after load_state_dict must preserve exact state and subsequent batches.
    resumed = BestFitStream(tmp_path, tok, "train", 0, 2, 16, buffer_size=12, tokenizer_batch_size=5)
    resumed.load_state_dict(fast.state_dict())
    fx2, fy2 = fast.batch(3, torch.device("cpu"))
    rx2, ry2 = resumed.batch(3, torch.device("cpu"))
    assert torch.equal(fx2, rx2) and torch.equal(fy2, ry2)
    _same_state(fast.state_dict(), resumed.state_dict())


def test_prefetched_stream_shared_producer_state_and_shutdown(tmp_path, monkeypatch):
    """Exercise shared-stream producer logic deterministically on CPU without CUDA."""
    _write_shards(tmp_path)
    tok = _Tokenizer()
    orig_host_batch = BestFitStream._host_batch
    monkeypatch.setattr(torch.cuda, "set_device", lambda dev: None)
    monkeypatch.setattr(
        BestFitStream,
        "_host_batch",
        lambda self, batch_size, pin_memory=False: orig_host_batch(self, batch_size, pin_memory=False),
    )

    for world, ranks in [(8, [0]), (16, [0, 1]), (32, [0, 1, 3])]:
        for rank in ranks:
            s_rank, s_world, shares = data_layout(rank, world)
            share = rank % shares
            ref = BestFitStream(tmp_path, tok, "train", s_rank, s_world, 16, buffer_size=12, tokenizer_batch_size=5)
            cand = BestFitStream(tmp_path, tok, "train", s_rank, s_world, 16, buffer_size=12, tokenizer_batch_size=5)
            ready = queue.Queue(2)
            stop = threading.Event()
            err = [None]
            t = threading.Thread(
                target=_produce,
                args=(cand, ("share", 2, 8, share, shares), torch.device("cpu"), ready, stop, err),
                daemon=True,
            )
            t.start()
            try:
                for _ in range(3):
                    ref_gen = share_batches(ref, 2, 8, share, shares, torch.device("cpu"))
                    ref_batches = list(ref_gen)
                    item = ready.get(timeout=5)
                    assert item is not None and err[0] is None
                    period_batches, end_snap = item
                    assert len(period_batches) == len(ref_batches)
                    for (rx, ry), (cx, cy, _) in zip(ref_batches, period_batches):
                        assert torch.equal(rx, cx) and torch.equal(ry, cy)
                    cand_sd = dict(
                        identity=end_snap["identity"],
                        cursor=dict(end_snap["cursor"]),
                        buffer=pack_buffer(end_snap["buffer"]),
                        rows=end_snap["rows"],
                    )
                    _same_state(ref.state_dict(), cand_sd)
                    assert end_snap["buffer"] == ref.buffer
            finally:
                stop.set()
                while not ready.empty():
                    try:
                        ready.get_nowait()
                    except queue.Empty:
                        break
                t.join(timeout=5)
                assert not t.is_alive()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="PrefetchedStream serves CUDA batches")
@pytest.mark.parametrize("world,ranks", [(8, [0]), (16, [0, 1]), (32, [0, 1, 3])])
def test_prefetched_stream_cuda_share_batches_and_resume(tmp_path, world, ranks):
    _write_shards(tmp_path)
    tok = _Tokenizer()
    device = torch.device("cuda", 0)
    for rank in ranks:
        s_rank, s_world, shares = data_layout(rank, world)
        share = rank % shares
        ref = BestFitStream(tmp_path, tok, "train", s_rank, s_world, 16, buffer_size=12, tokenizer_batch_size=5)
        raw = BestFitStream(tmp_path, tok, "train", s_rank, s_world, 16, buffer_size=12, tokenizer_batch_size=5)
        pref = PrefetchedStream(raw, depth=3)
        try:
            for step in range(3):
                ref_gen = share_batches(ref, 2, 8, share, shares, device)
                pref_gen = share_batches(pref, 2, 8, share, shares, device)
                for _ in range((8 // shares) // 2):
                    rx, ry = next(ref_gen)
                    px, py = next(pref_gen)
                    assert px.is_cuda and py.is_cuda
                    assert torch.equal(rx, px) and torch.equal(ry, py)
                assert next(ref_gen, None) is None
                assert next(pref_gen, None) is None
                _same_state(ref.state_dict(), pref.state_dict())
                if step == 1:
                    # Verify checkpoint reload on a fresh PrefetchedStream
                    resumed = PrefetchedStream(
                        BestFitStream(tmp_path, tok, "train", s_rank, s_world, 16, buffer_size=12, tokenizer_batch_size=5),
                        depth=3,
                    )
                    resumed.load_state_dict(pref.state_dict())
                    try:
                        rg = share_batches(resumed, 2, 8, share, shares, device)
                        ref2 = BestFitStream(tmp_path, tok, "train", s_rank, s_world, 16, buffer_size=12, tokenizer_batch_size=5)
                        ref2.load_state_dict(ref.state_dict())
                        fg = share_batches(ref2, 2, 8, share, shares, device)
                        for (ax, ay), (bx, by) in zip(fg, rg):
                            assert torch.equal(ax, bx) and torch.equal(ay, by)
                        assert next(fg, None) is None
                        assert next(rg, None) is None
                        _same_state(ref2.state_dict(), resumed.state_dict())
                    finally:
                        resumed.close()
        finally:
            pref.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="PrefetchedStream serves CUDA batches")
def test_prefetched_stream_cuda_subprocess_exits_cleanly(tmp_path):
    """Multiple PrefetchedStream instances dropped without explicit close() must exit rc=0 on CUDA."""
    _write_shards(tmp_path)
    repo = Path(__file__).resolve().parents[1]
    code = f"""
import sys, torch
from pathlib import Path
from nexttransformer.protocol.admission import data_layout, share_batches
from nexttransformer.runtime.data import BestFitStream
from nexttransformer.runtime.speedups.prefetch import PrefetchedStream

class Tok:
    def get_vocab_size(self): return 64
    def get_bos_token_id(self): return 63
    def encode(self, texts, prepend=None, num_threads=4):
        return [[prepend] + [ord(x) % 60 for x in s] for s in texts]

dev = torch.device("cuda", 0)
for world, ranks in [(8, [0]), (16, [0, 1]), (32, [0, 1, 3])]:
    for rank in ranks:
        sr, sw, shares = data_layout(rank, world)
        s = PrefetchedStream(BestFitStream(Path({str(tmp_path)!r}), Tok(), "train", sr, sw, 16, buffer_size=12, tokenizer_batch_size=5))
        for _ in range(2):
            g = share_batches(s, 2, 8, rank % shares, shares, dev)
            for _ in range((8 // shares) // 2):
                next(g)
            assert next(g, None) is None
print("CLEAN_OK")
sys.exit(0)
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=str(repo), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, f"rc={r.returncode} stdout={r.stdout[-500:]} stderr={r.stderr[-1000:]}"
    assert "CLEAN_OK" in r.stdout


def test_prefetched_stream_guards_close_error_and_mid_period(tmp_path):
    """Reading after close() or repeated error raises immediately; mid-period state_dict/re-entry raises."""
    _write_shards(tmp_path)
    tok = _Tokenizer()
    base = BestFitStream(tmp_path, tok, "train", 0, 1, 16, buffer_size=12, tokenizer_batch_size=5)
    pref = PrefetchedStream(base, depth=2)

    # 1. Close -> immediate RuntimeError on batch(), share_batches(), and load_state_dict() (no hang on ready.get).
    pref.close()
    with pytest.raises(RuntimeError, match="closed"):
        pref.batch(2, torch.device("cuda", 0))
    with pytest.raises(RuntimeError, match="closed"):
        next(pref.share_batches(2, 8, 0, 2, torch.device("cuda", 0)))
    with pytest.raises(RuntimeError, match="closed"):
        pref.load_state_dict(base.state_dict())

    # 2. Producer error -> repeated reads fail immediately without blocking on an empty queue.
    pref2 = PrefetchedStream(BestFitStream(tmp_path, tok, "train", 0, 1, 16, buffer_size=12, tokenizer_batch_size=5), depth=2)
    pref2._error[0] = ValueError("simulated producer failure")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="row prefetch failed"):
            pref2.batch(2, torch.device("cuda", 0))
    pref2.close()

    # 3. Mid-period abandoned share_batches() -> state_dict() and new reads raise immediately.
    pref3 = PrefetchedStream(BestFitStream(tmp_path, tok, "train", 0, 1, 16, buffer_size=12, tokenizer_batch_size=5), depth=2)
    pref3._in_period = True
    with pytest.raises(RuntimeError, match="mid-period"):
        pref3.state_dict()
    with pytest.raises(RuntimeError, match="not exhausted"):
        next(pref3.share_batches(2, 8, 0, 2, torch.device("cuda", 0)))
    pref3.close()


    # 4. Concurrent close() unblocks a consumer waiting in _get_item() immediately.
    pref4 = PrefetchedStream(BestFitStream(tmp_path, tok, "train", 0, 1, 16, buffer_size=12, tokenizer_batch_size=5), depth=2)
    closer = threading.Timer(0.05, pref4.close)
    closer.start()
    try:
        with pytest.raises(RuntimeError, match="closed"):
            pref4._get_item()
    finally:
        closer.join(timeout=2.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="PrefetchedStream serves CUDA batches")
def test_prefetched_stream_real_mid_period_abandon_raises(tmp_path):
    """Abandoning a real CUDA share_batches() generator mid-period blocks state_dict(), re-entry, and post-close next()."""
    _write_shards(tmp_path)
    tok = _Tokenizer()
    pref = PrefetchedStream(BestFitStream(tmp_path, tok, "train", 0, 1, 16, buffer_size=12, tokenizer_batch_size=5), depth=2)
    try:
        gen = pref.share_batches(2, 8, 0, 2, torch.device("cuda", 0))
        next(gen)  # consumes 1 of 2 batches in the period
        with pytest.raises(RuntimeError, match="mid-period"):
            pref.state_dict()
        with pytest.raises(RuntimeError, match="not exhausted"):
            next(pref.share_batches(2, 8, 0, 2, torch.device("cuda", 0)))
        snap_before_close = dict(pref.consumed)
        pref.close()
        with pytest.raises(RuntimeError, match="closed"):
            next(gen)
        assert pref.consumed == snap_before_close
    finally:
        pref.close()


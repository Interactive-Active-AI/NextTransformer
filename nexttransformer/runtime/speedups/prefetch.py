"""Pack the next rows on a background thread while the GPU trains on the current ones.

The wrapped stream is deterministic and only this thread touches it, so rows, their order and the
checkpointed cursor are exactly those of the synchronous stream, both for unshared (`shares == 1`)
and shared (`shares > 1`) stream layouts. `state_dict` reports the state after the last batch (or
completed share period) the trainer consumed, not the prefetch position: documents are never
mutated, so a shallow copy of the buffer per batch/period is a complete snapshot.
"""
import queue
import threading
import weakref

import torch

from nexttransformer.runtime.data import pack_buffer


def _snapshot(stream):
    return dict(identity=stream.identity, cursor=dict(stream.cursor), buffer=list(stream.buffer), rows=stream.rows)


def _skip(stream, count, stop_event):
    if count <= 0:
        return True
    if hasattr(stream, "skip_rows"):
        left = count
        while left > 0:
            if stop_event.is_set():
                return False
            step = 8 if left > 8 else left
            stream.skip_rows(step)
            left -= step
        return True
    for _ in range(count):
        if stop_event.is_set():
            return False
        stream._row()
    return True


def _build_pinned(stream, batch_size):
    if hasattr(stream, "_host_batch"):
        return stream._host_batch(batch_size, pin_memory=True)
    rows = torch.tensor([stream._row() for _ in range(batch_size)], dtype=torch.long)
    return rows[:, :-1].contiguous().pin_memory(), rows[:, 1:].contiguous().pin_memory()


def _put_item(ready, stop_event, item):
    while not stop_event.is_set():
        try:
            ready.put(item, timeout=0.05)
            return True
        except queue.Full:
            continue
    return False


def _drain(ready):
    while True:
        try:
            ready.get_nowait()
        except queue.Empty:
            break


def _shutdown_producer(stop_event, ready, thread_box):
    stop_event.set()
    _drain(ready)
    try:
        ready.put_nowait(None)
    except queue.Full:
        pass
    thread = thread_box[0]
    if thread is not None and thread.is_alive() and thread is not threading.current_thread():
        thread.join(timeout=10.0)
    _drain(ready)
    try:
        ready.put_nowait(None)
    except queue.Full:
        pass


def _produce(stream, spec, device, ready, stop_event, error_box):
    try:
        torch.cuda.set_device(device)
        mode = spec[0]
        if mode == "batch":
            batch_size = spec[1]
            while not stop_event.is_set():
                x, y = _build_pinned(stream, batch_size)
                if stop_event.is_set():
                    return
                if not _put_item(ready, stop_event, (x, y, _snapshot(stream))):
                    return
        else:
            _, batch, period, share, shares = spec
            own = period // shares
            lead = share * own
            trail = (shares - 1 - share) * own
            count = own // batch
            while not stop_event.is_set():
                if not _skip(stream, lead, stop_event):
                    return
                period_batches = []
                last_snap = None
                for _ in range(count):
                    if stop_event.is_set():
                        return
                    x, y = _build_pinned(stream, batch)
                    last_snap = _snapshot(stream)
                    period_batches.append((x, y, last_snap))
                if trail:
                    if not _skip(stream, trail, stop_event):
                        return
                    end_snap = _snapshot(stream)
                else:
                    end_snap = last_snap if last_snap is not None else _snapshot(stream)
                if not _put_item(ready, stop_event, (period_batches, end_snap)):
                    return
    except BaseException as exc:
        if not stop_event.is_set():
            error_box[0] = exc
            _put_item(ready, stop_event, None)


class PrefetchedStream:
    def __init__(self, stream, depth=4):
        self.stream, self.depth = stream, depth
        self.thread, self.spec = None, None
        self._thread_box = [None]
        self._error = [None]
        self._stop = threading.Event()
        self._closed = False
        self._in_period = False
        self.ready = queue.Queue(depth)
        self.consumed = _snapshot(stream)
        self._finalizer = weakref.finalize(self, _shutdown_producer, self._stop, self.ready, self._thread_box)

    @property
    def rows(self): return self.consumed["rows"]

    @property
    def error(self): return self._error[0]

    def _check_ready_to_read(self):
        if self._closed:
            raise RuntimeError("prefetched stream is closed")
        if self._error[0] is not None and self.ready.empty():
            raise RuntimeError("row prefetch failed") from self._error[0]
        if self._in_period:
            raise RuntimeError("previous share_batches() period was not exhausted")

    def _get_item(self):
        item = self.ready.get()
        if self._closed:
            raise RuntimeError("prefetched stream is closed")
        if item is None:
            if self._error[0] is not None:
                raise RuntimeError("row prefetch failed") from self._error[0]
            raise RuntimeError("prefetched stream stopped unexpectedly")
        return item

    def _start(self, spec, device):
        if device.type != "cuda":
            raise RuntimeError("the prefetched stream serves CUDA batches of one fixed size")
        if self.thread is None:
            self.spec = spec
            self.thread = threading.Thread(
                target=_produce,
                args=(self.stream, spec, device, self.ready, self._stop, self._error),
                name="row-prefetch",
                daemon=True,
            )
            self._thread_box[0] = self.thread
            self.thread.start()
        elif self.spec != spec:
            raise RuntimeError("the prefetched stream serves one fixed batch layout")

    def batch(self, batch_size, device):
        self._check_ready_to_read()
        self._start(("batch", batch_size), device)
        x, y, self.consumed = self._get_item()
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True)

    def share_batches(self, batch, period, share, shares, device):
        own, rest = divmod(period, shares)
        if rest or own % batch:
            raise ValueError("rank share must contain complete batches")
        self._check_ready_to_read()
        self._start(("share", batch, period, share, shares), device)
        period_batches, end_snapshot = self._get_item()
        self._in_period = True
        for x, y, snap in period_batches:
            if self._closed:
                raise RuntimeError("prefetched stream is closed")
            self.consumed = snap
            yield x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if self._closed:
                raise RuntimeError("prefetched stream is closed")
        self.consumed = end_snapshot
        self._in_period = False

    def close(self):
        self._closed = True
        self._finalizer()
        if self.thread is not None and self.thread.is_alive():
            raise RuntimeError("prefetch producer thread did not exit within timeout")

    def state_dict(self):
        if self._in_period:
            raise RuntimeError("cannot snapshot a shared PrefetchedStream mid-period; exhaust share_batches() first")
        state = self.consumed
        return dict(identity=state['identity'], cursor=dict(state['cursor']),
                    buffer=pack_buffer(state['buffer']), rows=state['rows'])

    def load_state_dict(self, state):
        if self._closed:
            raise RuntimeError("prefetched stream is closed")
        if self.thread is not None: raise RuntimeError("load the stream state before training starts")
        self.stream.load_state_dict(state)
        self.consumed = _snapshot(self.stream)

"""Join CUDA activity to NVTX through host launches, then map backward by sequence."""

import argparse
import collections
import csv
import json
import re
import sqlite3
import statistics
from pathlib import Path


def collect(file):
    db = sqlite3.connect(file.resolve().as_uri() + "?mode=ro", uri=True)
    ids = dict(db.execute("select id,value from StringIds"))
    activity = {}
    for start, end, cid, stream, short, long in db.execute(
        "select start,end,correlationId,streamId,shortName,demangledName from CUPTI_ACTIVITY_KIND_KERNEL"
    ):
        assert cid not in activity
        activity[cid] = (start, end, stream, ids[short], ids[long])
    kernel_count = len(activity)
    for typ in ("MEMSET", "MEMCPY"):
        if db.execute(
            "select count(*) from sqlite_master where name=?", ("CUPTI_ACTIVITY_KIND_" + typ,)
        ).fetchone()[0]:
            for start, end, cid, stream in db.execute(
                "select start,end,correlationId,streamId from CUPTI_ACTIVITY_KIND_" + typ
            ):
                activity[cid] = (start, end, stream, typ, typ)

    records = []
    phases = []
    for start, end, txt, thread in db.execute(
        "select start,end, text,globalTid from NVTX_EVENTS where text is not null and end is not null"
    ):
        if txt.startswith("step/"):
            phases.append((start, end, txt[5:]))
        records.append((start, -end, thread, txt, 0))
    for start, tid, cid in db.execute(
        "select start,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME"
    ):
        if cid in activity:
            records.append((start, 0, tid, "", cid))
    phases.sort()
    # The autograd engine can run on a worker thread. Match its backward
    # nodes to the original forward ranges via PyTorch's NVTX sequence IDs.
    forward = {}
    owners = {}
    stacks = collections.defaultdict(list)
    events = []
    for ts, neg_end, tid, name, cid in sorted(records):
        stack = stacks[tid]
        while stack and stack[-1][0] <= ts:
            stack.pop()
        phase = next((p for a, b, p in phases if a <= ts < b), "other")
        if cid == 0:
            if name.startswith("autograd::engine::evaluate_function:"):
                owners[ts] = [name.split(": ")[-1].split(",")[0], None]
            seq = re.search(r"\bseq = (\d+)", name)
            if seq and phase == "forward":
                tag = next(
                    (label[3:] for _, label, _ in reversed(stack) if label.startswith("FR/")), "shell"
                )
                forward[seq[1]] = tag
            if seq and phase == "backward":
                owner = next(
                    (
                        t
                        for _, label, t in reversed(stack)
                        if label.startswith("autograd::engine::evaluate_function:")
                    ),
                    None,
                )
                if owner and owners[owner][1] is None:
                    owners[owner][1] = forward.get(seq[1])
            stack.append((-neg_end, name, ts))
            continue
        start, end, stream, kernel, detail = activity[cid]
        stag = next((label[3:] for _, label, _ in reversed(stack) if label.startswith("FR/")), None)
        owner = next(
            (
                t
                for _, label, t in reversed(stack)
                if label.startswith("autograd::engine::evaluate_function:")
            ),
            None,
        )
        fn, group = owners.get(owner, ("", ""))
        tag = stag or group or ("optimizer" if phase == "optimizer" else "shell")
        ops = [label.split(",")[0][6:] for _, label, _ in stack if label.startswith("aten::")]
        op = ops[0] if ops else kernel
        inner = ops[-1] if ops else kernel
        inside = any(re.search(r"\bseq = \d+", label) for _, label, _ in stack)
        if phase == "backward" and not stag and not inside and "add_" in ops:
            tag = "gradient.add"
        if tag == "msar.other" and fn == "_SourceKeyBackward":
            tag = "history.key"
        if tag == "msar.other" and phase == "forward" and kernel in ("_scale", "_row_dot"):
            tag = "history.key"
        events.append(
            dict(
                phase=phase,
                group=tag,
                op=op,
                inner=inner,
                fn=fn,
                stream=stream,
                kernel=kernel,
                start_ns=start,
                end_ns=end,
                ms=(end - start) / 1.0e6,
                cid=cid,
            )
        )
    events.sort(key=lambda x: x["start_ns"])
    assert len(events) == len(activity), (len(events), len(activity), kernel_count)
    db.close()
    return events


def counters(events, path):
    """Require an exact launch sequence before attributing a second run's DRAM metrics."""
    kernels = [e for e in events if e["kernel"] not in ("MEMCPY", "MEMSET")]
    # Compute records kernel submission order. Concurrent kernels can
    # start on the GPU in a different order from their host launches.
    kernels.sort(key=lambda e: e["cid"])
    with path.open() as f:
        rows = list(csv.DictReader(line for line in f if line.startswith('"')))[1:]
    assert len(rows) == len(kernels), (len(rows), len(kernels))
    mismatched = [
        (i, e["kernel"], r["Kernel Name"][:140])
        for i, (e, r) in enumerate(zip(kernels, rows))
        if e["kernel"] not in r["Kernel Name"]
    ]
    assert not mismatched, (len(mismatched), mismatched[:4])
    for e, r in zip(kernels, rows):
        e.update(read=int(r["dram__bytes_read.sum"]), write=int(r["dram__bytes_write.sum"]))
    return events


def queue_stats(file, events):
    """Measure the activity union, host lead, and kernel-duration histogram.

    Submission counts only kernels with a previous activity on that stream.
    Idle time excludes the intervals before and after the captured activities.
    """
    db = sqlite3.connect(file.resolve().as_uri() + "?mode=ro", uri=True)
    runtime = {
        c: (a, b)
        for a, b, c in db.execute("select start,end,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME")
    }
    db.close()
    bins = (3, 5, 10, 50, 100, 10_000_000)
    dist = {str(k): [0, 0.0] for k in bins}
    streams = {}
    submitted = []
    latency = []
    api = []
    last = start = events[0]["start_ns"]
    idle = 0
    for e in events:
        t, u, s = e["start_ns"], e["end_ns"], e["stream"]
        idle += max(0, t - last)
        last = max(last, u)
        if e["kernel"] not in ("MEMSET", "MEMCPY"):
            a, b = runtime[e["cid"]]
            if s in streams:
                submitted.append(b <= streams[s])
            latency.append((t - b) / 1e6)
            api.append((b - a) / 1e6)
            k = next(k for k in bins if e["ms"] * 1000 < k)
            dist[str(k)][0] += 1
            dist[str(k)][1] += e["ms"]
        streams[s] = max(u, streams.get(s, 0))
    if not latency:
        return {}
    return dict(
        span_ms=(last - start) / 1e6,
        idle_ms=idle / 1e6,
        queued_fraction=statistics.mean(submitted) if submitted else None,
        median_api_us=statistics.median(api) * 1000,
        host_api_ms=sum(api),
        median_queue_ms=statistics.median(latency),
        kernel_bins_us_exclusive=dist,
    )


def _active_ms(events):
    """Union of GPU activity intervals, including overlap within one stream."""
    end, active = 0, 0
    for e in sorted(events, key=lambda x: x["start_ns"]):
        active += max(0, e["end_ns"] - max(e["start_ns"], end))
        end = max(end, e["end_ns"])
    return active / 1e6


def overlap(ev):
    """Account for side-stream work and programmatic launches separately."""
    primary = ev[0]["stream"]
    intervals = [(x["start_ns"], x["end_ns"], x["group"]) for x in ev if x["stream"] == primary]
    shared = collections.Counter()
    sec = [x for x in ev if x["stream"] != primary]
    for x in sec:
        for a, b, k in intervals:
            v = min(x["end_ns"], b) - max(x["start_ns"], a)
            if v > 0:
                shared[k] += v / 1e6
    streams = collections.defaultdict(list)
    for item in ev:
        streams[item["stream"]].append(item)
    # This counts excess duration with multiplicity. Two overlapping
    # kernels on the same stream contribute their common interval once.
    same_stream = sum(x["ms"] for x in ev) - sum(_active_ms(s) for s in streams.values())
    return dict(
        side_ms=sum(x["ms"] for x in sec),
        shared_ms=sum(shared.values()),
        same_stream_excess_ms=round(max(same_stream, 0), 6),
        groups=dict(shared),
    )


def summarize(events):
    """Report disjoint activity totals. A duration sum can include concurrent work."""
    phases = collections.defaultdict(list)
    components = collections.defaultdict(list)
    operations = collections.defaultdict(list)
    for item in events:
        phase = item["phase"]
        group = item["group"]
        phases[phase].append(item)
        components[phase, group].append(item)
        operations[phase, group, item["op"], item["kernel"]].append(item)

    def totals(items):
        kernels = [x for x in items if x["kernel"] not in ("MEMCPY", "MEMSET")]
        info = dict(activities=len(items), kernels=len(kernels), ms=round(sum(e["ms"] for e in items), 6))
        info["active_ms"] = _active_ms(items)
        if any("read" in item for item in items):
            info.update(
                dram_read_bytes=sum(e["read"] for e in kernels),
                dram_write_bytes=sum(e["write"] for e in kernels),
            )
        return info

    return dict(
        total=totals(events),
        phases={k: totals(v) for k, v in phases.items()},
        groups=[dict(phase=p, group=g, **totals(items)) for (p, g), items in components.items()],
        operations_over_1ms=[
            dict(phase=p, group=g, op=o, kernel=k, **totals(items))
            for (p, g, o, k), items in operations.items()
            if sum(e["ms"] for e in items) >= 1
        ],
        overlap=overlap(events),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Nsight Systems SQLite export")
    parser.add_argument("--counters", type=Path, help="Optional matching Nsight Compute raw CSV")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    events = collect(args.trace)
    if args.counters:
        counters(events, args.counters)
    result = summarize(events)
    result["queue"] = queue_stats(args.trace, events)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["phases"], indent=2))

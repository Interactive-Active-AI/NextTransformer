"""Time clean steps first, then capture a training step with Nsight Systems or Compute.

Only the tracing process installs NVTX wrappers. Use cudaProfilerApi capture
and CUDA/NVTX tracing for Nsight Systems. See msar_profile.md for commands.
"""

import argparse
import json
import statistics
from contextlib import nullcontext
from functools import wraps
from pathlib import Path

import torch

from flash_residuals.benchmarks import model
from flash_residuals.ops.attnres import fast as attnres
from flash_residuals.ops.msar import fast_read, fused


def attach(obj, name, label):
    fn = getattr(obj, name)

    @wraps(fn)
    def marked(*args, **kw):
        with torch.cuda.nvtx.range("FR/" + label):
            return fn(*args, **kw)

    if isinstance(obj, type) and issubclass(obj, torch.autograd.Function):
        marked = staticmethod(marked)
    setattr(obj, name, marked)


def annotate():
    for obj, name, label in [
        (model.BenchmarkTransformerLM, "_run_sublayer", "norm"),
        (model.CausalSelfAttention, "forward", "attention"),
        (model.MLP, "forward", "mlp"),
        (model.BenchmarkTransformerLM, "_msar_hidden", "msar.other"),
        (model, "msar_source_key", "history.key"),
        (fast_read, "temporal_ordered", "expand"),
        (fast_read, "ordered_key", "history.key"),
        (fast_read, "ordered_read", "history"),
        (fast_read, "_score", "history.scores"),
        (fused, "live", "live"),
        (attnres, "apply_groups", "attnres.other"),
        (torch.nn.grad, "conv1d_weight", "expand.dw"),
    ]:
        attach(obj, name, label)
    for cls, label in [
        (fast_read._SourceKey, "history.key"),
        (fast_read._QueryTiles, "history.scores"),
        (fast_read._Expand, "expand"),
        (fast_read._Boundary, "expand"),
        (fast_read._Values, "history.values"),
        (fast_read._HeadValues, "history.values"),
        (fast_read._TailValues, "history.values"),
        (fast_read._ReplayScores, "history.scores"),
        (fused._Live, "live"),
        (fast_read._Online, "online"),
        (fast_read._History, "history.read"),
        (attnres._Read, "attnres.read"),
        (attnres._History, "attnres.history"),
    ]:
        for op in ("forward", "backward"):
            attach(cls, op, label)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["dense", "attnres_fast", "msar_fast", "msar_recompute_fast"])
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--trace", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1 or args.batch < 1 or args.trace not in (0, 1):
        parser.error("Use a positive batch and step count and --trace 0 or 1")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    m = model.BenchmarkTransformerLM(method=args.method).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
    x, y = (torch.randint(0, 32768, (args.batch, 2048), device="cuda") for _ in range(2))

    def step(events=None, tag=False):
        def section(name):
            if events is not None:
                events.append(torch.cuda.Event(enable_timing=True))
                events[-1].record()
            return torch.cuda.nvtx.range("step/" + name) if tag else nullcontext()

        with section("forward"):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = m(x, y)
        with section("backward"):
            loss.backward()
        with section("optimizer"):
            opt.step()
        if events is not None:
            events.append(torch.cuda.Event(enable_timing=True))
            events[-1].record()
        return loss.detach()

    torch.cuda.reset_peak_memory_stats()
    losses = [step() for _ in range(3)]
    torch.cuda.synchronize()
    timers = [[] for _ in range(args.steps)]
    losses.extend(step(timer) for timer in timers)
    torch.cuda.synchronize()
    timings = [[a.elapsed_time(b) for a, b in zip(row, row[1:])] for row in timers]
    assert torch.isfinite(torch.stack(losses)).all().item()
    record = dict(
        method=args.method,
        batch=args.batch,
        parameters=sum(p.numel() for p in m.parameters()),
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        phases_ms=timings,
        means_ms=list(map(statistics.mean, zip(*timings))),
        step_ms=statistics.mean(map(sum, timings)),
    )
    print(args.method, record["means_ms"], record["step_ms"], record["peak_gib"])
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    if args.trace:
        annotate()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        with torch.autograd.profiler.emit_nvtx():
            for _ in range(args.trace):
                step(tag=True)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()

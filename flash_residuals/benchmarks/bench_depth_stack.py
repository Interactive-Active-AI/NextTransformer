"""Time the standalone depth stack with fixed synthetic sublayer deltas.

Run with python -m flash_residuals.benchmarks.bench_depth_stack.
Use bench_e2e for real attention, MLP, loss and optimizer timings.
"""

from __future__ import annotations

import json
from statistics import median

import torch
from torch import nn
import torch.nn.functional as F

from .model import BenchmarkTransformerLM


class _DepthStack(BenchmarkTransformerLM):
    def _run_sublayer(self, h, k, *, prenormed):
        # Preserve the input gradient path and all normalization boundaries.
        x = h if prenormed else F.rms_norm(h, (self.width,))
        return x.bfloat16() * 0.125 + self.deltas[k]


def measure(method: str, batch: int) -> dict:
    torch.manual_seed(42)
    with torch.device("meta"):
        model = _DepthStack(method=method)
    model.attns = model.mlps = nn.ModuleList()
    model.embed = model.lm_head = nn.Identity()
    model.to_empty(device="cuda")
    with torch.no_grad():
        for layer in model.residual_maps:
            layer.reset_parameters()
            layer.query.normal_(std=0.01)
        banks = (model.msar_initial, *model.msar_writes) if hasattr(model, "msar_initial") else ()
        for temporal in banks:
            for tap in temporal.taps:
                tap.normal_(std=0.1)

    shape = (batch, 2048, model.width)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    model.deltas = torch.randn((2 * model.layers, *shape), device="cuda", dtype=x.dtype)
    grad = torch.randn_like(x)
    times = []
    for step in range(10):
        model.zero_grad(set_to_none=True)
        x.grad = None
        if step == 3:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
        start, mid, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        start.record()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = model(x)
        mid.record()
        y.backward(grad)
        end.record()
        end.synchronize()
        if step >= 3:
            times.append((start.elapsed_time(mid), mid.elapsed_time(end), start.elapsed_time(end)))
        del y
    peak = torch.cuda.max_memory_allocated() - base
    if not torch.isfinite(x.grad).all():
        raise FloatingPointError(f"Non-finite input gradient for {method}")
    forward, backward, total = map(median, zip(*times))
    return dict(method=method, batch_size=batch, forward_ms=round(forward, 3),
                backward_ms=round(backward, 3), total_ms=round(total, 3),
                incremental_peak_gib=round(peak / 2**30, 3))


if __name__ == "__main__":
    for name, batch in [("attnres_fast", 8), ("msar_fast", 4)]:
        print(json.dumps(measure(name, batch)), flush=True)

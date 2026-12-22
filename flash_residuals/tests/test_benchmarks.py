"""CPU regression tests for the standalone benchmark and parity checks."""

import json
import math
import sys

import pytest
import torch

from flash_residuals.benchmarks import bench_e2e
from flash_residuals.benchmarks.model import BenchmarkTransformerLM
from flash_residuals.benchmarks.plot_overhead import overhead_pct
from flash_residuals.benchmarks.verify_parity import max_relative_error


@pytest.mark.parametrize("method", [m for m in BenchmarkTransformerLM.SUPPORTED_METHODS if m.endswith("_fast")])
def test_fast_benchmark_disallows_reference_fallback(method):
    model = BenchmarkTransformerLM(method=method, width=128, layers=1, vocab_size=16)
    with pytest.raises(ValueError, match="fused"):
        model(torch.zeros(1, 4, dtype=torch.long))


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf])
def test_nonfinite_step_fails_parity_in_either_run(invalid):
    good = [2.0, 1.0, 1.0]
    bad = [2.0, invalid, 1.0]
    assert max_relative_error(good, bad) == math.inf
    assert max_relative_error(bad, good) == math.inf


def test_parity_checks_every_step():
    assert max_relative_error([1.0, 2.0, 1.0], [1.0, 1.5, 1.0]) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        max_relative_error([1.0, 1.0], [1.0])


def test_overhead_uses_paired_dense_timing_and_skips_oom():
    results = {"dense": {"ms": 100}, "mhc_fast": {"ms": 120, "overhead_pct": 99}}
    assert overhead_pct(results, "mhc_fast") == pytest.approx(20)
    for method in results:
        oom = {**results, method: {"oom": True, "ms": None}}
        assert math.isnan(overhead_pct(oom, "mhc_fast"))


def test_benchmark_records_actual_settings(monkeypatch, tmp_path):
    out = tmp_path / "sweep.json"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(bench_e2e, "bench_one", lambda **kw: {"oom": True, "ms": None})
    monkeypatch.setattr(sys, "argv", [
        "bench_e2e", "--methods", "dense", "--no-adamw", "--streams", "8", "--group-size", "2",
        "--warmup", "1", "--steps", "5", "--out-json", str(out),
    ])
    bench_e2e.main()
    meta = json.loads(out.read_text())["meta"]
    assert meta["optimizer"] is None and meta["lr"] is None
    assert (meta["streams"], meta["group_size"], meta["warmup"], meta["steps"]) == (8, 2, 1, 5)


def test_shared_weights_follow_reference_updates(monkeypatch):
    from flash_residuals.benchmarks import verify_parity

    class ScalarModel(torch.nn.Module):
        def __init__(self, method, width, layers):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(2.0 if method == "ref" else 0.0))

        def cuda(self):
            return self

    def metrics(model, x, y):
        model.zero_grad(set_to_none=True)
        loss = model.weight.square()
        loss.backward()
        return loss.item(), model.weight.grad.item()

    monkeypatch.setattr(verify_parity, "BenchmarkTransformerLM", ScalarModel)
    monkeypatch.setattr(verify_parity, "step_metrics", metrics)
    lr, gr, lf, gf = verify_parity.compare_shared_weights(
        "ref", "fast", [(None, None)] * 3, width=1, layers=1, lr=0.1
    )
    assert lr == lf and gr == gf
    assert lr[0] > lr[1] > lr[2]

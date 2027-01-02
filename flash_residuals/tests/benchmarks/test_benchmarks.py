"""CPU regression tests for the standalone benchmark and parity checks."""

import json
import math
import sys

import pytest
import torch

from flash_residuals.benchmarks import bench_e2e
from flash_residuals.benchmarks.model import BenchmarkTransformerLM
from flash_residuals.benchmarks.plot_leaderboard import DEFAULT_JSON, compute_pareto_frontier
from flash_residuals.benchmarks.plot_overhead import batch_families, batch_points, overhead_pct
from flash_residuals.benchmarks.verify_parity import max_relative_error


def test_msar_torch_uses_reference_depth_read():
    model = BenchmarkTransformerLM(method="msar_torch", width=128, layers=2, vocab_size=16)
    assert model.residual_maps and all(reader.fused is False for reader in model.residual_maps)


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


def test_batch_panels_pair_each_reference_with_one_optimized_path_and_keep_oom():
    run = json.loads((DEFAULT_JSON.parent / "measurements/batch_sm90.json").read_text())
    board = json.loads(DEFAULT_JSON.read_text())
    rows, _ = batch_points(run, board)
    panels = batch_families(rows[0]["results"])
    paths = [path for panel in panels.values() for path in panel[1:]]
    for mid, panel in panels.items():
        assert panel == ["dense", mid + "_torch", mid + "_fast"]
    for row in rows:
        assert set(paths) == set(row["results"]) - {"dense", "msar_recompute_fast"}
    assert {(r["batch_size"], k) for r in rows for k in paths if r["results"][k]["oom"]} == {
        (2, "butterfly_res_torch"), (4, "butterfly_res_torch"), (6, "butterfly_res_torch"),
        (8, "butterfly_res_torch"), (6, "msar_torch"), (8, "msar_torch"),
    }
    del rows[-1]["results"]["msar_torch"]
    with pytest.raises(ValueError, match="same implementations"):
        batch_points(run, board)


def test_batch_figures_use_paired_timings_and_one_msar_score():
    run = json.loads((DEFAULT_JSON.parent / "measurements/batch_sm90.json").read_text())
    board = json.loads(DEFAULT_JSON.read_text())
    run["rows"].reverse()
    rows, points = batch_points(run, board)
    assert [r["batch_size"] for r in rows] == [1, 2, 4, 6, 8]
    latest = rows[-1]["results"]
    scores = {e["methodId"]: e["quality"].get("weighted_core") for e in board["entries"]}
    by_path = {name: (x, y) for x, y, name in points}
    for path in ("msar_fast", "msar_recompute_fast"):
        cost = 100 * (latest[path]["ms"] / latest["dense"]["ms"] - 1)
        assert by_path[path] == pytest.approx((cost, 100 * scores["msar"]))
    frontier = {name for _, _, name in compute_pareto_frontier(points)}
    assert "msar_fast" in frontier and "msar_recompute_fast" not in frontier

    latest["msar_fast"] = {"oom": True, "ms": None, "mem_gib": None}
    _, points = batch_points(run, board)
    assert "msar_fast" not in {name for _, _, name in points}
    rows[0]["results"]["dense"]["ms"] = 0
    with pytest.raises(ValueError, match="dense"):
        batch_points(run, board)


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


def test_batch_sweep_keeps_paired_results_after_oom(monkeypatch, tmp_path):
    def measure(*, method, batch_size, **kwargs):
        oom = method == "msar_fast" and batch_size == 6
        return {"oom": oom, "ms": None if oom else 1.0, "mem_gib": None if oom else 2.0}

    out = tmp_path / "batches.json"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(bench_e2e, "bench_one", measure)
    monkeypatch.setattr(sys, "argv", [
        "bench_e2e", "--sweep", "batch", "--methods", "dense,msar_fast",
        "--width", "512", "--layers", "3", "--seq-len", "32", "--out-json", str(out),
    ])
    bench_e2e.main()
    report = json.loads(out.read_text())
    assert report["sweep"] == "batch"
    rows = report["rows"]
    assert [r["batch_size"] for r in rows] == [1, 2, 4, 6, 8]
    assert all((r["width"], r["layers"], r["seq_len"]) == (512, 3, 32) for r in rows)
    assert all(r["results"]["dense"]["ms"] == 1.0 for r in rows)
    assert [r["results"]["msar_fast"]["oom"] for r in rows] == [False, False, False, True, False]


def test_parity_seed_controls_model_initialization(monkeypatch):
    from flash_residuals.benchmarks import verify_parity

    seeds = []

    class ScalarModel(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            seeds.append(torch.initial_seed())
            self.weight = torch.nn.Parameter(torch.rand(()))

        def cuda(self):
            return self

    monkeypatch.setattr(verify_parity, "BenchmarkTransformerLM", ScalarModel)
    with torch.random.fork_rng(devices=[]):
        options = dict(width=1, layers=1, lr=0.1)
        verify_parity.run_training("ref", [], **options)
        verify_parity.run_training("ref", [], **options, seed=43)
        verify_parity.run_training("fast", [], **options, seed=43)
        verify_parity.compare_shared_weights("ref", "fast", [], **options, seed=44)
    assert seeds == [42, 43, 43, 44, 44]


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


def test_concurrent_profile_keeps_host_order_and_counts_each_interval_once(tmp_path):
    from flash_residuals.benchmarks.profiling.summarize_depth_profile import counters, summarize

    def event(cid, stream, name, start, stop):
        return dict(
            cid=cid,
            stream=stream,
            phase="backward",
            group="online",
            op=name,
            kernel=name,
            start_ns=start * 1_000_000,
            end_ns=stop * 1_000_000,
            ms=stop - start,
        )

    # The auxiliary stream starts first, even though its kernel was submitted last.
    events = [
        event(3, 1, "other", 1, 3),
        event(1, 0, "cross_grad", 2, 6),
        event(2, 0, "window_grad", 4, 8),
    ]
    path = tmp_path / "metrics.csv"
    path.write_text(
        '"Kernel Name","dram__bytes_read.sum","dram__bytes_write.sum"\n'
        '"","byte","byte"\n'
        '"cross_grad",11,2\n"window_grad",12,3\n"other",13,4\n'
    )
    counters(events, path)
    assert [e["read"] for e in events] == [13, 11, 12]
    result = summarize(events)
    assert result["total"]["ms"] == 10
    assert result["total"]["active_ms"] == 7
    assert result["groups"][0]["active_ms"] == 7
    assert result["overlap"]["same_stream_excess_ms"] == 2
    path.write_text(path.read_text().replace("cross_grad", "unrelated"))
    with pytest.raises(AssertionError):
        counters(events, path)

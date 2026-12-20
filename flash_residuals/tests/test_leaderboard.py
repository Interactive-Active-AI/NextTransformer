"""Keep standalone timings and independently sourced quality metrics separate."""

import json

import pytest

from flash_residuals.benchmarks.plot_leaderboard import (
    DEFAULT_JSON,
    compute_pareto_frontier,
    format_markdown_table,
    sync_from_benchmark,
    sync_from_nextt_runs,
)


def test_sync_uses_one_dense_baseline_and_clears_stale_timings():
    board = json.loads(DEFAULT_JSON.read_text())
    run = {
        "meta": {
            "model": "BenchmarkTransformerLM", "dtype": "bfloat16_autocast", "optimizer": "AdamW(fused=True)",
            "cudagraph": False, "torch_compile": False, "activation_checkpointing": False,
            "device_memory_bytes": 80 * 2**30, "capability": "sm_80", "torch": "test",
            "triton": "test", "cuda": "test", "streams": 4, "group_size": 4,
            "warmup": 3, "steps": 6, "lr": 0.0001,
        },
        "rows": [{
            "width": 1536, "layers": 23, "batch_size": 8, "seq_len": 2048,
            "results": {
                "dense": {"ms": 100, "mem_gib": 32, "params_b": 0.75, "oom": False},
                "mhc_torch": {"ms": None, "mem_gib": None, "oom": True},
                "mhc_fast": {"ms": 118, "mem_gib": 48, "oom": False},
            },
        }],
    }
    sync_from_benchmark(board, run)
    by_id = {e["methodId"]: e for e in board["entries"]}
    assert by_id["mhc"]["efficiency"]["fast_overhead_pct"] == 18
    assert by_id["simplehc"]["efficiency"] is None
    assert "OOM | **+18.00%** | 48.0 GiB" in format_markdown_table(board)
    run["rows"][0]["results"]["dense"]["ms"] = None
    with pytest.raises(ValueError, match="Dense"):
        sync_from_benchmark(board, run)


def test_sync_rejects_incomplete_quality_run(tmp_path):
    board = json.loads(DEFAULT_JSON.read_text())
    (tmp_path / "mhc.json").write_text('{"methodId":"mhc","complete":false}')
    with pytest.raises(ValueError, match="mhc"):
        sync_from_nextt_runs(board, tmp_path)


def test_frontier_prefers_better_score_at_equal_cost():
    assert compute_pareto_frontier([(1, 2, "a"), (1, 3, "b"), (2, 3, "c")]) == [(1, 3, "b")]


def test_published_timings_and_readme_match_bundled_measurements():
    board = json.loads(DEFAULT_JSON.read_text())
    run = json.loads((DEFAULT_JSON.parent / "measurements" / "single.json").read_text())
    sync_from_benchmark(board, run)
    assert board == json.loads(DEFAULT_JSON.read_text())
    assert format_markdown_table(board) in (DEFAULT_JSON.parent.parent / "README.md").read_text()


def test_contributor_report_is_separate_from_the_standalone_timings():
    reported = json.loads((DEFAULT_JSON.parent / "reports" / "sm90.json").read_text())
    measured = json.loads(DEFAULT_JSON.read_text())
    assert "sm_90" in reported["efficiencyProtocol"]["hardware"]
    assert "sm_80" in measured["efficiencyProtocol"]["hardware"]
    for board, dense_ms in [(reported, 156.7), (measured, 468.45)]:
        entries = {e["methodId"]: e["efficiency"] for e in board["entries"]}
        assert entries["dense_full"]["torch_ms"] == dense_ms
        for key in ("mhc", "simplehc"):
            pair = entries[key]
            assert pair["speedup_vs_torch"] == round(pair["torch_ms"] / pair["fast_ms"], 2)
    assert "OOM | OOM" in format_markdown_table(reported)

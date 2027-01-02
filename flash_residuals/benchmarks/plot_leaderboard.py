"""Quality vs. Efficiency Pareto Leaderboard generator for flash_residuals.

Reads `leaderboard.json` (compatible with NextTransformer `results/runs/*.json`
methodId keys, with zero runtime dependency on `nexttransformer`), optionally
syncs official 49B quality metrics from a NextTransformer checkout, renders a
clean, neutral, uniform-linear CORE-22 Pareto figure with a far-right
`OOM` column, and can print a Markdown table.

Examples:
    # Standalone (uses bundled leaderboard.json)
    python -m flash_residuals.benchmarks.plot_leaderboard \
        --out flash_residuals/assets/leaderboard_pareto.png --markdown

    # Sync latest official 49B quality scores from NextTransformer results/runs/
    python -m flash_residuals.benchmarks.plot_leaderboard \
        --sync-nextt-results results/runs --write-json \
        --out flash_residuals/assets/leaderboard_pareto.png --markdown
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

DEFAULT_JSON = Path(__file__).resolve().parent / "leaderboard.json"
DEFAULT_OUT = Path("leaderboard_pareto.png")

# Balanced editorial palette with equal visual weight across all methods
METHOD_STYLE: dict[str, dict[str, Any]] = {
    "dense_full": {"color": "#475569", "halo": "#E2E8F0", "marker": "D", "size": 74},
    "simplehc": {"color": "#0D9488", "halo": "#CCFBF1", "marker": "o", "size": 84},
    "mhc": {"color": "#EA580C", "halo": "#FFEDD5", "marker": "s", "size": 82},
    "hc": {"color": "#2563EB", "halo": "#DBEAFE", "marker": "^", "size": 86},
    "attnres": {"color": "#7C3AED", "halo": "#EDE9FE", "marker": "v", "size": 86},
    "msar": {"color": "#D97706", "halo": "#FEF3C7", "marker": "P", "size": 86},
    "butterfly_res": {"color": "#E11D48", "halo": "#FFE4E6", "marker": "*", "size": 135},
}
FALLBACK_PALETTE = [
    ("#0284C7", "#E0F2FE"),
    ("#9333EA", "#F3E8FF"),
    ("#16A34A", "#DCFCE7"),
    ("#DC2626", "#FEE2E2"),
]

# Clean, collision-free label placement hints for the uniform-linear axis (B=8)
MAIN_HINTS: dict[str, dict[str, Any]] = {
    "dense_full": {"fast_xy": (9, -12), "fast_ha": "left", "fast_va": "top"},
    "simplehc": {
        "fast_xy": (7, -12),
        "fast_ha": "left",
        "fast_va": "top",
        "torch_xy": (6, -9),
        "torch_ha": "left",
        "torch_va": "top",
        "rad": 0.0,
    },
    "mhc": {
        "fast_xy": (8, 12),
        "fast_ha": "left",
        "fast_va": "bottom",
        "torch_xy": (0, 11),
        "torch_ha": "center",
        "torch_va": "bottom",
        "rad": 0.0,
    },
    "hc": {
        "fast_xy": (-12, -15),
        "fast_ha": "center",
        "fast_va": "top",
        "torch_xy": (4, -13),
        "torch_ha": "left",
        "torch_va": "top",
        "rad": -0.05,
    },
    "attnres": {
        "fast_xy": (0, -14),
        "fast_ha": "center",
        "fast_va": "top",
        "torch_xy": (7, 10),
        "torch_ha": "left",
        "torch_va": "bottom",
        "rad": 0.0,
    },
    "butterfly_res": {
        "fast_xy": (-10, 11),
        "fast_ha": "right",
        "fast_va": "bottom",
    },
    "msar": {
        "fast_xy": (-10, -13),
        "fast_ha": "right",
        "fast_va": "top",
    },
}


def sync_from_nextt_runs(data: dict[str, Any], runs_dir: Path) -> int:
    """Refresh the derived quality columns in a checkout, preserving the original fields for consumers."""
    source = data["qualitySource"]
    weights = None
    updated = 0
    for entry in data.get("entries", []):
        mid = entry["methodId"]
        run_path = runs_dir / f"{mid}.json"
        if not run_path.is_file():
            continue
        run = json.loads(run_path.read_text())
        val_series = run.get("val") or []
        core_series = run.get("core") or []
        if (
            run.get("methodId") != mid or run.get("cohort") != source["cohort"]
            or run.get("protocol") != source["protocol"] or not run.get("complete")
            or run.get("step") != source["step"] or not val_series or not core_series
            or any(series[-1]["step"] != source["step"] for series in (val_series, core_series))
        ):
            raise ValueError(f"{mid}: expected a complete {source['cohort']} record at step {source['step']}")
        # Read data only. The standalone package never imports or executes the supplied checkout.
        if weights is None:
            path = runs_dir.resolve().parents[1] / "nexttransformer/evaluation/core-22-weights.json"
            weights = json.loads(path.read_text())
            if len(weights) != 22 or not math.isclose(math.fsum(weights.values()), 100, abs_tol=1e-6):
                raise ValueError("Invalid CORE-22 percentages")
        event = next(e for e in run["taskEvaluations"] if e["step"] == source["step"])
        scores = event["centered"]
        if scores.keys() != weights.keys() or not all(map(math.isfinite, scores.values())):
            raise ValueError(f"{mid}: expected 22 finite centered scores")
        tc = run.get("trainingCompute") or {}
        q = entry.setdefault("quality", {})
        q["weighted_core"] = math.fsum(w * scores[k] for k, w in weights.items()) / 100
        q["final_bpb"] = run.get("finalBpb")
        q["val_bpb"] = round(float(val_series[-1]["value"]), 6)
        q["core"] = round(float(core_series[-1]["value"]), 6)
        if "averageGflopsPerInputToken" in tc:
            q["gflops_per_token"] = round(float(tc["averageGflopsPerInputToken"]), 4)
        updated += 1
    if updated:
        source["scoring"] = "dense-core-22-v2"
    return updated


def sync_from_benchmark(data: dict[str, Any], run: dict[str, Any]) -> None:
    """Replace all timings together, using only a single standalone run and its own Dense baseline."""
    meta = run["meta"]
    if len(run["rows"]) != 1 or meta["model"] != "BenchmarkTransformerLM":
        raise ValueError("Use a single point from bench_e2e with a Dense baseline")
    if (
        meta["optimizer"] != "AdamW(fused=True)" or meta["dtype"] != "bfloat16_autocast"
        or meta["warmup"] < 3 or meta["steps"] < 6
        or meta["cudagraph"] or meta["torch_compile"] or meta["activation_checkpointing"]
    ):
        raise ValueError("Expected eager BF16 with fused AdamW, >=3 warmups and >=6 timed steps")
    row = run["rows"][0]
    results = row["results"]
    baseline = results.get("dense", {}).get("ms")
    if not baseline or not math.isfinite(baseline) or baseline <= 0:
        raise ValueError("A finite positive Dense latency is required")
    protocol = data["efficiencyProtocol"]
    protocol.update(
        hardware=f"1x {meta['device_memory_bytes'] / 2**30:.0f} GiB GPU ({meta['capability']})",
        modelShape=dict(D=row["width"], L=row["layers"], B=row["batch_size"],
                        T=row["seq_len"], N=meta["streams"], K=meta["group_size"]),
        model=meta["model"], denseParamsB=results["dense"]["params_b"],
        software={k: meta[k] for k in ("torch", "triton", "cuda")},
        warmup=meta["warmup"], steps=meta["steps"], lr=meta["lr"],
        metric="Steady-state full step overhead vs standalone Dense (%)",
    )
    for entry in data["entries"]:
        mid = entry["methodId"]
        ref = results.get("dense" if mid == "dense_full" else mid + "_torch")
        fast = results.get("dense" if mid == "dense_full" else mid + "_fast")
        if not fast:
            entry.update(efficiency=None, status="planned" if entry["optimizationStage"] == "reference_only" else "pending")
            continue
        times = {}
        for key, measurement in (("torch", ref), ("fast", fast)):
            ms = measurement["ms"] if measurement else None
            oom = bool(measurement and measurement["oom"])
            if measurement and not oom and (not ms or not math.isfinite(ms) or ms <= 0):
                raise ValueError(f"Invalid {key} latency for {mid}")
            times[key + "_ms"] = ms
            times[key + "_overhead_pct"] = round((ms / baseline - 1) * 100, 2) if ms else None
            times[key + "_oom"] = oom
        times["peak_vram_gib"] = fast["mem_gib"]
        times["speedup_vs_torch"] = round(times["torch_ms"] / times["fast_ms"], 2) if times["torch_ms"] and times["fast_ms"] else None
        entry["efficiency"] = times
        if mid == "dense_full":
            entry["status"] = "baseline"
        elif fast["oom"]:
            entry["status"] = "oom"
        else:
            entry["status"] = "optimized"


def compute_pareto_frontier(
    points: list[tuple[float, float, str]], higher_is_better: bool = True
) -> list[tuple[float, float, str]]:
    """Return non-dominated (overhead_pct, score, methodId) sorted by overhead_pct."""
    ordered = sorted(points, key=lambda p: (p[0], -p[1] if higher_is_better else p[1]))
    frontier: list[tuple[float, float, str]] = []
    best_y: float | None = None
    for x, y, mid in ordered:
        if best_y is None:
            frontier.append((x, y, mid))
            best_y = y
        elif higher_is_better and y > best_y:
            frontier.append((x, y, mid))
            best_y = y
        elif not higher_is_better and y < best_y:
            frontier.append((x, y, mid))
            best_y = y
    return frontier


def quality_fields(data):
    """Archived reports keep their historical score definitions. Never mix scales within a figure."""
    if data["qualitySource"].get("scoring") == "dense-core-22-v2":
        return "weighted_core", "final_bpb", "Weighted CORE-22", "Final BPB"
    return "core", "val_bpb", "Equal CORE-22", "Periodic BPB"


def format_markdown_table(data: dict[str, Any]) -> str:
    """Render a clean Markdown leaderboard table from leaderboard.json."""
    entries = data.get("entries", [])
    dense = next((e for e in entries if e["methodId"] == "dense_full"), None)
    score, validation, score_label, bpb_label = quality_fields(data)
    dense_score = dense["quality"].get(score) if dense else None
    dense_core = dense_score * 100.0 if dense_score is not None else None

    lines = [
        f"| Method (`methodId`) | {score_label} (↑) | {bpb_label} (↓) | PyTorch overhead | Triton overhead | Triton peak | Implementation |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for e in entries:
        mid = e["methodId"]
        name = e["name"]
        q = e.get("quality") or {}
        eff = e.get("efficiency")
        bpb = q.get(validation)
        core_pct = q[score] * 100.0 if q.get(score) is not None else None

        core_str = f"{core_pct:.2f}" if core_pct is not None else "-"
        if core_pct is not None and dense_core is not None and mid != "dense_full":
            core_str += f" ({core_pct - dense_core:+.2f})"

        bpb_str = f"{bpb:.4f}" if bpb is not None else "-"

        stage = e.get("optimizationStage")
        if eff is None:
            torch_ov = "-"
            flash_ov = "-"
            vram = "-"
            status = "Reference only" if stage == "reference_only" else "Pending benchmark"
        elif stage == "baseline" or e.get("status") == "baseline":
            torch_ov = "0.00%"
            flash_ov = "0.00%"
            vram = f"{eff['peak_vram_gib']:.1f} GiB"
            status = "Baseline"
        else:
            if eff.get("torch_oom"):
                torch_ov = "OOM"
            elif eff.get("torch_overhead_pct") is not None:
                torch_ov = f"{eff['torch_overhead_pct']:+.2f}%"
            else:
                torch_ov = "-"
            if eff.get("fast_oom") or e.get("status") == "oom":
                flash_ov, vram = "OOM", "-"
            else:
                flash_ov = f"**{eff['fast_overhead_pct']:+.2f}%**"
                vram = f"{eff['peak_vram_gib']:.1f} GiB"
            if stage in ("fused_bf16", "fully_optimized"):
                status = "Fused BF16"
            elif stage == "initial_triton":
                status = "Initial Triton"
            else:
                status = "Optimized"

        lines.append(
            f"| {name} (`{mid}`) | {core_str} | {bpb_str} | {torch_ov} | {flash_ov} | {vram} | {status} |"
        )
    return "\n".join(lines)


def plot_pareto(data: dict[str, Any], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    score, _, score_label, _ = quality_fields(data)
    entries = [
        e
        for e in data.get("entries", [])
        if e.get("efficiency") is not None and (e.get("quality") or {}).get(score) is not None
    ]
    if not entries:
        raise RuntimeError("No benchmarked entries found in leaderboard.json")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 1.0,
            "xtick.color": "#475569",
            "ytick.color": "#475569",
        }
    )

    fig, ax = plt.subplots(figsize=(12.8, 6.0), dpi=240, facecolor="white")
    fig.subplots_adjust(left=0.072, right=0.975, top=0.835, bottom=0.17)

    ax.set_facecolor("#FAFBFD")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, color="#E5EAF1", linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)

    # Determine finite X range + dedicated right-side OOM column
    finite_xs = []
    has_oom = False
    for e in entries:
        eff = e["efficiency"]
        if eff.get("fast_overhead_pct") is not None:
            finite_xs.append(float(eff['fast_overhead_pct']))
        if eff.get("torch_overhead_pct") is not None:
            finite_xs.append(float(eff['torch_overhead_pct']))
        if eff.get("fast_oom") or eff.get("torch_oom") or e.get("status") == "oom":
            has_oom = True

    max_finite = max(finite_xs) if finite_xs else 320.0
    oom_divider = max(100.0, max_finite + 25.0)
    x_oom = oom_divider + 26.0
    x_max = (x_oom + 22.0) if has_oom else (max_finite + 30.0)
    ax.set_xlim(-12.0, x_max)

    spacing = 25 if max_finite < 200 else (50 if max_finite < 500 else 100)
    ticks = list(range(0, int(max_finite + 10) + 1, spacing))
    tick_labels = [f"{v:+d}%" if v else "0%" for v in ticks]
    if has_oom:
        ticks.append(x_oom)
        tick_labels.append("OOM")
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels, fontsize=9.1)
    if has_oom:
        ax.get_xticklabels()[-1].set_color("#BE123C")
        ax.get_xticklabels()[-1].set_fontweight("bold")

    all_y = [float(e["quality"][score]) * 100.0 for e in entries]
    y_lo = min(all_y) - 0.75
    y_hi = max(all_y) + 0.85
    ax.set_ylim(y_lo, y_hi)

    # Neutral soft-indigo/slate <25% zone (unbiased across all method colors)
    ax.axvspan(0.0, 25.0, color="#6366F1", alpha=0.055, zorder=0.5)
    ax.axvline(25.0, color="#64748B", linewidth=1.0, linestyle=":", alpha=0.55, zorder=1)
    ax.text(
        12.5,
        y_hi - 0.14,
        "<25%",
        ha="center",
        va="top",
        fontsize=8.2,
        fontweight="bold",
        color="#475569",
        zorder=2,
    )

    # Soft rose OOM zone on the far right
    if has_oom:
        ax.axvspan(oom_divider, x_max, color="#FFF1F2", alpha=0.75, zorder=0.5)
        ax.axvline(oom_divider, color="#E11D48", linewidth=1.05, linestyle="--", alpha=0.45, zorder=1)
        ax.text(
            x_oom,
            y_hi - 0.14,
            "OOM",
            ha="center",
            va="top",
            fontsize=8.2,
            fontweight="bold",
            color="#BE123C",
            alpha=0.90,
            zorder=2,
        )

    # Dense baseline horizontal reference
    dense = next((e for e in entries if e["methodId"] == "dense_full"), None)
    if dense is not None:
        dense_y = float(dense["quality"][score]) * 100.0
        ax.axhline(dense_y, color="#94A3B8", linewidth=0.95, linestyle="--", alpha=0.60, zorder=1)

    # Dynamic Pareto frontier over non-OOM Fast implementations
    fast_pts = [
        (float(e["efficiency"]["fast_overhead_pct"]), float(e["quality"][score]) * 100.0, e["methodId"])
        for e in entries
        if e["efficiency"].get("fast_overhead_pct") is not None
    ]
    frontier = compute_pareto_frontier(fast_pts, higher_is_better=True)
    if len(frontier) >= 2:
        ax.plot(
            [p[0] for p in frontier],
            [p[1] for p in frontier],
            color="#1E293B",
            linestyle="--",
            linewidth=1.5,
            alpha=0.60,
            zorder=2,
        )

    def get_style(mid: str, idx: int) -> dict[str, Any]:
        if mid in METHOD_STYLE:
            return METHOD_STYLE[mid]
        c, h = FALLBACK_PALETTE[idx % len(FALLBACK_PALETTE)]
        return {"color": c, "halo": h, "marker": "o", "size": 84}

    oom_offsets = {"butterfly_res": -3.5, "msar": 3.5}

    for idx, e in enumerate(entries):
        mid = e["methodId"]
        name = e["name"]
        eff = e["efficiency"]
        y = float(e["quality"][score]) * 100.0
        st = get_style(mid, idx)
        c, halo = st["color"], st["halo"]
        hint = MAIN_HINTS.get(mid, {})

        # OOM even in Fast mode -> plot cleanly in the OOM column
        if eff.get("fast_oom") or e.get("status") == "oom":
            xo = x_oom + oom_offsets.get(mid, 0.0)
            ax.scatter([xo], [y], s=st["size"] * 1.9, marker=st["marker"], color=halo, zorder=4)
            ax.scatter(
                [xo], [y], s=st["size"], marker=st["marker"], color=c, edgecolor="white", linewidth=1.2, zorder=5
            )
            ax.annotate(
                f"{name} (OOM)",
                (xo, y),
                textcoords="offset points",
                xytext=hint.get("fast_xy", (-10, 10)),
                ha=hint.get("fast_ha", "right"),
                va=hint.get("fast_va", "bottom"),
                fontsize=8.4,
                fontweight="semibold",
                color=c,
                bbox=dict(facecolor="#FAFBFD", alpha=0.84, edgecolor="none", pad=0.7),
                zorder=6,
            )
            continue

        x_fast = float(eff['fast_overhead_pct'])

        if mid == "dense_full":
            ax.scatter([x_fast], [y], s=st["size"] * 2.0, marker=st["marker"], color=halo, zorder=4)
            ax.scatter(
                [x_fast], [y], s=st["size"], marker=st["marker"], color=c, edgecolor="white", linewidth=1.2, zorder=5
            )
            ax.annotate(
                "Dense (0%)",
                (x_fast, y),
                textcoords="offset points",
                xytext=hint.get("fast_xy", (9, -12)),
                ha=hint.get("fast_ha", "left"),
                va=hint.get("fast_va", "top"),
                fontsize=8.4,
                fontweight="semibold",
                color=c,
                zorder=6,
            )
            continue

        # PyTorch reference hollow marker (finite or in the OOM column) + arrow to Fast
        x_torch = (
            x_oom
            if eff.get("torch_oom")
            else (float(eff['torch_overhead_pct']) if eff.get("torch_overhead_pct") is not None else None)
        )
        if x_torch is not None:
            ax.scatter(
                [x_torch],
                [y],
                s=st["size"] * 0.62,
                marker=st["marker"],
                facecolors="white",
                edgecolors=c,
                linewidth=1.6,
                alpha=0.80,
                zorder=4,
            )
            rad = hint.get("rad", 0.0)
            ax.annotate(
                "",
                xy=(x_fast, y),
                xytext=(x_torch, y),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.46,head_width=0.25",
                    connectionstyle=f"arc3,rad={rad}",
                    color=c,
                    lw=1.4,
                    alpha=0.60,
                    shrinkA=6,
                    shrinkB=8,
                ),
                zorder=3,
            )
            torch_lbl = "Torch OOM" if eff.get("torch_oom") else f"{x_torch:+.0f}%"
            ax.annotate(
                torch_lbl,
                (x_torch, y),
                textcoords="offset points",
                xytext=hint.get("torch_xy", (0, 10)),
                ha=hint.get("torch_ha", "center"),
                va=hint.get("torch_va", "bottom"),
                fontsize=7.7,
                color=c,
                alpha=0.82,
                zorder=6,
            )

        # Triton marker with soft outer halo
        ax.scatter([x_fast], [y], s=st["size"] * 2.1, marker=st["marker"], color=halo, zorder=4)
        ax.scatter(
            [x_fast], [y], s=st["size"], marker=st["marker"], color=c, edgecolor="white", linewidth=1.3, zorder=5
        )
        ov_fmt = f"{x_fast:+.1f}%" if x_fast < 50.0 else f"{x_fast:+.0f}%"
        ax.annotate(
            f"{name} ({ov_fmt})",
            (x_fast, y),
            textcoords="offset points",
            xytext=hint.get("fast_xy", (0, 12)),
            ha=hint.get("fast_ha", "center"),
            va=hint.get("fast_va", "bottom"),
            fontsize=8.4,
            fontweight="semibold",
            color=c,
            bbox=dict(facecolor="#FAFBFD", alpha=0.84, edgecolor="none", pad=0.7),
            zorder=6,
        )

    # Neutral ideal direction callout
    ax.text(
        33.0,
        y_hi - 0.14,
        "↖  Better Quality & Lower Overhead",
        ha="left",
        va="top",
        fontsize=8.9,
        fontweight="bold",
        color="#334155",
    )

    ax.set_ylabel(f"NextTransformer 49B {score_label} (points ↑)", fontsize=10.3, fontweight="bold", color="#1E293B", labelpad=8)
    ax.set_xlabel(
        "Standalone training step overhead vs Dense (% ↓)",
        fontsize=9.7,
        color="#334155",
        labelpad=9,
    )

    shape = data.get("efficiencyProtocol", {}).get("modelShape", {})
    hw = data.get("efficiencyProtocol", {}).get("hardware", "GPU unspecified")
    d_val = shape.get("D", 1536)
    l_val = shape.get("L", 23)
    b_val = shape.get("B", 8)
    t_val = shape.get("T", 2048)

    fig.text(
        0.5,
        0.955,
        "flash_residuals · Quality-Efficiency Pareto Leaderboard",
        ha="center",
        va="top",
        fontsize=14.4,
        fontweight="bold",
        color="#0F172A",
    )
    fig.text(
        0.5,
        0.900,
        f"NextTransformer 49B (reference-v1, ~4.67 GFLOPs/tok)   ·   "
        f"Standalone D={d_val}, L={l_val}, B={b_val}, T={t_val}, BF16 + Fused AdamW, Eager ({hw})",
        ha="center",
        va="top",
        fontsize=9.2,
        color="#64748B",
    )

    # Completely neutral legend icons (no method color bias)
    legend_handles = [
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#475569", markersize=7.2, label="Dense Baseline (0%)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1E293B", markersize=7.6, label="Triton"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="white",
            markeredgecolor="#475569",
            markeredgewidth=1.6,
            markersize=7.2,
            label="PyTorch Reference (naive)",
        ),
        Line2D([0], [0], color="#1E293B", linestyle="--", linewidth=1.45, alpha=0.60, label="Pareto Frontier"),
        Patch(facecolor="#6366F1", alpha=0.10, edgecolor="#64748B", linestyle=":", label="Low-Overhead (<25%)"),
    ]
    if has_oom:
        legend_handles.append(Patch(facecolor="#FFF1F2", edgecolor="#E11D48", linestyle="--", label="Out of memory"))
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=6,
        frameon=False,
        bbox_to_anchor=(0.5, 0.015),
        fontsize=8.8,
        handletextpad=0.45,
        columnspacing=1.25,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=240, facecolor="white")
    plt.close(fig)
    print(f"Saved Pareto leaderboard figure to {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate flash_residuals Quality-Efficiency Pareto Leaderboard.")
    ap.add_argument("--leaderboard", default=str(DEFAULT_JSON), help="Path to leaderboard.json")
    ap.add_argument(
        "--sync-nextt-results",
        default=None,
        help="Optional path to NextTransformer results/runs directory to sync official quality metrics",
    )
    ap.add_argument("--sync-benchmark", type=Path, help="Single-point bench_e2e JSON including Dense")
    ap.add_argument("--write-json", action="store_true", help="Write synced metrics back to leaderboard.json")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Output PNG path")
    ap.add_argument("--markdown", action="store_true", help="Print Markdown leaderboard table to stdout")
    args = ap.parse_args()

    lb_path = Path(args.leaderboard)
    data = json.loads(lb_path.read_text())

    if args.sync_nextt_results:
        n = sync_from_nextt_runs(data, Path(args.sync_nextt_results))
        print(f"Synced quality metrics for {n} methods from {args.sync_nextt_results}")
    if args.sync_benchmark:
        sync_from_benchmark(data, json.loads(args.sync_benchmark.read_text()))
    if args.write_json:
        lb_path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        print(f"Updated {lb_path}")

    plot_pareto(data, Path(args.out))

    if args.markdown:
        print("\n" + format_markdown_table(data))


if __name__ == "__main__":
    main()

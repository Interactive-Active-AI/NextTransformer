"""Plot width/depth scaling or quality and batch scaling from bench_e2e.py JSON.

Examples:
    python -m flash_residuals.benchmarks.plot_overhead \
        --hidden-json hidden.json --depth-json depth.json \
        --out flash_residuals/assets/e2e_overhead_scaling.png
    python -m flash_residuals.benchmarks.plot_overhead \
        --batch-json flash_residuals/benchmarks/measurements/batch_sm90.json \
        --out-dir flash_residuals/assets
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def overhead_pct(results: dict, method: str) -> float:
    """Keep gaps in the curve where the method or its paired baseline ran out of memory."""
    trial = results[method]
    dense = results.get("dense", {})
    if trial.get("oom") or dense.get("oom"):
        return math.nan
    if trial.get("ms") is not None and dense.get("ms"):
        return (trial["ms"] / dense["ms"] - 1.0) * 100.0
    if trial.get("overhead_pct") is not None:
        return trial["overhead_pct"]
    raise ValueError(f"Missing {method} or dense timing for overhead calculation")


# Each entry maps an implementation to its official method, display name, color and marker.
_PATHS = {
    "dense": ("dense_full", "Dense", "#48586d", "D"),
    "mhc_fast": ("mhc", "mHC", "#c14350", "s"),
    "simplehc_fast": ("simplehc", "SimpleHC", "#008477", "o"),
    "hc_fast": ("hc", "HC", "#3974b4", "^"),
    "attnres_fast": ("attnres", "AttnRes", "#7553bf", "v"),
    "msar_fast": ("msar", "MSAR Fast", "#cc630b", "o"),
    "msar_recompute_fast": ("msar", "MSAR Recompute", "#09658e", "s"),
    "butterfly_res_fast": ("butterfly_res", "ButterflyRes", "#ac3472", "*"),
}


def batch_families(results: dict) -> dict[str, list[str]]:
    """Pair each reference with its primary optimized implementation and Dense."""
    families = {}
    for path in results:
        if path in ("dense", "msar_recompute_fast"):
            continue
        mid = _PATHS[path][0] if path in _PATHS else path.removesuffix("_torch").removesuffix("_fast")
        families.setdefault(mid, ["dense"]).append(path)
    if not families:
        raise ValueError("Expected at least one residual implementation")
    return families


def batch_points(run: dict, leaderboard: dict) -> tuple[list[dict], list[tuple[float, float, str]]]:
    """Join only the official scores. All costs, including Dense, come from this sweep."""
    meta = run["meta"]
    if meta.get("model") != "BenchmarkTransformerLM" or meta.get("optimizer") != "AdamW(fused=True)":
        raise ValueError("Expected full training steps from BenchmarkTransformerLM")
    rows = sorted(run["rows"], key=lambda r: r["batch_size"])
    if run.get("sweep") != "batch" or len(rows) < 2:
        raise ValueError("Expected a batch sweep from bench_e2e")
    if len({(r["width"], r["layers"], r["seq_len"]) for r in rows}) != 1:
        raise ValueError("A batch sweep must use a single width, depth and sequence length")
    if len({r["batch_size"] for r in rows}) != len(rows):
        raise ValueError("Expected one measurement per batch size")
    results = rows[-1]["results"]
    if "dense" not in results:
        raise ValueError("A batch sweep needs a dense baseline")
    for row in rows:
        if row["results"].keys() != results.keys():
            raise ValueError("Each batch must include the same implementations, including OOM results")
        for key, sample in row["results"].items():
            if sample.get("oom") and key != "dense":
                continue
            ms = sample.get("ms")
            if sample.get("oom") or ms is None or not math.isfinite(ms) or ms <= 0:
                raise ValueError(f"Invalid {key} timing at batch {row['batch_size']}")
    from flash_residuals.benchmarks.plot_leaderboard import quality_fields

    score, _, _, _ = quality_fields(leaderboard)
    quality = {e["methodId"]: (e.get("quality") or {}).get(score) for e in leaderboard["entries"]}
    points = []
    for method, (mid, *_) in _PATHS.items():
        if method in results and quality.get(mid) is not None:
            x = overhead_pct(results, method)
            if math.isfinite(x):
                points.append((x, quality[mid] * 100, method))
    if not points:
        raise ValueError("No measurements have matching CORE-22 scores")
    return rows, points


def plot_batch(run: dict, out_dir: Path) -> None:
    """Compare naive and optimized steps at the largest batch and across the sweep."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from flash_residuals.benchmarks.plot_leaderboard import DEFAULT_JSON, compute_pareto_frontier, quality_fields

    board = json.loads(DEFAULT_JSON.read_text())
    _, _, score_label, _ = quality_fields(board)
    rows, points = batch_points(run, board)
    last = rows[-1]
    families = batch_families(last["results"])
    results, batch = last["results"], last["batch_size"]
    shape = f"D={last['width']}    L={last['layers']}    T={last['seq_len']}"
    gpu = run["meta"]["capability"]
    suffix = gpu.replace("_", "")
    if not suffix.isalnum():
        raise ValueError("Invalid GPU capability")
    ink, slate, grid, red = "#15283c", "#506378", "#dfe6ee", "#ae2643"
    out_dir.mkdir(parents=True, exist_ok=True)

    def save(fig, name, title, subtitle, handles):
        fig.text(.042, .913, title, fontsize=19, weight="bold", color=ink)
        fig.text(.043, .851, subtitle, fontsize=11.5, color=slate)
        fig.text(.973, .916, gpu, fontsize=13, family="monospace", ha="right", weight="bold", color=ink)
        fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.988, .897), ncol=len(handles),
                   labelcolor=slate, frameon=False, handletextpad=.45, columnspacing=1.2, fontsize=10.5)
        for axis in fig.axes:
            axis.set_axisbelow(True)
            axis.grid(axis="y", color=grid, lw=.8)
            axis.spines[:].set_visible(False)
            axis.tick_params(length=0, color=slate, labelsize=10.5, pad=7)
        path = out_dir / f"{name}_{suffix}.png"
        fig.savefig(path, dpi=200, facecolor="white")
        plt.close(fig)
        print(f"Saved {path}")

    fig, ax = plt.subplots(figsize=(12.8, 6.1))
    fig.subplots_adjust(left=.074, right=.975, top=.78, bottom=.155)
    frontier = compute_pareto_frontier(points)
    (boundary,) = ax.plot([x for x, _, _ in frontier], [y for _, y, _ in frontier], "--",
                          color=slate, lw=1.6, label="Pareto frontier", zorder=1)
    ax.grid(axis="x", color=grid, lw=.6, alpha=.65)
    # The OOM column is categorical. Only finite optimized timings enter the frontier.
    finite = [overhead_pct(results, k) for k, v in results.items() if not v.get("oom")]
    step = 25 if max(finite) < 200 else 50
    ticks = list(range(0, int(max(finite)) + 1, step))
    labels = [f"{v}%" for v in ticks]
    limit = max(finite) + .5 * step
    oom = limit + .54 * step
    has_oom = len(finite) < len(results)
    if has_oom:
        ax.axvspan(limit, limit + 1.08 * step, color="#fff2f3", zorder=0)
        ax.axvline(limit, color=red, lw=1, ls="--", alpha=.45)
        ticks.append(oom)
        labels.append("OOM")
        limit += 1.08 * step
    ax.set_xlim(min(finite) - .23 * step, limit)
    ax.set_xticks(ticks, labels)
    ax.tick_params(labelcolor=slate)
    if has_oom:
        ax.get_xticklabels()[-1].set_color(red)
        ax.get_xticklabels()[-1].set_weight("bold")
    ax.margins(y=.29)
    ax.set_ylabel(f"{score_label} (points)", color=ink, labelpad=8, fontsize=12)
    ax.set_xlabel("Training step overhead vs Dense", color=ink, labelpad=9, fontsize=12)
    offsets = {"dense": (10, -5), "simplehc_fast": (3, -15), "mhc_fast": (14, 15),
               "attnres_fast": (2, -17), "msar_fast": (-56, 27), "msar_recompute_fast": (9, -17),
               "hc_fast": (-16, -16), "butterfly_res_fast": (0, 18)}
    # Draw the shared PyTorch reference once when a method has two optimized schedules.
    seen = set()
    for x, y, method in points:
        mid, name, color, marker = _PATHS[method]
        ref = mid + "_torch"
        if ref in results and ref not in seen:
            seen.add(ref)
            cost = overhead_pct(results, ref)
            ref_oom = results[ref].get("oom")
            if ref_oom:
                cost = oom + (-.09 if mid == "butterfly_res" else .09) * step
                label = name.split()[0] + "\nNaive OOM"
                dy = 25 if mid == "butterfly_res" else -25
            else:
                label = f"{results[ref]['ms']:.2f} ms"
                dy = 15 if mid in ("mhc", "attnres") else -16

            ax.annotate("", (x, y), (cost, y), arrowprops=dict(
                arrowstyle="-|>", color=color, alpha=.60, shrinkA=5, shrinkB=6, lw=1.4,
                connectionstyle="arc3"))
            ax.scatter(cost, y, s=123 if marker == "*" else 67, marker=marker, facecolor="white",
                       edgecolor=color, lw=1.6, zorder=3)
            ax.annotate(label, (oom if ref_oom else cost, y), xytext=(0, dy), ha="center", va="center",
                        textcoords="offset points", color=color, fontsize=10.5)
        ax.scatter(x, y, s=195 if marker == "*" else 109, marker=marker, color=color,
                   edgecolor="white", linewidth=1.4, zorder=4)
        label = f"{name}  {x:+.1f}%" if method != "dense" else "Dense  0%"
        ax.annotate(label, (x, y), xytext=offsets[method], textcoords="offset points", va="center",
                    ha="right" if method == "hc_fast" else "left", color=color, fontsize=11, weight="bold")
    keys = [Line2D([], [], lw=0, marker="o", mfc=fill, mec=ink, mew=1.4, ms=7, label=label)
            for fill, label in [("white", "Naive PyTorch (ms)"), (ink, "Optimized / Dense (%)")]]
    save(fig, "leaderboard_pareto", "Reference quality and training cost",
         f"49B {score_label}   ·   B={batch}    {shape}", [*keys, boundary])

    batches = [row["batch_size"] for row in rows]
    # Use a shared scale so equal bar heights have the same meaning in all panels.
    cols = min(3, len(families))
    nrows = math.ceil(len(families) / cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(12.8, 7.3), sharey=True, squeeze=False)
    fig.subplots_adjust(left=.08, right=.975, top=.742, bottom=.102, wspace=.12, hspace=.51)
    visible = {path for paths in families.values() for path in paths}
    timings = (row["results"][path] for row in rows for path in visible)
    max_ms = max(sample["ms"] for sample in timings if not sample.get("oom"))
    colors = {k: style[2] for k, style in _PATHS.items()}
    colors["dense"] = "#a1adbd"
    for ax, (mid, paths) in zip(axes.flat, families.items()):
        name = _PATHS[mid + "_fast"][1].removesuffix(" Fast") if mid + "_fast" in _PATHS else mid
        ax.set_title(name, loc="left", color=ink, weight="bold", pad=9, fontsize=13)
        ax.tick_params(labelcolor=slate)
        ax.set_ylim(0, max_ms * 1.15)
        ax.set_xticks(range(len(batches)), batches)
        ax.set_xlim(-.49, len(batches) - .51)
        width = .84 / len(paths)
        for i, path in enumerate(paths):
            naive = path.endswith("_torch")
            offset = (i - (len(paths) - 1) / 2) * width
            x = [j + offset for j in range(len(batches))]
            samples = [row["results"][path] for row in rows]
            times = [math.nan if s.get("oom") else s["ms"] for s in samples]
            c = colors.get(mid + "_fast" if naive else path, ink)
            ax.bar(x, times, width=.80 * width, color="white" if naive else c, edgecolor=c,
                   linewidth=1.35 if naive else 0, zorder=2)
            for b, t in zip(x, times):
                if math.isnan(t):
                    ax.text(b, .91, "OOM", transform=ax.get_xaxis_transform(), color=red,
                            va="center", ha="center", weight="bold", fontsize=10)
                elif naive:
                    ax.annotate(f"{t:.2f}", (b, t), xytext=(0, 6), textcoords="offset points",
                                ha="center", color=c, fontsize=10.1)
    for ax in list(axes.flat)[len(families):]:
        ax.remove()
    fig.supylabel("Training step time (ms)", x=.017, color=ink, fontsize=12)
    fig.supxlabel("Batch size", y=.019, color=ink, fontsize=12)
    keys = [Patch(fc=colors["dense"], label="Dense"),
            Patch(fc="white", ec=ink, lw=1.5, label="Naive PyTorch"),
            Patch(fc=ink, label="Optimized")]
    save(fig, "batch_scaling", "Batch scaling", f"One GPU   ·   {shape}", keys)


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden-json")
    ap.add_argument("--depth-json")
    ap.add_argument("--batch-json", type=Path, help="Batch sweep with Dense and residual implementations")
    ap.add_argument("--out-dir", type=Path, help="Output directory for batch and Pareto figures")
    ap.add_argument("--methods", help="Methods for the width and depth plot")
    ap.add_argument("--out", help="Output file for the width and depth plot")
    args = ap.parse_args()

    if args.batch_json:
        if args.out or args.hidden_json or args.depth_json or args.methods:
            ap.error("Use --batch-json with --out-dir for batch and Pareto figures")
        plot_batch(json.loads(args.batch_json.read_text()), args.out_dir or Path("."))
        return
    if not args.hidden_json or not args.depth_json or args.out_dir:
        ap.error("Use --hidden-json and --depth-json for the scaling figure or --batch-json for batch results")

    dh = json.loads(Path(args.hidden_json).read_text())
    dl = json.loads(Path(args.depth_json).read_text())
    methods = [m.strip() for m in (args.methods or "mhc_fast,simplehc_fast").split(",") if m.strip()]

    palette = ["#C2410C", "#0F766E", "#1D4ED8", "#7E22CE", "#B45309"]
    markers = ["s", "o", "^", "D", "v"]
    labels = {"mhc_fast": "mHC Fast (Triton)", "ihc_fast": "iHC Fast (Triton)", "simplehc_fast": "SimpleHC Fast (Triton)", "hc": "HC"}

    plt.rcParams.update({
        "font.size": 10.5, "axes.titlesize": 12, "axes.labelsize": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.alpha": 0.28, "grid.linestyle": "--",
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=200)

    def plot_panel(ax, data, xkey, xlabel, title):
        xs = [r[xkey] for r in data["rows"]]
        xi = np.arange(len(xs))
        all_ys = [[overhead_pct(r["results"], m) for r in data["rows"]] for m in methods]
        for idx, m in enumerate(methods):
            ys = all_ys[idx]
            c = palette[idx % len(palette)]
            ax.plot(xi, ys, marker=markers[idx % len(markers)], linewidth=2.4, markersize=7,
                    color=c, label=labels.get(m, m))
            for i, v in enumerate(ys):
                if not math.isfinite(v):
                    continue
                col_vals = [all_ys[j][i] for j in range(len(methods)) if math.isfinite(all_ys[j][i])]
                # Place annotation below the point if another curve sits just above it within 2.5%.
                has_close_above = any(0.0 < (other - v) < 2.5 for other in col_vals)
                dy = -14 if has_close_above else 8
                ax.annotate(f"{v:+.1f}%", (xi[i], v), textcoords="offset points", xytext=(0, dy),
                            ha="center", fontsize=9, fontweight="bold", color=c)
        ax.axhline(0, color="#64748B", linewidth=1.0, linestyle=":")
        ax.margins(x=0.085)
        ax.set_xticks(xi)
        ax.set_xticklabels([str(v) for v in xs])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("E2E Step Overhead vs dense (%)")
        ax.set_title(title)
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(min(ymin, -1.0), ymax * 1.14)
        ax.grid(True, axis="y")

    plot_panel(ax1, dh, "width", "Hidden Size (D)", "Scaling with Hidden Size")
    plot_panel(ax2, dl, "layers", "Model Depth (Layers L)", "Scaling with Depth")
    optimizer = dh["meta"]["optimizer"]
    if optimizer != dl["meta"]["optimizer"]:
        raise ValueError("Hidden and depth sweeps must use the same optimizer")
    mode = "Full Training Step" if optimizer else "Forward + Backward"
    fig.suptitle(f"Flash Residuals · {mode} Overhead (BF16, Eager)",
                 fontsize=12.5, fontweight="bold", y=1.01)
    handles, lbls = ax1.get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", ncol=len(lbls), frameon=False, bbox_to_anchor=(0.5, -0.04), fontsize=10)
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.98])
    out = Path(args.out or "flash_residuals/assets/e2e_overhead_scaling.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print(f"Saved figure to {out}")


if __name__ == "__main__":
    main()

"""Generate dual-panel E2E overhead scaling figure from bench_e2e.py JSON outputs.

Example:
    python -m flash_residuals.benchmarks.plot_overhead \
        --hidden-json hidden.json --depth-json depth.json \
        --out flash_residuals/assets/e2e_overhead_scaling.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden-json", required=True)
    ap.add_argument("--depth-json", required=True)
    ap.add_argument("--methods", default="mhc_fast,simplehc_fast")
    ap.add_argument("--out", default="flash_residuals/assets/e2e_overhead_scaling.png")
    args = ap.parse_args()

    dh = json.loads(Path(args.hidden_json).read_text())
    dl = json.loads(Path(args.depth_json).read_text())
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    palette = ["#C2410C", "#0F766E", "#1D4ED8", "#7E22CE", "#B45309"]
    markers = ["s", "o", "^", "D", "v"]
    labels = {"mhc_fast": "mHC Fast (Triton)", "simplehc_fast": "SimpleHC Fast (Triton)", "hc": "HC"}

    plt.rcParams.update({
        "font.size": 10.5, "axes.titlesize": 12, "axes.labelsize": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.alpha": 0.28, "grid.linestyle": "--",
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=200)

    def plot_panel(ax, data, xkey, xlabel, title):
        xs = [r[xkey] for r in data["rows"]]
        xi = np.arange(len(xs))
        for idx, m in enumerate(methods):
            ys = [
                r["results"][m]["overhead_pct"]
                if "overhead_pct" in r["results"][m]
                else (r["results"][m]["ms"] / r["results"]["dense"]["ms"] - 1.0) * 100.0
                for r in data["rows"]
            ]
            c = palette[idx % len(palette)]
            ax.plot(xi, ys, marker=markers[idx % len(markers)], linewidth=2.4, markersize=7,
                    color=c, label=labels.get(m, m))
            for i, v in enumerate(ys):
                ax.annotate(f"+{v:.1f}%", (xi[i], v), textcoords="offset points", xytext=(0, 8),
                            ha="center", fontsize=9, fontweight="bold", color=c)
        ax.axhline(0, color="#64748B", linewidth=1.0, linestyle=":")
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
    fig.suptitle("flash_residuals: End-to-End Training Step Overhead (BF16 + Fused AdamW, Eager)",
                 fontsize=12.5, fontweight="bold", y=1.01)
    handles, lbls = ax1.get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", ncol=len(lbls), frameon=False, bbox_to_anchor=(0.5, -0.04), fontsize=10)
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.98])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print(f"Saved figure to {out}")


if __name__ == "__main__":
    main()

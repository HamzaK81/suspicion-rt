"""Plot a benchmark:  python scripts/plot.py results/bench-<timestamp>.json

Writes results/figures/<bench-name>.png (+ .pdf for the paper): three small
multiples, each with one y-axis, naive vs content-aware against camera count.
When a bench has several trials, points are trial means and bars show min..max.
"""
import json
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots 1 and 2 of the validated reference palette, in fixed order.
SERIES = {"naive": ("#2a78d6", "o", "Naive baseline"), "content": ("#eb6834", "s", "Content-aware")}
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

PANELS = [
    ("detect.lat_p99", "Detection latency, p99 (ms)", 1000),
    ("event_view_age_p50", "View age, crime cameras, median (ms)", 1000),
    ("event_view_age_p99", "View age, crime cameras, p99 (ms)", 1000),
    ("detect_per_s", "Detections completed per second", 1),
]


def get(s, path):
    for k in path.split("."):
        s = s.get(k) if isinstance(s, dict) else None
    return s


def main(path):
    runs = json.load(open(path))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
                         "text.color": INK})
    fig, axes = plt.subplots(1, len(PANELS), figsize=(14, 3.4), facecolor=SURFACE)
    for ax, (key, title, scale) in zip(axes, PANELS):
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for policy, (color, marker, label) in SERIES.items():
            pts = defaultdict(list)
            for s in runs:
                v = get(s, key)
                if s["policy"] == policy and v is not None:
                    pts[s["cameras"]].append(v * scale)
            if not pts:
                continue
            xs = sorted(pts)
            mean = [sum(pts[x]) / len(pts[x]) for x in xs]
            lo = [m - min(pts[x]) for m, x in zip(mean, xs)]
            hi = [max(pts[x]) - m for m, x in zip(mean, xs)]
            ax.errorbar(xs, mean, yerr=[lo, hi], color=color, marker=marker, markersize=7,
                        linewidth=2, capsize=3, elinewidth=1, label=label,
                        markeredgecolor=SURFACE, markeredgewidth=1.5)
            ax.annotate(label, (xs[-1], mean[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK_2)
        ax.set_title(title, fontsize=9.5, loc="left", color=INK)
        ax.set_xlabel("cameras")
        ax.set_ylim(bottom=0)
        ax.margins(x=0.18)
        ax.set_xticks(sorted({s["cameras"] for s in runs}))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out_dir = os.path.join(os.path.dirname(os.path.abspath(path)), "figures")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0])
    fig.savefig(base + ".png", dpi=200, facecolor=SURFACE)
    fig.savefig(base + ".pdf", facecolor=SURFACE)
    print(f"wrote {base}.png and .pdf")


if __name__ == "__main__":
    main(sys.argv[1])

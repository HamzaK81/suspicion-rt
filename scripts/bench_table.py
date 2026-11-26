"""Turn a benchmark JSON into a results table (Markdown + CSV).

    python scripts/bench_table.py results/bench-ucf.json

One row per (cameras, policy): mean over trials, with min-max in brackets
when there are several trials. Writes results/<name>-table.md and .csv.
"""
import csv
import json
import os
import sys
from collections import defaultdict

COLS = [
    ("detect p99 (ms)", lambda s: s["detect"]["lat_p99"], 1000, 0),
    ("deadlines met (%)", lambda s: s["detect"]["met_rate"], 100, 0),
    ("crime-camera view age p50 (ms)", lambda s: s["event_view_age_p50"], 1000, 0),
    ("crime-camera view age p99 (ms)", lambda s: s["event_view_age_p99"], 1000, 0),
    ("detections/s", lambda s: s["detect_per_s"], 1, 1),
    ("classify p99 (ms)", lambda s: s["classify"]["lat_p99"], 1000, 0),
    ("alerts during crimes", lambda s: s["alerts"]["during_event"], 1, 1),
    ("alerts with no crime", lambda s: s["alerts"]["no_event"], 1, 1),
]


def fmt(vals, scale, nd):
    vals = [v * scale for v in vals if v is not None]
    if not vals:
        return "-"
    m = sum(vals) / len(vals)
    if len(vals) == 1 or max(vals) - min(vals) < 10 ** -nd:
        return f"{m:.{nd}f}"
    return f"{m:.{nd}f} [{min(vals):.{nd}f}-{max(vals):.{nd}f}]"


def main(path):
    runs = json.load(open(path))
    groups = defaultdict(list)
    for s in runs:
        groups[(s["cameras"], s["policy"])].append(s)
    header = ["cameras", "policy", "trials"] + [c[0] for c in COLS]
    rows = []
    for (n, p), ss in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1] != "naive")):
        rows.append([str(n), p, str(len(ss))] + [fmt([f(s) for s in ss], sc, nd) for _, f, sc, nd in COLS])
    base = os.path.splitext(path)[0]
    with open(base + "-table.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([header] + rows)
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    open(base + "-table.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1])

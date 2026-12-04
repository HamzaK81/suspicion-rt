"""Collateral impact and model page faults from a benchmark's raw runs.

    python scripts/extra_metrics.py results/bench-ucf.json

Collateral impact: view age of cameras that are NOT showing a crime, measured
(a) over the whole run and (b) only while another camera is showing one.
Page faults: classifier loads that blocked a request (fault_ms > 0) versus
loads done ahead of time by the scheduler's prefetch.
Writes results/<name>-extra.csv and prints a Markdown table.
"""
import csv, json, os, sys
from collections import defaultdict


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def one(run_dir):
    rows = list(csv.DictReader(open(os.path.join(run_dir, "view_age.csv"))))
    by_t = defaultdict(list)
    for r in rows:
        by_t[r["t"]].append(r)
    calm, calm_during = [], []
    for t, rs in by_t.items():
        crime_somewhere = any(r["event"] == "1" for r in rs)
        for r in rs:
            if r["event"] == "0" and r["age"] not in ("", "None"):
                calm.append(float(r["age"]))
                if crime_somewhere:
                    calm_during.append(float(r["age"]))
    reqs = list(csv.DictReader(open(os.path.join(run_dir, "requests.csv"))))
    faults = [float(r["fault_ms"]) for r in reqs if r["fault_ms"] not in ("", "None") and float(r["fault_ms"]) > 0]
    log = open(os.path.join(run_dir, "scheduler_log.csv"), encoding="utf8").read()
    return {"calm_p50": pct(calm, .5), "calm_p99": pct(calm, .99),
            "calm_during_p50": pct(calm_during, .5), "calm_during_p99": pct(calm_during, .99),
            "faults": len(faults), "fault_ms_mean": sum(faults) / len(faults) if faults else 0.0,
            "prefetches": log.count("prefetched classifier")}


def main(path):
    runs = json.load(open(path))
    groups = defaultdict(list)
    for s in runs:
        groups[(s["cameras"], s["policy"])].append(one(s["run_dir"]))
    keys = ["calm_p50", "calm_p99", "calm_during_p50", "calm_during_p99", "faults", "fault_ms_mean", "prefetches"]
    out = []
    for (n, p), ms in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1] != "naive")):
        row = {"cameras": n, "policy": p, "trials": len(ms)}
        for k in keys:
            vals = [m[k] for m in ms if m[k] is not None]
            row[k] = round(sum(vals) / len(vals), 3) if vals else None
        out.append(row)
    base = os.path.splitext(path)[0]
    with open(base + "-extra.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print("| cams | policy | calm-cam age p50 (ms) | p99 | calm-cam age p99 while a crime plays elsewhere | blocking page faults | mean fault (ms) | prefetches |")
    print("|---|---|---|---|---|---|---|---|")
    ms_ = lambda v: "-" if v is None else f"{v * 1000:.0f}"
    for r in out:
        print(f"| {r['cameras']} | {r['policy']} | {ms_(r['calm_p50'])} | {ms_(r['calm_p99'])} | {ms_(r['calm_during_p99'])} | {r['faults']} | {r['fault_ms_mean']:.0f} | {r['prefetches']} |")


if __name__ == "__main__":
    main(sys.argv[1])

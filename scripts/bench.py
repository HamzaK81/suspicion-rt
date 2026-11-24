"""Run an experiment matrix and save one summary per run.

    python scripts/bench.py --cameras 2 4 6 8 --policies naive content --duration 40 --surge-at 10 25

Every run is a fresh `python -m srt.run` (new processes, new shared memory),
headless, and the clock only starts once the models are loaded. Summaries are
appended to results/bench-<timestamp>.json; plot them with scripts/plot.py.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from summarize import print_summary, summarize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/demo.yaml")
    ap.add_argument("--cameras", type=int, nargs="+", default=[2, 4, 6, 8])
    ap.add_argument("--policies", nargs="+", default=["naive", "content"])
    ap.add_argument("--duration", type=float, default=40)
    ap.add_argument("--surge-at", type=float, nargs="*", default=[10, 25])
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--set", action="append", default=[], help="passed through to srt.run")
    ap.add_argument("--out")
    args = ap.parse_args()

    busy = subprocess.run(["pgrep", "-af", "voice_service|ears_service"], capture_output=True, text=True).stdout
    if busy.strip():
        print("warning: other GPU services are running and will skew the numbers:\n" + busy)

    out = args.out or os.path.join(ROOT, "results", f"bench-{time.strftime('%Y%m%d-%H%M%S')}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    results = []
    total = args.trials * len(args.cameras) * len(args.policies)
    k = 0
    for trial in range(1, args.trials + 1):
        for n in args.cameras:
            for policy in args.policies:
                k += 1
                name = f"bench-{policy}-{n}cam-t{trial}"
                print(f"\n[{k}/{total}] {name}", flush=True)
                cmd = [sys.executable, "-m", "srt.run", "--config", args.config, "--policy", policy,
                       "--cameras", str(n), "--duration", str(args.duration), "--no-dashboard",
                       "--run-name", name]
                for s in args.surge_at:
                    cmd += ["--surge-at", str(s)]
                for s in args.set:
                    cmd += ["--set", s]
                proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
                if proc.returncode != 0:
                    print(proc.stdout[-2000:], proc.stderr[-2000:])
                runs = sorted(glob.glob(os.path.join(ROOT, "results", "raw", f"*-{name}")))
                if not runs:
                    print("  no run folder found, skipping")
                    continue
                s = summarize(runs[-1])
                s.update(trial=trial, run_dir=os.path.relpath(runs[-1], ROOT))
                print_summary(s)
                results.append(s)
                with open(out, "w") as f:
                    json.dump(results, f, indent=1)
    print(f"\nsaved {len(results)} summaries to {out}")


if __name__ == "__main__":
    main()

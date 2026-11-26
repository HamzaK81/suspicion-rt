"""Calibrate the crime classifier's alert thresholds on labelled clips.

    python scripts/calibrate.py --clips data/videos/ucf/clips.csv

For every clip in clips.csv (columns file, category, event_start_s, event_end_s),
the script slides the classifier's window (8 frames over clip_seconds, exactly
what the runtime feeds it) along the clip every --hop seconds, letterboxing
frames to the frame-bus size first like the camera processes do.

Window labels
  positive  crime clip, window centre inside [event_start, event_end]
  negative  any window of a normal clip, or a crime-clip window that ends
            before the crime starts
  ignored   crime-clip windows straddling the start, or after the crime ends

Outputs per prompt set: ROC AUC over windows, and two candidate alert
thresholds: "zero false alarms" (just above the highest negative score) and
"<=2% of negative windows". For each, how many crime clips alert and how many
seconds after the crime starts. Writes results/calibration/<set>-windows.csv
and results/calibration/summary.json.
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from srt import config as cfgmod  # noqa: E402
from srt.camera import Letterbox  # noqa: E402


def read_frames(path, width, height):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    box = Letterbox(width, height)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(box(f).copy())
    cap.release()
    return frames, fps


def auc(pos, neg):
    """Probability a random positive window scores above a random negative one."""
    if not pos or not neg:
        return None
    allv = np.array(pos + neg)
    ranks = allv.argsort().argsort() + 1.0
    # average ranks for ties
    for v in np.unique(allv):
        m = allv == v
        ranks[m] = ranks[m].mean()
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def evaluate(rows, thr):
    """Clip-level result at threshold thr."""
    out = {"threshold": round(thr, 4), "crime_clips_alerted": 0, "crime_clips": 0,
           "normal_clips_false_alarm": 0, "normal_clips": 0, "time_to_alert_s": {}}
    by_clip = {}
    for r in rows:
        by_clip.setdefault(r["file"], []).append(r)
    for f, ws in by_clip.items():
        crime = ws[0]["category"] != "Normal"
        if crime:
            out["crime_clips"] += 1
            start = ws[0]["event_start"]
            hits = [w["t_end"] - start for w in ws
                    if w["t_end"] >= start and w["t_end"] <= ws[0]["event_end"] + 1.0 and w["p"] >= thr]
            if hits:
                out["crime_clips_alerted"] += 1
                out["time_to_alert_s"][f] = round(min(hits), 2)
            else:
                out["time_to_alert_s"][f] = None
        else:
            out["normal_clips"] += 1
            if any(w["p"] >= thr for w in ws):
                out["normal_clips_false_alarm"] += 1
    neg = [r["p"] for r in rows if r["label"] == 0]
    out["negative_windows_over"] = round(float(np.mean([p >= thr for p in neg])), 4) if neg else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/demo.yaml")
    ap.add_argument("--clips", default="data/videos/ucf/clips.csv")
    ap.add_argument("--hop", type=float, default=0.5)
    ap.add_argument("--sets", nargs="+", default=["default", "cctv"])
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    ccfg, fc = cfg["models"]["classifier"], cfg["frame"]
    import torch
    from srt.models import CrimeClassifier
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    clf = CrimeClassifier(ccfg, dev)
    clf.module.to(dev)

    prompt_sets = {
        "default": ccfg["prompts"],
        "cctv": {k: [f"CCTV footage of {p[0].lower() + p[1:]}" for p in v] for k, v in ccfg["prompts"].items()},
    }
    clips_csv = cfgmod.resolve(args.clips)
    clip_dir = os.path.join(os.path.dirname(clips_csv), "clips")
    clips = list(csv.DictReader(open(clips_csv)))
    print(f"{len(clips)} clips, device {dev}, window {ccfg['frames']} frames over {ccfg['clip_seconds']} s, hop {args.hop} s")
    videos = {c["file"]: read_frames(os.path.join(clip_dir, c["file"]), fc["width"], fc["height"]) for c in clips}

    out_dir = os.path.join(ROOT, "results", "calibration")
    os.makedirs(out_dir, exist_ok=True)
    summary = {}
    for name in args.sets:
        clf.set_prompts(prompt_sets[name])
        rows = []
        for c in clips:
            frames, fps = videos[c["file"]]
            crime = c["category"] != "Normal"
            es = float(c["event_start_s"]) if crime else None
            ee = float(c["event_end_s"]) if crime else None
            step = max(1, round(fps * ccfg["clip_seconds"] / ccfg["frames"]))
            span = step * (ccfg["frames"] - 1) / fps
            t = span
            while t <= (len(frames) - 1) / fps + 1e-6:
                end = int(round(t * fps))
                idx = [end - step * (ccfg["frames"] - 1 - k) for k in range(ccfg["frames"])]
                with torch.inference_mode():
                    peak = clf([frames[i] for i in idx])
                p, top = clf.crime_score(peak)
                centre = t - span / 2
                if not crime:
                    label = 0
                elif es <= centre <= ee:
                    label = 1
                elif t < es:
                    label = 0
                else:
                    label = None
                rows.append({"file": c["file"], "category": c["category"], "t_end": round(t, 2),
                             "event_start": es, "event_end": ee, "label": label, "p": p, "top": top})
                t += args.hop
        pos = [r["p"] for r in rows if r["label"] == 1]
        neg = [r["p"] for r in rows if r["label"] == 0]
        zero_fa = max(neg) + 0.005
        fa2 = float(np.quantile(neg, 0.98))
        cat_hit = [r["top"] == r["category"].lower().replace(" ", "_") for r in rows if r["label"] == 1]
        s = {
            "windows": {"positive": len(pos), "negative": len(neg)},
            "auc": auc(pos, neg),
            "positive_median": float(np.median(pos)), "negative_median": float(np.median(neg)),
            "negative_p95": float(np.quantile(neg, 0.95)),
            "top_label_correct_during_crime": round(float(np.mean(cat_hit)), 3),
            "zero_false_alarms": evaluate(rows, zero_fa),
            "two_percent_windows": evaluate(rows, fa2),
            "per_clip_max_during_crime": {
                f: round(max(r["p"] for r in rows if r["file"] == f and r["label"] == 1), 3)
                for f in sorted({r["file"] for r in rows if r["label"] == 1})},
            "per_normal_clip_max": {
                f: round(max(r["p"] for r in rows if r["file"] == f), 3)
                for f in sorted({r["file"] for r in rows if r["category"] == "Normal"})},
        }
        summary[name] = s
        with open(os.path.join(out_dir, f"{name}-windows.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        z, t2 = s["zero_false_alarms"], s["two_percent_windows"]
        print(f"\n== prompts: {name}")
        print(f"  windows: {len(pos)} crime, {len(neg)} normal   AUC {s['auc']:.3f}"
              f"   median score crime {s['positive_median']:.3f} vs normal {s['negative_median']:.3f}"
              f"   top label right during crime {s['top_label_correct_during_crime']:.0%}")
        for lbl, e in (("zero false alarms", z), ("<=2% normal windows", t2)):
            print(f"  threshold {e['threshold']:.3f} ({lbl}): crime clips alerted {e['crime_clips_alerted']}/{e['crime_clips']},"
                  f" normal clips with a false alarm {e['normal_clips_false_alarm']}/{e['normal_clips']},"
                  f" time to alert {e['time_to_alert_s']}")
        print(f"  max score during each crime: {s['per_clip_max_during_crime']}")
        print(f"  max score on each normal clip: {s['per_normal_clip_max']}")
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    main()

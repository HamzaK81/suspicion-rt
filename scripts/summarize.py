"""Summarise runs:  python scripts/summarize.py results/raw/<run-folder> [more folders...]

Metrics (all times in seconds):
  latency     frame capture -> result back at the scheduler, per request
  view age    sampled every 100 ms per camera: how old the newest analysed frame is.
              This is the policy-independent number: it captures both slow results
              and cameras that are simply not being analysed.
  alerts      split by whether an event clip was playing (ground truth), and the
              delay from the event clip starting to the first alert on that camera.
"""
import csv
import json
import os
import sys


def _pct(vals, q):
    vals = sorted(vals)
    return vals[min(len(vals) - 1, int(q * len(vals)))] if vals else None


def _rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def summarize(run_dir):
    meta = json.load(open(os.path.join(run_dir, "config.json")))
    cfg = meta["cfg"]
    req = _rows(os.path.join(run_dir, "requests.csv"))
    ages = _rows(os.path.join(run_dir, "view_age.csv"))
    alerts = _rows(os.path.join(run_dir, "alerts.csv"))
    out = {"run": os.path.basename(run_dir), "policy": cfg["policy"], "cameras": len(cfg["cameras"])}

    for kind in ("detect", "classify"):
        rs = [r for r in req if r["kind"] == kind]
        lat = [float(r["latency"]) for r in rs if r["latency"]]
        ev_lat = [float(r["latency"]) for r in rs if r["latency"] and r["event"] == "1"]
        status = {}
        for r in rs:
            status[r["status"]] = status.get(r["status"], 0) + 1
        out[kind] = {
            "requests": len(rs), "status": status, "done": len(lat),
            "lat_p50": _pct(lat, .5), "lat_p99": _pct(lat, .99), "lat_max": max(lat) if lat else None,
            "event_lat_p50": _pct(ev_lat, .5), "event_lat_p99": _pct(ev_lat, .99),
            "met_rate": (sum(int(r["met"]) for r in rs) / len(rs)) if rs else None,
        }
        faults = [float(r["fault_ms"]) for r in rs if r["fault_ms"] and float(r["fault_ms"]) > 0]
        out[kind]["faults"] = len(faults)
        out[kind]["fault_ms_avg"] = sum(faults) / len(faults) if faults else 0.0

    times = [float(a["t"]) for a in ages]
    span = (max(times) - min(times)) if times else 0
    out["duration_s"] = round(span, 1)
    out["detect_per_s"] = round(out["detect"]["done"] / span, 2) if span else None
    out["view_age_p50"] = _pct([float(a["age"]) for a in ages], .5)
    out["view_age_p99"] = _pct([float(a["age"]) for a in ages], .99)
    ev = [float(a["age"]) for a in ages if a["event"] == "1"]
    out["event_view_age_p50"] = _pct(ev, .5)
    out["event_view_age_p99"] = _pct(ev, .99)

    during = [a for a in alerts if a["event"] == "1"]
    out["alerts"] = {"total": len(alerts), "during_event": len(during),
                     "no_event": len(alerts) - len(during)}
    first = {}
    for a in during:
        if a["since_event"]:
            key = a["cam"]
            first[key] = min(first.get(key, 1e9), float(a["since_event"]))
    out["alerts"]["time_to_alert_avg"] = sum(first.values()) / len(first) if first else None
    out["alerts"]["cameras_alerted"] = len(first)
    return out


def fmt(x, ms=True):
    if x is None:
        return "-"
    return f"{x * 1000:.0f} ms" if ms else f"{x:.2f}"


def print_summary(s):
    d, c, a = s["detect"], s["classify"], s["alerts"]
    print(f"== {s['run']}  policy={s['policy']}  cameras={s['cameras']}  measured={s['duration_s']}s")
    print(f"  detect    {d['done']} done ({s['detect_per_s']}/s)  latency p50 {fmt(d['lat_p50'])}"
          f"  p99 {fmt(d['lat_p99'])}  max {fmt(d['lat_max'])}  met {fmt(d['met_rate'], False)}")
    print(f"            during events: p50 {fmt(d['event_lat_p50'])}  p99 {fmt(d['event_lat_p99'])}"
          f"   status {d['status']}")
    print(f"  classify  {c['done']} done  latency p50 {fmt(c['lat_p50'])}  p99 {fmt(c['lat_p99'])}"
          f"  page faults {c['faults']} (avg {c['fault_ms_avg']:.0f} ms)  status {c['status']}")
    print(f"  view age  p50 {fmt(s['view_age_p50'])}  p99 {fmt(s['view_age_p99'])}"
          f"   cameras with an event: p50 {fmt(s['event_view_age_p50'])}  p99 {fmt(s['event_view_age_p99'])}")
    tta = a["time_to_alert_avg"]
    print(f"  alerts    {a['total']} total, {a['during_event']} during events, {a['no_event']} with no event;"
          f" {a['cameras_alerted']} cameras alerted, avg time to first alert "
          f"{'-' if tta is None else f'{tta:.2f} s'}")


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print_summary(summarize(d))

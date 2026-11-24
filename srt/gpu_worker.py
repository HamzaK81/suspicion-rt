"""GPU worker: the only process that touches CUDA.

It executes jobs from the submission ring in order and posts results to the
completion ring. It makes no scheduling decisions itself: the scheduler
decides what runs next and keeps at most a couple of jobs in flight, so the
GPU never idles but the queue never grows.
"""
import time

import numpy as np
import torch

from . import osctl
from .framebus import FrameBus
from .ipc import MsgRing
from .models import CrimeClassifier, Detector
from .pager import GpuPager
from .proctable import ProcTable


def _vram():
    if not torch.cuda.is_available():
        return {}
    free, total = torch.cuda.mem_get_info()
    return {"allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 1),
            "reserved_mb": round(torch.cuda.memory_reserved() / 2**20, 1),
            "device_used_mb": round((total - free) / 2**20, 1),
            "device_total_mb": round(total / 2**20, 1)}


def main(ctx, slot):
    t_boot = time.monotonic()
    cfg, names = ctx["cfg"], ctx["names"]
    osctl.set_process_name("srt-gpu")
    osctl.apply_cpu_policy(cfg["os"].get("gpu"))
    fc = cfg["frame"]
    buses = [FrameBus.attach(n, fc["ring_slots"], fc["height"], fc["width"]) for n in names["bus"]]
    jobs = MsgRing.attach(names["jobs"], *ctx["ring_shape"])
    results = MsgRing.attach(names["results"], *ctx["ring_shape"])
    table = ProcTable.attach(names["procs"], len(ctx["procs"]))

    dev = cfg["gpu"]["device"]
    if dev == "auto":
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    policy = "resident" if cfg["policy"] == "naive" else cfg["gpu"]["pager"]
    pager = GpuPager(dev, cfg["gpu"]["vram_budget_mb"], policy,
                     cfg["gpu"]["pin_host_memory"], cfg["gpu"]["idle_evict_s"])

    detector = Detector(cfg["models"]["detector"], dev)
    # Warm up every batch size the scheduler can send: the first batch of a new size
    # loads extra CUDA kernels, which otherwise shows up as a ~1.5 s stall mid-run.
    blank = np.zeros((fc["height"], fc["width"], 3), np.uint8)
    for b in range(1, cfg["scheduler"]["max_batch"] + 1):
        detector([blank] * b)
    pager.register_wired("detector", detector.size_bytes())
    classifier = CrimeClassifier(cfg["models"]["classifier"], dev)
    pager.register("classifier", classifier.module)
    if pager.policy != "resident":
        # One warm-up pass so CUDA kernels are compiled, then page the model out.
        pager.acquire("classifier")
        classifier([np.zeros((fc["height"], fc["width"], 3), np.uint8)] * cfg["models"]["classifier"]["frames"])
        pager.evict("classifier")
    else:
        classifier([np.zeros((fc["height"], fc["width"], 3), np.uint8)] * cfg["models"]["classifier"]["frames"])
    for e in pager.models.values():                       # warm-up does not count
        e.faults = e.hits = e.evictions = 0
        e.load_ms_total = 0.0

    jobs.reset_consumer()          # jobs queued for a previous incarnation are stale
    table.mark_running(slot)
    sizes = ", ".join(f"{m['name']} {m['size_mb']} MB" for m in pager.stats()["models"])
    print(f"[gpu] ready on {dev} in {time.monotonic() - t_boot:.1f}s ({sizes}; pager={pager.policy})",
          flush=True)
    results.put_wait({"type": "hello", "device": dev, "pager": pager.stats(), "vram": _vram()})
    last_stats = 0.0

    while True:
        table.beat(slot)
        now = time.monotonic()
        if now - last_stats > 0.5:
            last_stats = now
            pager.tick()
            results.put({"type": "stats", "device": dev, "pager": pager.stats(), "vram": _vram()})
        job = jobs.get()
        if job is None:
            time.sleep(0.0005)
            continue

        kind = job["type"]
        t_start = time.monotonic()
        if kind == "detect":
            frames, keep, lost = [], [], []
            for cam, seq in job["items"]:
                r = buses[cam].read(seq)
                if r is None:
                    lost.append((cam, seq))
                else:
                    frames.append(r[0])
                    keep.append((cam, seq))
            fault_ms = pager.acquire("detector")
            boxes = detector(frames) if frames else []
            msg = {"type": "detect", "job": job["id"], "lost": lost,
                   "items": [(c, s, b) for (c, s), b in zip(keep, boxes)]}
        elif kind == "classify":
            bus = buses[job["cam"]]
            frames = [r[0] for r in (bus.read(s) for s in job["seqs"]) if r is not None]
            n_need = cfg["models"]["classifier"]["frames"]
            if len(frames) < n_need // 2:
                msg = {"type": "classify", "job": job["id"], "cam": job["cam"], "lost": True}
                fault_ms = 0.0
            else:
                while len(frames) < n_need:
                    frames.insert(0, frames[0])
                fault_ms = pager.acquire("classifier")
                probs = classifier(frames)
                msg = {"type": "classify", "job": job["id"], "cam": job["cam"], "lost": False,
                       "probs": probs}
        elif kind == "prefetch":
            fault_ms = pager.prefetch(job["model"])
            msg = {"type": "prefetched", "job": job["id"], "model": job["model"]}
        elif kind == "pager_policy":
            pager.set_policy(job["policy"])
            fault_ms = 0.0
            msg = {"type": "ack", "job": job["id"]}
        else:
            continue
        msg.update(t_start=t_start, t_end=time.monotonic(), fault_ms=fault_ms)
        results.put_wait(msg)

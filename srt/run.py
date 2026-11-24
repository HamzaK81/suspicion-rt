"""Supervisor and entry point:  python -m srt.run --config configs/demo.yaml

The supervisor is deliberately small. It creates every shared-memory segment,
starts one process per camera plus the GPU worker, scheduler and dashboard,
then watches the process table. A process that exits is restarted; a process
whose heartbeat goes stale is SIGKILLed and restarted (hung, not dead). A
process that keeps crashing is backed off, like systemd's start limit. On exit
the supervisor stops its children and unlinks the segments in /dev/shm.
"""
import argparse
import glob
import importlib
import json
import multiprocessing as mp
import os
import signal
import sys
import time

from . import config as cfgmod
from . import osctl
from .framebus import H_TRIGGER, H_TRIGGER_ARG, FrameBus
from .ipc import MsgRing, SeqlockBlob
from .proctable import DEAD, RUNNING, STARTING, ProcTable

RING_SHAPE = (32, 64 * 1024)       # 32 slots of 64 KB (jobs, results)
CONTROL_SHAPE = (16, 4096)
SNAPSHOT_BYTES = 1 << 20


def _child(entry, ctx, slot, kwargs):
    signal.signal(signal.SIGINT, signal.SIG_IGN)      # only the supervisor handles Ctrl+C
    osctl.die_with_parent()
    mod, fn = entry.split(":")
    getattr(importlib.import_module(mod), fn)(ctx, slot, **kwargs)


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def cleanup_stale_segments():
    """Remove /dev/shm segments left behind by a supervisor that was killed."""
    for path in glob.glob("/dev/shm/srt*_*"):
        pid = os.path.basename(path)[3:].split("_", 1)[0]
        if pid.isdigit() and not _pid_alive(int(pid)):
            try:
                os.unlink(path)
            except OSError:
                pass


class Spec:
    def __init__(self, name, role, entry, slot, kwargs=None):
        self.name, self.role, self.entry, self.slot = name, role, entry, slot
        self.kwargs = kwargs or {}
        self.proc = None
        self.started = 0.0
        self.recent_restarts = []
        self.hold_until = 0.0


def parse_args(argv):
    ap = argparse.ArgumentParser(description="suspicion-rt supervisor")
    ap.add_argument("--config", default="configs/demo.yaml")
    ap.add_argument("--policy", choices=["naive", "content"])
    ap.add_argument("--cameras", type=int, help="number of cameras (cycles through the configured ones)")
    ap.add_argument("--duration", type=float, help="stop after this many seconds")
    ap.add_argument("--surge-at", type=float, action="append", default=[],
                    help="trigger event clips on every camera at this time (s); repeatable")
    ap.add_argument("--no-dashboard", action="store_true")
    ap.add_argument("--port", type=int)
    ap.add_argument("--run-name")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. --set gpu.vram_budget_mb=800")
    return ap.parse_args(argv)


def _apply_set(cfg, items):
    for item in items:
        key, val = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        try:
            val = json.loads(val)
        except ValueError:
            pass
        node[parts[-1]] = val


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    cfg = cfgmod.load(args.config)
    _apply_set(cfg, args.set)
    if args.policy:
        cfg["policy"] = args.policy
    if args.port:
        cfg["dashboard"]["port"] = args.port
    if args.no_dashboard:
        cfg["dashboard"]["enabled"] = False
    base = cfg["cameras"]
    if not base:
        sys.exit("config has no cameras")
    if args.cameras:
        cfg["cameras"] = [dict(base[i % len(base)], name=f"cam{i}") for i in range(args.cameras)]
    ncam = len(cfg["cameras"])

    run_name = args.run_name or f"{cfg['run_name']}-{cfg['policy']}-{ncam}cam"
    run_dir = os.path.join(cfgmod.resolve(cfg["metrics"]["out_dir"]),
                           f"{time.strftime('%Y%m%d-%H%M%S')}-{run_name}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({"args": vars(args), "cfg": cfg}, f, indent=2)

    # ---- shared memory ----
    cleanup_stale_segments()
    prefix = f"srt{os.getpid()}"
    fc = cfg["frame"]
    names = {"bus": [f"{prefix}_bus{i}" for i in range(ncam)], "jobs": f"{prefix}_jobs",
             "results": f"{prefix}_results", "control": f"{prefix}_control",
             "snapshot": f"{prefix}_snapshot", "procs": f"{prefix}_procs"}
    buses = [FrameBus.create(n, fc["ring_slots"], fc["height"], fc["width"]) for n in names["bus"]]
    MsgRing.create(names["jobs"], *RING_SHAPE)
    MsgRing.create(names["results"], *RING_SHAPE)
    MsgRing.create(names["control"], *CONTROL_SHAPE)
    SeqlockBlob.create(names["snapshot"], SNAPSHOT_BYTES)

    specs = [Spec(f"cam{i}", "camera", "srt.camera:main", i, {"cam_index": i}) for i in range(ncam)]
    specs.append(Spec("gpu", "gpu", "srt.gpu_worker:main", len(specs)))
    specs.append(Spec("scheduler", "scheduler", "srt.scheduler:main", len(specs)))
    if cfg["dashboard"]["enabled"]:
        specs.append(Spec("dashboard", "dashboard", "srt.dashboard:main", len(specs)))
    table = ProcTable.create(names["procs"], len(specs))
    ctx = {"cfg": cfg, "names": names, "run_dir": run_dir, "repo": cfgmod.REPO_ROOT,
           "procs": [{"name": s.name, "role": s.role} for s in specs],
           "ring_shape": RING_SHAPE, "control_shape": CONTROL_SHAPE, "snapshot_bytes": SNAPSHOT_BYTES}

    for k, v in {"YOLO_VERBOSE": "False", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                 "TRANSFORMERS_VERBOSITY": "error", "TOKENIZERS_PARALLELISM": "false"}.items():
        os.environ.setdefault(k, v)     # inherited by every child
    mpctx = mp.get_context("spawn")     # CUDA cannot survive fork(); every child starts clean
    sup = cfg["supervisor"]
    log = open(os.path.join(run_dir, "supervisor_log.csv"), "a")
    if log.tell() == 0:
        log.write("t,proc,event,detail\n")

    def event(spec, what, detail=""):
        log.write(f"{time.monotonic():.3f},{spec.name},{what},{detail}\n")
        log.flush()
        print(f"[supervisor] {spec.name}: {what} {detail}", flush=True)

    def start(spec):
        table.i[spec.slot, 3] = STARTING
        table.f[spec.slot, 1] = 0.0
        spec.proc = mpctx.Process(target=_child, args=(spec.entry, ctx, spec.slot, spec.kwargs),
                                  name=f"srt-{spec.name}", daemon=False)
        spec.proc.start()
        table.i[spec.slot, 0] = spec.proc.pid
        spec.started = time.monotonic()

    stop = {"flag": False}

    def on_signal(signum, frame):
        stop["flag"] = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    osctl.set_process_name("srt-supervisor")
    for spec in specs:
        start(spec)
        event(spec, "started", f"pid={spec.proc.pid}")
    if cfg["dashboard"]["enabled"]:
        print(f"[supervisor] dashboard: http://localhost:{cfg['dashboard']['port']}", flush=True)
    print(f"[supervisor] metrics: {run_dir}", flush=True)

    # The experiment clock (--duration, --surge-at) starts once the GPU worker has
    # loaded its models, so start-up time never eats into a measured run.
    launched, t0 = time.monotonic(), None
    gpu_slot = next(s.slot for s in specs if s.role == "gpu")
    surges = sorted(args.surge_at)
    try:
        while not stop["flag"]:
            time.sleep(sup["check_period_s"])
            now = time.monotonic()
            if t0 is None:
                if table.state(gpu_slot) != RUNNING:
                    continue
                t0 = now
                print(f"[supervisor] GPU worker ready {now - launched:.1f}s after launch; clock starts",
                      flush=True)
            elapsed = now - t0
            while surges and elapsed >= surges[0]:
                surges.pop(0)
                for bus in buses:
                    bus.hu[H_TRIGGER_ARG] = 0
                    bus.hu[H_TRIGGER] = int(bus.hu[H_TRIGGER]) + 1
                print(f"[supervisor] surge: event clips triggered on {ncam} cameras at t={elapsed:.1f}s",
                      flush=True)
            if args.duration and elapsed >= args.duration:
                break
            for spec in specs:
                if now < spec.hold_until:
                    continue
                p = spec.proc
                reason = None
                if p is None or not p.is_alive():
                    reason = f"exited (code {p.exitcode if p else '?'})"
                elif table.state(spec.slot) == RUNNING and now - table.heartbeat(spec.slot) > sup["heartbeat_timeout_s"]:
                    reason = f"hung (no heartbeat for {now - table.heartbeat(spec.slot):.1f}s)"
                    p.kill()
                    p.join(2)
                if reason is None:
                    continue
                table.i[spec.slot, 3] = DEAD
                event(spec, "failed", reason)
                spec.recent_restarts = [t for t in spec.recent_restarts if now - t < sup["backoff_window_s"]]
                if len(spec.recent_restarts) >= sup["backoff_after"]:
                    spec.hold_until = now + sup["backoff_s"]
                    spec.recent_restarts = []
                    event(spec, "backoff", f"{sup['backoff_s']}s")
                    spec.proc = None
                    continue
                spec.recent_restarts.append(now)
                table.i[spec.slot, 2] += 1
                start(spec)
                event(spec, "restarted", f"pid={spec.proc.pid}")
    finally:
        print("[supervisor] stopping", flush=True)
        for spec in specs:
            if spec.proc is not None and spec.proc.is_alive():
                spec.proc.terminate()
        deadline = time.monotonic() + 5
        for spec in specs:
            if spec.proc is not None:
                spec.proc.join(max(0.1, deadline - time.monotonic()))
                if spec.proc.is_alive():
                    spec.proc.kill()
                    spec.proc.join(1)
        for n in names["bus"] + [names[k] for k in ("jobs", "results", "control", "snapshot", "procs")]:
            try:
                os.unlink(f"/dev/shm/{n}")
            except OSError:
                pass
        log.close()
        print(f"[supervisor] done. metrics in {run_dir}", flush=True)


if __name__ == "__main__":
    main()

"""Dashboard process: a small web server that reads shared memory and never blocks the pipeline.

It reads camera frames straight from the frame buses and the runtime state
from the scheduler's seqlock snapshot. Its only writes are a control ring to
the scheduler (policy switch), the trigger counters in the bus headers (start
an event clip) and kill(2) for fault injection.
"""
import csv
import json
import os
import signal
import threading
import time

import cv2
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response, StreamingResponse

from . import config as cfgmod
from . import osctl
from .framebus import H_EVENT_START, H_SOURCE, H_TRIGGER, H_TRIGGER_ARG, FrameBus
from .ipc import MsgRing, SeqlockBlob
from .proctable import ProcTable

LEVEL_COLORS = {"cold": (150, 150, 150), "warm": (0, 170, 255), "hot": (40, 40, 235)}
CLASS_COLORS = {0: (90, 220, 90), 34: (40, 40, 255), 43: (40, 40, 255), 76: (40, 40, 255)}
NAMES = {0: "person", 2: "car", 3: "motorbike", 5: "bus", 7: "truck", 24: "backpack",
         26: "handbag", 34: "bat", 43: "knife", 76: "scissors"}
STATIC = os.path.join(os.path.dirname(__file__), "static")


def event_clips(cfg):
    """Each camera's crime clips, with the crime's annotated start and end (seconds into
    the clip) from a clips.csv next to the clips or one level up, when there is one."""
    rows, seen = {}, set()
    out = []
    for cam in cfg["cameras"]:
        clips = []
        for p in cam.get("events", []):
            path = cfgmod.resolve(p)
            for d in (os.path.dirname(path), os.path.dirname(os.path.dirname(path))):
                f = os.path.join(d, "clips.csv")
                if f not in seen and os.path.exists(f):
                    seen.add(f)
                    with open(f, newline="") as fh:
                        rows.update({r["file"]: r for r in csv.DictReader(fh)})
            name = os.path.basename(path)
            r = rows.get(name, {})
            num = lambda k: float(r[k]) if r.get(k) else None
            clips.append({"file": name, "crime": r.get("category") or name.split("_")[0].capitalize(),
                          "start": num("event_start_s"), "end": num("event_end_s")})
        out.append(clips)
    return out


def build_app(ctx, slot):
    cfg, names = ctx["cfg"], ctx["names"]
    fc = cfg["frame"]
    buses = [FrameBus.attach(n, fc["ring_slots"], fc["height"], fc["width"]) for n in names["bus"]]
    snapshot = SeqlockBlob.attach(names["snapshot"], ctx["snapshot_bytes"])
    control = MsgRing.attach(names["control"], *ctx["control_shape"])
    table = ProcTable.attach(names["procs"], len(ctx["procs"]))
    ctl_lock = threading.Lock()     # FastAPI handlers run on several threads; the ring is single-producer
    state = {"raw": b"{}", "obj": {}}

    def poll_state():
        while True:
            table.beat(slot)
            raw = snapshot.read()
            if raw:
                state["raw"] = raw
                try:
                    state["obj"] = json.loads(raw)
                except ValueError:
                    pass
            time.sleep(0.1)

    threading.Thread(target=poll_state, daemon=True).start()
    app = FastAPI()
    fps = cfg["dashboard"]["mjpeg_fps"]

    def overlay(img, i):
        cams = state["obj"].get("cams") or []
        if i >= len(cams):
            return img
        c = cams[i]
        for x1, y1, x2, y2, cls, conf, tid in c.get("boxes", []):
            col = CLASS_COLORS.get(cls, (255, 170, 60))
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
            tag = NAMES.get(cls, str(cls)) + (f" #{tid}" if tid >= 0 else "")
            cv2.putText(img, tag, (int(x1) + 3, max(12, int(y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, col, 1, cv2.LINE_AA)
        col = LEVEL_COLORS.get(c.get("level"), (150, 150, 150))
        cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), col, 6 if c.get("level") == "hot" else 3)
        if c.get("alert"):
            cv2.rectangle(img, (0, img.shape[0] - 34), (img.shape[1], img.shape[0]), (30, 30, 200), -1)
            cv2.putText(img, f"ALERT: {c.get('label')} ({c.get('p_crime', 0):.0%})", (10, img.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        return img

    def mjpeg(i):
        bus = buses[i]
        last = -1
        while True:
            seq = bus.latest()
            if seq != last:
                r = bus.read(seq)
                if r is not None:
                    last = seq
                    ok, jpg = cv2.imencode(".jpg", overlay(r[0], i), [cv2.IMWRITE_JPEG_QUALITY, 70])
                    if ok:
                        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
            time.sleep(1.0 / fps)

    @app.get("/")
    def index():
        return FileResponse(os.path.join(STATIC, "index.html"))

    @app.get("/api/state")
    def get_state():
        return Response(state["raw"], media_type="application/json")

    clips = event_clips(cfg)

    @app.get("/api/config")
    def get_config():
        return {"cameras": [c.get("name", f"cam{i}") for i, c in enumerate(cfg["cameras"])],
                "events": [len(c.get("events", [])) for c in cfg["cameras"]],
                "clips": clips, "gate": cfg["gate"], "threat": cfg["threat"],
                "procs": ctx["procs"], "frame": fc, "run_dir": ctx["run_dir"]}

    @app.get("/api/clip/{i}")
    def clip_progress(i: int):
        """Which crime clip camera i is playing (0 = normal footage) and how far in it is."""
        if not 0 <= i < len(buses):
            raise HTTPException(404)
        k = int(buses[i].hu[H_SOURCE])
        return {"playing": k, "elapsed": round(time.monotonic() - float(buses[i].hf[H_EVENT_START]), 2) if k else None}

    @app.get("/frame/{i}.jpg")
    def frame(i: int):
        # The page polls this instead of holding MJPEG streams open: browsers allow
        # only 6 connections per host, and 6 endless streams would starve /api/state.
        if not 0 <= i < len(buses):
            raise HTTPException(404)
        r = buses[i].read(buses[i].latest())
        if r is None:
            raise HTTPException(503, "no frame yet")
        ok, jpg = cv2.imencode(".jpg", overlay(r[0], i), [cv2.IMWRITE_JPEG_QUALITY, 70])
        return Response(jpg.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/video/{i}")
    def video(i: int):
        """MJPEG stream of one camera, for opening a single camera in its own tab."""
        if not 0 <= i < len(buses):
            raise HTTPException(404)
        return StreamingResponse(mjpeg(i), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.post("/api/policy/{name}")
    def set_policy(name: str):
        if name not in ("naive", "content"):
            raise HTTPException(400, "policy must be naive or content")
        with ctl_lock:
            control.put({"type": "policy", "policy": name})
        return {"ok": True}

    def trigger(i, which=0):
        bus = buses[i]
        bus.hu[H_TRIGGER_ARG] = which
        bus.hu[H_TRIGGER] = int(bus.hu[H_TRIGGER]) + 1

    @app.post("/api/trigger/{i}")
    def trigger_one(i: int, clip: int = 0):
        """Play a crime clip on camera i: `clip` is 1-based, 0 rotates through its clips."""
        if not 0 <= i < len(buses):
            raise HTTPException(404)
        trigger(i, clip)
        return {"ok": True}

    @app.post("/api/surge")
    def surge():
        for i in range(len(buses)):
            trigger(i)
        return {"ok": True, "cameras": len(buses)}

    @app.post("/api/kill/{name}")
    def kill(name: str):
        for i, p in enumerate(ctx["procs"]):
            if p["name"] == name and p["role"] != "dashboard":
                pid = table.pid(i)
                if pid:
                    os.kill(pid, signal.SIGKILL)
                    return {"ok": True, "pid": pid}
        raise HTTPException(404, f"no killable process named {name}")

    return app


def main(ctx, slot):
    cfg = ctx["cfg"]
    osctl.set_process_name("srt-dash")
    osctl.apply_cpu_policy(cfg["os"].get("dashboard"))
    app = build_app(ctx, slot)
    ProcTable.attach(ctx["names"]["procs"], len(ctx["procs"])).mark_running(slot)
    d = cfg["dashboard"]
    uvicorn.run(app, host=d["host"], port=d["port"], log_level="warning")

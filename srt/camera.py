"""Camera process: plays a video source in real time into its frame bus.

A real camera does not wait for its consumers, so neither does this: frames
are paced to the source's frame rate and skipped if decoding falls behind.
Each frame is letterboxed to the bus size and gets a motion score (stage 0 of
the cascade: a cheap CPU frame-difference gate).

Event clips: when the trigger counter in the bus header changes, the camera
switches to one of its event clips, plays it once, then returns to normal
footage. The header records what is playing, which is the ground truth the
scheduler logs next to every result.
"""
import os
import time

import cv2
import numpy as np

from . import config as cfgmod
from . import osctl
from .framebus import (H_DROPPED, H_EVENT_START, H_FPS, H_NO_SIGNAL, H_RECONNECTS,
                       H_SOURCE, H_TRIGGER, H_TRIGGER_ARG, FrameBus)
from .proctable import ProcTable


class Source:
    def __init__(self):
        self.cap, self.path, self.fps = None, None, 25.0

    def open(self, path):
        if self.cap is not None:
            self.cap.release()
        self.path, self.cap = path, None
        if os.path.exists(path):
            cap = cv2.VideoCapture(path)
            if cap.isOpened():
                self.cap = cap
        fps = self.cap.get(cv2.CAP_PROP_FPS) if self.cap is not None else 0
        self.fps = fps if 5 <= fps <= 60 else 25.0
        return self.cap is not None

    def read(self):
        if self.cap is None:
            return False, None
        return self.cap.read()

    def skip(self):
        if self.cap is not None:
            self.cap.grab()

    def rewind(self):
        if self.cap is not None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)


class Letterbox:
    def __init__(self, width, height):
        self.canvas = np.zeros((height, width, 3), np.uint8)
        self.layout = None

    def __call__(self, frame):
        H, W = self.canvas.shape[:2]
        h, w = frame.shape[:2]
        s = min(W / w, H / h)
        nw, nh = max(1, int(w * s)), max(1, int(h * s))
        x0, y0 = (W - nw) // 2, (H - nh) // 2
        if self.layout != (nw, nh):
            self.canvas[:] = 0
            self.layout = (nw, nh)
        self.canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        return self.canvas


def _small_gray(canvas):
    small = cv2.resize(canvas, (160, 90), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)


def motion_score(canvas, prev):
    """Consecutive-frame difference (kept for reference; see MotionGate)."""
    small = _small_gray(canvas)
    score = 0.0 if prev is None else float((cv2.absdiff(small, prev) > 18).mean())
    return score, small


class MotionGate:
    """Stage-0 motion score: fraction of pixels that changed versus the frame
    `lag_s` seconds ago, with the peak held (decaying) for about `hold_s`.

    Comparing consecutive frames fails on real CCTV: footage recorded at a low
    frame rate and re-encoded at 25-30 fps repeats each frame several times, so
    most consecutive differences are exactly zero even during a fight (measured
    on the UCF-Crime clips: median 0.0000). The lag spans the duplicates, and
    the peak-hold keeps a burst visible to a scheduler that only samples it
    every 100 ms or so."""

    def __init__(self, fps, lag_s=0.2, hold_s=0.5):
        self.lag = max(1, int(round(fps * lag_s)))
        self.decay = 0.5 ** (1.0 / max(1.0, fps * hold_s))
        self.hist = []
        self.value = 0.0

    def reset(self, fps=None):
        if fps:
            self.__init__(fps)
        self.hist, self.value = [], 0.0

    def update(self, canvas):
        small = _small_gray(canvas)
        self.hist.append(small)
        if len(self.hist) > self.lag + 1:
            self.hist.pop(0)
        raw = float((cv2.absdiff(small, self.hist[0]) > 18).mean()) if len(self.hist) > self.lag else 0.0
        self.value = max(raw, self.value * self.decay)
        return self.value


def no_signal(canvas):
    canvas[:] = 20
    cv2.putText(canvas, "NO SIGNAL - reconnecting", (40, canvas.shape[0] // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 220), 2, cv2.LINE_AA)
    return canvas


def main(ctx, slot, cam_index):
    cfg = ctx["cfg"]
    osctl.set_process_name(f"srt-cam{cam_index}")
    osctl.apply_cpu_policy(cfg["os"].get("camera"))
    fc = cfg["frame"]
    cam = cfg["cameras"][cam_index]
    bus = FrameBus.attach(ctx["names"]["bus"][cam_index], fc["ring_slots"], fc["height"], fc["width"])
    table = ProcTable.attach(ctx["names"]["procs"], len(ctx["procs"]))
    table.mark_running(slot)

    normal = cfgmod.resolve(cam["normal"])
    events = [cfgmod.resolve(p) for p in cam.get("events", [])]
    box = Letterbox(fc["width"], fc["height"])
    src = Source()
    src.open(normal)
    bus.hf[H_FPS] = src.fps
    playing, rotation = 0, 0
    bus.hu[H_SOURCE] = 0
    trigger_seen = int(bus.hu[H_TRIGGER])
    gate = MotionGate(src.fps)
    fails = 0
    next_t = time.monotonic()
    last_reconnect = 0.0

    while True:
        # ---- event trigger from the dashboard / supervisor ----
        tok = int(bus.hu[H_TRIGGER])
        if tok != trigger_seen:
            trigger_seen = tok
            if events:
                arg = int(bus.hu[H_TRIGGER_ARG])
                k = arg if 1 <= arg <= len(events) else rotation % len(events) + 1
                rotation += 1
                if src.open(events[k - 1]):
                    playing = k
                    bus.hu[H_SOURCE] = k
                    bus.hf[H_EVENT_START] = time.monotonic()
                    bus.hf[H_FPS] = src.fps
                    gate.reset(src.fps)
                else:
                    src.open(normal)

        ok, frame = src.read()
        if not ok:
            if playing:                       # event clip finished: back to normal footage
                playing = 0
                bus.hu[H_SOURCE] = 0
                src.open(normal)
                bus.hf[H_FPS] = src.fps
                gate.reset(src.fps)
                continue
            if src.cap is not None and fails < 2:
                fails += 1
                src.rewind()                  # loop the normal footage
                continue
            # Source unusable: behave like a dropped stream and keep retrying.
            bus.hu[H_NO_SIGNAL] = 1
            now = time.monotonic()
            if now - last_reconnect > 2.0:
                last_reconnect = now
                bus.hu[H_RECONNECTS] = int(bus.hu[H_RECONNECTS]) + 1
                if src.open(normal):
                    fails = 0
                    bus.hu[H_NO_SIGNAL] = 0
                    continue
            bus.write(no_signal(box.canvas), time.monotonic(), 0.0)
            box.layout = None
            table.beat(slot)
            time.sleep(0.5)
            next_t = time.monotonic()
            continue
        fails = 0
        bus.hu[H_NO_SIGNAL] = 0

        # ---- real-time pacing: never wait for consumers, skip frames if behind ----
        period = 1.0 / src.fps
        next_t += period
        now = time.monotonic()
        if next_t > now:
            time.sleep(next_t - now)
        else:
            behind = now - next_t
            if behind > 1.0:
                next_t = now
            else:
                while behind > period:
                    src.skip()
                    next_t += period
                    behind -= period
                    bus.hu[H_DROPPED] = int(bus.hu[H_DROPPED]) + 1

        canvas = box(frame)
        motion = gate.update(canvas)
        bus.write(canvas, time.monotonic(), motion)
        table.beat(slot)

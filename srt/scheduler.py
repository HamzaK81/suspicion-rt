"""Scheduler: decides which camera's work runs on the GPU next.

The GPU is the contended resource, and this process is its dispatcher.

Content-aware policy ("content")
  * Every camera has a level, cold / warm / hot, set from a threat score that
    the models themselves produce (people moving fast, people very close
    together, a weapon-class object, the classifier's crime probability).
    Threat rises instantly and decays with a half-life, with hysteresis
    between levels, much like priority boosting and decay in an MLFQ.
  * The level sets how often a camera is analysed and how tight its deadline
    is. Requests are served earliest-deadline-first, so hot cameras win
    without starving cold ones (a cold request's deadline eventually becomes
    the earliest). Detection requests from different cameras are batched.
  * Stage-0 gate: a cold camera with no motion is not sent to the detector at
    all, apart from a heartbeat detection every few seconds.
  * Late binding: a request names a camera, not a frame; the newest frame is
    picked at dispatch time, so queueing never makes a result stale.
  * The classifier only runs on warm/hot cameras. When a camera leaves cold,
    the classifier is prefetched into VRAM while its clip fills with frames.
  * Load shedding: when the GPU is busy above a threshold, cold/warm cameras
    are analysed less often; hot cameras keep their full rate.

Naive baseline ("naive")
  Every camera is analysed at the same fixed rate with every model, requests
  are bound to a frame when created and served first-in first-out, all models
  stay resident. This is what a straightforward pipeline does.

Both policies share the same batching, models, IPC and GPU worker, so any
difference in the measurements comes from the scheduling decisions.
"""
import collections
import csv
import json
import os
import time

import numpy as np

from . import osctl
from .framebus import (H_DROPPED, H_EVENT_START, H_FPS, H_MOTION, H_NO_SIGNAL, H_SOURCE,
                       FrameBus)
from .ipc import MsgRing, SeqlockBlob
from .labels import PERSON, WEAPONS, crime_score
from .proctable import RUNNING, STATE_NAMES, ProcTable
from .tracker import IoUTracker

LEVEL_RANK = {"cold": 0, "warm": 1, "hot": 2}
REQ_FIELDS = ["kind", "cam", "seq", "level", "policy", "event", "cap", "created", "dispatch",
              "start", "end", "recv", "latency", "deadline", "met", "status", "fault_ms",
              "batch", "threat"]
AGE_FIELDS = ["t", "cam", "level", "policy", "event", "age"]
ALERT_FIELDS = ["t", "wall", "cam", "label", "p_crime", "policy", "event", "since_event"]


def _pct(sorted_vals, q):
    if not sorted_vals:
        return None
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))]


def _r(x, n=4):
    return None if x is None else round(float(x), n)


class Cam:
    def __init__(self, idx, name):
        self.idx, self.name = idx, name
        self.level = "cold"
        self.det_threat = self.cls_threat = self.threat = 0.0
        self.t_decay = time.monotonic()
        self.cls_p, self.cls_label = 0.0, "normal"
        self.signals = {}
        self.next_detect = self.next_classify = self.cls_ready_at = 0.0
        self.last_detect_req = 0.0
        self.last_result_cap = None
        self.tracker = IoUTracker()
        self.boxes = []
        self.last_alert = -1e9
        self.alert_until = 0.0
        self.alert_streak = 0
        self.streak_t = -1e9                  # when the last score counted towards the streak
        self.recent = collections.deque()     # (t, kind, latency, met)

    def decay(self, now, half_life):
        k = 0.5 ** ((now - self.t_decay) / half_life)
        self.t_decay = now
        self.det_threat *= k
        self.cls_threat *= k


class Scheduler:
    def __init__(self, ctx, slot):
        self.ctx, self.slot = ctx, slot
        cfg = self.cfg = ctx["cfg"]
        names, fc = ctx["names"], cfg["frame"]
        self.buses = [FrameBus.attach(n, fc["ring_slots"], fc["height"], fc["width"]) for n in names["bus"]]
        self.jobs = MsgRing.attach(names["jobs"], *ctx["ring_shape"])
        self.results = MsgRing.attach(names["results"], *ctx["ring_shape"])
        self.control = MsgRing.attach(names["control"], *ctx["control_shape"])
        self.snapshot = SeqlockBlob.attach(names["snapshot"], ctx["snapshot_bytes"]).make_writer()
        self.table = ProcTable.attach(names["procs"], len(ctx["procs"]))
        self.cams = [Cam(i, c.get("name", f"cam{i}")) for i, c in enumerate(cfg["cameras"])]
        self.gpu_slot = next(i for i, p in enumerate(ctx["procs"]) if p["role"] == "gpu")
        self.policy = cfg["policy"]
        self.levels, self.naive, self.th = cfg["levels"], cfg["naive"], cfg["threat"]
        self.sc, self.gate, self.ccfg = cfg["scheduler"], cfg["gate"], cfg["models"]["classifier"]

        self.pend_det, self.pend_cls = {}, {}      # content policy: one request per camera
        self.fifo = collections.deque()            # naive policy: requests in arrival order
        self.inflight = {}
        self.next_job = 1
        self.gpu_ready, self.gpu_info = False, {}
        self.busy = collections.deque()
        self.gpu_busy, self.shed = 0.0, 1.0
        self.last_shed = self.last_snap = self.last_flush = self.last_procs = self.last_prefetch = 0.0
        self.alerts = collections.deque(maxlen=50)
        self.log = collections.deque(maxlen=40)
        self.counts = collections.Counter()
        self.ages = collections.deque()            # (t, age, event) for the dashboard totals
        self.proc_cache = []

        run_dir = ctx["run_dir"]
        self.req_f, self.req_w = self._csv(os.path.join(run_dir, "requests.csv"), REQ_FIELDS)
        self.age_f, self.age_w = self._csv(os.path.join(run_dir, "view_age.csv"), AGE_FIELDS)
        self.alert_f, self.alert_w = self._csv(os.path.join(run_dir, "alerts.csv"), ALERT_FIELDS)
        self.ev_f, self.ev_w = self._csv(os.path.join(run_dir, "scheduler_log.csv"), ["t", "msg"])
        self.cls_f, self.cls_w = self._csv(os.path.join(run_dir, "classifications.csv"),
                                           ["t", "cam", "level", "policy", "event", "p_crime", "top", "peaks"])

    @staticmethod
    def _csv(path, header):
        f = open(path, "a", newline="")
        w = csv.writer(f)
        if f.tell() == 0:
            w.writerow(header)
        return f, w

    def note(self, now, msg):
        self.log.append({"t": time.strftime("%H:%M:%S"), "msg": msg})
        self.ev_w.writerow([_r(now), msg])

    # ------------------------------------------------------------------ main loop
    def run(self):
        osctl.set_process_name("srt-sched")
        osctl.apply_cpu_policy(self.cfg["os"].get("scheduler"))
        self.table.mark_running(self.slot)
        self.results.reset_consumer()
        self.note(time.monotonic(), f"scheduler started, policy={self.policy}")
        while True:
            now = time.monotonic()
            self.table.beat(self.slot)
            progressed = self.drain_results(now)
            if self.gpu_ready and self.table.state(self.gpu_slot) != RUNNING:
                # The worker died (or is being restarted): its queued jobs are gone.
                self.gpu_ready = False
                for job, _ in list(self.inflight.values()):
                    self.fail_job(job, "worker_down", now)
                self.inflight.clear()
                self.note(now, "GPU worker down; pausing dispatch until it is back")
            self.drain_control(now)
            self.check_timeouts(now)
            if self.gpu_ready:
                self.make_requests(now)
            progressed |= self.dispatch(now)
            if now - self.last_shed > 0.5:
                self.update_shed(now)
            if now - self.last_snap > 0.1:
                self.publish(now)
            if now - self.last_flush > 1.0:
                self.last_flush = now
                for f in (self.req_f, self.age_f, self.alert_f, self.ev_f, self.cls_f):
                    f.flush()
            if not progressed:
                time.sleep(0.001)

    # ------------------------------------------------------------------ results
    def drain_results(self, now):
        got = False
        while True:
            msg = self.results.get()
            if msg is None:
                return got
            got = True
            t = msg["type"]
            if t in ("hello", "stats"):
                self.gpu_info = {"device": msg["device"], "pager": msg["pager"], "vram": msg["vram"]}
                if t == "hello":
                    for job, _ in list(self.inflight.values()):
                        self.fail_job(job, "worker_restart", now)
                    self.inflight.clear()
                    self.note(now, f"GPU worker ready on {msg['device']}")
                # Ignore stale stats a dead worker left in the ring.
                self.gpu_ready = self.table.state(self.gpu_slot) == RUNNING
                continue
            if "t_start" in msg and t in ("detect", "classify", "prefetched"):
                self.busy.append((msg["t_start"], msg["t_end"]))
            entry = self.inflight.pop(msg.get("job"), None)
            if entry is None:
                continue
            job = entry[0]
            if t == "detect":
                self.on_detect(job, msg, now)
            elif t == "classify":
                self.on_classify(job, msg, now)
            elif t == "prefetched" and msg["fault_ms"] > 0:
                self.note(now, f"prefetched {msg['model']} into VRAM ({msg['fault_ms']:.0f} ms)")

    def on_detect(self, job, msg, now):
        by_key = {(r["cam"], r["seq"]): r for r in job["reqs"]}
        for cam_i, seq in msg["lost"]:
            r = by_key.pop((cam_i, seq), None)
            if r:
                self.finish(r, "lost", now, msg, job)
        for cam_i, seq, boxes in msg["items"]:
            r = by_key.pop((cam_i, seq), None)
            if r is None:
                continue
            self.update_detection(self.cams[cam_i], boxes, r)
            self.finish(r, "ok", now, msg, job)
            self.relevel(self.cams[cam_i], now)

    def update_detection(self, cam, boxes, r):
        cam.decay(time.monotonic(), self.th["half_life_s"])
        persons = boxes[boxes[:, 5] == PERSON] if len(boxes) else np.zeros((0, 6), np.float32)
        ids, tracks = cam.tracker.update(persons[:, :4], r["cap"])
        out, pi = [], 0
        for b in boxes:
            tid = -1
            if int(b[5]) == PERSON:
                tid = int(ids[pi])
                pi += 1
            out.append([round(float(b[0]), 1), round(float(b[1]), 1), round(float(b[2]), 1),
                        round(float(b[3]), 1), int(b[5]), round(float(b[4]), 2), tid])
        cam.boxes = out

        motion = float(self.buses[cam.idx].hf[H_MOTION])
        s_motion = min(motion / 0.04, 1.0)
        s_speed = max([min(tr.speed_bh() / 1.5, 1.0) for tr in tracks if tr.hits >= 2], default=0.0)
        s_close = 0.0
        if len(persons) >= 2:
            p = persons[:, :4]
            c = (p[:, :2] + p[:, 2:]) / 2
            h = np.maximum(p[:, 3] - p[:, 1], 1.0)
            d = np.linalg.norm(c[:, None] - c[None, :], axis=-1) / ((h[:, None] + h[None, :]) / 2)
            np.fill_diagonal(d, np.inf)
            s_close = float(np.clip((1.0 - d.min()) / 0.6, 0.0, 1.0))
        weapon = len(boxes) and bool(np.any(np.isin(boxes[:, 5], WEAPONS) & (boxes[:, 4] >= 0.4)))
        score = 0.15 * s_motion + 0.35 * s_speed + 0.35 * s_close + (0.8 if weapon else 0.0)
        cam.det_threat = max(cam.det_threat, min(score, 1.0))
        cam.signals = {"motion": round(s_motion, 2), "speed": round(s_speed, 2),
                       "close": round(s_close, 2), "weapon": bool(weapon), "people": int(len(persons))}

    def on_classify(self, job, msg, now):
        r = job["reqs"][0]
        cam = self.cams[r["cam"]]
        if msg["lost"]:
            self.finish(r, "lost", now, msg, job)
            return
        peak = msg["probs"]                  # best prompt probability per label
        p_crime, top = crime_score(peak)     # same scoring as scripts/calibrate.py
        floor = self.ccfg["crime_floor"]
        cam.decay(now, self.th["half_life_s"])
        cam.cls_threat = max(cam.cls_threat, max(0.0, (p_crime - floor) / (1 - floor)))
        cam.cls_p, cam.cls_label = p_crime, top if p_crime >= floor else "normal"
        self.finish(r, "ok", now, msg, job)
        bus = self.buses[cam.idx]
        self.cls_w.writerow([_r(now), cam.idx, cam.level, self.policy, int(int(bus.hu[H_SOURCE]) != 0),
                             _r(p_crime, 3), top, json.dumps({k: round(v, 4) for k, v in peak.items()})])
        # A real crime keeps scoring high; a false alarm is usually one spike. Alert only
        # after `alert_consecutive` classifications in a row reach the threshold, counting
        # only scores at least `alert_min_gap_s` apart: escalating a camera re-classifies it
        # ~0.1 s later on almost the same frames, and that is not a second look.
        if p_crime < self.th["alert"]:
            cam.alert_streak = 0
        elif now - cam.streak_t >= self.th.get("alert_min_gap_s", 0.0):
            cam.alert_streak, cam.streak_t = cam.alert_streak + 1, now
        if (cam.alert_streak >= self.th.get("alert_consecutive", 1)
                and now - cam.last_alert > self.th["alert_cooldown_s"]):
            cam.last_alert, cam.alert_until = now, now + 4.0
            bus = self.buses[cam.idx]
            event = int(bus.hu[H_SOURCE]) != 0
            since = now - float(bus.hf[H_EVENT_START]) if event else None
            a = {"wall": time.strftime("%H:%M:%S"), "cam": cam.name, "label": top,
                 "p": round(p_crime, 3), "event": event, "since_event": _r(since, 2),
                 "policy": self.policy}
            self.alerts.append(a)
            self.alert_w.writerow([_r(now), a["wall"], cam.name, top, a["p"], self.policy,
                                   int(event), a["since_event"]])
            self.note(now, f"ALERT {cam.name}: {top} ({p_crime:.0%})")
        self.relevel(cam, now)

    def relevel(self, cam, now):
        cam.threat = max(cam.det_threat, cam.cls_threat)
        th, h, cur = self.th, self.th["hysteresis"], cam.level
        if cam.threat >= th["hot"] or (cur == "hot" and cam.threat >= th["hot"] - h):
            new = "hot"
        elif cam.threat >= th["warm"] or (cur != "cold" and cam.threat >= th["warm"] - h):
            new = "warm"
        else:
            new = "cold"
        if new == cur:
            return
        cam.level = new
        self.note(now, f"{cam.name}: {cur} -> {new} (threat {cam.threat:.2f})")
        if self.policy == "content" and LEVEL_RANK[new] > LEVEL_RANK[cur]:
            cam.next_detect = min(cam.next_detect, now)          # priority boost takes effect now
            if cur == "cold":
                # Let the clip fill with fresh frames; page the classifier in meanwhile.
                cam.cls_ready_at = now + self.ccfg["clip_seconds"]
                cam.next_classify = cam.cls_ready_at
                self.maybe_prefetch(now)
            else:
                cam.next_classify = min(cam.next_classify, max(cam.cls_ready_at, now))

    def maybe_prefetch(self, now):
        if not self.sc["prefetch"] or now - self.last_prefetch < 1.0:
            return
        models = {m["name"]: m for m in self.gpu_info.get("pager", {}).get("models", [])}
        if models.get("classifier", {}).get("resident"):
            return
        self.last_prefetch = now
        self.send({"type": "prefetch", "reqs": [], "model": "classifier"}, now, force=True)

    # ------------------------------------------------------------------ requests
    def req(self, kind, cam, seq, cap, now, deadline_rel, event):
        return {"kind": kind, "cam": cam.idx, "seq": seq, "cap": cap, "created": now,
                "deadline_rel": deadline_rel,
                "deadline": (cap if cap is not None else now) + deadline_rel,
                "level": cam.level, "event": event, "policy": self.policy}

    def make_requests(self, now):
        for cam in self.cams:
            bus = self.buses[cam.idx]
            seq = bus.latest()
            if seq == 0:
                continue
            cam.decay(now, self.th["half_life_s"])
            # Stage 0 -> stage 1 escalation: strong motion alone wakes a camera to warm,
            # so the detector starts watching it at full rate. Behaviour cues (speed,
            # proximity) cannot be measured at the slow cold rate.
            wake = self.gate.get("motion_wake")
            if wake and float(bus.hf[H_MOTION]) >= wake:
                cam.det_threat = max(cam.det_threat, self.th["warm"] + 0.05)
            self.relevel(cam, now)
            event = int(bus.hu[H_SOURCE]) != 0
            if self.policy == "naive":
                self._naive_requests(cam, bus, seq, now, event)
            else:
                self._content_requests(cam, bus, seq, now, event)

    def _naive_requests(self, cam, bus, seq, now, event):
        n = self.naive
        cap = bus.capture_ts(seq) or now
        if now >= cam.next_detect:
            self.fifo.append(self.req("detect", cam, seq, cap, now, n["detect_deadline"], event))
            cam.next_detect = max(cam.next_detect + n["detect_period"], now)
        if now >= cam.next_classify:
            self.fifo.append(self.req("classify", cam, seq, cap, now, n["classify_deadline"], event))
            cam.next_classify = max(cam.next_classify + n["classify_period"], now)
        while len(self.fifo) > n["queue_cap"]:
            self.finish(self.fifo.popleft(), "overflow", now)

    def _content_requests(self, cam, bus, seq, now, event):
        L = self.levels[cam.level]
        if now >= cam.next_detect:
            period = L["detect_period"] * (1.0 if cam.level == "hot" else self.shed)
            gated = (self.gate["enabled"] and cam.level == "cold"
                     and float(bus.hf[H_MOTION]) < self.gate["motion_threshold"]
                     and now - cam.last_detect_req < L.get("idle_period", period))
            if gated:
                self.counts["gated"] += 1
                cam.next_detect = now + 0.1           # re-check the (cheap) motion gate soon
            else:
                if cam.idx in self.pend_det:
                    self.counts["coalesced"] += 1
                else:
                    self.pend_det[cam.idx] = self.req("detect", cam, seq, None, now,
                                                      L["detect_deadline"], event)
                cam.last_detect_req = now
                cam.next_detect = now + period
        cp = L.get("classify_period")
        if cp and now >= cam.next_classify and now >= cam.cls_ready_at:
            if cam.idx not in self.pend_cls:
                self.pend_cls[cam.idx] = self.req("classify", cam, seq, None, now,
                                                  L["classify_deadline"], event)
            cam.next_classify = now + cp * (1.0 if cam.level == "hot" else self.shed)

    # ------------------------------------------------------------------ dispatch
    def dispatch(self, now):
        if not self.gpu_ready:
            return False
        sent = False
        while len(self.inflight) < self.sc["max_inflight"]:
            job = self.pick_naive() if self.policy == "naive" else self.pick_content(now)
            if job is None:
                break
            self.send(job, now)
            sent = True
        return sent

    def clip_seqs(self, cam_i, seq):
        fps = float(self.buses[cam_i].hf[H_FPS]) or 25.0
        F = self.ccfg["frames"]
        step = max(1, round(fps * self.ccfg["clip_seconds"] / F))
        return [s for s in (seq - step * (F - 1 - k) for k in range(F)) if s > 0]

    def _bind(self, r, now):
        bus = self.buses[r["cam"]]
        seq = bus.latest()
        r["seq"], r["cap"] = seq, bus.capture_ts(seq) or now
        return seq > 0

    def pick_content(self, now):
        cands = [(r["deadline"], 0, k) for k, r in self.pend_det.items()]
        cands += [(r["deadline"], 1, k) for k, r in self.pend_cls.items()]
        if not cands:
            return None
        _, kind, k = min(cands)
        if kind == 0:
            chosen = sorted(self.pend_det.values(), key=lambda r: r["deadline"])[: self.sc["max_batch"]]
            reqs = []
            for r in chosen:
                del self.pend_det[r["cam"]]
                if self._bind(r, now):
                    reqs.append(r)
            return {"type": "detect", "reqs": reqs} if reqs else None
        r = self.pend_cls.pop(k)
        if not self._bind(r, now):
            return None
        return {"type": "classify", "reqs": [r], "seqs": self.clip_seqs(k, r["seq"])}

    def pick_naive(self):
        if not self.fifo:
            return None
        head = self.fifo.popleft()
        if head["kind"] == "classify":
            return {"type": "classify", "reqs": [head], "seqs": self.clip_seqs(head["cam"], head["seq"])}
        reqs = [head]
        while self.fifo and self.fifo[0]["kind"] == "detect" and len(reqs) < self.sc["max_batch"]:
            reqs.append(self.fifo.popleft())
        return {"type": "detect", "reqs": reqs}

    def send(self, job, now, force=False):
        jid = self.next_job
        self.next_job += 1
        job["id"] = jid
        for r in job["reqs"]:
            r["dispatch"] = now
        t = job["type"]
        if t == "detect":
            msg = {"type": t, "id": jid, "items": [(r["cam"], r["seq"]) for r in job["reqs"]]}
        elif t == "classify":
            msg = {"type": t, "id": jid, "cam": job["reqs"][0]["cam"], "seqs": job["seqs"]}
        elif t == "prefetch":
            msg = {"type": t, "id": jid, "model": job["model"]}
        else:
            msg = {"type": t, "id": jid, "policy": job["policy"]}
        if not self.jobs.put(msg):
            self.fail_job(job, "ring_full", now)
            return
        self.inflight[jid] = (job, now)

    def check_timeouts(self, now):
        for jid, (job, t) in list(self.inflight.items()):
            if now - t > 5.0:
                del self.inflight[jid]
                self.fail_job(job, "timeout", now)

    def fail_job(self, job, status, now):
        for r in job["reqs"]:
            self.finish(r, status, now)

    def finish(self, r, status, now, msg=None, job=None):
        ok = status == "ok"
        lat = now - r["cap"] if ok and r.get("cap") is not None else None
        met = int(lat is not None and lat <= r["deadline_rel"])
        cam = self.cams[r["cam"]]
        self.req_w.writerow([
            r["kind"], r["cam"], r["seq"], r["level"], r["policy"], int(r["event"]), _r(r.get("cap")),
            _r(r["created"]), _r(r.get("dispatch")), _r(msg and msg.get("t_start")),
            _r(msg and msg.get("t_end")), _r(now) if msg else None, _r(lat), r["deadline_rel"], met,
            status, _r(msg.get("fault_ms"), 1) if msg else None,
            len(job["reqs"]) if job else None, _r(cam.threat, 3)])
        self.counts[f"{r['kind']}_{status}"] += 1
        cam.recent.append((now, r["kind"], lat, met))
        if ok and r["kind"] == "detect":
            cam.last_result_cap = r["cap"]

    # ------------------------------------------------------------------ control
    def drain_control(self, now):
        while True:
            msg = self.control.get()
            if msg is None:
                return
            if msg.get("type") == "policy" and msg.get("policy") in ("naive", "content"):
                self.set_policy(msg["policy"], now)

    def set_policy(self, policy, now):
        if policy == self.policy:
            return
        old, self.policy = self.policy, policy
        for r in list(self.fifo) + list(self.pend_det.values()) + list(self.pend_cls.values()):
            self.finish(r, "policy_switch", now)
        self.fifo.clear()
        self.pend_det.clear()
        self.pend_cls.clear()
        self.shed = 1.0
        for cam in self.cams:
            cam.next_detect = cam.next_classify = cam.cls_ready_at = now
        pager = "resident" if policy == "naive" else self.cfg["gpu"]["pager"]
        self.send({"type": "pager_policy", "reqs": [], "policy": pager}, now, force=True)
        self.note(now, f"policy switched: {old} -> {policy}")

    def update_shed(self, now):
        self.last_shed = now
        window, start = 2.0, now - 2.0
        while self.busy and self.busy[0][1] < start:
            self.busy.popleft()
        self.gpu_busy = sum(min(e, now) - max(s, start) for s, e in self.busy if e > start) / window
        if self.policy != "content":
            self.shed = 1.0
        elif self.gpu_busy > self.sc["shed_high"]:
            self.shed = min(self.shed * 1.25, self.sc["shed_max"])
        elif self.gpu_busy < self.sc["shed_low"]:
            self.shed = max(1.0, self.shed / 1.25)

    # ------------------------------------------------------------------ snapshot
    def _procs(self, now):
        if now - self.last_procs < 1.0:
            return self.proc_cache
        self.last_procs = now
        rows = []
        for i, p in enumerate(self.ctx["procs"]):
            pid = self.table.pid(i)
            row = {"name": p["name"], "role": p["role"], "pid": pid,
                   "state": STATE_NAMES.get(self.table.state(i), "?"),
                   "restarts": self.table.restarts(i),
                   "hb_age": _r(now - self.table.heartbeat(i), 2) if self.table.heartbeat(i) else None}
            if pid:
                row.update(osctl.proc_stats(pid))
            rows.append(row)
        self.proc_cache = rows
        return rows

    def publish(self, now):
        self.last_snap = now
        cams, all_lat, misses, n_det, n_cls = [], [], 0, 0, 0
        for cam in self.cams:
            bus = self.buses[cam.idx]
            while cam.recent and now - cam.recent[0][0] > 10.0:
                cam.recent.popleft()
            det = [x for x in cam.recent if x[1] == "detect"]
            lats = sorted(x[2] for x in det if x[2] is not None)
            all_lat += lats
            misses += sum(1 for x in det if not x[3])
            n_det += sum(1 for x in det if x[2] is not None and now - x[0] <= 5.0)
            n_cls += sum(1 for x in cam.recent if x[1] == "classify" and x[2] is not None and now - x[0] <= 5.0)
            event = int(bus.hu[H_SOURCE]) != 0
            age = now - cam.last_result_cap if cam.last_result_cap else None
            if age is not None:
                self.age_w.writerow([_r(now), cam.idx, cam.level, self.policy, int(event), _r(age)])
                self.ages.append((now, age, event))
            cams.append({
                "name": cam.name, "level": cam.level, "threat": _r(cam.threat, 3),
                "det_threat": _r(cam.det_threat, 3), "cls_threat": _r(cam.cls_threat, 3),
                "p_crime": _r(cam.cls_p, 3), "label": cam.cls_label, "signals": cam.signals,
                "motion": _r(bus.hf[H_MOTION], 4), "event": event,
                "no_signal": bool(int(bus.hu[H_NO_SIGNAL])), "alert": now < cam.alert_until,
                "det_rate": round(len([x for x in det if x[2] is not None and now - x[0] <= 5.0]) / 5.0, 1),
                "lat_p50": _r(_pct(lats, 0.5), 3), "lat_p99": _r(_pct(lats, 0.99), 3),
                "view_age": _r(age, 3), "boxes": cam.boxes, "fps": _r(bus.hf[H_FPS], 1),
                "dropped": int(bus.hu[H_DROPPED]),
            })
        while self.ages and now - self.ages[0][0] > 10.0:
            self.ages.popleft()
        all_lat.sort()
        ev_ages = sorted(a for _, a, e in self.ages if e)
        ages = sorted(a for _, a, _ in self.ages)
        n_all = sum(len([x for x in c.recent if x[1] == "detect"]) for c in self.cams)
        snap = {
            "t": now, "policy": self.policy, "gpu_ready": self.gpu_ready,
            "gpu_busy": round(self.gpu_busy, 3), "shed": round(self.shed, 2),
            "queue": len(self.fifo) + len(self.pend_det) + len(self.pend_cls),
            "inflight": len(self.inflight), "cams": cams, "gpu": self.gpu_info,
            "procs": self._procs(now), "alerts": list(self.alerts)[-12:], "log": list(self.log)[-15:],
            "counts": dict(self.counts),
            "totals": {
                "lat_p50": _r(_pct(all_lat, 0.5), 3), "lat_p99": _r(_pct(all_lat, 0.99), 3),
                "age_p50": _r(_pct(ages, 0.5), 3), "age_p99": _r(_pct(ages, 0.99), 3),
                "event_age_p99": _r(_pct(ev_ages, 0.99), 3),
                "miss_rate": _r(misses / n_all, 3) if n_all else None,
                "det_per_s": round(n_det / 5.0, 1), "cls_per_s": round(n_cls / 5.0, 1),
            },
        }
        self.snapshot.write(json.dumps(snap, separators=(",", ":")).encode())


def main(ctx, slot):
    Scheduler(ctx, slot).run()

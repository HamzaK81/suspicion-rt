"""Shared-memory frame ring buffer, one per camera.

Segment layout:
    [header 128 B][slot metadata K x 32 B][frames K x H x W x 3 B]

One writer (the camera process), any number of readers (GPU worker,
dashboard), and no locks. Each slot records the sequence number of the frame
it holds. The writer marks a slot WRITING before overwriting its pixels and
publishes the new sequence number afterwards. A reader checks the slot's
sequence number before and after copying; if it changed, the writer lapped the
reader and the frame is dropped. This is the Linux kernel's seqlock idea,
applied per slot. On x86-64 (TSO memory model) aligned 8-byte stores are atomic
and not reordered with each other, which is what makes this safe from Python.

Frames are decoded once and never pickled or sent through a pipe: readers get
a numpy view straight onto the shared pages.
"""
import numpy as np

from . import shm as shmu

WRITING = np.uint64(2**64 - 1)

# Header fields (8 bytes each). u = uint64 view, f = float64 view.
H_SEQ = 0          # u: sequence number of the newest complete frame (0 = none)
H_HEARTBEAT = 1    # f: monotonic time of the newest write
H_MOTION = 2       # f: motion score of the newest frame (stage-0 gate)
H_FPS = 3          # f: frame rate of the source being played
H_TRIGGER = 4      # u: bumped by the dashboard/supervisor to start an event clip
H_TRIGGER_ARG = 5  # u: which event clip to play (1-based; 0 = next in rotation)
H_SOURCE = 6       # u: what is playing (0 = normal footage, k = event clip k)
H_EVENT_START = 7  # f: monotonic time the current event clip started
H_DROPPED = 8      # u: frames skipped to keep up with real time
H_RECONNECTS = 9   # u: times the source had to be reopened
H_NO_SIGNAL = 10   # u: 1 while the source is unavailable


class FrameBus:
    def __init__(self, seg, slots, height, width):
        buf = seg.buf
        self.seg, self.K, self.H, self.W = seg, slots, height, width
        self.hu = np.ndarray((16,), np.uint64, buffer=buf, offset=0)
        self.hf = np.ndarray((16,), np.float64, buffer=buf, offset=0)
        self.mu = np.ndarray((slots, 4), np.uint64, buffer=buf, offset=128)
        self.mf = np.ndarray((slots, 4), np.float64, buffer=buf, offset=128)
        off = 128 + slots * 32
        self.frames = np.ndarray((slots, height, width, 3), np.uint8, buffer=buf, offset=off)

    @staticmethod
    def nbytes(slots, height, width):
        return 128 + slots * 32 + slots * height * width * 3

    @classmethod
    def create(cls, name, slots, height, width):
        bus = cls(shmu.create(name, cls.nbytes(slots, height, width)), slots, height, width)
        bus.hu[:] = 0
        bus.mu[:] = 0
        return bus

    @classmethod
    def attach(cls, name, slots, height, width):
        return cls(shmu.attach(name), slots, height, width)

    # ---- writer side (camera process only) ----
    def write(self, frame, ts, motion):
        seq = int(self.hu[H_SEQ]) + 1
        i = seq % self.K
        self.mu[i, 0] = WRITING
        np.copyto(self.frames[i], frame)
        self.mf[i, 1] = ts
        self.mf[i, 2] = motion
        self.mu[i, 0] = seq          # publish the slot
        self.hu[H_SEQ] = seq         # publish "newest frame"
        self.hf[H_HEARTBEAT] = ts
        self.hf[H_MOTION] = motion
        return seq

    # ---- reader side ----
    def latest(self):
        return int(self.hu[H_SEQ])

    def capture_ts(self, seq):
        i = seq % self.K
        if seq <= 0 or int(self.mu[i, 0]) != seq:
            return None
        return float(self.mf[i, 1])

    def read(self, seq):
        """Copy frame `seq` out of the ring. Returns (frame, capture_ts) or None
        if the frame has already been overwritten."""
        if seq <= 0:
            return None
        i = seq % self.K
        if int(self.mu[i, 0]) != seq:
            return None
        ts = float(self.mf[i, 1])
        frame = self.frames[i].copy()
        if int(self.mu[i, 0]) != seq:   # writer lapped us mid-copy
            return None
        return frame, ts

"""A tiny process table in shared memory: pid, heartbeat, restart count, state.

Every process beats its own row; the supervisor reads all rows to find
processes that died or hung, and the scheduler copies the table into the
dashboard snapshot.
"""
import os
import time

import numpy as np

from . import shm as shmu

STARTING, RUNNING, DEAD = 0, 1, 2
STATE_NAMES = {STARTING: "starting", RUNNING: "running", DEAD: "dead"}


class ProcTable:
    def __init__(self, seg, n):
        self.seg, self.n = seg, n
        self.i = np.ndarray((n, 4), np.int64, buffer=seg.buf)    # col 0 pid, 2 restarts, 3 state
        self.f = np.ndarray((n, 4), np.float64, buffer=seg.buf)  # col 1 heartbeat

    @classmethod
    def create(cls, name, n):
        t = cls(shmu.create(name, n * 32), n)
        t.i[:] = 0
        return t

    @classmethod
    def attach(cls, name, n):
        return cls(shmu.attach(name), n)

    def mark_running(self, slot):
        self.i[slot, 0] = os.getpid()
        self.f[slot, 1] = time.monotonic()
        self.i[slot, 3] = RUNNING

    def beat(self, slot):
        self.f[slot, 1] = time.monotonic()

    def pid(self, slot):
        return int(self.i[slot, 0])

    def heartbeat(self, slot):
        return float(self.f[slot, 1])

    def state(self, slot):
        return int(self.i[slot, 3])

    def restarts(self, slot):
        return int(self.i[slot, 2])

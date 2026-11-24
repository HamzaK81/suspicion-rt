"""Lock-free message passing over shared memory.

MsgRing is a single-producer / single-consumer ring of fixed-size message
slots, the same shape as io_uring's submission and completion queues. The
producer owns `head`, the consumer owns `tail`; neither ever writes the other's
counter, so no lock is needed. Unlike multiprocessing.Queue there is no lock a
killed process could die holding, and a message is only visible once fully
written, so SIGKILL on either side never corrupts the channel. That is what
lets the supervisor restart a process without restarting its peers.

SeqlockBlob publishes one variable-size blob (the runtime's state snapshot)
to many readers with a sequence lock, as in the Linux kernel: the writer makes
the counter odd while writing and even when done; a reader retries if the
counter was odd or changed while it copied.
"""
import pickle
import time

import numpy as np

from . import shm as shmu


class MsgRing:
    HDR = 64

    def __init__(self, seg, nslots, slot_bytes):
        self.seg, self.n, self.slot_bytes = seg, nslots, slot_bytes
        buf = seg.buf
        self.h = np.ndarray((8,), np.uint64, buffer=buf, offset=0)      # [0]=head [1]=tail
        self.meta = np.ndarray((nslots, 2), np.uint64, buffer=buf, offset=self.HDR)  # seq, len
        self.data = np.ndarray((nslots, slot_bytes), np.uint8, buffer=buf,
                               offset=self.HDR + nslots * 16)

    @classmethod
    def nbytes(cls, nslots, slot_bytes):
        return cls.HDR + nslots * 16 + nslots * slot_bytes

    @classmethod
    def create(cls, name, nslots, slot_bytes):
        ring = cls(shmu.create(name, cls.nbytes(nslots, slot_bytes)), nslots, slot_bytes)
        ring.h[:] = 0
        ring.meta[:] = 0
        return ring

    @classmethod
    def attach(cls, name, nslots, slot_bytes):
        return cls(shmu.attach(name), nslots, slot_bytes)

    def __len__(self):
        return int(self.h[0]) - int(self.h[1])

    # ---- producer ----
    def put(self, obj):
        """Returns False if the ring is full (caller decides: retry or drop)."""
        b = pickle.dumps(obj, protocol=5)
        if len(b) > self.slot_bytes:
            raise ValueError(f"message of {len(b)} bytes exceeds slot size {self.slot_bytes}")
        head, tail = int(self.h[0]), int(self.h[1])
        if head - tail >= self.n:
            return False
        i = head % self.n
        self.data[i, :len(b)] = np.frombuffer(b, np.uint8)
        self.meta[i, 1] = len(b)
        self.meta[i, 0] = head + 1   # slot is valid for message #head
        self.h[0] = head + 1         # publish
        return True

    def put_wait(self, obj, timeout=1.0):
        deadline = time.monotonic() + timeout
        while not self.put(obj):
            if time.monotonic() > deadline:
                return False
            time.sleep(0.0005)
        return True

    # ---- consumer ----
    def get(self):
        tail, head = int(self.h[1]), int(self.h[0])
        if tail >= head:
            return None
        i = tail % self.n
        if int(self.meta[i, 0]) != tail + 1:
            return None
        n = int(self.meta[i, 1])
        obj = pickle.loads(self.data[i, :n].tobytes())
        self.h[1] = tail + 1
        return obj

    def reset_consumer(self):
        """Drop everything queued (used when a consumer restarts)."""
        self.h[1] = self.h[0]


class SeqlockBlob:
    def __init__(self, seg, capacity):
        self.seg, self.cap = seg, capacity
        self.h = np.ndarray((2,), np.uint64, buffer=seg.buf, offset=0)   # [0]=seq [1]=len
        self.data = np.ndarray((capacity,), np.uint8, buffer=seg.buf, offset=16)

    @classmethod
    def create(cls, name, capacity):
        blob = cls(shmu.create(name, 16 + capacity), capacity)
        blob.h[:] = 0
        return blob

    @classmethod
    def attach(cls, name, capacity):
        return cls(shmu.attach(name), capacity)

    def make_writer(self):
        # A previous writer may have died mid-write and left the counter odd.
        if int(self.h[0]) & 1:
            self.h[0] = int(self.h[0]) + 1
        return self

    def write(self, b):
        if len(b) > self.cap:
            return False
        s = int(self.h[0])
        self.h[0] = s + 1                       # odd: write in progress
        self.data[:len(b)] = np.frombuffer(b, np.uint8)
        self.h[1] = len(b)
        self.h[0] = s + 2                       # even: done
        return True

    def read(self, retries=200):
        for _ in range(retries):
            s1 = int(self.h[0])
            if s1 == 0:
                return None
            if s1 & 1:
                time.sleep(0.0002)
                continue
            n = int(self.h[1])
            b = self.data[:n].tobytes()
            if int(self.h[0]) == s1:
                return b
        return None

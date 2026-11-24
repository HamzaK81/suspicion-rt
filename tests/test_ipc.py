"""Tests for the shared-memory primitives. No GPU needed.

    python tests/test_ipc.py      (or: python -m pytest -q tests)
"""
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from srt import shm as shmu  # noqa: E402
from srt.framebus import FrameBus  # noqa: E402
from srt.ipc import MsgRing, SeqlockBlob  # noqa: E402

P = f"srttest{os.getpid()}"


def test_ring_fifo_and_full():
    ring = MsgRing.create(P + "_r1", 4, 256)
    try:
        for i in range(4):
            assert ring.put({"i": i})
        assert not ring.put({"i": 99}), "a full ring must refuse, not overwrite"
        assert [ring.get()["i"] for _ in range(4)] == [0, 1, 2, 3]
        assert ring.get() is None
        assert ring.put({"i": 4}) and ring.get()["i"] == 4     # wraps around
    finally:
        shmu.unlink(P + "_r1")


def test_ring_reset_consumer_drops_backlog():
    ring = MsgRing.create(P + "_r2", 8, 256)
    try:
        for i in range(5):
            ring.put(i)
        ring.reset_consumer()
        assert ring.get() is None
        ring.put("fresh")
        assert ring.get() == "fresh"
    finally:
        shmu.unlink(P + "_r2")


def _producer(name, n):
    ring = MsgRing.attach(name, 16, 256)
    for i in range(n):
        while not ring.put(i):
            time.sleep(0)


def test_ring_across_processes_in_order():
    name, n = P + "_r3", 5000
    ring = MsgRing.create(name, 16, 256)
    try:
        p = mp.get_context("spawn").Process(target=_producer, args=(name, n))
        p.start()
        got = []
        deadline = time.time() + 30
        while len(got) < n and time.time() < deadline:
            m = ring.get()
            if m is None:
                time.sleep(0)
            else:
                got.append(m)
        p.join(5)
        assert got == list(range(n)), "messages lost, duplicated or reordered"
    finally:
        shmu.unlink(name)


def test_seqlock_roundtrip_and_dead_writer_recovery():
    blob = SeqlockBlob.create(P + "_s1", 1024).make_writer()
    try:
        assert blob.read() is None
        blob.write(b"hello")
        assert blob.read() == b"hello"
        blob.h[0] = int(blob.h[0]) + 1          # simulate a writer killed mid-write (odd)
        assert blob.read(retries=5) is None
        blob.make_writer()                      # the restarted writer repairs the counter
        blob.write(b"again")
        assert blob.read() == b"again"
    finally:
        shmu.unlink(P + "_s1")


def test_framebus_detects_overwritten_frames():
    bus = FrameBus.create(P + "_b1", 4, 8, 8)
    try:
        frames = [np.full((8, 8, 3), i, np.uint8) for i in range(1, 7)]
        seqs = [bus.write(f, float(i), 0.0) for i, f in enumerate(frames)]
        assert bus.latest() == 6
        assert bus.read(seqs[0]) is None, "seq 1 was overwritten by seq 5 (ring of 4)"
        frame, ts = bus.read(6)
        assert frame[0, 0, 0] == 6 and ts == 5.0
        assert bus.read(7) is None, "a future frame must not be readable"
    finally:
        shmu.unlink(P + "_b1")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)

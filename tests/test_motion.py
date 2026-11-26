"""Stage-0 motion gate on CCTV-style footage with duplicated frames. No GPU needed.

    python tests/test_motion.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from srt.camera import MotionGate, motion_score  # noqa: E402


def cctv_frames(n_unique=20, repeat=4):
    """A bright square moving across a dark scene, recorded at a low rate and
    re-encoded at 30 fps: every real frame appears `repeat` times."""
    out = []
    for k in range(n_unique):
        f = np.zeros((360, 640, 3), np.uint8)
        x = 40 + 25 * k
        f[150:230, x:x + 80] = 255
        out += [f] * repeat
    return out


def test_consecutive_diff_misses_duplicated_motion():
    prev, scores = None, []
    for f in cctv_frames():
        s, prev = motion_score(f, prev)
        scores.append(s)
    assert np.median(scores) == 0.0, "most consecutive frames are identical copies"


def test_motion_gate_sees_it_and_holds_the_peak():
    gate = MotionGate(fps=30)
    scores = [gate.update(f) for f in cctv_frames()][10:]
    assert min(scores) > 0.004, f"every frame should read as motion, min was {min(scores):.4f}"


def test_motion_gate_quiet_on_static_scene():
    gate = MotionGate(fps=30)
    still = np.full((360, 640, 3), 90, np.uint8)
    scores = [gate.update(still) for _ in range(60)]
    assert max(scores) == 0.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)

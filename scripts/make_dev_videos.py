"""Make synthetic development videos from the two sample photos that ship with Ultralytics.

They contain real people, so the detector has something to find, and need no
download. "Normal" clips pan slowly; "event" clips shake and zoom violently
with two people close together, which drives the threat score up. They are
only for testing the runtime: use real UCF-Crime clips for anything you report.
"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "videos")
W, H, FPS = 640, 360, 25


def assets():
    import ultralytics
    d = os.path.join(os.path.dirname(ultralytics.__file__), "assets")
    return cv2.imread(os.path.join(d, "bus.jpg")), cv2.imread(os.path.join(d, "zidane.jpg"))


def crop(img, cx, cy, scale, angle=0.0):
    """Take a W:H window centred on (cx, cy) whose width is `scale` x image width."""
    h, w = img.shape[:2]
    cw = scale * w
    ch = cw * H / W
    M = cv2.getRotationMatrix2D((cx, cy), angle, W / cw)
    M[0, 2] += W / 2 - cx
    M[1, 2] += H / 2 - cy
    return cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)


def write(name, frames):
    path = os.path.join(OUT, name)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    n = 0
    for f in frames:
        vw.write(f)
        n += 1
    vw.release()
    print(f"{path}  ({n / FPS:.0f} s)")


def main():
    os.makedirs(OUT, exist_ok=True)
    bus, zid = assets()
    if bus is None or zid is None:
        sys.exit("could not find the Ultralytics sample images")
    bh, bw = bus.shape[:2]
    zh, zw = zid.shape[:2]
    rng = np.random.default_rng(0)

    # normal: slow vertical pan over the street scene
    write("dev_street.mp4", (crop(bus, bw / 2, bh * (0.45 + 0.15 * np.sin(t / 80)), 0.95)
                             for t in range(20 * FPS)))
    # normal: slow zoom on two people standing
    write("dev_pair.mp4", (crop(zid, zw / 2, zh / 2, 0.85 + 0.1 * np.sin(t / 60))
                           for t in range(20 * FPS)))

    # quiet: almost static scene with sensor noise (the motion gate should skip it)
    def quiet():
        base = crop(bus, bw / 2, bh * 0.25, 0.9)
        for _ in range(20 * FPS):
            noise = rng.integers(-2, 3, base.shape, dtype=np.int16)
            yield np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    write("dev_quiet.mp4", quiet())

    # event: violent shaking, rapid zoom and flashes around two people close together
    def scuffle():
        for t in range(8 * FPS):
            jx, jy = rng.normal(0, 40, 2)
            img = crop(zid, zw * 0.5 + jx, zh * 0.5 + jy, 0.55 + 0.2 * abs(np.sin(t / 3)),
                       angle=rng.normal(0, 6))
            if t % 9 < 2:
                img = cv2.convertScaleAbs(img, alpha=1.6, beta=40)
            yield img
    write("dev_event_scuffle.mp4", scuffle())

    # event: fast erratic panning across the street (people rushing)
    def rush():
        for t in range(8 * FPS):
            yield crop(bus, bw * (0.5 + 0.25 * np.sin(t / 4)), bh * (0.55 + 0.1 * np.cos(t / 3)),
                       0.6, angle=8 * np.sin(t / 5))
    write("dev_event_rush.mp4", rush())


if __name__ == "__main__":
    main()

"""Minimal IoU tracker: links person boxes across detections and estimates speed."""
import numpy as np


def iou_matrix(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)


class Track:
    __slots__ = ("id", "box", "vx", "vy", "last_t", "hits")

    def __init__(self, tid, box, t):
        self.id, self.box, self.vx, self.vy, self.last_t, self.hits = tid, box, 0.0, 0.0, t, 1

    def speed_bh(self):
        """Speed in body-heights per second (scale-free across camera distances)."""
        h = max(self.box[3] - self.box[1], 1.0)
        return float(np.hypot(self.vx, self.vy) / h)


class IoUTracker:
    def __init__(self, iou_thr=0.25, max_age=1.5):
        self.iou_thr, self.max_age = iou_thr, max_age
        self.tracks, self.next_id = [], 1

    def update(self, boxes, t):
        """boxes: (n, 4) xyxy. Returns (ids per box, tracks seen this update)."""
        self.tracks = [tr for tr in self.tracks if t - tr.last_t <= self.max_age]
        n = len(boxes)
        ids = np.full(n, -1, np.int64)
        seen = []
        if n and self.tracks:
            ious = iou_matrix(np.array([tr.box for tr in self.tracks]), boxes)
            order = np.dstack(np.unravel_index(np.argsort(-ious, axis=None), ious.shape))[0]
            used_t, used_b = set(), set()
            for ti, bi in order:
                if ious[ti, bi] < self.iou_thr:
                    break
                if ti in used_t or bi in used_b:
                    continue
                used_t.add(ti)
                used_b.add(bi)
                tr = self.tracks[ti]
                dt = max(t - tr.last_t, 1e-3)
                c_old = (tr.box[:2] + tr.box[2:]) / 2
                c_new = (boxes[bi, :2] + boxes[bi, 2:]) / 2
                v = (c_new - c_old) / dt
                tr.vx, tr.vy = 0.5 * tr.vx + 0.5 * v[0], 0.5 * tr.vy + 0.5 * v[1]
                tr.box, tr.last_t = boxes[bi].copy(), t
                tr.hits += 1
                ids[bi] = tr.id
                seen.append(tr)
        for bi in range(n):
            if ids[bi] < 0:
                tr = Track(self.next_id, boxes[bi].copy(), t)
                self.next_id += 1
                self.tracks.append(tr)
                ids[bi] = tr.id
                seen.append(tr)
        return ids, seen

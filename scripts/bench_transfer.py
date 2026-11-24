"""Micro-benchmark: what does a model "page fault" cost on this machine?

    python scripts/bench_transfer.py --mb 375 --chunks 591

Measures allocating page-locked (pinned) vs pageable host memory, and
host-to-GPU copy bandwidth for one bulk copy vs many small ones. 375 MB and 591
tensors match X-CLIP in fp16.

First result on the RTX 4050 laptop under WSL2 (2026-11-24):
  allocate 375 MB: pinned 4.9 s vs pageable 0.5 s
  copy to GPU:     pinned 3.35 GB/s, pageable 2.69 GB/s, 591 small copies 3.28 GB/s
i.e. pinning is ~10x more expensive to set up under WSL2's GPU
paravirtualisation but only ~25% faster to transfer; the number of copies
hardly matters (bandwidth-bound). Compare with native Linux for the paper.
"""
import argparse
import time

import torch


def timed(fn, reps):
    fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=int, default=375)
    ap.add_argument("--chunks", type=int, default=591)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs CUDA")
    n = a.mb * 2**20
    t = time.perf_counter()
    pinned = torch.empty(n, dtype=torch.uint8, pin_memory=True)
    alloc_pinned = time.perf_counter() - t
    t = time.perf_counter()
    pageable = torch.empty(n, dtype=torch.uint8)
    pageable.fill_(1)                      # touch every page so it is really allocated
    alloc_pageable = time.perf_counter() - t
    pinned.fill_(1)
    dev = torch.empty(n, dtype=torch.uint8, device="cuda")
    step = n // a.chunks
    pairs = [(dev[i:i + step], pinned[i:i + step]) for i in range(0, step * a.chunks, step)]

    def many():
        for d, h in pairs:
            d.copy_(h, non_blocking=True)

    rows = [("one copy, pinned", timed(lambda: dev.copy_(pinned, non_blocking=True), a.reps)),
            ("one copy, pageable", timed(lambda: dev.copy_(pageable), a.reps)),
            (f"{a.chunks} copies, pinned", timed(many, a.reps))]
    print(f"{torch.cuda.get_device_name(0)}, {a.mb} MB")
    print(f"allocate: pinned {alloc_pinned * 1000:.0f} ms, pageable (touched) {alloc_pageable * 1000:.0f} ms")
    for name, s in rows:
        print(f"H2D {name:22s} {s * 1000:7.1f} ms  {n / s / 1e9:5.2f} GB/s")


if __name__ == "__main__":
    main()

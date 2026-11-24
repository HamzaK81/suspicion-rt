"""GPU memory manager: treats VRAM like physical memory and models like pages.

Every pageable model's weights are packed into ONE contiguous pinned
(page-locked) region of host RAM, each tensor a view at an aligned offset.
Loading a model is then a single bulk DMA copy of that region into one GPU
allocation, and every parameter becomes a view into it. Evicting just points
the parameters back at their host views and frees the GPU region. Weights never
change at inference time, so nothing is copied back on eviction (the same
idea as PipeSwitch, OSDI 2020).

Why one region: pinning X-CLIP's 591 tensors one by one costs 591 page-locked
allocations (5.7 s under WSL2), and loading them costs 591 small copies. One
region is one allocation and one transfer.

Policies
  resident  load everything at start, never evict (the naive baseline)
  lru       demand paging: load on first use, evict the least recently used
            model when the VRAM budget would be exceeded, evict idle models
  fifo      like lru, but evict the model that was loaded first

"Wired" models (the small detector) count against the budget but are never
evicted, like kernel memory.
"""
import time

import torch


class Entry:
    def __init__(self, name, module, wired, size):
        self.name, self.module, self.wired, self.size = name, module, wired, size
        self.groups, self.hosts, self.layout = [], [], []
        self.host_buf = self.dev_buf = None
        self.resident = wired
        self.loaded_at = 0.0
        self.last_used = 0.0
        self.faults = self.hits = self.prefetches = self.prefetch_hits = self.evictions = 0
        self.load_ms_total = 0.0
        self.last_load_ms = 0.0
        self.fresh_prefetch = False


def _tensor_groups(module):
    """Group every parameter/buffer slot by tensor identity (handles tied weights)."""
    groups = {}
    for mod in module.modules():
        for n, p in mod._parameters.items():
            if p is not None:
                groups.setdefault(id(p), [p, "p", []])[2].append((mod, n))
        for n, b in mod._buffers.items():
            if b is not None:
                groups.setdefault(id(b), [b, "b", []])[2].append((mod, n))
    return list(groups.values())


def _assign(group, tensor):
    t, kind, owners = group
    if kind == "p":
        t.data = tensor
    else:
        for mod, n in owners:
            mod._buffers[n] = tensor


class GpuPager:
    def __init__(self, device, budget_mb, policy="lru", pin=True, idle_evict_s=0.0):
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.budget = int(budget_mb * 1024 * 1024)
        self.policy = policy
        self.pin = pin and self.cuda
        self.idle_evict_s = idle_evict_s
        self.models = {}

    # ---- registration ----
    def register_wired(self, name, size_bytes):
        e = Entry(name, None, True, size_bytes)
        e.loaded_at = time.monotonic()
        self.models[name] = e
        return e

    def register(self, name, module):
        module.to("cpu")
        groups = _tensor_groups(module)
        layout, off = [], 0
        for g in groups:
            t = g[0].data
            n = t.numel() * t.element_size()
            layout.append((off, n, t.dtype, tuple(t.shape)))
            off += (n + 255) // 256 * 256            # keep every view 256-byte aligned
        try:
            host = torch.empty(off, dtype=torch.uint8, pin_memory=self.pin)
        except RuntimeError:                         # WSL2 can refuse large pinned regions
            self.pin = False
            host = torch.empty(off, dtype=torch.uint8)
        hosts = []
        for g, (o, n, dt, shape) in zip(groups, layout):
            v = host[o:o + n].view(dt).view(shape)
            v.copy_(g[0].data)
            _assign(g, v)
            hosts.append(v)
        e = Entry(name, module, False, off)
        e.groups, e.hosts, e.layout, e.host_buf = groups, hosts, layout, host
        self.models[name] = e
        if self.policy == "resident":
            self._load(e)
        return e

    # ---- paging ----
    def used(self):
        return sum(e.size for e in self.models.values() if e.resident)

    def _victim(self, exclude):
        cands = [e for e in self.models.values() if e.resident and not e.wired and e.name != exclude]
        if not cands:
            return None
        key = (lambda e: e.loaded_at) if self.policy == "fifo" else (lambda e: e.last_used)
        return min(cands, key=key)

    def _load(self, e):
        t0 = time.perf_counter()
        if self.cuda:
            while self.used() + e.size > self.budget:
                v = self._victim(e.name)
                if v is None:
                    break                      # over budget: allowed, but visible in stats
                self.evict(v.name)
        dev = torch.empty(e.host_buf.numel(), dtype=torch.uint8, device=self.device)
        dev.copy_(e.host_buf, non_blocking=True)        # one bulk DMA transfer
        for g, (o, n, dt, shape) in zip(e.groups, e.layout):
            _assign(g, dev[o:o + n].view(dt).view(shape))
        e.dev_buf = dev
        if self.cuda:
            torch.cuda.synchronize()
        e.resident = True
        e.loaded_at = time.monotonic()
        ms = (time.perf_counter() - t0) * 1000
        e.last_load_ms = ms
        e.load_ms_total += ms
        return ms

    def evict(self, name):
        e = self.models[name]
        if not e.resident or e.wired:
            return
        for g, h in zip(e.groups, e.hosts):
            _assign(g, h)
        e.dev_buf = None
        e.resident = False
        e.evictions += 1
        if self.cuda:
            torch.cuda.empty_cache()

    def acquire(self, name):
        """Make sure `name` is on the GPU. Returns the page-fault cost in ms (0 on a hit)."""
        e = self.models[name]
        e.last_used = time.monotonic()
        if e.resident:
            e.hits += 1
            if e.fresh_prefetch:
                e.prefetch_hits += 1
                e.fresh_prefetch = False
            return 0.0
        e.faults += 1
        return self._load(e)

    def prefetch(self, name):
        e = self.models.get(name)
        if e is None or e.resident:
            return 0.0
        e.prefetches += 1
        e.fresh_prefetch = True
        e.last_used = time.monotonic()
        return self._load(e)

    def set_policy(self, policy):
        self.policy = policy
        if policy == "resident":
            for e in self.models.values():
                if not e.resident:
                    self._load(e)

    def tick(self):
        if self.policy == "resident" or not self.idle_evict_s:
            return
        now = time.monotonic()
        for e in self.models.values():
            if e.resident and not e.wired and now - e.last_used > self.idle_evict_s:
                self.evict(e.name)

    # ---- reporting ----
    def stats(self):
        now = time.monotonic()
        rows = []
        for e in self.models.values():
            loads = e.faults + e.prefetches + (1 if self.policy == "resident" and not e.wired else 0)
            rows.append({
                "name": e.name, "resident": e.resident, "wired": e.wired,
                "size_mb": round(e.size / 2**20, 1), "faults": e.faults, "hits": e.hits,
                "prefetches": e.prefetches, "prefetch_hits": e.prefetch_hits,
                "evictions": e.evictions, "last_load_ms": round(e.last_load_ms, 1),
                "avg_load_ms": round(e.load_ms_total / loads, 1) if loads else 0.0,
                "idle_s": round(now - e.last_used, 1) if e.last_used else None,
            })
        return {"policy": self.policy, "budget_mb": round(self.budget / 2**20),
                "used_mb": round(self.used() / 2**20, 1), "pinned": self.pin, "models": rows}

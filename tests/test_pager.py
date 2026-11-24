"""Tests for the GPU pager. Skipped without CUDA.

    python tests/test_pager.py      (or: python -m pytest -q tests)
"""
import os
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from srt.pager import GpuPager  # noqa: E402

CUDA = torch.cuda.is_available()


class Toy(nn.Module):
    def __init__(self, width=256):
        super().__init__()
        self.emb = nn.Embedding(100, width)
        self.mid = nn.Linear(width, width)
        self.bn = nn.BatchNorm1d(width)           # has buffers (running stats)
        self.out = nn.Linear(width, 100, bias=False)
        self.out.weight = self.emb.weight          # tied weights: one tensor, two owners

    def forward(self, x):
        return self.out(self.bn(torch.relu(self.mid(self.emb(x)))))


def _ref(m):
    return {k: v.detach().clone().cpu() for k, v in m.state_dict().items()}


def test_page_in_out_preserves_weights_and_outputs():
    if not CUDA:
        print("skip (no CUDA)")
        return
    torch.manual_seed(0)
    m = Toy().eval()
    ref = _ref(m)
    pager = GpuPager("cuda:0", budget_mb=1000, policy="lru", pin=True)
    pager.register("toy", m)
    x = torch.randint(0, 100, (32,), device="cuda")

    assert pager.acquire("toy") > 0, "first use must be a page fault"
    assert m.out.weight.data_ptr() == m.emb.weight.data_ptr(), "tied weights must stay tied"
    for k, v in m.state_dict().items():
        assert v.is_cuda and torch.equal(v.cpu(), ref[k]), f"{k} changed on page-in"
    with torch.no_grad():
        y1 = m(x)

    pager.evict("toy")
    assert all(not v.is_cuda for v in m.state_dict().values()), "evicted weights must live in host RAM"
    assert pager.acquire("toy") > 0 and pager.acquire("toy") == 0.0, "fault, then hit"
    with torch.no_grad():
        y2 = m(x)
    assert torch.equal(y1, y2), "output changed after page-out / page-in"


def test_lru_eviction_respects_budget_and_wired():
    if not CUDA:
        print("skip (no CUDA)")
        return
    a, b = Toy(512).eval(), Toy(512).eval()
    pager = GpuPager("cuda:0", budget_mb=1, policy="lru", pin=True)   # room for ~one Toy
    pager.register_wired("wired", 0)
    pager.register("a", a)
    pager.register("b", b)
    size_mb = pager.models["a"].size / 2**20
    pager.budget = int(pager.models["a"].size * 1.5)
    pager.acquire("a")
    pager.acquire("b")                       # must evict a (least recently used)
    st = {m["name"]: m for m in pager.stats()["models"]}
    assert st["b"]["resident"] and not st["a"]["resident"], st
    assert st["wired"]["resident"], "wired entries are never evicted"
    assert pager.used() <= pager.budget, f"over budget ({size_mb:.2f} MB per model)"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)

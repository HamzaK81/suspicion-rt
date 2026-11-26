"""The AI workload: stage 1 (object detector) and stage 2 (zero-shot crime classifier).

Stage 0, the motion gate, runs in the camera processes (see camera.py).
"""
import numpy as np
import torch
import torch.nn.functional as F

from . import config as cfgmod
from .labels import CLASSES, crime_score


class Detector:
    """YOLO11n, batched across cameras. Small enough to stay wired in VRAM."""

    def __init__(self, cfg, device):
        from ultralytics import YOLO
        from ultralytics.cfg import DEFAULT_CFG_DICT
        self.cfg = cfg
        self.device = device
        self.model = YOLO(cfgmod.resolve(cfg["weights"]))
        self.half = device.startswith("cuda")
        # Ultralytics >= 8.4 replaced `half=True` with `quantize=16`.
        if "quantize" in DEFAULT_CFG_DICT:
            self.precision = {"quantize": 16 if self.half else 32}
        else:
            self.precision = {"half": self.half}
        self.dev_arg = 0 if self.half else "cpu"

    def size_bytes(self):
        return sum(p.numel() for p in self.model.model.parameters()) * (2 if self.half else 4)

    def __call__(self, frames):
        res = self.model.predict(frames, imgsz=self.cfg["imgsz"], conf=self.cfg["conf"],
                                 classes=list(CLASSES), device=self.dev_arg,
                                 max_det=self.cfg["max_det"], verbose=False, **self.precision)
        return [r.boxes.data[:, :6].float().cpu().numpy().astype(np.float32) for r in res]


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class CrimeClassifier:
    """X-CLIP video-text model used zero-shot: the clip is scored against text
    prompts for each UCF-Crime category plus several 'normal' prompts."""

    def __init__(self, cfg, device):
        from transformers import XCLIPModel, XCLIPProcessor
        self.cfg = cfg
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.module = self._load(XCLIPModel, cfg["hf_id"], dtype=self.dtype).eval()
        self.tok = self._load(XCLIPProcessor, cfg["hf_id"]).tokenizer
        self.set_prompts(cfg["prompts"])
        self.mean = torch.tensor(CLIP_MEAN).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD).view(1, 3, 1, 1)

    def set_prompts(self, prompts):
        """prompts: {label: [text, ...]}. Re-tokenises; the model itself is unchanged."""
        self.labels, texts = [], []
        for label, items in prompts.items():
            for p in items:
                self.labels.append(label)
                texts.append(p)
        self.text = self.tok(texts, padding=True, return_tensors="pt")

    crime_score = staticmethod(crime_score)

    @staticmethod
    def _load(cls, hf_id, dtype=None):
        def attempt(local):
            if dtype is None:
                return cls.from_pretrained(hf_id, local_files_only=local)
            try:
                return cls.from_pretrained(hf_id, local_files_only=local, dtype=dtype)
            except TypeError:                   # transformers < 4.56 calls it torch_dtype
                return cls.from_pretrained(hf_id, local_files_only=local, torch_dtype=dtype)
        try:
            return attempt(True)                # cached copy, no network round trip
        except OSError:
            return attempt(False)

    def _prep(self, frames):
        x = torch.from_numpy(np.stack(frames)).to(self.device, non_blocking=True)  # T,H,W,3 BGR
        x = x[..., [2, 1, 0]].permute(0, 3, 1, 2).float().div_(255)
        h, w = x.shape[-2:]
        s = 224 / min(h, w)
        x = F.interpolate(x, size=(max(224, round(h * s)), max(224, round(w * s))),
                          mode="bilinear", antialias=True, align_corners=False)
        h, w = x.shape[-2:]
        top, left = (h - 224) // 2, (w - 224) // 2
        x = x[..., top:top + 224, left:left + 224]
        x = (x - self.mean.to(self.device)) / self.std.to(self.device)
        return x.unsqueeze(0).to(self.dtype)

    @torch.inference_mode()
    def __call__(self, frames):
        pv = self._prep(frames)
        out = self.module(input_ids=self.text["input_ids"].to(self.device),
                          attention_mask=self.text["attention_mask"].to(self.device),
                          pixel_values=pv)
        probs = out.logits_per_video.float().softmax(-1)[0].cpu().numpy()
        # Per label, keep its best-matching prompt. Summing would bias the result
        # towards whichever label has the most prompts.
        peak = {}
        for label, p in zip(self.labels, probs):
            peak[label] = max(peak.get(label, 0.0), float(p))
        return peak

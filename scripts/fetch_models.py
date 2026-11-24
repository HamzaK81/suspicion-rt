"""Download the model weights once: YOLO11n into models/, X-CLIP into the Hugging Face cache."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from srt import config as cfgmod  # noqa: E402


def main():
    cfg = cfgmod.load()
    os.makedirs(cfgmod.resolve("models"), exist_ok=True)
    det = cfgmod.resolve(cfg["models"]["detector"]["weights"])
    from ultralytics import YOLO
    YOLO(det)
    print(f"detector:   {det} ({os.path.getsize(det) / 2**20:.1f} MB)")

    from transformers import XCLIPModel, XCLIPProcessor
    hf_id = cfg["models"]["classifier"]["hf_id"]
    XCLIPProcessor.from_pretrained(hf_id)
    m = XCLIPModel.from_pretrained(hf_id)
    n = sum(p.numel() for p in m.parameters())
    print(f"classifier: {hf_id} ({n / 1e6:.0f}M parameters, {n * 2 / 2**20:.0f} MB in fp16)")


if __name__ == "__main__":
    main()

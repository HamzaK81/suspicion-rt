"""Configuration: built-in defaults, deep-merged with a YAML file and CLI overrides."""
import copy
import os

import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULTS = {
    "run_name": "run",
    # Every camera frame is letterboxed to this size before it enters the frame bus.
    "frame": {"width": 640, "height": 360, "ring_slots": 64},
    "cameras": [],
    # "content" = the content-aware runtime; "naive" = fixed-rate FIFO baseline.
    "policy": "content",
    # Stage 0: frame-difference motion gate, computed on the CPU in each camera process
    # (camera.MotionGate: change vs the frame 0.2 s earlier, peak held ~0.5 s). Below
    # motion_threshold a cold camera is skipped (heartbeat detection only); above
    # motion_wake it is promoted to warm. Measured on the UCF-Crime clips (2026-11-26):
    # >=0.004 on 83% of crime frames vs 44% of normal; >=0.015 on 43% vs 14%.
    "gate": {"enabled": True, "motion_threshold": 0.004, "motion_wake": 0.015},
    # Per-level analysis rates and deadlines (seconds) for the content-aware policy.
    "levels": {
        # idle_period: heartbeat detection for a gated (motionless) cold camera. It bounds
        # how stale a camera can get when a crime barely moves (e.g. the night vandalism clip).
        "cold": {"detect_period": 1.0, "detect_deadline": 1.0, "idle_period": 1.5},
        "warm": {"detect_period": 0.2, "detect_deadline": 0.4,
                 "classify_period": 2.0, "classify_deadline": 2.0},
        "hot": {"detect_period": 0.1, "detect_deadline": 0.25,
                "classify_period": 1.0, "classify_deadline": 1.5},
    },
    # The naive baseline analyses every camera the same way, all the time.
    "naive": {"detect_period": 0.1, "detect_deadline": 0.25,
              "classify_period": 1.0, "classify_deadline": 1.5, "queue_cap": 400},
    # alert / alert_consecutive come from scripts/calibrate.py on the 11 UCF-Crime clips
    # (2026-11-26): two consecutive scores >= 0.84 was the only setting with no false
    # alarm on any normal clip at either sampling phase (2-3 of 6 crimes alerted).
    # alert_min_gap_s: the two scores must be >= 0.5 s apart. Without it, the immediate
    # re-classification when a camera escalates counted one spike twice (3 false alarms
    # in 13 live runs, all one normal clip); replaying those runs with it gave 0.
    "threat": {"warm": 0.25, "hot": 0.5, "hysteresis": 0.08, "half_life_s": 3.0,
               "alert": 0.84, "alert_consecutive": 2, "alert_min_gap_s": 0.5,
               "alert_cooldown_s": 8.0},
    "scheduler": {"max_inflight": 2, "max_batch": 8, "prefetch": True,
                  "shed_high": 0.85, "shed_low": 0.6, "shed_max": 6.0},
    "gpu": {"device": "auto", "pager": "lru", "vram_budget_mb": 3000,
            "pin_host_memory": True, "idle_evict_s": 15.0},
    "models": {
        "detector": {"weights": "models/yolo11n.pt", "imgsz": 640, "conf": 0.35, "max_det": 50},
        "classifier": {
            "hf_id": "microsoft/xclip-base-patch32",
            "frames": 8,
            "clip_seconds": 1.6,
            # The crime score compares the best crime prompt with the best normal prompt:
            # 0.5 means undecided. Scores below the floor add no threat. Calibrated with
            # scripts/calibrate.py: on normal UCF-Crime footage the median score is 0.34
            # and the 95th percentile 0.83; during crimes the median is 0.66.
            "crime_floor": 0.6,
            "prompts": {
                "normal": [
                    "people walking calmly on a street",
                    "an empty street or room where nothing is happening",
                    "people standing and talking calmly",
                    "cars driving normally on a road",
                    "people shopping calmly in a store",
                ],
                "fighting": ["people fighting and punching each other"],
                "assault": ["a person violently attacking another person"],
                "robbery": ["an armed robbery, a person threatening someone with a gun"],
                "shooting": ["a person firing a gun"],
                "shoplifting": ["a person stealing items in a store and hiding them"],
                "burglary": ["a person breaking into a building through a door or window"],
                "vandalism": ["a person smashing and vandalizing property"],
                "arson": ["a fire with flames and smoke"],
                "explosion": ["an explosion"],
                "road_accident": ["a car crash on a road"],
                "arrest": ["police officers arresting a person"],
            },
        },
    },
    "supervisor": {"check_period_s": 0.5, "heartbeat_timeout_s": 5.0,
                   "backoff_after": 5, "backoff_window_s": 30.0, "backoff_s": 5.0},
    "dashboard": {"enabled": True, "host": "0.0.0.0", "port": 8000, "mjpeg_fps": 8},
    # Per-role Linux scheduling controls (see srt/osctl.py). Empty = OS defaults.
    "os": {"camera": {}, "gpu": {}, "scheduler": {}, "dashboard": {}},
    "metrics": {"out_dir": "results/raw"},
}


def deep_merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def resolve(path):
    return path if os.path.isabs(path) else os.path.join(REPO_ROOT, path)


def load(path=None, overrides=None):
    cfg = DEFAULTS
    if path:
        with open(resolve(path)) as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    return deep_merge(cfg, overrides or {})

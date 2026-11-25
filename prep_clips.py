#!/usr/bin/env python3
"""
prep_clips.py — builds the demo clips + clips.csv from real UCF-Crime footage.

NO GPU NEEDED. This only calls ffmpeg and writes a CSV; it runs fine on CPU
in the same WSL Ubuntu you already set up in Step 1 (where ffmpeg is already
installed). Don't use Colab for this part - that's only relevant to Hamza's
detector pipeline, which already exists in the repo.

WHAT YOU NEED FIRST (per the PDF, Step 2):
  1. Downloaded UCF-Crime zip part(s) from the OFFICIAL CRCV page, containing
     the categories you need: Fighting, Assault, Robbery, Shoplifting,
     Stealing, Vandalism, plus Testing_Normal_Videos.
  2. The file "Temporal_Anomaly_Annotation_for_Testing_Videos.txt" - this is
     the official annotation file, listed on the same CRCV page as the
     videos. It does NOT cover normal videos (they have no crime to annotate).
  3. You've watched candidates and picked which exact files to use - this
     script can't do that part, since "clearly visible, not too dark or far"
     needs your eyes.

HOW TO USE:
  1. Set VIDEO_ROOT and ANNOTATION_FILE below to where you extracted things.
  2. Fill in ANOMALY_CLIPS and NORMAL_CLIPS with the files you picked.
  3. Run:  python3 prep_clips.py
  4. Check the printed annotation values against the real .txt file for at
     least one video before trusting the rest (see the printed warning).
  5. Spot-check 2-3 output clips actually play and look right before sending
     them - a silently-wrong clip wastes Thursday's tuning session.

Output: a clips/ folder of trimmed .mp4 files, and clips.csv next to it.
"""

import csv
import subprocess
from pathlib import Path

# ---------------------------------------------------------------------------
# EDIT THIS SECTION
# ---------------------------------------------------------------------------

# Where you extracted the UCF-Crime zip(s). The script searches recursively
# under this folder, so it's fine if videos ended up nested in subfolders
# like "Anomaly-Videos-Part-2/Fighting/".
VIDEO_ROOT = Path.home() / "ucf_crime_raw"

# Path to the official annotation file (testing videos only).
ANNOTATION_FILE = (VIDEO_ROOT / "Temporal_Anomaly_Annotation_For_Testing_Videos"/ "Txt_formate"/ "Temporal_Anomaly_Annotation.txt"
)


# Where trimmed clips + clips.csv get written.
OUTPUT_DIR = Path.home() / "suspicion-rt-clips"

# Seconds to start the clip BEFORE the annotated crime begins, so the crime
# happens quickly once the demo clip starts playing (per the PDF). Hamza's
# own worked example used ~4.5s, so 5s is a close, round default.
BUFFER_BEFORE_EVENT_S = 5

# Target length of each trimmed anomaly clip, in seconds (PDF says "~30 s").
CLIP_DURATION_S = 30

# One row per crime clip you picked: (original_video_filename, output_name)
# original_video_filename MUST exactly match a VideoName in the annotation
# file (including things like "_x264" if that's how it's listed there).
ANOMALY_CLIPS = [
    ("Assault011_x264.mp4", "assault_011.mp4"),
    ("Fighting018_x264.mp4", "fighting_018.mp4"),
    ("Robbery048_x264.mp4", "robbery_048.mp4"),
    ("Shoplifting001_x264.mp4", "shoplifting_001.mp4"),
    ("Stealing036_x264.mp4", "stealing_036.mp4"),
    ("Vandalism015_x264.mp4", "vandalism_015.mp4"),
]

# One row per normal clip: (original_video_filename, output_name, start_offset_s, duration_s)
# Normal testing videos aren't in the annotation file at all (nothing to
# detect), so you just pick a calm-looking starting point yourself -
# start_offset_s=0 is usually fine unless the very start of the file is odd.
NORMAL_CLIPS = [
    ("Normal_Videos_003_x264.mp4", "normal_003.mp4", 0, 30),
    ("Normal_Videos_006_x264.mp4", "normal_006.mp4", 0, 30),
    ("Normal_Videos_010_x264.mp4", "normal_010.mp4", 0, 30),
    ("Normal_Videos_014_x264.mp4", "normal_014.mp4", 0, 30),
    ("Normal_Videos_015_x264.mp4", "normal_015.mp4", 0, 30),
]

# ---------------------------------------------------------------------------
# Implementation - shouldn't need to edit below this line
# ---------------------------------------------------------------------------


def find_video(filename: str) -> Path:
    matches = list(VIDEO_ROOT.rglob(filename))
    if not matches:
        raise FileNotFoundError(
            f"Could not find '{filename}' anywhere under {VIDEO_ROOT}. "
            f"Check the exact filename (case matters) and that it's extracted."
        )
    if len(matches) > 1:
        print(f"  [warn] multiple files named '{filename}' found, using the first: {matches[0]}")
    return matches[0]


def parse_annotation_file(path: Path) -> dict:
    """
    Official UCF-Crime testing annotation format, one line per anomalous
    video, whitespace-separated:
        VideoName  Category  StartFrame1  EndFrame1  StartFrame2  EndFrame2
    A second pair of -1 -1 means there's no second anomalous interval in
    that video. This does NOT include normal videos.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Annotation file not found at {path}. Did you download "
            f"'Temporal_Anomaly_Annotation_for_Testing_Videos.txt' from the "
            f"official CRCV page?"
        )
    rows = {}
    with open(path) as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 6:
                print(f"  [warn] line {line_num} in annotation file has an unexpected "
                      f"number of fields, skipping: {line!r}")
                continue
            name, category = parts[0], parts[1]
            try:
                s1, e1, s2, e2 = (int(x) for x in parts[2:6])
            except ValueError:
                print(f"  [warn] line {line_num} has non-numeric frame values, skipping: {line!r}")
                continue
            rows[name] = {"category": category, "s1": s1, "e1": e1, "s2": s2, "e2": e2}
    return rows


def run_ffmpeg(src: Path, dst: Path, start_s: float, duration_s: float):
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start_s:.2f}",
        "-i", str(src),
        "-t", f"{duration_s:.2f}",
        "-c:v", "libx264",
        "-an",
        str(dst),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not dst.exists() or dst.stat().st_size == 0:
        print(f"  [FFMPEG ERROR] failed to create {dst.name}")
        print(result.stderr[-800:])
        return False
    return True


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    clips_dir = OUTPUT_DIR / "clips"
    clips_dir.mkdir(exist_ok=True)
    csv_path = OUTPUT_DIR / "clips.csv"

    print(f"Reading annotation file: {ANNOTATION_FILE}")
    annotations = parse_annotation_file(ANNOTATION_FILE)
    print(f"  loaded {len(annotations)} annotated videos\n")

    csv_rows = []

    # --- Anomaly clips ---
    for original_name, output_name in ANOMALY_CLIPS:
        print(f"[anomaly] {original_name} -> {output_name}")
        ann = annotations.get(original_name)
        if ann is None:
            print(f"  [ERROR] '{original_name}' not found in the annotation file. "
                  f"Check the exact spelling against the .txt file. Skipping.\n")
            continue

        event_start_abs = ann["s1"] / 30.0
        event_end_abs = ann["e1"] / 30.0
        print(f"  parsed: category={ann['category']}  "
              f"event={event_start_abs:.1f}s-{event_end_abs:.1f}s (frames {ann['s1']}-{ann['e1']})"
              + (f"  [also has a 2nd interval: frames {ann['s2']}-{ann['e2']}, not used here]"
                 if ann["s2"] != -1 else ""))
        print(f"  >>> open the annotation file yourself and confirm this matches "
              f"the row for {original_name} before trusting it <<<")

        trim_start_s = max(0.0, event_start_abs - BUFFER_BEFORE_EVENT_S)
        event_start_rel = event_start_abs - trim_start_s
        event_end_rel = event_end_abs - trim_start_s

        if event_end_rel > CLIP_DURATION_S:
            print(f"  [WARNING] the crime (ends at {event_end_rel:.1f}s into the clip) "
                  f"runs past the {CLIP_DURATION_S}s clip length - it will be CUT OFF. "
                  f"Lower BUFFER_BEFORE_EVENT_S or raise CLIP_DURATION_S for this video.")

        src = find_video(original_name)
        dst = clips_dir / output_name
        ok = run_ffmpeg(src, dst, trim_start_s, CLIP_DURATION_S)
        if ok:
            print(f"  wrote {dst}  (trim_start={trim_start_s:.1f}s)\n")
            csv_rows.append({
                "file": output_name,
                "category": ann["category"],
                "original_video": original_name,
                "trim_start_s": round(trim_start_s, 1),
                "event_start_s": round(event_start_rel, 1),
                "event_end_s": round(event_end_rel, 1),
            })
        else:
            print()

    # --- Normal clips ---
    for original_name, output_name, start_offset_s, duration_s in NORMAL_CLIPS:
        print(f"[normal]   {original_name} -> {output_name}")
        src = find_video(original_name)
        dst = clips_dir / output_name
        ok = run_ffmpeg(src, dst, start_offset_s, duration_s)
        if ok:
            print(f"  wrote {dst}\n")
            csv_rows.append({
                "file": output_name,
                "category": "Normal",
                "original_video": original_name,
                "trim_start_s": start_offset_s,
                "event_start_s": "",
                "event_end_s": "",
            })
        else:
            print()

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["file", "category", "original_video", "trim_start_s",
                        "event_start_s", "event_end_s"],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"\nDone: {len(csv_rows)} clip(s) written to {clips_dir}")
    print(f"clips.csv written to {csv_path}")
    print("\nBefore sending to Hamza:")
    print("  - play 2-3 output clips (e.g. `ffplay clips/fighting_003.mp4`) and confirm")
    print("    the crime is actually visible inside the trimmed window")
    print("  - open clips.csv and sanity-check the event_start_s/event_end_s numbers")
    print("    against what you saw while watching")


if __name__ == "__main__":
    main()

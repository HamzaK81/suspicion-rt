# Interim demo runbook (about 8 minutes)

## Before you present

1. Close everything else that uses WSL memory or the GPU (the JARVIS services, games, browsers with many tabs). Make sure the real clips are unpacked: `python3 -m zipfile -e data/ucf_crime_clips.zip data/videos/ucf/`.
2. Start the runtime **2 minutes early**, because loading the models takes 15–35 s:
   ```bash
   bash scripts/wsl_run.sh python -m srt.run --config configs/demo.yaml
   ```
3. Open http://localhost:8000. Wait until the header says `cuda:0 · running` and the tiles show WARM/COLD levels.
4. Have `results/figures/bench-interim.png` open in another tab as a backup in case the live demo fails.

## Script

| # | Say | Do | What the audience sees |
|---|---|---|---|
| 1 | "Six cameras, one laptop GPU with 6 GB. Every camera is its own process; frames reach the GPU process through shared memory and are never copied or pickled." | Point at the process table. | One process per camera, plus gpu, scheduler and dashboard, each with its PID, heartbeat and context-switch counts. |
| 2 | "Cheap models decide where the expensive ones look. A motion filter on the CPU, a detector on the GPU, and a video classifier only on suspicious cameras." | Point at a COLD tile vs a WARM tile. | Cold cameras get about 0.4 detections/s, warm ones 5/s. |
| 3 | "Now crimes start on every camera at once: the worst case for the GPU." | Click **Surge**. | Tiles turn HOT. GPU busy climbs and shedding kicks in (×2+). Hot cameras keep ~250 ms p99 latency. Alerts appear on **mall** (shoplifting) and **shop-counter** (robbery) within a few seconds; vandalism and car-park may or may not. The **street** camera (motorbike theft) is a known miss. Say so: "the zero-shot model misses some crimes. We measured that, and it's the part we improve next. The runtime around it is what we built." |
| 4 | "The classifier wasn't in GPU memory. The scheduler saw the threat rising and paged it in before the first clip was ready: a prefetch." | Scroll to GPU memory. | The classifier shows VRAM, and its prefetch hits and load time (~260 ms). |
| 5 | "Here is what a normal pipeline does with the same models and the same GPU." | Click **Naive baseline**. | The queue grows into the hundreds, latency climbs to seconds (shaded area on the chart), classifications drop to 0. |
| 6 | Switch back. "Same hardware, same models. Only the scheduling changed." | Click **Content-aware**. | The queue drains and latency recovers within seconds. |
| 7 | "Processes crash. The supervisor notices from missing heartbeats and restarts just that process; everything else keeps running." | Click **kill** on a camera, then on `gpu`. | The camera tile freezes then resumes; its restart count goes up. Killing the GPU worker pauses analysis for ~25–30 s while the models reload (the scheduler log says "GPU worker down", then "ready"); cameras and dashboard keep running. |
| 8 | Show the benchmark figure. "Latency and view age as cameras are added: naive vs content-aware." | Open the figure. | Three small charts. |

## What is not done yet (say it before they ask)

- Thresholds are uncalibrated: the classifier is zero-shot, and calibration on labelled UCF-Crime clips comes next.
- The Linux scheduling experiments (`SCHED_FIFO`, CPU pinning, cgroups) are wired in (`os:` in the config) but not measured yet.
- The three stress generations (surge, hostile host, stream failures) and the full trial matrix are for the final paper.

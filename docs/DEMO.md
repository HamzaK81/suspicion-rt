# Interim demo runbook (about 8 minutes)

Checked end to end in a live dry run on 2026-11-26 (6 cameras, real UCF-Crime clips), then re-checked the alerts after the false-alarm fix. The numbers below are what those runs showed.

## Before you present

1. Close everything else that uses WSL memory or the GPU (the JARVIS services, games, browsers with many tabs). Make sure the real clips are unpacked: `python3 -m zipfile -e data/ucf_crime_clips.zip data/videos/ucf/`.
2. Start the runtime **2 minutes early**, because loading the models takes 25–35 s:
   ```bash
   bash scripts/wsl_run.sh python -m srt.run --config configs/demo.yaml
   ```
3. Open http://localhost:8000. Wait until the header says `cuda:0 · running` and the tiles show WARM/COLD levels.
4. Have `results/figures/bench-ucf.png` open in another tab, for step 8 and as a backup in case the live demo fails.

## Script

| # | Say | Do | What the audience sees |
|---|---|---|---|
| 1 | "Six cameras, one laptop GPU with 6 GB. Every camera is its own process; frames reach the GPU process through shared memory and are never copied or pickled." | Point at the process table. | One process per camera, plus gpu, scheduler and dashboard, each with its PID, heartbeat and context-switch counts. |
| 2 | "Cheap models decide where the expensive ones look. A motion filter on the CPU, a detector on the GPU, and a video classifier only on suspicious cameras." | Point at a COLD tile vs a WARM tile. | Cameras with ordinary movement sit WARM at about 5 detections/s; quiet ones (night-entrance, balcony) sit COLD at under 1/s. |
| 3 | "Now crimes start on every camera at once: the worst case for the GPU." | Click **Surge**. | Most tiles turn HOT. GPU busy climbs to ~95% and shedding kicks in (up to ×6), yet overall p99 latency stays under ~200 ms. Alerts appear on **mall** (shoplifting, ~4 s after the clip starts) and **shop-counter** (the robbery clip; the model labels it "burglary", ~10 s, so keep talking). The other four don't alert: **street** (motorbike theft) and **balcony** (assault) are known misses, and night-entrance (vandalism) and car-park didn't alert in the dry run either. Say so: "the zero-shot model misses some crimes. We measured that, and it's the part we improve next. The runtime around it is what we built." |
| 4 | "The classifier isn't kept in GPU memory. As soon as a camera looked suspicious, the scheduler paged it in before the first request needed it: a prefetch." | Scroll to GPU memory. | Classifier row: in VRAM, prefetch 1/1 hit, 0 faults, load ~140 ms. (The prefetch happens right after startup, when the first camera turns WARM, not at the surge.) |
| 5 | "Here is what a normal pipeline does with the same models and the same GPU: every camera, every model, at a fixed rate, first come first served." | Click **Naive baseline**. | Every camera jumps to 10 detections/s whatever it shows. The queue sits at 10–20 instead of 0, p99 latency roughly triples (~540 ms vs ~170 ms), and about 40% of deadlines are missed (shaded area on the chart). At 6 cameras it degrades rather than collapses; the figure in step 8 shows it collapsing at 8. |
| 6 | Switch back. "Same hardware, same models. Only the scheduling changed." | Click **Content-aware**. | The queue drains to 0 within ~2 s; the rolling latency numbers recover over ~10 s. |
| 7 | "Processes crash. The supervisor notices from missing heartbeats and restarts just that process; everything else keeps running." | Click **Kill camera process** on a tile, then **kill** on the `gpu` row of the process table. | The camera is back within ~2 s with a new PID and restart count 1. Killing the GPU worker pauses analysis for ~30 s while the models reload (the scheduler log says "GPU worker down", then "ready"); all cameras and the dashboard keep running. |
| 8 | Show the benchmark figure. "Real UCF-Crime clips, 2 to 8 cameras, 3 trials each." | Open `results/figures/bench-ucf.png`. | Four small charts. Detection latency: content-aware stays at 0.2–0.3 s while naive climbs to 2.4 s, and at 8 cameras it meets 100% of deadlines vs 0%. Median view age of crime cameras: about 5× fresher at 8 cameras. Worst-case (p99) view age: content-aware is **worse**. Say it (see below). |

## What is not done yet (say it before they ask)

- **The classifier is the weak part.** It is zero-shot (no training on our data). Calibrated on the 11 clips (alert on 2 consecutive scores ≥ 0.84), it separates crime from normal only moderately (AUC 0.65): it catches robbery and shoplifting, sometimes vandalism, and misses stealing and assault. Fine-tuning it is future work; the runtime does not depend on it.
- **False alarms** (if asked). The first dry run showed shop-counter's normal clip raising "explosion" alerts: escalating a camera re-classifies it ~0.1 s later on almost the same frames, so one spike counted as the 2 consecutive scores an alert needs. The two scores must now be at least 0.5 s apart. Replaying 13 runs: false alarms went from 3 to 0, and alerts come ~3.5 s later. A 4-minute run after the fix had 0 false alarms.
- **Worst-case freshness.** A crime camera the system hasn't flagged yet can go several seconds stale under load (during the surge, street and night-entrance stayed COLD). Its p99 view age is worse than naive at 4+ cameras. The fix is to shed the expensive classifier rather than the detector when the GPU is busy; it is the first experiment for the final paper.
- The Linux scheduling experiments (`SCHED_FIFO`, CPU pinning, cgroups) are wired in (`os:` in the config) but not measured yet.
- The three stress generations (surge, hostile host, stream failures) and the full factorial trials are for the final paper.

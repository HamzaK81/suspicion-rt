# suspicion-rt

A content-aware runtime for real-time, multi-model crime detection on a single consumer GPU.

Operating Systems course project. Research question: *how can a multi-model AI pipeline be designed to autonomously detect criminal activity from surveillance camera feeds in real time?*

The models are the workload. The contribution is the runtime around them, which manages the pipeline the way an OS manages processes: it schedules the GPU, pages models in and out of VRAM, moves frames between processes without copying, and restarts processes that fail.

## Architecture

```
 camera processes (1 per feed)        GPU worker (only process using CUDA)
 ┌──────────────────────┐            ┌──────────────────────────────────┐
 │ decode, pace to real │  frame bus │ stage 1: YOLO11n detector (wired) │
 │ time, letterbox,     │──────────▶│ stage 2: X-CLIP zero-shot crime  │
 │ stage-0 motion gate  │ shared mem │          classifier (paged)       │
 └──────────────────────┘  seqlock   │ GPU pager: VRAM budget, LRU,      │
            ▲              per slot  │ pinned host copies, prefetch      │
            │ trigger                └──────────────▲──────────┬─────────┘
            │                          job ring     │          │ result ring
 ┌──────────┴───────────┐  (SPSC, shared memory)    │          ▼
 │ dashboard (FastAPI)  │◀── seqlock snapshot ──┌───┴──────────────────┐
 │ reads shm only       │                       │ scheduler            │
 └──────────────────────┘── control ring ──────▶│ threat → level →     │
                                                │ rate + deadline, EDF │
 supervisor: creates shared memory, spawns      │ batching, gating,    │
 everything, restarts dead or hung processes    │ shedding, prefetch   │
 (heartbeats in a shared process table)         └──────────────────────┘
```

| Subsystem | File | OS concepts |
|---|---|---|
| Frame bus | `srt/framebus.py` | POSIX shared memory, zero-copy IPC, single-writer ring, per-slot seqlock |
| Job/result rings | `srt/ipc.py` | lock-free SPSC queues (io_uring-style), seqlock snapshot, crash-safe IPC |
| GPU pager | `srt/pager.py` | demand paging, LRU/FIFO replacement, prefetching, pinned (page-locked) memory, wired pages |
| Scheduler | `srt/scheduler.py` | priority levels with boost/decay (MLFQ-like), EDF deadlines, batching, starvation freedom, load shedding, late binding |
| Supervisor | `srt/run.py`, `srt/proctable.py` | process lifecycle, heartbeats, hung-process detection, crash-loop backoff, `PR_SET_PDEATHSIG` |
| OS controls | `srt/osctl.py` | CPU affinity, nice, `SCHED_FIFO`, `/proc` context-switch and page-fault counters |
| Models | `srt/models.py`, `srt/camera.py` | stage 0 motion gate (CPU), stage 1 YOLO11n, stage 2 X-CLIP zero-shot |

**Policies.** `content` is the runtime described above. `naive` is the baseline: every camera is analysed at a fixed rate by every model, requests are served first-in first-out, and all models stay resident. Both share the same models, batching, IPC and GPU worker, so differences come from scheduling and memory management alone.

## Setup (Ubuntu on WSL2, once per laptop)

```bash
bash scripts/setup_wsl.sh                       # venv in ~/.venvs/suspicion-rt, installs PyTorch etc.
bash scripts/wsl_run.sh python scripts/fetch_models.py      # YOLO11n (5 MB) + X-CLIP (~750 MB)
bash scripts/wsl_run.sh python scripts/make_dev_videos.py   # synthetic test clips (configs/dev.yaml)
python3 -m zipfile -e data/ucf_crime_clips.zip data/videos/ucf/    # real UCF-Crime clips (configs/demo.yaml)
```

`configs/demo.yaml` uses 11 trimmed UCF-Crime testing clips (prepared with `scripts/prep_clips.py`; event times in `data/videos/ucf/clips.csv`). `configs/dev.yaml` uses the synthetic clips. Without an NVIDIA GPU everything runs on the CPU, slowly.

## Run

```bash
bash scripts/wsl_run.sh python -m srt.run --config configs/demo.yaml
```

Open http://localhost:8000. From the dashboard you can:
- switch between the naive and content-aware policies
- **Show a crime…**: play a chosen crime clip on one camera and follow it in a focus panel that shows each identification stage live (motion filter, detector, threat level, classifier, alert), with a chart of threat and crime score against the annotated crime time. Clicking any camera image opens it there too.
- play a crime clip on one camera (tile button), or on all cameras at once (surge)
- kill any process and watch the supervisor restart it

Useful flags:
- `--policy naive|content` and `--cameras N` (cycles through the configured feeds)
- `--duration S` and `--surge-at T` (repeatable): the clock starts once the models are loaded
- `--no-dashboard`
- `--set gpu.vram_budget_mb=800` to override any config value

## Measure

```bash
bash scripts/wsl_run.sh python scripts/bench.py --cameras 2 4 6 8 --policies naive content --duration 40 --surge-at 10 25
bash scripts/wsl_run.sh python scripts/plot.py results/bench-<timestamp>.json
bash scripts/wsl_run.sh python scripts/summarize.py results/raw/<run-folder>
bash scripts/wsl_run.sh python scripts/bench_transfer.py     # cost of a model page fault (pinned vs pageable)
bash scripts/wsl_run.sh python scripts/calibrate.py          # classifier scores on labelled clips -> alert thresholds
```

**Motion gate on real CCTV (2026-11-26).** The first real-clip benchmark (`results/bench-ucf-before-motion-fix.*`) showed cameras with a crime were *staler* under content-aware than naive (view age p99 ~3.5 s vs 0.5–1 s). The cause: UCF-Crime footage, like most CCTV, is recorded at a low frame rate and re-encoded at 30 fps, so consecutive frames are usually identical and the consecutive-frame motion score was 0 (median 0.0000 even during fights). The motion gate therefore kept those cameras cold. `camera.MotionGate` compares against the frame 0.2 s earlier and holds the peak for ~0.5 s. With it, 83% of crime frames register motion (from ~0%), and the gate thresholds were re-set from the measured distributions.

**Classifier calibration (2026-11-26, 11 clips).** The zero-shot X-CLIP score separates crime from normal windows only moderately (AUC 0.65; 0.67 with "CCTV footage of…" prompts). It often reacts to the *scene* (a shop looks like shoplifting) rather than the action. The chosen rule is 2 consecutive scores ≥ 0.84, at least 0.5 s apart. It had no false alarm on any normal clip at either sampling phase and caught 2–3 of 6 crimes (robbery, shoplifting, vandalism; it missed the motorbike theft and the assault). The "0.5 s apart" part was added after a live dry run: when a camera escalates, the scheduler re-classifies it ~0.1 s later on almost the same frames, so one spike counted as two scores. That produced 3 false alarms in 13 live runs, all "explosion" on one normal shop clip. Replaying those runs with the gap gave 0 false alarms, while 32 of the 38 caught crime episodes were still caught, about 3.5 s later. Improving the model (fine-tuning on the UCF-Crime training split, or a VLM verifier) is future work; the runtime does not depend on it.

The first benchmark (`results/figures/bench-interim.png`, 1 trial per point, synthetic clips) was taken before two fixes: waking cold cameras on strong motion, and warming up every detector batch size. Re-run it before quoting numbers.

Each run writes to `results/raw/<run>/`:

| File | Contents |
|---|---|
| `requests.csv` | one row per detection/classification request, with every timestamp (capture → created → dispatched → GPU start/end → received) and its status |
| `view_age.csv` | each camera's view age (how old its newest analysed frame is), sampled every 100 ms |
| `alerts.csv` | alerts, including whether an event clip was actually playing (ground truth) |
| `classifications.csv` | every classifier output, for calibrating thresholds on labelled clips |
| `scheduler_log.csv`, `supervisor_log.csv` | level changes, prefetches, restarts |

## Tests

```bash
bash scripts/wsl_run.sh python tests/test_ipc.py      # shared-memory rings, seqlock, frame bus
bash scripts/wsl_run.sh python tests/test_pager.py    # page-in/out keeps weights bit-exact (needs CUDA)
bash scripts/wsl_run.sh python tests/test_motion.py   # motion gate works on CCTV footage with duplicated frames
```

## Team split

| Person | Owns | Paper sections |
|---|---|---|
| 1 | scheduler, load shedding, supervisor, Linux scheduling experiments (`SCHED_FIFO`, affinity, cgroups) | scheduling results |
| 2 | frame bus, rings, GPU pager, prefetch vs LRU experiments | memory and IPC results |
| 3 | models and thresholds, UCF-Crime clips and calibration, stress workloads, benchmarks | accuracy, workload, evaluation setup |

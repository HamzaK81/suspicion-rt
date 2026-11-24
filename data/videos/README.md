# Videos

Video files in this folder are not committed (see `.gitignore`). Everyone keeps their own copy.

## Development clips

`python scripts/make_dev_videos.py` creates synthetic `dev_*.mp4` clips from the sample photos bundled with Ultralytics. They exist only to test the runtime. Don't report results measured on them.

## Real clips for the demo and the paper

Download these from the official UCF-Crime dataset page (Sultani et al., CVPR 2018, University of Central Florida CRCV), not from mirrors, so the paper can cite where the data came from.

Suggested set, about 10 clips:

| Role | UCF-Crime category | How many |
|---|---|---|
| Normal footage that loops on each camera | `Normal_Videos_*` (testing split) | 4–6 |
| Event clips | Fighting, Assault, Robbery, Shoplifting, Stealing, Vandalism | 4–6 |

Prefer clips from the **testing split**: those have temporal annotations (the frame where the crime starts and ends), which the paper's "alert before the crime ends" metric needs.

Name them so it's clear what they are, for example `normal_street_01.mp4` or `fighting_007.mp4`. Then point the cameras in `configs/demo.yaml` at them.

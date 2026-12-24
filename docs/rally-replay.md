# End-to-end rally replay

Run [analyze_rally.sh](../benchmarks/trajectory/physlift/hybrid/analyze_rally.sh)
from a checkout on the prepared CUDA host. It takes one fixed, level, behind-baseline
16:9 recording and a new run directory. It processes the whole input. Extract an
excerpt first if only part of a match is needed.

```sh
cargo build --locked --release --manifest-path rust/shot-model/Cargo.toml
CUDA_VISIBLE_DEVICES=0 bash benchmarks/trajectory/physlift/hybrid/analyze_rally.sh \
  /path/to/video.mp4 /path/to/new-run
```

Open `analysis/replay.mp4`. The left panel shows the latest displayed shot and
the recent history for each side. Speed is the mean over the supported incoming
flight in km/h. The right panel accumulates bounce positions and indicates whether
the current fit has one or two arcs. A one-arc estimate cannot confirm a bounce.
The trail uses projected fitted positions. Near and far refer to the camera.

## Inputs and dependencies

This is an offline research runner for the existing sc4 environment. Model
weights and upstream repositories are separate from the Git history. Use a
full clone with the `benchmark/live-play` history. The launcher extracts its
capture helpers at `5c79b505` into the run directory. On a staged checkout set
`RALLY_HELPERS` to the absolute path of that revision's
`benchmarks/trajectory/rally-tagger` directory. Only the capture and scoring
helpers are needed from that tree.

- Use the Python environment, pinned WASB and YOLO assets and both impact
  rankers listed in the launcher. Override Python with `RALLY_PYTHON`.
  The interpreter also needs GeoCalib, Kornia, NumPy, SciPy, OpenCV, Pillow,
  PyTorch, torchvision and Ultralytics. Provide FFmpeg and ffprobe on PATH.
- Follow the [court setup](../README.md#fixed-camera-court-calibration) for TEXflip and
  LETR. Place GeoCalib under `data/calibration-models/GeoCalib` or install it,
  and provide `data/calibration-models/hub/geocalib/pinhole.tar`.
- Supply the [frozen event package](../benchmarks/trajectory/physlift/hybrid/hand_toss.sha256)
  via `HAND_TOSS_MODEL` and the [targeted Stage 2 checkpoint](../benchmarks/trajectory/physlift/hybrid/stage2.sha256)
  via `STAGE2_MODEL` if they are outside their default locations. Use absolute
  paths. The launcher checks both manifests before processing video.

## Data flow

1. Encode the source at 1920×1088, preserving frame timing and optional audio.
   Fit TEXflip segments and GeoCalib intrinsics with the vp-segments solver.
   Calibration rejection stops the run. The capture step validates the video
   hash, converts world-to-camera translation to camera center, and checks
   court paint. This path assumes pinhole footage without lens distortion.
2. Capture full-frame WASB candidates, native motion, 30 Hz player poses,
   a distant-court crop when geometry permits, and four step-2 tiles.
   The frozen hand_toss ensemble uses the anchor, competing tracklets and
   player activity. `hits/match.json` contains scored peaks and detector calls.
3. Compute the edit independently. Peaks at or above 0.40 protect 2.0 s before
   and 2.2 s after. Keep gaps up to 2.5 s including edges. An empty stream
   preserves the recording. Each hit at or above 0.86 starts a shot window,
   ending at the next hit, the clip end or 3.5 s, whichever comes first.
4. The [adapter](../snufspin/rally_pipeline.py) takes up to three linked
   multiscale paths and the motion-ranked anchor. It converts observations
   to shot-relative time and runs the same Rust Stage 2 solver on each.
   It checks launch geometry, requires four supported samples and median
   reprojection error within 12 px at 1920 width, then ranks by inlier
   count and median error. These are engineering heuristics. The fitter
   uses the checkpoint's midpoint prior and can return a single spline.
5. Infer the hitting side from incoming world-X motion. Apply the existing
   [classification rules](../snufspin/shot_classification.py) to player poses
   and the preceding opponent flight. The default assumes right-handed
   players. Omit numeric spin and spin-derived style at either ODE spin bound.
   Retain raw detections when a fit is unsupported or marked for review.
6. The [renderer](../snufspin/rally_render.py) samples source frames at
   30 fps inside the kept ranges and draws the overlay at the corresponding
   source timestamps. Audio uses the same edit grid at 48 kHz. Output is a
   1600×900 H.264 MP4 with AAC when the input has audio.

In `analysis/events.jsonl`, `detector_hits` preserves all high-threshold
events, `hits` lists the displayed subset and `keep_s` records source edit
intervals. Join `shots.jsonl` to `physics.jsonl` by ID. The input camera is
the paint-checked camera. Candidate-level inputs and solver results remain in
`candidates.jsonl` and `fits.jsonl`. Keep the normalized video and capture
files for reruns of the analysis step. The run directory also holds temporary
model inputs and intermediate tracks.

## Development replay

Four automatic calibration runs used G1 and G2 from the [pinned match plan](../benchmarks/trajectory/physlift/hybrid/blind/end-plan.json)
and the first 100 seconds of [001.mp4](https://huggingface.co/datasets/BrianGuo/Tennis_Data/blob/85cab057a56de0e45282c6ce875fbbeda194edca/001.mp4)
and [002.mp4](https://huggingface.co/datasets/BrianGuo/Tennis_Data/blob/85cab057a56de0e45282c6ce875fbbeda194edca/002.mp4).
The latter two already have graphics embedded in the footage.

| Clip | Input s | Detector hits | Displayed ODE | Displayed spline |
| --- | ---: | ---: | ---: | ---: |
| G1 | 75 | 26 | 12 | 11 |
| G2 | 75 | 12 | 9 | 2 |
| B1 | 100 | 13 | 7 | 5 |
| B2 | 100 | 20 | 13 | 4 |

These are replay counts on previously seen footage. They do not establish
accuracy for contact timing, attribution, speed, landing, spin or shot labels.

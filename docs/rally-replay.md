# End-to-end rally replay

Run the CLI from the project root on a CUDA host. It takes one fixed, level, behind-baseline
16:9 recording and a new run directory. It processes the whole input. Extract an
excerpt first if only part of a match is needed.

```sh
cargo build --locked --release --manifest-path rust/shot-model/Cargo.toml
CUDA_VISIBLE_DEVICES=0 python -m snufspin analyze-rally \
  /path/to/video.mp4 --output /path/to/new-run
```

For mild radial distortion, add `--radial` to the command above. This uses
[GeoCalib’s distorted checkpoint](https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-distorted.tar)
at `data/calibration-models/hub/geocalib/distorted.tar` in place of the pinhole
checkpoint. The launcher keeps the normalized source and its calibration as
`raw/match/distorted.mp4` and `distorted.json`. It then [rectifies the clip](../snufspin/rally/rectify_rally.py)
with FFmpeg, preserves audio and checks the frame clock. All detectors and
rendering use the rectified `clip.mp4` and its matching `camera.json`. This
requires an extra encode and supports one radial coefficient with square pixels.
Strong fisheye distortion is outside this model.

### Choose racket hands

Everyone defaults to right-handed. Add `--pick-hands` to the command above to pause
after tracking. Open the printed `players.jpg` path. Each card shows a tracked
player, their ID and a timestamp. Type `left` for a lefty and press Enter to
keep each other player's displayed setting. Only confidently identified
players get cards. The image stays in the run directory.

For unattended use, add `--player-hand near-2=left` for one doubles player.
Repeat the flag for each exception. A player setting overrides `--near-hand left`
or `--far-hand left`. Near means X=0 and far means X=23.77 m, regardless of
camera orientation. These settings apply to this recording. Split the recording
at end changes so a setting does not transfer to an opponent.

During a doubles overlap, the tracker marks both slots `identity_uncertain`.
After separation it checks appearance and court motion. When the match is
ambiguous, individual movement stats and shot attribution stay withheld on
that half for the rest of the recording. Ball measurements can still be shown.
See the [classifier notes](../benchmarks/recovery/selector.md#shot-classification).

### Review the result

Open `analysis/replay.mp4`. The left panel shows the latest displayed shot and
the recent history for each side. Speed is the mean over the supported incoming
flight in km/h. The right panel accumulates bounce positions and indicates whether
the current fit has one or two arcs. A one-arc estimate cannot confirm a bounce.
The trail uses projected fitted positions. Near and far refer to the camera.

## Inputs and dependencies

The [runtime](../snufspin/rally/) runs offline from a source snapshot.
It needs neither Git history nor the benchmark directories. Model files,
third-party source and the compiled Rust binary are separate assets.
Run `python -m snufspin analyze-rally --help` for defaults. Command-line
paths take precedence over environment variables.

| Option | Environment variable | Contents |
|---|---|---|
| `--upstream` | `RALLY_UPSTREAM` | Directory containing the pinned WASB source at `wasb/src` and Tennis weights at `fpfilter/pretrained_weights/wasb_tennis_best.pth.tar` |
| `--pose` | `RALLY_POSE` | YOLO11m pose checkpoint |
| `--impact` | `RALLY_IMPACT` | Directory containing `native/rank.pt` and `rank/rank.pt` |
| `--events` | `HAND_TOSS_MODEL` | [Frozen event package](../snufspin/rally/hand_toss.sha256) |
| `--stage2` | `STAGE2_MODEL` | [Stage 2 checkpoint](../snufspin/rally/stage2.sha256) |
| `--binary` | `RALLY_BINARY` | Release build of `snufspin-shot` |
| `--geocalib` | `RALLY_GEOCALIB` | GeoCalib weights matching the selected pinhole or radial model |

- Use the dependencies for WASB and pose inference in one environment.
  Include GeoCalib, Kornia, NumPy, SciPy, OpenCV, Pillow, PyTorch,
  torchvision and Ultralytics. Provide FFmpeg and ffprobe on PATH.
- Follow the [court setup](../README.md#fixed-camera-court-calibration) for TEXflip and
  LETR. Place GeoCalib under `data/calibration-models/GeoCalib` or install it.
- The [legacy launcher](../benchmarks/trajectory/physlift/hybrid/analyze_rally.sh)
  preserves the prepared host's paths and positional output argument.
  It delegates to the CLI using the interpreter selected by `RALLY_PYTHON`.

## Data flow

1. Encode the source at 1920×1088, preserving frame timing and optional audio.
   Fit TEXflip segments and GeoCalib intrinsics with the vp-segments solver
   and [automatic paint refinement](architecture.md#automatic-court-refinement).
   Calibration rejection stops the run. The capture step validates the video
   hash and converts world-to-camera translation to camera center.
   It preserves the accepted pose and intrinsics through track association.
2. Capture full-frame WASB candidates, native motion, 30 Hz player poses,
   a distant-court crop when geometry permits, and four step-2 tiles.
   The frozen hand_toss ensemble uses the anchor, competing tracklets and
   player activity. `hits/match.json` contains scored peaks and detector calls.
3. Compute the edit independently. Peaks at or above 0.40 protect 2.0 s before
   and 2.2 s after. Keep gaps up to 2.5 s including edges. An empty stream
   preserves the recording. Each hit at or above 0.86 starts a shot window,
   ending at the next contact, a detected net strike, the clip end or 3.5 s,
   whichever comes first. Take the first net peak ≥0.50 at least 80 ms after
   contact. A net stop cuts off the input before fitting and disables landing
   and spin. There is no model for the trajectory after striking the net.

   Recover at most one additional peak ≥0.70 inside a gap over 2.2 s and at
   most 3.5 s. Both adjacent intervals must be 0.35–2.2 s, with no intervening
   net call. The strongest eligible peak must leave 0.4–2.2 s on each side.
   This heuristic preserves original detector IDs and never changes the edit.

   [Check point openers](../snufspin/serve_opening.py) at recording start,
   after a gap over 3.5 s or after a net stop. Evaluate alternative windows
   through the same Stage 2 batch. A peak in [0.65, 0.86) needs live
   probability ≥0.90 at that peak. Exports without `hit_live` cannot
   promote a weak peak. For a high-confidence opening peak, also check
   weaker departure peaks 0.7–1.8 s later before the next hit or net.
   Intersect observed rays with the vertical plane at the server's baseline.
   Require a rising and falling quadratic with estimated initial upward
   speed below 35 km/h and apex at least 2.4 m. The later peak sets contact
   time. A missing departure peak or missing toss measurements leave the
   original call unchanged.

   Both paths require a matched player and overhead motion from either wrist.
   Allow 2.2 m on either side of the baseline, extending only the region
   behind the far baseline to 4 m for ankle projection error. Missing pose
   evidence still blocks rescue. Confirm with a supported flight
   starting at least 2.1 m high and crossing the net at a mean incoming
   speed of at least 50 km/h, or a net event 80–1,100 ms after contact.
   Confirming a net fault does not override speed or spin abstention.
   These limits are heuristics for fixed behind-baseline cameras.
4. The [adapter](../snufspin/rally_pipeline.py) takes up to three linked
   multiscale paths and the motion-ranked anchor. It converts observations
   to shot-relative time and runs the same Rust Stage 2 solver on each.
   It checks launch geometry, requires four supported samples and median
   reprojection error within 12 px at 1920 width, then ranks by inlier
   count and median error. These are engineering heuristics. The fitter
   uses the checkpoint's midpoint prior and can return a single spline.
5. Match ball observations from 120 ms before through 150 ms after the
   contact against visible near and far player boxes. An accepted flight can
   supply direction if the match is ambiguous. Leave the side unknown when
   neither is supported. The [classifier](../snufspin/shot_classification.py)
   uses court-aligned wrist and ball offsets, grip spacing, previous flight
   and serve evidence. A sustained two-handed grip lets both wrists
   contribute to the swing path.
   Groundstroke spin marked `(est.)` comes from the vertical swing path
   and has no RPM measurement. An opening high two-arc serve can survive
   absent or deep baseline poses. Omit spin at either ODE bound.

   Every contact gets a replay entry. Suppress speed, traces, spin and landing
   for failed ODE fallbacks, unsupported launches, first heights outside
   0–4 m, conflicting player sides and fits flagged for review. A single arc
   without a detected bounce can still display speed and trajectory when
   supported. A spline launch inconsistent with the player depth is withheld.
   Unknown sides appear in the active panel and stay out of both side histories.
6. The [renderer](../snufspin/rally_render.py) samples source frames at
   30 fps inside the kept ranges and draws the overlay at the corresponding
   source timestamps. Audio uses the same edit grid at 48 kHz. Output is a
   1600×900 H.264 MP4 with AAC when the input has audio.

In `analysis/events.jsonl`, `detector_hits` preserves all high-threshold
times and IDs. The `hits` list adds `recovered` calls and uses corrected
contact times. A confirmed opener records `opening_check` with the peak
and either live probability or the original `toss_s` and replaced ID.
Re-anchoring keeps that ID. The `keep_s` field records source edit
intervals. Join `shots.jsonl` to `physics.jsonl` by ID. The input camera is
the camera from calibration. Candidate-level inputs and solver results remain in
`candidates.jsonl` and `fits.jsonl`. Keep the normalized video and capture
files for reruns of the analysis step. The run directory also holds temporary
model inputs and intermediate tracks.

## Point-opening regression

The original regression used 60 km/h, 850 ms and a symmetric 2.2 m
baseline tolerance. The rerun used the same normalized videos and camera
reports for all four recordings, with live scores from the frozen detector.
The raw 71 calls and all edit intervals stayed unchanged. The resulting
replays contained 74 contacts including two interior recoveries.

* B2 at 0.850 s scored 0.795 with live probability 0.975. The matched
  server raised the racket arm and a net peak followed at 1.217 s.
  The replay shows a serve and withholds speed.
* B2 at 14.650 s was a toss. The 15.733 s departure scored 0.332.
  Its full-recording two-arc fit measured 101.7 km/h. The following
  backhand now has a known incoming bounce.
* G1, G2 and B1 kept their existing labels and fit methods. The four
  recordings informed development and cannot establish a false-positive
  rate for other matches.

Run the regression check with the four analysis directories under NEW_DATA.

```sh
python benchmarks/trajectory/physlift/hybrid/check_replay.py \
  outputs/rally-ode-v2/data NEW_DATA --openers
```

## Original development replay before contact retention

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

## Contact retention regression

These runs use the same normalized source hashes, camera reports, detector
peaks and edit intervals as the original replay. Recompute poses, WASB tracks,
Stage 2 fits and overlays. The 0.86 detector still emits 71 contacts. All 71
reach the active replay panel, up from 63. Two extra shot boundaries come
from peaks at 68.717 s in G1 and 71.850 s in B2 on the source clock.

| Clip | Original hits | Recovered | Two arcs | One arc | Metrics withheld |
| --- | ---: | ---: | ---: | ---: | ---: |
| G1 | 26 | 1 | 12 | 10 | 5 |
| G2 | 12 | 0 | 9 | 1 | 2 |
| B1 | 13 | 0 | 7 | 0 | 6 |
| B2 | 20 | 1 | 15 | 1 | 5 |

Use the local review bundles to check the saved calls and selected fits.

```sh
python benchmarks/trajectory/physlift/hybrid/check_replay.py \
  outputs/rally-ode-v1/data outputs/rally-ode-v2/data
```

On the replay clock, G1 at 33.63 s now shows a backhand volley and net
contact. At 29.70 s the volley family is correct but the wing is still wrong.
The far partner is absent from the usable pose window at 47.47 s. G2 at
5.90 s has no net call, so the failed reconstruction is withheld without
asserting a collision. All six previously missed two-arc serves in B1 and B2
are labeled serves. B2 at 35.18 and 36.87 s now has separate forehand and
backhand fits. The early toss at 5.05 s and the wrong wing at 33.63 s remain.
Keeping every detector call also exposes false positives.

For detected net strikes, a single-arc serve prediction needs a high opening
launch within 2.2 m of the baseline to relax the pose requirement. Withhold
net fragments starting over 150 ms late and curves projecting more than 1 m
beyond the net. These checks cannot identify all net contacts.

### Speed and spin diagnostics

On the 20 original B1/B2 two-arc inputs, the median delay to the first
supported sample was 11.6 ms and the maximum was 96.0 ms. In an isolated
diagnostic build, evaluating the same ODE from contact time zero to bounce
instead of starting at first support raised average speed by a median of
0.19 km/h and a maximum of 1.65 km/h. Keep the measured interval.

Refitting with both focal lengths scaled by 0.99 and 1.01 while holding
extrinsics fixed gave 66.5–71.5 km/h for B1 shot 1 and 78.9–79.8 km/h
for B2 shot 14. This is a sensitivity check. It cannot certify camera scale.
All four B2 lower-bound fits (2, 4, 9 and 12) stayed at −2,000 RPM under
both perturbations. They also saturated in 19 of 20 track variants using
even or odd samples, the first 250 ms of rebound, removal of the first
150 ms, or a ±65 ms gap around the original bounce. The neural predictions
were less extreme. The saturation arises in refinement and the underlying
cause remains open. Keep withholding these RPM estimates.

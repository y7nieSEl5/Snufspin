# Snufspin

<img src="assets/snufspin-app-icon-sage.png" alt="Snufspin logo with a sage traveler’s hat above a spinning tennis ball" width="180">

Snufspin is an offline tennis shot analysis framework. Its default ball tracker is the official WASB Tennis model at stride 1, with measured positions in source pixels. The shot analysis command also accepts manual observations, with optional shot labels and metric trajectories.

For a fixed-camera recording, [run the end-to-end rally pipeline](docs/rally-replay.md) on the prepared CUDA host. It calibrates the camera, detects contacts, trims downtime, fits Stage 2 trajectories and renders a classified replay.

See the [event-first architecture](docs/architecture.md#match-analysis-across-branches). For a standalone checkout, use the [main CLI pipeline](docs/architecture.md#1-pipeline-and-data-contracts). The [decision log](docs/trajectory-decisions.md#current-rally-pipeline) explains the separate cutoffs for replay editing and shot analysis.

## Set up the local tracker

Use Python 3.10+ and FFmpeg with `ffprobe` and `libx264` on your `PATH`. Install the tracking dependencies and download the pinned WASB code and Tennis checkpoint once.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-wasb.txt
mkdir -p data/wasb
git clone https://github.com/nttcom/WASB-SBDT.git data/wasb/WASB-SBDT
git -C data/wasb/WASB-SBDT checkout --detach 923462cacdeb3353b84ddebdedb3f4b7a8553b0f
curl -fL 'https://drive.usercontent.google.com/download?id=14AeyIOCQ2UaQmbZLNQJa1H_eSwxUXk7z&export=download&confirm=t' \
  -o data/wasb/wasb_tennis_best.pth.tar
shasum -a 256 data/wasb/wasb_tennis_best.pth.tar
```

The expected SHA-256 is `9d391239ab10c733f8e5bfadf16ab72838e7a8ebc88e8ae2038501c03d42b4bb`. [WASB model zoo](https://github.com/nttcom/WASB-SBDT/blob/923462cacdeb3353b84ddebdedb3f4b7a8553b0f/MODEL_ZOO.md)

## Track and render

Use an MP4 with orientation baked into its pixels.

```sh
mkdir -p outputs
python -m snufspin track data/clip.mp4 > outputs/ball-track.json
python -m snufspin render data/clip.mp4 --ball-track outputs/ball-track.json \
  --output outputs/overlay.mp4
```

The adapter uses WASB's RGB affine warp and ImageNet normalization, with 512×288 inputs and heatmaps. It runs overlapping three-frame windows at stride 1. For each original frame, it sends the combined candidates to WASB's online tracker, using the official 0.5 heatmap threshold, weighted connected components, and 300-source-pixel displacement gate. The adapter defaults to CPU with four threads and one window per forward pass. [Official stride-1 Tennis configuration](https://github.com/nttcom/WASB-SBDT/blob/923462cacdeb3353b84ddebdedb3f4b7a8553b0f/GET_STARTED.md#wasb-ours-step1), [WASB inference method](https://arxiv.org/html/2311.05237#S3.SS3)

The output uses Snufspin's track JSON, with source-video SHA-256 and timestamps for every frame. Selected in-bounds detections use the inverse affine transform and carry `measured` provenance. Frames without a selected in-bounds detection have no point in `ball_track`. Clips shorter than three frames have no complete window.

Use `--upstream` and `--weights` to override the setup paths, `--device mps` or `--device cuda` to use a supported GPU, and `--threads` to set the CPU thread count. The same cached track can be passed to `analyze --ball-track outputs/ball-track.json` with a shot observation file.

Use `track --save-candidates outputs/candidates.json` to retain alternative WASB observations for the [experimental post-hit trajectory selector](benchmarks/recovery/selector.md). This writes a separate file and leaves the online result unchanged.

## Track and review players

Use a fixed camera and the same [court calibration](#fixed-camera-court-calibration) and video for all three commands. The optional pose environment loads the [pretrained YOLO11m pose checkpoint](https://github.com/ultralytics/assets/releases/tag/v8.3.0) locally. Install it in a separate environment from the headless WASB setup to keep a single OpenCV distribution per environment.

```sh
mkdir -p data/players outputs
python3 -m venv data/players/venv
source data/players/venv/bin/activate
python -m pip install -r requirements-players.txt
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m-pose.pt \
  -o data/players/yolo11m-pose.pt
python -m snufspin track-players input.mp4 --calibration input.camera.json \
  --device cuda --batch-size 12 --cache outputs/players.json > /dev/null
python -m snufspin review-players input.mp4 --calibration input.camera.json \
  --players outputs/players.json --review-dir outputs/player-review
python -m snufspin player-context input.mp4 --calibration input.camera.json \
  --players outputs/players.json --ball-track outputs/ball-track.json > outputs/context.json
```

Auto mode keeps a second slot on each half independently when two tracks are visible together for at least 5% of the frames. Use `--near-slots 1 --far-slots 2` for an explicit 1+2 setup. Use `--mode singles` or `--mode doubles` for symmetric counts. The default device is CPU with batch size one. Use `--device mps` on supported Macs. The default inference size is 1920. Lowering `--image-size` can lose distant players. The loader verifies checkpoint SHA-256 `29b17eaf3a3117cbea906090dbedf9159f7c6a49db58ec8b99ed2dfde1cf6eb2` before loading. A matching `--cache` sidecar is read before model initialization. The cache checks the video and calibration hashes, frame metadata, tracker schema, slot settings and detector options.

* **Track** stores a row for every presentation frame, the video and calibration file hashes, exact timestamps and detector settings. A full camera enables a second pass over the distant service line and baseline. Detections touching artificial crop edges are discarded before merging. A plane-only calibration uses the full image alone.
* **Review** writes seven sampled JPEGs with skeletons, slot IDs and a minimap. Repeat `--frame INDEX` to select exact frames instead. Hollow markers indicate clipped poses or positions estimated from hips or the box.
* **Context** reports court-zone time, position coverage and estimated median speed over the clip, including pauses. Omit `--ball-track` to compute only these summaries. With a ball track, each measured detection also gets per-slot wrist and box proximity, local wrist speed, foot speed, normalized court position and visibility. The export includes signed ray elevation when available and a 5% image-border flag. Missing evidence is null. Every measured ball token is retained.

In `players.json`, `frames[i].near` and `frames[i].far` contain the numbered player slots. `near` uses calibrated x < 11.885 m. Check `camera_end` for which half is in the foreground. Each visible slot includes `x_m`, `y_m`, `position_source`, `edge_clipped`, `box_xyxy_px`, detector confidence and 17 [COCO keypoints](https://docs.ultralytics.com/tasks/pose/) as source-pixel `[x, y, confidence]` triples. Missing slots keep their IDs with `visible=false` and null observations. IDs describe short-term continuity within a court half. Occlusions, similar clothing and changes of ends can still break identity.

The court position uses detected ankles when available and falls back to hips or the box where supported. Temporary jumps and slot switches are possible. Inspect the overlays before using positions or movement summaries. [CalTennis player-tracking audit](https://github.com/y7nieSEl5/Snufspin/blob/7361e6ed4cc9cd5f805d03a58203590f645c030b/benchmarks/trajectory/rally-tagger/players.md#interpreting-positions)

Shot analysis can pass these observations to classifiers and reconstructors with `analyze --players outputs/players.json --calibration input.camera.json`.

## Import existing tennis-vision results

For an existing `upstream.npz`, run `python -m snufspin import-tennis-vision data/clip.mp4 data/upstream.npz > outputs/raw-track.json`, then render or analyze the imported track. The importer reads numeric ball tracks and clip identity with pickle disabled.

## Evaluate reviewed tracking errors

Historical TrackNet review sets and their cached predictions live under `benchmarks/tracking/`. The video hash binds each review to its source clip. Use the exact local source MP4 for the evaluation command.

```sh
python -m snufspin evaluate-track outputs/tennis-vision-baseline/source.mp4 \
  --ball-track benchmarks/tracking/grass/baseline-track.json \
  --review benchmarks/tracking/grass/review.json
python -m unittest discover -s tests -v
```

The report counts missing positions on visible frames, positions on hidden frames, and localization within 5, 10, and 20 source pixels. It includes the provenance and localization error for each reviewed frame. These reviews were selected by watching for errors. They provide regression cases and diagnostic evidence. Whole-clip precision and recall require a representative annotated sample.

## Historical TrackNet baseline

The `tracking-baseline-v1` tag preserves the original TrackNet setup, frozen results, and 0.15-second short-gap interpolation workflow. Existing `track --model-source PATH --weights PATH` invocations can still reproduce TrackNet outputs. The `interpolate-track` command remains available for explicitly filling short gaps in a cached track. [TrackNet benchmark archive](benchmarks/tracking/README.md)

## Run the example

This example uses the Python standard library and FFmpeg with `ffprobe` on your `PATH`.

```sh
mkdir -p data outputs
ffmpeg -hide_banner -loglevel error -f lavfi \
  -i color=size=320x180:rate=30:duration=4 -c:v mpeg4 data/synthetic.mp4
python3 -m snufspin probe data/synthetic.mp4 > outputs/frames.json
python3 -m snufspin analyze data/synthetic.mp4 \
  --observations examples/synthetic-observations.json > outputs/shots.json
```

The clip is blank. Its synthetic annotations exercise the pipeline and produce a forehand with two spin tags and a 36 km/h average speed, followed by a backhand drop shot with unknown spin and unavailable speed.

## Use your own footage

Run `probe` on a local clip before annotating it. Use zero-based frame indexes in presentation order and pixel coordinates in the encoded image, before any display rotation or resizing. `probe` returns one timestamp in seconds per frame, relative to the first frame. Keep the same clip and frame order when exporting model observations.

Copy [the example sidecar](examples/synthetic-observations.json) as a starting point. The only required top-level field is `shots`. For an initial dataset, annotate a few shot windows per clip and fill in labels you can judge from the video. Use `source` to keep the original URL or recording ID and permission notes with each imported clip. Local footage and generated reports are ignored under `data/` and `outputs/`.

| Field | Meaning |
| --- | --- |
| `shots` | Ordered shot windows with `contact_frame`, `end_frame`, and an optional `end_event` such as `bounce`, `contact`, or `net`. Windows may share endpoints. |
| `ball_track` | Optional 2D ball centers. Mark each as `manual`, `measured`, `interpolated`, or `predicted` and include `confidence` from 0 to 1 when available. |
| `labels` | Optional `stroke`, `intent`, `spin`, and `source` for a shot. For example, `forehand`, `drop_shot`, and `["sidespin"]` can coexist. Use `null` for an unknown field. |
| `metric_track` | Optional time-ordered 3D samples in meters and a `method` describing how they were obtained. |

Average speed is the summed 3D sample-to-sample distance divided by elapsed video time. The report includes the sampled time window and whether it covers the whole shot. With fewer than two metric samples, the speed is unavailable. This calculation gives average speed over the samples. Estimating racket-exit speed requires a trajectory model that can estimate velocity at contact.

## Add models

[`analyze`](snufspin/pipeline.py) accepts independent `classify` and `reconstruct` callables. Both receive the shot window, video path and timestamps, and that shot's 2D ball observations. The classifier returns `ShotLabels`, and the reconstructor returns a `MetricTrack`. Either can return `None` when the observations are insufficient. A ball tracker or contact detector can start by writing the sidecar format, so you can reuse its output while iterating on stroke recognition or reconstruction.

## Credits

See the [project credits](CREDITS.md) for model authors, research references, datasets and benchmark implementations. The [third-party notices](THIRD_PARTY_NOTICES.md) include license texts and dataset attribution.

## Fixed-camera court calibration

`calibrate-court` defaults to TEXflip's tennis-trained LETR detector and the
vanishing-direction segment solver. Install LETR and download the tennis checkpoint.

```bash
python -m pip install -r requirements-texflip.txt
mkdir -p data/tennis-court/texflip
git clone https://github.com/mlpc-ucsd/LETR.git data/tennis-court/texflip/LETR
git -C data/tennis-court/texflip/LETR checkout --detach 814e4e2c538de36ccca45abc68cb1e1cfaaf98a4
```

Save the [published checkpoint](https://drive.google.com/file/d/1kgPfxeYMSED6bu0xWP-KOSgLDukNPj5t/view)
as `data/tennis-court/letr_best_checkpoint.pth`. Its SHA-256 is
`0f088c6f4dfef766bd10adc401e5012d255c07d699d9afae98da5976f821d829`.

Install the [GeoCalib inference package](https://github.com/cvg/GeoCalib#setup-and-demo)
for automatic intrinsics estimation. GeoCalib can download its official pinhole weights
on first use. Use `--geocalib-weights PATH` to load a local checkpoint.

```bash
python -m snufspin calibrate-court input.mp4 --review-dir outputs/court-review > input.camera.json
```

This command estimates one fixed pinhole camera from the video. It takes the median
GeoCalib intrinsics across seven sampled frames, groups TEXflip segments by vanishing
direction, and fits the pose directly from matched line fragments. With seven samples,
at least four must support the selected pose through matched segments and visible paint
in both court directions. The selected camera uses the matcher's court labeling, which
can differ by 180° from an external reference. Run the same command for blind CalTennis
calibration and use the published calibration separately for benchmark scoring.

Explicit `--intrinsics` accepts a camera matrix in decoded pixels, with `width`, `height`,
`K` and optional OpenCV `distortion`. The segment solver rectifies frames before detection
and saves the lens model for projection in the original video pixels.

For experimental fixed-camera refinement, run

```bash
python -m snufspin calibrate-court input.mp4 --refine-court --paint-fallback \
  --review-dir outputs/refined-court > input.camera.json
```

This adds a temporal median, sideline-compatible rectangle search and a robust
fit to visible paint. Refined poses compete on paint alignment across frames.
If learned proposals fail, the fallback searches the median image for bright
line segments. The solver can adjust GeoCalib focal length while keeping supplied
intrinsics fixed. Add `--net-tape` for a visible doubles net or `--radial` for mild
radial distortion. Both enable refinement. The radial option uses GeoCalib's
distorted checkpoint and cannot be combined with supplied intrinsics. Review
overlays before using a new camera for 3D measurements. See the
[refinement details](docs/architecture.md#experimental-court-refinement).

Select `--solver crossings` for the crossing-based fit. `--detector heatmap`,
`--landmarks`, and `--paint-fallback` alone also select that solver when `--solver` is omitted.
`--detector heatmap` uses the older TennisCourtDetector with its
[published source and checkpoint](https://github.com/yastrebksv/TennisCourtDetector#pretrained-model).
`--landmarks` supplies manual source-pixel points as a JSON object keyed by zero-based frame
index and [court landmark name](snufspin/court.py). The TEXflip crossings solver's
`--paint-fallback` tries a shared plane fit when individually supported frame fits disagree.

For an explicit CalTennis benchmark reference, use `import-caltennis VIDEO CALIBRATION`
with a `--pixel-transform` when the published and decoded dimensions differ.
Use `review-court VIDEO SIDECAR --review-dir DIR` to inspect the court overlay.

The JSON sidecar is tied to the exact video. It contains the metric court-plane mapping
and, when available, the full camera `K, R, t`. A plane-only sidecar supports court-contact
locations via `pixel_to_court`. A full camera also supports world-space rays and projection
above the court.

## Gravity-only flight fit

Choose a single airborne interval bounded by zero-based presentation frames. Use a ball
track and full calibration sidecar for that same video.

```bash
python -m snufspin fit-flight input.mp4 --ball-track input.track.json --calibration input.camera.json \
  --start-frame 2966 --end-frame 3021 > input.flight.json
```

The fit models constant horizontal velocity and vertical acceleration of
`-9.80665 m/s²`. It uses the actual timestamps, seeds the trajectory from calibrated rays,
and refines in source pixels. Only manual and measured detections provide evidence.
The output includes the inlier and excluded frames, reprojection errors, velocity at
the first fitted sample, and a `metric_track` compatible with the shot observation schema.
The returned trajectory spans the supporting measurements within the requested interval.
A single fit covers one flight segment between contacts or bounces. Drag, spin and speed
validation against independent 3D measurements are future steps.

Review one fitted shot against the source video used for its detections:

    python -m snufspin render-analysis source.mp4 --input shot-input.json --prediction shot-output.json --output review.mp4 --html

Use the shot-model input with absolute source frame indices in `score_frames` and
shot-relative timestamps. The renderer reads the model's sampled metric track and
optional bounce/outgoing path. Both renderers draw the fitted 3D path in solid
cyan before the bounce and orange afterward. Add `--debug-detections` to show
raw detections as separate white dots. The HUD uses
mean fitted speed, top/left spin components in rad/s and ball-center clearance
above a 0.914 m center-net reference. Missing estimates display as unavailable.

Render a full clip using the tagger events and shot reconstruction from the same run.
Keep `events.jsonl`, `shots.jsonl`, and `physics.jsonl` together in the calls directory.

    python -m pip install 'Pillow>=10.1'
    python -m snufspin.rally_overlay source.mp4 --calls calls --clip clip-id --output rally.mp4

The replay keeps a speed meter, four recent shots per side, and a court inset with
the current trajectory and fitted bounces. The orange circle appears at the
fitted bounce time. The inset retains earlier bounces in the hitter's color.

## License

Copyright © 2026 Yifei Lu.

Snufspin's original source code and documentation, including the written derivations, are licensed under the GNU Affero General Public License, version 3 only (`AGPL-3.0-only`). See [LICENSE](LICENSE).

Third-party code, model weights, datasets, and footage are subject to their respective terms.

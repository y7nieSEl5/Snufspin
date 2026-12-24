# Snufspin architecture

Snufspin analyzes a fixed-camera tennis recording **events first**. The rally detector works from calibrated image observations and player movement. A hit can justify keeping video even when there is too little evidence to reconstruct a shot.

<a id="match-analysis-across-branches"></a>

## Integrated match analysis

[Run the integrated pipeline](rally-replay.md) on the prepared CUDA host. The [standalone commands](#1-pipeline-and-data-contracts) also work independently.

```mermaid
flowchart TD
    V["Fixed-camera video"] --> C["1 · Camera calibration<br/>TEXflip LETR, GeoCalib, vp-segments"]
    V --> P["2 · Player tracking<br/>YOLO11m-pose, near and far slots"]
    C --> P
    V --> D["3 · WASB observations<br/>Full frame, 2×2 step-2 tiles, far zoom"]
    C --> E
    P --> E
    D --> E
    E["4 · AnchoredPathNet<br/>Continuous path, competing tracks, activity and ownership"]
    E -->|"peaks ≥ 0.40"| T["5a · Trim windows<br/>Source-time edit list"]
    E -->|"hits ≥ 0.86, recovered boundaries and net stops"| F["5b · Stage 2<br/>Ray depth, cleanliness, phase and two-arc ODE"]
    P --> L
    E -->|"all contacts"| O
    E -->|"contact times"| L
    F --> L["6 · Shot labels<br/>Serve, forehand, backhand, volley, overhead"]
    T -->|"apply edits"| O["7 · Replay and overlays<br/>Speed, landing, bounce, spin and labels when supported"]
    F --> O
    L -->|"attach labels"| O
```

### Where the stages live

| Stage | Entry point | Contract |
| --- | --- | --- |
| 1–3 | [Capture](../benchmarks/trajectory/physlift/hybrid/capture_rally.py) | Check video hash, calibration and exposure clock. Combine full-frame and far-court WASB with the 30 Hz pose stream. |
| 4 | [Event inference](../benchmarks/trajectory/physlift/hybrid/blind/hybrid_infer.py) | Add the 2×2 step-2 tiled stream. The frozen hand_toss ensemble exports full scored peaks, hits at 0.86 and diagnostic net calls. |
| 5a | [Edit list](../benchmarks/trajectory/physlift/hybrid/trim_hits.py) | Protect 2.0 s before and 2.2 s after each peak at 0.40. Bridge gaps up to 2.5 s including edges. |
| 5b | [Shot assembly](../snufspin/rally_pipeline.py) and [Stage 2](../rust/shot-model/src/stage2_inference.rs) | Fit candidate paths in shot-relative time. Use learned depth, cleanliness and phase, a midpoint prior and the two-arc RK4 ODE. Fall back to one arc or abstain. |
| 6 | [Classification](../snufspin/shot_classification.py) | Match ball observations around contact to player boxes. Use a supported flight direction as a fallback. Use player poses and the preceding opponent shot on the original clock. |
| 7 | [Replay](../snufspin/rally_render.py) | Sample original timestamps inside the independent edit intervals and render the shot history, traces and landing map. |

### How a contact becomes a shot label

`incoming()` checks that the previous window belongs to the opponent and ends near this hit. A refined bounce before contact supports a groundstroke. Airborne evidence can end up to 220 ms before contact. A neural volley prediction inside the court can also support a volley when the opponent’s preceding flight has no detected bounce. A missing bounce by itself is inconclusive. `pose_evidence()` examines the hitter’s wrist from 210 ms before to 160 ms after contact. Agreement between wrist and ball sides takes priority over a contradictory sweep. A high opening two-arc serve can survive missing or deep baseline poses. These are downstream rules. Recheck their accuracy after changing contact timing or incoming fits.

### Why events precede 3D

[PhysLift](https://arxiv.org/abs/2612.32768) starts with a lifted trajectory and refines it using event and flight constraints. Snufspin needs to locate play in untrimmed footage with several plausible balls. It uses calibrated rays to detect contacts before fitting metric trajectories. The historical `physlift/` directory includes both the detector and a separate experimental two-shot solver. The latter stays off by default.

- [Contact timing](https://github.com/y7nieSEl5/Snufspin/blob/d62f6fd998e9cef7622ab207f4d4da0cc0cb6c3d/benchmarks/trajectory/physlift/README.md) matters across shots. In the fixed-contact stereo comparison, linking increased median right-shot 3D RMSE from 24.8 to 46.0 cm on common accepted cases. These are Snufspin measurements.
- [Depth priors](https://github.com/y7nieSEl5/Snufspin/blob/d62f6fd998e9cef7622ab207f4d4da0cc0cb6c3d/benchmarks/trajectory/physlift/motion.md) spread over multiple samples changed paired medians by less than 1 mm at equal total weight. Stronger priors worsened 17 views by over 10 cm.
- [Review of 68 extra calls](https://github.com/y7nieSEl5/Snufspin/blob/d62f6fd998e9cef7622ab207f4d4da0cc0cb6c3d/benchmarks/trajectory/physlift/hybrid/availability_fp_review.md) attributed 30 to downtime or preparation and 11 to adjacent courts. This motivated activity and ownership features. Net candidates remain diagnostic.

## Framework and runtime boundaries

The standalone commands and experimental runners share video and observation conventions. They require different model artifacts.

| Stage | Implementation | What crosses the boundary |
| --- | --- | --- |
| Ball tracking on `main` | Python and PyTorch load the official WASB Tennis checkpoint. | Source video hash, frame clock, pixel centers and observation provenance |
| Single flight on `main` | SciPy fits a gravity model to observations within supplied boundaries. | Calibrated camera, shot interval and a time-indexed metric track |
| Historical rally events and reconstruction on `benchmark/live-play` | The Rust crate in `rust/shot-model` trains and runs Burn models. | Frame scores, events, fitted trajectories and model metadata |
| Optional trajectory selection on `development/wasb-recovery` | Python calls an external shot-model executable with a Stage 2 checkpoint. | Candidate tracks and shot windows in JSONL, followed by fitted alternatives |

Replaying saved predictions does not need a Rust build. The integrated runner builds on the merged Rust solver and a separately staged checkpoint. Running the experimental selector from scratch requires a compatible binary and checkpoint in addition to the Python dependencies. The default tracker and single-flight fitter on `main` require neither. The [selector instructions](https://github.com/y7nieSEl5/Snufspin/blob/5ee3a45b6c3935682f672b1f9e93bb0eab91df08/benchmarks/recovery/selector.md) describe the separate invocation.

Preserve the source frame clock when exchanging observations. Keep measured points separate from interpolated positions and fitted trajectories. In the analysis renderers, solid cyan and orange trails show the fit before and after a bounce. Use `--debug-detections` to inspect the raw white points against that fit.

### How the rally encoder combines tracks

The integrated detector keeps several plausible ball paths alive until it scores events. This head runs in PyTorch. It can score hits and bounces without a Burn checkpoint. The learned Stage 2 flight fitter remains a separate downstream consumer. The standalone `track` command still selects one WASB track.

1. **Collect observations.** Combine full-frame, tiled and zoom WASB detections. The anchored run uses a 2×2 grid at step 2, keeps up to six peaks per tile at probability ≥0.15, then assigns component mass where available. Suppress duplicates within 7 native pixels. The separate weak-peak recovery stream is excluded.
2. **Link short tracks.** Keep each linked ID as a variable-length sequence without a fixed top-K cutoff. On a 60 Hz timeline, encode observation time offsets, camera rays, valid ground intersections, incoming and outgoing motion, and available player context. The grid preserves the time offset of a measurement rather than treating each tick as a new observation.
3. **Score two paths in parallel.** A frozen encoder reads the continuous selected track. A second encoder processes each short track independently, then pools competing observations at each tick. It can select none. The continuous path bypasses this competition and remains available if the linker splits the ball track at contact.
4. **Combine event scores.** The current temporal network uses both sets of logits, observation density, association confidence, two-sided activity and court ownership to blend the hit and bounce scores separately. The evaluation suppresses nearby peaks within 180 ms and matches hits one-to-one within 100 ms. The guarded `soft0to35` policy skips offsets pointing toward a clip edge with less than 3.33 seconds of context. A matched hit alone says nothing about landing accuracy.

[Input features](https://github.com/y7nieSEl5/Snufspin/blob/5cad807868d41b192c94dce381e594843a52c453/benchmarks/trajectory/physlift/hybrid/features.py) · [Temporal model](https://github.com/y7nieSEl5/Snufspin/blob/5cad807868d41b192c94dce381e594843a52c453/benchmarks/trajectory/physlift/hybrid/path_net.py) · [Training and anchor checks](https://github.com/y7nieSEl5/Snufspin/blob/5cad807868d41b192c94dce381e594843a52c453/benchmarks/trajectory/physlift/hybrid/anchor.md) · [Evaluation decisions](trajectory-decisions.md#rally-detection-with-competing-tracks)

## 1. Pipeline and data contracts

The following sections describe the independent CLI stages on `main`. The single-flight fitter accepts supplied boundaries without running the rally detector.

```mermaid
flowchart LR
    V[Local video] --> P[Probe video]
    P --> T[Track or import ball]
    P --> C[Calibrate or import camera]
    T --> B[Ball-track JSON]
    C --> K[Calibration JSON]
    B --> R[Render or evaluate track]
    K --> Q[Review court overlay]
    B --> F[Fit one airborne interval]
    K --> F
    F --> M[MetricTrack]
    M -->|Copy into observations| O[Shot observations]
    O --> A[Analyze shots]
    B -->|Optional cached track| A
```

| Artifact | Contents and consumers |
| --- | --- |
| **Video timeline** | `probe` reports the encoded dimensions, frame count and one relative timestamp per frame. The in-memory `Video` also stores the source path and original first PTS. [Video and probing](../snufspin/video.py#L9) |
| **Ball track** | Version 1 JSON with the input SHA-256, dimensions, frame count, full timestamp sequence, producer metadata in `source` and a sparse `ball_track` array. Each point has `frame`, `x_px`, `y_px`, `provenance` and optional `confidence`. Consumers check the hash and frame metadata, enforce at most one in-bounds point per frame, and accept `manual`, `measured`, `interpolated` or `predicted` provenance. A missing frame is represented by an absent point. [Track format and validation](../snufspin/tracking.py#L27) |
| **Calibration** | Version 1 JSON with the input SHA-256, dimensions, frame count, court model, source, `court_mapping` and nullable `camera`. The mapping contains a homography and optional intrinsics for distortion handling. The camera contains `K`, `R`, `t` and optional distortion coefficients. The reader checks clip identity and court-model version. [Calibration format](../snufspin/calibration.py#L145) |
| **Shot observations** | A user-supplied sidecar with required `shots`, optional inline `ball_track` and optional `source`. A shot has `contact_frame`, `end_frame`, optional `end_event`, optional labels and optional `metric_track`. `analyze --ball-track` uses the video-bound track in place of the inline points. [Observation reader](../snufspin/__main__.py#L19) · [Example sidecar](../examples/synthetic-observations.json) |
| **Metric track** | A method string and ordered samples with `frame`, `x_m`, `y_m` and `z_m`. The `metric_track` field in a successful flight report can be copied into its shot in the observations sidecar. `analyze` reads the shot sidecar and the optional ball track. [MetricTrack](../snufspin/pipeline.py#L17) · [Flight report](../snufspin/__main__.py#L87) |

All frame indexes are **zero-based in presentation order**. FFprobe reads the first video stream's best-effort presentation timestamps. The reader requires finite, strictly increasing timestamps and subtracts the first one. Interpolation, trajectory fitting and speed use those timestamps, including on variable-frame-rate video. All image coordinates are pixels in the encoded frame, with the origin at the top left. Bake orientation into the source pixels before using footage that relies on display rotation. [Timeline normalization](../snufspin/video.py#L23) · [Decode paths](../snufspin/video.py#L53)

Tracking streams full-size BGR frames from OpenCV with automatic rotation disabled and checks the decoded size and count against the probe. Court sampling uses FFmpeg with rotation disabled. For a nonzero sample index, it seeks halfway between the preceding and target PTS to avoid rounding past the target. It validates the returned image size before passing the frame to a detector. [Video decoding](../snufspin/video.py#L53)

## 2. Ball tracking

### 2.1 Default WASB Tennis

1. **Load the official adapter inputs.** `track` (also `track-wasb`) uses the WASB-SBDT checkout at `923462c` and the official Tennis checkpoint. The adapter checks the revision, a clean upstream `src` tree and the checkpoint SHA-256. It loads the upstream model, preprocessing, postprocessor and online tracker configuration. CPU with four threads is the default. `--device` also accepts CUDA and MPS. [WASB adapter setup](../snufspin/wasb.py#L38)
2. **Predict overlapping windows.** Convert BGR to RGB, apply WASB's affine warp to 512 × 288 and apply the upstream ImageNet normalization. Inference uses one three-frame window per forward pass, at stride 1. Interior source frames can receive candidates from three windows. The beginning and end receive fewer contributions, and clips shorter than three frames supply no complete window. [Preprocessing and model output](../snufspin/wasb.py#L71) · [Window aggregation](../snufspin/wasb.py#L17)
3. **Decode and select one point.** The upstream postprocessor applies a **0.5 heatmap threshold**, weighted connected components and the inverse affine mapping to source pixels. For each frame, the adapter pools all candidate lists before calling the online tracker once. The pinned tracker chooses the highest-scoring candidate that passes its **300-source-pixel displacement gate** when the gate applies. The adapter emits the selected visible, in-bounds point as `measured`, with confidence left null. No winner leaves the frame blank. The report records decoder settings and model provenance so the track can be reproduced. [Selection and report](../snufspin/wasb.py#L104) · [Pinned online tracker](https://github.com/nttcom/WASB-SBDT/blob/923462cacdeb3353b84ddebdedb3f4b7a8553b0f/src/trackers/online.py)

### 2.2 Other sources and gap handling

- **TrackNet** is available through `track --model-source PATH --weights PATH`. It stacks three 640 × 360 BGR frames newest first and decodes the per-pixel argmax heatmap with the legacy byte conversion, binary threshold and Hough circles. It selects the first circle that passes the previous-position gate in source pixels. The first two frames have no prediction. A miss clears the previous point for the next iteration. [Legacy decoder and inference](../snufspin/tracknet.py#L21)
- **tennis-vision import** reads the numeric Phase 1 `upstream.npz` with pickle disabled. It requires a float pair for every frame, accepts pairs of NaNs as missing, and verifies the frame count and video hash before returning the shared track format. [NPZ importer](../snufspin/tennis_vision.py#L10)
- **Short-gap interpolation** is an explicit `interpolate-track` step over a cached track. It fills empty interior frames bracketed by measured or manual points, with endpoint separation at most **0.15 s** by default. It interpolates by elapsed time. Existing inferred samples block interpolation across that interval. Leading and trailing gaps stay empty. New points carry `interpolated` provenance. [Gap interpolation](../snufspin/repair.py#L11)

### 2.3 Rendering and tracking evaluation

`render` draws a box at each saved point and hides it on empty frames. Interpolated points are gold and other saved points are lime. FFmpeg schedules changes between adjacent frame timestamps and keeps variable frame timing in the video-only output. It pads odd dimensions on the bottom or right and writes a separate H.264 MP4. [Tracking overlay](../snufspin/overlay.py#L9)

`evaluate-track` scores the frames explicitly labeled in a review file. It checks video identity and label timestamps, counts visible misses and hidden-frame detections, and reports localization counts within **5, 10 and 20 source px**. Rows include point provenance and error when a visible label has a prediction. The frozen tracking fixtures serve as regression cases from manually selected reviews. Estimating whole-clip precision and recall requires representative annotations. The separate `python -m snufspin.diagnostics` command replays legacy TrackNet on reviewed frames, verifies the cached winner and reports Hough candidates, gate failures and connected-component alternatives using the cached history. [Evaluation](../snufspin/evaluation.py#L9) · [Candidate diagnostics](../snufspin/diagnostics.py#L15) · [Tracking benchmark archive](../benchmarks/tracking/README.md)

## 3. Court and camera calibration

### 3.1 Geometry and inputs

The metric court is **23.77 m** long and **10.97 m** wide, with **8.23 m** between singles sidelines. World `x` runs from `baseline_a` to `baseline_b`, `y` runs across the court from the low to high sideline, and the surface is `z = 0`. The net plane is at `x = 11.885 m`. The template has nine named painted lines and fourteen named crossings. Automatic line matching chooses the court orientation from its template conventions. Its labels can differ from an external reference by a 180° rotation. [Metric template](../snufspin/court.py#L1) · [Rectangle ordering](../snufspin/line_court.py#L43)

`calibrate-court` defaults to **TEXflip LETR + `vp-segments` with GeoCalib intrinsics**. It selects **seven** evenly spaced presentation-frame indexes by default, including the endpoints, capped by clip length. The detector uses TEXflip's BGR normalization and resizes the short side to 1100 px. It keeps segment predictions with class probability at least **0.5** and scales normalized endpoints into source pixels. Before fitting, eligible fragments are refined toward nearby bright paint. The refinement samples across the line, fits a robust axis to sufficiently strong ridges spread along the fragment, and keeps the original proposal if support or endpoint movement fails its bounds. Without refinement both solvers discard fragments shorter than **6% of the shorter image dimension** during matching. [CLI and sampling](../snufspin/court_commands.py#L21) · [LETR inference](../snufspin/letr.py#L60) · [Segment refinement and preparation](../snufspin/line_court.py#L82)

When `--solver` is omitted, `--detector heatmap`, `--landmarks`, or `--paint-fallback` alone select the crossings solver. The legacy heatmap detector uses 640 × 360 BGR frames and named output channels. For each landmark it uses the centroid of the component containing the peak at a **0.67** threshold and a minimum area of **4 px** in the heatmap. Manual input maps frame indexes to named source-pixel crossings, and the CLI adds those indexes to the regular sample set for validation. An explicit `--intrinsics` file can provide either solver with a `K` in decoded pixels with matching width and height. The segment solver rectifies supplied distorted frames before detection and preserves the lens model in the output. [Heatmap decoder](../snufspin/court_detector.py#L48) · [Calibration input routing](../snufspin/court_commands.py#L136)

### 3.2 Alternate solver using named crossings

1. **Match the court template.** With LETR, sort eligible segments by length and partition them using `abs(dy) / length <= 0.38` for transverse fragments. Use at most 12 per family to generate proposals. Pairs from both families define candidate quadrilaterals via intersections. Match them to rectangles in the metric template, project the full court and rank by one-to-one line assignment. The template proposal needs at least four matches with weight **≥ 0.35**. Intersect the matched observed lines to produce named crossings. Keep crossings inside the image and within `max(12 px, width / 40)` of both fragments' extents. Heatmap and manual inputs enter directly as crossings. [Rectangle and template matching](../snufspin/line_court.py#L139) · [Observed crossings](../snufspin/line_court.py#L204)
2. **Fit and validate each frame's plane.** Fit a court-to-image homography with RANSAC at `T = max(3 px, width / 240)`. If intrinsics are supplied, fit in undistorted pixels. Require at least four distinct landmarks, at least four inliers and at least **60%** inliers. The four doubles corners must lie on one side of the homography horizon. Check projected markings in the source image using a brightness peak against both local flanks. This check uses a 101-point court grid per marking, a search radius of `max(3 px, round(width / 240))`, and at least 12 visible sample neighborhoods per marking. A marking needs bright ridges on at least half its samples, with a brightness margin of **12**. A frame needs at least three supported markings, including one in each court direction. [RANSAC](../snufspin/court_fit.py#L24) · [Crossings paint check](../snufspin/court_review.py#L16)
3. **Require a consistent clip-wide mapping.** Compare each pair of independently supported homographies on the union of their inlier landmark names. Reject if any pair's p90 projection difference exceeds `2T`. Pool the individual inliers, refit with RANSAC and run the same marking check on every sampled frame. The pooled mapping needs at least two supporting frames and a strict majority of samples. [Shared plane checks](../snufspin/court_fit.py#L102)
4. **Recover pose when independent estimates agree.** Use supplied intrinsics where available. Otherwise estimate one focal length per supported frame from the orthogonality of the homography's two vanishing directions, assuming centered principal point, square pixels and negligible distortion. Near-infinite vanishing directions and focal lengths outside **0.25–5 times the image width** fail this estimate. For each usable `K`, try planar IPPE pose solutions and refine with Levenberg–Marquardt. Require an above-court camera, positive depth at the four corners and p90 reprojection error at most `T`. From the surviving solutions take the lowest mean squared error. [Focal estimate and PnP](../snufspin/court_fit.py#L45)
5. **Accept pose or retain the plane.** At least two independent poses and a strict majority of the individually supported fits must yield a pose. Their focal lengths must span at most **15% of their median**, camera centers at most **1 m**, and rotations at most **2°**. Re-solve on pooled inliers with supplied `K` or the median accepted focal length, then repeat the majority paint check and center and rotation spread checks with the pooled pose included. A successful plane remains available even when pose checks fail. When both are available, the sidecar keeps the independently fitted plane alongside the camera. [Pose consensus and output](../snufspin/court_fit.py#L154)

### 3.3 Default pose solver using vanishing directions and segments

The default solver fits a full camera from TEXflip fragments. It calls GeoCalib on each sampled frame in RGB and takes the **elementwise median** of the returned pinhole matrices. An explicit `--intrinsics` file overrides estimation. Blind CalTennis runs use the video-derived matrix and reserve the published cameras for benchmark scoring. GeoCalib uses its pinhole checkpoint by default, or `--geocalib-weights` for a local checkpoint. The adapter seeds its CPU generator once per clip inside a scoped RNG context and records the checkpoint hash. The steps below describe the original solver (`--no-refine-court`), which fixes `K` across seeds and fits rotation and translation. [Automatic refinement](#automatic-court-refinement) changes proposal generation, fitting and selection. [Solver routing](../snufspin/court_commands.py#L181) · [GeoCalib adapter](../snufspin/geocalib.py#L12)

#### 1. Generate a pose candidate from one frame

Intersect pairs of observed supporting lines to propose homogeneous vanishing points, including directions at infinity. Test pairs of vanishing points and assign each fragment to the closer direction if its angular error is at most **4°**. Keep families with at least two distinctly supported fragments each, limiting the lists to 12 fragments per family. Rank distinct partitions by angular agreement weighted by square-root fragment length. Try up to 12 partitions, each in both along-court and across-court roles. The rectangle matcher scores their template hypotheses and takes the highest-scoring match set for the seed frame. [Vanishing-direction grouping](../snufspin/court_segments.py#L23) · [Template selection](../snufspin/court_segments.py#L143)

The direct fit requires two matched markings in each direction. It solves for a homography by placing the projected endpoints of each named template marking on the observed fragment's supporting line, using normalized coordinates and an SVD. Decompose the homography with the fixed `K` to initialize a Euclidean pose. During pose refinement the residual is the **signed perpendicular distance in pixels from each detected fragment endpoint to its projected court line**. A fragment can sit anywhere along its line. The solver uses soft L1 with a **3 px** scale, requires a full-rank six-parameter fit, and checks that the camera is above the court with all four corners in front of it. [Direct homography](../snufspin/court_segments.py#L68) · [Pose initialization and residual](../snufspin/court_segments.py#L97) · [Pose fitting](../snufspin/court_segments.py#L155)

#### 2. Score that candidate on every sampled frame

**Segment score.** Project all named court lines. For each length-filtered fragment and marking, require the fragment to point within **4°** of that marking's candidate vanishing direction. A direction mismatch gives zero weight. Each passing pair gets the product of three terms. [Direction check and assignment](../snufspin/court_segments.py#L119)

- **Alignment.** Exponentiate the negative mean squared perpendicular distance of the two endpoints divided by the square of `max(4 px, width / 120)`. The distance scale is **16 px** at 1920 px wide.
- **Overlap.** Project the fragment onto the marking axis, clip the interval to the projected marking and divide the overlap length by the observed fragment length.
- **Coverage.** Scale from 0.5 to 1 using the overlap divided by the shorter of the projected marking and **350 px**, capped at 1.

The scorer finds the maximum-weight **one-to-one assignment** between fragments and named markings and sums all assigned weights. Assignments of **at least 0.35** contribute to the along-court or across-court support count. Each sampled frame is matched afresh. [Pair score](../snufspin/line_court.py#L62) · [Frame assignment](../snufspin/court_segments.py#L119)

**Paint score.** Clip each projected marking to the visible image and sample along it at roughly **2 px** spacing. Search for a ridge perpendicular to the marking within `±max(1 px, round(width / 960))`, or **±2 px** at 1920 px wide. Count a hit if a smoothed center is at least **12** intensity levels brighter than both flanks at any of the tested distances of 3, 6 and 10 px. A hit earns **+1**, a miss earns **−0.5**, and offscreen portions contribute zero. For the frame to pass, at least three named markings must each have at least 12 samples and hits on at least half of them. These supported markings must cover at least **18% of image width** in visible length in each court direction, or **345.6 px** per direction at 1920 px wide. [Visible sampling and paint score](../snufspin/court_paint.py#L25) · [Named-marking check](../snufspin/court_review.py#L45)

#### 3. Pick the winner

A sample supports the candidate if it **passes the paint check and has at least two segment matches in each direction** on that same frame. Require at least two supporting samples and a strict majority, so the threshold is **four of seven** by default or **two of three** with three samples. Rank eligible candidates by **median segment score** across all samples, including the seed frame, with total paint score breaking ties. Supporting-frame count affects eligibility. The highest-ranked eligible pose becomes the camera, and its projection at `z = 0` becomes the court mapping. If no candidate clears the gate the solver rejects the calibration. [Clip scoring and winner selection](../snufspin/court_segments.py#L177)

#### Automatic court refinement

Automatic GeoCalib runs enable `--refine-court` and `--paint-fallback` by default. Supplied intrinsics require an explicit refinement flag. Use `--no-paint-fallback` to skip extra proposals or `--no-refine-court` to restore the original solver.

Refinement adds a pixelwise temporal median of the validation frames and a 13-frame uniform sample, deduplicated by frame index and capped by clip length. The median supplies an extra LETR proposal and a background for ridge fitting. Only real validation frames vote. Fragments down to 3% of the shorter image dimension participate. The 18 longest fragments seed vanishing points to bound the pair search. All fragments vote, with up to 24 per direction for matching. Convexity, signed area and edge length replace horizontal and vertical separation tests. Search up to 256 new valid rectangles per ordered partition and retain up to 12 spatially distinct hypotheses per image. Match sets that would produce identical seeds are fitted once.

For each physical seed, [paint refinement](../snufspin/court_polish.py) searches along image normals at three decreasing radii and interpolates local contrast peaks with a parabola. At least two markings in each direction must supply observations. A robust fit minimizes point-to-line distances. For estimated intrinsics it includes a log focal scale with prior scale 0.12 and constrains the camera-frame court normal toward the median GeoCalib up vector with a 2° scale. Supplied intrinsics remain fixed. The seed stays in contention. Its polished pose enters the ranking only if its total paint score strictly increases across the real samples plus the median. Eligible poses rank by that total, breaking ties with median segment agreement.

For refinement, the median and a strict majority of at least two real frames must each pass the original paint coverage test and support at least two distinct lines per direction. Each line needs at least 12 samples with 50% hits. Camera height must be 0.5–25 m, the four corners must be in front and form a convex quadrilateral, and the absolute log focal change must be at most 0.25. With GeoCalib, the camera-frame vertical must agree with the estimated up vector within 7°. For supplied intrinsics there is no independent up estimate, so the original joint segment and paint majority is also required. Diagnostics retain the original joint count for comparison and record the stricter paint count as `bidirectional_frames`.

- `--net-tape` approximates the doubles net with two straight spans from the center strap (0.914 m) to the posts (1.07 m). Both halves need ridge support. Their residuals receive a factor of 0.35. Actual sag, singles sticks or other bright lines can bias this approximation.
- `--radial` estimates one OpenCV radial coefficient using GeoCalib's simple radial model. Before final detection it adjusts the coefficient using straightness of long paint ridges with a 0.04 prior scale and a maximum change of 0.08. Focal updates rescale the coefficient to preserve the rectification warp. This model targets mild distortion and does not cover fisheye lenses.
- With refinement and `--paint-fallback`, if no eligible pose survives, OpenCV LSD detects bright fragments on a top-hat filtered median. The solver fits their ridge centers, ranks by length and contrast across color channels, then tries up to 12 distinct fragments as a new source of rectangle proposals. This `median_paint` path also requires both baselines on the median to guard against quarter-turn mismatches that agree with gravity. If it fails, or for explicit `--solver vp-segments --no-refine-court --paint-fallback`, the solver tries shared paint selection when no eligible camera survives. A clear homography seeds a new pose from the strongest matched fragments across frames. The same camera acceptance checks still apply.

### 3.4 Guarded paint fallback, CalTennis import and court review

`--paint-fallback` opts into shared paint selection for the TEXflip crossings path. It runs when individually supported mappings exceed the cross-frame spread limit. It takes up to 24 distinct template hypotheses per sample, deduplicates proposals whose projected landmarks are all within 3 px of an earlier proposal and scores each mapping unchanged over all samples with the paint scorer above. A hypothesis must pass the paint check on a strict majority and at least two samples. With supplied nonzero distortion, the frames and segments are undistorted for scoring and the output mapping retains the intrinsics for use with original video pixels. [Fallback trigger and distortion](../snufspin/court_commands.py#L101) · [Fallback routing](../snufspin/court_commands.py#L191) · [Proposal generation](../snufspin/line_court.py#L196)

Rank eligible mappings by total paint score. Compare the winner with the highest-scoring geometrically distinct alternative, defined by p90 landmark separation greater than `max(6 px, width / 120)`. A margin at or below the larger of **two points per sampled frame** and **2% of the winner's score** is ambiguous. A clear winner exports a plane-only calibration. An ambiguous or unsupported result leaves the clip unresolved. [Paint fallback selection](../snufspin/court_paint.py#L90)

The separate benchmark reference command `import-caltennis` converts a supplied CalTennis pinhole camera using its world-to-camera pose and preserves its distortion coefficients. It checks the annotation filename stem, requires an explicit pixel transform if dimensions differ and verifies above-court camera position and positive landmark depth. Resize uses the half-pixel convention, and the padding modes apply a vertical pixel offset. The import records the applied transform and binds the sidecar to the actual input clip. [CalTennis import](../snufspin/court_commands.py#L68)

`calibrate-court --review-dir` writes per-frame diagnostics, including rejection status, and overlays the accepted geometry and any measured crossings. `review-court` redraws a saved calibration at evenly spaced or explicitly selected frames. On rejection, `calibrate-court` exits with status 1 and reports the failed stage. [Diagnostics and overlays](../snufspin/court_commands.py#L196) · [Saved calibration review](../snufspin/court_commands.py#L126)

### 3.5 Geometry available downstream

A full camera maps world points to camera coordinates with `R · X + t`. Its world-space center is `−Rᵀ · t`. `Camera.project` applies the intrinsics and distortion. `Camera.pixel_ray` undistorts a pixel and rotates its unit viewing direction back into world coordinates. A camera-derived court homography is `K [r₁ r₂ t]`, using the first two rotation columns. `CourtMapping.pixel_to_court` undistorts a source pixel when needed, inverts the homography and returns a point on `z = 0`. It can map a visible court contact on the surface. A measured ball center at bounce sits above that plane by roughly a ball radius. Airborne reconstruction consumes a full camera and estimates depth along its rays. [Camera geometry](../snufspin/calibration.py#L68) · [Court mapping](../snufspin/calibration.py#L108)

### 3.6 Optional player observations

`track-players` accepts the same video and calibration sidecar. It stores video and calibration hashes, presentation timestamps and near/far player slots with pose keypoints and position provenance. Use `review-players` to inspect poses and court positions on sampled frames, and `player-context` to derive movement summaries and optional wrist and ball proximity from a matching ball track. `analyze --players --calibration` validates the sidecars and makes the window’s player observations available to custom classification and reconstruction callables. [Setup and CLI](../README.md#track-and-review-players)

## 4. Reconstruct one airborne flight

`fit-flight` requires a full camera, a ball track for the same video, and a manually chosen inclusive start and end frame for one uninterrupted airborne interval. The model is `X(t) = X₀ + v₀Δt + ½gΔt²`, with `g = (0, 0, −9.80665) m/s²`. It fits six unknowns, the 3D position and velocity at the midpoint of the observed time span. Horizontal velocity is constant. [Flight model and CLI](../snufspin/flight.py#L14) · [Inputs and output](../snufspin/__main__.py#L87)

1. **Collect evidence.** Use measured and manual points within the interval. Record interpolated and predicted points as excluded. Require at least **six observations** spanning **0.12 s**. Convert each observation into a world-space viewing ray. [Evidence selection](../snufspin/flight.py#L32)
2. **Seed from rays.** For each observation, use the linear constraints perpendicular to its viewing direction after subtracting the known gravity term. Solve once on all observations and on triples drawn from up to eight evenly spaced observation indexes. Discard short or ill-conditioned systems. Reproject each seed into source pixels. An inlier lies within `max(3 px, width / 240)` of the observation. Inliers must span at least **0.12 s** and at least **half the observed interval**. Rank the seeds by inlier count, then by the smaller sum of squared errors clipped at the inlier threshold. The winner needs at least six inliers and **60%** of the observations. [Ray seed and robust support](../snufspin/flight.py#L66)
3. **Refine and check the fitted arc.** Minimize source-pixel reprojection residuals on the winning seed's inliers with soft L1 at half the inlier threshold. Require convergence and a Jacobian condition number at most **10⁵**, then recompute support on all measured and manual observations. Sample every video frame between the first and last inlier, including gaps, and require that samples are in front of the camera and the arc stays at or above the court surface. [Pixel refinement and physical checks](../snufspin/flight.py#L107)
4. **Report the supported interval.** An accepted result includes `metric_track`, inlier frames, reprojection errors, position and velocity at the first sample, and the speed summary. The output spans the first through last supporting observations even if the requested window is wider. An unresolved fit returns a reason, a null metric track and unavailable speed. The model covers one free flight under fixed gravity. Metric depth and speed accuracy on real video still require independent 3D reference measurements. [Flight result](../snufspin/flight.py#L126) · [Validation history](trajectory-decisions.md#3d-reconstruction)

## 5. Shot reports and extension points

`analyze` walks the supplied shot windows in order. Each window must end after contact, and adjacent windows can share one endpoint. It gathers the available 2D points from the inclusive window, counts tracked frames, and calls the classifier and reconstructor independently with a `ShotInput` containing the video, shot and points. By default both callables return the supplied fields. `ShotLabels` can hold stroke, intent, a list of spin tags and source. The Python API accepts a replacement classifier returning `ShotLabels` and a replacement reconstructor returning `MetricTrack`. Either can return `None` when evidence is insufficient. The CLI currently uses manual windows and supplied labels or trajectories. Automatic event spotting, classification, bounce reporting and dead-time removal remain product work. [Shot analysis API](../snufspin/pipeline.py#L31) · [CLI invocation](../snufspin/__main__.py#L131) · [Research and product scope](trajectory-decisions.md)

Speed comes from the sum of distances between successive metric samples divided by the corresponding video elapsed time, multiplied by 3.6 for km/h. Samples must have finite coordinates and unique increasing frame indexes inside the shot. Fewer than two samples give an unavailable speed. The report names the reconstruction method, the sample time window and count, and whether both requested boundaries are covered. This is an **average over the sampled interval**. The first-sample velocity in a flight report describes the fitted state at that sample. [Speed calculation](../snufspin/pipeline.py#L59) · [Flight velocity](../snufspin/flight.py#L137)

## 6. Verification and updates

Run `python -m unittest discover -s tests -v` for regression coverage. The suite exercises video-bound sidecars, legacy tracking and evaluation, overlays, synthetic court geometry, paint checks and known 3D flights with irregular timestamps and outliers. Follow the README for runtime dependencies, model setup and the synthetic CLI example. The tracking archive holds frozen reviewed cases. The trajectory decision log records comparative benchmarks, limitations and pending experiments. [Tests](../tests) · [Setup and commands](../README.md) · [Tracking benchmark archive](../benchmarks/tracking/README.md) · [Trajectory decisions](trajectory-decisions.md)

Update this document when a feature reaches `main` after its testing and benchmarking are complete. Update the affected data contracts, CLI or API paths, defaults, thresholds and failure behavior against the merged implementation. Link the benchmark report or decision that supports the change and refresh the source baseline at the top. Track work in progress and experimental results in the decision log or benchmark notes until the feature reaches `main`.

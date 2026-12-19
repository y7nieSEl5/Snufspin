# Synthetic rally tagger

## Current hit detection work

Use the [competitive hit detector](competitive-hits.md) for the next assisted review. It matched 147/154 with six extras on the same development clips. The [command](competitive-hits.md#run-on-one-clip) outputs a complete list and an edit log. Keep it opt-in until a fresh recording-level test.

Use WASB Tennis at stride 1. The [opt-in contact rescan](reacquire.md) uses full-frame and far-court detections from the same model, with optional player motion. It leaves the reconstruction track intact. The development control matched 133/154 reviewed hits with nine extras at ±100 ms on 18 clips. The [original independent C review](independent-c.md) predates that rescan.

The [RacketVision comparison](detector-replay.md) is closed. No second detector is needed. See the [decision log](../../../docs/trajectory-decisions.md#hit-tagging-and-benchmark-priority) and [remaining misses and related studies](contact-prior-work.md#what-the-wasb-rescan-kept) for context. The [graph, direction and interaction trials](joint-trials.md) retained the original rescan. The additional serve recoveries varied with training seeds.

## Synthetic training and frame models

See [offline activity sequences](activity.md) for the eight-state simulator, matched binary control and optional player-motion audit.

The frame-clock results and the current training and inference commands are in the [v5 benchmark](frame-v5.md).

The Burn tagger trains from fresh weights on procedurally generated rallies. Each hit changes the velocity and spin at the position reached by the preceding arc. The renderer uses one camera and one exposure clock per rally. Measured noise comes from the [GridTrackNet WASB audit](../../tracking/wasb-audit.md). The 16 gap durations and the two-frame hand latch are in [gridtracknet-noise.json](gridtracknet-noise.json). Near and distant placements share that measured motion. The placement probabilities are simulation settings. The original synthetic experiments reserved CalTennis for evaluation. The [CalTennis follow-up](caltennis-experiments.md) promotes two reserve dates to training and preserves the historical clips.

A clean sample tracks the ball, including an out-of-play ball in the dead state. Distractors receive a negative cleanliness label and no phase loss. The first clean in-play observation after each hit supplies its onset and timing target. An entirely missed shot still contributes a reference event. Cropping a rally preserves the original observation labels.

With `--timelines`, each example has zero, one or two points with probabilities 10%, 60% and 30%. Quiet spans last 4–12 seconds and can precede or follow play. A low final shot may strike the net. Its simulated speed drops at the mesh and its subsequent fall is dead. Omitting the flag preserves the seeded single-rally generator.

The timeline generator samples focal length uniformly from 850–1,850 px. The historical single-rally and two-arc generators keep their original 920–1,450 px range. All new motion comes from sampled parameters and the synthetic camera. The only external noise templates are the existing GridTrackNet gaps and short hand latch.

- Each timeline has 2–4 stationary spots distributed across 2–98% of frame width and 5–95% of frame height. A burst alternates between two of these spots for 3–6 runs with 1–5 missing frames between runs. Active-play replacements can revisit the same spots.
- Synthetic tracks last 5–90 frames before clipping, visibility loss or the end of an arc. Each track draws one per-axis jitter limit with equal probability of zero, 0.1–0.4 px or 1–2 px. Zero gives exact repeated pixels on stationary tracks.
- World-space walks move horizontally at 0.5–2.5 m/s. Carried, bouncing and rolling balls belonging to the target court are clean and dead. Shoe and shirt tracks are distractors. Adjacent-court balls use the flight and bounce integrator and stay at `y < −3 m` or `y > 14 m`. They are distractors even when a full arc is visible.
- On 60% of sampled serve openings, the server bounces the ball vertically in place before the toss. Floor contacts and hand taps in this routine generate no shot events or onset labels. A later crop can remove part or all of the routine.

The frozen checkpoints use 35 features per detection including the calibrated ray, angular jumps, log gaps and ground-plane position. Five residual convolutions with dilations 1, 2, 4, 8 and 16 precede four transformer layers of width 160. At each layer, the four attention heads use fixed additive biases for signed separation `d = key time − query time` in seconds. The biases are `−3|d| − 2.5d`, `−3|d| + 2.5d`, `−10|d|` and zero. The first two favor opposite temporal directions, the third favors nearby observations and the fourth has unrestricted range. Schema 1 weights still load with the original two convolutions and standard attention.

The optional [player-aware input](players.md#full-body-scale-and-the-rally-token) adds nine pooled features per side, signed elevation and an image-border flag. Use the same 55 columns for singles, drills and doubles. Checkpoint schema 3 selects this input. The historical v3 experiment below uses checkpoint schema 2. The [v4 benchmark](pose-v4.md) compares synthetic player context with a matched ball-only control and checks both on the frozen review.

Training samples one overlapping window per timeline per epoch. The same 12-second contexts and disjoint six-second interiors are used at training, validation and inference. Context affects attention and convolution but only interior labels contribute to loss. Validation scores every interior. Synthetic validation loss selects the checkpoint. CalTennis is excluded from training and checkpoint selection.

The global decoder scores skipping with `log(1 − p_clean)` and keeping with `log(p_clean) + log p(phase | clean)`. It subtracts the skip score from both alternatives. Only retained incoming detections count toward the four observations spanning at least 120 ms. At the first retained observation a cropped flight competes against an onset using the residual clean probability after accounting for onsets. The decoder corrects positive loss weights of 5 for distractors and 12 for onsets and charges two log-score units for ending a flight.

## Reproduction on sc4

Run from the checkout root with a CUDA device available. Use new output paths for each run. Set STAGE2 to the existing real-physics checkpoint directory for downstream reconstruction.

~~~sh
cargo build --locked --release --manifest-path rust/shot-model/Cargo.toml
bin=rust/shot-model/target/release/snufspin-shot
tools=benchmarks/trajectory/rally-tagger
run=outputs/rally-tagger/v3
mkdir -p "$run"
"$bin" generate-rallies "$run/train.jsonl" --timelines --rallies 15000 --seed 931
"$bin" generate-rallies "$run/validation.jsonl" --timelines --rallies 480 --seed 932
"$bin" generate-rallies "$run/test.jsonl" --timelines --rallies 640 --seed 933
"$bin" train-rallies "$run" "$run/model" --epochs 20 --batch-size 32 --seed 831
"$bin" infer-rallies "$run/model" "$run/test.jsonl" "$run/synthetic-pred"
"$bin" infer-real-physics "$STAGE2" "$run/synthetic-pred/shots.jsonl" "$run/synthetic-pred/physics.jsonl"
python3 "$tools/score.py" "$run/test.jsonl" "$run/synthetic-pred"
pred="$run/synthetic-pred"
python3 "$tools/physics.py" "$pred" --prepare "$run/test.jsonl"
"$bin" infer-real-physics "$STAGE2" "$pred/oracle-shots.jsonl" "$pred/oracle-physics.jsonl"
python3 "$tools/physics.py" "$pred"
python3 -m unittest discover -s "$tools"
~~~

### Additional downtime-only check

Use a fourth seed and keep only complete synthetic timelines with no reference events. Selection reads the generated event list before inference and does not depend on model output. The scorer counts every call on these clips as a false positive. The standard 640-timeline test still includes all of its original downtime and all of its hit references.

~~~sh
"$bin" generate-rallies "$run/challenge-all.jsonl" --timelines --rallies 5000 --seed 934
python3 - "$run" <<'PYTHON'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
with (root / "challenge-all.jsonl").open() as src, (root / "challenge.jsonl").open("x") as dst:
    for line in src:
        if not json.loads(line)["events"]:
            dst.write(line)
PYTHON
"$bin" infer-rallies "$run/model" "$run/challenge.jsonl" "$run/quiet"
python3 "$tools/score.py" "$run/challenge.jsonl" "$run/quiet"
~~~

For a measured clip, supply a JSONL row with a unique string `id`, the same calibrated pinhole `camera` as a ShotInput, and ordered `samples` containing `time_s` and undistorted `pixel` pairs. Use seconds since the start of the clip. The output file `events.jsonl` gives clip-relative racket times. Each row of `shots.jsonl` has the matching shot ID and unmarked physics input with times relative to that hit.

## Annotate the three full clips

Double-click [Rally Review.command](Rally%20Review.command) on macOS. You can also start the local server from the checkout root.

~~~sh
python3 benchmarks/trajectory/rally-tagger/annotate.py --open
~~~

It uses Python 3, FFmpeg and FFprobe. It finds `outputs/caltennis-pilot` in the current or main checkout, or accepts `--pilot PATH`. The first launch builds seekable 1920×1088 playback copies and checks every presentation timestamp. Keep the server running while labeling. No predictions or old annotations are shown.

1. Set frame 0 to **L** for live play or **D** for downtime. A state extends up to the next change. If a point is already in progress, start live and only mark contacts you see.
2. Use **Space** to play or pause, **← / →** to step, **Shift + ← / →** to jump a second and **[ / ]** to jump between annotations. Click the video to zoom and drag to pan. You can also type a zero-based frame number.
3. Mark each racket contact with **1** for near, **2** for far or **H** for unknown. A hit starts live play automatically if necessary. Set **D** on the first frame after play ends. For consistent timing, mark the best estimate of contact even when the ball is occluded. Flag approximate frames in the details panel. They still count as hits.
4. **B**, **N** and **M** add optional bounces, net contacts and notes. They do not change play state. Select a mark and step to another frame to move it. The automatic play start follows its hit. Explicit state changes stay where you placed them.
5. **Finish clip** confirms every hit and state change through the last frame. After confirming all three clips, choose **Export → Export labels**. Editing after export requires another export to update the scoring snapshot.

Drafts autosave to `outputs/rally-tagger/annotations/session.json`. Use **Export → Download draft** for an extra copy. To restore one, stop the server, back up the current session file and put the downloaded JSON in its place before restarting. Final `reviewed.json` and `marks.jsonl` go beside the draft, separate from the committed benchmark snapshots.

~~~sh
python3 benchmarks/trajectory/rally-tagger/score.py outputs/rally-tagger/annotations/marks.jsonl outputs/rally-tagger/v2/real-pred
~~~

Full-clip scores include every call once. The additional `downtime_100ms` statistic counts unmatched calls inside downtime after matching against the entire clip, so a correctly matched hit near a state boundary incurs no extra penalty.

## CalTennis check

Set CALTENNIS to the snapshot root and PILOT to the directory containing the three cached pilot tracks and their provenance. The [inventory](caltennis-split.jsonl) groups recordings by date, marks duplicate files, and reserves 89 unique videos across 93 files. The [pilot marks](../pilot-flights.json) cover selected flights. The [full review](reviewed.json) covers all 3,596 frames of each clip. It contains 63 racket contacts, 62 marked bounces and four net contacts. Only the racket contacts are hit references. The [earlier interval review](reviewed-intervals.json) remains available to reproduce the historical results below. Use one review at a time. The clips overlap.

Frame indices are zero-based and both interval endpoints are inclusive. To score a new review, supply only the reviewed clips, each with a continuous frame range and all marked racket contacts in it. An empty hit list is valid for a quiet interval. Optional `quiet_frames` pairs add disjoint, fully reviewed stretches without contacts. They contribute calls to combined precision and have a separate calls-per-minute denominator. Gaps between reviewed ranges are unscored.

~~~sh
python3 "$tools/pilot.py" "$CALTENNIS" "$PILOT" "$run/full" --reviewed "$tools/reviewed.json"
"$bin" infer-rallies "$run/model" "$run/full/inputs.jsonl" "$run/real-pred"
"$bin" infer-real-physics "$STAGE2" "$run/real-pred/shots.jsonl" "$run/real-pred/physics.jsonl"
python3 "$tools/score.py" "$run/full/marks.jsonl" "$run/real-pred"
~~~

### Full-clip evaluation

Both models were trained and selected on synthetic data before the full review was complete. They received the same measured tracks and camera parameters. The exported inference inputs matched the earlier inputs byte for byte, as did the rerun v2 event and shot files. No manual hits, play states or bounce marks entered inference.

Every marked racket contact counts toward recall, including contacts after multiple bounces and those with poor visibility. Matching is one-to-one over the whole clip. An unmarked contact has no reference time, so a call there can count against precision. Mar 4 includes an off-camera serve, and many near-side swings on Mar 9 leave the frame. All exported hit times were used as marked. The scores measure agreement with the marks on these three clips.

| Model | Tolerance | Matches / 63 | Calls | Precision | Recall | Median matched error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v2 | ±50 ms | 33 | 95 | 34.7% | 52.4% | 6.9 ms |
| v3 | ±50 ms | 36 | 98 | 36.7% | 57.1% | 12.4 ms |
| v2 | ±100 ms | 40 | 95 | 42.1% | 63.5% | 10.8 ms |
| v3 | ±100 ms | 44 | 98 | 44.9% | 69.8% | 18.6 ms |

| Clip at ±100 ms | Marked hits | v2 matches / calls | v3 matches / calls | Unmatched calls in downtime, v2 → v3 |
| --- | ---: | ---: | ---: | ---: |
| Mar 4 | 10 | 6 / 28 | 7 / 28 | 11 → 13 |
| Oct 2 | 27 | 22 / 31 | 22 / 34 | 0 → 0 |
| Mar 9 | 26 | 12 / 36 | 15 / 36 | 7 → 7 |

Both models found 39 of the same hits at ±100 ms. V3 gained five and lost one. On Oct 2, players obscured some bounces. Four pairs of consecutive hits within live play had two marked bounces between them. Both models found the following hit in two of those four cases. The [two-arc model](../../../rust/shot-model/README.md#fresh-two-arc-neural-front-end) still allows at most one bounce between hits. Missing bounce marks do not establish that a shot was a volley.

### Live play and downtime

The boundaries are approximate. With full state labels and `shots.jsonl`, the scorer reports `shot_window_agreement`. It treats the union of predicted windows from each estimated hit through its last retained detection as live play. The rest is downtime. A contiguous labeled interval passes if the prediction agrees for **more than half its duration**. The time percentage pools seconds within each state. The two measures give short pauses different weight.

| Labeled state | Duration | v2 intervals passed | v3 intervals passed | v2 time agreement | v3 time agreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| Live | 123.91 s | 10/10 | 10/10 | 85.2% | 83.4% |
| Downtime | 56.08 s | 4/9 | 3/9 | 44.0% | 45.0% |

The difference of one downtime interval comes from a 0.27 s pause on Mar 9 (44.06–44.33 s). These figures measure shot coverage. A window can span a long detection gap, and play already underway at the start of a clip can lack an opening hit. A shot that starts during play can therefore cover part of a pause even when there are no new calls in the pause. The hit metrics above are independent of the interval-majority rule.

V2 made 18 unmatched calls during downtime (19.3/min) and v3 made 20 (21.4/min). Even counting only calls at least one second from both ends of a pause leaves 15 for v2 and 16 for v3. Ten of those 16 v3 calls occurred in the long Mar 4 pause (9.08–38.56 s) and six in the Mar 9 pause (23.62–34.33 s). Loose boundaries explain only a small part of the problem.

The fixed physics checkpoint returned 21 two-arc fits, 58 single-arc fits and 16 unresolved calls for v2, versus 22, 64 and 12 for v3. Those counts include unmatched calls. The annotations do not establish landing or spin accuracy.

### Where the v3 errors occur

Run the [offline audit](audit_errors.py) on the same cached tracks, full review and prediction directory used above. It writes one row per call to `calls.csv`, one per missed hit to `misses.csv` and the aggregate comparisons to `summary.json`. The deltas are call time minus mark time, in milliseconds. No model runs or threshold changes are needed.

~~~sh
python3 "$tools/audit_errors.py" "$PILOT" "$run/real-pred" "$run/diagnostic"
~~~

Keep the 44 one-to-one matches at ±100 ms fixed. Of the 54 unmatched calls, 20 start in labeled downtime. The other 34 fall into these neighborhoods of marked events, using ±300 ms for each event type. The audit retains overlaps. None occurred here.

| Clip | Near hit | Near bounce | Near net | None | Live false positives | Misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mar 4 | 1 | 0 | 0 | 7 | 8 | 3 |
| Oct 2 | 3 | 0 | 2 | 7 | 12 | 5 |
| Mar 9 | 5 | 2 | 2 | 5 | 14 | 11 |
| Total | 9 | 2 | 4 | 19 | 34 | 19 |

All nine near-hit calls pair one-to-one with distinct misses. Four were early and five late, by 108–291 ms. Of the other ten misses, three had a nearest call 300–500 ms away and seven had none within 500 ms. Six of those ten fell inside a predicted shot window. All ten had at least six raw detections in the following 300 ms, which could include distractors. A merged shot or a track switch merits inspection in these cases.

At ±100 ms from a bounce or net contact, only one bounce and two net contacts remain close to a live false positive. The wider window catches calls near all four marked net contacts. These counts describe proximity. Some bounces were obscured, and the labels alone cannot identify what the detector tracked.

#### Can stage2 reject downtime calls?

Stage2 returned no trajectory for 7/20 downtime calls and 1/44 matched hits. All 13 resolved downtime calls used the one-arc fallback. Among matched hits, 27 used that fallback and 16 had two-arc fits.

The exported `speed_kmh` averages the fitted incoming path. The audit also estimates contact position and early speed by fitting a line per coordinate over the first 100 ms of supported incoming samples and extrapolating to the predicted contact. It requires at least three samples and a first sample within 150 ms of contact. Only 6/20 downtime calls and 31/44 matches qualify. Their median early speeds were 73.7 and 69.9 km/h respectively. All six downtime estimates fell within the court padded by 3 m on every side and 0–3.5 m in height.

For resolved calls, the median per-shot reprojection error was 4.54 px in downtime and 1.28 px on matches. The audit projects every fitted sample through its calibrated camera and compares it to the same-time input detection. The support check below flags a fit if fewer than 60% of its samples with confidence ≥0.45 reproject within 8 px, pooling both arcs. This tests consistency with the input track, which can also be high for a distractor.

| Exploratory rejection rule | Downtime removed / 20 | Live errors removed / 34 | Matches lost / 44 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| No filter | 0 | 0 | 0 | 44.9% | 69.8% |
| Unresolved | 7 | 4 | 1 | 50.0% | 68.3% |
| Low reprojection support | 3 | 5 | 5 | 45.9% | 61.9% |
| Unresolved or low support | 10 | 9 | 6 | 52.1% | 60.3% |
| Launch over 1 m into the wrong half for the decoded direction | 1 | 7 | 1 | 48.3% | 68.3% |
| Median distance to horizon ≤0.5% of image height | 7 | 1 | 0 | 48.9% | 69.8% |
| Median distance to horizon ≤1% | 9 | 2 | 0 | 50.6% | 69.8% |
| Median distance to horizon ≤2% | 11 | 8 | 2 | 54.5% | 66.7% |

On Mar 4, nine downtime tracks had a median perpendicular distance to the calibrated court horizon of at most 10.88 px (1% of frame height). This rule removed no downtime calls on Mar 9. On the same three clips with v2 it removed four downtime calls and five live errors with no matches lost. These checks reuse the same cameras. Validate the rule on independent footage before enabling it.

On Mar 9, the median of each track’s median pixel speed was 970 px/s in downtime and 964 px/s for matched hits. The downtime call `mar9-20` at 30.49 s ran at 1,138 px/s, with estimated launch (−2.16, 2.38, 1.77) m, early speed 82.3 km/h and median error 1.87 px. A plausible fit alone cannot establish that this was the ball in play. Boundary uncertainty also matters. The first Mar 4 call at 4.547 s was about 9 ms before the first live interval and remains an unmatched downtime call under the frozen scoring rule.

## First run (schema 1)

This historical run used 6,144 training rallies, 384 validation rallies and 512 test rallies with seeds 731, 732 and 733. Epoch 8 had the lowest synthetic validation loss (0.48177). The scorer matches events one-to-one within a fixed tolerance, maximizing match count then minimizing total absolute timing error. The median below is conditional on matching. Removing all labels before inference reproduced the synthetic event and shot files byte for byte.

| Sample | Tolerance | Hits | Calls | Matches | Precision | Recall | Median error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 synthetic rallies | 50 ms | 2,491 | 2,584 | 1,862 | 72.1% | 74.7% | 13.0 ms |
| 512 synthetic rallies | 100 ms | 2,491 | 2,584 | 2,165 | 83.8% | 86.9% | 16.1 ms |
| Three reviewed intervals, 14.9 s total | 100 ms | 10 | 11 | 8 | 72.7% | 80.0% | 25.0 ms |

Six synthetic hits lacked a clean onset. Of 2,584 decoded synthetic shots, 1,455 yielded a two-arc ODE fit, 1,095 used the one-arc fallback, and 34 were unresolved. These counts measure reconstruction coverage. They include incorrect calls.

The short intervals were selected from known active play and reviewed after inference. Racket overlap and occlusion make some frame marks approximate. Mar 4 missed the serve, Oct 2 matched all three hits, and Mar 9 produced three extra calls and one miss at 100 ms. The sample is too small for a general real-world accuracy estimate. Across the full three minutes, 9 of the 15 earlier preliminary marks matched within 100 ms. Most of the 150 calls fell outside the intervals reviewed at the time.

## Original timeline run (schema 2)

The original 5–30-frame timeline generator is available at commit `9ccc94f`. Its training, validation and test seeds were 831, 832 and 833. The extended generator uses new data seeds and keeps the same model schema, optimizer seed and 20-epoch schedule.

Epoch 20 of 20 gave the lowest validation loss, 0.20473. The 15,000 training timelines contained 87,988 hits, 87,111 supervised onsets, 1,531 dead-only examples and 2,569 net contacts. The new validation set includes downtime, so its loss is not directly comparable with the first run. The historical test regenerated byte for byte with seed 733. On all 640 new test timelines, removing labels before inference reproduced both prediction files byte for byte. All 3,955 reference hits count toward recall, including 40 without a clean onset.

| Synthetic test | Model and decoder | Tolerance | Calls | Matches | Precision | Recall | Median error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 historical rallies | New, soft skip | 50 ms | 2,460 | 2,133 | 86.7% | 85.6% | 10.9 ms |
| 512 historical rallies | New, soft skip | 100 ms | 2,460 | 2,356 | 95.8% | 94.6% | 12.7 ms |
| 640 timelines | Original, hard cutoff | 100 ms | 5,999 | 3,167 | 52.8% | 80.1% | 18.8 ms |
| 640 timelines | Original, soft skip | 100 ms | 6,023 | 3,208 | 53.3% | 81.1% | 18.9 ms |
| 640 timelines | New, hard cutoff | 100 ms | 3,873 | 3,588 | 92.6% | 90.7% | 14.1 ms |
| 640 timelines | New, soft skip | 100 ms | 3,878 | 3,598 | 92.8% | 91.0% | 14.1 ms |
| 640 timelines | New, soft skip | 50 ms | 3,878 | 3,214 | 82.9% | 81.3% | 12.2 ms |

The hard-cutoff control used commit `12963ae` with the same weights and inputs as each corresponding soft-skip run. On the 73 dead-only timelines the original model emitted 107 calls with hard filtering and 108 with soft skipping. The new model emitted zero with either decoder. The encoder, training schedule and generator changed together, so this comparison only isolates the decoder change, including its opening rule.

### CalTennis holdout

Four additional visually reviewed quiet spans totaling 34.02 seconds were frozen before training. The active and quiet spans together cover 48.92 seconds. The earlier model had already been run on these clips. These measurements describe the reviewed intervals only.

| At 100 ms | Original, hard cutoff | New, soft skip |
| --- | ---: | ---: |
| Active hits matched | 8/10 | 7/10 |
| Active precision | 8/11 (72.7%) | 7/8 (87.5%) |
| Median matched timing error | 25.0 ms | 14.5 ms |
| Quiet calls | 19 (33.5/min) | 11 (19.4/min) |
| Combined precision | 8/30 (26.7%) | 7/19 (36.8%) |
| Combined recall | 80.0% | 70.0% |
| Calls across all three minutes | 150 | 95 |
| Matches to 15 sparse pilot marks | 9 | 8 |

All 11 remaining quiet calls occurred on Mar 4. Both models missed its opening serve and matched all three Oct 2 hits. The new model lost the Mar 9 match near 36.40 s, emitting a call at 36.02 s. Its two decoders gave the same reviewed counts. With only ten fully reviewed hits, the change of one hit moves recall by ten percentage points. That review could not measure full-minute precision. The synthetic downtime result substantially overstates real-world rejection.

### Downstream landing accuracy

The fixed `stage2-fresh-160x4-731-spin-calibrated` model processed all 3,878 predicted shots. It returned 1,934 two-arc fits, 1,842 single-arc reconstructions and 102 unresolved results. Of 3,598 hits matched at 100 ms, 3,163 had a reference first landing before a volley or net interception. The error is Euclidean distance on the court plane.

The bounds oracle uses the true contact time and all measured pixels until the next hit or second bounce, whichever comes first. The clean oracle also removes distractors and dead observations. Both retain localization noise and missed frames. Neither gets a bounce mark. The predicted, bounds and clean inputs returned landings for 2,928, 2,659 and 2,944 of the 3,163 eligible shots respectively.

| Matched subset | Input | Median | 90th percentile | Within 1 m |
| --- | --- | ---: | ---: | ---: |
| Both returned a landing (2,906) | Predicted | 0.170 m | 3.739 m | 2,094 |
| Both returned a landing (2,906) | Clean oracle | 0.169 m | 3.592 m | 2,082 |
| All three returned a landing (2,532) | Predicted | 0.143 m | 3.045 m | 1,903 |
| All three returned a landing (2,532) | Bounds oracle | 0.211 m | 6.959 m | 1,704 |
| All three returned a landing (2,532) | Clean oracle | 0.141 m | 3.013 m | 1,892 |

The small median difference coexists with long error tails. These are conditional synthetic estimates. The pilot clips lack verified court-plane landing coordinates.

## Extended downtime run (v3, schema 2)

The 15,000 training timelines contained 87,449 racket contacts and 86,293 clean onsets. The generator produced 21,577 constant-pixel runs of at least five frames in training, including 102 lasting 90 frames. Sampled training focal lengths spanned 850.03–1,849.89 px. The training, validation and test files were generated in an isolated source copy with only the GridTrackNet noise file and the scorer staged under benchmarks. No CalTennis inputs, predictions, labels or calibration files were used for this run.

The new tagger trained from scratch with the same architecture, optimizer seed and schedule as v2. Epoch 20 had the lowest synthetic validation loss (0.24877). The new test included 3,779 reference hits, including 44 without a clean onset. Stripping labels reproduced both the event and shot files byte for byte. The original 512-rally generator still reproduced its test file byte for byte.

| Synthetic test at ±100 ms | v2 precision / recall | v3 precision / recall | v2 → v3 matched hits | v2 → v3 median matched error |
| --- | ---: | ---: | ---: | ---: |
| 640 extended timelines, seed 933 | 89.1% / 89.8% | 93.6% / 90.9% | 3,395 → 3,435 | 15.0 → 13.2 ms |
| 640 original timelines, seed 833 | 92.8% / 91.0% | 92.3% / 91.4% | 3,598 → 3,614 | 14.1 → 13.6 ms |
| 512 single rallies, seed 733 | 95.8% / 94.6% | 95.9% / 94.7% | 2,356 → 2,359 | 12.7 → 11.4 ms |

At ±50 ms on the extended test, precision and recall changed from 79.1% / 79.8% to 84.0% / 81.6%. The new model emitted 3,671 calls, including 3,084 matches within 50 ms.

| Synthetic downtime only | Clips | v2 false calls (affected clips) | v3 false calls (affected clips) |
| --- | ---: | ---: | ---: |
| Independent subset, seed 934 | 499 | 48 (42) | 0 (0) |
| Extended test, seed 933 | 62 | 12 (11) | 0 (0) |
| Original timeline test, seed 833 | 73 | 0 (0) | 4 (4) |

The original downtime subset regressed. The other two checks measure rejection on draws from the new simulator and do not establish real-footage performance. Both checkpoints were frozen before the full review.

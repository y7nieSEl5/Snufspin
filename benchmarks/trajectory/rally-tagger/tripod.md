# Tripod validation and calibrated WASB association

Keep Combined (v3 plus v5b-real) on the original multi-frame path. Use the service-line acceptance check for camera refinement. Stage2 remains frozen and outside contact detection. All proposals are offline. No video is cut.

## Evaluation groups

* P1–P3 are the primary new tripod validation set. They use two offset behind-baseline views of one March 5, 2026 session. Both cameras were about 1.72 m high. The projected court floor grid covers about 92% and 99% respectively in the sense that this fraction of the grid falls in the image. Selection used camera geometry, activity previews and data integrity before running the detector. There is significant glare in the second view. This is one new date, with limited diversity.
* V1–V2 remain downtime checks. V3 is an unscored two-ball sequence. V4–V5 are one elevated fisheye stress case with 106 reviewed hits. The five reused historical clips are regression checks only.
* T1–T3 remain sealed. Never combine these groups to choose a threshold.

P1 uses manifest index 39, frames [15900,23100). P2 and P3 use index 41, frames [0,9000) and [9600,18600). The March 5 MP4s lack their final indexes even though their source hashes match. We recovered only video from the complete packet prefixes, borrowed decoder headers from the matching March 4 encoder, and used the acquisition timestamp arrays for presentation times. The audio packet cadence is a coarse cross-check, not frame-level ground truth. Index 38 failed decoding and was excluded. The original MP4 clocks cannot be independently recovered. Keep results separate from intact recordings. All 25,200 review frames match the recovered inputs and sidecar clock to the precision of the timestamp export.

## Frozen evaluation

Use the sc4 environment from [rally validation](rally-validation.md). The existing batch lives at ../tripod/batch next to the experiment checkout. The [frozen hashes](tripod.sha256) apply to that run. Predictions are hidden in review. Mark states by hand starting on frame zero. Keep intentional delayed returns live. Mark unresolvable sequences Unsure. Finish all clips before scoring. Use the existing [retention criteria](rally-validation.md) and report ±50 and ±100 ms matches, endpoint loss, split or lost rallies, live retention, downtime removal and active-clip downtime separately. The primary trimming policy is the two-path quiet policy with the original stall veto. The guarded single path is a control.

~~~sh
"$py" "$b/tripod_score.py" ../tripod/batch PATH_TO_COMPLETED_SESSION_JSON
~~~

For a fresh reproduction, use an empty directory and the same binary, checkpoints and CalTennis revision. Hashes may differ with different encoder builds. Keep private videos, tracks and labels outside Git.

~~~sh
root=../tripod-repeat
for source in 39 41; do "$py" "$b/tripod_source.py" "$root" "$source"; done
CUDA_VISIBLE_DEVICES=1 "$py" "$b/fresh_batch.py" track "$root" p1 p2 p3
args=(--gpu 1 --binary ../adaptive/target/release/snufspin-shot --v3 "$HOME/Projects/snufspin-pose-tagger.ygGsi3/models/ball" --v5 ../abcd/v5b-real)
"$py" "$b/offline_reference.py" "$root" tripod "$root/reference" "${args[@]}"
"$py" "$b/video_integrity.py" "$root" "$root/reference/tracks.jsonl" "$root/reference/proposed.jsonl" "$root/guarded.jsonl"
mkdir "$root/link"
"$py" "$b/tracklet_trial.py" "$root" 1 link "$root/link/tracks.jsonl"
"$py" "$b/detect_contacts.py" "$root/link/tracks.jsonl" "$root/link/combined" "${args[@]}"
"$py" "$b/quiet_intervals.py" "$root/reference" "$root/link" "$root/guarded.jsonl" "$root/quiet.jsonl"
"$py" "$b/annotate.py" --blind "$root/tripod" --output "$root/labels" --open
~~~

## Lens order ablation

V4 and V5 only. The same spacing-one WASB candidates, original PTS, model weights, calibration, thresholds and review masks were used. Both arms run WASB on the original image. Late maps the chosen path to a virtual pinhole image. Early maps all candidates and the greedy prior before association, including before recurrent filtering and tracklet linking. Invalid or out-of-view points are dropped. This also changes the scale of pixel thresholds and which points survive near the image edge.

| Association | Order | Hit calls | Hit matches 50 / 100 ms | Bounce matches 100 ms / calls |
|---|---|---:|---:|---:|
| Original DP | Late | 67 | 26 / 33 | 23 / 59 |
| Original DP | Early | 63 | 25 / 32 | 24 / 57 |
| Clutter filter | Late | 31 | 17 / 25 | 18 / 28 |
| Clutter filter | Early | 36 | 19 / 23 | 21 / 31 |
| Filter and link | Late | 33 | 19 / 28 | 21 / 37 |
| Filter and link | Early | 37 | 20 / 25 | 23 / 42 |

The baseline traded one true hit for three fewer false calls at 100 ms. There is no consistent hit improvement. Retain late correction by default. Early correction remains a replay option. V1–V3 pinhole tracks matched exactly in each paired comparison. Use the validation reproduction commands with the extra --early flag on tracklet_trial.py. Score with review_audit.py and the confirmed revision 443 policy.

## Fixed consumer camera

Use a separate calibration for each physical lens, export mode, crop and resolution. Keep stabilization and reframing off. Capture complete checkerboards at varied orientations and distances, including near all four edges. Use separate images to check each model. The dimensions below count internal corners. Inspect held-out reprojection errors and edge coverage. A dewarped export may need little or no additional correction. Never apply an unrelated fisheye profile.

~~~sh
"$py" "$b/lens_fit.py" fisheye wide.json --corners 9 6 --fit wide/fit/*.png --check wide/check/*.png
"$py" "$b/lens_fit.py" pinhole dewarp.json --corners 9 6 --fit dewarp/fit/*.png --check dewarp/check/*.png
"$py" "$b/lens_track.py" wide.mp4 wide.json pose.json late
"$py" "$b/lens_track.py" wide.mp4 wide.json pose.json early --cache late/candidates.json --early
"$py" "$b/detect_contacts.py" late/input.jsonl late/combined "${args[@]}"
~~~

The pose JSON needs position_m and world_to_camera in the existing court convention. Checkerboards estimate lens geometry alone. Candidate caches must match the video hash. The WASB runner uses the sc4 upstream checkout and existing weights. Fit and projection tests use simulated boards. No real GO 3S calibration or accuracy claim is available yet.

## Completed tripod review, revision 312

All three reviews were complete and matched the frozen video hashes and clocks. No frames or approximate contacts were masked. All nine pre-review prediction checksums passed. The September test remains sealed.

The predeclared three-clip score for Combined was 83/107 matched from 168 calls at ±50 ms (49.4% precision, 77.6% recall) and 95/107 at ±100 ms (56.5%, 88.8%). P1 was explicitly flagged as simultaneous two-ball activity. Both of its marked hits matched at ±100 ms, with 47 calls. The other 45 calls cannot be assumed to be mistakes without exhaustive labels for both balls. Keep the full score for provenance. The following breakdown separates P1 after review. P2 and P3 are two excerpts from **one camera in one session**.

| Combined | Marked hits | Calls | Matched ±50 ms | Matched ±100 ms | Calls in downtime |
|---|---:|---:|---:|---:|---:|
| P1, multi-ball | 2 | 47 | 1 | 2 | 0 |
| P2 | 50 | 64 | 40 | 45 | 7 |
| P3 | 55 | 57 | 42 | 48 | 1 |

| P2 and P3 | Labels | Calls | Matches ±50 / ±100 ms | Precision / recall ±50 ms | Precision / recall ±100 ms |
|---|---:|---:|---:|---:|---:|
| v3 hits | 105 | 180 | 82 / 93 | 45.6% / 78.1% | 51.7% / 88.6% |
| v5b-real hits | 105 | 114 | 83 / 94 | 72.8% / 79.0% | 82.5% / 89.5% |
| Combined hits | 105 | 121 | 82 / 93 | 67.8% / 78.1% | 76.9% / 88.6% |
| v5b-real bounces | 104 | 118 | 90 / 98 | 76.3% / 86.5% | 83.1% / 94.2% |
| v5b-real nets | 7 | 8 | 3 / 4 | 37.5% / 42.9% | 50.0% / 57.1% |

The v5b-real hit head had eight fewer unmatched calls and one more match than Combined at ±100 ms. This warrants a paired comparison on a new date before changing the reference. Combined's median absolute error among the 93 matches was 15.6 ms. Of 12 misses, six had an unmatched call within 150 ms and two more had a weak peak within 100 ms. Two misses were opening hits, one was a closing hit and nine were internal. Of the 28 unmatched calls, eight were during downtime, two within 100 ms of a marked net contact and two within 100 ms of a bounce. These are descriptive checks, not new tolerances.

### Downtime

Both frozen policies retained all 266.90 live seconds, all 32 labeled endpoints and all 17 live intervals across P1–P3. They removed zero of 153.38 downtime seconds. Every clip included live time. There were no stall vetoes. P2 and P3 account for 187.37 live seconds and 112.79 dead seconds. The two frozen policies and the post-review diagnostics below all use the same hit predictions.

| P2 and P3 | Downtime removed (s) | Live lost (s) | Whole intervals lost |
|---|---:|---:|---:|
| Hit padding only | 67.37 | 4.79 | 1 |
| Padding plus weak proposals | 8.97 | 0 | 0 |
| Padding plus short motion | 1.72 | 0.88 | 0 |
| Both guards, frozen | 0 | 0 | 0 |
| Two-path quiet policy, frozen | 0 | 0 | 0 |
| Experimental bounded event gaps | 28.78 | 0 | 0 |

Padding alone lost the last 2.78 s live interval on P3, which contained no marked hit. Counting removed hits alone would miss this failure. Short motion and weak proposals independently protect most downtime.

The exploratory rule adds cuts only between accepted hits when both paths have detections and calls. It protects five seconds around Combined hits and v5b-real hits, bounces and nets on either path, keeps the 2.5 s minimum cut and honors the stall veto. It left P1 unchanged and preserved all 16 P2/P3 intervals and 30 endpoints, removing 25.5% of their downtime. On the historical five clips, active-clip downtime removal rose from 13.2% to 30.9% with zero measured live loss. Those clips lack stall masks and some boundaries were inferred.

**Do not promote the rule.** On V4 it lost 9.62 live seconds and seven hits including two endpoints. It also removed 28.48 unscored seconds from the V3 multi-ball clip. Missing event evidence can coincide with ongoing play. The experiment remains isolated in the audit. No thresholds or checkpoints were updated.

Reproduce from the experiment checkout on sc4 with the same environment as above. The first command reports all clips. The second replays both frozen policies and the diagnostics, including the historical and elevated camera comparisons. The private review snapshot stays outside Git.

~~~sh
root=../tripod/batch
session=../tripod/review-312/session.json
"$py" "$b/tripod_score.py" "$root" "$session"
"$py" "$b/tripod_audit.py" "$root" "$session" ../validation
~~~

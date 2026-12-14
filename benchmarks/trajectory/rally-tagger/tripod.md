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

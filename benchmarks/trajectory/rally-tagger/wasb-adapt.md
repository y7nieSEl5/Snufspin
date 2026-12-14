# Stereo-supervised WASB and contact recovery

Keep the pinned model as the default. Adapting the detector improved the ball track on one March clip and barely changed the other. The most promising development result came from averaging event scores for the adapted track and the existing Extend track. That costs two detector passes and still misses most elevated hits. Pose stays optional. No new manual labels were used.

See the [original stereo audit](stereo-audit.md) for the conditional proxy, matching rules and miss inventory. The [aggregate results](wasb-adapt-results.json) include all tested variants. Checkpoints, frames and review records stay on sc4. No September test footage was used. These trials measure contacts and bounces, with no evaluation or changes to cut timing.

[The next experiment](impact.md) adds native ball motion to the pinned detector and separates contact, trajectory and downtime proposals.

## Detector experiment

Use the target camera from February 27 train1 and train2 only. The stereo audit contributed 192 and 791 projected exposures, respectively. Each can appear on any of three output planes, giving 228 and 911 distinct overlapping windows. Alternate clips equally for 240 AdamW updates of eight windows. Mirror a batch with probability 0.5. Update stage4 at 0.000025 and final_layers at 0.0002 with normalization in evaluation mode. Preserve the teacher as a floor within four heatmap pixels of supported centers. Penalize the 32 largest squared probability changes per output plane outside those disks. Missing stereo evidence supplies no negative labels.

Replay stride-one triples at 512 × 288, batch size 16, with the same postprocessor, camera model and offline association. On the two March 6 primaries excluded from detector training, 2,831 of 21,579 exposures have usable stereo support. The proxy favors continuous motion and depends partly on the original detections. It cannot measure absolute recall or precision.

| Distance | Pinned candidate | Adapted candidate | Pinned tracked | Adapted tracked |
|---|---:|---:|---:|---:|
| 8 px | 2,515 | 2,560 | 2,500 | 2,530 |
| 12 px | 2,580 | 2,624 | 2,572 | 2,602 |
| 20 px | 2,627 | 2,676 | 2,624 | 2,657 |

At 12 px, 47 frames gained a candidate and three lost one. The adapted path selected 44 of those 47 new opportunities. Across all supported frames it gained 48 correct selections and lost 18, raising coverage from 90.85% to 91.91%. Train3 gained 33 and lost two. Train4 gained 15 and lost 16. Errors with a close candidate available rose from eight to 22. Across all frames the number with any candidate increased from 9,632 to 10,465. The additional detections can include clutter.

## Contact tradeoffs

Freeze v5b-real at 0.55. Use one-to-one matching within 100 ms under the existing review masks on nine reused development clips. Tripod has 105 hits, elevated 106 and historical 127. The historical negative clip has zero hits and zero calls on both paired runs. The batched pinned replay gives one fewer unmatched V4 call than the archived original. Compare adaptation against this paired replay. All entries in the three camera columns are hit F1 percentages.

| Variant | Tripod | Elevated | Historical | Matched / calls | Pooled F1 |
|---|---:|---:|---:|---:|---:|
| Pinned, paired | 85.84 | 34.21 | 77.24 | 215 / 279 | 69.69 |
| Adapted | 88.79 | 35.90 | 77.29 | 220 / 283 | 70.85 |
| Pinned with Bridge | 87.16 | 34.44 | 78.86 | 218 / 277 | 70.89 |
| Pinned with Extend | 89.72 | 40.00 | 73.56 | 224 / 297 | 70.55 |
| Average of adapted and Bridge | 89.20 | 34.01 | 79.01 | 216 / 265 | 71.64 |
| Average of adapted and Extend | 89.95 | 39.46 | 77.11 | 219 / 267 | 72.40 |
| Combined on adapted | 84.44 | 40.91 | 79.39 | 235 / 325 | 70.89 |
| Combined on adapted and Extend average | 87.67 | 42.60 | 77.69 | 233 / 310 | 71.91 |

Average the probabilities frame by frame before peak selection. Combined uses the existing fixed v3 proposals and decision rule, which reproduces the archived result on original signals. The best pooled F1 comes from reducing false calls to 48 while matching 219 hits. Combined on the same scores trades 29 more unmatched calls for 14 extra matches. The earlier average of Bridge and Extend reached 71.5% without retraining. Selection across these alternatives reuses the scoring data. There is no independent estimate of the advantage or of transfer to amateur footage.

Compared with paired pinned, adaptation alone gained 16 hits and lost 11. V4 gained three and lost three, staying at 9/63. V5 gained five and lost three, reaching 19/43. Two V4 gains were among the previously unresolved 72. The highest-F1 average recovers none of that subset. Per-clip paired counts in the JSON compare batched runs, while suite gain and loss columns use the archived original.

Tripod bounces stayed at 98 matches against 104 labels with calls rising from 118 to 123. Elevated bounces improved from 23/59 to 30/53 against 97 labels.

## Why V4 remains difficult

Across the 72 original unresolved hits, only 29 had an original v5b peak of at least 0.10 within 100 ms. The Bridge track had at least three measurements from coherent moving triples in both adjacent quarter seconds for 43 hits, on one side for 27 and on neither for two. A moving track may follow the wrong object.

On V4, 34/46 unresolved hits passed that broad two-sided check. A stricter check fits lines to the nearest three to seven moving measurements on each side from 18 to 200 ms away. Each side must come within 85 ms, span 30 ms and fit within 6 px RMS. At the best common time within 50 ms of contact, the lines must agree within 18 px. Count velocity changes of at least 150 px/s as turns.

* Of those 46 hits, 36 failed a fit or coverage requirement, two had separated paths, seven looked smooth and one had a turn.
* This diagnostic also rejected many real hits. Of 95 matched tripod hits, 56 failed a fit or coverage requirement. It cannot partition the misses into detector and tagger errors.
* Applying the turn rule at predicted peaks alone and allowing 0.40 instead of 0.55 added one match on each modern suite, with two extra calls on tripod and four on elevated. Reducing the cutoff to 0.10 added no more matches.

The next useful check is synchronized independent ball positions around V4-like impacts, especially in the 36 unreliable windows. Use those to test whether supplying the correct ball path fixes the tagger before retraining it. Where stereo is unavailable the correction bundle provides an optional alternative. Keep any corrected evaluation clips out of training.

## Auxiliary pose

Sample rectified frames at 10 Hz with the existing YOLO11m pose and player tracker. Add positive support only within 150 ms of a fast wrist or torso, or when a visible wrist with confidence at least 0.5 is within 0.65 player heights of a measured ball within 55 ms. Allow scores down to 0.40 there. No pose or missing joints leave the baseline decision intact.

Full-frame tracking missed one side of the court entirely on all four modern clips. Adding the distant-player crop recovered that side in 297/1,501 P2 samples, 300/1,501 P3 samples, 737/1,800 V4 samples and 96/1,800 V5 samples. No tested pose rule rescued any of the 58 unresolved hits on these clips. On Extend, full-frame motion raised elevated matches from 32/54 to 33/55 and left tripod unchanged. Cropped wrist proximity gave 34/72 on elevated and reduced tripod F1 from 89.72% to 87.67%. These gains do not justify a pose dependency.

## Optional correction viewer

Run locally from the checkout with SSH access to sc4.

~~~bash
python3 benchmarks/trajectory/rally-tagger/open_corrections.py
~~~

The viewer opens a tokenized loopback URL on port 8774 and reads private JPEGs on demand over SSH. Stop with Ctrl+C. It opens each hit at the nearest exposure. Nine native-resolution samples per hit give 648 distinct frames. All 648 decoded at the expected dimensions. Of 400 prefilled positions, 351 came from Bridge, 19 from the adapted track and 30 from Extend. There are proposals on 41 of the 72 central frames. Another 26 frames have only alternate raw candidates. The other 222 stay blank. None of the marks are treated as ground truth.

Accept with Enter, click the correct center, mark no visible ball with X or mark uncertainty with U. Arrow keys move between samples. Untouched frames stay unreviewed. Drafts are local to the browser and port. Export JSON for a portable copy. Nothing is written back to source labels by the viewer.

## Reproduction

Use the [sc4 environment](activity.md#reproduction-on-sc4), frozen activity motion files and [stereo audit inputs](stereo-audit.md#reproduce-the-audit) in a fresh sibling checkout. The original experiment lives under activity-v6/wasb-adapt. Its head-240.pt SHA-256 is `c547569cfa01b9c03c23176a247e2ec8044d0c40110dd05306d0c05e60620226`. This file contains replacement weights for two blocks and requires the matching pinned checkpoint. The following runs the replay serially. The original replay split clips across three GPUs.

~~~bash
set -e
$py "$b/wasb_adapt.py" prepare
$py "$b/wasb_adapt.py" train
$py "$b/adapt_score.py" inventory
$py "$b/wasb_replay_head.py" train3 train4 p2 p3 v4 v5 mar4 mar9 oct2 test1 test2
d=wasb-adapt/replay-240
$py "$b/adapt_score.py" assemble
$bin --gpu 0 infer-rallies ../abcd/v5b-real "$d/tracks.jsonl" "$d/pred" --thresholds 0.55,0.55,0.4
$py "$b/adapt_score.py" assess
$py "$b/contact_geometry.py"
$py "$b/correction_batch.py" pictures
$py "$b/correction_batch.py" manifest
weights=$HOME/Projects/snufspin-players.DrYe14/yolo11m-pose.pt
for view in tripod elevated; do
    if [ "$view" = tripod ]; then base=../tripod/batch; keys="p2 p3"; else base=../validation; keys="v4 v5"; fi
    $py "$b/activity_pose.py" "$base" "$weights" "wasb-adapt/$view-pose.jsonl" --include-players --keys $keys
    $py "$b/activity_pose.py" "$base" "$weights" "wasb-adapt/$view-zoom.jsonl" --include-players --keys $keys --zoom
done
$py "$b/contact_pose_trial.py"
~~~

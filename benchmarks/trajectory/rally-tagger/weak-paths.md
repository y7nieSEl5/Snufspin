# Weak heatmap peaks and multi-frame tracking

The [aggregate results](weak-paths-results.json) compare two changes to the [frozen CUDA control](reprojection.md). All inference ran on sc4. Stage2 weights had SHA-256 `7e2acf4855bf1664d81b809c53c389fb341515126e35d600fbb1f5696e8c0405`. No training, new labels or operating point search was involved. This is exploratory work on reused evaluation recordings.

## What changed

**Multi-frame association** runs before either tagger. A second-order dynamic program chooses a path through the original WASB connected components, with an option to skip a frame. It rewards visual mass and agreement with the online tracker, penalizes unusually high speeds and interpolation errors, and forgets history after 150 ms. The interpolation penalty saturates to allow impacts. Each path is tagged again from scratch, so shot boundaries can change.

**Weak recovery** runs after tagging. It collects 5×5 local heatmap maxima between 0.10 and 0.50 inclusive, excluding peaks within 8 source pixels of any official blob from the overlapping windows. At an omitted or low-confidence observation, the frozen reconstructor predicts the projected position with that observation removed. A weak peak must fall within 8 px of that projection and 12 px of a separate bidirectional interpolation. Replacements must improve agreement by at least 10 px. Apply patches together and refit once. The tagger does not see these edits.

## End-to-end outcome

Each cell reports the number of correctly timed two-arc fits. The denominator counts all eligible reference intervals containing exactly one bounce. Both hits must match consecutively within 100 ms and the exported two-arc fit must place its bounce within 100 ms of the annotated bounce. This checks event timing and fit availability. It cannot validate depth, speed or spin.

| Recording set and tagger | Eligible | Original | Weak only | Multi-frame only | Both |
|---|---:|---:|---:|---:|---:|
| Historical v3 | 41 | 10 | 10 | 12 | 12 |
| Historical v5b-real | 41 | 5 | 5 | 8 | 8 |
| March 22 v3 | 58 | 2 | 4 | 2 | 4 |
| March 22 v5b-real | 58 | 2 | 3 | 2 | 3 |

The gains occurred on different recordings. Historical v3 gained three timed fits and lost one. V5b-real gained three with no losses. March 22 contains one active clip and one downtime clip. The two taggers share the same footage. A second run refitting every shot in the original order reproduced the same timed intervals, method counts and 100 ms bounce match counts for all eight patched sets.

## Tracking before shot separation

Hits are matches within 100 ms divided by calls. Historical references contain 63 hits and March 22 contains 64. Downtime counts measure spurious hits.

| Set | Hits original → path | Separated original → path | Downtime original → path |
|---|---|---|---|
| Historical v3 | 44/101 → 45/87 | 25 → 28 of 53 | 22 → 16 |
| Historical v5b-real | 37/69 → 37/55 | 15 → 17 of 53 | 6 → 1 |
| March 22 v3 | 58/70 → 58/67 | 50 → 50 of 60 | 4 → 3 |
| March 22 v5b-real | 59/63 → 59/63 | 52 → 52 of 60 | 1 → 1 |

Historical v3 reached 28 separated shots by applying only the path's deletions. Restoring the path's substitutions gave 27, and adding its new frames gave 28. Historical v5b-real scored 15, 16 and 17 at those steps. This decomposition uses the same fitted path for all steps. March 22 separation stayed flat. In the active March 22 clip the path dropped only 12 observations, swapped five and added one.

## Limitations and decision

Weak recovery alone added 71 observations to March 22 v3 and 64 to v5b-real. It raised Stage2 bounce matches from 5 to 8 and 4 to 7, respectively. With both changes March 22 v5b-real recognized 49 direct bounces in the tagger but only seven through Stage2. Of 63 shot windows, 41 had no detected Stage2 bounce and 18 failed reprojection support. Historical v3 lost one Stage2 bounce match with weak recovery on top of the path. Keep both features experimental. Prioritize understanding the gap between direct event evidence and accepted physical fits.

The neighbor diagnostics condition on edits already chosen using those neighboring detections. They are not independent ground truth. Their gap counts use the original tracker as the reference even for the multi-frame variant. The review notes locate suspected errors and do not establish which peak belongs to the correct ball.

## Replay on sc4

Use a fresh sibling weak directory and the existing abcd and candidates controls. Run from the experimental checkout.

~~~bash
b=benchmarks/trajectory/rally-tagger
export PYTHONPATH=$PWD:$HOME/Projects/snufspin-tracker-benchmark/deps
py=~/Projects/snufspin-players.DrYe14/.venv/bin/python
mkdir ../weak
CUDA_VISIBLE_DEVICES=1 "$py" "$b/capture_candidates.py" ../weak test1 test2 mar4 mar9 oct2 train1 train2 train4
for split in historical test; do
  bash "$b/weak_paths.sh" "$split" 1
  python3 "$b/path_ablation.py" "$split" 1
  python3 "$b/refit_check.py" "$split" 1
done
python3 "$b/weak_summary.py" > ../weak/summary.json
~~~

## Flagged frames

Across the four training notes in review order, the original distinct candidate counts were 1, 1, 0 and 2. The lower threshold exposed 5, 3, 2 and 12 additional distinct peaks, respectively. In the 31 frames around Train 4 frame 582 the path moved two detections, dropped the jump to x=1892 on frame 583 and restored x=1098 at frame 584. It left frame 582 itself empty. The number of peaks is not evidence that the correct ball is visible.

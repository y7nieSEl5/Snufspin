# Stereo WASB audit and motion-supported recovery

**Recommendation.** Use two-sided weak-peak recovery as an opt-in v5b experiment. Keep the existing default pipeline. The strongest signal on observable mid-flight frames is failure to produce a sufficiently close WASB candidate. The larger uncertainty is what happens around a hit, where stereo often loses the trajectory. [Aggregate counts and all experiments](stereo-audit-results.json) are included. Source footage, tracks, checkpoints and labels stay on sc4.

The [follow-up experiment](wasb-adapt.md) adapts WASB on February stereo, measures March transfer, tests optional player cues and prepares a prefilled review for the 72 unresolved contacts.

## Camera evidence

We processed 16 three-minute camera windows, 172,666 exposures across four time windows on two dates (February 27 and March 6). That is 48 camera-minutes covering approximately **12 minutes of court time**. The four primary windows have partial existing event reviews. Only 450.75 s have reviewed hit coverage. No new labeling, training or changes to detector weights. No September test footage.

The pinned stride-one WASB model supplies all above-threshold components, the online selection and, where available, local heatmap maxima from 0.10 to 0.50. Compare those with the existing offline second-order path. Use original presentation times, per-view calibration and existing court-line refinement. Select lag by weighted ray agreement in a ±8 s search with millisecond refinement. For a full window require the two independent 90 s peaks to agree within 34 ms, peak/median above 3 and support at least 20 in each half. After seeing a mostly inactive second half we added a fallback requiring two or more qualifying 30 s blocks and kept only those blocks. **20 of 24** pairs supplied some usable synchronization. Clock drift, imperfect calibration and simultaneous balls can all corrupt reprojections.

For each target exposure omit triangulations within 24 ms of its time. Fit a quadratic to at least seven remaining points within 150 ms, at least two on each side spanning 180 ms. Require ray separation below 15 cm, RMS at most 10 cm and plausible moving-ball geometry. Reject conflicting reconstructions more than 10 pixels from their median. Count a given exposure once per view. Multiple cameras still observe the same ball, and adjacent frames are correlated. The association used to construct the trajectories and the lag estimate can depend on the target frame. This is a conditional proxy with a strong bias toward easy, continuous flights.

| Radius | No close WASB candidate | Close candidate, offline path missed | Correctly tracked within radius | Online selector within radius |
|---|---:|---:|---:|---:|
| 8 px | 994 | 58 | 7,763 | 7,440 |
| 12 px | 793 | 22 | 8,000 | 7,665 |
| 20 px | 627 | 19 | 8,169 | 7,826 |

The 8,815 supported exposures are 5.1% of the full camera inventory. At 12 px the offline path retains 8,000 / 8,022 available candidates (99.7%). The online selector retained 95.5%. Of 815 offline errors, 793 lacked a close candidate. **97.3% applies only to these supported frame errors.** It says little about clutter during breaks, camera switches or missed hits.

We also triangulated only from two other cameras where the three lag estimates closed within 20 ms. Of 565 proposed target exposures, some projections were tens of pixels off even when the clocks appeared aligned. We added an explicit quality screen using agreement with the local proxy on at least 12 common exposures in the same 30 s block outside ±0.5 s of the target (median ≤8 px, p90 ≤16 px). Only 49 exposures in one window survived. At 12 px the path matched 12, rising to 24 at 20 px. This small and sensitive cross-check is insufficient for estimating general detector recall. Even here synchronization and the screen use the target camera.

## How much reaches the event tagger?

On the four development primaries the original model detected 43/60 reviewed hits. Forcing the path onto an available close candidate wherever stereo supported a correction still found 43. Also inserting projected positions when no candidate existed still found 43. The latter changed bounces from 39/49 to 40/49. **15/17 missed hits lacked even three stereo checks on each side within 250 ms.** One miss had good tracks on both sides, one had sparse measurements despite sufficient stereo support. We cannot assign the other 15 to the tagger or detector from this evidence.

For a separate intervention study, hold v5b-real fixed at 0.55 and use one-to-one ±100 ms scoring on two tripod clips, two elevated clips and five historical regression clips. Replay different tracking paths with unchanged detector outputs, add candidate sources, or change only the event decision on the original track. For the latter we tried the existing Combined rule and a 0.35 v5b threshold. Count each original missed hit once according to which interventions ever recovered it.

| Recovery of original v5b misses | Tripod | Elevated | Historical | Total |
|---|---:|---:|---:|---:|
| Same candidates, association change only | 1 | 0 | 3 | 4 |
| Extra candidate variants only | 0 | 6 | 1 | 7 |
| Event decision alone only | 0 | 10 | 6 | 16 |
| Recovered by at least two families | 5 | 11 | 8 | 24 |
| Unresolved by these trials | 5 | 53 | 14 | 72 |
| All misses | 11 | 80 | 32 | 123 |

These are intervention sensitivities. An extra candidate can change the path. A looser threshold can match by chance. Counts ignore newly lost hits and extra false calls here, so use the paired results below for model choice. The available alternatives differ by suite. Greedy and same-candidate repair are available on the two fresh camera groups, while historical clips use linked association. A second WASB input spacing is available only on the elevated clips. Lowering the threshold on those clips produced 45 matches from 171 calls versus 26 from 47. The elevated gain from extended recovery came from V5, where matches rose from 17 to 23. V4 remained at 9/63.

## Single-camera improvement

Use short coherent moving runs of the original track to rescue actual subthreshold peaks within 9 px. Protect the original anchors and never recurse onto recovered peaks. The **bridge** variant requires surrounding anchors less than 150 ms apart. **Extend** also accepts predictions from three points on one side up to 65 ms away. Neither needs stereo, pose or event labels at inference. On the development primaries 156/352 absent candidates had a weak peak within 12 px. Baseline, bridge and extend tracked 3,452, 3,560 and 3,577 of 3,814 supported exposures respectively. On the 60 development hits, bridge recovered two without regression and extend gained three while losing two.

| Hit F1 (%) | Tripod | Elevated | Historical | Pooled |
|---|---:|---:|---:|---:|
| Original v5b | 85.8 | 34.0 | 77.2 | 69.6 |
| Bridge | 87.2 | 34.4 | 78.9 | 70.9 |
| Extend | 89.7 | 40.0 | 73.6 | 70.6 |
| Existing Combined | 82.3 | 38.2 | 80.3 | 69.9 |
| Combined with bridged v5b | 84.7 | 38.8 | 80.2 | 70.9 |
| Combined with extended v5b | 87.3 | 41.9 | 74.9 | 70.4 |

Bridge raised pooled v5b matches from 215 to 218 of 338 while reducing unmatched calls from 65 to 59. With the original v3 proposals held fixed, Combined with bridged v5b retained 230 matches with 311 calls instead of 320. The matched sets changed. Several other exploratory fusions were scored on these same clips. For example averaging bridge and extend scores reached 71.5% pooled F1, with 11 gains and eight losses relative to v5b. No independent selection set was used.

Bounce effects were mixed. On tripod clips baseline, bridge and extend matched 98/118, 98/116 and 97/117 calls against 104 labels. Elevated results were 23/59, 22/60 and 27/61 against 97 labels. Keep this separate from ball physics or live-play editing. No cuts or model defaults changed.

The next discriminating measurement is ball-center support around impacts on difficult footage. Prefer synchronized auxiliary views covering those particular windows. If a review is needed, prefill from detector outputs and retain editable missing-contact regions. This study used existing reviews only.

## Run recovery without labels

Use an existing 1920 px native clip, its one-row input.jsonl, native candidates.json and the original camera calibration. The capture step verifies the video hash and frame clock. Recovery requires exact reproduction of the original path and original above-threshold candidates. It writes a fresh track compatible with the usual inference command. For exploratory extension add `--extend` to motion_support.py. The example assumes the [activity environment](activity.md#reproduction-on-sc4) including the upstream WASB dependencies.

~~~bash
$py "$b/stereo_peaks.py" single --input "$clip" "$track" "$cache" peaks.json
$py "$b/motion_support.py" "$track" "$cache" peaks.json "$calibration" bridge.jsonl
$bin --gpu 0 infer-rallies ../abcd/v5b-real bridge.jsonl bridge-v5b --thresholds 0.55,0.55,0.4
~~~

## Reproduce the audit

Run in a fresh sibling of the original sc4 activity-v6 checkout with the same data layout and the original February train2 partner in stereo/. Set the environment as above. The original private results are under activity-v6/audit-stereo/. The single-camera CLI reproduced the eight scored tracks on the four nonhistorical clips exactly.

~~~bash
$py "$b/stereo_batch.py" train1/0 train1/1 train1/2 train2/1 train2/2 train3/0 train3/1 train3/2 train4/0 train4/1 train4/2
d=audit-stereo/full
$py "$b/stereo_audit.py" "$d" --intervene
$bin --gpu 0 infer-rallies ../abcd/v5b-real "$d/intervention.jsonl" "$d/pred" --thresholds 0.55,0.55,0.4
$py "$b/stereo_score.py" "$d"
$py "$b/stereo_peaks.py" tripod
$py "$b/stereo_peaks.py" elevated
$py "$b/peak_trial.py" prepare audit-stereo/weak --weak
$py "$b/peak_trial.py" historical audit-stereo/history
for d in audit-stereo/weak audit-stereo/history; do
  $bin --gpu 0 infer-rallies ../abcd/v5b-real "$d/inputs.jsonl" "$d/pred" --thresholds 0.55,0.55,0.4
  $py "$b/peak_trial.py" score "$d" --output "$d/final.json"
done
~~~

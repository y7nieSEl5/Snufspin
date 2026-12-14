# Native ball motion and stereo-trained candidate ranking

**Recommendation.** Use the two rankers together for an opt-in contact path. Keep the tagger frozen. Use the separate gap-only path when pixel accuracy matters. The original production pipeline and detector weights remain unchanged. The new guard exports proposed intervals and never edits a source video.

See the [prior detector experiment](wasb-adapt.md), [original stereo audit](stereo-audit.md) and [aggregate measurements](impact-results.json). This experiment requires no new manual annotations, audio at inference or player pose. We did not use the September footage during development. The subsequent [September evaluation](september.md) uses the frozen configuration from this report.

## Contacts

Nine previously reviewed clips have 338 hits. Use the existing uncertainty masks, v5b-real at 0.55 and one-to-one matching within 100 ms. Row selection used these same clips. There is no independent significance or amateur transfer estimate. In particular P2 and P3 share a camera and date, as do V4 and V5.

| Input to v5b | Tripod F1 | Elevated F1 | Historical F1 | Matched / calls | Pooled F1 |
|---|---:|---:|---:|---:|---:|
| Original archived track | 85.84% | 33.99% | 77.24% | 215 / 280 | 69.58% |
| Previous two-pass average | 89.95% | 39.46% | 77.11% | 219 / 267 | 72.40% |
| Retrained WASB with competitors | 85.58% | 36.25% | 80.80% | 222 / 287 | 71.04% |
| Detector-backed ranker, extended | 93.78% | 43.24% | 76.92% | 225 / 266 | 74.50% |
| Detector-backed path first | 91.87% | 56.25% | 76.86% | 239 / 286 | 76.60% |
| **Motion path first** | **92.75%** | **57.50%** | **76.86%** | **240 / 284** | **77.17%** |

The last row gained 41 matches and lost 16 relative to the archived run. Unmatched calls fell from 65 to 44. Precision was 84.51% and recall 71.01%. It recovered 14 of the 72 especially difficult misses from the earlier intervention inventory. Tripod bounces went from 98/118 to 95/107 against 104 labels. Elevated bounces went from 23/59 to 39/57 against 97 labels. Gains on one metric can accompany lost events.

V4 remains difficult. Matches went from 9/21 to 15/20 against 63 labels. V5 improved from 17/26 to 31/34 against 43 labels. A permissive motion tracker reached 33/72 on V4. It made 39 unmatched calls there. Capping its hypotheses reduced compute but still gave only 53.95% tripod F1 and 54.31% historical F1. Keep this permissive variant diagnostic.

### Where improvement comes from

With the same event model, isolate the contribution of the final motion-first path relative to the original.

| Change to the original path | Tripod matches / calls | Elevated | Historical |
|---|---:|---:|---:|
| Add only at missing exposures | 95 / 108 | 43 / 74 | 95 / 132 |
| Reselect only where both have a point | 96 / 111 | 31 / 55 | 94 / 120 |
| Delete only where the new path lacks a point | 92 / 107 | 22 / 28 | 92 / 112 |
| Keep original coherent moving triples, use new path elsewhere | 98 / 107 | 43 / 60 | 100 / 134 |
| Use the full new path | 96 / 102 | 46 / 54 | 98 / 128 |

Providing observations in gaps explains most of the elevated match gain. Their source can be a new motion observation or a recovered weak peak. Reselection can involve different detectors. These interventions overlap and the tagger responds to the entire sequence. They cannot give causal percentages for all misses. No labels enter track construction.

## How it works

1. Decode native frames and extract transient bright points. Compare green plus 0.15 red minus 0.35 blue against the stronger of the frames four ticks before and after. Favor a small bright center over a broad changing background. Keep up to 24 maxima and leave unsupported boundaries empty.
2. Candidate features include response strength, isolation, nearby movement at three time separations and consistent motion along four-, six- and eight-frame spans. Only observed positions receive votes. The detector-backed model uses up to 14 candidates including WASB. The second model sees up to 20 native motion points without WASB during ranking. Both may recover actual weak WASB observations during path extension.
3. Fit two 19-input classifiers on the 983 existing February primary stereo exposures. Each uses 24 and 12 hidden units. A candidate within ten source pixels is positive. A competing candidate beyond 24 pixels is negative for this specific track. The intervening annulus and all unsupported frames have no loss. The detector-backed training set had 982 positive candidates among 12,029. The motion-only set had 913 among 15,955. Overlapping examples are correlated.
4. At each frame retain up to two candidates scoring at least 0.5. Apply the existing second-order path selector separately, then use the short-range motion recovery rule. Prefer the motion stream and fill its gaps with the detector-backed stream. Apply the original lens and frame clock. This is `rev50` in the data. Reversing priority gives `union50`. Each path uses a single shared WASB inference cache. This is offline processing with future-frame context.

The resolution control used the original network with bilinear resize, mixed precision and local peaks at widths 512, 768 and 1024. This differs from the production affine preprocessing and connected-component extraction. Across the elevated pair, those individual extended paths scored 38.27%, 32.00% and 8.55% hit F1. Pooling all three before association gave 43.82%. Increasing resolution alone did not solve the problem.

The separate detector-training experiment used eight February camera windows. Endpoint fits require at least seven measurements spanning 105 ms on one side, a measured endpoint and low 3D error. That yielded 3,376 supported exposures including 935 additional endpoints and 218 without an original candidate within 12 px. Equal camera sampling, extra weight for misses and endpoints, and a loss on strong competing peaks outside eight heatmap pixels supplemented the previous teacher loss. We ran 320 updates. This branch recovered some historical hits but regressed on tripod and March tracking. It is excluded from the recommended path.

## Pixel accuracy and synchronized evidence

October 16 side-camera recordings 84 and 85 start about 2,882 and 2,896 seconds into the overhead recording according to early onset correlations. V4 starts at 2,055 s and V5 at 8,100 s. Neither has a verified simultaneous pair of usable side views. One audio stream has decode errors. The later short recordings and isolated peaks were insufficient to establish overlap. Audio only selected an approximate search window.

We extracted a different three-minute segment beginning at 3,000 s in the overhead and 118 and 104 s in the two side views. A single global alignment failed by 180 ms on the three pairwise lags. A follow-up aligned 17 nonoverlapping ten-second intervals with room for the camera offsets. Each pair needed at least 12 weighted matches, three times median support and a 25% advantage over other peaks outside 60 ms. Ten intervals passed all three checks with closure within 20 ms. The side cameras alone supplied 602 positions from smooth fitted flights. The local and side-only projections shared 434 exposures with median and 90th percentile discrepancies of 3.24 and 8.54 pixels. Requiring the previous quality screen within each block and excluding a half second around the exposure left 484.

| Track within 12 pixels | March primaries / 2,831 | Separate October / 602 | Screened October / 484 |
|---|---:|---:|---:|
| Original | 2,572 | 455 | 355 |
| Motion first for contacts | 2,389 | 462 | 363 |
| Original plus gap-only measurements | **2,652** | **492** | **385** |
| Original coherent triples plus new path | 2,652 | 491 | 385 |

We kept the original associations on every measured frame in the gap-only path. Thus its proxy gain cannot reveal spurious additions on unsupported frames. The March comparison uses the original conditional stereo proxy. The October check uses the overhead camera for timing and quality screening, with triangulation from the other two cameras. Both checks favor easy flights and contain correlated frames. These counts cannot establish absolute precision, impact localization, 3D speed accuracy or generalization. No label coordinates were fed to the inference path.

## Guarded downtime proposals

Keep the existing joint activity models, quiet intervals, original Combined anchors and linked path. Use the detector-backed ranked path as an additional source of proposed cuts only when it retains at least half the original observation count. Reject entire additional cuts within 2.5 s of new v5b hits. Add one second of protection to each end of each remaining extra cut, require at least 2.5 s left, then union with the original proposal. Original cuts remain unchanged. The cut planner retains the original anchors in its hit list. The new contact timestamps are a separate output.

| Downtime removed on active clips | Tripod | Elevated | Historical |
|---|---:|---:|---:|
| Original joint, scores off | 23.30% | 18.42% | 28.59% |
| Additional guarded proposals | 34.03% | 18.83% | 32.48% |

Running the ranked path directly removed 5.52 seconds of reviewed live footage on the elevated pair. The veto and count check alone still lost 0.54 seconds. **We chose the extra second of padding after observing this failure.** With it, proposed removals grew from 82.16 to 98.80 of 360.23 downtime seconds. They preserved all 610.43 reviewed live seconds and 86 endpoint hits. Historical inputs lack stall masks. These are in-sample safety checks. Review proposals on fresh footage before applying cuts.

## Using the experiment on sc4

The [activity environment](activity.md#reproduction-on-sc4) defines the Python interpreter, release binary and working directory. Keep weights and footage there. The experiment expects 1920-pixel width, approximately 60 Hz, and a calibrated single-ball input. Use the original pinned candidate cache and [weak peaks](stereo-audit.md#run-recovery-without-labels). Use fresh destinations. A matching motion cache is reused after checking the video hash and length. Each command below writes data only. No video editing takes place.

~~~bash
src=../validation
k=v4
cal=$($py -c 'from fresh_batch import ROOT,SOURCES; print(ROOT/SOURCES[83]["calibration"])')
d=$(mktemp -d impact/export.XXXXXX)
$py "$b/impact_apply.py" track "$src/$k/clip.mp4" "$src/$k/input.jsonl" \
    "$src/$k/candidates.json" "audit-stereo/$k-peaks.json" "$cal" impact/rank impact/native \
    "impact/$k-motion.npz" "$d/contact-input.jsonl" --ranked "$d/ranked.jsonl" --trajectory "$d/gap-only.jsonl"
$bin --gpu 0 infer-rallies ../abcd/v5b-real "$d/contact-input.jsonl" "$d/pred" --thresholds 0.55,0.55,0.4
$py "$b/impact_apply.py" hits "$d/contact-input.jsonl" "$d/pred/frames.jsonl" "$d/hits.jsonl"
$py "$b/impact_guard.py" export "$src/reference" "$src/1-link" "$src/audit-final/guarded.jsonl" \
    "$d/ranked.jsonl" "$d/pred/frames.jsonl" "$d/proposed-edits.jsonl"
~~~

The optional `--v3` flag for `hits` accepts a one-row original v3 events file for the same clip. It reproduces the Combined variant, which found 246 hits in 304 calls. The two ranker weights are located under `impact/rank/rank.pt` and `impact/native/rank.pt` with SHA-256 values `9e1927fc05cd7aa677544453fa2d18754745c2a60b77e034a460ac34f2517336` and `647632861a6a4c214b7fae8b1379dafe73364a52c3e66df656c52dc8920c8e07`.

A second optional [correction viewer](wasb-adapt.md#optional-correction-viewer) draft is available locally with SSH access to sc4.

~~~bash
python3 benchmarks/trajectory/rally-tagger/open_corrections.py --motion
~~~

The motion path supplies proposals on 230 of the original 648 frames, including 36 previously empty frames. The original prefill supplies the remainder for 436 proposals in total, including 44 of the 72 central frames. In 79 cases the new and old proposals differ by over 12 px. Both remain suggestions. No human correction was used. Omitting the flag restores the old batch and draft.

## Reproduction

Run from a fresh directory with the same private frozen inputs as the [preceding audit](wasb-adapt.md#reproduction). The original run split clips over available GPUs. The following sequence lists the equivalent serial stages. Audio analysis is optional and its decoder warnings should be retained for diagnosis. `impact_report.py` combines all completed stages and checks the repeated controls. The aggregate file records paired per-clip counts as matched hits, total calls and recovered hard hits in that order.

~~~bash
set -e
mkdir impact
review="v4 v5 p2 p3 mar4 mar9 oct2 test1 test2"
march="train3 train4"
all="$review $march train1 train2"
infer_impact_batch() {
    local f="impact/$1"
    shift
    for key in "$@"; do cat "$f/$key.jsonl"; done > "$f/tracks.jsonl"
    "$bin" --gpu 0 infer-rallies ../abcd/v5b-real "$f/tracks.jsonl" "$f/pred" --thresholds 0.55,0.55,0.4
}
$py "$b/impact_motion.py" $all
$py "$b/impact_rank.py" train
$py "$b/impact_rank.py" assemble
$py "$b/impact_native.py" train
$py "$b/impact_native.py" assemble
$py "$b/impact_fast.py" $review $march
$py "$b/impact_fusion.py"
$py "$b/impact_ablation.py"
for folder in rank native fast fusion ablation; do infer_impact_batch "$folder" $review; done
for folder in rank native fusion; do $py "$b/impact_activity.py" "$folder"; done
$py "$b/impact_guard.py" audit
$py "$b/impact_review.py"
$py "$b/impact_score.py" fast-eval rank fast --means rx50+fast rx50+clean
$py "$b/impact_score.py" native-eval rank native --means rx50+m50 rx50+m15
$py "$b/impact_score.py" fusion-eval fusion --means union15+rev15
$py "$b/impact_score.py" ablation-eval ablation
$py "$b/impact_transit.py" transit v4 v5
infer_impact_batch transit v4 v5
$py "$b/impact_score.py" pilot2 transit
for width in 512 768 1024; do $py "$b/impact_peaks.py" $all --width "$width"; done
$py "$b/impact_paths.py" high v4 v5
$py "$b/impact_paths.py" highP p2 p3
infer_impact_batch high v4 v5
infer_impact_batch highP p2 p3
$py "$b/impact_score.py" high-eval high highP --means prev+xall
for key in train1 train2; do $py "$b/impact_stereo.py" "$key"; done
$py "$b/impact_train.py" train
$py "$b/impact_train.py" replay
$py "$b/impact_check.py"
$bin --gpu 0 infer-rallies ../abcd/v5b-real impact/hard/tracks.jsonl impact/hard/pred --thresholds 0.55,0.55,0.4
$py "$b/impact_score.py" hard-eval hard fusion --means hard+rev50
$py "$b/overlap_audio.py" > impact/audio.log 2>impact/audio-warnings.log
for i in 83 84 85; do
    $py "$b/impact_overlap.py" "$i"
    $py "$b/impact_overlap.py" "$i" --detect
done
$py "$b/impact_sync.py"
for action in detect motion score; do $py "$b/impact_external.py" "$action"; done
$py "$b/impact_report.py" > impact/results.json
~~~

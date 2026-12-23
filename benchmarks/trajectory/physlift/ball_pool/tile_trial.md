# Tiled WASB cost, clutter and frozen hit recall

Keep the frozen detector configuration. Rescanning added real ball evidence in reviewed windows. None of six corrected zoom-cache variants recovered a missed contact on D or E1. The strongest candidate for a separate proposal stream at four extra triplets per frame was 2×2, step 2. At floor 0.15 its off-contact pair count fell to eight, but its two-sided successes were C1 and U7, outside D and E1.

## Paired detector checks

We used the same 12 review-517 misses and 178 visible clicks as the [ball pool study](README.md), with the revised contact times. Each detector arm below uses only its own tile peaks. The gap trigger uses an additional three crops only when there are no original full-frame components. The gap arm measures proposals on triggered frames only. No human coordinates choose crops. The two grids use 1088×612 and 736×414 crops. The ROI layout covers the central far court with a 960×540 crop at (480,120) and the lower field with two 1088×612 crops at (0,476) and (832,476). Each tile keeps up to six local maxima and the merged pass keeps 32 after 7 px suppression.

Cost is extra WASB triplets per source exposure, averaged across positive and negative windows. The current full-frame and far-court paths remain separate. "New" counts nearby detections on visible frames missed by all cached full, far and weak WASB sources. The cached sources alone covered 55 frames. "Both" counts windows with a qualifying top-eight segment on each side of the annotated time. These are separate tests of availability, not a hit predictor.

| Grid | Step | Floor | Cost | Near /178 | New | Both /12 | Off-contact segments/min | Off-contact pairs/min |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| All 13 | 1+2 | .05 | 26 | 109 | 56 | 4 | 1836 | 467 |
| All 13 | 1+2 | .15 | 26 | 92 | 41 | 3 | 925 | 134 |
| All 13 | 1+2 | .25 | 26 | 81 | 32 | 2 | 451 | 62 |
| All 13 | 2 | .05 | 13 | 101 | 50 | 4 | 1781 | 428 |
| All 13 | dedup | .05 | 10.11 | 94 | 44 | 1 | 1245 | 229 |
| 3×3 | 1 | .05 | 9 | 60 | 30 | 1 | 1242 | 229 |
| 3×3 | 2 | .05 | 9 | 87 | 39 | 2 | 1607 | 454 |
| 2×2 | 1 | .05 | 4 | 66 | 20 | 1 | 898 | 216 |
| 2×2 | 2 | .05 | 4 | 92 | 43 | 3 | 1157 | 238 |
| 2×2 | 2 | .15 | 4 | 72 | 26 | 2 | 369 | 26 |
| 2×2 | 2 | .25 | 4 | 65 | 21 | 1 | 222 | 20 |
| 2×2 | dedup | .05 | 3.11 | 75 | 27 | 2 | 539 | 144 |
| ROI | 2 | .05 | 3 | 89 | 40 | 1 | 1081 | 248 |
| ROI | 2 | .25 | 3 | 54 | 13 | 1 | 242 | 23 |
| Gap ROI | 2 | .05 | 2.01 | 56 | 31 | 0 | 480 | 65 |

The 2×2 step-2 scan at .05 retained 43/56 (77%) of the blind scan's new detections and three of four two-sided cases. Step 2 on all 13 retained 50/56 (89%) at half the cost. The cheaper ROI layout retained 40/56 (71%) and one of four. Simply pooling both spacings on both grids gave 3/10 visible contact matches versus 1/10 for 2×2 step 2 at .05 and 0/10 at .15.

Step 2 uses a centered triplet with a two-exposure stride on every eligible frame. Dedup uses a separate sequence of representative frames. Merge an exposure with its predecessor only if their 240×136 image mean absolute difference is below 0.65 and below 45% of both neighboring differences, at most once per pair. Reuse the representative's prediction for frame coverage and count it once for fitting. The heuristic merged 242 of 1,024 sampled exposures. It cannot verify underlying capture identity. A preliminary absolute-only rule was discarded because it could merge ordinary motion on quiet cameras.

## Negative controls and timing

The 48 disjoint off-contact windows, four per positive, were sampled with seed 517 from the same clips. Each center is at least 550 ms from a known or approximate contact. Unknown intervals and positive windows are excluded. The 816 frames cover 18.365 seconds. All segments surviving top-eight selection are counted as workload. A pair must have measurements within 100 ms on each side, at least 240 px/s velocity change and fitted lines within 16 px at closest simultaneous approach within 50 ms of the window center. Real ball flights can exist between hits. There are no negative-window identity labels, so these are clutter proxies, not verified wrong-ball rates or final false hits per minute. The 143 pairs in the blind pass occurred in 29 windows. The 2×2 step-2 arm produced 73, eight and six pairs at the three floors, in 19, six and five windows. A single pair changes the extrapolated rate by 3.27/min.

On an A100 80 GB PCIe, median FP16 batch times for 1, 3, 4, 9, 13 and 26 triplets were 3.83, 7.94, 10.22, 22.00, 31.50 and 62.05 ms. These are 12 timed repeats after three warmups with synthetic image arrays, including stacking, transfer, normalization, network and peak extraction. Decode, resizing, linking and downstream models are excluded. Threshold and gap comparisons use cached heatmaps' peaks, so estimated conditional triplet savings do not measure wall-clock savings.

## Corrected full-clip frozen replays

The original replay put local sigmoid peaks into a cache whose third coordinate means connected-component mass. That invalidates the old replay as a test of normal WASB blobs. The peak-only window counts and timings above are independent of that cache.

We rescanned D1, D2, D4 and E1. For each tile we used the Tennis WASB threshold (>0.5), 8-connected pixels, summed sigmoid weights and a weighted centroid mapped back to the source image. We suppressed duplicates within 7 px, kept up to 32 merged candidates and excluded duplicates of existing zoom detections. A singleton can still weigh less than one. The flight bank requires mass ≥1 for strong anchors and can still use weaker candidates elsewhere. The court path quality gate tests the path mean of scores capped at two against 0.25.

D ends at competitive selection. Only E1 runs through near serve and the flight bank. We kept the original base, gap, restart, multi and sequence inputs fixed, rebuilt far, both and motion views and reran v5b and their downstream selectors. Controls reproduce archived times within 10 microseconds. This isolates the zoom input. A primary track rebuild remains untested. The reviews used prefills and the recordings have informed development, so these are historical transfer checks.

| Added components | E1 strong / added | D matches /27 + extras | E1 matches /21 + extras |
|---|---:|---:|---:|
| None | — | 11 +5 | 13 +0 |
| ROI step 1 | 182/199 | 11 +4 | 13 +0 |
| Gap ROI step 1 | 50/58 | 11 +5 | 13 +0 |
| 2×2 step 1 | 197/217 | 11 +5 | 13 +0 |
| 2×2 step 2 | 294/320 | 11 +5 | 13 +0 |
| 3×3 step 1 | 352/377 | 11 +5 | 12 +0 |
| All 13 step 1 | 420/457 | 11 +4 | 12 +0 |

On D2, ROI and all 13 removed the extra at 17.620 s. Both 2×2 variants replaced it with an extra at 44.760 s. All six variants retained the same 11 D contacts and recovered none of the misses in D or E1.

### Why E1 lost two hits

On E1, the original ROI pass at 0.15 added 632 peaks and zero strong candidates. Replacing the scores of component members with their masses at the same peak locations made 182 strong. Both variants still lost 24.341 and 35.212 s. At 0.25 both variants lost only 35.212 s. Keeping only peaks above 0.5 preserved both hits even with raw scores. Weighted components also preserved both. In the control these two contacts first appear at competitive selection. In the failing ROI variants they are already missing there, before the flight bank runs. Weak candidates suffice to explain the ROI regression in this replay. With corrected 3×3 and all-13 components the competitive stage still misses 35.212 s.

## Replay

Run [tile_trial.sh](tile_trial.sh) in a fresh directory containing the ball_pool Python files and access to the referenced private caches. The corrected run is in `~/Projects/snufspin-tilemass.cl6hTK` on sc4. In `events.csv` plain names use components. Numeric suffixes are score-only diagnostics at the indicated peak floor in hundredths, retaining weak peaks. `fast` means 2×2 step 2 and `field` means all 13 step 1. See `mass.csv` for counts after suppression, `clutter/e1.events.json` for raw peak controls and `tests.log` for 14 passing tests including comparison with the upstream WASB postprocessor. The separate window study and timing files remain in `~/Projects/snufspin-tiles.rPQZNk` under `ablation.csv`, `windows.json` and `speed.log`. Its old `events.csv` used incompatible peak scores and is superseded.

# Court refinement on seven CalTennis clips

## Gravity-guided search and pooled median lines

The current solver accepted **7/7 clips**. The comparison below starts at
`79a2269`. We decoded the seven clips and reused cached TEXflip detections
and GeoCalib outputs, then regenerated proposals and fitted each camera.
The survey cameras were used for scoring only. These are development clips.

| Clip | Center error (m) | Landmark p90 (px) | Ray p95 (°) | Winning proposal |
|---|---:|---:|---:|---|
| c06E910 | 0.232 → 0.222 | 8.6 → 8.6 | 0.49 → 0.48 | Frame |
| c06E1020 | 0.261 → 0.135 | 9.0 → 11.2 | 0.53 → 0.50 | Pooled median |
| c06E1780 | 0.144 → 0.182 | 12.8 → 14.5 | 0.57 → 0.66 | Frame |
| c22W185 | 0.132 → 0.102 | 2.3 → 1.7 | 0.33 → 0.28 | Frame |
| c06E715 | 0.303 → 0.303 | 35.8 → 35.8 | 1.21 → 1.21 | Frame |
| c06W910 | 0.504 → 0.504 | 23.9 → 23.9 | 1.25 → 1.25 | Paint only |
| c06W1020 | 0.300 → 0.167 | 10.3 → 7.2 | 0.63 → 0.40 | Paint only |

The initial pooled search lost c06W910. Its 26 median fragments produced
enough competing rectangles to crowd out a good paint-only seed. We kept
a separate paint-only shortlist alongside the pooled search. Both now
compete even when an eligible frame proposal exists. A 6° proposal tolerance
accommodated gravity error on c06E715, where 4° yielded 47.8 px. The final
7° gravity check is unchanged. On c06E1780 the earlier 2.6 cm candidate
was still available but its normalized paint score was lower (5.59 versus
6.37 across eight images). Subpixel centering cannot resolve that discrepancy
on its own.

In one CPU timing pass over the same 56 LETR fragment sets (seven samples
and one median per clip), median time for `vp_partitions` fell from 37.86 ms
to 0.35 ms. That excludes the detectors, extra paint proposals, rectangle
matching, fitting and replay.

### Camera-only speed comparison

We held the previous replay's 48 scored views, selected pixels, clocks and
shot boundaries fixed, substituted the cameras and reran Stage 2. All 48
views retained common incoming support. The [per-view results](court-yaw.csv)
give speeds in km/h. The table reports absolute errors. This experiment
cannot measure changes in tracking, shot selection or coverage.

| Views | Median (km/h) | Mean (km/h) | p90 (km/h) |
|---|---:|---:|---:|
| All 48 | 2.86 → 2.81 | 3.19 → 3.08 | 6.51 → 5.96 |
| Bounce (27) | 2.01 → 2.27 | 2.78 → 2.85 | 6.17 → 5.61 |
| Airborne (21) | 3.83 → 2.92 | 3.71 → 3.38 | 6.35 → 6.34 |

Twenty views improved, 14 stayed identical and 14 regressed. Keeping the
new proposals and reverting to raw paint counts gave 2.86 km/h overall,
2.01 on bounces and 3.83 airborne. The tighter ranking accounts for most
of the change, including the bounce regression.

Separately, the optional radial launcher preserved all 5,635 frame times
when rectifying c06E1780. A 16-second excerpt completed the full pipeline
and rendered three events. This tests integration on a benchmark camera.
Wide-angle phone accuracy remains unmeasured.

## Earlier seven-clip benchmark

The automatic solver in `1461685` accepted all seven clips using
paint refinement and a median line fallback. The original segment solver accepted four,
and the first refinement in `7a7edb2` accepted five. These seven 94-second
clips cover only three camera placements. The two March 6 west clips were
used to develop the fallback, so they count as regression tests.

### How the winner changed

Each run used the same GeoCalib pinhole estimates and TEXflip detections on
seven frames. Refined runs also used a 13-frame median. The survey camera
was reserved for scoring. We allowed the court's 180° labeling symmetry
and computed landmark error on all 14 template points, including those
outside the frame. Ray p95 compares directions on a 65 × 37 pixel grid
spanning the frame. The values below compare the first refinement with
the update before the replay pipeline's separate capture adjustment.

| Clip | Center error (m) | Landmark p90 (px) | Ray p95 (°) | Updated focal (px) |
|---|---:|---:|---:|---:|
| c06E910 | 0.377 → 0.232 | 9.8 → 8.6 | 0.96 → 0.49 | 1838.2 |
| c06E1020 | 0.516 → 0.261 | 37.6 → 9.0 | 1.64 → 0.53 | 1842.7 |
| c06E1780 | 0.026 → 0.144 | 5.6 → 12.8 | 0.26 → 0.57 | 1788.2 |
| c22W185 | 0.492 → 0.132 | 22.8 → 2.3 | 1.06 → 0.33 | 1769.1 |
| c06E715 | 0.501 → 0.303 | 65.9 → 35.8 | 3.06 → 1.21 | 1787.4 |
| c06W910 | Rejected → 0.504 | Rejected → 23.9 | Rejected → 1.25 | 1714.5 |
| c06W1020 | Rejected → 0.300 | Rejected → 10.3 | Rejected → 0.63 | 1738.8 |

Ranking by paint with a strict improvement requirement for polished poses
changed all four original winners. On c06E1020 a polished median seed
beat the previous winner 21,419.5 to 20,935.5 on total paint despite a
lower median segment score (4.83 versus 4.90). On c06E1780 paint preferred
a less accurate camera. On c06E715 changing ranking alone would have
worsened landmark p90 to 120.4 px. Changing eligibility alone gave 46.4 px.
The two changes together admitted the polished version of the old seed,
which had joint segment support on only three frames.

On c22W185 the downstream helper fits outer markings on a separate median
and checks service lines before accepting a change. It raised the held-out
service score from 0.929 to 0.963 for the previous camera and reduced center
error to 0.252 m. Paint ranking already selects a better candidate from the
same original proposals. Its starting service score was 0.980 and the helper
declined its own adjustment (0.972). None of the updated cameras changed
during capture.

The simplified capture path uses the calibrated camera directly. After removing
the second paint fit, we repeated track association on all seven clips and
compared every camera and sample in the resulting replay inputs. All seven
matched the archived inputs exactly. Rebuilding the simplified solver's
cameras from decoded clips and cached detector outputs also reproduced all
seven camera matrices and translations exactly.

### Why the west clips needed another detector

Neither ranking nor eligibility recovered the west clips on its own or in
combination. The highest-paint existing candidates had zero frames with
two supported painted lines per direction. Their gravity discrepancies
were only 6.8° and 4.1°. Gravity constrains roll and pitch but leaves yaw
unresolved. The [median fallback](../../../snufspin/court_polish.py)
generated new line proposals from local contrast. A trial without the
color contrast filter produced a quarter-turn mismatch on c06W1020 that
passed the four-line test. Independent proposals now also need both
baselines on the median. All seven winners passed the bidirectional paint
test on 7/7 real frames. Both west winners still had 0/7 joint segment votes.

### Fixed-window comparison

On the 26 original automatic shots we retained the selected pixels and
time windows, substituted each camera and reran Stage 2. All methods were
scored at the same incoming stereo timestamps. Median absolute speed
error fell from 3.21 to 2.14 km/h (survey camera 1.90). Changing ranking
alone gave 2.14 and changing eligibility alone gave 3.21. The 15 bounce
views went from 2.48 to 2.01 and the 11 airborne views from 4.36 to 2.27.
These numbers exclude the separate capture adjustment. For the two west
clips the updated camera scored 3.70 km/h versus 3.23 with the survey
camera on 16 previously assisted shots.

### End-to-end replay

We held the replay pipeline at `f221002`, reused camera-independent
full-frame detections, motion and tiles, and reran camera-dependent
tracking, event selection and trajectory fitting. The updated run used
automatic calibration for all seven clips. A separate CLI run with the
new defaults reproduced the exact camera on c06W1020.

| Automatic coverage | Original | First refinement | Updated |
|---|---:|---:|---:|
| Clips accepted | 4/7 | 5/7 | 7/7 |
| Shot views scored | 26/55 | 32/55 | 48/55 |
| Scored on the four original clips | 26/31 | 27/31 | 27/31 |

The [matched comparison](court-matched.csv) uses only the 25 views on
the four original clips with incoming stereo timestamps shared by all
three runs. Each method can select its own pixels and shot boundaries.
The table gives median absolute speed error in km/h.

| Shared views | Original | First refinement | Updated |
|---|---:|---:|---:|
| All 25 | 3.57 | 2.38 | 1.77 |
| March 6 bounce (15) | 1.27 | 2.28 | 1.19 |
| Airborne (10) | 5.71 | 2.81 | 2.31 |

The update improved 15 of 25 views over the first refinement, including
10 of 15 bounces. On c06E715, outside that comparison, the five shared
views regressed from 2.70 to 3.05 km/h despite better geometry.

Across [all seven clips](court-automatic.csv), the 48 scored views had
median error 2.86 km/h and p90 6.51 km/h. All seven missing views were
airborne. The three originally rejected clips contributed 21/24 scores
with median error 3.21 km/h, compared with 2.92 using survey-assisted
calibration. The west clips contributed 9/10 on c06W910 and 7/8 on
c06W1020. Views from opposite sides can represent the same physical shot.

Both CSVs give speeds in km/h and span in seconds. Zero samples indicate
an unscored view. Compute absolute error by subtracting the stereo
`reference` from each method's speed and taking the absolute value.
`product` is the updated replay speed on its own incoming interval.

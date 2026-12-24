# WASB gap lengths and localization errors

This audit measures cached stride-1 WASB Tennis predictions before setting augmentation rates for the planned Rust model. It covers six GridTrackNet excerpts, three one-minute CalTennis pilot excerpts, and the separate Mar 9 SE scout. The runner checks the WASB revision, checkpoint, stride, observation provenance, decoded frame counts, timestamps and video hashes. It checks the three pilot track hashes against the [flight manifest](../trajectory/pilot-flights.json). Each scout segment is measured separately because the scout joins three nonconsecutive sections of its source. The Oct 2 secondary scout cache was empty.

## Gaps

A gap is a run of consecutive decoded frames with no measured WASB observation. The flight analysis covers the frames strictly between the marked contact and the reviewed bounce. Gaps touching a window boundary may continue beyond it. For an interior run, duration is the presentation timestamp of the next observed frame minus the timestamp of the first missing frame. The interval between the surrounding observations includes one additional frame period. Percentiles are linearly interpolated across runs.

| Sample | Missing frames | Gap runs (at a boundary) | Run p50 / p90 / max, frames | Interior gap p90 / max, ms | Missing frames in runs ≥5 frames |
| --- | ---: | ---: | ---: | ---: | ---: |
| GridTrackNet, six excerpts | 80/669 (12.0%) | 16 (2) | 2 / 9 / 38 | 188 / 1,268 | 56/80 (70%) |
| CalTennis Mar 4 and Oct 2, full excerpts | 4,053/7,192 (56.4%) | 382 (3) | 4 / 25 / 155 | 417 / 2,419 | 3,649/4,053 (90%) |
| CalTennis Mar 4 and Oct 2, 10 development flights | 63/518 (12.2%) | 20 (9) | 2.5 / 5.4 / 10 | 150 / 167 | 29/63 (46%) |
| CalTennis Mar 9 SW, full excerpt | 1,525/3,596 (42.4%) | 282 (1) | 3 / 14 / 56 | 234 / 934 | 1,192/1,525 (78%) |
| CalTennis Mar 9 SW, five pilot holdout flights | 85/296 (28.7%) | 25 (1) | 1 / 10 / 16 | 175 / 267 | 58/85 (68%) |
| CalTennis Mar 9 SE, three scout segments | 170/686 (24.8%) | 28 (2) | 3 / 12.3 / 43 | 242 / 717 | 141/170 (83%) |

The two 16-frame flight gaps were Mar 9–02 frames 918–933 and Mar 9–03 frames 1046–1061. Each spanned 267 ms, with 284 ms between the surrounding observations. The longest development-flight gap was Oct 2–04 frames 2391–2400 at 167 ms. The longest GridTrackNet gap was Amateur Grass frames 121–158 at 1.27 s. Its full-excerpt coverage and the multi-second CalTennis gaps have unknown ball visibility. The Mar 9–01 review confirmed a visible ball on frames 60–62 within the seven-frame raw gap at 57–63.

## Error sizes

Error is Euclidean distance to a visible-ball center in decoded source pixels, conditional on WASB emitting a point. The runner also records signed offsets and error as a percentage of image diagonal. A hidden label records visibility only. The 1280×720 GridTrackNet and 1920×1088 CalTennis samples differ in resolution and label selection.

| Labels | Visible without a detection | Scored detections | Error p50 / p90 / p95 / max, px |
| --- | ---: | ---: | ---: |
| GridTrackNet failure review | 12/41 | 29 | 2.04 / 20.43 / 29.82 / 39.61 |
| GridTrackNet random controls | 1/11 | 10 | 1.65 / 10.47 / 11.71 / 12.96 |
| CalTennis development, picked airborne centers | 0/95 | 95 | 0.95 / 1.83 / 2.45 / 4.63 |
| CalTennis pilot holdout, picked airborne centers | 0/46 | 46 | 0.71 / 1.73 / 3.07 / 4.77 |
| CalTennis development, confirmed bounce centers | 3/10 | 7 | 0.03 / 1.39 / 2.39 / 3.39 |
| CalTennis pilot holdout, confirmed bounce centers | 1/5 | 4 | 0.04 / 0.06 / 0.06 / 0.06 |
| Mar 9 SW, stereo-review image centers | 3/30 | 27 | 1.47 / 4.78 / 5.05 / 8.55 |
| Mar 9 SE scout, stereo-review image centers | 1/91 | 90 | 1.19 / 2.87 / 3.97 / 5.45 |
| Mar 9, targeted audit of two failures | 3/13 | 10 | 833.84 / 942.13 / 1,174.84 / 1,407.55 |

The failure review has WASB detections on 3 of 4 hidden frames. The controls have a detection on 1 hidden frame out of 1. These labels supply no ball center for error scoring. The CalTennis picked centers used WASB to locate crops and skipped dubious detections. The bounce review also started from existing marks. The resulting low errors measure agreement on these selected frames and may partly reflect shared labeling inputs. The targeted review was deliberately sampled near faults, so its distribution cannot estimate false-positive prevalence. [GridTrackNet labels and selection](README.md) · [CalTennis labels and selection](../trajectory/caltennis-pilot.md) · [Stereo marks and source synchronization](../trajectory/mar9-stereo.md)

### Reviewed wrong-track runs

| Clip or flight | Consecutive flagged frames | Duration | Offset from ball center |
| --- | --- | ---: | ---: |
| Amateur Grass, hand or forearm | 28–29 | 67 ms | 19.1–25.7 px |
| Amateur Grass, hand or forearm | 33 and 35, separate runs | 33 ms each | 39.6 and 32.6 px |
| Mar 9–01 | 64–66 | 50 ms | 879.6–890.4 px |
| Mar 9–01 | 68 | 17 ms | 866.1 px |
| Mar 9–01 | 72–75 | 67 ms | 755.0–801.6 px |
| Mar 9–05 | 2202 | 17 ms | 1,407.5 px |
| Oct 2–05 and Mar 9–05 | 3146 and 2190, respectively | 17 ms each | Unscored |

Mar 9–01 alternates between unobserved frames and measured wrong positions across all 19 frames from 57 through 75, about 317 ms. The wrong point on frames 64–66 is near the bottom of the image, while frames 72–75 place it far to the right. The offsets across each group are consistent in direction. At Mar 9–05 frame 2202 the pilot mark followed the wrong object around (1657, 353). The clean crop shows the rally ball near (253, 269). The audit also re-marked Mar 9–01 frame 55 and excluded the known-wrong Oct 2–05 center at frame 3146 from pixel scoring. The original pilot annotations remain the historical input. [Grass diagnosis](../../docs/trajectory-decisions.md#2d-tracking-and-candidate-selection) · [Pilot flags](../trajectory/pilot-review.json) · [Targeted marks and method](wasb-audit-labels.json)

## What this establishes for augmentation

Of the 63 missing development-flight frames, 58 (92%) belonged to multi-frame gaps. The Mar 9 pilot holdout had 70 of 85 (82%). Under independent 10% frame loss, about 19% of missing frames would have a missing neighbor away from boundaries. A comparison should cover contiguous loss as well as independent removal, with timestamps kept at their original spacing. The observed wrong runs also motivate a separate test with coherent off-ball positions and gaps mixed together. Subpixel-to-few-pixel jitter covers typical agreement on selected centers, while the reviewed wrong tracks cover a much larger range.

Table 3 of *Uplifting Table Tennis* used random 10% frame removal and half FPS at evaluation. The timing-aware model helped preserve spin accuracy at half FPS, and architectures that accommodated variable-length inputs substantially reduced trajectory degradation under missing detections. Appendix C reports difficulty with consecutive detections on feet or paddles. The Snufspin caches establish durations and magnitudes to test. The available labels cannot establish an episode frequency for either visible-ball misses or wrong tracks, and this audit sets no training augmentation rates. Mar 9 retains the prior pilot split name, although it was inspected for this audit. [Uplifting Table Tennis, Table 3](https://arxiv.org/html/2511.20250v1#S5.SS3) · [Appendix C](https://arxiv.org/html/2511.20250v1#A3)

## Reproduce

Run from the repository root with the existing local source clips, cached tracks and `ffprobe`. The analysis runs in the existing Python benchmark tooling and performs no model inference.

```sh
mkdir -p outputs/wasb-audit
python3 -m benchmarks.tracking.audit_wasb > outputs/wasb-audit/results.json
```

The JSON includes input paths and hashes, per-window runs, source timestamps in the frame scores, and per-frame offsets for the confirmed wrong-track cases. Two runs reproduced the JSON byte for byte. The 27 windows were cross-checked using independent transitions on a binary missing-frame mask. The six GridTrackNet label cohorts reproduced their frozen per-frame scores. Eight scout spot checks, including both sides of each edit, decoded identically to the mapped source frames.

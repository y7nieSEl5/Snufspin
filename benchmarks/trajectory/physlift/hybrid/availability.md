# Availability-aware fusion across six session groups

**The new gate recovered eight of ten previously suppressed D2/D4 hits, but overall F1 fell.** With both models calibrated on two groups, it gained 17 matches and made 47 more false calls. BC alone contributed 25 of the additional false calls. Keep the [previous model](holdouts.md) as the baseline.

## Matched comparison

Each row uses the pooled development threshold for each model. Counts go from the original gate to the new gate.

| Test | Calibration | Thresholds | Original F1 | New F1 | Matches | Extra |
|---|---|---|---:|---:|---:|---:|
| P | T + E | .75 → .81 | 93.33% | 92.02% | 98 → 98 | 7 → 10 |
| T | V + P | .83 → .85 | 87.57% | 87.18% | 250 → 255 | 17 → 26 |
| V | BC + T | .80 → .85 | 88.31% | 82.67% | 34 → 31 | 0 → 1 |
| BC | UD + V | .76 → .84 | 66.99% | 62.76% | 70 → 75 | 18 → 43 |
| UD | E + BC | .65 → .84 | 59.46% | 62.90% | 33 → 39 | 18 → 25 |
| E | P + UD | .82 → .86 | 72.34% | 76.00% | 34 → 38 | 3 → 5 |
| All 690 hits | | | **81.60%** | **80.24%** | 519 → 536 | 63 → 110 |

| Threshold selection | Original F1 | New F1 | New matches | New extra |
|---|---:|---:|---:|---:|
| Two groups | 81.60% | 80.24% | 536 | 110 |
| Original single group | 81.62% | 78.34% | 557 | 175 |
| Fixed .55 | 78.61% | 70.57% | 590 | 392 |

Two-group calibration helped the new model most on T, reducing extra calls from 88 to 26 while losing 15 hits. On E1, the original gate found 4/21 with one extra using P alone and 5/21 with one extra using P + UD. The new gate found 13/21 with four extras using P alone, 10/21 with one extra using both and 14/21 with nine extras at .55. The pooled AP drop from 84.27% to 82.37% suggests that threshold selection alone cannot explain the regression.

## Previously reviewed contacts

The new BC and UD blend thresholds are both .84 under either calibration scheme. Comparing [original](fragment_events.csv) and [new](availability_fragment_events.csv) references by clip and time gives the following outcomes.

* D2 went from 1/9 to 5/9 and D4 from 0/9 to 4/9. The new model retained the original D2 match, recovered all seven cases with empty anchor features and recovered one of three with some anchor input. D2 at 34.320 and 39.620 s still missed with peaks of .670 and .696. Nonempty features do not establish track identity.
* Of the original three C1 and two B8 losses, none crossed .84. The strongest eligible blended peaks were .770, .555 and .493 on C1, and .488 and .637 on B8. C1 now matched 20/30 and B8 matched 1/4. Lower thresholds on the old model and different selected thresholds make aggregate loss counts insufficient to identify these contacts.

## Method and verification

[Features and gate](path_net.py) measure each stream's observed and continuous tick fractions over ±100 and ±300 ms. A continuous tick has both a predecessor and a successor on the same path within 75 ms. The fragment stream counts each tick once even if many tracks overlap. A temporal head sees these eight features, four logits and non-null association probability. Its initial fragment weight ranges from .953 with no anchor observations to .119 at half or higher anchor density. A learned residual can override this preference.

[Training](compete.py) masks 35% of sampled anchor windows in expectation, using the whole window a quarter of the time and otherwise a random 1–4 s span. Another 15% draw a span around a real observation from a different unmodified training clip in the batch, skipping if unavailable. Spans are clipped to available length. Both operations precede encoding by the frozen anchor. Fusion and augmentation changed together, so this comparison cannot separate their effects. The two seeds, loss weights, four training groups per fold, 768 hybrid timelines and 244 stereo views are unchanged.

[Calibration](holdout_score.py) pools the usual next-group predictions with raw predictions for the preceding group from its own fold. That second predictor reserved the target group for calibration, so neither predictor trained on the target. Only untuned predictions enter the pool. The previous fold's threshold and test labels from the target group are excluded. The two contributing models have different training groups. The threshold maximizes pooled hit F1, so groups with more events have greater influence. These are reused development recordings.

Run `bash holdouts.sh` in the [original scratch environment](holdouts.md). For the control use the training and model scripts at `3bb87b1` with the current scoring script through summary, then rename the two availability tables to the control filenames before running the new version. This run reused identical detector inputs and selected checkpoints for both adaptations. The original per-clip counts and paired changes were reproduced exactly at both original operating points. All 20 tests passed. The branch audit allows .0001 floating-point variation on replay and requires exact matched indices and call counts. Its branch-specific calibration uses the original single-group scheme.

[New metrics](availability.csv) · [New clips](availability_clips.csv) · [Control metrics](availability_control.csv) · [Control clips](availability_control_clips.csv) · [Branch counts](availability_fragment_clips.csv) · [Timed calls](availability_fragment_calls.csv)

# Six session-grouped hit detection benchmarks

**Anchored competing tracks improved pooled hit F1 from 78.66% to 81.62%** over 690 reviewed hits in 29 recordings. Most of the gain came from fewer false positives. The anchored model made 36 fewer extra calls and matched eight more hits. Its precision rose from 82.96% to 88.22% and its recall from 74.78% to 75.94%.

[Fold metrics](holdouts.csv) include both operating points and the thresholds. [Per-clip results](holdout_clips.csv) include paired changes in the matched hits. The [model description](anchor.md) covers the continuous anchor, source randomization and detector inputs.

## Calibrated results

Each row uses thresholds chosen separately for the two models on the named calibration group. Match counts and extra calls run from selected to anchored.

| Test | Calibration | Hits | Selected F1 | Anchored F1 | Matches | Extra calls |
|---|---|---:|---:|---:|---:|---:|
| P | T | 105 | 91.35% | 94.12% | 95 → 96 | 8 → 3 |
| T | V | 304 | 84.33% | 87.86% | 253 → 257 | 43 → 24 |
| V | BC | 43 | 79.01% | 88.31% | 32 → 34 | 6 → 0 |
| BC | UD | 121 | 67.89% | 66.67% | 74 → 71 | 23 → 21 |
| UD | E | 60 | 51.79% | 58.93% | 29 → 33 | 23 → 19 |
| E | P | 57 | 70.97% | 70.97% | 33 → 33 | 3 → 3 |
| Pooled | | 690 | 78.66% | 81.62% | 516 → 524 | 106 → 70 |
| Equal-weight mean | | | 74.22% | 77.81% | | |

The anchored model recovered 23 hits that selected missed and lost 15 that selected matched. T accounted for 19 of the 36 fewer false positives. V had no extra calls on its one recording, but still missed nine hits.

BC was the only calibrated F1 regression. Four recovered hits came with seven losses, including three on C1 and two on B8. UD remained hardest, with 27 misses out of 60. E's tie masks two gains and two losses on E2. Both models found only four of 21 hits on E1.

## Common threshold and ranking

At the common .55 threshold, anchored improved F1 in all six groups. Pooled F1 increased from 72.52% to 78.61% and equal-weight mean F1 from 68.44% to 75.24%. Anchored matched 553 hits with 164 extra calls, compared with 541 and 261 for selected. Its higher recall at .55 came with 94 more false positives than at the calibrated thresholds.

Pooled average precision rose from 79.52% to 84.27%. AP improved in five groups, with the largest increase on UD (49.90% to 63.94%). BC slipped from 69.54% to 68.90%. Pooled AP ranks raw out-of-fold scores across models trained on different splits, so the fold-level rankings are useful when confidence scales differ.

## Protocol

The calibration group rotates in the order P, T, V, BC, UD, E, then P. The remaining four groups supply real training recordings. Every clip occurs once in test, once in calibration and four times in training. The two models use the same splits and average probabilities over seeds 801 and 802. Each seed shares only the synthetic initialization across folds, resetting weights, RNG state and optimizer before real fine-tuning. The selected model also uses the four auxiliary reviews from February 27 and March 6. Adaptation starts from its fold's selected checkpoint and uses the four training groups, 768 hybrid timelines and 244 stereo views. Anchor features matched the selected inputs on all 29 recordings, and the frozen parameters matched the corresponding selected weights for all 12 models.

The archived scorer suppresses peaks within 180 ms, excludes unknown intervals and approximate marks, and matches one-to-one within 100 ms. Each model selects the F1-maximizing threshold from .05 through .99 in .01 steps on its calibration group, breaking ties toward the lower value. The fixed .55 comparison and AP use the same frame predictions. P reproduced the prior 95/103 and 96/99 results. These recordings informed model development, particularly P. The experiment measures grouped transfer on reused data and does not establish performance on a new recording session.

## Reproduction

Run `bash holdouts.sh` from a fresh scratch directory with the hybrid scripts, sibling ball_pool helpers under `pool/`, four GPUs and the original private archives. The recorded run overlapped independent stages. The shell wrapper was syntax checked and its component stages were run on the compute host. All 18 tests passed. Rebuilding both CSVs from the saved scores produced byte-identical files before cleanup. No weights, frame predictions, video caches or production changes are included.

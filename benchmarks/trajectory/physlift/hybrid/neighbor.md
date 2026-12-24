# Neighboring-court rallies and contact-offset shrinkage

The combined change reached **82.95% hit F1**, with 552 of 690 hits matched and 89 extra calls. The [previous activity model](activity.md) matched 558 with 83 extras (83.85%). Keep the previous model as the reference. The new timing rule reduced jitter, but the lower hit weight did not recover D4, and more reviewed wrong-court calls recurred.

## What each training change did

The four runs shared 768 host timelines, the real recordings, pose inputs, frozen anchor checkpoints, two seeds per fold and the six session splits. The table uses the 35–70 ms taper in every row and calibrates each model on its two development groups. The previous model's published 83.85% used its full offset.

| Synthetic neighbor | Hit weight | Matches | Extra | F1 | D4 hits / 9 | Old adjacent-court calls recurring / 11 |
|---|---:|---:|---:|---:|---:|---:|
| Off | 12 | 552 | 89 | 82.95% | 1 | 7 |
| Off | 4 | 544 | 87 | 82.36% | 0 | 7 |
| On | 12 | 551 | 79 | 83.48% | 1 | 8 |
| On | 4 | 552 | 89 | 82.95% | 0 | 9 |

At weight 12, decoys removed ten extras overall at the cost of one match. They also increased recurrence among the eleven reviewed adjacent-court errors. At weight 4, decoys gained eight matches with two additional extras. An overall reduction in extras is insufficient evidence of better court ownership. The combined variant still made zero calls in 193.68 s of reserved downtime. [Factorial comparison](neighbor_comparison.csv), [full metrics](neighbor.csv), [per-clip counts](neighbor_clips.csv), [reserved downtime](neighbor_reserved.csv)

Recalibrating each full-offset model separately on the two development groups gave a different ranking. Decoys with weight 12 and full offsets scored **84.48% F1** (558 matches, 73 extras), the best pooled F1 of these configurations. It retained one D4 match and repeated eight reviewed adjacent-court errors. Decoys with weight 4 and full offsets scored 84.22% (571 matches, 95 extras), with one D4 match and ten recurring adjacent-court errors. The better aggregate score therefore does not establish transfer of the intended court-ownership behavior. [Independently calibrated full-offset results](neighbor_full.csv)

**U7, B6 and C4.** The combined model suppressed U7 at 9.10 s but still fired at 13.917 and 15.65 s. At 13.917 s the fragment branch scored .0015, the anchor .9932, and the fused hit probability .8725 against a .80 cut. The gate assigned the fragment about 30% of the logit blend. B6 retained both reviewed wrong-court calls. C4 retained the 27.517 s call and regained the 38.0 s error, where the fragment branch itself scored .882. Recurrence uses a one-to-one 180 ms neighborhood around each old unmatched call. These eleven reviewed examples do not cover newly introduced errors. [Branch traces at identical times](neighbor_ownership.csv), [review replay](neighbor_review.csv)

**D4.** The combined threshold fell from .85 to .80, but the strongest eligible score within 100 ms of any D4 hit was only .695, at the 16.78 s contact. The other eight best scores were at most .306. Even a .50 cut yielded only 1/9 with seven extras. Under the same timing policy and .50 cut, the weight-12 plain model recovered 4/9 with nine extras. Lowering the positive weight moved the scores down without solving the missed contacts. [Threshold sweep](neighbor_d4.csv), [per-contact scores](neighbor_contacts.csv)

## What the timing rule buys

The old model reproduced its published counts with the original thresholds. The table changes only inference-time displacement and keeps the thresholds fixed within each model. Median absolute error uses the same contacts across all five timing policies within each model (543 previous, 544 combined).

| Offset policy | Previous matches / extra | Previous median | Combined matches / extra | Combined median |
|---|---:|---:|---:|---:|
| Raw peak | 547 / 100 | 15.0 ms | 550 / 93 | 15.0 ms |
| Full learned offset | 558 / 83 | 20.0 ms | 559 / 82 | 19.5 ms |
| Zero through 35 ms, full by 70 ms | 552 / 89 | 15.0 ms | 552 / 89 | 15.3 ms |
| Hard 35 ms cutoff | 553 / 88 | 15.0 ms | 553 / 88 | 15.9 ms |
| Smooth from zero to full by 35 ms | 556 / 85 | 16.7 ms | 558 / 83 | 17.6 ms |

The primary taper restored most of the raw peak's precision on already-localized strikes. It also discarded part of the correction needed to enter the 100 ms match window. The gentler 0–35 ms ramp kept more rescues. On the previous model it recovered nine of the eleven net gains while adding 1.7 ms to median error. The two alternative 35 ms rules were diagnostic replays after the primary result. [Timing comparisons](neighbor_timing.csv), [clip-level ablation](neighbor_offsets.csv)

## Augmentation and replay

Each successful augmentation takes clean observations from a distinct simulated training rally, shifts its world Y by a signed 14–18 m, offsets its clock independently, projects it through the host camera, and injects visible observations before track linking. It retains donor gaps and one observation per host exposure. Injection requires at least six visible observations and support near a donor contact. Each donor observation receives negative association supervision. Host hits, bounces and their timing remain the event targets, including when the two players strike simultaneously.

Of 768 host timelines, 758 received a visible decoy, with 75,652 added observations around 1,792 supported donor contacts. Of those contacts, 1,578 were more than 200 ms from any host hit. On 145 of the 758 exposed timelines (19.1%) the anchor followed the wrong court during visible decoy runs. Each run was encoded separately to avoid artificial velocity spikes at switches. A paired rebuild checked all event and association-coverage targets against the plain inputs and verified that only the designated anchor tensors changed. [Generator](tracks.py), [exposure counts](neighbor_exposure.csv)

The adapted fragment and fused hit losses use weight 4. The bounce weight is 10. The frozen anchor is shared across all four conditions. During inference the primary taper multiplies the signed offset by a smoothstep between 35 and 70 ms, then shifts local maxima before the existing 180 ms suppression. The prediction entry point accepts `timing="soft35to70"` (default), `"soft0to35"`, `"hard35"` and `"full"`. Both predicted and applied offsets are exported in seconds. [Model changes](compete.py)

Run `bash holdouts.sh` and then `bash neighbor_controls.sh` from a fresh sc4 scratch directory containing the hybrid scripts and ball-pool helpers. The control script rebuilds plain synthetic data and trains the three remaining combinations. These are reused development recordings. [Holdout pipeline](holdouts.sh), [control pipeline](neighbor_controls.sh)

All 26 tests passed on sc4. Each of the four timing modes ran through the prediction entry point on D4. The selected-path control reproduced the previous metric table exactly. A replay preserved the event counts and rankings; floating-point branch traces varied by at most 0.000022. The twelve result tables matched their sc4 checksums after transfer. The run directory, temporary video features and all 48 adaptation checkpoints were removed.

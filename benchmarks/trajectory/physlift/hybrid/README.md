# Rally hit detection

[Hit-window trimming](trimming.md) uses the exported hit_peaks scores for non-destructive edit decisions.

The default detector in the [integrated rally runner](../../../../docs/rally-replay.md) is **hand_toss**. Use [infer_hits.sh](infer_hits.sh) from a prepared recording directory on sc4. Keep the hybrid and ball_pool directories next to each other. The launcher uses the existing CUDA environment and the checkpoint package at `outputs/hand-toss-net-01/frozen-model` relative to the checkout. Set `HAND_TOSS_MODEL` to point at a staged copy. The [manifest](hand_toss.sha256) pins the two checkpoints, calibration peaks and policy.

```sh
cd "$recording_dir"
bash "$checkout/benchmarks/trajectory/physlift/hybrid/infer_hits.sh" e1 e2
```

With no IDs the runner reads the keys of `plan.json`. Each `raw/<id>/` needs the prepared clip, contact.jsonl, <id>-30.jsonl pose stream, candidates.json, zoom.json and the corresponding calibration when applicable. Use a separate recording directory for each batch. Generated tiles and features go in `hit-cache/`. The runner creates `hits/<id>.json` once per recording with source video hash, `hit_peaks`, `hits_s`, detector, cutoff, timing policy and separate net candidates as [seconds, score] pairs. The hit path runs without the live-play engine or ownership rules. Net candidates are diagnostic. Use `blind/infer.sh --paired` in the original staged benchmark to reproduce the archived comparison.

The two-seed model retains its .86 hit threshold. At a raw peak with fewer than 200 ticks (3.33 s) of context on one side, skip the timing adjustment if it points toward that boundary. This acts on the assembled recording, so interior crop seams are unaffected. The original calibration and replay results below use unguarded offsets.

For new hand_toss exports, `soft35to70_guarded` keeps the raw peak when the predicted shift is at most 35 ms, smoothly increases the correction to full strength at 70 ms, and rounds to 60 Hz ticks. The [earlier timing comparison](neighbor.md#what-the-timing-rule-buys) found lower median error with this taper but fewer matches within 100 ms. The current .86 threshold was calibrated with soft0to35. The saved calibration peaks already include that correction and cannot measure the new policy.

Exports stop at the last source timestamp even when the feature grid extends through a longer inferred final exposure. With the previous soft0to35 edge guard on E1, E2 and D4, two of 66 calls moved, both on E2 (1.550 to 1.567 s and 100.100 to 100.066733 s). Both versions matched 60 of 66 references at 100 ms with six extra calls. These are training recordings used for regression testing.

## Experiment history

[Audio onset and synchronization audit](audio.md) tests acoustic support, timing and missed hits on the 29 development recordings.

[Geometric timing and candidate verification](contact_refinement.md) reports the six-group replay and optional exporter for timing, RGB, flight and sequence models.

The [hand toss and net contact experiment](hand_toss.md) scales the hybrid pool to 3,072 timelines. The previous [controlled comparison](neighbor.md) tested neighboring-court decoys, positive loss weight and timing shrinkage.

The activity baseline reached 83.85% hit F1 across six session groups. [Player activity, learned fusion and contact-time refinement](activity.md)

The earlier comparisons cover the [original six holdouts](holdouts.md) and the [availability-aware gate](availability.md).

For the subsequent single-track and multi-tracklet parity checks, see [Tripod parity](parity.md) and the [anchored rerun](anchor.md).

The initial pilot retained live-play. The hybrid generator improved ranking at a low false-positive budget in all three seeds, but did not improve mean hit F1. A linear classifier could still tell simulated and stereo-supported tracks apart. Proposals lost almost half the visible ball observations on the reviewed failures.

## Results

Each seed evaluates 690 annotated hits in 29 recordings once per arm. Values below average the three pooled scores for seeds 731–733. [Per-seed results](pilot.csv) include the six held-out groups. Calls use local maxima at 0.5, 250 ms suppression, exclusion of unknown and approximate regions, and maximum-cardinality one-to-one matching within 100 ms. The first exploratory count using all above-threshold frames was superseded by this local-maximum decoder.

| Arm | Training | Precision | Recall | F1 | Recall at 20 extras | Inactive FP/min |
|---|---|---:|---:|---:|---:|---:|
| A | Real | .392 | .649 | .488 | .142 | 1.25 |
| B | Existing simulation | .221 | .450 | .292 | .019 | 5.74 |
| C | Hybrid simulation | .271 | .369 | .292 | .044 | 0.21 |
| D | B then mixed fine-tuning | .389 | .669 | .489 | .117 | 2.92 |
| E | C then mixed fine-tuning | .363 | .653 | .466 | .173 | 1.57 |
| F | E plus stereo | .362 | .638 | .458 | .171 | 2.27 |
| G | F with physical features throughout | .377 | .675 | .480 | .192 | 3.33 |

At 20 extra calls D recovered 79/76/88 hits, E recovered 111/112/136 and G recovered 159/119/119. This is a retrospective ranked budget pooled across folds. It does not yield a deployable threshold. Inactive rates average fold models on the same 195.08 seconds of explicitly reviewed March 22 downtime. Repetition adds no independent footage. The model forward pass including transfers took about 0.002 ms per exposure on warmed full clips, excluding detector, proposals, decoding and reconstruction.

P2/P3, T1–3, V5, B+C, U+D and E form six disjoint holdout groups with 105, 304, 43, 121, 60 and 57 hits. These conservative blocks keep January 13 U/D together and combine related public sources. D3 and E3 remain excluded. February 27 and March 6 donate training clutter. Stereo uses 122 physical shots in 244 views after reserving March 22. These are development recordings, including previously inspected misses. There is no claim of blind validation on a future session.

The single-seed E holdout scaling check used whole groups. Zero-shot C scored .288 F1. Training on V or UD (43 or 60 hits) gave .402 or .294, P+BC or P+BC+UD (226 or 286) gave .460 or .446, T+V+BC or T+BC+UD (468 or 485) gave .450 or .398, and T+P+BC+UD or all remaining groups (590 or 633) gave .459 or .446. The changing session mix and seed variation prevent inferring a plateau.

## Where the evidence goes

* The 12 review-517 misses are diagnostic only. Full WASB plus cached tiled peaks and native transients found 142 of 178 visible clicks within 12 native pixels. Eight retained slots covered 73. Three cases had qualifying tracks on both sides, three on one side and six on neither, requiring three matches and at least half the track on that side. This differs from the earlier four-source pool and its per-side proposal budget.
* Among those 73 exposures, F selected 18/19/0 correctly and G selected 35/10/2. The full-clip event replay uses the common archived blob stream. Tiled and native rescans exist only near selected failures and are excluded from full-clip training and scoring. Association is scored on those short windows separately. G found 3 of 9 repeated one-sided events and 3 of 6 repeated hidden-contact events across seeds. These subsets overlap and contain only three and two distinct contacts. A has no trained association, bounce or activity head.
* A logistic probe on speed, acceleration, duration, gaps and residual statistics achieved .969 AUC for existing simulation versus stereo and .939 for hybrid versus stereo. It trains on the first 300 simulations and non-March-9 stereo, then evaluates on 84 other simulations and March 9. Only 60 Hz positive tracks with at least five supported points enter. Stereo selection favors clean tracks and the camera distributions differ, so separability cannot be attributed to smoothness alone.
* Across the 60 auxiliary training contacts, any WASB component was present at 23% of closest exposures, 35% within 60 ms and 68% at 150–300 ms. These are upper bounds on ball presence. No dropout estimate was fitted to the selected misses.

## Implementation and replay

Copy this folder into an empty scratch directory on the experiment host and run `bash pilot.sh` there. The script expects the original private archives listed in [data.py](data.py), the matching live-play helpers, the existing PyTorch environment and four GPUs. It rebuilds raw downtime caches, tests the code, runs the oracle before training, and writes aggregate CSV plus temporary arrays, predictions and checkpoints. The recorded run used the same stages with concurrent capture and a separate pass for inactive scoring. Keep the CSV and remove the scratch directory after inspection.

The shared builder links raw detections with velocity gating and encodes local ±120 ms tracklets. Confidence is bounded only in features. The 190,323-parameter network attends across slots and a null token, then uses six dilated temporal blocks. It pools competing hypotheses before association selection. G fits local gravity-constrained ray hypotheses with soft position and speed priors and residual confidence. It does not consume reference depth at inference.

The first 384 auxiliary training timelines supply paired flight states and simulator gaps. The hybrid arm projects into the donor camera over a contiguous reviewed interval from 271 seconds of downtime with 5,154 components. It adds correlated noise, extra far-side losses and paired contact and noncontact gaps before linking. The two simulation arms differ in camera, corruption and distractors together. They do not isolate clutter alone. Pose features are available on the real stream with 45% training dropout. The synthetic arms have no donor pose. Stereo uses measured positives within 12 px of reference projections, masking unsupported labels. No Stage 2 pseudo-labels are used.

Pretraining uses 450 AdamW steps. Fine-tuning uses 160 steps, eight synthetic and eight real windows per batch, plus two stereo windows for F/G. A uses 16 real windows. Each window spans 128 samples at approximately 30 Hz. Fixed steps avoid selecting checkpoints on evaluation groups. Missing labels are masked independently. Training randomly removes whole frames. This pilot does not train a dense multi-source detector or use mirroring.

For offline inference, run `python infer.py G/p/model.pt streams.jsonl predictions.jsonl shots.jsonl --motion` from a trained seed directory. Supply one JSON object per recording with `id`, pinhole `camera`, increasing `frame_times_s`, and parallel `frames` containing lists of [x, y, score, source] in the calibrated grid. Sources 0/1/2 denote full, tiled and native detections. Optional `people` supplies per-frame lists of player objects. Only G uses `--motion`. The final association column is null. Use a jointly trained checkpoint for shot export.

The experimental bridge exports adjacent predicted hits with one predicted bounce and at least four selected observations on each side. For seed 731 G on P2/P3, standalone association probabilities exactly matched replay and the archived Stage 2 `infer-real-physics` command returned 60 outputs from 60 exported intervals. This tests compatibility only. No production weights or decoder changed.

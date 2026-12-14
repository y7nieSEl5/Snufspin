# Joint ball events and activities

The [first activity model](activity.md) implements the staged part of v6. It pools frozen v5b-real scores at 10 Hz and leaves timestamp detection to Combined. This experiment tests a shared representation from scratch. It keeps the old models, edit guards and default command intact. The strongest follow-up candidate uses the new model for activities only, with the original training mix and no component score at inference.

The [follow-up stereo audit](stereo-audit.md) measures detection and association errors and tests motion-supported weak-peak recovery.

## How the comparison works

The new offline model sees calibrated rays, camera-plane position, signed motion before and after an observation, temporal gaps and an optional WASB component mass. The nearest measurement supplies features up to 100 ms away, with its signed time offset. A 60 Hz grid gives common timing across cameras. It cannot reconstruct unobserved frames. Five noncausal residual blocks feed a second stack at 10 Hz. The event readout joins local and pooled features for hit, bounce and net probabilities. The slow branch predicts the same eight activities as the staged model. An auxiliary classifier distinguishes distractors and the five clean ball phases. This replaces the v5b local fits and encoder. It does not fine-tune the v5b checkpoint. No pose, depth solution or ground truth enters prediction.

Two seeds, 801 and 802, each use 2,000 updates on 48 synthetic crops of 12 seconds, followed by 100 updates on 36 synthetic and 12 real crops. Real crops use only the four existing February 27 and March 6 training reviews. Mask uncertain events and coverage gaps, and marginalize real activity labels over compatible states. The optional score channel drops out on half the crops. Average predicted probabilities across seeds. All arms have the same training schedule and optimizer. The events-only control removes both activity and clean-phase losses. The v5b comparison spans different features, architectures and training schedules.

## Real results

Use the original source clocks and review masks for scoring. Tripod P2/P3 contain 105 hits on one date, elevated V4/V5 contain 106 on another. Each pair shares a camera. Exclude simultaneous balls and two known glitches. Score one-to-one within 100 ms at 0.55 with 180 ms suppression. Average precision (AP) ranks all suppressed peaks, assigning each to its nearest free label within 100 ms. The fixed threshold need not be equally calibrated across models. The percentages below come from reused footage. They do not establish significance or generalization. September T1–T3 remain sealed.

| Model | Tripod matched / called | F1 / AP % | Elevated matched / called | F1 / AP % |
|---|---:|---:|---:|---:|
| v5b-real | 94 / 114 | 85.8 / 87.2 | 26 / 47 | 34.0 / 35.3 |
| Events only | 90 / 108 | 84.5 / 86.0 | 30 / 103 | 28.7 / 30.6 |
| Joint, original shots | 91 / 124 | 79.5 / 84.2 | 30 / 101 | 29.0 / 27.2 |
| Joint, original shots, score off | 94 / 123 | 82.5 / 87.4 | 28 / 96 | 27.7 / 28.0 |
| Joint, varied shots | 89 / 125 | 77.4 / 79.6 | 26 / 85 | 27.2 / 27.1 |
| Varied + broadcast replay | 89 / 119 | 79.5 / 81.2 | 27 / 76 | 29.7 / 31.2 |
| Varied + CalTennis replay | 89 / 126 | 77.1 / 81.0 | 31 / 91 | 31.5 / 30.2 |

Turning off the mass feature at inference gave 80.7 / 30.0 F1 on the broadcast replay arm and 76.5 / 30.8 on CalTennis. Raw mass has no consistent benefit. No new hit model wins overall.

For editing, keep Combined hits and the exact quiet, motion and two-path guards fixed. Compare only the activity probabilities. Entries give percent of downtime removed on active clips followed by live seconds lost. Historical regression footage lacks stall masks and component scores. Some of its boundaries were inferred.

| Activity source | Tripod | Elevated | Historical |
|---|---:|---:|---:|
| Prior staged joint-real | 14.54 (0) | 17.42 (0) | 21.38 (0) |
| Joint original | 23.04 (0) | 16.44 (0) | 28.59 (0) |
| Joint original, score off | **23.30 (0)** | **18.42 (0)** | **28.59 (0)** |
| Varied | 15.52 (0) | 21.21 (1.26) | 28.78 (0) |
| Varied + broadcast replay | 15.52 (0) | 21.22 (0.75) | 26.61 (0) |
| Varied + CalTennis replay | 13.92 (0) | 20.60 (0.75) | 26.81 (0) |

The two individual original-shot runs with scores enabled removed 18.35 / 23.39% on the tripod, 17.28 / 13.23% elevated and 26.22 / 28.29% historical, each with zero reviewed live loss. The score-off ensemble was an exploratory follow-up. Label-free application reproduced both camera results and suggested no cuts for P1 or V3. Keep it experimental until tested on new dates.

## Court coverage

Count emitted contacts in 1,800 sessions per arm, excluding openers and delayed returns from the groundstroke and volley totals. Classify by incoming bounces, independent of the launch distribution. Distances are absolute longitudinal metres from the net.

| Contacts | Behind baseline | Service line to baseline | 3–6.4 m | Within 3 m |
|---|---:|---:|---:|---:|
| Original groundstrokes | 3,854 | 10,233 | 2,100 | 90 |
| Original volleys | 0 | 355 | 1,118 | 1,508 |
| Varied groundstrokes | 3,624 | 8,957 | 2,686 | 767 |
| Varied volleys | 0 | 323 | 1,268 | 1,420 |

Original sessions included 1,700 short first bounces among 20,176 counted non-serve landings. None carried explicit drop intent. With `--activities --varied-shots`, an eligible exchange can launch a soft backspin shot. Accept a drop only when the simulated flight clears the net, lands in bounds within 3 m and would bounce again within 6.4 m if uninterrupted. There were 1,798 marked drops among 26,383 hits. Allow some pickups down to 22 cm, producing 1,357 ground contacts by the racket below 55 cm. Reject intercepts that require more than 2.5 m plus 7 m/s since the same side last hit. Violations fell from 102 of 18,773 to zero of 18,694. These are design choices for diversity, without a fitted human speed distribution, footwork, tactical decisions or a specialized volley stroke model.

On 180 unseen varied sessions (seed 604), the original joint model matched 160 of 191 drop hits, 126 of 164 immediate replies and 174 of 239 near-net hits. Training on varied shots matched 164, 127 and 173 respectively. Overall hit F1 rose from 77.09% to 78.11%. The events-only control reached 78.45%. A handful of extra matches is weak evidence. There are no real shot-type labels here.

## What WASB replay measures

* For four TrackNet training clips from games 1 and 2, rerun stride-one WASB and match selected blobs to visible labeled centers. Among 838 frames, 837 had an observation and one was off by at least 20 px. Median and 90th percentile error were 1.83 and 3.34 px. All measured masses were at least 4.
* For the February train2 stereo pair, recover the lag from cross-view ray agreement. Fit local 3D quadratics using surrounding pairs within 150 ms, omitting the target exposure. Require at least seven points spanning 180 ms, support on both sides, low residual and plausible motion. Project to the primary camera and compare its greedy WASB selection. Across 57 runs, 702 exposures had stereo support, 660 had a selection and seven differed by at least 20 px. Median proxy error was 8.18 px for 15 low-mass observations below 4 and 1.92 px for the other 645. The stereo estimates depend on the same tracker, association and calibration. They preferentially cover trackable flights. Missing selections here cannot establish a global miss rate.
* Bootstrap contiguous blocks up to 600 ms, preserving time, missing selections, signed offsets as image fractions and the paired raw component mass. These are additive stress tests on top of existing simulation jitter and occupancy masks. Replay can double-count errors, including during synthetic downtime. Mass is an uncalibrated heatmap statistic. The current sampler does not condition on speed, blur, apparent size, motion direction or background.
* On elevated footage, v5b found 6 of 43 hits with sparse strong observations versus 20 of 63 with at least three mass-4 observations on each side within 250 ms. Yet 72 of 80 missed hits had three raw observations on each side within 500 ms. The tracker can be confidently following clutter. This cannot apportion blame between WASB, path selection, camera geometry and event timing.

Next compare candidate recall, chosen-track recall and timestamp recall on the same withheld stereo frames across additional training cameras. If the true region has a candidate, rank short alternative paths using motion and a persistent-clutter penalty. If the true region has no candidate, prioritize detector training with stereo-supported small-ball crops and hard negatives. Preserve an unknown label when stereo has insufficient evidence. Test confidence calibration separately across cameras. Reserve pose as an optional cue for remaining ambiguous sequences.

## Reproduction

Use the [activity environment and private inputs](activity.md#reproduction-on-sc4), a fresh run directory, the original train.jsonl and the February stereo pair. Keep all derived samples and checkpoints private. The runs here used sc4 in the activity-v6 directory. Aggregate results are in final-joint.json there.

~~~bash
$bin generate-rallies mix.jsonl --activities --varied-shots --seed 601 --rallies 1800
$bin generate-rallies mix-check.jsonl --activities --varied-shots --seed 604 --rallies 180
for x in train mix mix-check; do $py "$b/shot_coverage.py" "$x.jsonl"; done
$py "$b/wasb_replay.py" ~/Projects/snufspin-tracker-benchmark/training broadcast err.json --capture
$py "$b/stereo_replay.py" stereo cal-err.json
j=$b/joint_frames.py
$py "$j" prepare train.jsonl base.pt
$py "$j" prepare mix.jsonl mix.pt
$py "$j" prepare mix.jsonl noise.pt --profile err.json
$py "$j" prepare mix.jsonl cal.pt --profile cal-err.json
for i in 801 802; do
    for x in base mix noise cal; do
        $py "$j" train "$x.pt" "$x-$i.pt" --seed "$i"
    done
    $py "$j" train base.pt "events-$i.pt" --seed "$i" --events-only
    $py "$b/joint_eval.py" "seed-$i.json" --seeds "$i" --arms base
done
$py "$b/joint_eval.py" final-joint.json
$py "$b/joint_check.py" mix-check.jsonl
d=../tripod/batch
$py "$b/activity_apply.py" "$d/reference" "$d/link" "$d/guarded.jsonl" trial-t.jsonl base-801.pt base-802.pt --joint
~~~

Use the two supervised base checkpoints for the new guarded proposal. The events-only control has an untrained activity head. The original two SHA-256 hashes are `25647e96f46ed1eaf2672e55a65830c5b90fdf669b3385921f9c916f28eff27d` and `c174d014e91042f1d814332cec6bb24cba867202b7c58fdbdb7f43ed868d6011`.

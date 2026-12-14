# Independent rally and downtime validation

This branch freezes the offline Combined detector from ab64878. Use the multi-frame WASB path in track_paths.py and the service-line acceptance gate in auto_paint.py. Both taggers see the same camera and path. Hit selection uses no physics. The optional downstream analytics command runs Stage2 with adaptive bounce gaps. No reconstructed point feeds back into detection. No source video is trimmed.

## Review protocol

Label the main court without looking at predictions. Set the state on frame zero, then at each transition. Live includes the start of the service action or deliberate feed, active returns and the visible end of the point. Preserve casual play after an intentional second bounce. Walking, ball collection, idle bouncing and rolling after play are downtime. Use Unsure for genuinely ambiguous stretches, then resume with a known state. Keep the start and end of the desired footage independent of contact marks. Label actual in-play hits, bounces and net contacts, including multiple bounces. Use notes for extra balls, drills or obstructions. Approximate contacts remain in the export and are masked within ±100 ms for hit scoring.

The five 180 s validation windows use March 18 (V1–V3) and October 16 (V4–V5). The March 18 date also supplied a prior downtime-only clip. Its window is excluded here. Sampling used coverage, sparse player counts and preview checks, with no hit labels. October 16 is an elevated behind-baseline fisheye view. WASB uses the original image, followed by path and court image rectification. Play types need reviewer confirmation. T1–T3 total 621 s on September 18, from separate front-facing baseline files well before the earlier sideline experiment. Keep test labels sealed until the method is fixed. This is a small date-separated sample with only one test date.

## Policy and existing regression

Protect ±2.5 s around each hit. Preserve ±1.5 s around uncertain proposals with a peak at least 0.4 or v3 support, and ±1.25 s around short moving sequences of three observations. Never remove unprotected runs under 2.5 s. Abstain with fewer than eight samples or no candidates and no calls. This protects ordinary short gaps and does not guarantee survival of arbitrary detector outages. Uncertainty from human labels is used only for evaluation. Keep and remove lists are half-open intervals on the original clock.

| Old five clips | Live retained | Downtime removed | Downtime removed on active clips | Live seconds lost |
|---|---:|---:|---:|---:|
| Hits with padding only | 97.16% | 86.92% | 67.53% | 6.49 |
| Guarded reference | 99.74% | 56.31% | 18.14% | 0.60 |

[Regression details](retention-regression.json). The guarded proposal removed 141.48 of 251.24 marked dead seconds, including 123.11 s from a single downtime-only clip. No marked hit was cut, including all 26 opening and closing contacts across 13 live intervals. Of the 23 missed detections, three opened play, five closed it and 15 were internal. One interval lost time at its edge. These old labels could include auto-starts inferred from hits. Never use this result as an independent product estimate. No thresholds were fitted to these clips.

## Reproduction on sc4

The run directory is ../validation alongside the experiment checkout. Use a new directory for another run. The split plan and camera checks live in fresh_batch.py. Pin the same local dataset revision listed in caltennis-split.jsonl. Each split is scored only after all its clips are finished and exported. The test preparation step creates review proxies only.

~~~bash
b=benchmarks/trajectory/rally-tagger
py=$HOME/Projects/snufspin-players.DrYe14/.venv/bin/python
export PYTHONPATH=$PWD:$PWD/$b:$HOME/Projects/snufspin-tracker-benchmark/deps
export OPENBLAS_NUM_THREADS=1
root=../validation-repeat
mkdir "$root"
CUDA_VISIBLE_DEVICES=1 "$py" "$b/fresh_batch.py" track "$root" v1 v2 v3 v4 v5
"$py" "$b/fresh_batch.py" prepare "$root" t1 t2 t3
"$py" "$b/offline_reference.py" "$root" validation "$root/reference" \
  --gpu 1 --binary ../adaptive/target/release/snufspin-shot \
  --v3 "$HOME/Projects/snufspin-pose-tagger.ygGsi3/models/ball" --v5 ../abcd/v5b-real \
  --analytics "$HOME/Projects/snufspin-real-physics.5AU8Lg/stage2-fresh-160x4-731-spin-calibrated"
"$py" "$b/annotate.py" --blind "$root/validation" --output "$root/labels" --port 8777 --open
"$py" "$b/retention.py" score "$root/reference/proposed.jsonl" "$root/labels/marks.jsonl"
~~~

The validation proposal SHA-256 before annotation is f76896fd0a1673ed63959b2de99ad976414c6fc882f083f355434f4c7feae41a. The reference directory retains the checkpoint and file checksums. Report the split, active-clip subset and each clip. Check for whole-rally loss and internal cuts before comparing fractions. Targets are ≥99.5% live-time retention, no lost or split rally and ≥99% endpoint retention. Keep the proposal offline pending independent review.

## Scored validation snapshot

The reviewer confirmed completion in chat. V4 and V5 had finished flags in the application. The audit used the saved revision 443 without modifying it or exporting it as a completed review. All five video hashes, clocks and the pre-review prediction checksums matched. The separate review policy on sc4 gives the following interpretation.

- V1 and V2 were explicitly marked as no play in notes. Count their entire durations as downtime.
- V3 was described as continuous two-ball activity with no per-ball contacts or boundaries. Exclude it from event and duration denominators. Report seconds removed separately. Combined called 24 hits there, with unknown accuracy.
- V4 and V5 provide 106 hits, 97 bounces, 10 net contacts and 15 labeled live intervals from a single camera on one date. Count the first 30.24 seconds of V5 as explicitly marked downtime. Exclude the two annotated glitches. They are half-open masks. An outage within a live interval creates no new rally or endpoints. The source, extracted clip and review proxy all show repeated frames. The original was already nearly stationary before the first annotated glitch.
- Score 194.31 live and 506.22 dead seconds. Exclude 199.50 seconds. Active clips contain 146.21 seconds of known downtime. This is a partial validation set. No results here describe the sealed test split.

### Hits and tracking

All models, timing, thresholds and calibration stayed fixed. Matches are one-to-one. Each table entry counts detections on reviewed time only. Variants after the first row were assessed after seeing validation results.

| WASB input and path | Calls | Matched ±50 ms | Matched ±100 ms | Precision ±100 ms | Recall ±100 ms | V4 / V5 matches ±100 ms |
|---|---:|---:|---:|---:|---:|---:|
| Frozen Combined | 67 | 26 | 33 | 49.3% | 31.1% | 10 / 23 |
| Remove recurrent clutter | 31 | 17 | 25 | 80.6% | 23.6% | 5 / 20 |
| Filter then link tracklets | 33 | 19 | 28 | 84.8% | 26.4% | 8 / 20 |
| Spacing 2, original association | 48 | 24 | 27 | 56.3% | 25.5% | 3 / 24 |
| Spacing 2, filter | 40 | 20 | 23 | 57.5% | 21.7% | 5 / 18 |
| Spacing 2, filter and link | 40 | 23 | 26 | 65.0% | 24.5% | 7 / 19 |

Combined reached 38.8% precision and 24.5% recall at ±50 ms. On the original path v3 matched 36 of 100 calls and v5b-real matched 26 of 47 calls at ±100 ms. The v5b-real bounce head matched 23 of 59 calls (19 at ±50 ms), the net head matched zero of 14. Spacing 2 kept every output frame while using alternate input frames within each WASB window. It lifted bounce matches to 32 of 81 calls (25 at ±50 ms). The extra calls matter.

V4 had 4,166 of 8,622 distinct candidate points in a single 10-pixel horizontal band. Linking reduced its path from 4,856 samples to 1,212. At 44 of 63 V4 hits the linked path provided fewer than three samples on at least one side within half a second. Both recurrent false detections and lost evidence are plausible. There are no human ball coordinates to establish which observations were correct. Adding only new linked hits outside the existing 280 ms suppression windows yielded 35 matches in 71 calls. Adding the spaced original path instead yielded 38 in 83. Keep Combined as the reference.

### Non-destructive cut proposals

| Method | Live kept | Dead removed | Dead removed on active clips | Labeled hits cut | Rallies lost / split |
|---|---:|---:|---:|---:|---:|
| Padding alone | 67.98% | 95.23% | 83.49% | 34 | 4 / 1 |
| Pre-review guarded reference | 99.18% | 68.26% | 19.39% | 0 | 0 / 1 |
| Reference with stall veto | 100% | 58.87% | 2.35% | 0 | 0 / 0 |
| Both paths with quiet interval margins and stall veto | 100% | 58.96% | 10.15% | 0 | 0 / 0 |

The frozen detector missed 12 opening hits, 11 closing hits and 50 interior hits. Padding and movement guards preserved all 30 endpoints. One cut still removed 1.596 seconds of reviewed live video before an outage. The stall veto checks half-second windows for repeated thumbnails and cancels entire intersecting cuts. It also retained 22.61 seconds of additional downtime on V2 and 24.91 seconds at the start of V5.

The two-path policy protects credible events from either path, uses linked motion when available, and keeps an additional 2.5 seconds at each edge of a quiet run before requiring 2.5 seconds of removable footage. It removed 14.83 seconds of downtime from V4 and V5, preserved all unscored time including V3, and kept every marked live interval intact. Using linked tracking alone with the stall veto lost one hit. On the historical five clips without stall masks, two-path margins increased live retention from 99.74% to 100% and reduced downtime removal on active clips from 18.14% to 13.18%. Linked hits alone fell from 104 to 97 matches out of 127 labels. No historical threshold search was performed. Retain these policies as offline experiments. Neither active clip is independent evidence for variants developed after scoring.

### Repeat the audit on sc4

Use the existing run directory, keep all private data outside Git, and choose unused destinations for new outputs. The independent annotation state and the explicit policy are separate inputs. The policy records an initial state for each unfinished clip and half-open excluded frame pairs within live intervals. Reproduce the reference audit with the first command. The remaining commands assume the trial directories exist.

~~~bash
root=../validation
"$py" "$b/review_audit.py" "$root" "$root/review-443.json" "$root/notes-443.json" "$root/reference" "$root/audit-final"
"$py" "$b/video_integrity.py" "$root" "$root/reference/tracks.jsonl" "$root/reference/proposed.jsonl" "$root/audit-final/guarded.jsonl"
"$py" "$b/quiet_intervals.py" "$root/reference" "$root/1-link" "$root/audit-final/guarded.jsonl" "$root/audit-final/quiet-core.jsonl"
"$py" "$b/trial_report.py" "$root" "$root/audit-final/guarded.jsonl"
"$py" "$b/tracklet_regression.py" "$root/regression" 2
~~~

For a new tracking replay, run fresh_batch.py spacing2 on V1–V5 using lowercase IDs, then tracklet_trial.py with the root, spacing (1 or 2), mode (baseline, filter, link) and output tracks.jsonl in a directory named like 1-link. The 1-baseline mode verifies exact equality to frozen samples. For each remaining arm use detect_contacts.py with the same binary and weights into combined, retention.py predict on combined/detected, then review_audit.py with that arm as reference and its audit subdirectory as destination. The stall veto receives only video frames and timestamps. No labels feed the prediction pipeline.

See [tripod validation and lens order](tripod.md) for the new primary split and the separate elevated camera stress test.

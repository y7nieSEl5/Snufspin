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

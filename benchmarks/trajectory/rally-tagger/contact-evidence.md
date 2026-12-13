# Hit detection from two frozen taggers

Use **detect_contacts.py** for the offline experiment. It reads a multi-frame ball track, invokes v3 and v5b-real and exports hits. Add **--physics** to check ambiguous candidates against continuous flight. Neither path modifies the input detections or removes video. An absent hit is insufficient evidence of downtime.

## Results

Five reused behind-baseline clips have 127 reviewed hits and 113 eligible intervals. March 22 uses automatic camera alignment, the three historical clips use supplied calibrations. All four methods use the same B tracks from [feedback](feedback.md). One-to-one matching maximizes matches then minimizes timing error. A separated interval needs consecutive predictions within 100 ms of both hits and a shot window for the first. Windows differ by exporter. Downtime counts are calls in marked downtime, including calls immediately before a boundary.

| Method | Calls | Matches ±50 ms | Matches ±100 ms | Precision / recall ±100 ms | Separated | Downtime calls |
|---|---:|---:|---:|---:|---:|---:|
| v3 | 157 | 90 | 101 | 64.3% / 79.5% | 75 | 22 |
| v5b-real | 119 | 84 | 95 | 79.8% / 74.8% | 65 | 2 |
| Combined | 132 | 90 | 104 | 78.8% / 81.9% | 78 | 5 |
| Combined with physics | 130 | 90 | 104 | 80.0% / 81.9% | 78 | 5 |

The checked detector gained nine hits over v5b-real without losing any at 100 ms. Versus v3 it gained six and lost three. March 22 contributed 59 matches from 62 calls for 64 hits. The three older clips contributed 45 matches from 68 calls for 63 hits. March 9 remains difficult at 14/26 hits recovered. The main gain is from combining timing evidence. The two extra false positives removed by physics are weak evidence for generalization. At 50 ms the best match count ties v3. An auxiliary 400 ms gap replay yielded 40 correctly timed two-arc reconstructions on 99 single-bounce intervals. This measures fit availability and timing only.

[Full metrics](contact-results.json) include threshold sensitivity, per-clip counts and the training/validation batch. These recordings informed exploratory choices, including the agreement rule. Treat them as regression benchmarks. There is no untouched positive validation recording. The empty validation clip produced zero final hits. No live-retention claim is possible without a trimming policy.

## Design

The [audit](contact-audit.json) found 107 hits within 100 ms of some proposal from the two original detectors, and 116 when including frame peaks down to 0.10. A small regularized model tested motion, frame scores, local context and 3D evidence on 60 training hits. It selected thresholds by holding out each training date in turn. The v5b-real backbone itself saw both training dates. The [initial models](contact-initial.json) with additional motion or physics cues made 13 or 18 calls on the empty validation clip. The rule below avoids depending on the fitted classifier.

1. Find frame peaks with 180 ms suppression. At a peak within 140 ms of a v3 hit use a 0.45 threshold and midpoint timing. Otherwise require 0.55 with a v3 hit within three seconds or 0.75 without one. Keep an audit trail of peaks down to 0.10.
2. Optionally check peaks below 0.65. Fit the frozen reconstructor to the surrounding half second on each side, once jointly and twice independently. Leave out the central 15 ms on either side. Compare mean reprojection residuals clipped at 30 px on identical observations. Require at least four shared samples per side and 60% shared coverage. Reject only if the joint error is below 3 px and splitting saves less than 1 px. Failed or unsupported fits abstain. This is a heuristic. The joint solver allows a bounce or spline fallback and does not model arbitrary multi-bounce flight.
3. Suppress duplicates within 280 ms, giving agreement a 0.10 ranking bonus. Save continuous timestamps and raw peak scores. No bounce-count restriction applies to hit selection. Export up to three seconds of unfiltered B samples per hit until the next hit for auxiliary reconstruction. This cap never cuts video.

## Replay on sc4

Run from the experiment checkout. The example uses the regular release binary and existing frozen artifacts. A fresh destination is required. Omit the final flag for the faster combined detector. Input JSONL rows contain id, camera, frame_times_s and time-ordered samples with time_s and pixel. Use track_paths.py for the cached WASB candidates as described in weak-paths.md. Apply the camera choice before tagging.

~~~bash
b=benchmarks/trajectory/rally-tagger
py=$HOME/Projects/snufspin-players.DrYe14/.venv/bin/python
export PYTHONPATH=$PWD:$PWD/$b:$HOME/Projects/snufspin-tracker-benchmark/deps
export OPENBLAS_NUM_THREADS=1
"$py" "$b/detect_contacts.py" ../feedback/B.jsonl ../contact-run \
  --binary ../adaptive/target/release/snufspin-shot --gpu 1 \
  --v3 "$HOME/Projects/snufspin-pose-tagger.ygGsi3/models/ball" \
  --v5 ../abcd/v5b-real \
  --physics "$HOME/Projects/snufspin-real-physics.5AU8Lg/stage2-fresh-160x4-731-spin-calibrated"
~~~

Outputs live under detected/ in events.jsonl, shots.jsonl and proposals.jsonl. The regular and diagnostic 400 ms binaries produced byte-identical final event files in this run. Both use the original Stage2 weights. The comparison used 210 eligible windows, of which 97 had sufficient shared support with regular physics and 91 with the diagnostic setting.

To reproduce the exploratory tables from the saved run, use the same environment. contact_prepare.py builds development tracks from the prior weak-candidate caches plus train3 and val1 in the development directory. contact_physics.py writes window hypotheses and evidence. contact_features.py adds ray trends for contact_detector.py. contact_report.py scores the final rule directly.

~~~bash
"$py" "$b/contact_audit.py"
"$py" "$b/contact_detector.py" ../contacts
"$py" "$b/contact_report.py" ../contacts
"$py" -m unittest discover -s "$b"
~~~

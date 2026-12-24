# Per-detection depth and confidence pilot

The original model, depth audit, joint continuation, and depth-scale probes used the fusion-enabled Burn 0.22.1 build, the earlier spline ridge, and AdamW without gradient clipping. Commit `c573387` preserves that configuration. The current verifier and training configuration are in the [crate README](../../rust/shot-model/README.md#per-detection-depth-and-confidence).

On an A100, Burn 0.22.1 with fusion disabled reproduced the loss and gradients across three evaluations with 90 eligible and 38 masked views. The masked rows and padding had zero curve gradient. The largest finite-difference discrepancies were 0.000209 for depth and 0.000090 for confidence. The 0.22.1 build with fusion enabled failed on the first repeated batched evaluation. The 1.5 s quadratic path recovered across a 1.18 s gap within 0.000014 m, including after translating the candidates. A 10-update smoke run completed and reproduced its inference output after checkpoint reload. The largest pre-clipping parameter gradient norm was 3.47 during joint training.

The crate now pins Burn 0.23.0-pre.3 with fusion enabled. The exact same CUDA verifier passed in two fresh processes with identical output. Maximum batched finite-difference discrepancies were 0.000203 for depth and 0.000093 for confidence. A new 10-update smoke run reproduced predictions after checkpoint reload. An existing 0.22.1 checkpoint loaded for inference, and the saved warmup weights and AdamW state supported five joint updates. [Burn 0.23.0-pre.3 release notes](https://github.com/tracel-ai/burn/releases/tag/v0.23.0-pre.3)

The ray spline improved increasing-X direction accuracy on synthetic AD test views from 58/132 to 123/132. The existing joint drag checkpoint had lower median position and speed error. The ray spline resolved one of the three Mar 9 stereo flights.

## Smoother on true 3D

The SciPy sweep used 101 AD validation flights, including 22 lobs. A jerk weight of 1e-7 kept clean and gap path RMSE p95 at 0.012 m overall and 0.022 m for lobs. With four contiguous 3D outliers and uniform confidence, it reduced aggregate p95 from 0.258 m at zero jerk weight to 0.160 m. Supplying the known outlier mask returned p95 to 0.012 m. On 12 reference cases across groundstrokes, lobs and serves, the Rust CUDA fit agreed with SciPy within 0.000010 m. The largest finite-difference gradient discrepancy was 0.00154.

The fitter normalizes weights within each flight so a change in their common scale leaves the fit unchanged. The first pilot coupled the common confidence scale to the smoothing strength and assigned nearly every detection about 0.03 confidence. The final pilot used a QR solve and kept confidence gradients tied to the detection labels. Curve training continued to use predicted confidence as the fitting weights.

## AD test

The selected checkpoint ran 48 warmup epochs and 144 curve epochs for 960 updates on sc4. Among the 64- and 192-epoch pilots, the longer run had lower validation path error. The gate uses confidence ≥0.50, at least six reliable detections over ≥0.12 s and at most 0.20 s between reliable detections. On the validation condition with gaps and replacements, 0.20 s resolved 174/303 views versus 144/303 at 0.15 s with the same confidence threshold. Supported path p90 was 6.63 m and 6.61 m respectively. These settings govern whether the estimates have enough temporal support to report a path. The errors below show the accuracy of those estimates.

The matched table scores 303 views per condition over the same observed interval and frame timestamps, before applying the gate. Clean views can still contain visibility gaps. Each error pair is median path RMSE in meters and median absolute average-speed error in km/h.

| AD test input | Ray spline | Joint drag | Ray spline resolved |
| --- | ---: | ---: | ---: |
| Clean | 5.05 / 27.01 | 4.13 / 9.19 | 249/303 |
| Gaps | 4.94 / 27.01 | 4.07 / 9.04 | 205/303 |
| Replacement tracks | 5.06 / 26.99 | 4.22 / 10.11 | 180/303 |

Clean per-detection absolute depth error was 3.94 m median and 9.22 m p90. Inside missing runs in the gap condition, median path RMSE was 4.39 m for the ray spline and 3.56 m for joint drag. On the clean set, the ray spline had lower aggregate path p90 at 6.68 m versus 8.79 m. Its decreasing-X direction accuracy was 133/171 versus 143/171 for joint drag.

On the 301 views with an actual replacement track, predicted confidence and the known corruption mask gave 5.07 m and 5.05 m median path RMSE on the same candidate depths and scoring frames. At the confidence threshold, 77.3% of clean tokens and 15.3% of replaced tokens in the wrong-track condition passed. The oracle comparison and clean depth errors point to inaccurate depth as the main current limiter.

## Depth mean and depth change on AD validation

The frozen 960-update checkpoint supplied one set of depth predictions and confidence weights for 303 clean camera views of 101 validation flights. Each substitution used the same estimated rays, confidence weights, spline settings and AD frame timestamps over the first-to-last observed interval. The gate was bypassed for all four cases. For each view, the mean was taken over its detection timestamps. True ray depth is the projection of the vector from the estimated camera center to the AD ball position onto the estimated unit ray. Every substituted depth stayed positive.

| Depth supplied to the spline | Path RMSE p50 / p90 (m) | Signed speed error p10 / p50 / p90 (km/h) | Absolute speed error p50 (km/h) |
| --- | ---: | ---: | ---: |
| Predicted depth | 5.23 / 6.74 | −56.96 / −28.97 / −8.30 | 28.97 |
| True mean, predicted changes | 3.88 / 4.99 | −54.39 / −26.40 / −5.44 | 26.40 |
| Predicted mean, true changes | 3.05 / 5.62 | −3.71 / −1.14 / +1.68 | 1.40 |
| True depth at every detection | 0.044 / 0.126 | −0.274 / −0.040 / +0.076 | 0.071 |

Signed speed error is predicted minus reference. The original estimates were slow on 298/303 views. Their median magnitude of first-to-last depth change was 0.14 m against 13.12 m in AD. The predicted change had the correct sign on 180/183 approaching views and 36/120 receding views. Recovering the within-flight depth change is the priority for speed. Recovering the absolute depth offset still matters for placing the trajectory in court coordinates. Supplying the true changes alone leaves 3.05 m median path error, and supplying true depth at each detection reduces that to about 4 cm.

```sh
bin=rust/shot-model/target/release/snufspin-shot
run=runs/supervised-confidence-192
"$bin" audit-ray-depth data/shots.jsonl "$run" "$run/validation-depth-audit.json"
```

The JSON stores the predicted and true ray depths, confidence, detection and score timestamps, and paired errors for every view. The unmodified path and absolute-speed quantiles reproduced the saved clean validation report within 1e-5. The checkpoint file hashes matched before and after the audit.

## Matched joint continuation with centered depth

The 48-epoch warmup checkpoint carried weights. Replaying the original 240 updates recovered the AdamW moments and matched all 71 saved parameter tensors exactly. Both continuations then loaded that same weights file and AdamW record in fresh processes on the same A100. The first training-mode predictions and all 720 batch fingerprints matched. The joint continuations used the same explicit per-update dropout seeds. Dropout remained 0.1, jerk weight remained 1e-7, and augmentation and all existing losses were retained.

The treatment adds centered depth error inside Huber at weight 1.0 during joint training. Both means use the same clean detections. Each view with at least two clean detections contributes equally, using the fixed 5 m scale.

Each validation entry gives median absolute endpoint depth change in m, path RMSE in m, and absolute speed error in km/h. The true depth-change magnitude was 13.12 m. Path and speed use the same frame timestamps in the observed interval for all 303 clean validation views.

| Joint update | Current objective | With centered depth |
| ---: | ---: | ---: |
| 0 | 6.95 / 4.13 / 8.90 | 6.95 / 4.13 / 8.90 |
| 1 | 6.82 / 3.37 / 8.18 | 7.04 / 3.69 / 7.98 |
| 2 | 7.00 / 3.10 / 8.13 | 6.27 / 3.26 / 8.26 |
| 5 | 3.29 / 3.83 / 9.10 | 3.10 / 4.10 / 9.27 |
| 10 | 0.73 / 4.92 / 20.99 | 2.42 / 4.78 / 17.43 |
| 25 | 0.12 / 5.59 / 30.20 | 0.09 / 5.78 / 30.75 |
| 100 | 0.04 / 5.53 / 30.15 | 0.05 / 5.55 / 30.16 |
| 480 | 0.03 / 5.39 / 29.70 | 0.10 / 5.25 / 29.13 |
| 720 | 0.04 / 5.37 / 29.59 | 0.30 / 5.17 / 28.67 |

Both arms had nearly flat predicted depth by update 25. The same pattern appeared in 1,383 clean training views, where the final predicted changes were 0.04 m and 0.26 m respectively, against 14.38 m in AD. At the final validation update, the centered-depth arm improved the approaching/receding radial sign counts from 177/183 and 29/120 to 181/183 and 62/120. Court-X direction counts changed from 162/183 and 91/120 to 178/183 and 89/120 for increasing and decreasing X. Both final checkpoints were about 29 km/h too slow at the median. The warmup had lower final-comparison path and speed errors than either continuation.

On sc4, the raw time series and final checkpoints are under `runs/depth-motion-isolated-192/`. Fresh-process evaluations reproduced the final validation metrics exactly. Eight Rust tests passed, including a gradient check for the clean mask, the eligibility rule and equal view weights.

```sh
bin=rust/shot-model/target/release/snufspin-shot
data=data/shots.jsonl
warm=runs/verified-depth-warmup
out=runs/depth-motion-comparison
"$bin" train "$data" "$warm" --flight ray-spline --epochs 48 --depth-warmup-epochs 48 \
  --verify-warmup-from runs/warmup-audit.RIVRdR/warm48
mkdir -p "$out"
"$bin" continue-depth-motion "$data" "$warm" "$out/current" --warmup-epochs 48 --epochs 192
"$bin" continue-depth-motion "$data" "$warm" "$out/depth-motion" --warmup-epochs 48 --epochs 192 \
  --depth-motion-loss --match-first-batch "$out/current/first-batch.json"
cmp "$out/current/batch-fingerprints.json" "$out/depth-motion/batch-fingerprints.json"
```

## Flight-loss depth scaling at joint updates 2–5

Each probe replayed only the updates preceding the selected batch from the verified warmup and AdamW state. The retained probes matched the archived batch fingerprints, first training-mode predictions, and all available loss and metric checkpoints through the probed update. Both arms scored 375 labeled training views, including 108 with a replacement track and 185 with removed detections.

For each view, the probe scales predicted depth around its arithmetic mean over retained detections and refits the existing spline at 90%, 100%, and 110%. All variants keep the estimated rays, actual timestamps, and predicted confidence fixed. The reported terms are the per-view losses used in training, including the 0.1 displacement multiplier. Direction groups are fixed from the 100% prediction. Court-X uses the sign of the fitted and true endpoint displacements on the scored interval. Radial direction uses first and last known-clean detections.

These scales give the lowest mean loss in each group over updates 2–5.

| Objective | Direction group | Views | Position | Displacement | Speed | Sum of flight terms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Current | Court-X correct | 340 | 100% | 110% | 110% | 110% |
| Current | Court-X wrong | 35 | 90% | 90% | 110% | 100% |
| Current | Radial correct | 326 | 100% | 110% | 110% | 110% |
| Current | Radial wrong | 49 | 90% | 90% | 110% | 110% |
| Centered depth | Court-X correct | 341 | 110% | 110% | 110% | 110% |
| Centered depth | Court-X wrong | 34 | 90% | 90% | 110% | 110% |
| Centered depth | Radial correct | 318 | 110% | 110% | 110% | 110% |
| Centered depth | Radial wrong | 57 | 90% | 90% | 110% | 110% |

In the current arm's wrong court-X group, shrinking reduced mean position loss by 2.71% and displacement loss by 1.79%, while increasing speed loss by 9.75%. Expanding reduced speed loss by 4.91%. In the correct group, expanding reduced displacement loss by 7.03% and speed loss by 2.40%. The result is a directional split in the geometry terms. The sum of flight terms favored 100% or 110% in every pooled group. This probe tests the local preference at fixed mean depth and confidence.

In the current arm, the wrong court-X views favored 90% for position and displacement and 110% for speed at each of the four updates. Among the correct court-X views, displacement favored 110% each time. Speed favored 110% at updates 2–3 and 90% at updates 4–5. The pooled speed preference reflects the larger changes on the first two batches.

The raw per-view scores, archived-trace checks and grouped summary are on sc4 under `runs/depth-scale-isolated-2-5/`. Run `continue-depth-motion` with the original warmup arguments, `--epochs 49`, and `--probe-depth-scale-at UPDATE` for each update. The command stops before applying that update and writes the three per-view scores. Use `--depth-motion-loss` to replay the centered-depth arm. Nine Rust tests passed.

## Mar 9 stereo development flights

The ray spline returned insufficient reliable detections for shot 02 and an unsupported gap for shot 03. On shot 04, all methods used the same seven stereo timestamps.

| Shot 04 method | Path RMSE (m) | Absolute speed error (km/h) |
| --- | ---: | ---: |
| Ray spline | 4.86 | 12.05 |
| Joint drag | 1.98 | 4.59 |
| Direct gravity | 2.39 | 3.38 |
| Direct drag | 2.67 | 15.63 |

The three stereo shots are a development check. AD provides the training, validation and test labels for depth, confidence, stroke and spin.

## Reproduction

The checked checkpoint and JSON reports are on sc4 under `~/Projects/snufspin-ray-spline.qv10HB/runs/supervised-confidence-192/`. The reference fixtures and penalty sweep are in the same experiment's `runs/` directory. The matched joint-drag checkpoint is `~/Projects/snufspin-burn/runs/ad-pilot-start-displacement-64e/drag-joint/`.

Follow the [crate commands](../../rust/shot-model/README.md#per-detection-depth-and-confidence) with `--epochs 192 --depth-warmup-epochs 48`. The AD test used `--split test` and `--baseline` for each of the three corruption conditions. Fresh-process checkpoint reloads reproduced the saved predictions byte for byte. Six Rust tests passed on sc4 and 31 Python tests passed locally.

## Paired camera augmentation and geometry inputs

Two 64-epoch runs used Burn 0.23.0-pre.3, seed 731 and the current joint objective. Both completed 80 warmup and 240 joint updates. The legacy run used one view per flight and a batch limit of 128. The geometry run used two paired views per flight and a batch limit of 256 to match the update count. This compares the full input and augmentation change together. Both checkpoints reproduced predictions after a fresh-process reload. The previously saved legacy checkpoint also reproduced its earlier inference output byte for byte.

On the first two augmented training epochs, 540 and 541 synthetic flights produced pairs. Of those, 263 and 266 pairs used a camera beyond a sideline. All pairs shared the observed interval and speed target. Nonzero court-X direction was exactly balanced by the coordinate transform. Physical range to the camera decreased/increased on 460/460 metric views in the first epoch and 461/459 in the second. The latter includes a flight whose range moved the same way from both ends.

Each validation condition scores 303 metric views using the same estimated cameras, corruption and timestamps for both arms. Error pairs are median path RMSE in meters and median absolute speed error in km/h over the observed interval, before applying the output gate.

| Validation split | Legacy | Geometry | Resolved views, legacy / geometry |
| --- | ---: | ---: | ---: |
| Behind baseline, clean | 3.82 / 5.15 | 2.09 / 6.28 | 254 / 253 |
| Oblique, clean | 5.79 / 5.66 | 1.81 / 5.30 | 265 / 264 |
| Oblique, gaps and replacement tracks | 5.97 / 7.10 | 2.23 / 5.89 | 224 / 222 |

On Mar 9 stereo, each arm resolved shot 04 over the same seven reference frames. Geometry reduced absolute speed error from 5.50 to 1.14 km/h and increased path RMSE from 1.21 to 1.90 m. Shots 02 and 03 each have a 0.284 s gap in the measured WASB track, above the 0.20 s support limit. Geometry kept 26 detections above the confidence threshold for shot 02, compared with one for legacy. The missing interval still limited coverage.

The checkpoints, training logs, and raw metrics are on sc4 in `~/Projects/snufspin-geometry.15WoSm/runs/geometry-comparison-64/`. The 128-view CUDA spline regression and all 13 Rust tests passed.

```sh
bin=rust/shot-model/target/release/snufspin-shot
"$bin" train data/shots.jsonl runs/legacy --flight ray-spline --ray-inputs legacy \
  --batch-size 128 --epochs 64 --depth-warmup-epochs 16
"$bin" train data/shots.jsonl runs/geometry --flight ray-spline --ray-inputs geometry \
  --batch-size 256 --epochs 64 --depth-warmup-epochs 16
for arm in legacy geometry; do
  "$bin" evaluate "runs/$arm" data/shots.jsonl "runs/$arm/validation-oblique.json" \
    --split validation --oblique
done
```

## Coordinate-wise position loss

This comparison used the existing 542 training shots and seed 731. The three arms started from the same 80-update geometry warmup and its saved AdamW state, then ran 240 joint updates each. First training-mode predictions and all 240 batch fingerprints matched. The fingerprints cover the ordered paired views and dropout seeds.

The position scales were 5.261 m for X, 2.104 m for Y and 2.290 m for Z. On the five batches of the first joint epoch at the frozen warmup, the median position-gradient L2 norm into predicted depths was 0.008385 for scaled Huber and 0.033880 for unweighted meter Huber. Their ratio fixed C's coefficient at 0.24749234 before any joint update.

The table reports medians over the 303 clean validation views in each camera condition, using the common observed interval. Axis and path RMSE are in meters. Speed columns are in km/h, with signed errors defined as predicted minus true.

| Cameras | Arm | X RMSE | Y RMSE | Z RMSE | Path RMSE | Absolute speed error | Signed speed error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Behind baseline | Warmup | 4.34 | 0.75 | 0.25 | 4.46 | 23.90 | −23.83 |
| Behind baseline | A · Scaled Huber | 1.96 | 0.30 | 0.14 | 1.99 | 6.64 | +3.87 |
| Behind baseline | B · Meter Huber × 1 | 1.98 | 0.34 | 0.15 | 2.00 | 6.89 | +3.38 |
| Behind baseline | C · Meter Huber × 0.24749 | 1.94 | 0.31 | 0.14 | 1.97 | 6.80 | +3.75 |
| Oblique | Warmup | 3.10 | 1.68 | 0.20 | 3.60 | 14.58 | −14.27 |
| Oblique | A · Scaled Huber | 1.54 | 0.82 | 0.11 | 1.81 | 5.31 | +3.35 |
| Oblique | B · Meter Huber × 1 | 1.43 | 0.79 | 0.10 | 1.76 | 5.98 | +2.48 |
| Oblique | C · Meter Huber × 0.24749 | 1.50 | 0.85 | 0.11 | 1.72 | 5.28 | +2.71 |

B improved median X error on oblique views by 0.10 m and increased median speed error by 0.66 km/h. C had the lowest median oblique path RMSE and similar median speed error to A. Behind the baseline the median path RMSE ranged from 1.97 to 2.00 m, and A had the lowest median and p90 speed errors. Oblique p90 absolute speed errors were 16.88, 15.84 and 15.76 km/h for A, B and C. The gate resolved 254, 253 and 253 behind-baseline views and 264 oblique views in each arm. This is a single-seed comparison on synthetic AD validation.

On the first joint update, the position-gradient L2 norms into predicted depths were 0.01941, 0.07304 and 0.01808 for A, B and C. The corresponding counts of parameter gradient tensors above AdamW's unit clipping threshold were 9, 14 and 9. The counts varied later in training. The trace records all per-update losses and the sampled pre-clip and per-term depth gradient norms.

Checkpoints, calibration, fingerprints and metric traces are on sc4 in `~/Projects/snufspin-position.lAv2uS/runs/current/`. The [crate commands](../../rust/shot-model/README.md#position-loss-comparison) reproduce the comparison.

## Larger AD export and vertical acceleration

The larger export sampled 960 block-aligned one-MiB ranges from pinned AD-Trajectories revision `6a37683d67e812cf50803c13e210a21a7bd024c5` on sc4. Its proxy fetched 640 new ranges and the remaining 320 came from the verified cache. The sampler recovered 5,550 complete trajectories. The exporter preserved the original 780 records and their splits byte for byte, then added 5,539 unique records and split the additions by stroke. The resulting 6,319 records include 4,419 train, 950 validation and 950 test shots. Of those, 3,575 train and 769 shots in each holdout have metric flight supervision. [AD-Trajectories dataset card](https://huggingface.co/datasets/XSpaceCoderX/AD-Trajectories)

Both continuations used meter Huber, the same 280-update geometry warmup and saved AdamW moments, and seed 731. The first joint epoch's 35 training batches fixed the meter-Huber coefficient at 0.26971683. Their first training-mode predictions and all 560 joint batch fingerprints matched. The physical arm adds a Huber penalty on the fitted spline's vertical acceleration minus its gravity-and-drag prediction. It samples two interior times in each of the three knot intervals, normalizes by gravity, and weights the result by 0.05. The prior sends gradients through the depth predictions and shared encoder alongside the labeled stroke and spin objectives.

The clean oblique test had 2,307 metric views and 2,742 stroke-labeled views. Both larger-data arms resolved 2,235 metric tracks under the support gate. Path, depth and speed errors are medians over the common observed interval before the gate. Depth change is the error in the change between the first and last known-clean detections. Spin errors are median absolute errors on spin-labeled views.

| Clean oblique test | Depth error, m | Depth change error, m | Path RMSE, m | Speed error, km/h | Topspin / sidespin error, rad/s | Stroke accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original C | 1.634 | 2.67 | 1.77 | 5.66 | 108.3 / 28.0 | 75.13% |
| Larger C | 1.051 | 2.07 | 1.20 | 3.35 | 79.1 / 28.1 | 82.02% |
| Larger C with acceleration | 1.045 | 1.95 | 1.17 | 3.46 | 72.8 / 28.2 | 81.66% |

Relative to the matched larger C, the acceleration term improved median depth change by 0.12 m and reduced topspin error by 6.4 rad/s on the clean oblique test. Sidespin and stroke scores stayed close. Signed speed error moved from −0.98 to −0.15 km/h while absolute speed error rose from 3.35 to 3.46 km/h. Median vertical acceleration residual RMSE was 3.22 m/s² for larger C and 3.23 m/s² with the prior. The median weighted acceleration loss during training was 0.00667. Its first-batch gradient L2 norm into predicted depths was 0.000109, compared with 0.00125 for position and 0.00357 for speed.

| Test cameras | Original C path / speed | Larger C path / speed | With acceleration path / speed |
| --- | ---: | ---: | ---: |
| Clean behind baseline | 1.90 m / 6.79 km/h | 1.27 m / 3.71 km/h | 1.17 m / 4.22 km/h |
| Oblique with wrong tracks | 1.80 m / 5.67 km/h | 1.36 m / 3.82 km/h | 1.34 m / 3.91 km/h |

The original C ran 80 warmup and 240 joint updates, so its comparison to the larger runs combines more data and more updates. The two larger arms isolate the acceleration term for one seed on synthetic held-out shots.

The export and checkpoints are on sc4 in `~/Projects/snufspin-physical.k31SCi/`. The sample manifest SHA-256 is `67679b6658a12681a0a802e96924aaffaf23821923fc9aa788d0f3af558a7764`. The JSONL SHA-256 is `b12d48efcdbcea4467f173aef09231e26e3f59430729550acb9c37de72484db3`.

```sh
python -m benchmarks.trajectory.sample_ad data/ad-range-960 --chunks 960 --workers 8
python -m benchmarks.trajectory.export_shot_model data/shots.jsonl data/decoder-fixture.json \
  data/ad-range-960/sample.txt --base-export PATH_TO_PILOT_SHOTS
```

Use the [position comparison commands](../../rust/shot-model/README.md#position-loss-comparison) with 8 warmup epochs, 24 total epochs, and the recalibrated meter-Huber coefficient in both continuations. Enable `--acceleration-loss-weight 0.05` on the physical arm.

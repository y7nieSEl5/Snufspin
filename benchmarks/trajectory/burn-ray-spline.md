# Per-detection depth and confidence pilot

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

# AD flight representations and phone-view recovery

The four-control-point cubic spline was the smallest candidate that met the true-3D error targets. It worked as a representation of the supplied 3D path. Recovering its metric control points from a calibrated phone view remained unreliable even with an exact bounce constraint. Six-value drag with the same bounce constraint gave the lowest median speed and velocity errors in both phone views. Its errors were still large compared with the true-3D fits.

The [per-stroke follow-up](ad-tail-and-camera.md) finds that lobs need more controls in the 3D tail and tests all three spline sizes against the same estimated-camera tracks with gaps and coherent wrong detections.

## Shared AD flights

Both stages ran on sc4. The sampler read 112 one-MiB ranges spread across the pinned AD tar through the existing proxy. The independently valid ranges yielded 647 complete shots. The 117 tosses had no in-clip bounce and were excluded. The remaining 530 shots used a deterministic approximately 25/75 split inside each stroke, direction and in/out group. There were 127 development flights and 403 test flights. The test set contained 219 serves, 94 groundstrokes, 36 short shots, 34 volleys, 11 smashes and 9 lobs. This is an archive-range sample with uneven stroke counts. [AD-Trajectories dataset card](https://huggingface.co/datasets/XSpaceCoderX/AD-Trajectories)

Each interval starts on the first positive AD timestamp to omit the launch integration step at zero. The end is the first downward crossing of 3.3 cm in a short search window around the first marked bounce. Interpolating this crossing excludes the simulator’s contact and bounce response. Every model is scored at the same native AD timestamps before that crossing. The dense 3D fit sees positions only, including positions later used for scoring, so this stage measures representation error. The recorded AD velocities enter scoring.

## Stage 1 · Fit the true 3D positions

- **Gravity** fits three launch coordinates and three launch velocity components with fixed acceleration `(0, 0, −9.80665) m/s²`, using the same trajectory equation as Snufspin’s flight fitter.
- **Gravity and drag** fits the same six launch values and integrates `dv/dt = g − β‖v‖v`. The fixed `β = 0.044889 m⁻¹` is the median per-flight estimate from position finite differences on development flights. It is shared across all shots. The model has no lift or spin term.
- **Cubic B-splines** fit three coordinates per control point with clamped endpoints and uniformly spaced interior knots. Time is normalized by the flight duration. Velocity is the analytic derivative with respect to normalized time divided by that duration in seconds.

Path RMSE is the square root of the mean squared Euclidean displacement. Both average speeds use the sum of distances between consecutive samples divided by the same elapsed time, in line with Snufspin’s speed definition. Velocity RMSE compares the full three-component velocity vectors.

| Representation | Fitted values | Path RMSE p50 / p90 (m) | Absolute average-speed error p50 / p90 (km/h) | Velocity-vector RMSE p50 / p90 (m/s) |
| --- | ---: | ---: | ---: | ---: |
| Gravity | 6 | 0.4309 / 0.6153 | 1.005 / 1.948 | 3.515 / 5.404 |
| Gravity and drag | 6 | 0.0933 / 0.2006 | 0.360 / 0.914 | 0.795 / 1.516 |
| Cubic spline, 4 controls | 12 | 0.00779 / 0.02027 | 0.0451 / 0.1215 | 0.160 / 0.336 |
| Cubic spline, 5 controls | 15 | 0.00164 / 0.00565 | 0.0250 / 0.0690 | 0.049 / 0.121 |
| Cubic spline, 6 controls | 18 | 0.00041 / 0.00143 | 0.0059 / 0.0182 | 0.018 / 0.044 |
| Cubic spline, 7 controls | 21 | 0.00015 / 0.00052 | 0.0016 / 0.0059 | 0.012 / 0.024 |
| Cubic spline, 8 controls | 24 | 0.00007 / 0.00024 | 0.0007 / 0.0026 | 0.010 / 0.020 |

The selection used development p90 targets of 0.05 m, 1 km/h and 1 m/s. Four controls passed all three, with development p90 of 0.016 m, 0.105 km/h and 0.299 m/s. Both six-value models were carried into the phone fit as physics baselines. Gravity and drag reduced the gravity model’s errors on all three test metrics. Its development path and velocity p90 missed the selection targets. The four-control test path RMSE reached 0.216 m on the worst shot, so simplicity still has a cost in the tail.

## Stage 2 · Recover the metric path from phone pixels

AD positions were interpolated at 59.94 FPS and projected through two fixed CalTennis phone calibrations. October 2 N is the behind-baseline view and March 9 SW is the oblique view. Each fit receives timestamps, observed pixel positions and the known camera and flight boundaries. The clean control uses every in-frame point. The two dropout conditions use contiguous run templates measured by the WASB audit. They preserve run lengths at the phone cadence and map run centers into the target flight’s relative time. Boundary runs stay at their corresponding boundary. A deterministic template choice is shared by all models and both cameras on each shot. Median removal was 6.3% with the development templates and 26.0% with the Mar 9 stress templates. The projected centers have no added jitter or false positives. [Frozen cameras and masks](ad-phone-inputs.json) · [WASB audit](../tracking/wasb-audit.md)

The gravity-only phone baseline uses the existing Snufspin fitter. The other fits minimize pixel reprojection error and check numerical conditioning and positive depth across the scored flight. The bounce variants add the known 3.3 cm height at the exact nominal contact time. The height and time are an idealized extra constraint in this test. The bounce pixel is withheld. Errors are still computed on the same dense pre-bounce timestamps as Stage 1, including gaps and the edges of the flight. Any unsolved attempts remain in the coverage count.

### Phone recovery with measured development gaps

Each entry uses the same 403 test shots. The errors summarize the shots solved by that row.

| Phone view | Fit | Solved | Path RMSE p50 / p90 (m) | Absolute average-speed error p50 / p90 (km/h) | Velocity RMSE p50 / p90 (m/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Behind baseline | Gravity from pixels | 218 | 4.25 / 8.75 | 13.96 / 50.69 | 6.12 / 15.32 |
| Behind baseline | Drag from pixels | 380 | 4.07 / 9.95 | 13.30 / 43.36 | 4.06 / 12.90 |
| Behind baseline | Gravity with bounce | 397 | 2.45 / 5.56 | 13.26 / 39.02 | 5.85 / 12.46 |
| Behind baseline | Drag with bounce | 356 | 1.72 / 5.05 | 6.90 / 33.87 | 2.44 / 11.29 |
| Behind baseline | Four controls with bounce | 386 | 4.81 / 7.93 | 19.99 / 54.47 | 9.70 / 20.13 |
| Oblique | Gravity from pixels | 231 | 5.01 / 8.50 | 18.30 / 44.18 | 7.27 / 14.95 |
| Oblique | Drag from pixels | 378 | 4.87 / 10.05 | 14.78 / 43.40 | 4.63 / 13.98 |
| Oblique | Gravity with bounce | 399 | 3.19 / 7.62 | 18.08 / 38.23 | 7.45 / 13.61 |
| Oblique | Drag with bounce | 367 | 2.04 / 6.70 | 6.85 / 25.32 | 2.58 / 8.55 |
| Oblique | Four controls with bounce | 387 | 5.35 / 8.27 | 19.90 / 46.03 | 10.85 / 20.00 |

On the 212 behind-baseline shots solved by all five fits, drag with bounce gave 2.04 m, 9.03 km/h and 3.01 m/s median error. The corresponding medians for four controls with bounce were 5.09 m, 22.53 km/h and 11.28 m/s. Drag with bounce also had the lowest medians on the 226 shared oblique shots. The 94-groundstroke subset favored drag with bounce over the four-control fit, with median speed errors of 7.90 vs 19.79 km/h behind the baseline and 6.94 vs 21.44 km/h in the oblique view, among the respective successful fits.

### What the gaps changed

| Phone view | Fit with bounce | Clean path / speed median | Development-gap path / speed median | Mar 9 stress path / speed median |
| --- | --- | ---: | ---: | ---: |
| Behind baseline | Drag | 1.79 m / 6.87 km/h | 1.72 m / 6.90 km/h | 1.57 m / 6.34 km/h |
| Behind baseline | Four controls | 4.74 m / 19.73 km/h | 4.81 m / 19.99 km/h | 4.85 m / 19.22 km/h |
| Oblique | Drag | 1.88 m / 6.62 km/h | 2.04 m / 6.85 km/h | 1.62 m / 6.18 km/h |
| Oblique | Four controls | 5.31 m / 19.86 km/h | 5.35 m / 19.90 km/h | 5.38 m / 19.91 km/h |

The comparison against the clean control on the same successfully fitted shots exposes a tail effect. In the behind-baseline view, the p90 absolute change in speed error from the Mar 9 masks was 9.27 km/h for drag with bounce across 355 pairs and 0.92 km/h for four controls with bounce across 372 pairs. The paired median change for drag was −0.20 km/h. The large clean errors and small median changes locate the primary failure in recovering metric depth. The gaps could still make individual physics fits substantially worse.

## Implication for the model representation

With a camera center `C`, the curves `X(t)` and `C + s(X(t) − C)` project to the same pixels for every positive scale `s`. Both are cubic splines, and their speeds differ by a factor of `s`. A spline fit to pixels alone therefore has no uniquely observable metric scale. The phone benchmark records that outcome without selecting a scale. A known bounce height fixes this constant-scale ambiguity. Even with a bounce, a time-varying scale can preserve the same projection for some paths. For example, multiplying a quadratic trajectory relative to the camera by a linear scale that reaches one at bounce yields a cubic with the same pixels and bounce point.

This ambiguity matters in the measured data. On 386 of 389 solved clean behind-baseline flights, the anchored spline had under 1 px reprojection RMSE alongside over 1 m of 3D path RMSE. Its median reprojection RMSE under the development mask was roughly 0.002 px. Four controls are a compact training target when the supervision contains metric 3D. They will need a learned depth prior or additional metric observations to recover that target from a single phone view. Drag with a bounce is the stronger direct-fit baseline in this comparison. These synthetic results quantify limits under known cameras and flight timing. They provide no real-video metric accuracy estimate.

## Reproduce on sc4

Run from a checkout with NumPy, SciPy and OpenCV and the existing proxy environment. The sc4 run used Python 3.10, NumPy 2.2.6, SciPy 1.15.3 and OpenCV 5.1.0 for the offline evaluation. The archive ranges and per-shot JSON stay on sc4 under `~/Projects/snufspin-bench`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.trajectory.sample_ad data/ad-range-v1
python -m benchmarks.trajectory.ad_representations data/ad-range-v1/sample.txt results/ad-oracle.json
python -m benchmarks.trajectory.ad_phone_recovery data/ad-range-v1/sample.txt results/ad-oracle.json results/ad-phone-final.json
```

The pinned archive revision is `6a37683d67e812cf50803c13e210a21a7bd024c5`. The sample manifest SHA-256 is `598b5775b501478bf2022c43e20c6741eef879ac4f7acb46cb695011d96a4a50`. The recovery runner checks the manifest hash and the ordered test-shot IDs against the oracle results. A repeat run reproduced the oracle JSON byte for byte and matched all per-shot scores and statuses across the six phone conditions. Synthetic gravity, drag and true cubic checks verified metric recovery when the known representation and available constraints identified the path.

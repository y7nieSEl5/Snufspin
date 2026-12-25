# CalTennis stereo benchmark

This benchmark evaluates a single camera on the same portion of a shot seen by a calibrated pair. It contains **144 physical shots, 288 single-view crops and 6,507 stereo samples**. The 84 visible bounces have landing references. The other 60 flights have only airborne references. [The cohort](cohort.csv) records shot IDs on the west clock, window starts in seconds and stereo sample counts.

See the [seven-clip court refinement replay](court-refinement.md) for the automatic calibration comparison.

## Court and clock checks

The input is 38 paired 90-second excerpts from CalTennis revision `f87fd59e6eef5ee1d0201c54ebd8f3707da9a476`. Each complete session belongs to one split. March 9 stays in validation because of the earlier [pilot](../mar9-stereo.md). March 18 changed orientation during the recording and was excluded.

| 2026 session | Split | Views | Shots | Bounces | Service T height, cm | Offset at zero, s | Drift, ppm | Block error median / p90, ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mar 9 | Validation | SW, SE | 50 | 50 | +0.19 | +26.500263 | +990.94 | 1.63 / 12.43 |
| Feb 27 | Validation | X3, X4 | 23 | 3 | −1.19 | −15.098005 | +8.90 | 1.85 / 7.19 |
| Mar 6 | Test | NW, NE | 49 | 29 | −0.45 | −25.654029 | −13.42 | 1.80 / 7.48 |
| Mar 22 | Test | SW, SE | 22 | 2 | +1.07 | +212.318066 | −9.91 | 0.92 / 3.42 |

[Geometry](geometry.py) uses the supplied camera center and focal length as priors. It accounts for 1080 versus 1088 rows, detects the near doubles corner and baseline direction from terminating paint ridges, and solves the camera rotation. It then refines pose and focal length against several court lines on a temporal median. The far baseline is excluded because the net tape can dominate it in these low views. No hand-entered pixel anchors are needed. The initialization targets these oblique 1920-pixel views with both arms of the near corner visible.

The near corner was redetected on every sampled frame. Across 76 frames the median discrepancy fell from **15.27 to 1.37 px** and the maximum from **422.22 to 4.93 px**. This measures agreement with the detector, which also participates in initialization. The stronger separate check reserves a 110 px region around the near service T during pose refinement, measures its two intersecting lines locally, then triangulates it. All four absolute heights were below 1.2 cm. Planar errors reached 8.1 cm, so a small height residual alone cannot guarantee centimeter-level trajectory accuracy. The pipeline stops on a moved background, weak paint, an inconsistent corner, or failed stereo checks.

[Alignment](alignment.py) uses decoded video PTS. For east and west times in seconds, `east = offset + (1 + drift) * west`. A ±3 s epipolar search around each rough filename offset precedes 10-second local measurements and a robust affine fit. The table scores alternate blocks excluded from fitting. Leaving out a whole 90-second window changed the predicted offset at its midpoint by at most 2.04 ms. These are repeatability measurements. Individual blocks can miss by more than 3 ms. On March 9 the offset changes by almost a millisecond every second.

## What is scored

* [WASB](tracks.py) runs the pinned Tennis checkpoint, three-frame windows at stride one, FP16 autocast, batch 24 and the upstream online tracker. Missing observations remain gaps. East pixels are interpolated between adjacent PTS only. [Reference extraction](reference.py) keeps forward rays separated by at least 27° with at most 5 px error in either view.
* A local pair of 3D quadratics estimates a common turn with free height, separate velocities and measured support on each side. A coherent net crossing can supply an airborne-only crop. Selection uses no model output. Each session contributes up to 50 shots, preferring supported bounces and limiting airborne-only clips to 20. Non-overlap and unique IDs are checked before scoring.
* Each model input contains one raw WASB track and a calibrated camera. Stereo supplies clip boundaries and a scoring timeline. The model must find the bounce itself. This measures reconstruction on stereo-supported clips. It does not estimate full-rally detection recall, and neither camera is independent of the stereo reference. No player ratings were inferred.
* [Scoring](score.py) compares positions at matched times. Speed is path length over the same time interval, smoothing stereo positions with a quadratic first. Landing is horizontal distance from the measured turn. A joint two-view ODE fit receives the stereo turn and velocities for a spin consistency check. Both fits share pixels and physics, so agreement cannot establish spin accuracy.

## Frozen Stage 2 baseline

The `fe4a989` inference source and calibrated `stage2-fresh-160x4-731-spin-calibrated` checkpoint produced the following medians. Each row counts single-camera views. A timing hit requires an automatic proposal within one 59.94 Hz frame, counting missing proposals as misses.

| Split and support | Views | Proposals | Timing hits | ODE accepted | Incoming 3D RMSE, m | Speed error, km/h | Landing error, m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation bounce | 106 | 92 | 76 | 87 | 0.375 | 3.36 | 0.130 on 100 |
| Test bounce | 62 | 59 | 51 | 54 | 0.395 | 3.49 | 0.199 on 61 |
| Validation airborne | 40 | 0 | — | 0 | 1.386 | 8.02 | — |
| Test airborne | 80 | 0 | — | 0 | 1.744 | 7.64 | — |

The 54 accepted test fits had median landing error 0.154 m. Seven of the other eight views returned spline landings with median error 11.77 m and a maximum of 27.60 m on `mar22-1029971-W`. The overall test bounce p90 was 2.56 m. On the test split, 46 detections more than 30 px from a supported stereo interpolation all fell below the model's 0.45 confidence threshold. This proxy misses tracking errors shared by both views and periods without stereo support.

Joint fits succeeded on 42/53 validation and 22/31 test bounces. Among comparable test views, 22/31 spin classes agreed. Only 19 views had paired RPM estimates, all from March 6, with a median absolute difference of 62 RPM. Both cameras from one flight are correlated. All airborne-only views abstained on spin.

## Retrying short rebounds

Validation exposed a specific failure. A short rebound sometimes contains a clear phase change but only two high-confidence depths. When the original detector finds no bounce and a one-arc fallback exists, the retry admits pixels with confidence at least 0.15 and phase logit at least 1. It requires two trusted samples among the first four rebound observations, spanning at most 140 ms. The spline still uses trusted depths only. The ODE receives the extra pixels with their original confidence. A failed retry retains the original fallback.

The retry was chosen on validation before examining its test results. Both binaries were then replayed with the same automatic court calibration after reviewing the camera overlays. Test frames were used to check court geometry. They did not drive changes to the neural model or retry thresholds.

| Bounce views | ODE accepted | Within one frame | Median incoming RMSE, m | Median speed error, km/h | Median landing error, m |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation, 106 | 87 → 93 | 76 → 79 | 0.375 → 0.362 | 3.36 → 3.27 | 0.130 → 0.122 |
| Test, 62 | 54 → 55 | 51 → 51 | 0.395 → 0.395 | 3.49 → 3.49 | 0.199 → 0.199 |

All six recovered validation views improved landing. Only one test view changed method. On `mar06-961419-W`, landing error fell from 3.26 to 0.70 m and incoming RMSE from 2.84 to 1.66 m. That one change moved test landing p90 from 2.56 to 0.89 m. The worst miss persisted. All 120 airborne-only views still produced zero proposals. On synthetic test, two-arc acceptance rose from 5,157 to 5,200 of 5,620, with 3,222/3,401 published RPMs inside two standard deviations. All 1,873 synthetic single arcs still abstained on spin.

## Occluded bounces and incoming-only fallback

This replay compares `dc52955` against `7d0e061` on the same observations, checkpoint, calibration, stereo labels and joint fits. The test failures informed the diagnosis, so this is a regression check on known examples. A fresh session would be needed for an independent estimate of the improvement.

Five of seven test failures had a proposed split between two positive phases. The previous gap rule rejected the real transition and let a rebound point constrain the incoming side of the ODE. Another track had a 117 ms gap just after the turn. All five landing misses above 10 m across both splits ended with an upward spline tangent.

* A proposal now requires a nonpositive-to-positive transition. For a gap above the normal cadence limit, at least two of the last three incoming logits must be ≤ −1 and three of the next four must be ≥ 1. The bracket can span up to 225 ms. The detector, spline support and ODE allow gaps of 151 ms within the rebound, enough for nine intervals at 59.94 Hz.
* The fallback ignores positive-phase depths and ends before two consecutive trusted positive phases, even when the rebound cannot sustain an ODE fit. A forecast requires vertical velocity below −0.5 m/s and contact within 240 ms, with x in [−5, 29] m and y in [−4, 15] m.

| Real bounce views | ODE accepted | Proposals within one frame | Landings reported | Median / p90 landing error, m | Worst, m | Median incoming RMSE, m | Median speed error, km/h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation, previous | 93/106 | 79 | 100 | 0.122 / 0.875 | 15.33 | 0.362 | 3.27 |
| Validation, updated | 98/106 | 87 | 102 | 0.105 / 0.299 | 4.51 | 0.263 | 2.47 |
| Test, previous | 55/62 | 51 | 61 | 0.199 / 0.893 | 27.60 | 0.395 | 3.49 |
| Test, updated | 60/62 | 57 | 61 | 0.154 / 0.550 | 2.77 | 0.352 | 2.73 |

Six test fallbacks became ODE fits. The remaining failure, `mar06-1662837-W`, had its trusted phase transition entirely after impact and now abstains on landing. One previous fit, `mar06-961419-W`, lacked four supported rebound points after enforcing the sign change. Its new fallback missed by 0.47 m. The gap changes alone would have left that fallback at 3.26 m. On the 60 test views with landings in both runs, median error fell from 0.188 to 0.154 m and p90 from 0.852 to 0.524 m.

On airborne-only clips, forecasts fell from 118/120 to 109/120. All 120 still abstained on spin and had no bounce proposal. The scorer counts forecasts in `landing_reports` even where stereo supplies no landing label. Their accuracy is unknown.

On synthetic test, two-arc acceptance rose from 5,200 to 5,346 of 5,620. Landing p90 fell from 0.491 to 0.285 m with 5,508 reports, previously 5,524. On 5,436 shared reports it fell from 0.448 to 0.281 m. Single-arc landing coverage fell from 1,842 to 1,641 of 1,873 with effectively unchanged errors on the shared reports. No single arc was accepted by the ODE. The calibrated spin interval covered 3,431 of 3,542 published two-arc RPMs.

The [scaled Stage 2 comparison](scaled.md) uses three additional sessions. March 6 and March 22 are regression checks there because they informed the bounce guards.

The [targeted launch comparison](targeted.md) isolates the camera orientation change using those same checkpoints, then evaluates a fresh 48-epoch procedural model. It adds the February 24 and 25 recordings and reports both ODE coverage and errors on matched views.

## Reproduce

Run from the repository root with the WASB requirements, a CUDA device, the [pinned WASB checkout and weights](../../../snufspin/wasb.py) under `data/wasb`, and the calibrated Stage 2 checkpoint. Set `DATASET`, `CHECKPOINT` and `BIN` to the dataset root, checkpoint directory and release binary. Use the binary built from `fe4a989` for the baseline. Each preparation and inference run needs a new result path.

```bash
work=outputs/caltennis-run
mkdir -p "$work"
export OPENBLAS_NUM_THREADS=1
python -m benchmarks.trajectory.caltennis.sessions "$DATASET" "$work/survey"
for side in W E; do
  python -m benchmarks.trajectory.caltennis.tracks "$DATASET" "$work/tracks" "$side"
done
r="$work/results"
python -m benchmarks.trajectory.caltennis.prepare "$work/survey" "$work/tracks" "$r"
diff -u benchmarks/trajectory/caltennis/cohort.csv "$r/cohort.csv"
python -m benchmarks.trajectory.caltennis.overlays "$work/survey" "$r/audit.json" "$work/overlays"
for split in validation test; do
  "$BIN" infer-real-physics "$CHECKPOINT" "$r/$split-inputs.jsonl" "$r/$split-predictions.jsonl"
  "$BIN" refine-two-arc-ode "$r/$split-joint.json" "$r/$split-fits.json"
  python -m benchmarks.trajectory.caltennis.score "$r" "$split"
done
```

Inspect `audit.json` for clocks, camera matrices and per-frame corner discrepancies. Cyan dashes in the overlays show the projected paint. Each split has a summary and per-view rows. Keep the same inputs, references and joint fits when comparing inference changes.

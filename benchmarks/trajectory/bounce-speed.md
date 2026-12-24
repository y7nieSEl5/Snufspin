# Bounce time constraint and average speed

Adding the reviewed bounce time reduced 3D position error in all seven scorable configurations across three held-out Mar 9 shots. It increased absolute average speed error in all seven. Median 3D RMSE fell from **2.74 m to 1.52 m**, and median absolute speed error rose from **1.71 km/h to 4.74 km/h**. The configurations share shots, so the medians describe the pilot.

## Paired fits

Each pair uses the same SW camera, original pre-bounce interval, and final airborne inliers from the existing gravity-only fitter. Both arcs refit these same pixels with the same loss and fixed gravity. The constrained arc fixes the ball center at 3.3 cm above the court at the confirmed bounce time. Both bounce coordinates on the court remain free. The clicked bounce location and the SE view are held out of both fits.

Speed is 3D polyline length divided by elapsed time on identical samples. The 15-flight comparison uses the existing fitter's supported frames. The stereo comparison uses the previously scored 26 [two-view samples](mar9-stereo.md), with the same time grid for the reference and every fit on a shot. The unconstrained refit on the shared inliers differed from the existing pilot speed by at most 0.000012 km/h across the four conditions below.

## Change across the reviewed pilot

| SW calibration and observations | Fits with both arcs | Median absolute speed change | Constrained minus gravity range |
| --- | ---: | ---: | ---: |
| Supplied and reviewed WASB | 10/15 | 1.97 km/h | −9.14 to +8.00 km/h |
| Estimated and reviewed WASB | 12/15 | 3.44 km/h | −8.44 to +10.00 km/h |
| Supplied and hand-picked | 12/15 | 2.88 km/h | −10.10 to +8.27 km/h |
| Estimated and hand-picked | 13/15 | 3.58 km/h | −5.15 to +8.28 km/h |

## Error against stereo

| Shot | SW calibration and observations | Stereo speed | Gravity → constrained 3D RMSE | Gravity → constrained absolute speed error |
| --- | --- | ---: | ---: | ---: |
| Mar 9–02 | Estimated, hand-picked | 55.84 km/h | 1.22 → 0.79 m | 3.57 → 8.22 km/h |
| Mar 9–03 | Supplied, WASB | 83.06 km/h | 2.80 → 1.98 m | 0.01 → 4.74 km/h |
| Mar 9–03 | Estimated, WASB | 83.06 km/h | 3.12 → 1.51 m | 2.19 → 7.83 km/h |
| Mar 9–03 | Supplied, hand-picked | 83.06 km/h | 2.74 → 2.06 m | 0.14 → 3.99 km/h |
| Mar 9–03 | Estimated, hand-picked | 83.06 km/h | 3.06 → 1.65 m | 2.03 → 6.19 km/h |
| Mar 9–04 | Supplied, WASB | 68.49 km/h | 2.19 → 1.34 m | 1.46 → 3.38 km/h |
| Mar 9–04 | Supplied, hand-picked | 68.49 km/h | 2.24 → 1.52 m | 1.71 → 2.21 km/h |

The original WASB fits were unresolved for Mar 9–02 with either camera. The anchored arc failed the existing reprojection support check for supplied-camera hand-picked Mar 9–02 and both estimated-camera Mar 9–04 fits. Repeating the comparison with the stereo offset shifted by ±8.3 ms yielded the same direction of change in all seven configurations. The stereo reference shares the supplied SW calibration and evaluates paths over common visible portions of each flight.

## Reproduce

```bash
.venv/bin/python -m benchmarks.trajectory.run_pilot \
  --review benchmarks/trajectory/pilot-review.json --bounce-speed
.venv/bin/python -m benchmarks.trajectory.run_stereo \
  benchmarks/trajectory/mar9-stereo-marks.json --bounce-speed \
  --output outputs/trajectory-stereo/mar9/bounce-speed-results.json
```

The pilot writes `outputs/trajectory-pilot/bounce-speed-results.json`. The stereo JSON records both predicted paths, signed speed errors, and the reference samples.

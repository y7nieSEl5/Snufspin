# March 22 court calibration replay

The main camera's supplied projection missed the service line and center service line by median 43.23 and 44.92 px on this clip. Re-estimating camera geometry brought these to 1.38 and 0.17 px. The opposite baseline camera improved from 9.81 and 9.17 to 2.48 and 0.28 px. Both lines were excluded from both baseline fits. This supersedes the small local search in oracle_camera.py, whose 16 px acceptance window missed much of the actual paint.

## Method and limitations

We manually selected approximate segment coordinates from line detections and brightness profiles in temporal medians of these four clips. The script recenters on bright paint, then fits rotation, translation and a shared focal multiplier with robust point-to-line loss, fixed principal point, pinhole optics and a penalty for moving from the supplied calibration. We dropped ambiguous segments and included the transverse service line for side view 57 after its first fit missed that line by 22 px. View 59 has only three usable fitting lines. Line selection and regularization were explored on this recording. These are internal diagnostics on one recording with hand-seeded lines.

The first 45 seconds establish clock offsets. On the baseline pair the three block estimates are −321, −322 and −322 ms. As in [stereo-check](stereo-check.md), score geometry on later correctly timed intervals, using a minimum 400 ms of triangulated flight for the quadratic reference and perturbing sync by ±8 ms. No ball or event labels enter camera calibration. Both original and corrected outputs use the same paint-calibrated reference. Only the reconstruction camera changed in the replay. The event predictions, window boundaries, WASB points, and weights stayed fixed.

## Results

Median absolute disagreement on common shots with detected brackets longer than 70 ms. The baseline stereo reference shares the input camera. Partial speed compares the same timestamps in two other views, independent of the input camera's positions. Pairs and models overlap.

| Model and policy | Baseline pair n | Landing m | Speed km/h | Partial speed 57/58 km/h | Partial speed 57/59 km/h |
|---|---:|---:|---:|---:|---:|
| v3 global | 9 | 2.661 → 0.217 | 22.670 → 2.165 | 11.770 → 0.680 (7) | 10.772 → 2.281 (6) |
| v5b-real global | 8 | 2.736 → 0.203 | 23.994 → 2.358 | 13.508 → 1.430 (6) | 8.281 → 2.281 (4) |
| v3 adaptive | 7 | 2.564 → 0.217 | 25.318 → 2.165 | — | — |
| v5b-real adaptive | 6 | 2.687 → 0.188 | 25.722 → 2.612 | — | — |

Global means a 400 ms gap limit. Varying reference penalty weights from 3 to 20 with replay fixed at 10 gives corrected v3 global median landing disagreement 0.217–0.228 m and speed disagreement 2.165–2.694 km/h. The original [stereo check](stereo-check.md) used different references, so compare within this replay.

The corrected global spin class agreed with the stable curvature proxy on 10/10 v3 flights (six topspin, four flat) and 8/8 v5b-real flights (four each). Each had one additional unstable proxy. There were no stable slice examples or measured RPM. This proxy uses the same baseline pair and assumptions about aerodynamic lift.

Over all 58 eligible intervals, correctly timed fits for strict, adaptive and global went from 4/23/27 to 6/25/27 for v3 and 3/21/25 to 6/23/24 for v5b-real. Calibration mainly affected geometry. Retain experimental status until automatic line identification and additional dates are validated.

## Replay

Use the sc4 environment and artifacts from stereo-check.md, including the original frozen binaries. From the experiment checkout run the command below with a free GPU index. Omit the index to rescore existing outputs. The sibling paint directory caches the temporal median PNGs and replay files.

~~~bash
OPENBLAS_NUM_THREADS=1 "$py" "$b/paint_check.py" 2 > ../paint-report.json
~~~

[Aggregate results](paint-results.json) group reference penalty weights, with line entries giving sample count and median absolute residual in pixels before and after. Paired entries use only common shot IDs. The original and corrected groups separately report all qualifying samples.

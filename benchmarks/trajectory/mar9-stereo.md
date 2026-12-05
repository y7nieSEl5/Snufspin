# Mar 9 two-view flight reference

Three held-out CalTennis flights from the Mar 9 pilot were visible in the SW and SE views. The SE view was used only to build the evaluation reference. Each gravity-only fit used the original SW time window and either cached SW WASB detections or the earlier hand-picked SW centers. The SW pixel labels used for triangulation were marked at frames outside the hand-picked fit inputs.

## Contact and bounce synchronization

Frame indices are zero-based in presentation order. SW indices refer to the pilot excerpt. SE indices refer to its full recording. The median visually matched offset was **SE PTS − SW original PTS = 26.748124 s**.

| Shot | Event | SW frame | SE frame | Residual from median |
| --- | --- | ---: | ---: | ---: |
| Mar 9–02 | Racket contact near the swing | 906 | 15081 | −2.9 ms |
| Mar 9–02 | First bounce | 983 | 15157 | −18.3 ms |
| Mar 9–03 | Racket contact | Outside the SW image | 15195 | — |
| Mar 9–03 | First bounce | 1081 | 15256 | +0.1 ms |
| Mar 9–04 | Contact bracketed by the occlusion and first outbound ball in SW | 2076 | 16250 | 0.0 ms |
| Mar 9–04 | First bounce | 2135 | 16309 | +1.0 ms |

The event check used decoded presentation timestamps and visible racket motion or a reversal in the ball’s vertical motion. Each stereo sample used a manually marked SW ball center and the SE ball center at the aligned time. When exposures fell between frames, the SE pixel was interpolated between adjacent marked frames only. The score excludes a contact or bounce frame itself. [CalTennis timing and calibration](https://arxiv.org/html/2606.20542v1#S4)

## 3D position and average speed errors

The published SE projection missed the near court lines by hundreds of pixels horizontally in the decoded footage. The SE reference camera was independently estimated from the painted court using TEXflip and GeoCalib on seven SE frames. Its overlay was checked against the visible service and baseline markings. The stereo reference uses the supplied SW calibration and this checked SE calibration. The supplied SW fit shares one of those calibrations, so the comparison measures error relative to this two-view reference.

Each point is triangulated independently by minimizing reprojection error in both views. The 26 scored points had ray angles of at least 37.4° and individual-view reprojection errors below 8 px. Four candidate points were excluded for missing adjacent SE marks or excessive reprojection error. The intervals below use the same sampled frames for every available fit and its reference. Both average speeds use the 3D polyline length divided by elapsed time. The position statistic is RMS Euclidean 3D error. The signed speed error is SW fit minus the stereo reference.

| Shot | SW frames, samples | Duration | Stereo speed | SW fit | 3D RMSE | Speed error |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| Mar 9–02 | 949–975, 11 | 0.434 s | 55.84 km/h | Supplied, hand-picked | 1.70 m | −2.49 km/h |
| Mar 9–02 | 949–975, 11 | 0.434 s | 55.84 km/h | Estimated, hand-picked | 1.22 m | −3.57 km/h |
| Mar 9–03 | 1031–1077, 8 | 0.767 s | 83.06 km/h | Supplied, WASB | 2.80 m | −0.01 km/h |
| Mar 9–03 | 1031–1077, 8 | 0.767 s | 83.06 km/h | Estimated, WASB | 3.12 m | −2.19 km/h |
| Mar 9–03 | 1031–1077, 8 | 0.767 s | 83.06 km/h | Supplied, hand-picked | 2.74 m | +0.14 km/h |
| Mar 9–03 | 1031–1077, 8 | 0.767 s | 83.06 km/h | Estimated, hand-picked | 3.06 m | −2.03 km/h |
| Mar 9–04 | 2080–2130, 7 | 0.834 s | 68.49 km/h | Supplied, WASB | 2.19 m | −1.46 km/h |
| Mar 9–04 | 2080–2130, 7 | 0.834 s | 68.49 km/h | Estimated, WASB | 2.39 m | −3.38 km/h |
| Mar 9–04 | 2080–2130, 7 | 0.834 s | 68.49 km/h | Supplied, hand-picked | 2.24 m | −1.71 km/h |
| Mar 9–04 | 2080–2130, 7 | 0.834 s | 68.49 km/h | Estimated, hand-picked | 2.44 m | −3.63 km/h |

The Mar 9–02 WASB fits were unresolved under both SW calibrations because the fitted path crossed the court surface. Mar 9–03 shows that speed can agree within 0.02 km/h while the fitted path is displaced by meters, mostly in the court plane. Shifting the offset by ±8.3 ms changed the stereo average speed by at most 0.21 km/h across the samples available under all three offsets for each shot. The three-shot pilot covers the common visible portions of the flights. Mar 9–02 has the shortest scored span.

## Reproduce

The [mark manifest](mar9-stereo-marks.json) records the source video hash, SE pose, sync events, both views’ ball centers, and the relevant SE presentation timestamps. With the CalTennis excerpt, original SE video, and the pilot camera sidecars in place, run from the repository root.

```bash
.venv/bin/python -m benchmarks.trajectory.run_stereo \
  benchmarks/trajectory/mar9-stereo-marks.json \
  --output outputs/trajectory-stereo/mar9/results.json
```

The JSON includes each triangulated position in court XYZ meters, ray angle and gap, reprojection residuals, the single-view predictions at the same samples, and signed and absolute speed errors.

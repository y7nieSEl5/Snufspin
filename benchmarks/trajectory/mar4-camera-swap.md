# Mar 4 flight camera swap

The current video-only calibration lowered the fitted average speed by **1.46 km/h (3.17%)** relative to the supplied CalTennis camera. The saved blind benchmark camera lowered it by **1.16 km/h (2.53%)**.

| Camera | Average speed (km/h) | Change vs. supplied | Ball reprojection median / p90 (px) |
| --- | ---: | ---: | ---: |
| CalTennis supplied | 45.99 | — | 0.98 / 1.59 |
| Current automatic estimate | 44.53 | −1.46 km/h (−3.17%) | 0.97 / 1.58 |
| Saved blind benchmark estimate | 44.83 | −1.16 km/h (−2.53%) | 1.01 / 1.64 |

All three runs used the same Mar 4 SW excerpt, the same 56 measured WASB detections, and the same gravity-only fitter at `2444a8e`. Each retained all 56 observations and returned metric samples on exactly frames 2966–3021, from 49.491073 to 50.408810 s in the excerpt. Average speed is the fitted 3D path length divided by the shared 0.917737 s interval. The supplied-camera rerun reproduced the original smoke fit byte for byte. The speed change measures sensitivity to calibration on this flight. Absolute speed remains unverified.

## Camera inputs

- **Supplied.** Reused the original [excerpt-bound CalTennis sidecar](../../outputs/flight-smoke/mar4.camera.json). It uses the same inferred vertical resize from 1920 × 1080 to 1920 × 1088 as the smoke test.
- **Current automatic.** Ran the default TEXflip segment solver with median GeoCalib pinhole intrinsics from seven samples of the excerpt. The winning pose was seeded at excerpt frame 2996. This calibration used the video pixels alone.
- **Saved blind benchmark.** Took the selected `Mar 4 SW` camera from the [blind pose benchmark](../../outputs/caltennis-geocalib-pose/blind.json), seeded at parent-video frame 1499. Used its `K`, `R`, and `t` as saved and bound them to the matching excerpt at the same decoded resolution. This captures the estimate already available before the rerun.

## Reproduce the paired fits

Run from the repository root with the local pilot files and camera sidecars. The result directory contains each sidecar, the full fit JSON for each camera, and the automatic court calibration diagnostics.

```bash
video=outputs/caltennis-pilot/mar4/clean.mp4
track=outputs/caltennis-pilot/mar4/track.json
out=outputs/flight-camera-swap

for camera in supplied estimated blind-benchmark; do
  .venv/bin/python -m snufspin fit-flight "$video" \
    --ball-track "$track" --calibration "$out/$camera.camera.json" \
    --start-frame 2966 --end-frame 3021 > "$out/$camera.flight.json"
done
```

The automatic sidecar was generated with the local GeoCalib checkout and checkpoint.

```bash
PYTHONPATH=data/calibration-models/GeoCalib .venv/bin/python -m snufspin calibrate-court "$video" \
  --geocalib-weights data/calibration-models/hub/geocalib/pinhole.tar \
  --review-dir "$out/estimated-court-review" > "$out/estimated.camera.json"
```

The excerpt SHA-256 is `6911dc53d5b0654257264c96cdc37d133e99f3821f036a184ad01bfc498403e9`. The WASB track SHA-256 is `403df78bf02fd24ba4e1a826b36939f6346be8e7955d1cc675e5a8fcbab888c0`.

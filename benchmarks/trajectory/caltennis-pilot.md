# CalTennis trajectory pilot

The pilot uses 15 visually marked flight windows, with five each from Mar 4 SW, Oct 2 N, and held-out Mar 9 SW. Contacts and bounce frames are initial marks. Several contacts are partly obscured. Sparse ball centers were picked from source-pixel crops located using the cached tracker, with dubious detections left out. The [flight manifest](pilot-flights.json) records the marks and notes for each window.

## Airborne fits

| Clip | Supplied + raw WASB | Supplied + hand-picked | Automatic + raw WASB | Automatic + hand-picked |
| --- | ---: | ---: | ---: | ---: |
| Mar 4 SW | 4/5 | 5/5 | 5/5 | 5/5 |
| Oct 2 N | 3/5 | 4/5 | 4/5 | 4/5 |
| Mar 9 SW (held out) | 3/5 | 4/5 | 4/5 | 5/5 |
| Total | 10/15 | 13/15 | 13/15 | 14/15 |

The table counts accepted gravity-only fits. On the ten flights where raw WASB worked with both cameras, the automatic calibration lowered fitted average speed by 0.58–3.06 km/h over the common fitted frame span. The runner also shifts each event boundary by one frame in both directions and removes a contiguous five-frame block at the flight midpoint. It records accepted status and speed changes on the common span for each perturbation. Oct 2 flight 04 remained unresolved in all four fits and is included in the review.

## Bounce review

For a bounce, select the frame at court contact and mark the **ball center** in the zoomed crop. The reviewer records decoded source coordinates, bounce status, and any frame flags. Saved review data can be applied with `--review`. The baseline raw WASB result remains available alongside the fit with flagged observations removed.

The experimental landing fit uses the marked bounce time and constrains ball-center height to 3.3 cm. It fits the two landing coordinates and pre-bounce velocity against inlier observations before the bounce. Once a bounce pixel is confirmed, the runner maps its camera ray to the same height and compares the two court XY locations. The clicked pixel is withheld from the fit. Landing error is pending review and depends on the camera used for the court mapping. Absolute speed remains unverified.

A synthetic gravity-only flight with known camera and landing coordinates recovered the landing to within 1 mm in three checks. The checks used all observations, an eight-frame gap, and eight consecutive offset observations. Each corrupted run retained the 51 valid observations.

## Reproduce

Run from the repository root with the existing local CalTennis pilot excerpts, raw tracks, original videos, and camera annotations. The automatic calibration uses seven blind samples of each excerpt. The supplied calibrations use the inferred 1920 × 1080 to 1920 × 1088 resize from the [Mar 4 comparison](mar4-camera-swap.md).

```bash
for clip in mar4 oct2 mar9; do
  mkdir -p "outputs/trajectory-pilot/$clip"
  PYTHONPATH=data/calibration-models/GeoCalib .venv/bin/python -m snufspin calibrate-court \
    "outputs/caltennis-pilot/$clip/clean.mp4" \
    --geocalib-weights data/calibration-models/hub/geocalib/pinhole.tar \
    > "outputs/trajectory-pilot/$clip/estimated.camera.json"
done
.venv/bin/python -m benchmarks.trajectory.run_pilot
.venv/bin/python -m benchmarks.trajectory.run_pilot --review /path/to/review.json
.venv/bin/python -m benchmarks.trajectory.build_bounce_review /path/to/bounce-review.html
```

The initial run writes `outputs/trajectory-pilot/results.json`. A reviewed run writes `outputs/trajectory-pilot/reviewed-results.json`. The review builder packages the frame media into the HTML fragment for the chat reviewer.

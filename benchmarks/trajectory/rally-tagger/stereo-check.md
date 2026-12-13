# March 22 multi-camera check

Keep the 400 ms option experimental. Bounce timing alone leaves a large ambiguity in speed and landing. This exploratory check reuses the frozen strict, adaptive and global outputs from [adaptive gaps](adaptive-gaps.md). [Aggregate diagnostics](stereo-results.json) include all arms. No training or parameter changes to the predictor.

## Cameras outside the reconstruction

Views 57 and 58 align to within 4 ms across three blocks by ray agreement. Views 57 and 59 vary by 13 ms. Other pairs have conflicting peaks or larger variation. The two side cameras see mostly one half of the court. Neither auxiliary pair supported a complete incoming flight after 45 s on the successfully timed global shots. We used the first block's relative offsets and tested three plausible view 57 offsets to the main clock (190 and 217 ms via view 59, 264 ms via view 58). This sensitivity analysis uses exploratory alignment information from the same clip.

On global fits with a detected bracket above 70 ms, compare linear 3D speeds on identical incoming timestamps with at least 10 triangulations spanning 180 ms, ray separation below 16 cm, median linear residual at most 10 cm and prediction interpolation gaps below 55 ms. Views 57/58 give median absolute disagreements of 15.8–17.4 km/h for v3 (5–6 shots) and 17.6–17.7 for v5b-real (5). Views 57/59 give 21.2–23.0 and 20.9–22.9 on only 3 and 2 shots. Samples overlap. Calibration bias can affect both comparisons.

## Shared baseline camera

To obtain longer tracks, pair input view 56 with 58. Fit relative lag and bounded rotation corrections using robust ray separation and incoming height at labeled bounces in the first 45 seconds. Score later hits only. The timed counts in JSON cover the full clip before filtering. Require a correctly separated and timed shot, robust quadratic with at least 12 inliers spanning 400 ms, support near both ends, descending plane crossing within 120 ms of the label and valid fits under ±8 ms sync perturbation. Conditioning on success and crossing time favors easier cases. Compare mean speed over the predicted incoming span, including limited extrapolation, and horizontal landing distance. Spin uses normal acceleration relative to gravity at mid-flight with a nominal 300 rpm threshold and no sidespin. It cannot establish actual spin.

| Rotation component limit (rad) | v3 global long shots | Median crossing difference (ms) | Median speed difference (km/h) | Median landing difference (m) | Spin class agreement |
|---|---:|---:|---:|---:|---:|
| .02 | 9 | 5.2 | 18.8 | 2.43 | 2/9 |
| .04 | 9 | 5.6 | 13.6 | 1.96 | 3/9 |
| .08 | 9 | 6.7 | 6.7 | 1.79 | 7/9 |
| .12 | 9 | 9.6 | 2.8 | 1.91 | 7/9 |

Each solve reaches a rotation bound. The range measures sensitivity to modeling choices. It provides no confidence interval or ground truth. Only one strict v3 fit survived at .08. Different subsets preclude ranking gap policies. Independently calibrate against court markings in these exact frames before evaluating absolute metrics.

## Replay on sc4

Use the adaptive-gaps environment, existing test outputs and weak/test.jsonl. Prepare only missing views once, then run from the checkout root.

~~~bash
export PYTHONPATH=$PWD:$PWD/$b:$HOME/Projects/snufspin-tracker-benchmark/deps OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=1 "$py" -c 'from gap_clips import prepare
for i,start in [(57,289),(58,268),(59,249)]: prepare(i,start,150)'
"$py" "$b/stereo_check.py" > "$b/stereo-results.json"
~~~

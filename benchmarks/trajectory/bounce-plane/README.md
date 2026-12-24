# Bounce-plane experiment

The frozen c-physical ray + depth checkpoint reached a median incoming path RMSE of 1.174 m on the full oblique test set. Applying a constant range correction at a known visible bounce reduced this to 0.967 m. With a simulated frame annotation error and a soft constraint it reached 1.021 m. The 2,307-view benchmark reports the observed-interval diagnostic from the original evaluator. The post-fit adjustment is enabled only for a supported track with a visible contact and recent support. Other views contribute their original score. Calibration used a separate validation split.

## Matched supported test views

2,179 eligible camera views represent 742 physical shots. The model supported 2,235 of the 2,307 views with flight references. At 59.94 fps, a synthetic contact was considered visible if the ball projected inside the render camera on both exposure times straddling the first crossing and the supported track extended to within one frame of the preceding exposure. This simulates an available event label in clean footage. It does not measure automatic event recognition. The physical bounce followed the last detection by a median 9.31 ms, with a maximum of 18.37 ms in this cohort.

| Contact timing | Constraint | Median incoming 3D RMSE (m) | Median landing XY error (m) | Median average speed absolute error (km/h) |
|---|---|---:|---:|---:|
| Known time | Baseline | 1.137 | 0.903 | 3.476 |
| Known time | Hard | 0.940 | 0.191 | 2.664 |
| Nearest frame | Baseline | 1.137 | 0.912 | 3.476 |
| Nearest frame | Soft | 0.943 | 0.309 | 2.739 |
| Nearest frame with jitter | Baseline | 1.137 | 0.916 | 3.476 |
| Nearest frame with jitter | Hard | 1.153 | 0.604 | 2.917 |
| Nearest frame with jitter | Soft | 0.997 | 0.533 | 2.914 |

In the jittered soft condition, the change in median path RMSE was −0.140 m (95% paired shot-bootstrap interval −0.194 to −0.095 m, 1,000 resamples). Path error decreased on 59% of views and landing error decreased on 69%. The p90 path, landing and speed errors went from 2.846 m, 2.497 m and 11.401 km/h to 2.259 m, 1.359 m and 11.208 km/h. Multiplying all ranges by a common scale was also tested. In the same jittered soft condition its median errors were 1.028 m, 0.531 m and 2.874 km/h.

## Fit and scoring

For fitted court position P(t), camera center C and bearing u(t) = (P(t) − C) / ‖P(t) − C‖, the post-fit path is P(t) + d u(t). All bearings are preserved. At reported time T the hard update is d = (0.033 − Pz(T)) / uz(T). For the soft update, let h = 0.033 − Pz(T) and a = uz(T). Minimize d² / σd² + (a d − h)² / σz². This gives d = a h / (a² + σz² / σd²). For the scale experiment use P(t) − C as the correction direction. Hard updates met the plane within 1e−8 m. Every eligible fit retained positive range.

The uncertainty model uses σz² = (0.033 m)² + (vz(T) σt)². The 3.3 cm floor is an assumed vertical tolerance. The zero-centered range prior used σd = 1.3285 m, measured as median absolute per-view fitted range offset divided by 0.67449 on 2,209 eligible validation views. Frame rounding contributes a timing variance of one frame period squared divided by 12. The jitter stress test adds −1, 0 or +1 frame with probabilities 1/4, 1/2 and 1/4, adding another half frame period squared in variance. One fixed hash-based draw per shot is shared across cameras and methods. The median absolute timing error was 8.37 ms and p90 was 21.47 ms. These are simulated marking errors.

The synthetic event clock uses the first descending ball-center crossing of 0.033 m near the original AD bounce tag. Landing XY comes from interpolation of independent simulator position samples at that crossing. Only event time and the known plane enter the correction. Test XYZ, rendering-camera parameters and landing XY are reserved for reference generation, simulated visibility and scoring. The estimated camera supplies C. A short extrapolation uses the incoming endpoint velocity when the event falls after spline support. Landing is evaluated at the timestamp available to each arm against actual landing XY. Baselines use the same timestamp as the paired anchor. Path and speed are evaluated at identical incoming benchmark timestamps within the original span. Speed is total inter-frame 3D distance divided by elapsed time. The evaluator checks both p50 and p90 path and speed against the archived raw and supported baselines to within 0.001 in each metric's units.

## Marked real bounces

The frozen checkpoint supported mar9-04. The last detection was frame 2134 and the marked bounce was frame 2135, 16.68 ms later. The baseline already estimated a center height of 0.0379 m there. On seven withheld stereo frames, the marked soft constraint changed path RMSE from 3.580 to 3.616 m and speed error from 0.971 to 0.867 km/h. Marking the bounce one frame early or late gave respective path errors of 4.365 and 2.897 m. The supported sample is one shot and has no independent landing XY mark in the cached stereo references. mar9-02 and mar9-03 were withheld by the existing gap check.

## Reproduction on sc4

From the repository root, stage the scripts and instrumented evaluator beside the frozen checkpoint and data on sc4. The experiment uses the existing snufspin-bench environment and cached Mar 9 inputs.

    run="$HOME/Projects/snufspin-physical.k31SCi/runs/bounce-plane"
    mkdir -p "$run/rust/shot-model" "$run/real"
    cp benchmarks/trajectory/bounce-plane/*.py benchmarks/trajectory/bounce-plane/*.sh "$run/"
    cp -r rust/shot-model/src rust/shot-model/Cargo.toml rust/shot-model/Cargo.lock "$run/rust/shot-model/"
    test -e "$run/benchmarks" || ln -s ../../benchmarks "$run/benchmarks"
    cd "$run"

    ./build.sh
    CUDA_VISIBLE_DEVICES=1 ./run.sh

The Rust copy adds an optional evaluation export of the model's fitted spline controls and the independent render camera. It uses the original checkpoint, view generator, support logic and scorer. The original model and dataset stay at their recorded paths. The synthetic and measured reference calculations run in the existing snufspin-bench Python environment.

- `refinement.py` implements the post-fit correction.
- `contact_reference.py` recovers the synthetic event and withheld landing target.
- `results.json` contains all aggregate comparisons, denominators and paired intervals.
- `per-view.csv` contains paired incoming-frame counts and errors for every arm.
- `real/results.json` contains real-shot coverage, scores and frame-timing sensitivity.
- `test-evaluation.json` and `validation-evaluation.json` contain the original evaluator's output from the rerun.

Checkpoint weights SHA-256 is `0ac14e6d2887eeda1e02f7e91ca5da27bbbd403654faa84348e4d36f06e9e209`. Dataset SHA-256 is `b12d48efcdbcea4467f173aef09231e26e3f59430729550acb9c37de72484db3`.

## Oracle depth offsets on synthetic validation

Run `depth_oracle.py` with the benchmark Python environment from the staged run directory after `run.sh`. For each frozen curve, project the reference-minus-prediction vector onto the predicted unit bearing at every incoming frame. Fit either the mean of this scalar residual or its least-squares line against centered timestamps, retaining positive range. The fit minimizes squared 3D position error. Speed is scored on the same frames and is outside the fitting objective.

On 2,209 anchor-eligible validation views (754 shots), median path RMSE in meters was 1.183 for the original curve, 1.016 for the frame-jittered soft anchor, 0.567 for the best constant offset, and 0.337 for the best linear offset. Respective median absolute speed errors were 3.71, 3.23, 3.06 and 1.63 km/h. A separate offset at every frame gave a 0.035 m median path RMSE. The prior for the soft anchor was previously calibrated on this validation split. The oracle offsets use each view's scoring labels. See depth-oracle.json for all cohorts and depth-oracle-views.csv in the sc4 run directory for individual fits.

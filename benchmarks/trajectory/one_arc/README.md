# One airborne arc with contact constraints

Add `--one-arc` to the usual `python -m snufspin.rally_pipeline` invocation
to write experimental positions and mean observed speeds in one-arc.jsonl.
The normal physics, shot labels and overlay stay unchanged. Only selected
one-arc splines and detected net stops are considered. Retain unresolved
rows for coverage. No spin measurement is published.

[fit.py](fit.py) uses the force law from [physics.rs](../../../rust/shot-model/src/physics.rs)
with constant horizontal transverse and vertical spin. The reference implementation
uses SciPy adaptive RK45 and robust nonlinear least squares. Estimate position,
velocity, both spin components and a time correction per contact. The Stage 2
spline initializes the state. Neural spin has a 100 rad/s prior scale. Soft
position and velocity penalties limit drift. Pixel residuals use a 2 px scale.
Reject fits with under 70% support at 8 px, impossible height or incompatible
anchors. The resulting spin is a nuisance parameter. It has no accuracy guarantee.

* At each racket contact, use the median visible XY of the associated player
  near contact, with 0.95 m per axis. Reach, jumping, camera error and pose
  mistakes all affect this scale. The ball height remains free.
* A contiguous opposite-direction two-arc neighbor supplies the position
  and velocity from a local quadratic at its supported end. Allow up to
  160 ms of extrapolation. Compare positions at the adjusted contact time
  with a 0.30 m scale, moving the frozen endpoint linearly with time.
  Keep the two velocities independent. Never propagate a one-arc rescue.
* A detected net stop replaces the receiver. Penalize distance to X = 11.885 m
  at a 5 cm scale, constrain height to 0–1.07 m and reject inconsistent stops.
  The time prior has a 25 ms scale and a 75 ms bound. These tolerances are
  experimental. False net events can still lead to false solutions.

## Results

All comparisons pair the spline with each successful alternative independently.
Speeds are in km/h. Positions use median 3D path RMSE in metres. Score mean
path speed on common timestamps against the quadratic-smoothed stereo path,
requiring eight samples and 250 ms for real data. Both views can share a shot.
These are regression recordings. Stereo uses related ball observations.

| CalTennis, no endpoint constraints | Paired / eligible | Median absolute error | P90 | 3D RMSE |
| --- | ---: | ---: | ---: | ---: |
| Natural airborne test | 78/80 | 6.44 → 4.68 | 16.29 → 16.09 | 1.54 → 1.37 |
| Natural airborne validation | 40/40 | 5.86 → 4.89 | 14.34 → 12.51 | 1.15 → 1.08 |
| Cut 100 ms before bounce, test | 58/58 | 10.47 → 5.66 | 57.16 → 29.36 | 1.18 → 1.05 |
| Cut 100 ms before bounce, validation | 63/63 | 16.86 → 12.19 | 65.07 → 44.83 | 3.50 → 3.18 |

[Uncut measurements](results/real.csv) and [censored measurements](results/cut.csv).
Before support filtering, the censored sets contained 62 and 106 views.
A censored segment has no observed terminal contact. Giving it a receiver
or a net plane would introduce fabricated evidence.

In the real contact pilot the stereo X tracks provide only a proxy time from
opposing line intersections. Extract YOLO11m-pose ankles or box bottoms on
one frame per camera at that time, retain a unique player on the predicted
side and use a nearby monocular two-arc fit if available. This is easier
than predicting contact time. Only eight views of five physical shots had
usable anchors. On six test views the combined median fell from 4.20 to
3.20 and path RMSE from 0.83 to 0.25 m. The two validation views of one
shot improved from 9.33 to 1.48. These counts cannot establish generalization.

| Simulated arm | Paired / 48 | Median absolute error | P90 | 3D RMSE |
| --- | ---: | ---: | ---: | ---: |
| Volley, no endpoints | 47 | 5.66 → 9.15 | 17.83 → 24.25 | 2.59 → 2.25 |
| Volley, both players | 48 | 5.47 → 2.36 | 17.68 → 5.34 | 2.44 → 0.60 |
| Volley, one shared contact | 48 | 5.47 → 2.41 | 17.68 → 6.66 | 2.44 → 0.45 |
| Volley, combined | 48 | 5.47 → 1.98 | 17.68 → 4.96 | 2.44 → 0.28 |
| Net, hitter only | 47 | 18.34 → 4.60 | 48.12 → 11.98 | 2.43 → 0.59 |
| Net, plane only | 46 | 17.69 → 2.76 | 48.32 → 15.02 | 2.50 → 0.41 |
| Net, combined | 43 | 17.51 → 3.19 | 47.16 → 10.42 | 2.26 → 0.25 |

[Simulation rows](results/sim.csv) use seed 731, 2 px image noise, 0.9 m
per-axis player error, a simulated neighboring endpoint with 0.2 m noise per
axis, 20 ms timing noise clipped at 40 ms, and minimum duration 120 ms.
The simulator shares the solver's force law and assumes correct event types
and player identities. The neighbor is a noisy position with assumed velocity.
These optimistic conditions do not establish real net speed accuracy.

[Saved replay diagnostics](results/replay.jsonl) use the four v2 exports
without pose streams. Three of five detected net cases returned estimates.
B2's first serve lacks a retained hit and G2's opening return lacks a net
event. Neither can be recovered by this downstream solver alone.

## Reproduce

Use an empty working directory with this checkout on PYTHONPATH and the
[CalTennis reference](../caltennis/README.md), dataset, YOLO11m-pose weights,
release shot binary and [targeted-calibrated checkpoint](../caltennis/targeted.md).
Use absolute paths. Output files must be fresh.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
pkg=benchmarks.trajectory.one_arc
for split in validation test; do
    "$bin" infer-real-physics "$model" "$ref/$split-inputs.jsonl" "$split.jsonl"
done
python -m "$pkg.contacts" "$ref" "$dataset" "$weights"
python -m "$pkg.evaluate" "$ref"
python -m "$pkg.censored" "$ref" "$bin" "$model"
python -m "$pkg.simulated" "$ref" "$bin" "$model"
python -m "$pkg.replay" "$replay_data" "$bin" "$model" > replay.jsonl
```

# One airborne arc with contact constraints

Add `--one-arc` to `python -m snufspin.rally_pipeline` to run the
[Rust second pass](../../../rust/shot-model/src/one_arc_ode.rs) and write
`one-arc.jsonl`. The ordinary physics output and overlay retain the selected
Stage 2 result. Rebuild the release binary before replay.

## Combined Rust and SciPy fit

The eight flight variables are initial position, velocity, topspin and sidespin.
A quadratic through the spline samples initializes position and velocity.
The same RK4 and 0.05/s spin decay as the two-arc solver predict pixels.
The objective uses vector Huber loss (2 px scale, transition at 5 px),
neural range nearest midflight (4 m) and neural spin (100 rad/s per axis).
Restore SciPy's weak position (4 m) and velocity (15 m/s) penalties
around the quadratic seed with soft-L1 tails. These correlated spline and
neural priors stabilize the fit without supplying independent depth evidence.
Require at least 70% of observations within 8 px.

Each contact has a time correction with a 25 ms standard deviation and
a ±75 ms bound. In `time_offsets_s`, racket corrections follow input order
and the net correction comes last. The net cannot precede the last pixel.
The spin covariance includes timing uncertainty and excludes spline,
neural, clearance and wrist priors.

* Replay requires at least two visible, unclipped ankle locations on the
  assigned track within ±80 ms, with under 1.5 m spread per axis. Use
  their median with a 0.9 m Huber scale. Soft contact heights span
  0.3–1.8 m or 2.1–3.2 m for overheads. Only use a connected opponent
  for the receiver and skip seeds with a detected bounce. A supported
  two-arc neighbor supplies position plus velocity times the clock correction.
  Reject endpoints over 3 m from the player or 1 m from the neighbor.
* A net stop determines launch X by translation, with a height penalty
  and rejection outside 0–1.07 m. Other crossings use a one-sided
  clearance penalty below 0.914 m, interpolated between samples.
* With a grounded hitter, use shoulder-relative wrist displacement in
  body heights across contact. Above +0.15 or below −0.15 gives a
  150 ± 100 or −120 ± 80 rad/s prior. Below 0.06 in magnitude gives
  0 ± 60. Skip overheads and ambiguous motion. These thresholds are
  heuristic. Spin reporting excludes the neural, wrist and clearance
  penalties from the covariance calculation. The existing gates require
  sigma below 100 rad/s for class and 40 for RPM. No one-arc calibration
  or independent spin labels are available.

### One-arc differentiation and spin prior

Use a forward difference step of `1e-8 * (1 + abs(x))` for one-arc
optimization. The earlier `1e-5` step can bias the Jacobian enough to shift
speed along weakly constrained directions. The covariance calculation
continues to use central differences. A separate build with the smaller
step for two arcs still saturated at −2,000 RPM on B2 shots 2, 4, 9 and 12.
The two-arc default stays at `1e-5`.

Use soft-L1 for the two neural spin residuals on flights without endpoints.
On [40 validation views](results/refined-validation.csv) with cached seeds
without midpoint depth, mean absolute error went from 6.842 to 6.802 with
the derivative change, then to 6.766 km/h with soft-L1. Median 3D RMSE
went from 1.219 to 1.166 m. Applying soft-L1 to anchored flights lost
two simulated net cases to the pixel support check. Keeping the quadratic
prior for all anchored flights retained [48/48 volleys and 47/48 net stops](results/refined-timing.csv).
In this simulation the resulting median errors were 2.24 and 3.02 km/h.

[Updated frozen test](results/refined.csv) accepted 78/80 unanchored views.
The 77 shared successes below use absolute speed errors in km/h.
These are repeated comparisons on the same test recordings.

| Method | Median | P90 | Mean |
| --- | ---: | ---: | ---: |
| SciPy | 4.52 | 15.11 | 6.60 |
| Rust at b01693a | 4.76 | 14.38 | 6.65 |
| Smaller step only | 4.71 | 14.38 | 6.56 |
| Smaller step and robust spin prior | 4.71 | 14.01 | 6.47 |

The frozen benchmark requests `audit_speed` on the unanchored arm.
Differentiate mean speed over the scored timestamps and propagate the
local fit covariance through that gradient. Without the spline, depth,
spin and clearance penalties, median speed sigma reached 89 km/h on
validation. With those penalties it fell to 10.1 km/h. Regularized ±1σ
covered 27/40 validation and 54/77 test views with finite estimates, but
Spearman correlation with absolute error was −0.14 and +0.27 respectively.
One accepted test view lacked an estimate. Keep both columns diagnostic
only. Replay does not use these values to rank shots or show confidence.

### Comparison at b01693a

[Full test results](results/merged.csv) use the same 80 frozen views.
Speed errors below are absolute km/h. Restricting to the 77 successes
shared by all three refiners avoids comparing different rejection sets.

| Method | Median | P90 | Mean |
| --- | ---: | ---: | ---: |
| Spline | 6.41 | 16.12 | 7.88 |
| SciPy | 4.52 | 15.11 | 6.60 |
| Original Rust | 5.35 | 16.68 | 7.83 |
| Combined Rust | 4.76 | 14.38 | 6.65 |

On its own 78 accepted views the combined fit returned 4.78 median,
14.34 P90 and 1.46 m median path RMSE. It abstained on spin 76 times,
gave two coarse classes and no RPM. Three views had grounded players.
One failed the contact check and the other two are the same physical
shot. The test recordings have already been used for earlier comparisons.

For objective selection, [40 cached validation views](results/merged-validation.csv)
used the targeted checkpoint predictions without the optional neural midpoint.
Keeping pixel Huber and adding both spline priors reduced median error from
7.23 to 4.94 and P90 from 26.55 to 12.68. Velocity alone reached 5.73
median. Switching to componentwise soft-L1 pixels with both priors gave
5.92. SciPy reached 4.89. These are unanchored flights, so timing cannot
explain these differences.

[Timing comparison](results/timing.csv) uses seed 731 and the original
combined simulated contacts. The fixed column is the original Rust fit.
The locked column uses the new fit with timing corrections disabled.
On 45 paired volleys, allowing clock movement reduced median error from
3.08 to 2.15 and increased coverage from 45 to 48 of 48. On 45 paired
net stops it raised median error from 2.14 to 2.92 while lowering P90
from 10.55 to 9.92 and increasing coverage from 45 to 47 of 48.
These simulations assume correct contact types and a shared force law.

Replaying B2-0019 without poses gave 62.78 km/h at (11.885, 5.670, 0.777) m
with an 8 ms net adjustment. Topspin sigma rose from 34.5 to 45.7 rad/s
and the report withheld RPM. No independent speed or spin label exists here.

### Original fixed-time Rust benchmark at 83af7b8

[All 80 rows](results/rk4.csv) use the original IDs, checkpoint and stereo
scoring intervals. Errors are absolute km/h. Pure RK4 excludes net clearance.
Enabling clearance changed no accepted speeds here. Both Rust failures
were views of mar06-962520, one for pixel support and one for height.

| Paired views | Method | Median | P90 |
| --- | --- | ---: | ---: |
| 78 Rust successes | Spline | 6.38 | 16.10 |
| 78 Rust successes | Pure RK4 | 5.40 | 16.64 |
| 78 Rust successes | RK4 with available ankles | 5.40 | 16.64 |
| 77 common successes | Spline | 6.41 | 16.12 |
| 77 common successes | Previous SciPy | 4.52 | 15.11 |
| 77 common successes | Rust | 5.35 | 16.68 |

The Rust median 3D RMSE was 1.47 m before anchors and 1.45 m with
anchors. Unanchored Rust abstained on spin 75 times and returned three
classes and zero RPM readings. The solver comparisons change the priors
and optimization as well as the integration method.

[YOLO11m-pose detections](results/grounded.json) use the previous stereo
proxy times, a unique same-side ankle pair per frame, and the same
median and spread checks as replay. The 200 ms support limit left three
hitter views of two shots, no receivers. All three improved over free
RK4 (median 4.95 to 2.23 km/h, spline 3.26), though one still missed by
11.00 km/h. The other 77 reuse the free fit. The frozen arm assumes
ordinary contact height and omits neighbors and wrist cues. This small
proxy sample cannot validate the two-player or wrist hypotheses.

### B2 sensitivity

[Shot-level results](results/surface.csv) use v2 B2 shots 2, 4, 9 and 12.
All four hit −2,000 RPM in every arm, including forward sigma 2.8 m/s,
friction 0.8, tangential restitution 0.2, all three together, and an
extreme 100 m/s forward sigma. Relaxing this residual alone is insufficient.
Keep the default 1.8 m/s and withhold boundary spin in normal replay.
On B2-0019 with a neighboring two-arc position and no player stream,
the net fit gave 65.02 km/h and (11.885, 5.692, 0.815) m at termination.
This checks geometry only.

### Reproduce the Rust comparisons

Use the fe4a989 reference directory, targeted-calibrated checkpoint,
v2 replay export and YOLO weights described below. Set PYTHONPATH to the
checkout. Run in a fresh directory with absolute paths.

```bash
pkg=benchmarks.trajectory.one_arc
"$bin" infer-real-physics "$model" "$ref/test-inputs.jsonl" seeds.jsonl --one-arc-seed
python -m "$pkg.grounded" "$ref" "$dataset" "$weights"
python -m "$pkg.frozen" "$bin" "$ref" seeds.jsonl grounded.json > refined.csv
python -m "$pkg.frozen" "$bin" "$ref" "$cached_validation_predictions" grounded.json validation > refined-validation.csv
python -m "$pkg.timing" "$bin" "$ref" "$model" "$binary_at_83af7b8" > refined-timing.csv
python -m "$pkg.surface" "$bin" "$model" "$replay_data/b2/shots.jsonl" > surface.csv
python -m "$pkg.replay" "$replay_data" "$bin" "$model" > replay-rust.jsonl
```

## Original SciPy experiment at f4fbb91

The following results and commands refer to the original commit.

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

# Two-arc reconstruction benchmark

The experiment starts from `5e6892a` and the frozen `c-physical` ray-depth checkpoint. It tests whether rebound pixels can correct the landing of the incoming Magnus spline. The Python benchmark uses the same gravity-and-quadratic-drag rebound in every arm.

| Fit | Incoming arc | Rebound |
| --- | --- | --- |
| Frozen | Existing predicted-spin Magnus fit with the soft contact-height term | — |
| Independent | Hard contact height at the marked time | Fits its own contact XY and impact velocity |
| Locked | Frozen fit | Fits impact velocity from the frozen XY at the marked time |
| Shared | Refits the spline to a single contact at 3.3 cm | Shares contact XY and time, with its own impact velocity |

The shared fit runs twice, starting from the frozen landing and from the outgoing pixels extrapolated to the court plane. It chooses by objective value. A separation beyond 25 cm with per-arc pixel RMS gaps below 0.25 px and objective-cost gap below 0.5 flags optimizer ambiguity. With jittered marks, contact can move within ±1.5 frames. The last supported incoming detection and first selected rebound detection narrow that interval. A timing-only control refits the hard-height incoming spline at the shared fit's final time, using the incoming fit objective and no outgoing pixel term.

## Export and scoring

The exporter preserves the existing shot IDs, split, estimated camera, incoming detections, confidence, and frozen controls. It projects the original AD rebound in the existing rendering camera at 59.94 Hz. Counts refer to actual simulated pixel observations. The first 50, 100, and 150 ms windows are measured from the supplied bounce mark. The full window ends at the next recorded bounce or the end of the original samples. The outgoing selector ports the pilot WASB local line and frame-continuity gate. At 50 ms it can use three detections over 25 ms. Full tracks extend the local gate through overlapping windows. The wrong-track condition replaces a contiguous group with one smooth seeded distractor, and the paired score uses the same shots and cameras where that group intersects the tested window.

The separate reference files contain true contact time and XY, time-indexed 3D samples, and one-sided limits of velocity and recorded rotation. Those limits use airborne samples about 4–40 ms from contact and exclude the plane-crossing and simulator-impact intervals. The fitter receives camera geometry, incoming checkpoint outputs, marks, and 2D observations. The scorer uses the reference for path, radial depth rate, average speed, impact velocity and speed, and landing error. It scores incoming paths on the frozen spline's supported frames and outgoing paths on identical observed times across arms. Threshold percentages use the median change across a shot's camera views. A failed shared fit contributes zero change when counting fallback. Fit coverage in the score tables refers to views that pass the fit's checks.

## Results

The current shared fitter, like its Rust counterpart, now optimizes rebound velocity in the incoming impact frame with a nonnegative horizontal forward component and a free lateral component. Accepted fits require forward speed above 0.02 m/s; backward or zero-forward solutions fall back to incoming-only. Independent and locked benchmark arms remain unchanged. The archived results below predate this constraint and have not been rerun with it.

The shared objective now includes a zero-turn prior, `atan2(v_left, v_forward + 0.001) / radians(8)`, selected in the [matched AD validation pilot](window-audit.md). It favors the incoming heading without equating impact speeds or imposing an 8° angle cap. The Python audit exposes the proposed velocity-ratio bounds separately through `BouncePolicy`; these remain experimental. Explicit 300/450/600 ms windows extend the short selector in overlapping blocks and accept an exclusive observed event boundary. Inputs must already represent a single rebound flight when no boundary is supplied. The archived results below predate these changes.

The export retained **5,113 physical shots and 15,339 camera views** across train, validation and test. We ran exact-time validation on 2,209 views before the held-out run. The held-out set contained 2,179 eligible views of 742 physical shots. Masking every outgoing detection reproduced the existing predicted-spin Magnus fit on every eligible view. The incoming path RMSE and speed error matched the archived 0.733075 m and 2.382454 km/h medians, as well as their 90th percentiles. [Archived incoming baseline](../bounce-plane/magnus-weight.json)

**With a clean 150 ms rebound and a jittered bounce mark, 24.1% of shots improved by more than 25 cm and 3.1% worsened by more than 25 cm.** Among shots with a view that initially missed by at least 1 m, 52.8% improved by more than 25 cm and 1.6% worsened by that amount. For views that initially landed within 25 cm, 22.1% of shots worsened by more than 25 cm. Those error groups use withheld XY and can overlap across camera views of the same shot.

| Mark and clean window | Median detections | Accepted shared views | Shots improved >25 cm | Shots worsened >25 cm |
| --- | ---: | ---: | ---: | ---: |
| Exact, 50 ms | 3 | 529 / 2,179 | 2.6% | 0.1% |
| Exact, 100 ms | 6 | 1,252 / 2,179 | 3.9% | 2.4% |
| Exact, 150 ms | 9 | 1,794 / 2,179 | 9.0% | 5.0% |
| Exact, full | 64 | 1,015 / 2,179 | 5.3% | 7.3% |
| Jittered, 50 ms | 2 | 0 / 2,179 | 0.0% | 0.0% |
| Jittered, 100 ms | 5 | 1,284 / 2,179 | 14.2% | 1.5% |
| Jittered, 150 ms | 8 | 1,760 / 2,179 | 24.1% | 3.1% |
| Jittered, full | 63 | 1,159 / 2,179 | 13.7% | 4.9% |

At 150 ms with jitter, the per-view landing-error change percentiles were −0.60, −0.31, −0.03, +0.03, and +0.22 m at p10, p25, p50, p75, and p90. The fraction of shots with a >25 cm improvement rose from 13.1% within half a frame of the true time to 42.5% beyond one frame. After giving the incoming-only control the joint fit's time, shared refinement still produced a median improvement of 1.8 cm across accepted shots, with 12.6% improving and 5.5% worsening by more than 25 cm. At exact time the same control had a median cost of 4.1 cm across accepted shots. The larger gains under jitter include a substantial timing contribution.

On the 324 shots with paired clean and corrupted 150 ms jittered views, the >25 cm improvement rate fell from 35.5% to 19.1% under corruption. The corresponding worsening rates were 9.9% and 7.1%. Selection kept a median of eight points on the overall clean condition and five with corruption. In the full window the wrong-track selector kept a median of 26 detections versus 63 for clean, so full-window comparisons also change the track span the fitter sees. Among the 1,760 accepted clean 150 ms jittered fits, 138 hit a timing boundary within 0.2 ms. Both initializations converged in these 1,760 views and none met the defined ambiguity threshold. Agreement between two starts is a limited stability diagnostic.

Median errors on the 1,532 common accepted views at 150 ms with clean detections and jitter:

| Fit | Incoming landing (m) | Incoming path (m) | Incoming depth rate (m/s) | Incoming average speed (km/h) | Outgoing path (m) | Outgoing average speed (km/h) | Outgoing impact speed (km/h) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 0.500 | 0.702 | 0.632 | 2.40 | — | — | — |
| Independent | 0.514 | 0.704 | 0.678 | 2.43 | 0.670 | 3.12 | 3.24 |
| Locked | 0.500 | 0.702 | 0.632 | 2.40 | 1.447 | 31.71 | 34.03 |
| Shared | 0.366 | 0.634 | 0.631 | 2.17 | 1.117 | 24.77 | 26.23 |

The independent contact estimates differed by a median of 0.724 m on this subset. Moving the shared landing reduced the speed error inherited from the locked point, while the independent rebound had much lower outgoing speed error. Clean full-window fits supported a more accurate outgoing speed estimate where all arms fit, with a 1.46 km/h shared median impact-speed error on 970 matched jittered views. Shared coverage fell to 53.2%. The results support a short rebound as evidence for revising landing and a separate support decision for outgoing speed. They leave the Rust model and classifier comparison for the next milestones.

### Spin convention and stereo marks

Across 3,575 training shots, the signed cosine between recorded-spin Magnus direction and measured transverse acceleration was −0.802 for +X travel and −0.734 for −X. The angular impulse and recorded spin change agreed in sign, with cosines +0.834 and +0.858. The benchmark uses the recorded paths. Synthetic rebound-to-spin supervision remains experimental while that conflict is unresolved.

The March 9 review added 50 withheld SW and SE ball centers across three clips. Eight stereo pairs passed the existing triangulation gate at the nominal synchronization offset. Only three pairs on mar9-04 remained common under ±8.3 ms clock shifts, spanning 33.4 ms. Eight candidate pairs on mar9-02 exceeded the 8 px reprojection limit. These marks start a real-video reference and leave real rebound velocity and landing accuracy unvalidated. [Outgoing stereo marks](mar9-outgoing-marks.json)

Both rebound regression tests passed. The full Python suite on sc4 passed 31 of 33 tests. The two overlay frame-timing failures also reproduced at the unmodified `5e6892a` base.

## Reproduce on sc4

Use the original AD manifests and existing frozen dumps from the bounce-plane Magnus benchmark. To include training observations, generate a dump with the same binary, checkpoint, and evaluation settings and pass it alongside validation and test.

```bash
root="$HOME/Projects/snufspin-physical.k31SCi"
py="$HOME/Projects/snufspin-bench/.venv/bin/python"
export OPENBLAS_NUM_THREADS=1

"$py" -m benchmarks.trajectory.export_shot_model two-arc examples \
  --shots "$root/data/shots.jsonl" \
  --samples "$root/data/ad-range-960/sample.txt" \
    "$HOME/Projects/snufspin-bench/data/ad-range-v1/sample.txt" \
    "$HOME/Projects/snufspin-bench/data/ad-lob-tail/sample.txt" \
  --dump "$root/runs/magnus/validation.jsonl" "$root/runs/magnus/test.jsonl"

"$py" -m benchmarks.trajectory.two_arc.benchmark examples validation \
  --split validation --clocks exact --workers 24
"$py" -m benchmarks.trajectory.two_arc.benchmark examples test \
  --split test --workers 24
"$py" -m benchmarks.trajectory.two_arc.decision_plot test/views.jsonl test/landing-decision.png
"$py" -m benchmarks.trajectory.two_arc.outgoing_stereo \
  benchmarks/trajectory/two_arc/mar9-outgoing-marks.json stereo.json
```

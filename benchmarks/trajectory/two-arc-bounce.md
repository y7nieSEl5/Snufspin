# Post-bounce WASB and joint bounce fitting

**Fourteen of 15 reviewed flights had a usable outgoing WASB run.** The free-time two-arc fit reduced incoming 3D position error on all ten configurations scored alongside gravity alone. It reduced incoming speed error on four of those ten. The four speed gains came from Mar 9–04, where the solution put impact at the edge of the timing window and estimated an outgoing speed of 306–367 km/h from an incoming speed near 71 km/h at impact. Those solutions are physically implausible.

## Outgoing evidence and fallback

Inspected the decoded frames from each reviewed bounce through the exposure nearest 0.15 s later. The window included nine post-bounce frames per shot. The selector retained a short moving image-space run with at least four observations over 45 ms, allowing one missing frame between adjacent retained detections. It used measured WASB pixels for this audit. The JSON stores every measured point in the window, its actual timestamp offset, and the retained frames. Four of 114 detections fell outside the selected runs.

| Shot | Measured / usable | Retained frames |
| --- | ---: | --- |
| Mar 4–01 | 6 / 6 | 2070–2075 |
| Mar 4–02 | 8 / 7 | 2751–2756, 2758 |
| Mar 4–03 | 6 / 6 | 2830–2835 |
| Mar 4–04 | 0 / 0 | — |
| Mar 4–05 | 7 / 7 | 3123–3128, 3130 |
| Oct 2–01 | 9 / 9 | 424–432 |
| Oct 2–02 | 9 / 9 | 896–904 |
| Oct 2–03 | 9 / 9 | 1855–1863 |
| Oct 2–04 | 9 / 8 | 2413–2416, 2418–2421 |
| Oct 2–05 | 9 / 9 | 3156–3164 |
| Mar 9–01 | 6 / 6 | 106–110, 112 |
| Mar 9–02 | 9 / 9 | 984–992 |
| Mar 9–03 | 9 / 8 | 1082–1087, 1089–1090 |
| Mar 9–04 | 9 / 8 | 2137–2144 |
| Mar 9–05 | 9 / 9 | 2235–2243 |

Mar 4–04 has a visible rebound and zero measured post-bounce positions. The application returned its gravity-only speed on both calibrations. With free time and WASB input, each calibration used the fallback on three shots. It returned a speed for Mar 4–04; Oct 2–04 and Mar 9–02 stayed unresolved after fallback. With fixed time, the supplied calibration attempted fallback on two shots and recovered one speed. The estimated calibration attempted fallback on three shots and recovered two speeds.

## Stereo scores on frozen incoming frames

The reference uses the original 26 [stereo samples](mar9-stereo.md). All methods for a shot use its identical incoming frames. Mar 9–02 uses 11 samples from SW frames 949–975. Mar 9–03 uses eight from 1031–1077. Mar 9–04 uses seven from 2080–2130. The fit uses SW pixels only. The reviewed bounce location and all SE evidence are held out.

Both two-arc conditions use the same incoming inliers and outgoing run with separate velocities and a shared contact at 3.3 cm. The seed comes from the tracker pixel at the marked frame or the outgoing run extrapolated back to that frame. The free variant allows a continuous time between adjacent exposures. Hand-picked observations replace only the incoming WASB points. Both conditions still use the same measured outgoing WASB evidence. Each score is **3D RMSE in meters / signed average speed error in km/h**. A dash means the fit was unresolved. An asterisk marks a solution at the limit of its time window.

| Shot | SW camera and incoming points | Gravity only | One arc, fixed time | Two arcs, fixed time | Two arcs, free time |
| --- | --- | ---: | ---: | ---: | ---: |
| Mar 9–02 | Supplied, WASB | — | — | 1.22 / −9.75 | — |
| Mar 9–02 | Estimated, WASB | — | — | 0.88 / −8.55 | — |
| Mar 9–02 | Supplied, hand-picked | 1.70 / −2.49 | — | — | 1.11 / −8.92 |
| Mar 9–02 | Estimated, hand-picked | 1.22 / −3.57 | 0.79 / −8.22 | 0.81 / −8.43 | 0.81 / −7.88 |
| Mar 9–03 | Supplied, WASB | 2.80 / −0.01 | 1.98 / +4.74 | 2.05 / +4.24 | 2.45 / +1.92 |
| Mar 9–03 | Estimated, WASB | 3.12 / −2.19 | 1.51 / +7.83 | 1.58 / +7.06 | 2.26 / +2.45 |
| Mar 9–03 | Supplied, hand-picked | 2.74 / +0.14 | 2.06 / +3.99 | 2.24 / +2.90 | 2.30 / +2.63 |
| Mar 9–03 | Estimated, hand-picked | 3.06 / −2.03 | 1.65 / +6.19 | 1.83 / +4.82 | 1.85 / +4.85 |
| Mar 9–04 | Supplied, WASB | 2.19 / −1.46 | 1.34 / +3.38 | 1.44 / +2.72 | 1.98 / −0.29\* |
| Mar 9–04 | Estimated, WASB | 2.39 / −3.38 | — | — | 1.76 / +0.03\* |
| Mar 9–04 | Supplied, hand-picked | 2.24 / −1.71 | 1.52 / +2.21 | 1.92 / −0.02 | 1.96 / −0.19\* |
| Mar 9–04 | Estimated, hand-picked | 2.44 / −3.63 | — | — | 1.72 / +0.25\* |

### What changed the error

| Paired comparison | Scored pairs | Median absolute speed error | Speed improved | Median 3D RMSE | Position improved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Add outgoing points at fixed time | 7 | 4.74 → 4.24 km/h | 6/7 | 1.52 → 1.83 m | 0/7 |
| Free the contact time with the same points | 7 | 4.24 → 2.45 km/h | 5/7 | 1.83 → 1.98 m | 0/7 |
| Replace gravity alone with the free two-arc fit | 10 | 2.11 → 2.18 km/h | 4/10 | 2.41 → 1.91 m | 10/10 |

Each row uses only configurations available under both conditions in that row. The free fit’s Mar 9–04 results illustrate weak outgoing depth support. The joint optimizer can match the short image-space arc by moving the contact time and stretching the outgoing trajectory. Close incoming speed agreement on that shot gives insufficient evidence to use the free-time model for speed reporting. The option remains explicit in the CLI.

## Reproduce

From the evaluation checkout, with the existing pilot media and calibration sidecars in place, run the original stereo benchmark and then the four-condition comparison.

```bash
.venv/bin/python -m benchmarks.trajectory.run_stereo \
  benchmarks/trajectory/mar9-stereo-marks.json --output outputs/trajectory-stereo/mar9/results.json
.venv/bin/python -m benchmarks.trajectory.run_two_arc_pilot \
  --output outputs/two-arc-results.json
.venv/bin/python -m unittest discover -s tests
```

The synthetic tests recover a known contact 7 ms after the reviewed frame and check both impact velocities, outgoing tracker support, and the gravity-only fallback. The real benchmark reproduced the same JSON byte for byte on two runs.

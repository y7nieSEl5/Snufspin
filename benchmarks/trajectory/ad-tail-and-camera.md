# AD spline tails and one-camera recovery

Four controls remain the default for the groundstroke, serve, short, smash and volley groups in this sample. Lobs are the exception. Five controls substantially reduced their 3D fitting error, and six were the smallest tested spline that cleared the 5 cm p95 path target on the supplemental lob sample. The camera benchmark carries all three spline sizes alongside gravity and drag.

## 1. True-3D tails by shot type

The original 403 AD test flights use the same dense pre-bounce scoring interval as the [representation benchmark](ad-representations.md). This follow-up applies its existing error targets at the per-group 95th percentile. The path target is 0.05 m and the absolute average-speed target is 1 km/h. The supplemental sample uses 24 additional one-MiB ranges around two previously identified lob sections of the same archive, all fetched on sc4. It contains 133 in-court lobs, with 67 traveling close to far and 66 traveling far to close. Its IDs are disjoint from both original splits. It is a targeted check of the lob result. [Archive offsets](ad-lob-offsets.txt)

The entries show **p95 path RMSE in meters / p95 absolute average-speed error in km/h**.

| Cohort | Shots | Four controls | Five controls | Six controls |
| --- | ---: | ---: | ---: | ---: |
| Groundstroke | 94 | 0.029 / 0.164 | 0.008 / 0.100 | 0.002 / 0.028 |
| Serve | 219 | 0.023 / 0.142 | 0.009 / 0.121 | 0.004 / 0.028 |
| Short | 36 | 0.018 / 0.154 | 0.005 / 0.046 | 0.001 / 0.013 |
| Smash | 11 | 0.016 / 0.068 | 0.003 / 0.059 | 0.001 / 0.014 |
| Volley | 34 | 0.016 / 0.096 | 0.005 / 0.033 | 0.001 / 0.010 |
| Lob, original test | 9 | **0.089 / 0.619** | 0.049 / 0.220 | 0.017 / 0.138 |
| Lob, supplemental | 133 | **0.119 / 0.554** | **0.067 / 0.256** | 0.023 / 0.178 |

On the 133 additional lobs, four controls missed the 5 cm path target on 54 shots. Five brought 38 of those shots under the target and left 16 above it. Six brought all 133 under it. Both directions showed the same pattern. The worst supplemental lob reached 14.3 m in height and lasted 3.57 s. Its path RMSE fell from 20.2 cm with four controls to 9.1 cm with five and 3.2 cm with six.

The worst original short shot reached 21.6 cm path error and 0.758 km/h speed error with four controls. Its recorded vertical velocity changed from −3.83 to +3.77 m/s in 16 ms at the net plane. The single serve that exceeded 5 cm had 6.6 cm path error. It also changed velocity sharply crossing the net plane, at about 1.07 m ball-center height. Both are consistent with net contact, and both remain in the scores. The worst serve by average-speed error was a different shot at 0.362 km/h.

## 2. Matched one-camera recovery

The published Oct 2 N phone camera renders the 59.94 FPS observations. All fits then use the same saved GeoCalib and court-line camera estimate. Its court labels are rotated 180° to match the reference court orientation. The aligned camera centers differ by 0.113 m. Projecting the true test paths through the estimated camera introduces 3.55 px median and 4.79 px p95 image RMSE before fitting. [Reference camera and WASB gap patterns](ad-phone-inputs.json) · [Estimated camera and wrong-track patterns](ad-camera-stress-inputs.json)

Every candidate receives the same pixel array and timestamps in each trial. For the metric comparison, all candidates receive the same exact bounce time and 3.3 cm height. The bounce pixel and the 3D path are withheld from fitting. All use the same soft-L1 reprojection loss with an 8 px scale. The experiment also runs drag without the bounce as a pixels-only control. Free splines have arbitrary metric scale with a single camera. Scaling their control points about the optical center preserves every projection, including any gaps, while scaling the recovered speed.

The four observation conditions are clean, measured contiguous gaps, those same gaps plus a hand-like latch, and those same gaps plus a far-off latch. Each stress trial attempts one contiguous distractor lasting about 67 ms. It reuses the observed distractor’s pixel motion and starts at an offset measured in the WASB audit. Placement and optional image-axis reflections keep the whole distractor inside the frame. The same retained samples are used in the three gapped conditions. This is a controlled exposure to wrong tracks. The selected WASB examples provide offset sizes and durations. [WASB audit](../tracking/wasb-audit.md)

### Original 403 test shots

Each cell gives **numerically solved shots**, followed by median **3D path RMSE (m) / absolute average-speed error (km/h) / velocity-vector RMSE (m/s)** for those shots.

| Observations | Drag with bounce | Four controls with bounce | Five controls with bounce | Six controls with bounce |
| --- | ---: | ---: | ---: | ---: |
| Clean | **360** · 1.82 / 6.35 / 2.41 | **400** · 4.69 / 20.37 / 9.80 | **386** · 4.57 / 18.83 / 9.78 | **386** · 4.63 / 19.97 / 9.90 |
| Gaps | **359** · 1.85 / 6.60 / 2.41 | **397** · 4.75 / 20.47 / 9.88 | **381** · 4.66 / 18.73 / 9.97 | **379** · 4.69 / 20.05 / 10.03 |
| Gaps and hand-like latch | **359** · 1.79 / 7.47 / 2.57 | **357** · 12.01 / 35.98 / 27.09 | **192** · 14.88 / 68.87 / 45.90 | **223** · 18.07 / 141.98 / 76.90 |
| Gaps and far-off latch | **321** · 1.96 / 7.40 / 2.64 | **279** · 10.53 / 32.13 / 23.67 | **181** · 14.28 / 39.14 / 39.25 | **133** · 15.31 / 44.62 / 41.60 |

The gap template removed a median 6.35% of phone frames. The hand-like latch was placed in 396 of 403 trials with 29 px median displacement. The far-off latch was placed in 402 trials with 802 px median displacement. When the four-frame distractor could not be placed, the trial retained the gaps-only observations and is included in the table with an unplaced flag. A numerical solution establishes finite predictions and positive camera depth. Path errors above 100 m and implausible speeds were left in the scores.

On the 91 shots solved by all four fits both with gaps alone and with a placed hand-like latch, the four-control spline’s median path error grew from 4.92 to 12.01 m. Five grew from 4.88 to 15.20 m and six from 4.88 to 17.22 m. Drag with bounce moved from 2.38 to 2.42 m. These paired results control for the change in solved-shot mix. The far-off latch had only 45 such paired shots and caused more failures. Its spline medians also rose on that common set.

### Supplemental 133 lobs

| Observations | Drag with bounce | Four controls with bounce | Five controls with bounce | Six controls with bounce |
| --- | ---: | ---: | ---: | ---: |
| Clean | **132** · 1.89 / 3.82 / 1.36 | **125** · 7.45 / 8.31 / 6.58 | **117** · 5.48 / 7.90 / 5.65 | **118** · 7.24 / 9.53 / 6.71 |
| Gaps | **132** · 1.92 / 3.93 / 1.39 | **125** · 7.52 / 8.20 / 6.64 | **116** · 5.80 / 7.13 / 5.62 | **117** · 7.20 / 9.42 / 6.75 |
| Gaps and hand-like latch | **127** · 1.99 / 3.81 / 1.34 | **126** · 12.82 / 19.66 / 11.45 | **81** · 14.21 / 19.53 / 12.55 | **64** · 16.10 / 19.83 / 13.07 |
| Gaps and far-off latch | **122** · 2.03 / 4.24 / 1.49 | **105** · 13.41 / 18.98 / 13.29 | **71** · 16.66 / 21.60 / 12.85 | **45** · 18.44 / 51.74 / 28.70 |

Lob masks removed a median 2.38% of phone frames. The hand-like and far-off latches were placed in 115 and 133 trials respectively. Five controls improved clean lob recovery over four on the 114 common solved shots, with median path error decreasing from 7.43 to 5.46 m. Six gave 7.13 m on those same shots. For the far-off latch, 27 lobs had all four solutions in both gapped conditions. The six-control path median rose from 6.74 to 19.08 m across those pairs.

Drag using pixels alone solved 384 clean original shots and yielded 4.18 m path and 13.21 km/h speed median errors. On the clean supplemental lobs it solved 130 and yielded 1.62 m and 2.73 km/h. The exact bounce constraint improved the mixed original group. On these lobs it increased the median errors, so the effect of the bounce constraint depends on the motion and the fit.

### Representation decision

Use four controls for the general 3D target and six for lobs when the 5 cm p95 path target applies. Five is useful as an intermediate comparison for lobs. Increasing spline flexibility improved the fit to known 3D and made direct pixel fitting more sensitive to wrong tracks. Even the clean runs had meter-scale spline errors. On the original clean test, the six-control fit’s median pixel RMSE was below 0.001 px alongside 4.63 m median path error. A learned metric depth prior or another metric observation would be needed before treating those projected fits as reliable 3D targets. Drag with the same bounce constraint was the stronger direct-fit baseline in the wrong-track tests.

## Reproduce on sc4

From the benchmark checkout with the original AD sample and oracle results available, run:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.trajectory.sample_ad data/ad-lob-tail \
  --offsets benchmarks/trajectory/ad-lob-offsets.txt --stroke lob
python -m benchmarks.trajectory.ad_tail_audit results/ad-oracle.json \
  data/ad-lob-tail/sample.txt results/ad-tail-audit.json
python -m benchmarks.trajectory.ad_camera_stress data/ad-range-v1/sample.txt \
  results/ad-oracle.json data/ad-lob-tail/sample.txt results/ad-tail-audit.json \
  results/ad-camera-stress.json --workers 10
```

The tail audit reproduced identically. Ten representative camera trials reproduced all per-shot scores, corruption placements and failures across all four scenarios. Four spot checks of the original linear-loss recovery reproduced their saved results. The supplemental lob sample and all per-shot camera outputs are stored on sc4.

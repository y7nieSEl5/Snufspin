# Motion and signed speed after the endpoint loss

## Motion dependence

On the 303 clean validation views, the new checkpoint correctly classified 92 approaching views. **87 of those 92 stayed correct** after every detection was replaced by the mean pixel for its view. Eight other approaching views became correct. Timestamps, camera estimates, shot duration and detection count were preserved. The baseline and candidate clean replays reproduced the saved validation reports byte for byte.

| Candidate input | Approaching correct, of 183 | Departing correct, of 120 | Correct among the original 92 approaching hits |
| --- | ---: | ---: | ---: |
| Moving detections | 92 | 110 | 92 |
| Mean pixel | 95 | 98 | 87 |
| Optical center | 103 | 88 | 91 |
| Mean horizontal coordinate, centered vertical coordinate | 102 | 87 | 92 |
| Centered horizontal coordinate, mean vertical coordinate | 100 | 95 | 89 |
| Original pixels in reversed order, original timestamps | 63 | 94 | 55 |
| Optical center and a shared 16-token clock, true duration feature | 56 | 88 | 52 |

Median approaching centroids were 15–19 pixels higher than departing centroids in each camera. Their horizontal offset changed sign between the midpoint and right camera. The optical-center control removed both coordinates as shot-level evidence and retained 91 of 92 gains. In that control, the rule “predict approaching for duration at least one second” agreed with **289 of 303 model predictions**. That agreement is with the model's decisions.

With the same optical-center rays and 16 timestamps for both calls, changing only the encoded duration from 0.75 to 1.25 seconds flipped **101 of 303 views** from departing to approaching. At 0.75 seconds the model predicted departing on all 303. The camera and the decoder's actual time horizon stayed fixed for each view in this intervention. Shot timing carries much of the gain. Reversing the pixels and removing motion on the matched pair show cases where the moving track also affects the launch.

## Opposite-direction replays

At the midpoint camera, the previously rendered held-out shots still both launch in the decreasing-X direction under the new checkpoint. The same is true in the left and right cameras. The table reports the launch X position in m and X velocity in m/s. Full XYZ positions and velocities for all three cameras are in the raw metrics.

| Pair and flight | True X / VX | Baseline X / VX | New X / VX | New with mean pixels X / VX |
| --- | ---: | ---: | ---: | ---: |
| Rendered approaching `5925` | 6.29 / +10.70 | 22.74 / −26.20 | 20.61 / −23.92 | 12.83 / −13.64 |
| Rendered departing `6376` | 13.17 / −8.51 | 22.11 / −26.98 | 17.83 / −22.68 | 12.12 / −15.37 |
| Timestamp-matched approaching `7619` | 3.57 / +21.51 | 19.44 / −16.78 | 0.35 / +22.08 | 4.97 / +13.74 |
| Timestamp-matched departing `9935` | 25.22 / −29.65 | 21.83 / −20.56 | 16.27 / −5.48 | 5.81 / +11.03 |

The timestamp-matched training pair shared the same camera, 76 detection times and 1.266-second duration. The new checkpoint separated the two launch directions on moving tracks. Mean pixels sent both launches toward the camera. Optical-center inputs made the launches identical, at X = 3.08 m and VX = +16.97 m/s. On this pair, the moving track supplies evidence that overcomes the timing preference for the departing shot.

## Where the speed error changed

Signed average-speed error is predicted minus AD speed in km/h. Each subtraction uses the same observed interval for both checkpoints and the AD path. “Regressed” means the baseline got the direction right and the new model got it wrong. Absolute change is paired within each view or flight before taking the median.

| Direction transition | Views | Median signed error, baseline → new | Median absolute error, baseline → new | Median paired absolute change | Views with worse absolute error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 92 | +3.06 → −3.95 | 4.94 → 6.87 | +0.00 | 46/92 |
| Already correct | 110 | −1.71 → −0.53 | 8.08 → 9.40 | +0.52 | 58/110 |
| Still wrong | 91 | +1.01 → −14.17 | 8.49 → 17.31 | +6.39 | 61/91 |
| Regressed | 10 | +4.76 → −2.67 | 4.76 → 5.24 | +0.11 | 5/10 |

For each underlying flight, direction is decided by a majority of its three views, separately for each checkpoint. A flight's signed error is its median signed view error. Its absolute error is the median of its three absolute view errors. Among the 61 approaching flights the new model got zero, one, two or three views right on 26, 5, 3 and 27 flights, respectively.

| Direction transition | Flights | Median signed error, baseline → new | Median absolute error, baseline → new | Median paired absolute change | Flights with worse absolute error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 30 | +3.33 → −3.95 | 4.94 → 9.08 | +0.15 | 16/30 |
| Already correct | 37 | −1.67 → −0.84 | 8.07 → 8.15 | +0.51 | 22/37 |
| Still wrong | 31 | +1.01 → −10.55 | 8.20 → 16.28 | +2.90 | 21/31 |
| Regressed | 3 | +5.11 → −1.40 | 5.11 → 7.28 | +0.70 | 2/3 |

For fixed views, median velocity-vector RMSE fell from 20.05 to 3.10 m/s while the median scalar speed error went from an overestimate to an underestimate. On serve `10902` in the right corner, the baseline went the wrong way at 53.5 km/h. The new model went the right way at 39.9 km/h, against an AD speed of 50.8 km/h. The largest aggregate speed deterioration came from the still-wrong group. It accounted for 70% of the summed increase in absolute error over all views and 76% over the per-flight values. Already-correct flights had nearly equal group medians, with worse absolute error on 22 of 37 individual flights.

## Reproduction on sc4

`runs/start-displacement-motion-audit-timing/` contains `per-view.json` and `summary.json`. The first stores signed speed errors and launch predictions for every view. The second stores each underlying flight's grouped errors. Both checkpoints passed checksum checks, and all four Rust tests passed.

```sh
bin=rust/shot-model/target/release/snufspin-shot
CUDA_VISIBLE_DEVICES=1 "$bin" audit-motion data/shots.jsonl \
  runs/frozen/drag-joint-balanced-64e-step320 \
  runs/ad-pilot-start-displacement-64e/drag-joint \
  MOTION_PER_VIEW.json
python3 -m benchmarks.trajectory.summarize_burn_motion MOTION_PER_VIEW.json MOTION_SUMMARY.json
```

# Targeted launches and sideline cameras

**The camera convention explains most of the apparent gap between the old checkpoints.** On the 58 sideline bounces, switching to the camera's forward axis raised acceptance from 61 to 112 views for mixed and from 46 to 112 for procedural. Retraining on targeted launches raised this to 115. The clearest further improvement came when forecasting the first bounce without seeing it.

## Camera ablation

The [original comparison](scaled.md) used the camera center's X coordinate to choose a half-turn. The two cameras in each session actually fell on the **same** side of the cutoff. All six faced decreasing X. The old rule turned both January 23 and March 3 views and left February 26 alone. The new rule uses the sign of the optical axis along X, breaking an exact tie with Y. It keeps the same court frame as a tripod moves across the net plane while facing the same end.

| Frozen weights and convention | ODE E / W out of 58 each | Incoming RMSE median, m | ODE median, m | Fallback median, m | 100 ms forecast median, m (reports) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed, position | 51 / 10 | 0.386 | 0.108 | 4.603 | 1.139 (113) |
| Mixed, direction | 56 / 56 | 0.118 | 0.116 | 0.683 | 1.148 (116) |
| Procedural, position | 25 / 21 | 4.209 | 0.135 | 5.057 | 4.298 (87) |
| Procedural, direction | 57 / 55 | 0.126 | 0.123 | 2.485 | 0.863 (116) |

Before the change the middle two errors came from ODE fits for mixed and from splines for procedural. The median changed abruptly near 50% coverage. The method-specific medians also changed because the accepted views changed. The remaining comparisons use the direction convention throughout.

## Training and selection

[Generator and training instructions](../../../rust/shot-model/README.md) describe the 12 launch profiles, six stroke labels and three mounts. The new model used zero AD launches, fresh 160×4 weights, seed 731, 48 epochs including three warmup epochs, batch 384 and 2,048 validation examples for epoch selection. The data and schedule changed together. The camera ablation above is the isolated change.

The simulator produced 105,074 training, 22,448 validation and 22,478 test flights. An independent audit checked all 150,000 outcomes against the singles court or diagonal service box. All matched and the largest distance from target was 3.344 mm. Training included 9,536 long and 9,377 wide misses, 35,024 sideline views, 26,268 single arcs, 26,268 30 FPS clips and 19,701 paired clips with extra bounce gaps. The generator sets these proportions by design.

One first-run training label contained two times that rounded to the same float at contact. The restarted run kept the exact contact state, omitted the duplicate exposure and checked strict timestamp ordering before training. Only that training row changed. The batch-128 CUDA gradient check was deterministic with zero masked gradients and maximum finite-difference discrepancy 0.000108.

Training took 27.3 minutes on an A100. Best validation losses in epochs 29–32, 37–40 and 45–48 were 0.2221, 0.2071 and 0.1931. Epoch 48 won. Warm batch-one processing averaged 6.44 ms for the neural forward pass and transfer plus 7.67 ms for refinement and output over 145 validation views. Mobile latency remains unmeasured.

On February 27 and March 9 validation, the 1.5 m and 4 m depth anchors each accepted 104/106 views. At 4 m, median incoming RMSE fell from 0.268 to 0.234 m and landing p90 from 0.356 to 0.300 m. Median speed error rose from 2.35 to 2.45 km/h. We kept 4 m. Synthetic validation already covered 9,514/9,883 RPM reports within two sigma (96.3%), so the inflation-only calibration kept a multiplier of 1.0.

## Real video

All rows use WASB tracks and automatic phase detection. Stereo supplies clip windows and reference positions. Each view enters inference independently. Errors are medians across views and landings are conditional on a report. Two views of a shot are correlated. January 23, February 26, March 3, 6 and 22 informed earlier changes and now serve as regression checks.

| Bounces | Weights | ODE / views | Incoming RMSE, m | Landings | Landing median / p90, m | Speed error, km/h |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Validation | Mixed | 104/106 | 0.224 | 105 | 0.087 / 0.292 | 2.43 |
| | Procedural | 93/106 | 0.248 | 103 | 0.105 / 0.648 | 2.33 |
| | Targeted | 104/106 | 0.234 | 105 | 0.090 / 0.300 | 2.45 |
| Mar 6, 22 | Mixed | 60/62 | 0.379 | 61 | 0.160 / 0.610 | 3.04 |
| | Procedural | 57/62 | 0.338 | 60 | 0.145 / 0.535 | 2.58 |
| | Targeted | 58/62 | 0.344 | 59 | 0.156 / 0.535 | 2.67 |
| Earlier sideline | Mixed | 112/116 | 0.118 | 115 | 0.090 / 0.208 | 1.11 (100) |
| | Procedural | 112/116 | 0.126 | 116 | 0.090 / 0.228 | 1.04 (109) |
| | Targeted | 115/116 | 0.115 | 116 | 0.089 / 0.183 | 1.04 (111) |
| Feb 24, 25 | Mixed | 14/14 | 0.107 | 14 | 0.042 / 0.166 | 0.99 |
| | Procedural | 14/14 | 0.163 | 14 | 0.074 / 0.175 | 1.16 |
| | Targeted | 14/14 | 0.114 | 14 | 0.057 / 0.138 | 0.96 |

On the 58 Mar 6/22 views with landings from all three models, p90 was 0.525/0.533/0.535 m in table order. The apparent p90 improvement over mixed disappears on matched reports. All 80 airborne-only views had zero bounce proposals. Targeted still forecast 73 landings without observed contacts to score. Its median signed incoming depth bias was +1.25 m versus +1.48 m for mixed.

Cutting the 116 earlier sideline views 100 ms before contact produced 116 forecasts from each model. Targeted beat mixed on 90 views. Median / p90 errors were 0.641 / 1.977 m, versus 1.148 / 3.030 m for mixed and 0.863 / 2.074 m for procedural. On the 13 common reports for the two new sessions, medians were 0.758 m for targeted, 1.311 m for mixed and 0.674 m for procedural.

### Reserved recordings

[Seven physical bounces](blind.csv) qualified across 43 paired 90-second windows. We expanded the initial 23 windows after only four contacts qualified, before scoring any model. Both session pairs face baseline B. The benchmark uses supplied calibration as a starting point and checks a visible singles intersection if the doubles corner is outside the crop. The static service T, camera stability, triangulation and temporal checks kept their original thresholds.

| Session | Pair | Windows | Bounces | Service T height | Offset, s | Drift, ppm | Held-out clock median / p90, ms | Worst leave-one-window change, ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Feb 24 | W01, E03 | 18 | 3 | 0.26 mm | −94.184530 | +9.72 | 0.82 / 2.64 | 0.78 |
| Feb 25 | W02, E04 | 25 | 4 | 10.21 mm | −155.929603 | +10.18 | 2.51 / 5.97 | 0.88 |

These are small checks on the opposite orientation. Clock residuals measure repeatability and some individual blocks exceed 3 ms. Static geometry does not establish absolute accuracy on moving balls.

The targeted model fit all three original Mar 9 pilot shots, with incoming RMSE 0.293, 0.563 and 0.150 m for 02, 03 and 04. On the earlier sideline set it rejected 24/35 large tracking deviations and agreed with joint ODE spin class on 49/74 comparable views. Only four RPM estimates were published there. Joint fits share observations with single-view inference and cannot validate real RPM independently.

On cached ACE broadcast annotations, targeted located 191/385 supported bounces within one frame versus 213 for mixed, made 40/100 false proposals versus 37 and classified 89/133 published spins correctly versus 95/130. Targeted got only 10/39 published slice labels correct. No independently rated 2.5–3.5 NTRP or verified D1 cohort was available.

## Synthetic test

All checkpoints saw the same 16,859 pairs and 5,619 truncated flights from version 5. RPM metrics use published estimates at impact.

| Weights | ODE | Sideline ODE / 5,620 | Occluded ODE / 4,214 | Paired landings | Landing median / p90, m | Median speed error, km/h | Median RPM error | Within two sigma |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | 14,306 | 3,551 | 3,539 | 15,193 | 0.054 / 0.268 | 0.73 | 74.9 | 9,074/9,325 |
| Procedural | 13,818 | 3,401 | 3,401 | 15,012 | 0.057 / 0.305 | 0.83 | 75.6 | 8,777/9,028 |
| Targeted | 16,243 | 5,417 | 3,970 | 16,743 | 0.047 / 0.192 | 0.53 | 76.2 | 9,574/9,908 |

Of 16,412 bounce proposals, targeted localized 14,250 within one frame. It rejected 31,425/31,736 wrong detections, reported 11,819/13,645 spin classes correctly and abstained on spin 3,214 times. On the 8,688 common RPM reports, median errors were 73.8, 73.8 and 72.4 RPM in table order. Among 14,486 common landing reports, median errors were 5.41, 5.62 and 4.99 cm.

| Truncated flights | Landing reports | Median / p90, m | Median speed error, km/h | Bounce proposals |
| --- | ---: | ---: | ---: | ---: |
| Mixed | 4,947 | 0.945 / 2.682 | 4.97 | 0 |
| Procedural | 4,873 | 1.012 / 3.102 | 6.49 | 1 |
| Targeted | 5,320 | 0.752 / 2.011 | 3.91 | 0 |

Targeted abstained on all 5,619 single-arc spin estimates. On the older mixed version 4 test, targeted accepted 16,152 pairs versus 16,218 for mixed. Paired median landing errors were 0.059 and 0.061 m. Targeted produced more single-arc landings (5,038 versus 4,903) with a higher median error (0.975 versus 0.901 m).

The stroke head assigned the expected class to 278/661 feeds and 404/840 conventional volleys on paired clips. The ODE accepted 4,232/4,356 recreational groundstrokes and 1,012/1,039 competitive kick serves. Across reported landings for each profile, median errors were 3.9 and 5.4 cm respectively.

## Replay

Use the [original benchmark prerequisites](README.md), a fresh output directory and the [version 5 generator and 48-epoch training commands](../../../rust/shot-model/README.md). Set `BIN`, `DATASET`, `V5` and `CHECKPOINT` to the built executable, cached CalTennis root, generated flights and raw checkpoint. The selected depth prior must match between inference and calibration.

```sh
"$BIN" infer-real-physics "$CHECKPOINT" "$V5/validation-observations.jsonl" raw.jsonl --depth-anchor-sigma-m 4
python -m benchmarks.trajectory.two_arc.stage2_benchmark calibrate-spin "$V5" raw.jsonl "$CHECKPOINT" calibrated --depth-anchor-sigma-m 4
"$BIN" infer-real-physics calibrated "$V5/test-observations.jsonl" predictions.jsonl
python -m benchmarks.trajectory.two_arc.stage2_benchmark synthetic "$V5" test predictions.jsonl synth-test.json

python -m benchmarks.trajectory.caltennis.sessions "$DATASET" survey --blind
for side in W E; do
  python -m benchmarks.trajectory.caltennis.tracks "$DATASET" tracks "$side" --days 24 25
done
python -m benchmarks.trajectory.caltennis.prepare survey tracks blind --blind
cmp blind/cohort.csv benchmarks/trajectory/caltennis/blind.csv
"$BIN" refine-two-arc-ode blind/blind-joint.json blind/blind-fits.json
for split in blind truncated; do
  "$BIN" infer-real-physics calibrated "blind/$split-inputs.jsonl" "blind/$split-predictions.jsonl"
  python -m benchmarks.trajectory.caltennis.score blind "$split"
done
```

The local bundle under `outputs/caltennis-stereo/targeted/` contains `targeted-calibrated/`, the training log and audits, `matched-real.json`, `matched-synthetic.json`, and per-model summaries and rows under `results/`. The directories `model160-direction`, `control160-direction` and `targeted` correspond to mixed, earlier procedural and targeted weights. Each model's `truncated-rows.json` covers the earlier 116 views. The nested `blind/truncated-rows.json` covers only the 14 reserved views. The separate `legacy-v4` directory scores the new model on the older synthetic test.

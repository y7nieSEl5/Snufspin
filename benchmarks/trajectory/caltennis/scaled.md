# Stage 2 launch comparison

Two fresh 160×4 runs used seed 731, 105,074 training flights, 32 epochs, three warmup epochs, batch 384 and 2,048 validation rows for checkpoint selection. Both used 850–2,000 px focal lengths, 1.2–4.8 m cameras, 26,268 single arcs, 26,268 clips at 30 FPS and 19,701 explicit contact gaps. The observed gaps span 83.3–200 ms after frame quantization. The batch-128 CUDA check was deterministic, with zero masked gradients and a maximum finite-difference discrepancy of 0.000108.

## What AD contributes

The mixed run takes 84,060 initial positions and velocities from 3,358 distinct AD shots, retaining the stroke labels and split. Spin, aerodynamic parameters and court response are sampled independently. The median difference between the source velocity and the first position difference divided by elapsed time was 0.044 m/s. That checks the export internally. There is no external verification of the launch distribution.

Of 35,837 resimulations of AD serves tagged in, the original last sample was in the diagonal box for 33,696, compared with 11,893 after resimulation. Another 7,886 landed beyond the opposite baseline. For 20,336 AD groundstrokes tagged in, 6,740 landed long. The old in/out tags are diagnostic only. Regenerating the path avoids copying AD's bounce and drag errors but can leave an unrealistic relationship between launch angle, spin and landing.

The procedural run generates 100% of launches itself. It covers groundstrokes and four serve profiles. It lacks the mixed run's lobs, volleys, smashes and short shots. This comparison changes the shot mix as well as launch provenance. Regenerating without the AD export produced byte-identical observations and references in all three splits.

Both checkpoints selected epoch 32. The best joint loss for epochs 25–28 versus 29–32 fell from 0.3154 to 0.2808 for mixed and from 0.1575 to 0.1513 for procedural. Each used its own synthetic development set. The 192×5 comparison remains deferred while losses are falling. Training took 21.5 and 18.2 minutes on sc4. The mixed checkpoint took 6.97 ms for neural inference and transfer plus 9.12 ms for refinement and output at batch one over 145 warm A100 validation shots. A single-thread FP32 PyTorch encoder with the same dimensions and random weights on a Xeon 8558P took 1.23/1.67/2.15 ms median for 64/96/128 observations plus a shot token. This excludes the rest of inference. Mobile latency remains unmeasured.

## Validation and model selection

The same February 27 and March 9 views were used for all five rows. Error columns are medians except where marked. The prior applies to incoming range in the ODE.

| Model | Prior SD, m | ODE fits / 106 | Incoming RMSE, m | Landing median / p90, m | Median speed error, km/h | Airborne RMSE, m (40 views) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous 12 epochs | 1.5 | 98 | 0.263 | 0.105 / 0.299 | 2.47 | 1.386 |
| Mixed | 1.5 | 104 | 0.244 | 0.094 / 0.329 | 2.05 | 1.329 |
| Mixed | 4 | 104 | 0.224 | 0.087 / 0.292 | 2.43 | 1.329 |
| Procedural | 1.5 | 93 | 0.293 | 0.123 / 0.615 | 2.40 | 1.736 |
| Procedural | 4 | 93 | 0.248 | 0.105 / 0.648 | 2.33 | 1.736 |

The mixed model with a 4 m prior was selected for lower incoming and landing errors at unchanged ODE coverage. The 1.5 m prior gave lower median speed error. The 4 m prior was used for both scaled models in the following comparisons. The old model's validation predictions reproduced byte for byte. Joint versus single-view spin-class agreement fell from 18/20 to 18/32 on validation. Both use the same underlying tracks and physics.

March 6 and 22 informed earlier inference guards and count as regression checks. Both old and scaled mixed models accepted 60/62 bounces. Incoming RMSE rose from 0.352 to 0.379 m, landing from 0.154 to 0.160 m and speed error from 2.73 to 3.04 km/h. Among the 60 airborne views at 1,750–1,820 px, median signed range error fell from +1.50 to +1.34 m. On the 40 zoomed validation views it changed from −0.13 to −0.44 m. Signed range error averages predicted minus stereo distance to the camera at matched times within each view. Focal length alone does not explain the session differences.

## Reserved CalTennis sessions

Selection used the camera and timing checks before model evaluation. All three sessions show one half-court from net-side cameras. The training cameras sit behind a baseline, including the oblique ones. The [cohort](holdout.csv) has 58 shots from 51 paired 90-second windows. Each row yields two correlated views. Predictions use WASB detections and stereo-defined clip boundaries. Camera calibration uses the supplied poses, court paint and an independent service T check. This evaluates shot inference given calibrated clips.

| Session | Pair | Shots | Service T height, cm | Clock median / p90, ms | Max clock change omitting a window, ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Jan 23 | W02, E01 | 24 | −0.21 | 1.34 / 3.79 | 0.28 |
| Feb 26 | W02, E03 | 5 | +0.12 | 2.16 / 5.04 | 1.33 |
| Mar 3 | W03, E01 | 29 | −0.31 | 1.01 / 3.27 | 0.65 |

Frame counts differ between sidecars and encoded files. Reconstruct the source timeline using the 60 or 60000/1001 resampling grid closest to the timestamp duration. A shared −0.6-frame rounding adjustment for streams with dropped frames was estimated from epipolar residual patterns on these recordings. Duplicated exposures contribute once. The clock checks use alternating ten-second blocks and leave-one-window-out fits. The alignment procedure was developed on these sessions, so this is a holdout for the models, with timing repeatability conditional on that procedure. Individual blocks can exceed 3 ms.

| Model | Proposed | ODE / 116 | Incoming RMSE median / p90, m | Landing reports | Landing median / p90, m | Median speed error, km/h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous | 21 | 20 | 3.392 / 4.907 | 48 | 0.280 / 1.167 | 3.43 (52) |
| Mixed | 69 | 61 | 0.386 / 5.415 | 70 | 0.087 / 0.273 | 1.84 (83) |
| Procedural | 60 | 46 | 4.209 / 6.322 | 59 | 0.120 / 1.806 | 3.11 (68) |

The previous model resolved 97 incoming tracks. Both new models resolved 116. On the 28 views where all models reported landings, medians were 0.116, 0.080 and 0.101 m respectively. The mixed model accepted 51/58 east views and 10/58 west views. Its median incoming RMSE was 0.108 m on ODE fits and 4.603 m on spline fallbacks. It rejected 30/35 large tracking deviations, agreed with joint spin classes on 11/27 comparable views and published RPM twice. Real spin still needs independent labels.

Cutting the same views 100 ms before impact gives 116 correlated forecast checks. All models abstained on spin. The mixed model reported 113 landings with 1.14 m median error. The old model reported 111 at 3.97 m and the procedural model 87 at 4.30 m. These are replays of the same shots. No verified NTRP 2.5–3.5 footage was available.

## Common synthetic test

The mixed v4 split contains 16,859 two-arc and 5,619 one-arc clips. RPM errors and coverage apply to published reports. All one-arc clips abstained on spin.

| Model | Two-arc fits | Occluded fits / 4,214 | Landing median / p90, m | Median speed error, km/h | RPM error median | Within two sigma | One-arc landing median, m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous | 15,706 | 3,724 | 0.065 / 0.324 | 0.77 | 67.7 | 10,483/10,815 | 1.180 |
| Mixed | 16,218 | 3,947 | 0.061 / 0.276 | 0.70 | 73.2 | 12,201/12,836 | 0.901 |
| Procedural | 15,379 | 3,761 | 0.063 / 0.339 | 0.82 | 73.8 | 11,467/12,071 | 1.042 |

The validation-only spin scales were 1.08347 and 1.08869 for mixed and procedural. On common RPM reports median errors were 67.1, 65.9 and 66.0 RPM respectively. The mixed model rejected 33,752/34,508 wrong detections on paired tracks versus 31,539 previously. On 1,872 synthetic recreational pairs the mixed and procedural models accepted 1,827 and 1,829 with median landing errors of 5.0 and 4.9 cm. These simulated profiles do not establish accuracy for rated players.

## Replay

Use the [training commands](../../../rust/shot-model/README.md) for the two launch distributions and the validation calibration step. Run the following with the same prerequisites as the [original benchmark](README.md). Use a new output directory and one of the frozen checkpoints.

```sh
python -m benchmarks.trajectory.caltennis.sessions "$DATASET" survey --holdout
for side in W E; do
  python -m benchmarks.trajectory.caltennis.tracks "$DATASET" tracks "$side" --days 23 03 26
done
python -m benchmarks.trajectory.caltennis.prepare survey tracks fresh --holdout
"$BIN" refine-two-arc-ode fresh/holdout-joint.json fresh/holdout-fits.json
for split in holdout truncated; do
  "$BIN" infer-real-physics "$CHECKPOINT" "fresh/$split-inputs.jsonl" "fresh/$split-predictions.jsonl"
  python -m benchmarks.trajectory.caltennis.score fresh "$split"
done
```

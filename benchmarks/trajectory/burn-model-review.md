# Whole-shot model performance review

The corrected joint drag model reached 4.44 m median clean path RMSE on AD, down from 4.66 m. It still missed every increasing-X flight view. The three Mar 9 stereo shots showed mixed path changes and large speed errors. The direct fitters remain the real-video baselines.

## What failed in the original pilot

The 320-update drag joint model predicted decreasing court X for all 303 clean AD views with flight labels. It got 171 of 171 decreasing-X views right and 0 of 132 increasing-X views right. The spline joint model got 26 of 171 and 120 of 132, respectively. Both flight directions were present in the training export, with 243 decreasing-X and 218 increasing-X flights.

Reversing the order of the detection pixels while retaining the original timestamps, camera, and token count changed the drag prediction by a median of 0.51 m in 3D path RMSE. For the spline the change was 0.13 m. Holding the detection at each shot’s mean pixel reduced those changes to 0.28 m and 0.08 m. Removing all pixel motion changed the drag median path error from 4.66 to 4.55 m and the spline from 6.63 to 6.64 m. These are sensitivity checks on the clean AD views. The weak response to reversing a shot makes the small changes under the gaps and wrong-track conditions inconclusive as a measure of robustness.

A duration-only control used the majority stroke label among the 20 closest training durations. It got 57.1% accuracy on the 119 underlying AD test shots. The original joint drag and spline pilots scored 55.9% and 55.4% across camera views. The control evenly replicates its answers over the three scored views per shot. It shows how much AD classification accuracy is available from duration alone. AD still has no labeled pre-contact context, and neither auxiliary head has been validated on real shots.

## Implementation correction

Astra independently audited the model and trainer. The Burn padding mask excludes padded keys and keeps the shot token and observations visible. Both rays and timestamps reach the encoder. Decoder parity and finite-difference gradient checks passed in the [A100 milestone](burn-shot-model.md#one-a100-verification).

The trainer sorted by detection count, formed full batches of 128, and assigned the final 14–23 examples to one mean-loss update. These were the longest observed sequences in every epoch. For labels present on all examples, each member of that batch received about 5.6–9.1 times the contribution of a member of a full batch before AdamW. The correction balances the size of the same number of contiguous length groups. It keeps the batch cap, the order of examples by length, and the optimizer update count. The original four-example progress probe also selected the shortest clean examples. It was a smoke test and did not select the checkpoint.

## Matched rerun on sc4

All four models trained from scratch for 64 epochs and 320 updates. Each epoch had five groups of 105–107 examples. The seed, split, camera draws, observations, corruption counts, model and objective matched the original comparison. All three Rust regressions passed on sc4. Every checkpoint reproduced its saved predictions byte for byte in a fresh inference process.

Each entry is the median path RMSE in m / absolute average-speed error in km/h / velocity-vector RMSE in m/s. The clean flight sample has 303 views from 101 underlying shots. The original scores are in the [pilot report](burn-shot-model.md#matched-four-gpu-ad-pilot).

| Balanced-batch variant | Clean | Contiguous gaps | Contiguous gaps and wrong tracks | Clean path p90 |
| --- | ---: | ---: | ---: | ---: |
| Drag flight-only | 4.49 / 7.15 / 5.68 | 4.51 / 6.67 / 5.67 | 4.46 / 6.67 / 5.82 | 10.17 m |
| Drag joint | 4.44 / 5.56 / 6.08 | 4.57 / 5.16 / 6.27 | 4.58 / 5.20 / 6.35 | 10.29 m |
| Spline flight-only | 6.48 / 6.12 / 17.77 | 6.45 / 6.09 / 17.25 | 6.44 / 6.10 / 17.36 | 9.68 m |
| Spline joint | 6.58 / 5.99 / 17.53 | 6.53 / 6.02 / 17.11 | 6.56 / 5.98 / 17.13 | 9.70 m |

Joint drag still predicted decreasing X for all 303 clean flight views. The spline recovered the correct sign for 115 of 132 increasing-X views and 27 of 171 decreasing-X views. Reversing the detection order changed the median predicted path by 0.68 m for drag and 0.19 m for the spline. Replacing all detections with the mean pixel still yielded 4.43 m median path error for drag and 6.55 m for spline, close to their clean scores. The corrected pilot still shows weak use of the ball’s motion.

Clean AD stroke accuracy was 57.1% for joint drag, matching the duration-only control, and 54.2% for the spline. Drag recalled 91.7% of serves, 100% of lobs, 21.1% of groundstrokes and 14.3% of `short` shots. It recalled zero smashes, tosses or volleys. The signed topspin and sidespin MAEs were 206.0 and 36.5 rad/s for drag, and 205.9 and 36.3 rad/s for the spline.

## Mar 9 development check

The same cached inputs and all 26 shared stereo reference timestamps were used again. Entries are path RMSE in m / absolute speed error in km/h. Both learned models covered all 26 scored frames. Direct gravity declined shot 02.

| Shot | Shared frames | Direct gravity | Direct drag | Balanced joint drag | Balanced joint spline |
| --- | ---: | ---: | ---: | ---: | ---: |
| 02 | 11 | Unresolved | 0.84 / 15.93 | 7.97 / 19.24 | 3.63 / 24.68 |
| 03 | 8 | 3.12 / 2.19 | 4.26 / 20.28 | 2.60 / 24.16 | 11.20 / 28.48 |
| 04 | 7 | 2.39 / 3.38 | 2.67 / 15.63 | 3.36 / 10.64 | 11.76 / 18.87 |

The corrected joint drag had the lowest path error on shot 03 and a speed error of 24.16 km/h on that shot. Its path error rose on shots 02 and 04, while all three speed errors decreased. This is one development camera position and three shots. There is no fresh stereo or real stroke or spin result in this review.

## Evidence for the model decision

Joint drag remains the stronger learned flight candidate by median AD path and velocity error. A path averaged from the 20 closest training durations scored 5.52 m median on the same AD test flights. The lower drag median coexists with a 10.29 m clean p90 and the wrong-direction failure. The spline has a slightly lower path p90 alongside much larger velocity errors. These results come from one seed and a pilot split. They support retaining drag as the lead learned candidate and keeping the learned outputs experimental.

The velocity loss averages normalized errors over three axes, while speed has a separate loss at full weight. A wrong-direction path can earn a low speed loss. The timestamp projection also permits solutions with weak use of ray order. The direction failure survived the batching correction. The current results leave the objective and input representation as design questions.

The [independent launch fit and encoder overfit](burn-launch-diagnostic.md) checks the same drag decoder and objective on a balanced batch of clean training shots.

The [matched start and displacement loss run](burn-start-displacement.md) compares flight direction, path, speed, stroke recall and spin on the validation split.

## Frozen checkpoint and camera comparison

The read-only joint drag snapshot on sc4 is `runs/frozen/drag-joint-balanced-64e-step320/`. Its `weights.bpk` SHA-256 is `e589700cc93f3f3e22e1d690869e643695b8dbe29db0ced470fd48f886d5da01`. The copy matched the original weights and model configuration byte for byte and reproduced the saved prediction in a fresh inference process.

`runs/direction-render-drag-step320/` contains the six clean left, midpoint and right views as a contact sheet and synchronized video, with per-view metrics and the inference inputs. Two comparable held-out groundstrokes were selected by their true duration, speed, along-court displacement and apex. For `trajectory_5925`, truth travels from court X 6.29 to 14.04 m, toward the cameras. For `trajectory_6376`, truth travels from 13.17 to 7.11 m, away from them. All six predictions launch between X 21.81 and 22.86 m and finish between 6.14 and 6.83 m. Through the camera estimates supplied to the model, median reprojection errors were 70–180 px for the predictions and 0–7.4 px for the true paths. The predicted along-court motion is nearly identical for these opposite flights, and the projected curves visibly depart from the detections.

## Artifacts on sc4

The correction is commit `b464f23`. Under `~/Projects/snufspin-burn`, the four checkpoints and consolidated metrics are in `runs/ad-pilot-balanced-64e/`. Scored stereo predictions are in `runs/mar9-balanced-64/` with results in `runs/mar9-balanced-64.json`. Detection ablations are in `runs/signal-review/` and `runs/signal-review-balanced/`. Only aggregate JSON summaries were copied to the Mac.

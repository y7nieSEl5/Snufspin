# Whole-shot Burn model on sc4

The Rust model trains and runs on CUDA and emits metric flight, launch spin and stroke scores. The A100 implementation milestone passed for both decoders. In the matched AD pilot, joint drag had lower median path and velocity error than the joint spline. The learned models need better real-video accuracy before their output can replace the direct fitters. [Rust usage and input schema](../../rust/shot-model/README.md)

The [performance review](burn-model-review.md) examines flight-direction failure, sensitivity to detection order and the training batch correction.

## One-A100 verification

The model uses Burn 0.22.1 with FP32 weights and a locked dependency graph. Both decoders used the same three Python reference curves and durations between 0.63 and 3.58 seconds. Automatic gradients were compared against centered finite differences at the same launch parameters and control points. The spline decoder uses an explicit six-term FP32 reduction to avoid the discrepancy observed with reduced-precision GPU matrix multiplication. [Burn 0.22.1 API](https://docs.rs/burn/0.22.1/burn/)

| Decoder | Max position difference vs Python | Max velocity difference vs Python | Max finite-difference gradient error | Four-shot joint loss, before → 40 updates |
| --- | ---: | ---: | ---: | ---: |
| Gravity and drag | 0.0000114 m | 0.0000038 m/s | 0.000331 | 6.330 → 2.012 |
| Six-control cubic spline | 0.0000038 m | 0.0000229 m/s | 0.000089 | 4.192 → 1.770 |

The four-shot batch carried flight, speed, spin and stroke labels for each example. A fresh inference process reproduced both pre-save prediction JSON files byte for byte. The A100 checks verified batch padding invariance and that changing pre-contact cues changes the stroke logits while preserving the flight and spin outputs. The Rust interval speeds agreed with the existing Python speed scorer within 0.000009 km/h on eight predictions.

## Matched four-GPU AD pilot

The 780 source shots came from the original AD archive ranges and the additional lob ranges cached on sc4. The exporter made a learning split of 542 training, 119 validation and 119 test shots before any views were generated. These splits are specific to this pilot. The test set is separate from its training set and overlaps the earlier representation-study sample. Training drew one left, midpoint or right region per example, balanced by epoch. Test evaluation attempted three reserved camera views per shot, for 357 attempts and 303 views with metric flight labels. AD tosses supply stroke labels. Their start and termination semantics differ from the free-flight target.

The dataset diagram describes spin relative to the direction of flight. The raw cached launch channels gave inconsistent effect signs when used directly across the two court directions. Projecting the launch vector onto the velocity-relative lateral and up axes and reversing the effective sign gave correlation −0.952 with upward launch acceleration for positive topspin and +0.960 with leftward acceleration for positive sidespin across 663 flights. This check uses acceleration perpendicular to motion, after removing gravity. The resulting labels are in rad/s. [AD dataset and spin-axis diagram](https://huggingface.co/datasets/XSpaceCoderX/AD-Trajectories)

The 16-epoch and 64-epoch comparisons each trained all four variants from the same seeds at batch size 128 and AdamW 3e-4, with one A100 per job. The four runs matched the per-epoch visibility and corruption counts and gave 80 and 320 updates respectively. All checkpoints reproduced their predictions on a fresh-process reload. The exploratory longer pass was chosen after viewing the shorter pass.

Each table entry reports the **median path RMSE in m / absolute average-speed error in km/h / velocity-vector RMSE in m/s**. The 320-update checkpoint was used directly, without choosing an epoch from the test scores.

| 320-update variant | Clean | Contiguous gaps | Contiguous gaps and wrong tracks |
| --- | ---: | ---: | ---: |
| Drag flight-only | 4.79 / 6.39 / 5.95 | 4.83 / 5.51 / 6.04 | 4.83 / 5.54 / 6.22 |
| Drag joint | 4.66 / 5.98 / 6.27 | 4.70 / 5.41 / 6.28 | 4.68 / 5.38 / 6.56 |
| Spline flight-only | 6.21 / 6.68 / 17.56 | 6.18 / 6.58 / 17.46 | 6.23 / 6.47 / 17.52 |
| Spline joint | 6.63 / 5.99 / 18.40 | 6.64 / 5.89 / 18.39 | 6.64 / 5.77 / 18.53 |

The joint drag clean median path error fell from 6.74 m at 80 updates to 4.66 m at 320. The clean p90 remained 10.29 m. The joint spline went from 7.24 to 6.63 m median, with 9.76 m p90 at 320 updates. Adding the auxiliary heads slightly improved drag median path and speed in the longer run. For the spline it improved speed and worsened the median path and velocity errors. Both effects come from a single matching seed. All four contrasts were evaluated on the same detections. The gap-and-wrong-track condition placed a wrong track in 349 camera examples and omitted the same 3,182 observations as the gaps-only condition. The small median changes occur alongside substantial clean errors and cannot establish reliable rejection of wrong detections.

On clean AD test inputs, joint drag had 55.9% stroke accuracy. Its recall was 21.1% for groundstroke, 98.5% for lob, 91.7% for serve and zero for the other four AD classes. The joint spline had 55.4% accuracy, with recall of 26.3%, 95.5% and 89.4% for those three classes and zero for the others. Spin MAE was 207.0/37.0 rad/s for drag and 205.5/36.9 rad/s for spline in the top/side components. Neither head has real-video label validation. The AD examples have no pre-contact labels, so the context routing was verified computationally and still requires labeled examples for supervision.

## Mar 9 development check

The three reviewed Mar 9 flights use the same estimated primary camera, measured WASB samples strictly between contact and bounce, event boundaries, and 26 sparse stereo reference timestamps. The direct baselines run from those same observations. Gravity may decline a flight and records that outcome explicitly. Average speeds in this comparison use the shared stereo timestamps for every method. Real frame gaps and score frames are read from the cached timestamp sidecar.

Mar 9 is an oblique corner view beyond the lateral range of the three synthetic training regions. The encoder’s canonical court uses the positive X end. The input half-turn expresses shots from the opposite end in that same geometry and rotates the metric predictions back for scoring. This changes the input convention for real inference. The trained AD views and their predictions are already in the canonical frame.

The mirrored-camera check reproduced the expected world-coordinate transform within 0.000001 m. The saved AD checkpoint predictions stayed byte-identical after the change. The table shows path RMSE in m / absolute speed error in km/h for the 320-update joint checkpoints.

| Mar 9 shot | Shared stereo frames | Direct gravity | Direct gravity and drag | Burn joint drag | Burn joint spline |
| --- | ---: | ---: | ---: | ---: | ---: |
| 02 | 11 | Unresolved | 0.84 / 15.93 | 7.74 / 20.15 | 3.62 / 25.49 |
| 03 | 8 | 3.12 / 2.19 | 4.26 / 20.28 | 2.79 / 26.34 | 11.23 / 29.42 |
| 04 | 7 | 2.39 / 3.38 | 2.67 / 15.63 | 3.26 / 11.48 | 11.70 / 20.90 |

The learned drag fit had lower path RMSE on shot 03 than either direct fit. Its speed error was higher. Direct drag had the lowest path error on shot 02, while direct gravity had the lowest path and speed errors on shot 04. The three development shots and the small AD pilot support keeping the learned models experimental. Fresh stereo shots and independent real stroke and spin labels are still needed for a real-video model decision.

Both Rust regression tests passed on sc4. The existing Python suite passed 29 of 31 tests. The same two FFmpeg overlay tests fail at the untouched pre-Burn revision on sc4, where FFmpeg 7.1.5 drops the last frame in these fixtures.

## Artifacts on sc4

The Rust crate was built and run under `~/Projects/snufspin-burn` with CUDA 13.0 and Rust 1.100.1. The single-A100 verification checkpoints are in `runs/milestone-drag` and `runs/milestone-spline`. The four-job comparisons are in `runs/ad-pilot-v1` and `runs/ad-pilot-64e`. The aligned Mar 9 predictions and scores are under `runs/mar9-aligned-16` and `runs/mar9-aligned-64` and their corresponding JSON summaries. No AD arrays, video or checkpoints were copied to the Mac.

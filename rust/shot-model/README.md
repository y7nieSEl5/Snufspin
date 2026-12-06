# Whole-shot model

This crate trains and runs Snufspin’s learned shot model with Burn 0.22.1 on CUDA. Each token represents one pixel detection converted to a unit ray in court coordinates. A learned time projection receives seconds since contact and sinusoidal features of those seconds. One learned shot token receives camera position and flight duration. The shared encoder has three layers, width 96, four heads, feed-forward width 192 and dropout 0.1. The attention mask covers batch padding.

The drag head emits six launch values. It integrates gravity and fixed quadratic drag with 48 differentiable RK4 steps in FP32. The alternate head emits eighteen coordinates for a clamped six-control cubic spline. Both use the same scored time grid during training. Average speed is chord length along the decoded path between the first and last observed timestamps, divided by that elapsed time. The output also provides positions and velocities at optionally requested score-frame timestamps.

The auxiliary spin head emits two signed launch components in rad/s. Positive topspin implies downward Magnus acceleration, and positive sidespin implies leftward acceleration relative to launch. Spin is not an input to the drag integrator. The stroke head combines the shot token with a separate optional summary of incoming rays, prior bounce and toss cues. Individual availability flags distinguish an absent cue from an observed negative cue. The AD category **short** retains its dataset meaning.

## Run on sc4

Keep the AD archive ranges, input export, CUDA checkpoints and inference on sc4. In the remote checkout, use the existing proxy environment for uncached archive ranges and resolve the exact dependencies in the checked-in lockfile.

~~~sh
cargo build --locked --release --manifest-path rust/shot-model/Cargo.toml
python -m benchmarks.trajectory.export_shot_model data/shots.jsonl data/decoder-fixture.json \
  ../snufspin-bench/data/ad-range-v1/sample.txt ../snufspin-bench/data/ad-lob-tail/sample.txt
CUDA_VISIBLE_DEVICES=0 rust/shot-model/target/release/snufspin-shot verify-decoder data/decoder-fixture.json
CUDA_VISIBLE_DEVICES=0 rust/shot-model/target/release/snufspin-shot \
  train data/shots.jsonl runs/drag-clean --flight drag --mode joint --overfit-shots 4 --overfit-steps 40
CUDA_VISIBLE_DEVICES=0 rust/shot-model/target/release/snufspin-shot \
  infer runs/drag-clean runs/drag-clean/verification-input.json runs/drag-clean/after-load.json
cmp runs/drag-clean/before-save.json runs/drag-clean/after-load.json
bash rust/shot-model/sc4-pilot.sh data/shots.jsonl runs/pilot
~~~

The four-job script uses A100s 0–3, 16 epochs by default, at most 128 examples per batch, AdamW at 3e-4, seed 731 and one checkpoint per job. Within each epoch, batches differ in size by at most one example. Set `SNUFSPIN_EPOCHS` to run a longer matched pass. Each run verifies the checkpoint in a fresh inference process and scores clean, gaps-only and gaps-plus-wrong-track AD inputs. The last epoch is used directly. The checkpoint stores the model and training-set normalization for inference.

## Data and geometry

The Python exporter inspects the cached AD labels and makes the split by underlying shot ID. Rust draws one camera per training example, cycles through the baseline corners and midpoint, renders observations, perturbs the estimate in some examples and buckets batches by detection count. Evaluation uses reserved camera placements. Captured WASB gap patterns remove observations while preserving surviving timestamps. Separately, short wrong tracks replace a contiguous block of retained observations. Mixed training attempts gaps on half the examples and wrong tracks on 30%. These are training settings. The cached tracking audit supports the patterns and magnitudes.

The loss uses Huber on normalized 3D position, velocity, interval-average speed and signed spin, plus stroke cross-entropy. Each group averages over cases carrying that label. AD tosses supervise stroke only because their release and end events differ from hit-to-bounce flights. Real stroke-only examples can be supplied in the same JSONL through the `input` and `stroke` fields, with no trajectory or spin label. The `input` object carries `duration_s`, pinhole camera parameters, outgoing `detections`, optional `pre_contact` cues and optional `score_frames`. Use the saved `verification-input.json` as the schema example.

Train with `--flight-objective start-displacement` to add 0.1 times the launch-position distance and 0.1 times the signed displacement-vector error, both in meters. These terms use the first and last target timestamps and only apply to labeled flights. The `current` objective reproduces older training runs. Validation reports path RMSE and direction accuracy for increasing and decreasing court X alongside the joint head metrics.

For existing WASB caches, the Python adapter verifies the sidecars match and exports measured points strictly between the contact and bounce frames. It undistorts pixels when the calibration includes distortion. The encoder rotates views from the opposite court end into its training convention, then restores the input court coordinates on output. The Rust inference output contains `metric_track.method` and frame-indexed `metric_track.samples` with court-space XYZ, as used by the existing stereo scorer.

~~~sh
python -m benchmarks.trajectory.export_wasb_shot TRACK.json CAMERA.json FIRST LAST SHOT.json \
  --context-start PRE_CONTACT_FIRST
CUDA_VISIBLE_DEVICES=0 rust/shot-model/target/release/snufspin-shot \
  infer CHECKPOINT_DIRECTORY SHOT.json PREDICTION.json
~~~

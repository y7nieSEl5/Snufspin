# Whole-shot model

This crate trains and runs Snufspin’s learned shot model with Burn 0.23.0-pre.3 on CUDA. Each token represents one pixel detection converted to a unit ray in court coordinates. A learned time projection receives seconds since contact and sinusoidal features of those seconds. One learned shot token receives camera position and flight duration. The shared encoder has three layers, width 96, four heads, feed-forward width 192 and dropout 0.1. The attention mask covers batch padding.

Burn fusion is enabled with the exact prerelease pin. AdamW clips the L2 norm of each parameter gradient at 1.0 before updating its moments. [Burn 0.23.0-pre.3 release notes](https://github.com/tracel-ai/burn/releases/tag/v0.23.0-pre.3)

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

The Python exporter splits the cached AD labels by underlying shot ID before cameras are rendered. The legacy input layout draws one camera per synthetic flight. The geometry layout described below draws a pair. Both bucket batches by detection count. Evaluation uses reserved placements. Captured WASB gap patterns remove observations while preserving surviving timestamps. Separately, short wrong tracks replace a contiguous block of retained observations. Mixed training attempts gaps on half the examples and wrong tracks on 30%.

The loss uses Huber on normalized 3D position, velocity, interval-average speed and signed spin, plus stroke cross-entropy. Each group averages over cases carrying that label. AD tosses supervise stroke only because their release and end events differ from hit-to-bounce flights. Real stroke-only examples can be supplied in the same JSONL through the `input` and `stroke` fields, with no trajectory or spin label. The `input` object carries `duration_s`, pinhole camera parameters, outgoing `detections`, optional `pre_contact` cues and optional `score_frames`. Use the saved `verification-input.json` as the schema example.

Train with `--flight-objective start-displacement` to add 0.1 times the launch-position distance and 0.1 times the signed displacement-vector error, both in meters. These terms use the first and last target timestamps and only apply to labeled flights. The `current` objective reproduces older training runs. Validation reports path RMSE and direction accuracy for increasing and decreasing court X alongside the joint head metrics.

For existing WASB caches, the Python adapter verifies the sidecars match and exports measured points strictly between the contact and bounce frames. It undistorts pixels when the calibration includes distortion. The encoder rotates views from the opposite court end into its training convention, then restores the input court coordinates on output. The Rust inference output contains `metric_track.method` and frame-indexed `metric_track.samples` with court-space XYZ, as used by the existing stereo scorer.

~~~sh
python -m benchmarks.trajectory.export_wasb_shot TRACK.json CAMERA.json FIRST LAST SHOT.json \
  --context-start PRE_CONTACT_FIRST
CUDA_VISIBLE_DEVICES=0 rust/shot-model/target/release/snufspin-shot \
  infer CHECKPOINT_DIRECTORY SHOT.json PREDICTION.json
~~~

## Per-detection depth and confidence

Select `--flight ray-spline` to use the three-layer encoder with per-detection depth and confidence heads. Each token includes the ray change and elapsed time since the previous detection. Each candidate is placed at its positive predicted depth on the viewing ray. The six-control cubic spline fits those candidates with relative confidence weights, two robust reweighting steps, and a penalty on the integral of squared jerk in seconds. The stroke and spin heads still use the whole-shot token.

New ray-spline runs default to `--ray-inputs geometry`. The camera token contains position, and token time is measured from the first retained detection. Each detection also carries actual-time angular velocity, local angular curvature, forward ground-intersection distance, and the estimated camera position and orientation. Curvature uses observations 45–200 ms apart on either side and removes the component along angular motion. Missing curvature and rays that lack a forward ground intersection have explicit masks.

Each accepted synthetic training flight is rendered from opposite court ends using a shared crop, visibility mask, and gap pattern. After canonicalization, the two views have opposite court-X travel and identical temporal support, speed, and stroke labels. Radial motion can differ from court-X travel for oblique views. A random court-Y reflection mirrors the path and negates sidespin. The camera draw mixes behind-baseline and outside-sideline placements. Pixel jitter is 1–4 px, with occasional temporal cropping and a randomized initial sampling phase. Use `evaluate --oblique` for the reserved oblique camera placements. Existing checkpoints select the legacy layout when loaded, and `--ray-inputs legacy` reproduces that layout for new training.

The solver fits around the confidence-weighted centroid of the candidates. Its numerical ridge is 1% of the time-scaled jerk coefficient, bounded between 1e-10 and 1e-6. Regenerate the SciPy fixture before running `verify-ray-spline`. The verifier checks large-gap interpolation, repeats the forward and backward passes of a 128-row batch with mixed curve masks, and checks per-view depth and confidence gradients against finite differences.

Warmup supervises the depth of clean AD detections and the clean versus replaced label for every retained synthetic detection. Curve training retains both losses and adds position, signed displacement and interval-average speed between the first and last input detections, including frames that were removed from the input. Curve gradients train the depth head and shared encoder. The reliability labels train the confidence head, while the fitter uses its predicted scores during both training and inference. Joint mode also supervises stroke and spin during curve training. The warmup defaults to a quarter of the epochs. The options `--spline-jerk`, `--spline-confidence`, and `--spline-max-gap-s` are saved in the checkpoint and can be overridden when evaluating or running inference.

The metric track starts at the first reliable detection and ends at the last. Frames inside that interval carry `detection_supported` or `inferred` provenance. The output includes per-detection confidence and depth, plus the actual speed interval. Pass the video frame timestamps in `score_frames` to emit and score missing frames. If the timestamp grid is omitted, only detection timestamps are available. An unresolved shot has an empty metric track, a reason, and null speed. The stroke and spin predictions remain available in joint mode.

~~~sh
bin=rust/shot-model/target/release/snufspin-shot
mkdir -p runs
python -m benchmarks.trajectory.verify_ray_spline data/shots.jsonl \
  runs/ray-spline-fixture.json runs/ray-spline-jerk-sweep.json
"$bin" verify-ray-spline runs/ray-spline-fixture.json
"$bin" train data/shots.jsonl runs/ray-spline --flight ray-spline \
  --epochs 64 --depth-warmup-epochs 16
for condition in clean gaps wrong; do
  "$bin" evaluate runs/ray-spline data/shots.jsonl "runs/ray-spline/validation-$condition.json" \
    --split validation --corruption "$condition" --baseline PATH_TO_DRAG_CHECKPOINT
done
~~~

The supported output reports coverage separately from errors. The diagnostic over the observed interval scores the ray spline and optional drag checkpoint on identical timestamps. In the wrong-track subset, the oracle mask refits the same candidate depths and rays after assigning zero weight to known replacements. The gap report scores positions inside missing runs and shows path errors by the largest interval between reliable detections.

The [pilot report](../../benchmarks/trajectory/burn-ray-spline.md) records the AD and Mar 9 comparison.

Use `--depth-motion-loss` to add the centered-depth Huber loss at weight 1.0 during curve training. It uses the same 5 m scale as the absolute-depth loss. Each view with at least two known-clean detections contributes equally.

If the saved warmup lacks an AdamW record, use `train --verify-warmup-from WARMUP_CHECKPOINT` to replay and verify it with the original settings. Set `--epochs` and `--depth-warmup-epochs` to the completed warmup epoch count. The trainer writes the verified weights and AdamW record together.

Run two `continue-depth-motion` processes from that state with the same total and warmup epoch counts. Enable `--depth-motion-loss` on the second arm and use `--match-first-batch` with the first arm's `first-batch.json` to compare their training-mode predictions before either update. Compare their `batch-fingerprints.json` files to verify the augmented inputs and dropout seeds for every update. Each arm writes `joint-metrics.json` for the clean training and validation splits.

### Position loss comparison

`train` and `continue-depth-motion` save the position objective in checkpoint metadata. `--position-loss scaled-huber` divides each coordinate residual by its training scale and is the default for older checkpoints. `--position-loss meter-huber` applies coordinate-wise Huber to residuals in meters with a 1 m transition. For ray splines the reduction gives each eligible view equal weight after averaging its valid scored frames. `--position-loss-weight` sets the global coefficient and defaults to 1. Both settings apply only once a ray-spline run starts joint curve training.

Create one warmup and calibrate the matched coefficient with the warmup frozen. The calibration uses the first joint epoch's training batches and reports the ratio of the median scaled-Huber and meter-Huber position-gradient norms into predicted depths.

~~~sh
bin=rust/shot-model/target/release/snufspin-shot
data=data/shots.jsonl
"$bin" train "$data" runs/warmup --flight ray-spline --ray-inputs geometry \
  --batch-size 256 --epochs 16 --depth-warmup-epochs 16 --save-warmup-only
"$bin" calibrate-position-loss "$data" runs/warmup runs/position-calibration.json \
  --warmup-epochs 16
weight=$(python -c 'import json; print(json.load(open("runs/position-calibration.json"))["position_loss_weight"])')
"$bin" continue-depth-motion "$data" runs/warmup runs/scaled \
  --warmup-epochs 16 --epochs 64 --position-loss scaled-huber --log-loss-gradients
"$bin" continue-depth-motion "$data" runs/warmup runs/meter \
  --warmup-epochs 16 --epochs 64 --position-loss meter-huber --log-loss-gradients \
  --match-first-batch runs/scaled/first-batch.json
"$bin" continue-depth-motion "$data" runs/warmup runs/matched \
  --warmup-epochs 16 --epochs 64 --position-loss meter-huber --position-loss-weight "$weight" \
  --log-loss-gradients --match-first-batch runs/scaled/first-batch.json
~~~

`joint-loss-terms.json` records the weighted loss terms each update. At updates 1–5 and the scheduled metric updates it also records the norm of each depth-dependent term's gradient into the predicted depths, plus the optimizer gradients before clipping. The optimizer clips each parameter tensor at L2 norm 1. Evaluation includes per-axis path RMSE.

### Vertical acceleration loss

`--acceleration-loss-weight` is available on `train` and `continue-depth-motion`. It is saved in the checkpoint and defaults to zero, including when reading older checkpoints. Start a joint comparison from the same warmup and add `--acceleration-loss-weight 0.05` to one arm.

The term uses the fitted spline's analytic derivatives in seconds. At two interior points per knot interval it penalizes `(a_z + 9.80665 + 0.044888824 * |v| * v_z) / 9.80665` with Huber loss. The six samples have equal weight within a view, and each eligible curve has equal weight in a batch. The term applies during joint curve training and sends gradients through the fitted curve into the depth predictions. It models vertical gravity and drag as a soft prior for flights that can also have spin-induced lift. Evaluation reports the unnormalized residual RMSE in m/s².

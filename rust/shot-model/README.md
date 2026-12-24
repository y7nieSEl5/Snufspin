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

## Real-physics synthetic flights

Run the CPU generator on sc4 with a new output directory. A single positional argument generates all launches procedurally, with a 70/15/15 split. No AD export is needed.

~~~sh
cargo build --locked --release --manifest-path rust/shot-model/Cargo.toml
rust/shot-model/target/release/snufspin-shot generate-real-physics \
  runs/procedural-731 --flights 150000 --seed 731 --holdout-counts 22448 22478
python -m benchmarks.trajectory.two_arc.launch_audit runs/procedural-731 train
~~~

The version 5 run uses the same split sizes as the earlier mixed experiment. Each row contains one physical flight seen from one camera. [The shooting solver](src/real_physics_data/shooting.rs) samples the strike point, speed, spin, aerodynamic coefficients and desired first contact. It uses up to three Newton updates of elevation and flight time under RK4 drag and Magnus forces. Rotating the heading and spin together compensates for lateral deflection. The independent contact simulation rejects net strikes, wrong outcomes and landing errors above 2 cm.

A shuffled schedule reserves 18% of procedural flights for misses. Long targets are 0.10–1.80 m beyond the far baseline or service line. Wide targets are 0.10–1.30 m outside the singles sideline. Drop and feed misses are wide. Serve targets use the diagonally opposite box. The 80 mph groundstroke and 130 mph serve limits apply to launch speed. The spin envelope is −2,000 to +3,000 RPM for topspin and ±3,000 RPM for sidespin. Individual profiles use narrower ranges.

| Launch profile | Launch speed (km/h) | Procedural share | Stroke head |
| --- | ---: | ---: | --- |
| Recreational groundstroke | 35–95, weighted toward 35–75 | 26% | groundstroke |
| Competitive groundstroke | 90–128.75 | 20% | groundstroke |
| Recreational serve | 55–115 | 10% | serve |
| Competitive flat serve | 150–209.21 | 6% | serve |
| Competitive slice serve | 105–175 | 6% | serve |
| Competitive kick serve | 95–160 | 6% | serve |
| Lob | 48–83 | 6% | lob |
| Volley | 35–100 | 5% | volley |
| Half-volley | 34–78 | 3% | volley |
| Overhead smash | 75–175 | 4% | smash |
| Drop shot | 23–57 | 4% | short |
| Feed | 30–67 | 4% | short |

The profiles describe simulation coverage. Evaluating accuracy by player level still requires rated footage. The optional mixed mode takes an AD export before the output path and copies the starting position, velocity, stroke and split for 80% of flights. The remainder follow the procedural schedule above. Version 5 training uses zero AD records.

The shared Rust kernel searches for the first and second court-plane contacts between exposures and caps the rebound at 800 ms. The generator resamples paths that intersect a simplified net with doubles post spacing. [USTA NTRP characteristics](https://activenetwork.my.salesforce-sites.com/usta/servlet/fileField?entityId=ka1KV00000111lXYAQ&field=Attachment__Body__s) · [Serve spin measurements](https://pubmed.ncbi.nlm.nih.gov/23724605/) · [ITF court dimensions](https://itf.uberflip.com/i/623773-rules-of-tennis/5)

Cameras use 850–2,000 px focal lengths and 1.2–4.8 m heights. Each split allocates a third of records to each mount family, with 75% at 60 FPS and 25% at 30 FPS up to rounding. Baseline and oblique cameras sit 3.3–7.5 m behind either baseline. Sideline cameras sit within 2.5 m of the net plane and 1–5 m outside the doubles sideline. They face the half containing the first contact. The sign of the forward axis along the court determines which view to rotate by 180° for the model. The renderer applies 1–4 px jitter and reuses the measured WASB gap and distractor templates. A quarter of records expose a truncated incoming track alone. A quarter of paired clips have an additional 80–200 ms detection gap across contact, with randomly distributed missing exposures on either side. The simulator drops detections and leaves the reference trajectory intact.

Each split produces `*-observations.jsonl` and `*-reference.jsonl`, joined one-to-one by `id`. Observations hold cadence, camera type and a `ShotInput` with timestamped detections. Paired examples have a bounce mark at the midpoint of the bracketing detections. For experiments that predict the phase, merge the two detection arrays in timestamp order and omit the mark from model inputs. References hold the launch profile, requested target and outcome for procedural flights, optional AD source ID, surface parameters, exact impact time and one-sided states, both metric paths, and clean flags aligned to each detection array. Truth trajectories include their exact endpoints as well as video exposure times. The reference retains the simulated rebound even when the observation is truncated to one arc. `report.json` records profile counts, AD coverage and runtime once all output files have been flushed.

## Two-arc RK4 refiner

The CPU refiner takes marked pixel tracks and a metric seed. It fits continuous contact time between the adjoining inliers, a shared court-plane contact, two one-sided velocities, and two signed spin components. It integrates the incoming arc backward and the rebound forward with the shared physics kernel. The robust reprojection fit uses confidence weights and a 2.5 px noise scale, an optional incoming range prior, and soft priors for rebound heading, Cross forward speed, and normal restitution. The rebound velocity bounds scale with the fitted incoming velocity. The caller ends its track at the next hit or bounce. The fitter stops at a gap or the elapsed-time window, which defaults to 600 ms and can be set between 300 and 600 ms.

~~~sh
snufspin-shot refine-two-arc-ode CASES.json FITS.json
python -m benchmarks.trajectory.two_arc.ode_benchmark \
  DATASET rust/shot-model/target/release/snufspin-shot RESULTS \
  --per-profile 80 --stereo-marks benchmarks/trajectory/two_arc
~~~

The benchmark writes runnable `cases.json` fixtures. Each view carries a camera and ordered `incoming` and `outgoing` detections with confidence in `[0, 1]`. The seed uses seconds, meters, world velocities in m/s, and signed topspin and sidespin in rad/s. Optional `depth_m` is the range from the first camera at the midpoint of its selected incoming observations. The output can give a fallback reason when an arc lacks support. Accepted fits include sampled positions and velocities and an approximate covariance in physical parameter order `[t_b, x_b, y_b, v_in_xyz, v_out_forward_left_up, top, side]`.

The zero-centered spin priors use quadratic loss up to 200 rad/s in topspin and 80 rad/s in sidespin, with linear Huber tails above those scales. The spin report uses the marginal topspin uncertainty recomputed without the range and spin priors. Below 40 rad/s it reports RPM and class. From 40 to below 100 rad/s it reports class. At 100 rad/s or above, with singular covariance, or on one-arc fallback, it abstains. The benchmark evaluates clean oracle seeds, perturbed metric seeds, and retained WASB-style outliers. On CalTennis it fits the primary camera alone and uses the time-aligned secondary marks to score matched stereo points. The CalTennis marks provide metric trajectory checks and lack independent spin labels.

In the seed-731 sc4 baseline with quadratic spin priors, the refiner accepted 518/560 oracle-seed and 512/560 noisy-seed cases. On accepted noisy-seed cases, median landing error fell from 1.01 m to 0.056 m. Median incoming and outgoing impact-velocity errors were 0.41 and 0.36 m/s. On 511 matched fits, increasing the window from 300 to 600 ms reduced median landing error from 6.7 to 5.6 cm and outgoing impact-velocity error from 0.42 to 0.36 m/s. All 112 one-arc cases abstained. Of 367 noisy-seed fits that reported RPM, median absolute error was 82 RPM overall and 353 RPM for competitive kick serves.

On sc4, the Huber tails reduced median kick-serve RPM error from 296 to 258 on 24 matched validation reports and from 352 to 212 on 13 matched test reports. These matches require both priors to publish RPM. Across all test kick serves with noisy seeds, RPM coverage changed from 16/80 to 15/80 and the reported p90 error rose from 689 to 788 RPM. The recreational test median stayed at 67 RPM. Raising the cap to 4,000 RPM alone produced a 353 RPM median on the same 16 kick-serve test reports as the baseline. The refiner uses the Huber prior with the 3,000 RPM cap.

The three March 9 single-view fits had incoming path RMSEs of 0.31, 0.46, and 0.07 m against 26 matched stereo points. Two shots had outgoing stereo support, with path RMSEs of 0.47 m on five pairs and 0.14 m on three pairs. The results use hand-marked detections and the reviewed stereo clock offset. [CalTennis outgoing marks](../../benchmarks/trajectory/two_arc/mar9-outgoing-marks.json)

## Fresh two-arc neural front end

The coupled model uses width 160 and four transformer layers. Each token carries both backward and forward ray velocity with its own timestamp interval. Timestamps are centered on the observed clip midpoint. The depth, detection-confidence and bounce-phase heads see one chronological track during training and inference. Joint training fits two six-control splines with a shared control at the bounce. The weighted QR fit has a court-height residual on Z and separate jerk rows for the arcs. Single-arc clips use the incoming six controls. The curve terms supervise position, displacement, average speed, landing, and impact tangents, with the shared aerodynamic equations used for the acceleration residual. The rebound term uses gravity and drag. Detection-confidence weights in the fit are detached.

~~~sh
snufspin-shot verify-coupled-spline
snufspin-shot train-real-physics DATASET CHECKPOINT --epochs 48 --warmup-epochs 3 --batch-size 384 --validation-rows 2048 --seed 731
snufspin-shot infer-real-physics CHECKPOINT DATASET/test-observations.jsonl PREDICTIONS.jsonl
python -m benchmarks.trajectory.two_arc.stage2_benchmark \
  synthetic DATASET test PREDICTIONS.jsonl SUMMARY.json
~~~

`train-real-physics` initializes fresh weights and selects a joint epoch by validation loss. The current [targeted launch benchmark](../../benchmarks/trajectory/caltennis/targeted.md) uses 105,074 training flights. The following historical baseline used 35,024 training flights, including 8,756 truncated clips and 8,756 clips sampled at 30 FPS. Epoch 12 was selected. `infer-real-physics` accepts JSONL rows containing `id` and `input` with an unmarked, timestamped pixel track, camera and optional `score_frames`. Automatic bounce detection uses the phase and confidence predictions. The coupled curve supplies a seed to the CPU ODE refiner. If that fit fails or the track has one arc, the incoming spline estimates speed and can extrapolate a landing. Spin reporting abstains on the fallback.

| Held-out synthetic test before spin calibration | Two arcs | One arc |
| --- | ---: | ---: |
| Clips | 5,620 | 1,873 |
| Accepted two-arc ODE fits | 5,157 | 0 |
| Median landing error, where available | 0.078 m (5,513) | 1.35 m (1,842) |
| Median speed error on matched times | 0.86 km/h (5,618) | 5.32 km/h (1,857) |
| Wrong detections rejected at confidence 0.45 | 10,645/11,308 | 1,846/1,958 |
| RPM reports and median absolute error | 3,953 at 86 RPM | 0 |

On two-arc clips, the phase detector proposed 5,418 bounces, with 4,880 within one frame. It proposed two bounces on truncated clips, and both failed ODE refinement. All 1,873 truncated clips abstained from spin reporting. Of the RPM reports, 3,582/3,953 fell within twice the reported uncertainty. Median error increased from 67 to 146 to 178 RPM across the 0–20, 20–30 and 30–40 rad/s uncertainty bins.

On an sc4 A100, warm batch-1 means for 48 clips each at 64, 96 and 128 padded tokens were 5.57, 5.85 and 6.18 ms for the neural forward pass and output transfer. The coupled fit, CPU ODE and output added 5.67, 7.38 and 10.24 ms respectively.

On the three CalTennis Mar 9 WASB tracks, the model detected each bounce within 6.2 ms of its reviewed timestamp. The incoming RMSEs against matched stereo points for Mar 9–02, 03 and 04 were 0.456, 0.533 and 0.149 m. Outgoing RMSE was 0.555 m on Mar 9–03 and 0.325 m on Mar 9–04. CalTennis used known racket-contact windows and the supplied SW camera. The secondary camera and reviewed bounces were used for scoring.

As a separate real-data check, the existing ACE annotations yielded 247 within-one-frame proposals on 385 clips with visible bounce support, and 48 proposals in 100 clips without an annotated bounce. Coarse spin was correct for 86/128 published classes. Verification with confirmed 2.5–3.5 NTRP and D1 players still needs labeled footage from those cohorts. [ACE broadcast annotations](https://huggingface.co/datasets/XSpaceCoderX/ACE-Trajectories_noTosses)

### Spin uncertainty calibration

The scaled and targeted experiments both selected a 4 m depth prior on validation. The commands below save that prior in the calibrated checkpoint. Older checkpoints default to 1.5 m. The [32-epoch comparison](../../benchmarks/trajectory/caltennis/scaled.md) and [48-epoch comparison](../../benchmarks/trajectory/caltennis/targeted.md) both use 160×4. The historical results below describe the earlier 12-epoch model.

~~~sh
snufspin-shot infer-real-physics CHECKPOINT DATASET/validation-observations.jsonl VALIDATION.jsonl --depth-anchor-sigma-m 4
python -m benchmarks.trajectory.two_arc.stage2_benchmark \
  calibrate-spin DATASET VALIDATION.jsonl CHECKPOINT CALIBRATED_CHECKPOINT --depth-anchor-sigma-m 4
snufspin-shot infer-real-physics CALIBRATED_CHECKPOINT DATASET/test-observations.jsonl PREDICTIONS.jsonl
~~~

The calibration uses the 95% order statistic at rank `ceil(0.95 * (n + 1))` of absolute impact topspin errors divided by twice their original uncertainty, with both quantities converted to the same units. The new checkpoint copies the neural weights and records the multiplier in its metadata. Inference applies it after the ODE fit and uses the scaled uncertainty at the existing 40 rad/s RPM and 100 rad/s class cutoffs. A checkpoint without calibration metadata uses a multiplier of 1.

The validation split selected a multiplier of 1.419. On the same 3,953 held-out RPM estimates, ±2σ coverage rose from 90.61% to 94.94%. After the reporting cutoffs, coverage was 94.84% on 3,372 published RPM estimates. The cutoffs moved 581 RPM reports to class-only and 219 class-only reports to abstention. Coverage among the published RPM estimates was 97.62% when the proposed bounce was within one frame and 55.80% otherwise. The calibration was measured against simulated spin labels.

Paired replays on sc4 produced identical trajectories and speed estimates for all 7,493 held-out synthetic clips and all three Mar 9 tracks. The retained RPM point estimates also matched exactly.

## Marked two-arc inference

Use a ray-spline checkpoint with `infer`. Supply an optional `bounce` object with `time_s`, `sigma_s`, and optional `half_interval_s`. A zero uncertainty fixes the time. `detections` and `duration_s` still describe the incoming track. `outgoing_detections` contains measured pixels with timestamps on the same shot clock. The WASB adapter accepts a reviewed `--bounce-frame` and optionally `--bounce-sigma-ms`.

~~~sh
python -m benchmarks.trajectory.export_wasb_shot \
  TRACK.json CAMERA.json FIRST LAST_INCOMING SHOT.json --bounce-frame BOUNCE
snufspin-shot infer runs/c-physical SHOT.json SHOT_RESULT.json
~~~

The width-96 encoder runs once. Incoming tokens keep the checkpoint's original clock and attention. Outgoing tokens use the time from the mark and can attend to the incoming track and its mark token. Motion features use elapsed time within each arc. The refiner keeps the two impact velocities separate and shares a center at 3.3 cm. It uses a six-control incoming Magnus spline and a compact gravity-and-drag rebound, and starts with both the incoming prediction and an extrapolation from the rebound pixels.

The shared fit constrains horizontal rebound velocity to the forward half-plane of the fitted incoming impact velocity, in court coordinates. It optimizes a nonnegative forward component, a signed lateral component, and an upward component; the frame follows changes to the incoming spline and contact time. Final fits require more than 0.02 m/s of forward travel to reject solutions on the zero-forward boundary. Failure retains the incoming-only fallback. This permits lateral deflection without prescribing a surface-specific bounce law or a narrower turn-angle limit. The archived benchmark numbers below predate this constraint.

Within that half-plane, a heading prior favors continuing along the incoming impact direction. Its residual is `atan2(v_left, v_forward + 0.001) / radians(8)`, leaving rebound speed free. Weight 1 and the 8° scale were selected in a matched AD validation pilot; they are not a universal bounce-angle law. This replaces the earlier weak 20°/0.001 prior. The stronger prior improves the pilot's median outgoing vector error but can bias large turns that are poorly visible in the camera. Detection support, reprojection and the independent outgoing-speed checks still apply. A fitted rebound does not validate the encoder's spin estimate. [Policy and window audit](../../benchmarks/trajectory/two_arc/window-audit.md)

The numerical refiner attempts a 300 ms window when the input supplies a continuous single rebound flight, extending the supported 150 ms run through overlapping local checks. A failed long fit retains the short fit, with incoming-only fallback if neither resolves. The encoder still receives at most 150 ms, preserving its trained inputs. Later detections receive equal geometric weights, not neural confidence estimates; `outgoing_support.detection_estimates` covers the encoded short window only. Callers must stop supplied observations before the next hit/bounce. For reviewed WASB exports, use `--rebound-window-ms 300 --rebound-stop-frame NEXT_EVENT_FRAME`; the stop is exclusive and mandatory for longer exports. The benchmark supports 450 and 600 ms as well; these did not improve on 300 ms in this pilot and are not enabled in production inference.

`metric_track` and `speed` continue to describe the incoming arc. For marked input, `bounce` identifies the estimate used and why a shared fit fell back. It reports the fitted contact, both one-sided velocities when a shared fit is available, and support and samples on each side. The outgoing velocity vector is a fit diagnostic. `outgoing_impact_speed_kmh` requires separate support, including at least six points over 80 ms, independent-fit agreement, and a plausible post-impact speed and direction. Unmarked inputs retain the previous output schema. The classifier heads keep their existing inputs and training objectives.

To fine-tune from a pre-existing ray-spline checkpoint and evaluate the matched export from the [Python two-arc benchmark](../../benchmarks/trajectory/two_arc/README.md), run:

~~~sh
snufspin-shot train-two-arc runs/c-physical EXAMPLES NEW_CHECKPOINT \
  --epochs 3 --batch-size 256 --learning-rate 0.00005
snufspin-shot evaluate-two-arc NEW_CHECKPOINT EXAMPLES validation.json --split validation
snufspin-shot evaluate-two-arc runs/c-physical EXAMPLES test.json
snufspin-shot evaluate-two-arc runs/c-physical EXAMPLES test-wrong.json --condition wrong-track
python -m benchmarks.trajectory.two_arc.rust_parity generate EXAMPLES fixture.json
snufspin-shot verify-two-arc fixture.json rust-fits.json
python -m benchmarks.trajectory.two_arc.rust_parity compare fixture.json rust-fits.json
~~~

The trainer uses marked examples with exact and jittered timestamps, randomized cropped, missing, and corrupted rebounds, and separate position and one-sided velocity targets for each arc. It supervises the short outgoing trajectory with a differentiable gravity-and-drag approximation. The inference refiner integrates that force with RK4. The evaluator masks the rebound for the same checkpoint on every view and scores the two modes with held-out data.

### sc4 checkpoint selection and verification

The frozen `c-physical` checkpoint with the Rust refiner was selected on 2,209 validation views. The marked fit's median incoming path RMSE and average-speed error were 0.893 m and 2.68 km/h. Fine-tuning all shared weights for one epoch at 1e−5 gave 1.416 m and 4.92 km/h. Three epochs at 5e−5 gave 1.285 m and 4.23 km/h. These fine-tunes included both impact-velocity targets. Both variants lost incoming accuracy relative to the frozen model on this validation set.

On 2,179 clean held-out views of 742 shots with jittered marks, the selected configuration used the shared fit on 1,140 views. The other views used the incoming-only estimate. Each row below covers the same held-out views.

| Median error | Rebound masked | Marked two-arc with fallback |
| --- | ---: | ---: |
| Landing XY | 0.916 m | 0.534 m |
| Incoming path RMSE | 1.137 m | 0.898 m |
| Incoming average speed | 3.48 km/h | 2.73 km/h |

Across shots, taking the median change across each shot's camera views, 24.9% improved landing by more than 25 cm and 0.5% worsened by that much. On the paired 324-shot corruption subset, that improvement rate fell from 31.2% on clean views to 10.2% with a wrong track. The separate outgoing speed gate published 112 estimates on clean views, with median error 3.01 km/h and p90 10.51 km/h. Three corrupted views published a speed estimate. This low coverage limits what the short window can report about rebound speed.

In 64 warm single-shot CUDA runs that used the shared estimate, median latency was 67.4 ms masked and 69.5 ms marked. The p90 was 70.8 ms masked and 74.4 ms marked. The timings include the encoder, numerical fit, and output construction, with the checkpoint already loaded.

The Rust and Python refiner accepted the same 57 of 72 fixed inputs. The maximum contact difference was 1.8 mm. The median and maximum outgoing velocity-vector differences were 0.005 and 1.46 m/s. All 19 Rust tests passed. On the marked March 9 clip the normal WASB adapter and Rust `infer` returned a shared landing and withheld outgoing speed. Removing the mark and rebound from that clip produced byte-identical output to the original one-arc binary. Real-video accuracy and automatic contact detection remain separate evaluations.

### Automatic bounce detection with WASB tracks

Supply a known racket-hit frame and a search interval for one shot from a fixed camera. `SEARCH_END` is inclusive and should include the rebound when visible; end the interval before the next racket contact. The detector uses measured centers and their presentation timestamps. It tests whether an upward change of projected velocity explains the track better than a smooth flight and checks for a coherent outgoing run (at least four measurements over 45 ms). `bounce_detection.status` in the result records the decision.

~~~sh
python -m benchmarks.trajectory.export_wasb_shot \
  TRACK.json CAMERA.json FIRST_HIT SEARCH_END SHOT.json --auto-bounce
snufspin-shot infer runs/c-physical SHOT.json SHOT_RESULT.json
~~~

An `observed` event supplies sub-frame timing, a spacing-based uncertainty estimate, and up to 150 ms of rebound to the existing Rust fitter. Its shared-fit and speed checks still apply. With an `unconfirmed` event the adapter keeps a conservative incoming prefix, stops at a gap or motion break, and reserves two terminal detections that could belong to a sparse rebound. A short gravity extrapolation may supply `bounce_detection.predicted_landing` (court XY in meters, time in seconds from the hit). It requires a descending trajectory, a crossing within 200 ms of the supported end, and agreement with a second fit withholding the last two observations. Otherwise the prediction is null. Incoming speed still requires the normal Rust support checks.

On the 15 reviewed WASB pilot shots, searching up to 1.75 s after each known hit detected 9 events, 8 within one reviewed frame and all 9 within two. The detector abstained in all 45 pilot replays retaining only zero, one, or two measured centers after the reviewed bounce. On 2,179 eligible clean synthetic AD test views, 2,000 proposals were accepted and 1,997 were within one frame of simulated contact. A separate replay retaining at most two outgoing detections produced three false early proposals. These counts describe the evaluated clips and show that an apparent change during the incoming flight can still trigger the detector.

Run `python -m benchmarks.trajectory.two_arc.automatic_pilot OUTPUT` with the cached CalTennis pilot to reproduce the timing checks and export paired automatic and reviewed inputs. Supply `--predictions PREDICTIONS` to score corresponding Rust results on common stereo frames.

### Spin classification

Pass the AD-trained classifier with the frozen joint `c-physical` checkpoint. The shot can come directly from the WASB adapter with `--auto-bounce`.

~~~sh
snufspin-shot infer runs/c-physical SHOT.json SHOT_RESULT.json \
  --spin-classifier benchmarks/trajectory/spin_class/heads.json
~~~

The `spin_class` result reports `category`, `classes`, `probabilities`, and the feature `source`. Its sources are `fitted` for a shared fit, `both` for a supported 2D rebound, `incoming` for the pre-bounce track alone, and `unresolved` with a null category for insufficient incoming evidence. All heads use the original encoder pass. The real-video comparison found very low backspin recall. [Held-out scores and fallback verification](../../benchmarks/trajectory/spin_class/README.md)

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

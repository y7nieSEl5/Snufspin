# Frame-clock rally tagger v5

## Model and inputs

V5 initializes the original sparse ball encoder, cleanliness head, and phase head from the pose-aware v4 checkpoint. The pose channels are zeroed for training and inference. The two calibrated ball geometry fields from schema 3 are available. Existing schema 1–3 checkpoints use the original inference path.

Each video timestamp receives hit, bounce, and net scores, including during missing detections. The query uses elapsed time, whether WASB observed that frame, and the number and distance of detections on either side. Cross-attention reads the original encoded observations using elapsed-time biases, with different heads biased toward the past, the future, and shorter context. It has an additional memory slot for a window without detections. The same overlapping 12-second contexts and disjoint six-second interiors are used for training and prediction. Real clips use exact presentation timestamps. Archived synthetic timelines provide a nominal frame rate and continuous event times. V5 queries their nominal grid and preserves the simulator's original observation timestamps.

Event supervision uses Gaussian targets centered at the marked timestamp and truncated at three standard deviations. The standard deviation is approximately one frame, bounded to 16–42 ms. Each class uses a soft-target focal loss with positive weighting and its own coverage mask. Uncertain event bands exclude that class from loss. The cleanliness and phase losses each contribute at weight 0.20 on labeled observations. Real broadcast supervision supplies hit and bounce times. Net, phase, and cleanliness receive synthetic replay supervision during that fine-tune.

V5b adds separate robust local fits in 100, 200, and 400 ms windows before and after each candidate. It uses calibrated unit rays, median pairwise slopes followed by Huber-weighted regression, and features for angular motion, speed and direction change, extrapolated ray disagreement, fit residual, observation counts, span, and gap. Fits exclude the candidate frame. The supplemental WASB replay option imports gaps and normalized wrong-track offsets measured on labeled training recordings.

V5e uses a Viterbi decoder with dead, flight, and rebound states. Its input includes event candidates, cleanliness-weighted phase support, and modest evidence for a change in motion direction from two well-supported fits. It can follow a volley, bounce, net interruption, or multiple bounces. It can also transition without a detected event when the observations support an interruption or a missed bounce. Exported windows can end at the decoded transition to downtime. The event-only decoder uses class-specific temporal suppression and lightweight shot export. Both decoders emit the same per-frame scores from a given checkpoint.

## Protocol

- **Synthetic.** V5a and v5b used the same 8,000 training timelines from the archived v4 dataset and the same 480-timeline validation set. Both ran for 10 epochs at batch size 24 with seed 831 and were scored on the same independent 640-timeline test set.
- **Real fine-tuning.** V5c initialized from v5a. It trained for five epochs of 16 updates with 50% broadcast and 50% synthetic windows per batch. The encoder learning rate was one quarter of the new head's and lower than in pretraining. TrackNet statuses supplied hit and bounce marks for games 1 and 2. Game 3 supplied validation. Broadcast camera fits used tennis-court landmarks and a metric focal estimate from both court axes. Only clips with a checked fixed-camera fit entered the runs. [TrackNet annotation protocol](https://arxiv.org/pdf/1907.03698) · [Court landmark detector](https://github.com/yastrebksv/TennisCourtDetector)
- **Frozen test.** Mar 4, Oct 2, and Mar 9 used the same 10,788 video timestamps, 5,210 WASB observations, and camera geometry as the v4 comparison. They contributed 63 hits, 62 bounces, and four nets and stayed outside v5 training and threshold selection.
- **Operating points.** Each pretraining arm chose class thresholds on synthetic validation by F1 at ±100 ms. V5c was scored with its broadcast-validation hit and bounce thresholds, and as a fixed-threshold comparison using v5a's thresholds. The real set did not provide net coverage, so every v5c operating point used v5a's net threshold. The hard-negative and decoder comparisons used v5a's thresholds.
- **Scoring.** Event matches maximize the number of one-to-one pairs and minimize timing error within the tolerance. A correctly separated shot requires two adjacent reviewed hits in the same live span to match consecutive calls within ±100 ms, with a window exported for the first hit. An interval containing a labeled net interruption is excluded. Downstream success records whether the fixed Stage2 checkpoint produced a single- or two-arc reconstruction for a matched hit. Metric trajectory accuracy needs a separate 3D reference. For v3 and v4, the listed bounce calls come from Stage2 on their original windows.

## Frozen CalTennis results

Event cells show precision / recall in percent. Stage2 success counts reconstructed shots among hits matched at ±100 ms.

| Run | Hit ±50 ms | Hit ±100 ms | Bounce ±50 ms | Bounce ±100 ms | Separated intervals / 53 | Downtime hit calls | Stage2 success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v3 ball-only | 36.7 / 57.1 | 44.9 / 69.8 | 75.7 / 45.2 | 83.8 / 50.0 | 26 | 20 | 43/44 |
| v4 with pose | 34.8 / 49.2 | 40.4 / 57.1 | 73.2 / 48.4 | 80.5 / 53.2 | 17 | 12 | 36/36 |
| v4 with pose inputs absent | 38.2 / 54.0 | 44.9 / 63.5 | 76.3 / 46.8 | 84.2 / 51.6 | 22 | 15 | 39/40 |
| v5a frame events | 24.4 / 47.6 | 32.5 / 63.5 | 33.1 / 67.7 | 38.6 / 79.0 | 15 | 32 | 37/40 |
| v5b + robust motion | 23.5 / 49.2 | 31.1 / 65.1 | 43.6 / 71.0 | 48.5 / 79.0 | 16 | 38 | 39/41 |
| v5c broadcast thresholds | 41.0 / 25.4 | 48.7 / 30.2 | 86.5 / 51.6 | 89.2 / 53.2 | 6 | 7 | 19/19 |
| v5c at v5a thresholds | 21.2 / 52.4 | 26.3 / 65.1 | 39.3 / 67.7 | 45.8 / 79.0 | 15 | 52 | 39/41 |
| v5d continuation control | 21.3 / 46.0 | 27.2 / 58.7 | 34.7 / 67.7 | 40.5 / 79.0 | 13 | 44 | 35/37 |
| v5d ranked-negative pilot | 21.5 / 44.4 | 27.7 / 57.1 | 32.8 / 67.7 | 38.3 / 79.0 | 13 | 42 | 34/36 |
| v5e joint decoder | 28.3 / 47.6 | 34.9 / 58.7 | 37.4 / 69.4 | 41.7 / 77.4 | 18 | 28 | 35/37 |

V5a matched 49 of 62 reviewed bounces at ±100 ms, up from 31 for the v3 Stage2 baseline. It produced 127 bounce calls compared with v3's 37. V5b kept all 49 bounce matches with 26 fewer calls than v5a. Hit performance moved from 44 of 63 matches on 98 calls with v3 to 40 on 123 calls with v5a and 41 on 132 calls with v5b. V5a matched 31 of the 47 reviewed hits without a detection at the reference frame. The v3 baseline matched 36 of those 47.

Broadcast fine-tuning used 28 hits and 23 bounces in four clips. Its validation consisted of one clip with five hits and four bounces. The broadcast-tuned thresholds yielded 19 hit matches on 39 calls. With the v5a thresholds, the same checkpoint matched 41 hits on 156 calls and made 52 downtime calls. This pilot provides limited coverage of recreational-camera failure modes.

The two fresh mining clips came from games 5 and 7. V5c made no scored false hit above its broadcast operating threshold on those clips. The ranked-negative pilot reused six known negatives with scores from 0.023 to 0.156. It yielded 36 hit matches and 42 downtime calls, compared with 37 matches and 44 downtime calls for the same continuation schedule without mined windows. These two clips provide limited evidence about confident mistakes. The empirical augmentation pilot replayed one measured 33 ms miss and one one-frame wrong detection over 128 generated timelines. The pretraining comparisons used the original archived corruption settings.

On the v5d checkpoint, the joint decoder reduced hit calls from 130 to 106 and downtime hit calls from 42 to 28. It separated 18 intervals compared with 13 using peak decoding. Two-arc fits among matched hits increased from 12 to 18. V3 separated 26 intervals with 20 downtime calls. All v5 operating points missed the four real net contacts.

## Synthetic test

| Run | Hit ±50 ms | Hit ±100 ms | Bounce ±50 ms | Bounce ±100 ms | Separated intervals / 3,177 | Stage2 success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v3 ball-only | 84.0 / 81.6 | 93.6 / 90.9 | 94.4 / 37.7 | 97.4 / 38.9 | 2,664 | 3,356/3,435 |
| v4 with pose | 85.2 / 83.0 | 94.2 / 91.7 | 94.9 / 37.8 | 97.6 / 38.8 | 2,713 | 3,387/3,465 |
| v5a frame events | 82.2 / 81.4 | 92.4 / 91.5 | 86.8 / 88.0 | 90.4 / 91.6 | 2,613 | 3,329/3,458 |
| v5b + robust motion | 81.9 / 81.5 | 92.6 / 92.0 | 90.0 / 85.7 | 92.7 / 88.3 | 2,630 | 3,339/3,477 |
| v5c broadcast thresholds | 87.8 / 49.2 | 96.1 / 53.9 | 98.6 / 43.0 | 99.5 / 43.4 | 954 | 1,997/2,035 |
| v5c at v5a thresholds | 79.8 / 79.8 | 91.3 / 91.3 | 87.2 / 87.3 | 90.6 / 90.6 | 2,592 | 3,326/3,451 |
| v5d continuation control | 81.4 / 79.5 | 92.5 / 90.3 | 86.0 / 87.9 | 89.6 / 91.5 | 2,565 | 3,294/3,414 |
| v5d ranked-negative pilot | 81.7 / 79.4 | 92.5 / 90.0 | 85.2 / 88.5 | 88.8 / 92.2 | 2,556 | 3,287/3,402 |
| v5e joint decoder | 81.7 / 77.6 | 92.5 / 88.0 | 88.3 / 75.5 | 91.5 / 78.2 | 2,425 | 3,230/3,324 |

The synthetic v3 row uses the archived ball-only control from the v4 study. Legacy bounce counts use Stage2, which can report one bounce for a window. The frame-event model can report multiple bounces, including later contacts. V5a matched 86 of 101 simulated net contacts on 108 calls at ±100 ms. V5e matched 80 on 88 calls.

The sc4 verification ran 64 Rust tests and 20 Python rally benchmark tests. The v4 checkpoint reproduced its archived calls and shot windows byte for byte. Each v5 run produced exactly one score per original timestamp across all three frozen clips. [Detailed metrics and checkpoint hashes](frame-v5-results.json)

## Reproduction

The three original v4 checkpoints and synthetic files live in the archived sc4 v4 run. The v5 run directory is **~/Projects/snufspin-frame-tagger.CFaAGH** on sc4. Inputs, model checkpoints, tests, training logs, camera checks, and raw per-frame scores are in its inputs, models, logs, court, extra, and eval directories.

For a new calibrated fixed-camera recording, build the input from the original WASB sidecar and its matching calibration. The optional review JSON contains the video hash, inclusive class ranges in the coverage_frames field, and events with zero-based frame and kind fields. Supply the recording group with the review. Clips from the same recording should use the same group.

~~~sh
tools=benchmarks/trajectory/rally-tagger
cargo build --offline --locked --release --manifest-path rust/shot-model/Cargo.toml
bin=rust/shot-model/target/release/snufspin-shot
v4=~/Projects/snufspin-pose-tagger.ygGsi3
run=~/Projects/snufspin-frame-tagger.CFaAGH

python3 "$tools/frame_data.py" wasb track.json calibration.json new-clip new-clip.jsonl
"$bin" infer-rallies "$run/models/v5a" new-clip.jsonl prediction \
  --thresholds "$(cat "$run/eval/v5a/used-thresholds.txt")"
python3 "$tools/frame_score.py" score "$run/inputs/frozen.jsonl" "$run/eval/v5a/frozen" \
  --physics "$run/eval/v5a/frozen/physics.jsonl"

"$bin" train-rally-events "$v4/data" v5a --init "$v4/models/pose" \
  --max-synthetic 8000 --epochs 10 --batch-size 24
"$bin" train-rally-events "$v4/data" v5b --init "$v4/models/pose" \
  --max-synthetic 8000 --epochs 10 --batch-size 24 --motion-features
"$bin" train-rally-events "$v4/data" v5c --init v5a \
  --real-train "$run/inputs/train-real.jsonl" --real-validation "$run/inputs/dev-real.jsonl" \
  --max-synthetic 8000 --epochs 5 --steps-per-epoch 16 --batch-size 16

python3 "$tools/frame_score.py" tune "$v4/data/validation.jsonl" "$run/eval/v5a/validation/frames.jsonl"
python3 "$tools/frame_score.py" mine "$run/inputs/mining-real.jsonl" \
  "$run/eval/mining-v5c/frames.jsonl" hard.jsonl --threshold 0.02 --max-per-clip 3
"$bin" train-rally-events "$v4/data" v5d --init v5c \
  --real-train "$run/inputs/train-real.jsonl" --real-validation "$run/inputs/dev-real.jsonl" \
  --hard-negatives hard.jsonl --max-synthetic 8000 --epochs 5 --steps-per-epoch 16 --batch-size 16
"$bin" infer-rallies v5d "$run/inputs/frozen.jsonl" v5e --joint-events \
  --thresholds "$(cat "$run/eval/v5a/used-thresholds.txt")"
"$bin" infer-real-physics \
  ~/Projects/snufspin-real-physics.5AU8Lg/stage2-fresh-160x4-731-spin-calibrated \
  v5e/shots.jsonl v5e/physics.jsonl
~~~

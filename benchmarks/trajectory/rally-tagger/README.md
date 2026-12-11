# Synthetic rally tagger

The Burn tagger trains from fresh weights on procedurally generated rallies. Each hit changes the velocity and spin at the position reached by the preceding arc. The renderer uses one camera and one exposure clock per rally. Measured noise comes from the [GridTrackNet WASB audit](../../tracking/wasb-audit.md). The 16 gap durations and the two-frame hand latch are in [gridtracknet-noise.json](gridtracknet-noise.json). Near and distant placements share that measured motion. The placement probabilities are simulation settings. CalTennis is reserved for evaluation.

A clean sample tracks the ball, including an out-of-play ball in the dead state. Distractors receive a negative cleanliness label and no phase loss. The first clean in-play observation after each hit supplies its onset and timing target. An entirely missed shot still contributes a reference event. Cropping a rally preserves the original observation labels.

Each detection contributes 35 features including the calibrated ray, two angular jumps, log gaps, and ground-plane position. Two temporal convolutions with dilations 1 and 3 precede a four-layer, four-head transformer of width 160. The model sees no absolute clock feature. Inference takes the central six seconds of each 12-second window at six-second strides. The global decoder skips distractors, requires four retained incoming detections spanning at least 120 ms, and allows the first flight to start before the clip. Positive loss weights are 5 for distractors and 12 for onsets. Decoding corrects the logits for these weights and charges 2 log-score units for ending a flight.

## Reproduction on sc4

Run from the checkout root with a CUDA device available. Use new output paths for each run. Set STAGE2 to the existing real-physics checkpoint directory for downstream reconstruction.

~~~sh
cargo build --locked --release --manifest-path rust/shot-model/Cargo.toml
bin=rust/shot-model/target/release/snufspin-shot
tools=benchmarks/trajectory/rally-tagger
run=outputs/rally-tagger
mkdir -p "$run"
"$bin" generate-rallies "$run/train.jsonl" --rallies 6144 --seed 731
"$bin" generate-rallies "$run/validation.jsonl" --rallies 384 --seed 732
"$bin" generate-rallies "$run/test.jsonl" --rallies 512 --seed 733
"$bin" train-rallies "$run" "$run/model" --epochs 8 --batch-size 32 --seed 731
"$bin" infer-rallies "$run/model" "$run/test.jsonl" "$run/synthetic-pred"
"$bin" infer-real-physics "$STAGE2" "$run/synthetic-pred/shots.jsonl" "$run/synthetic-pred/physics.jsonl"
python3 "$tools/score.py" "$run/test.jsonl" "$run/synthetic-pred"
~~~

For a measured clip, supply a JSONL row with a unique string `id`, the same calibrated pinhole `camera` as a ShotInput, and ordered `samples` containing `time_s` and undistorted `pixel` pairs. Use seconds since the start of the clip. The output file `events.jsonl` gives clip-relative racket times. Each row of `shots.jsonl` has the matching shot ID and unmarked physics input with times relative to that hit.

## CalTennis check

Set CALTENNIS to the snapshot root and PILOT to the directory containing the three cached pilot tracks and their provenance. The [inventory](caltennis-split.jsonl) groups recordings by date, marks duplicate files, and reserves 89 unique videos across 93 files. The [pilot marks](../pilot-flights.json) cover selected flights. The [reviewed intervals](reviewed.json) list all visually identified hits over shorter spans of those same tracks. Frame indices are zero-based and both interval endpoints are inclusive. To score a new review, supply a copy of that file containing only the reviewed clips, each with a continuous frame range and all racket contacts in it. An empty hit list is valid for a quiet interval.

~~~sh
python3 "$tools/pilot.py" "$CALTENNIS" "$PILOT" "$run/short" --reviewed "$tools/reviewed.json"
"$bin" infer-rallies "$run/model" "$run/short/inputs.jsonl" "$run/real-pred"
"$bin" infer-real-physics "$STAGE2" "$run/real-pred/shots.jsonl" "$run/real-pred/physics.jsonl"
python3 "$tools/score.py" "$run/short/marks.jsonl" "$run/real-pred"
~~~

## First run

Epoch 8 had the lowest synthetic validation loss (0.48177). The scorer matches events one-to-one within a fixed tolerance, maximizing match count then minimizing total absolute timing error. The median below is conditional on matching. Removing all labels before inference reproduced the synthetic event and shot files byte for byte.

| Sample | Tolerance | Hits | Calls | Matches | Precision | Recall | Median error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 synthetic rallies | 50 ms | 2,491 | 2,584 | 1,862 | 72.1% | 74.7% | 13.0 ms |
| 512 synthetic rallies | 100 ms | 2,491 | 2,584 | 2,165 | 83.8% | 86.9% | 16.1 ms |
| Three reviewed intervals, 14.9 s total | 100 ms | 10 | 11 | 8 | 72.7% | 80.0% | 25.0 ms |

Six synthetic hits lacked a clean onset. Of 2,584 decoded synthetic shots, 1,455 yielded a two-arc ODE fit, 1,095 used the one-arc fallback, and 34 were unresolved. These counts measure reconstruction coverage. They include incorrect calls.

The short intervals were selected from known active play and reviewed after inference. Racket overlap and occlusion make some frame marks approximate. Mar 4 missed the serve, Oct 2 matched all three hits, and Mar 9 produced three extra calls and one miss at 100 ms. The sample is too small for a general real-world accuracy estimate. Across the full three minutes, 9 of the 15 earlier preliminary marks matched within 100 ms. Most of the 150 calls fall outside fully reviewed footage.

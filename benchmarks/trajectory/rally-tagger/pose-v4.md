# Pose-aware rally tagger v4

On the three frozen CalTennis clips, v4 reduced downtime false calls from 20 to 12 and dropped from 44 to 36 matched hits at ±100 ms. The matched pair used the same synthetic rallies and weight on the timing loss. The ball-only control reproduced the historical v3 event and shot-window files byte for byte.

## Frozen real benchmark

| Model | Matches / calls at ±100 ms | Precision | Recall | F1 | Downtime false calls | Opening hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen v3 | 44/98 | 44.9% | 69.8% | 54.7% | 20 | 6/10 |
| Ball-only control | 44/98 | 44.9% | 69.8% | 54.7% | 20 | 6/10 |
| v4 with poses | 36/89 | 40.4% | 57.1% | 47.4% | 12 | 6/10 |
| v4 with pose input absent | 40/89 | 44.9% | 63.5% | 52.6% | 15 | 6/10 |

| Clip | Matches / references, control → v4 | Precision, control → v4 | Downtime false calls, control → v4 | Live false calls near net, control → v4 |
| --- | ---: | ---: | ---: | ---: |
| Mar 4 | 7/10 → 6/10 | 25.0% → 28.6% | 13 → 7 | 0 → 0 |
| Oct 2 | 22/27 → 17/27 | 64.7% → 51.5% | 0 → 0 | 2 → 1 |
| Mar 9 | 15/26 → 13/26 | 41.7% → 37.1% | 7 → 5 | 2 → 2 |

- **Downtime.** Live false calls increased from 34 to 41. The long Mar 4 pause went from 12 false calls to six, and the long Mar 9 pause went from seven to five. Four of the five surviving Mar 9 pause calls had median retained ball-track speeds above 1,000 px/s. The shot-window proxy kept 84.3% of play with v4 versus 83.4% for the control. It removed 38.9% of downtime seconds with v4 versus 45.0% for the control.
- **Opening contacts and net errors.** Both models matched 6/10 opening marks. V4 recovered the Mar 9 opener at 34.618 s and lost the Oct 2 opener at 56.023 s. A live false call fell within ±300 ms of three of the four net marks, down from four of four for the control.
- **Timing.** At ±50 ms, precision moved from 36.7% to 34.8% and recall from 57.1% to 49.2%. At ±100 ms, v4 recovered three new hits and lost 11 control matches. Nine of those 11 have a distinct v4 call 100–300 ms from the mark. Six of the nine pairs start on a different retained ball observation. V4 recovered one of the nine historical timing near misses and had 19 timing near misses of its own.
- **Missing poses.** With the same v4 checkpoint and both sides absent, 40 of 63 hits matched. That was four more than with the real poses, with three additional downtime false calls. This comparison uses the same ball and camera inputs.

## Synthetic benchmarks

| Split | Model | Checkpoint epoch | Precision / recall at ±50 ms | Precision / recall at ±100 ms |
| --- | --- | ---: | ---: | ---: |
| Validation | Ball-only control | 20 | 82.4% / 79.6% | 92.6% / 89.4% |
| Validation | v4 with poses | 20 | 84.9% / 81.6% | 94.2% / 90.6% |
| Validation | v4, timing weight 0.70 | 20 | 85.0% / 81.4% | 93.7% / 89.7% |
| Test | Ball-only control | 20 | 84.0% / 81.6% | 93.6% / 90.9% |
| Test | v4 with poses | 20 | 85.2% / 83.0% | 94.2% / 91.7% |

The 0.35 pose run picked up 30 matches at ±100 ms on the independent synthetic test. It made one call over 62 all-downtime timelines. The ball control made zero. Doubling the onset timing weight to 0.70 reduced validation matches at ±100 ms from 2,421 to 2,398. At ±50 ms it went from 2,181 to 2,175. The 0.35 checkpoint is the v4 model used for the real and synthetic test comparisons.

## Protocol

The experiment starts at player-tracker `23e5caf`. The optional generator adds player context to the existing rally samples without changing the ball simulation or its labels. A separate seeded random stream drives all player choices. Both training arms read the same synthetic files, with 15,000 training, 480 validation and 640 test timelines. The seeds are 931–933. Training uses seed 831, batch size 32 and 20 epochs. Each checkpoint minimizes its own synthetic validation objective.

The simulator draws singles, doubles and asymmetric drills in a 50%, 30%, 20% mixture. Feet move on the ground plane, approaching the next contact at a bounded speed. The stance is behind the baseline on serves. Racket reach spans 0.5–1.1 m, with variation in swing timing and strength. Some contacts have weak wrist motion. Players can walk or swing during any part of the clip, including deep or near-net positions. A miss or net outcome cannot directly set a player's position or swing. Both arms learn the existing clean-observation onset targets.

Projected boxes determine v4 visibility and clipping. Missing wrists, intermittent track gaps and sustained dropout exercise the same absent-player encoding as the real sidecars. The generator drops both sides throughout 10% of timelines, and drops each side independently with probability 22% in the other timelines. Before clipping and short gaps, this is 29.8% planned full-timeline loss per side. Each ball token receives the nearest simulated pose on the nominal frame clock. Wrist peaks use projected finite differences, with the real sidecar's 35–100 ms spacing and ±80 ms window. The model receives pooled per-side summaries and two calibrated ball features through the existing schema 3.

Removing the pose fields from all 640 test timelines reproduced the frozen v3 ball tracks and contact labels exactly. Of 378,801 test tokens, 74,017 had no visible pose and 43,236 had at least one clipped side. A wrist peak above 2.5 body heights/s was present at 10,106 of 203,759 dead or distractor tokens. Within ±100 ms of a marked hit, peak wrist proximity had a median of 0.446 on the 2,621 synthetic hits with a usable wrist cue. The real equivalent was 0.569 across 53 hits with a usable cue. The comparison uses the measured ball samples, including noisy detections, and pools across both halves of the court.

All real inference uses the previously frozen 5,210 WASB observations over the three clips. Auto-mode pose counts were 2+2 on Mar 4, 1+1 on Oct 2 and 1+2 on Mar 9. The paired input has exactly the same ball timestamps, pixels and cameras as the historical v3 run. Its construction verifies the source video identity on every clip. CalTennis provides evaluation inputs and labels only. The 0.70 timing-weight run is a synthetic validation comparison. The primary pair uses 0.35.

Opening contacts are the first marked hits in the reviewed live spans. Ten spans have one. These marks include returns and other contacts, and the review does not identify serve-specific recall. Net diagnostics count marked net contacts with a live false call within ±300 ms. A timing near miss pairs remaining calls and hits at ±300 ms after fixing the official ±100 ms matches.

## Reproduction on sc4

Use the frozen ball rows and review, three auto-mode pose files with their matched calibrations, and a new output directory. `PILOT` is the directory holding each clip's clean.mp4 and track.json. `BALL` and `MARKS` are the frozen full-review inputs.jsonl and marks.jsonl. `PLAYERS` is the parent of the three auto-mode players.json and calibration.json pairs.

~~~sh
cargo build --locked --release --manifest-path rust/shot-model/Cargo.toml
bin=rust/shot-model/target/release/snufspin-shot
tools=benchmarks/trajectory/rally-tagger
run=outputs/rally-tagger/v4
mkdir -p "$run/data" "$run/models" "$run/context"

"$bin" generate-rallies "$run/data/train.jsonl" --timelines --player-context --rallies 15000 --seed 931
"$bin" generate-rallies "$run/data/validation.jsonl" --timelines --player-context --rallies 480 --seed 932
"$bin" generate-rallies "$run/data/test.jsonl" --timelines --player-context --rallies 640 --seed 933
"$bin" train-rallies "$run/data" "$run/models/ball" --epochs 20 --batch-size 32 --seed 831
"$bin" train-rallies "$run/data" "$run/models/pose" --epochs 20 --batch-size 32 --seed 831 --player-context
"$bin" train-rallies "$run/data" "$run/models/pose-timing" --epochs 20 --batch-size 32 --seed 831 --player-context --timing-weight 0.70

for clip in mar4 oct2 mar9; do
    python -m snufspin player-context "$PILOT/$clip/clean.mp4" \
        --players "$PLAYERS/$clip/players.json" --calibration "$PLAYERS/$clip/calibration.json" \
        --ball-track "$PILOT/$clip/track.json" --rally-id "$clip" > "$run/context/$clip.json"
done
python "$tools/pose_eval.py" pair "$BALL" "$tools/reviewed.json" "$run/context" > "$run/paired.jsonl"

for model in ball pose pose-timing; do
    "$bin" infer-rallies "$run/models/$model" "$run/data/validation.jsonl" "$run/val-$model"
    python "$tools/score.py" "$run/data/validation.jsonl" "$run/val-$model"
done
for model in ball pose; do
    "$bin" infer-rallies "$run/models/$model" "$run/data/test.jsonl" "$run/test-$model"
    python "$tools/score.py" "$run/data/test.jsonl" "$run/test-$model"
    "$bin" infer-rallies "$run/models/$model" "$run/paired.jsonl" "$run/real-$model"
    python "$tools/pose_eval.py" audit "$PILOT" "$tools/reviewed.json" "$MARKS" "$run/real-$model"
done
"$bin" infer-rallies "$run/models/pose" "$BALL" "$run/real-pose-no-context"
python "$tools/pose_eval.py" audit "$PILOT" "$tools/reviewed.json" "$MARKS" "$run/real-pose-no-context"
~~~

The [detailed results](pose-v4-results.json) include checkpoint and data hashes, epoch histories, per-clip timing errors, and every matched or missed reference frame. The three checkpoint directories, logs and raw predictions are in `~/Projects/snufspin-pose-tagger.ygGsi3` on sc4. All 59 Rust tests and 18 Python benchmark tests passed there.

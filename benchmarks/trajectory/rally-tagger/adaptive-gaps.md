# Adaptive bounce gaps on sc4

Use `infer-real-physics --adaptive-bounce-gaps` to opt in. The default remains strict. The [interval scores](adaptive-results.json) and [other-camera residuals](adaptive-views.json) compare identical shot inputs across the strict, adaptive and global 400 ms runs. The global comparison uses the isolated [oracle diagnostic executable](oracle.md) without supplying event labels.

## Behavior

Keep accepted strict solutions. Retry unsuccessful automatic fits only when the learned phase supports a reversal, three approach observations are contiguous and the rebound has at least four measurements. A long crossing must also have opposite signs immediately around the gap. Within the crossing and the next three spacings, the sum of intervals exceeding the normal cadence threshold cannot exceed 400 ms. Later rebound gaps retain the strict limit. The original incoming support rules outside the local check are unchanged. Explicit bounce proposals bypass the retry.

Both arcs must share a physical impact, meet the existing 60% support test at 8 px and individually fit at least three of the four measurements closest to impact within 8 px. A rejected retry leaves the original output untouched. A successful retry adds bridged_gap_s and multiplies the spin standard deviation by the square root of the extended gap duration divided by the ordinary limit. This is a conservative heuristic, not a validated error bound for speed, spin or position.

## Timing results

A success requires consecutive matched hit boundaries and a refined two-arc bounce within 100 ms of the single reference bounce. The March 22 and historical sets use the previous combined path and weak recovery inputs. The review set uses online WASB and includes two training dates for v5b-real, so it is a diagnostic only. The broadcast clips use three existing TrackNet validation and mining clips. The labeled sets were reused for development. The early crossing-only prototype scored 19 for v3 and 18 for v5b-real on March 22. Several failures also had missing frames immediately after impact, motivating the shared budget.

| Set and model | Eligible | Strict | Adaptive | Global |
|---|---:|---:|---:|---:|
| March 22 v3 | 58 | 4 | 23 | 27 |
| March 22 v5b-real | 58 | 3 | 21 | 25 |
| Historical v3 | 41 | 12 | 14 | 14 |
| Historical v5b-real | 41 | 8 | 9 | 9 |
| Review v3 | 37 | 6 | 14 | 15 |
| Review v5b-real | 37 | 4 | 10 | 11 |
| Broadcast v3 | 6 | 3 | 3 | 3 |
| Broadcast v5b-real | 6 | 3 | 3 | 3 |

On March 22 adaptive v3 matched 23 of 23 two-arc bounce calls within 100 ms and v5b-real matched 22 of 23. Global matched 28 of 28 and 27 of 28. Counts include calls outside correctly separated intervals. The global rule achieved more successes without an increase in unmatched March 22 two-arc calls. There is no measured advantage here for the added constraints on timing. The adaptive path guarantees preservation of accepted strict fits.

## Additional footage

Six previously unused 75-second CalTennis views on Feb 18 and Sep 18 lack human event marks. Do not count fits as accurate events. Across the six views v3 returned 24 strict, 32 adaptive and 32 global two-arc fits. V5b-real returned 14, 15 and 15. These are camera views of overlapping play.

Estimate offsets on the first half by maximizing consistency between independent camera rays over ±8 seconds in 1/60 s increments. Require peaks over three times the median in both halves and offset agreement within 34 ms. Two pairs qualified. The third pair gave inconsistent offsets and was excluded. In the second half compare projected 3D positions with the other view's independently tracked pixels. Require six samples per shot, with interpolation across at most 51 ms. Report the median of per-shot median errors.

| Model | Strict | Adaptive | Global |
|---|---:|---:|---:|
| v3 | 24.3 px (10) | 28.1 px (13) | 20.9 px (14) |
| v5b-real | 20.5 px (7) | 22.3 px (8) | 20.5 px (9) |

Coverage differs by arm. Only three additional v3 fits and one additional v5b-real fit were comparable under adaptive recovery. Their median errors were 28.1 px and 31.3 px. The opposite tracker, synchronization and camera calibration all contribute error. This small sample cannot establish superiority for geometry or spin. Keep the experimental options separate from the default.

## Replay

From the sc4 experimental checkout with the prior oracle and weak-path runs available, start with a fresh sibling adaptive directory. The command below uses existing local data and weights. The frozen Stage2 weight SHA-256 remained `7e2acf4855bf1664d81b809c53c389fb341515126e35d600fbb1f5696e8c0405`.

~~~bash
source ~/.cargo/env
export CARGO_TARGET_DIR=$PWD/../adaptive/target
export PYTHONPATH=$PWD:$HOME/Projects/snufspin-tracker-benchmark/deps
py=~/Projects/snufspin-players.DrYe14/.venv/bin/python
b=benchmarks/trajectory/rally-tagger
cargo build --release --locked --offline --manifest-path rust/shot-model/Cargo.toml
CUDA_VISIBLE_DEVICES=1 "$py" "$b/gap_clips.py" 10 11 12 13 65 66
for group in test historical review broadcast fresh; do
  bash "$b/gap_runs.sh" "$group" 1
done
python3 "$b/gap_score.py" > ../adaptive/results.json
OPENBLAS_NUM_THREADS=1 "$py" "$b/gap_views.py" > ../adaptive/views.json
~~~

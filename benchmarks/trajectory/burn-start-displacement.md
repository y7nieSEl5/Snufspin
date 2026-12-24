# Joint drag with start and displacement losses

The new objective broke the one-direction collapse on clean AD validation views. The joint model recovered 92 of 183 increasing-X views, up from zero. It recovered 110 of 120 decreasing-X views, down from 120. Median path RMSE improved by 3.24 m overall, while median average-speed error rose by 2.82 km/h.

The [motion and signed-speed audit](burn-motion-speed-audit.md) replays these checkpoints with static pixels and groups the speed changes by direction outcome.

## Matched training and evaluation

The baseline is the frozen balanced joint-drag checkpoint, `runs/frozen/drag-joint-balanced-64e-step320/`. The new run started from seed 731 on the same 542 training shots, using 64 epochs, the balanced batch cap of 128, AdamW at 0.0003 and 320 updates. The epoch-by-epoch visibility and corruption counts and logged label counts matched. The checkpoint configurations matched apart from the objective. All four Rust tests passed, and the new checkpoint reproduced the pre-save prediction byte for byte in a fresh inference process.

The new loss adds two Euclidean distances in meters to the existing flight loss. The first compares predicted and true XYZ at the first target node. The second subtracts the true end-to-start displacement vector from the predicted displacement vector before taking its length. Each has weight 0.1 and is averaged over metric flight labels. The spin and stroke objective terms used the baseline weights.

Both checkpoints saw the same 119 validation shots in the three reserved camera regions. Clean validation yielded 303 metric views of 101 flights, 303 spin-label views and 355 stroke-label views. Direction is the sign of end-to-end court-X displacement. Counts and metrics are per camera view. Increasing X points toward the cameras.

## Clean validation flight results

| True direction | Flights / views | Path RMSE p50, m, baseline → new | Path RMSE p90, m, baseline → new | Correct direction, baseline → new |
| --- | ---: | ---: | ---: | ---: |
| Increasing X | 61 / 183 | 9.64 → 5.70 | 10.41 → 8.77 | 0/183 → 92/183 (50.3%) |
| Decreasing X | 40 / 120 | 2.88 → 3.77 | 6.09 → 7.46 | 120/120 → 110/120 (91.7%) |
| All flights | 101 / 303 | 7.70 → 4.46 | 10.29 → 8.59 | 120/303 → 202/303 (66.7%) |

| Overall flight error | Baseline p50 / p90 | New p50 / p90 |
| --- | ---: | ---: |
| Absolute average-speed error, km/h | 7.74 / 21.87 | 10.56 / 30.79 |
| Velocity-vector RMSE, m/s | 16.90 / 39.66 | 6.37 / 35.57 |

The direction improvement also appeared with contiguous gaps and with gaps plus wrong tracks. In those conditions, the new model got 85/183 and 83/183 increasing-X views correct, respectively, compared with 0/183 for the baseline in each condition. Its decreasing-X results were 113/120 and 112/120 from 120/120. Overall median path RMSE moved from 7.59 to 4.69 m with gaps and 7.62 to 4.84 m with gaps and wrong tracks. Median absolute average-speed error increased from 7.21 to 10.54 km/h and from 7.17 to 10.54 km/h, respectively.

## Clean validation auxiliary results

| AD class | Labeled views | Baseline recall | New recall |
| --- | ---: | ---: | ---: |
| Groundstroke | 57 | 14/57 (24.6%) | 24/57 (42.1%) |
| Lob | 66 | 60/66 (90.9%) | 60/66 (90.9%) |
| Serve | 132 | 129/132 (97.7%) | 115/132 (87.1%) |
| Short | 21 | 0/21 | 0/21 |
| Smash | 6 | 0/6 | 0/6 |
| Toss | 52 | 0/52 | 0/52 |
| Volley | 21 | 0/21 | 0/21 |

Overall stroke accuracy was 57.2% for the baseline and 56.1% for the new model. Topspin MAE improved from 197.70 to 192.53 rad/s. Sidespin MAE rose from 42.57 to 43.05 rad/s. The class tradeoff was similar under both corruption conditions, where both models had 57.7% overall accuracy. These results come from one matched seed.

## Reproduction on sc4

The new checkpoint is `runs/ad-pilot-start-displacement-64e/drag-joint/` under `~/Projects/snufspin-burn`. The enclosing run directory holds the training log and all six validation summaries with per-camera metrics and stroke confusion matrices.

```sh
bin=rust/shot-model/target/release/snufspin-shot
CUDA_VISIBLE_DEVICES=1 "$bin" train data/shots.jsonl NEW_CHECKPOINT \
  --flight drag --mode joint --flight-objective start-displacement \
  --epochs 64 --batch-size 128 --learning-rate 0.0003 --seed 731
CUDA_VISIBLE_DEVICES=1 "$bin" evaluate CHECKPOINT data/shots.jsonl VALIDATION_JSON \
  --split validation --corruption clean
```

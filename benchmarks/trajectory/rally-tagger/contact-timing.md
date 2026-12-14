# Recovering rejected hit peaks with optional motion evidence

The [September replay](timing-results.json) starts with the existing contact context model and 10 Hz arm support. The timing pass adds 13 calls from 455 rejected ball peaks. All 13 match previously unmatched marks at ±100 ms, including the three clear misses in the [stroke audit](learned-strokes.md#blinded-human-audit-of-september). Nine match at ±50 ms. Every original timestamp, score and matched pair stayed intact.

| September T1–T3 | Matched / calls | Unmatched calls | Precision | Recall | F1 | Separated / eligible |
|---|---:|---:|---:|---:|---:|---:|
| Existing selector | 237 / 266 | 29 | 89.1% | 78.0% | 83.2% | 164 / 266 |
| Same number added by existing score | 245 / 279 | 34 | 87.8% | 80.6% | 84.0% | 172 / 266 |
| Optional timing pass | 250 / 279 | 29 | 89.6% | 82.2% | 85.8% | 181 / 266 |

The control ranks remaining candidates by their original selection score with the same spacing guards and the same number of additions per clip. Each eligible interval spans consecutive marks inside one continuous reviewed live segment. A separated interval requires both ends matched with no intervening call. All 279 calls produced Stage 2 input windows. This measures segmentation only. Downstream trajectory quality has not been evaluated.

| Clip | Rejected peaks | Additional marks reachable at 100 ms | Recovered | New unmatched calls |
|---|---:|---:|---:|---:|
| T1 | 90 | 7 | 2 | 0 |
| T2 | 200 | 18 | 8 | 0 |
| T3 | 165 | 9 | 3 | 0 |

Match the full original list one-to-one to the 304 marks. Freeze these assignments when evaluating incremental recovery. Of 67 unmatched marks, only 34 can pair with a rejected peak. The model recovered 13 of those 34. The remaining 33 without a matching peak require changes upstream, timing correction or review of near-duplicate marks. No marks were removed. Separately rematch the full list for end-to-end totals.

## Limits and comparison across dates

This is an exploratory replay. September recordings were used during design and error analysis. The [assisted hit review](september.md) can favor the original proposals. No September examples or human stroke-audit answers entered training. Zero additional unmatched calls here is a sample result. At a tighter ±50 ms the number of unmatched calls increased from 40 to 44.

For a development check, hold out the tripod or elevated suite in turn. Train the timing model on the opposite suite and refit contact context on the other suite plus historical data. On the four earlier clips only one of 16 reachable misses was recovered, with no new unmatched calls. The development comparison informed threshold choice. At 0.80 the earlier clips gain a false call, at 0.90 they gain no calls. September gains 13 and 10 matches respectively without additional false calls. Keep 0.85 for the experiment. The small development gains and shared footage make testing on new players valuable before enabling it by default.

## Model

* Start from the existing ball peaks, including those below the selector's 0.5 cutoff. Keep all accepted calls. Skip new candidates within 450 ms of an accepted call or a stronger addition. This guard can miss quick exchanges. No independent pose proposals or time shifts are permitted.
* Use the [stroke representation](learned-strokes.md) for each tracked person. A 33-frame sequence at 30 Hz gives 13 candidate centers with 21 frames of context each. Three temporal convolutional networks average logits across left-right reflections and seeds 731–733. For each player evaluate with observed ball coordinates and with the ball masked. Select the player with the strongest minimum center logit across passes. Both maxima must fall within two samples of center.
* Apply sigmoid to the weaker center logit and add half the original selection score capped at a contribution of 0.15. Accept scores at least 0.85. Clamp exported scores to one. These scores are uncalibrated. Missing pose evidence leaves the baseline unchanged.
* Training uses the earlier P2, P3, V4 and V5 clips. Of 136 reviewed times with provisional hitter assignments, 135 produced usable positive player sequences. The other 355 sequences come from other players and ball peaks away from known contacts and uncertain spans. Targets use a Gaussian with a 45 ms standard deviation at contact, zero for negative windows. Training uses mirror symmetry, joint noise, missing observations and whole-ball dropout.

## Reproduction

Use the [September inputs](september.md) and dense pose reports from the [stroke experiment](learned-strokes.md). Set review to the private revision directory, replay to the original frozen stroke replay directory, and out to a new directory. Run from the repository root. The optional timing model uses PyTorch. Omitting the timing flag preserves the original selector.

~~~bash
b=benchmarks/trajectory/rally-tagger
export PYTHONPATH="$PWD"
mkdir "$out"
for k in t1 t2 t3; do
  t="$review/tracks/$k"
  python3 "$b/contact_sequence.py" "$t/contact-input.jsonl" "$t/pred/frames.jsonl" \
    "$review/context/context-model.json" "$out/$k-hits.jsonl" \
    --players "$review/tracks/$k-players.jsonl" \
    --timing-players "$review/attributes/dense/$k-pose.jsonl"
  python3 "$b/shot_flights.py" "$t/gap-only.jsonl" "$out/$k-hits.jsonl" "$out/$k-windows.jsonl"
done
python3 "$b/timing_replay.py" "$review" "$replay" --development
python3 "$b/train_contact_timing.py" "$review" "$out/refit.npz"
python3 "$b/timing_replay.py" "$review" "$replay" --weights "$out/refit.npz"
~~~

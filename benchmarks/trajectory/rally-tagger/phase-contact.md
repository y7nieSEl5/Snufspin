# Continuous contact detection with optional player motion

This is an opt-in offline experiment. The existing [timing selector](contact-timing.md) remains available unchanged. The [replay results](phase-results.json) use the same seven clips, marks, clocks and one-to-one matching as the timing experiment. The 304 September marks include the close pairs. All calls count, including those outside reviewed live play.

| September | Matches at 100 ms | Extra calls | Matches at 50 ms | Separated / 266 | With usable window |
|---|---:|---:|---:|---:|---:|
| Previous timing selector | 250 | 29 | 235 | 181 | 181 |
| Continuous scan with ball score | 263 | 37 | 240 | 195 | 195 |
| Scan with phase model | 261 | 25 | 240 | 199 | 199 |
| Phase plus anchored search | 264 | 24 | 242 | 204 | 204 |
| Full, including wrist restarts | 268 | 24 | 245 | 209 | 207 |
| Replace original track with anchored search and rerun previous selector | 237 | 54 | 201 | 149 | 149 |
| Replace original track with both searches and rerun previous selector | 240 | 66 | 199 | 149 | 148 |

A separated interval needs both consecutive hits inside one live span matched in order with no intervening detection. The last column also requires six samples spanning at least 100 ms in the original Stage 2 input. Two newly separated intervals at T1 28.462 s and T2 137.721 s have insufficient original observations. The new pixel proposals never enter that check. Reconstruction and spin quality remain unmeasured.

| Clip | Reviewed | Matches before → full | Extra calls before → full | Separated before → full |
|---|---:|---:|---:|---:|
| T1 | 52 | 38 → 42 | 5 → 6 | 25 → 30 |
| T2 | 141 | 116 → 124 | 8 → 9 | 86 → 97 |
| T3 | 111 | 96 → 102 | 16 → 9 | 70 → 82 |
| P2 | 50 | 48 → 48 | 1 → 1 | 38 → 38 |
| P3 | 55 | 51 → 51 | 2 → 2 | 41 → 41 |
| V4 | 63 | 17 → 19 | 4 → 4 | 0 → 0 |
| V5 | 43 | 31 → 32 | 2 → 2 | 21 → 22 |

On September the full variant retained all 250 matched marks, recovered 18, removed eight unmatched calls and added three unmatched calls. All eight removals came from the 12 early T3 calls previously associated with far-side marks, and all eight have a matching later call. September lacks bounce annotations. This verifies the timing corrections only. The three new extras are T1 12.529 s, T2 13.797 s (100.1 ms early) and T3 198.298 s. At 50 ms the number of unmatched calls increases from 44 to 47.

## What changed

1. Score each person at 30 Hz using the existing timing ensemble with and without ball coordinates. Take the weaker score for the same person. Proposals can start anywhere on the clock. The phase model uses the maximum wrist speed and proximity per side independently of the timing network.
2. Train a dilated temporal convolution on event scores, track visibility, velocities, wrist motion and proximity. The three outputs represent contact, bounce and a weak proxy for preparation covering 130–750 ms before each hit. Training drops pose and track observations and injects false hit responses at bounces. During selection, strong bounce and preparation evidence, weak observed swing evidence, and a later supported contact are all necessary to remove an early call. Use the original frame clock for new calls and preserve a 450 ms exclusion zone. This can miss quick exchanges.
3. Find transient bright or yellow points on verified video proxies, then map them through the original lens model. Extend coherent tracks up to 200 ms from either end with at least three measured positions. In sparse regions also test runs of five points starting near a tracked wrist. Both searches preserve every original measurement. The alternate view can raise a swing score only at a stricter threshold. Anchored tracks can also corroborate local context calls with strong phase evidence and enough measurements or swing support. Selection scores are uncalibrated.

The anchored search returned 4,873 of 5,706 artificially hidden observations, 4,761 within 12 pixels of the original association. These associations are a proxy. Natural gaps are harder and moving body parts can produce coherent tracklets. In September, 21 of 46 sparse windows reached two positions within ±100 ms with anchored search and 37 with both searches. Matched sparse contacts went from 27 to 38. On V4, the searches filled zero and two of 29 sparse windows respectively and none of those 29 hits matched. Nineteen have no original observation within ±250 ms. Only five have a swing score of 0.65 within ±200 ms. A detector that can reacquire the ball in shadow at the original resolution is the next priority.

## Limits

P and V are each held out in turn from context, timing and phase fitting. The context model also uses historical examples. For September the bundled phase weights use P2, P3, V4 and V5 only. The upstream models reuse footage and the assisted review and thresholds have informed development. These are exploratory comparisons. No new hand labels, September training examples or stroke-audit answers were used.

The [three-seed replay](phase-sensitivity.json) holds the timing model fixed and varies phase training. With synthetic bounce responses the full variant matched 267–268 September hits with 24–27 extras and 208–210 separated intervals. Without injection it matched 266–268 with 26–27 extras and 205–208 separated intervals. The extra training signal has a modest effect and does not consistently improve precision. The bundled seed is 731. Raising the continuous proposal cutoff from 0.65 to 0.80 gives 264 matches and 22 extras on September. The anchored corroboration rule stays fixed. Earlier date folds improved by only three hits and one interval with the bundled model. Check on new recordings before switching defaults.

## Replay

From the repository root use the private [September review](september.md) revision, original P/V review directories alongside it, dense poses and frozen v5b model. Set review, out, dataset, bin and v5b to the revision directory, a fresh output directory, CalTennis root, snufspin-shot binary and model directory. Use Python with PyTorch, NumPy and OpenCV. The pixel step also accepts a local out/lens.json list of calibrations in zero-based caltennis-split.jsonl order 41, 61, 62, 63, 83 when the dataset argument is omitted.

~~~bash
b=benchmarks/trajectory/rally-tagger
export PYTHONPATH="$PWD"
mkdir "$out"
python3 "$b/phase_replay.py" "$review" "$out"
python3 "$b/phase_fit.py" "$review" "$out"
python3 "$b/phase_pixels.py" "$review" "$out" --dataset "$dataset"
python3 "$b/phase_recovery.py" "$review" "$out"
"$bin" --gpu 0 infer-rallies "$v5b" "$out/paired.jsonl" "$out/rerun" --thresholds 0.55,0.55,0.4
"$bin" --gpu 0 infer-rallies "$v5b" "$out/restart.jsonl" "$out/restart-frame" --thresholds 0.55,0.55,0.4
cp "$out/rerun/frames.jsonl" "$out/rerun.jsonl"
cp "$out/restart-frame/frames.jsonl" "$out/restart-frame.jsonl"
python3 "$b/phase_compare.py" "$review" "$out"
python3 "$b/phase_eval.py" "$out" --review "$review"
python3 "$b/phase_sensitivity.py" "$review" "$out"
~~~

For inference the phase-only variant needs no extra video pass. Without dense poses the command falls back to the existing selector. The optional gap and restart arguments each take a track file and its corresponding v5b frame file. The example below runs both variants and verifies their hit times and scores against the replay.

~~~bash
for k in t1 t2 t3; do
  t="$review/tracks/$k"
  for variant in phase full; do
    extra=()
    if [ "$variant" = full ]; then
      extra=(--gap "$out/paired.jsonl" "$out/rerun.jsonl" --restart "$out/restart.jsonl" "$out/restart-frame.jsonl")
    fi
    python3 "$b/phase_contacts.py" "$t/contact-input.jsonl" "$t/pred/frames.jsonl" \
      "$review/context/context-model.json" "$out/$k-$variant.jsonl" \
      --players "$review/tracks/$k-players.jsonl" --timing-players "$review/attributes/dense/$k-pose.jsonl" "${extra[@]}"
    python3 "$b/shot_flights.py" "$t/gap-only.jsonl" "$out/$k-$variant.jsonl" "$out/$k-$variant-windows.jsonl"
  done
done
python3 "$b/phase_eval.py" "$out" --review "$review" --verify-cli
~~~

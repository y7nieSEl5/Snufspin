# Remaining September contact misses

The [full continuous selector](phase-contact.md) missed 36 of 304 reviewed September hits. On the same inputs, a second selection pass recovered **14** while keeping all 268 previous matches at ±100 ms. The [paired results](refine-results.json) use the original one-to-one scorer, clocks, tracks, pose reports and labels. Nothing in the new selector reads the review times or live spans.

| September variant | Matched / 304 | Unmatched calls | Matched at ±50 ms | Separated / 266 | With usable window |
|---|---:|---:|---:|---:|---:|
| Full continuous baseline | 268 | 24 | 245 | 209 | 207 |
| Timing and merging | 276 | 14 | 248 | 222 | 220 |
| Timing, merging and sequence recovery | 282 | 16 | 252 | 227 | 225 |

A separated interval needs both consecutive marks in the same live span matched to consecutive calls. A usable window also needs six original samples covering at least 100 ms under the Stage 2 window builder. The improvement measures input availability. Flight accuracy and spin remain untested. At ±50 ms the sequence variant gained eight matches and lost one.

| Clip | Reviewed | Matched before → sequence | Unmatched before → sequence | Separated before → sequence |
|---|---:|---:|---:|---:|
| T1 | 52 | 42 → 46 | 6 → 3 | 30 → 33 |
| T2 | 141 | 124 → 130 | 9 → 6 | 97 → 106 |
| T3 | 111 | 102 → 106 | 9 → 7 | 82 → 88 |
| P2 | 50 | 48 → 48 | 1 → 1 | 38 → 38 |
| P3 | 55 | 51 → 51 | 2 → 2 | 41 → 41 |
| V5 | 43 | 32 → 33 | 2 → 2 | 22 → 24 |
| V4, stress only | 63 | 19 → 20 | 4 → 4 | 0 → 0 |

## Where the 36 went

The first two rows demonstrate what selection alone can recover with frozen evidence. The other rows are provisional interpretations from the video, local tracks, pose responses and nearby calls. Times below are reviewed seconds rounded to three decimals. All close pairs stay in the denominator.

| Interpretation | Count | T1 | T2 | T3 |
|---|---:|---|---|---|
| Recovered by retiming or merging | 8 | 34.835, 100.000 | 3.921, 40.340, 190.874 | 69.169, 185.385, 214.064 |
| Recovered by adding a missing exchange | 6 | 48.315, 78.979 | 94.611, 110.444, 129.980 | 90.457 |
| Likely residual timing error | 4 | 46.580 | 13.897, 164.548, 183.534 | — |
| Within 17–67 ms of another matched mark | 5 | 17.017, 82.266 | 92.960, 105.572, 209.359 | — |
| Two marks appear to describe one swing | 5 | 83.767, 86.403 | 56.240, 173.490 | 61.078 |
| Uncertain reference time | 1 | — | — | 242.009 |
| Visible swing, incomplete track and mixed scores | 1 | 80.631 | — | — |
| Possibly wrong or one-sided track | 4 | — | 96.246, 147.014, 216.316 | 2.870 |
| Near player outside frame | 2 | — | — | 12.412, 49.733 |

The T1 timing miss is 167 ms late. Three T2 calls miss by six frames each (100.1 ms). Keep the exact 100 ms cutoff. The T2 164.548 s mark also has a nearby possible bounce. At T3 242.009 s the apparent swing precedes the mark by several tenths of a second. These observations alone cannot verify contact times or settle which marks are duplicates. The seven unresolved cases lack sufficient evidence to apportion errors reliably among WASB, association and contact selection.

## Selection and checks

- Pool evidence over the original, gap and wrist-restart views. For each player use the weaker of the two 30 Hz timing responses with and without ball coordinates before averaging across views. Without dense pose the ordinary single-track command retains its original fallback.
- `--refine timing` removes a competing call within 450 ms only with strong bounce and preparation responses, low contact response and a later supported swing. Recenter the survivor with the local contact and ball hit scores. Correct displaced calls near strong swings, limiting small shifts to 50 ms before frame snapping. Larger corrections need weak motion at the old call. Preserve spacing when moving calls.
- `--refine sequence` additionally requires a local swing peak of at least 0.50, nearby phase and ball hit support, and a supported opposing swing at an existing call 0.7–2.5 seconds away. Snap the mean of the three peak times to the camera clock. Added calls cannot anchor later additions. These scores are uncalibrated. Short volleys and isolated feeds can fail these checks.
- Eight additions recovered six marks. The two new unmatched calls at T2 53.237 s and T3 244.728 s have apparent swings but no matching labels. Both count against precision. The timing-only variant avoids those two calls.
- Thresholds were explored on September. With swing cutoffs 0.55 and 0.60 the sequence pass matches 281 and 279 with 16 extras each. Using 0.50 also recovers T2 129.980 s. The only additional unmatched call relative to 0.55 is on V4, which has zero weight in this decision. With phase refits at seeds 731, 732 and 733 the paired September gains are 14, 13 and 12 with zero losses at 100 ms. Unmatched calls change from 24 to 16, 27 to 20 and 25 to 19. These runs share upstream inputs and footage.
- The phase fits for September use only P2, P3, V4 and V5. P and V each use the opposite suite for their evaluation as before. Keep V4 for diagnosis only per the [benchmark decision](../../../docs/trajectory-decisions.md#hit-tagging-and-benchmark-priority). Validate on new ordinary recordings before changing the default.

## Replay

Use the private review and frozen caches created by the [phase replay](phase-contact.md#replay), with the same shell variables. The following commands verify September inference times and scores against replay and check the prior baseline. Omit `--repeat` for the cached phase outputs only.

~~~bash
mkdir -p "$out/remaining-050"
for k in t1 t2 t3; do
  t="$review/tracks/$k"
  python3 "$b/phase_contacts.py" "$t/contact-input.jsonl" "$t/pred/frames.jsonl" \
    "$review/context/context-model.json" "$out/remaining-050/$k-sequence.jsonl" \
    --players "$review/tracks/$k-players.jsonl" --timing-players "$review/attributes/dense/$k-pose.jsonl" \
    --gap "$out/paired.jsonl" "$out/rerun.jsonl" --restart "$out/restart.jsonl" "$out/restart-frame.jsonl" \
    --refine sequence
  python3 "$b/shot_flights.py" "$t/gap-only.jsonl" "$out/remaining-050/$k-sequence.jsonl" "$out/remaining-050/$k-windows.jsonl"
done
python3 "$b/refine_eval.py" "$review" "$out" "$out/remaining-050/refine-results.json" --verify "$out/remaining-050" --repeat
~~~

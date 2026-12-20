# Refining contact windows

Use `--contacts` with the [offline selector](selector.md) to retime directional hits and split a flight before decoding candidate tracks. With the flag omitted, the original boundaries pass through unchanged. This experiment uses saved frame probabilities and an existing swing model. It does not train on pilot labels.

## Replay

Start with raw tagger event and shot files for one recording, including recording ID, shot IDs and directions. Use the same camera, native frame clock, measured pixels and clip as the selector. The pass expects disjoint unfit windows. Do not feed selected physics results back to it.

The adapter uses the existing offline timing model and PyTorch from the live-play benchmark at commit `5c79b50`. Set `LIVE` to `benchmarks/trajectory/rally-tagger` in that checkout. Use the original rally input JSONL and v5b `frames.jsonl`, each with one matching clip ID. Older inputs may lack a digest, in which case verify provenance before pairing with the player file. The adapter uses the player digest for those inputs.

```sh
PYTHONPATH="$LIVE" python benchmarks/recovery/contact_scores.py "$CLIP" \
  inputs.jsonl frames.jsonl players.json "$LIVE/timing-ensemble.npz" contacts.json
python -m snufspin.select_shots --contacts contacts.json \
  --shots shots.jsonl --events events.json --players players.json \
  --candidates candidates.json --crops crops.json --binary "$FITTER" \
  --checkpoint "$CHECKPOINT" --output selected
python benchmarks/recovery/score_selector.py --review review.json selected
```

The contact file contains `id`, `video_sha256`, the v5b `frames` record, `times_s` at 30 Hz and `motion[time][camera side][view]`. Camera sides are near and far. The two views score the same person with and without the ball. Crop proposals remain optional. Without a separate aligned player file the selector can retime using cached scores but cannot split flights.

Inspect `contact_edits.jsonl`, `contact_events.jsonl` and `contact_shots.jsonl` before fit selection. Read the final `events.jsonl`, `shots.jsonl` and `physics.jsonl` by ID for rendering. A proposed hit can still fail the later ownership check.

## Decision rules

- **Retiming.** Use the tagged hitter's side. Require a swing peak of at least 0.75 in both views within 450 ms, with support from the frame hit model within 100 ms. Keep the old time when already supported by motion, or for small changes when the call is centered on a ball peak. Move three quarters toward the swing from the supporting ball peak, then snap to a source frame.
- **Restart after a gap.** The v3 decoder can continue a flight through a gap while forbidding a new start in that same direction. Check for a fresh launch near the tagged player after a gap over 150 ms. Require a frame hit peak, a dense 200 ms or longer departure within the first 300 ms, and swing support for gaps shorter than 450 ms.
- **High reversal.** Fit two local lines independently in image space. Require a clean horizontal reversal on a descending ball, with closest approach near the top of a visible player's box. Both segments must agree near the cut and be supported by a frame hit score. This targets overhead contacts. It does not attempt to identify every racket impact.
- **Window integrity.** Edits require clearance of 450 ms from other calls. Keep original detections on their absolute source clocks, trim overlapping ends, rebase timestamps and reject edits that leave fewer than two points. Each split inherits the original direction. Refitting is required because changing a boundary can change pixel association, speed and bounce timing.

## Paired pilot results

The development replay uses March 4, March 9 and the October 2 pilot, with the previous selector and identical archived crop proposals. Hit matches are one-to-one within 100 ms. A separated interval has consecutive reviewed contacts in one live interval matched to consecutive predictions. The assisted review has 63 hits, 53 eligible intervals and 62 bounce marks. Intermediate rows score cumulative edits to the previous event list. The final replay regenerated fitter inputs and selected trajectories.

| Pass | Calls | Matched hits | Unmatched calls | Within 50 ms | Separated intervals |
|---|---:|---:|---:|---:|---:|
| Previous selector | 83 | 44 | 39 | 36 | 26 |
| Retiming | 83 | 51 | 32 | 40 | 35 |
| Add gap restarts | 85 | 53 | 32 | 41 | 38 |
| Add high reversal | 86 | 54 | 32 | 42 | 39 |

All previous 100 ms hit and bounce matches survived. The October 2 overhead split added one matched bounce, from 38 to 39 overall, with three unmatched bounce predictions unchanged. Nine calls remain inside marked downtime. A separate E2 retiming check moved one call and raised matches from 34 to 35 of 36. E2 had no aligned bounce review and did not test splits. Its assisted hit times coincide closely with the starting calls.

### Seven misses with no call within 500 ms

| Review time | What the original measurements and decoder showed | Final result |
|---|---|---|
| March 4, 54.230 s | A close racket tap. No WASB candidate within 100 ms. The first measurement 200 ms later went to downtime. | Miss |
| October 2, 36.353 s | The first point 150 ms later had an onset score of 0.992. The decoded flight continued in the same direction across a 901 ms gap. | Restart at 36.403 s |
| October 2, 39.706 s | All six nearby measurements remained in one phase through an overhead. The largest onset score was 0.055. | Reversal at 39.673 s |
| March 9, 7.257 s | Nine of ten measured points within 100 ms were far to the right of the hitter, on a background track. The decoder skipped all ten. | Miss |
| March 9, 22.122 s | The primary track switched between regions near x=400 and x=1700. V3 kept fragments from both in the earlier shot. | Miss |
| March 9, 34.618 s | The first departure point scored 0.973 for onset after a 217 ms gap. V3 continued the background flight. | Restart at 34.601 s |
| March 9, 45.179 s | All 11 measured points stayed around x=125. The far player swung around x=430, where WASB gave no candidate within 100 ms. | Miss |

The onset values are sigmoid model scores. Replaying the frozen v3 weights and decoder reproduced all 98 upstream calls within 1 ms. Allowing starts from both additional same-direction states with the same scores recovered both gap examples, but increased unfiltered calls from 98 to 112 and unmatched calls from 54 to 65. The local rules instead use the saved frame scores and window geometry. They do not require instrumenting the decoder.

These clips informed the rules. The precision change from 53.0% to 62.8% and recall change from 69.8% to 85.7% apply only to this replay. A correct time does not establish the correct direction, 3D speed or landing location. Keep the pass opt-in.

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

## Optional recovery from distant swings

Run the adapter above with `--swings` and add `--swing-video clean.mp4` to the selector. Use the exact recording from the candidate cache. The selector checks the video digest, size and frame count. It requires full frame-aligned players, contact scores and at least one existing shot for camera calibration. This experiment targets fixed end-court video at about 60 fps. It adds no dependencies to the default path.

The adapter scans each distant player with all ball samples removed before pose features are built. This avoids choosing the player via the existing ball track. A visible player's local peak of at least 0.30 within ±350 ms can open a search at least 450 ms from another contact. A peak alone cannot create a call.

1. In the next 20–560 ms, look for bright yellow-green spots against both the local background and the same pixels four frames earlier and later. Keep up to 24 peaks per frame, including spots inside visible player boxes. Try fitting outside the boxes first.
2. Fit a quadratic to short straight-line seeds. Count each frame once. Reserve every fourth source frame and its temporal references for confirmation. Require at least eight fitting frames spanning 300 ms, the first within 150 ms, and at least three reserved frames spanning 120 ms. The inlier radius is 4% of player height. These are checks on a local track, not independent test data.
3. Require at least one player height of travel, an initially rising arc with downward curvature, and a launch within 0.65 heights of a visible wrist. Estimate contact at the swing peak plus up to 50 ms, snapped to the source clock and capped one frame before the first observed point.
4. Follow measured spots for up to 2.2 s from the swing, stopping at the next hit or a gap over 140 ms. Allow a single velocity change at a possible rebound. Only the fitter can declare a bounce. Trim an overlapping preceding window and refit both shots. Never transfer the old tail by default.
5. For a new hit, use WASB to check the native path. Do not let it replace the path with a competing ball. Require at least two withheld WASB matches plus the selector's launch penalty before reporting 3D metrics. A hit with insufficient depth support can retain its observed pixels and have unresolved physics.

Inspect `swing_audit.jsonl` for every search and its outcome. `contact_edits.jsonl` still lists the earlier retiming and split edits. Recovered calls carry `source: native_swing` in the contact and surviving event files. Read `decisions.jsonl` for the final fit and ownership checks.

### Development replay before the retry pass

The same three assisted pilot reviews informed this pass. All prior hit matches at 50 and 100 ms and bounce matches at 100 ms survived the full replay.

| Pass | Calls | Hit matches / 63 | Unmatched | Within 50 ms | Separated / 53 | Bounce matches / 62 |
|---|---:|---:|---:|---:|---:|---:|
| Contact refinement | 86 | 54 | 32 | 42 | 39 | 39 |
| Add native departures only | 87 | 56 | 31 | 44 | 41 | 38 |
| Follow the ball and check depth | 87 | 56 | 31 | 44 | 41 | 39 |

- March 9 at 7.257 s had a 0.384 swing peak. The new call at 7.224 s had 22 fitting and seven confirmation frames, then 84 measured positions in total. Zero withheld WASB matches left the 3D result unresolved.
- March 9 at 45.179 s had a 0.958 peak. The new call at 45.179 s had 17 fitting and four confirmation frames, then 86 positions in total. Eleven withheld WASB frames supported the fit. Following the ball recovered the 46.509 s bounce previously attributed to the 43.266 s call. After trimming, that earlier track was outside the court and the selector removed the call. It had been 490 ms late for the 42.776 s mark, which now has no call within half a second.
- The March 9 low reaches at 22.122 and 42.776 s scored only 0.003 and 0.029 within ±200 ms. A diagnostic search centered manually near the first mark found a coherent arc. That search was excluded from scoring. The March 4 tap at 54.230 s is on the near side. These three marks have no call within 500 ms.
- March 4 had seven rejected searches. October 2 had no eligible peak. Nine downtime calls remain across the pilots. On the separate assisted E2 check, both proposals failed the travel or span requirements. Inputs stayed unchanged at 35 matches from 35 calls against 36 marks. E2 used the nearest sparse pose within 25 ms for the crop checks and has no aligned bounce truth.

The phase, reach and travel thresholds are development choices. The measured precision of 64.4% and recall of 88.9% at 100 ms do not establish performance on new footage. A coherent background flight coinciding with a swing is still a possible false positive.


### Player crossings and a single retry after selection

The same `--swing-video` command now permits a trajectory to cross a player. When the exterior fit fails its geometry checks, fit a second arc with all training points. Require at least four exterior fitting frames spanning 75 ms, no gap over 120 ms in the fitting arc, and at least one exterior confirmation frame. Choose the fit before consulting confirmation points. Reject a path when half or more of the fitting points follow the same wrist or ankle at a nearly fixed offset, with at least five observations. The existing flight ownership test still checks the fitted result separately.

Once the selector has rejected calls, retry only the newly unblocked 450 ms intervals. Keep clearance from every surviving call. Do not shorten any retained flight. The ordinary search threshold remains 0.30. A weaker local peak may open a retry only if the last selected flight was headed toward this end and stopped near the player's wrist within 150 ms of that peak. Require a frame hit score of at least 0.50 within 100 ms of the arrival, a coherent incoming track and a close lateral reversal into the new arc. Start the search on the next frame after arrival. The retry never uses review marks or changes the swing model.

Only new windows go through additional fitting. Their raw inputs, variants and fits go to `retry/` if present. The top-level raw windows and fits still describe the first pass. The combined `decisions.jsonl`, `shots.jsonl` and `physics.jsonl` retain rejected IDs for audit. Join the final `events.jsonl` by ID. A retry lists the blocking IDs under `unblocked_by` in `swing_audit.jsonl`. A recovered window in this log can still fail selection.

| Pilot replay | Calls | Within 100 ms | Within 50 ms | Unmatched | Bounces within 100 ms |
|---|---:|---:|---:|---:|---:|
| Previous native pass | 87 | 56/63 | 44/63 | 31 | 39/62 |
| Allow player crossings before retry | 87 | 56/63 | 44/63 | 31 | 39/62 |
| Add the retry with incoming evidence | 88 | 57/63 | 45/63 | 31 | 39/62 |

March 9 had two additional searches. The 0.453 swing at 30.333 s failed the travel check. The 0.029 swing at 42.833 s became eligible after rejection of the 43.266 s call. The tracked arrival ended at 42.743 s. The new hit at 42.776 s matches the marked frame. Its first 25 observations include 13 inside the player box, with 19 fitting and six confirmation points overall. The guard withheld 3D metrics because the fitted launch was incompatible. The retry at the normal swing threshold alone would have added no hit.

The initial pilot windows and all previous hit and bounce times stayed unchanged. Separated intervals stayed at 41/53. The separate E2 check retained the same windows and 35/36 matches. The March 9 block at 22.122 s and the March 4 near-side tap at 54.230 s still have no call within 500 ms. These are development results on previously inspected footage.

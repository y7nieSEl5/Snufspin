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

## Returns after gaps, early serves and replay review

These are three independent opt-ins. Use the same inputs as the native departure experiment, including contact scores generated with `--swings`. For the paired replay, add the following options to the selector command above.

```sh
--swing-video clean.mp4 --continuations --gap-returns --retime-serves --review-weak
```

Score the two outputs separately from the repository root.

```sh
python -m benchmarks.recovery.score_selector --review review.json selected
python -m benchmarks.recovery.score_selector --review review.json --replay selected
```

The first command scores all surviving calls. The second uses the same history as the overlay. Neither uses review marks during selection.

### When to open a search or move a boundary

- **Return after a gap** (`--gap-returns`). A weak far-player swing peak can trigger the existing native search if the preceding hit was headed toward that player and scored at least 0.50 on the swing model. Require a frame hit peak of at least 0.50 within 100 ms and a tracking gap of at least 450 ms ending within 100 ms. Two observations in the next 150 ms must be within 0.65 body heights of the same visible wrist. The native departure still needs its fitting and reserved frames. If accepted, stop the preceding window before the restart or the new contact, whichever comes first. Refit both. A truncated flight with an incompatible launch and no measured bounce keeps its hit but loses its 3D estimates. Inspect `gap_end_s` in `swing_audit.jsonl` and `trimmed_for_return` in the preceding event.
- **Early serve** (`--retime-serves`). Only reconsider a retained original without a measured bounce when the selector declined a better path because of its launch. Require a unique supported crossing with at least four held-out matches and a lead of two over the original. The fitter must predict a serve, a first observation at least 200 ms late and 2.1 m high, a service-box landing and agreement within 45 ms on the bounce between full and reduced fits. Try the source frame immediately before the first measurement, within the 450 ms retiming limit and clear of other hits. Refit the raw suffix. Require the serve classification, raised wrist, zero launch penalty, no loss of held-out support and agreement on the absolute bounce time. See `serves/` for refit inputs and `retimed_serve` in `decisions.jsonl` for an accepted change. The original contact files retain their first-pass timestamps.
- **Replay review** (`--review-weak`). Keep the raw call. Require a measured arm and a nonzero swing peak below 0.30 in the assigned hitter's ±150 ms window. Apply only to unresolved fits or a noncrossing fallback with no supported path and a competing track outside the court. Protect native recoveries, measured bounces, serves, overheads and airborne returns. Inspect `contact_review` in the physics row for the arm and swing measurements. The final display decision is `classification.review_only`.

### Paired development replay

The baseline includes the continuation check from `9ea8904`. Same three reviewed pilots, same source clocks, one-to-one timing matches. Every previous matched hit at both tolerances and every matched bounce at 100 ms survived.

| Output | Calls | Hits within 100 ms / 63 | Unmatched | Hits within 50 ms | Separated / 53 | Bounces within 100 ms / 62 |
|---|---:|---:|---:|---:|---:|---:|
| Previous raw | 84 | 57 | 27 | 45 | 44 | 40 |
| New raw | 85 | 59 | 26 | 47 | 46 | 42 |
| Previous replay | 78 | 57 | 21 | 45 | 45 | 40 |
| New replay | 69 | 59 | 10 | 47 | 47 | 42 |

March 4 moved from 44.890 to 45.320 s and recovered a bounce at 45.870 s. March 9 gained a return at 22.155 s, 33 ms after the mark, plus the bounce at 22.914 s. The 21.192 s hit survived without 3D metrics. Only the March 4 near-side tap at 54.230 s still lacks a call within half a second. October 2 retained 27 matches from 27 displayed calls. The separate assisted E2 check retained 35 matches from 35 calls against 36 marks.

### How sensitive is the review cutoff?

Replaying archived observations through v3, contact refinement and the guarded selector gave the following comparison. These 29 recordings include previously inspected and training footage. They use sparse poses where available and omit crops, native video recovery and continuation joins. Both sides of each comparison use identical inputs. Unknown intervals and approximate labels were masked. D3 and the incomplete E3 review were excluded. These are diagnostic controls with a different starting detector from the original assisted reviews.

| Swing cutoff | Hits within 100 ms / 690 | Unmatched replay calls |
|---|---:|---:|
| Off | 477 | 352 |
| 0.10 | 477 | 289 |
| 0.20 | 477 | 285 |
| 0.30 | 477 | 284 |
| 0.40 | 477 | 283 |
| 0.50 | 476 | 282 |

The sweep holds the original classification context fixed. The full reclassification at 0.30 gave the same counts. A cutoff of 0.50 hid C3 at 34.001 s. A rule based solely on a weak swing and slow arm, even with bounce and stroke protections, lost six reviewed hits. The chosen 0.30 reuses the existing continuation threshold. A larger independent batch is needed before enabling these options by default.

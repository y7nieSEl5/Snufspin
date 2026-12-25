# Competing trajectories after hit detection

This opt-in experiment starts from shot windows supplied by the tagger. The optional [contact pass](contact-windows.md) can correct the boundaries before fitting. It can select a different track, withhold an unreliable 3D fit, or remove an unsupported hit from a separate event list. Input hits, the default WASB track and the fitter stay unchanged.

## Replay one calibrated recording

Use the same video, clock and source pixel coordinates throughout. The external guarded shot-model executable and Stage 2 weights used by the demo are required. The Python tracker installation alone does not include those artifacts.

```sh
python -m snufspin track clip.mp4 --save-candidates candidates.json > track.json
python -m snufspin.select_shots \
  --shots shots.jsonl --events events.json --candidates candidates.json \
  --players players.json --binary outputs/oct2-live-demo/review/snufspin-shot-guarded \
  --checkpoint outputs/caltennis-stereo/targeted/targeted-calibrated \
  --output outputs/selected
```

- Supply one recording per invocation and a fresh output directory. Omit `--players` if pose data is unavailable.
- `events.json` is one object with a video SHA-256 in `video_sha256` and an ordered `hits` array. Each hit has clip-relative `time_s`, optionally its shot `id` and `direction` (`incoming_to_far` along positive court X, `incoming_to_near` along negative X). Older event records without a digest cannot be checked for video identity.
- `shots.jsonl` contains one existing fitter input per hit, in the same order. Each row contains `id` and `input` with the metric camera, `duration_s` and at least two original `detections` with shot-relative `time_s` and `pixel`. Use short hit windows. The association table is quadratic in the number of distinct candidates within a window.
- The WASB export stores frame timestamps and per-frame `blobs` and `weak` lists of [x, y, score]. The pilot audit format with `frames[].candidates` is also accepted. Weak local maxima and connected-component scores have different scales.
- Optional `--crops crops.json` supplies precomputed native-resolution proposals. Use the same `video_sha256` and `timestamps_s` as the candidate cache and a `pixels` array containing one list of [x, y] source-pixel pairs per frame. Use an empty list when no extra measurement exists. The selector does not schedule crops or run another detector.
- Use `events.jsonl` for the filtered calls. Join `shots.jsonl` and `physics.jsonl` by ID. Both retain all original IDs for comparison. The overlay needs the recording ID and hit directions in the source events. Only an accepted [continuation](#flight-continuation) extends a neighboring window.
- Inspect `reject_hit` and `hit_rejection` in `decisions.jsonl` separately from the fit decision. An abstention has an empty detection list, an unresolved result and a null choice in `decisions.jsonl`. Exclude those rows if running the fitter again. The full comparison is in `variants.jsonl` and `fits.jsonl`.

Score one or more clip directories against the pilot review export. Each directory needs one keyed recording in `events.jsonl` and its ID-indexed `physics.jsonl`. The scorer checks the recording ID and any supplied video digest, then matches hits and bounces independently.

```sh
python benchmarks/recovery/score_selector.py --review review.json outputs/selected
```

## How a switch earns support

1. Merge repeated detections from overlapping windows within 8 pixels at width 1920. Keep up to six distinct candidates per frame, preferring official blobs to weak peaks. Never interpolate a measurement.
2. Dynamic programming compares starts, stops and skips using the previous two observations and an optional bounce. Large time gaps cost more. Curvature tolerance grows with speed and time. Local clutter, proximity to hands or feet when pose data exists, and camera rays inconsistent with the court reduce support. Keep up to three distinct paths. Each needs at least four strong observations, 90 ms of span and 20 pixels of extent at the reference width.
3. Remove every fifth frame before a second decoding pass. Associate each full path to a validation path by overlap on the remaining frames. Independently run the existing fitter on the original and alternative tracks, both full and reduced. A withheld frame counts once when the reduced fit projects within 12 pixels of a strong candidate at width 1920. Avoid extrapolation and interpolation through gaps over 150 ms.
4. Compare paths scoring at least 80% of the leading motion score. Require two more withheld matches than a competing path or a resolved original. A replacement must have an incoming flight consistent with the hitter's half and direction. Reject fragments with more missing time before the first fitted sample than observed incoming span. Charge additional evidence for extrapolated starts beyond the baseline runoff. Preserve a resolved bounce over a replacement without a bounce. On insufficient evidence retain a resolved original only if it passes the checks below.

## When to abstain

- Check every resolved track, including the original. A sustained ground-level path, an offset that follows the same wrist or ankle after contact, or a flight mostly beyond the doubles lines and runoff can disqualify a fit. The player checks use court X to identify the two sides. A tagged direction takes priority over an inferred direction.
- Measure the hitter’s arm speed relative to the torso around contact. Near the end of the flight, check whether a receiver moves toward its lateral endpoint or prepares a return. Combine this with launch plausibility, net crossing, distance traveled and withheld votes. For windows under 250 ms, skip the weak-launch and inactivity rules. Missing pose tracks supply no evidence of inactivity.
- A rejected fit clears the displayed speed, bounce, spin and trajectory. Only remove the hit if no credible fit remains and there is a quiet hitter with evidence of a distractor, or both sides show little arm movement with adequate wrist visibility. This second rule can reject calls that never obtained a fit. A clipped window always keeps its hit.
- Decode a separate crop-assisted path with at least four strong observations and four crop measurements. Repeat with every fifth frame removed. Require the same launch check, at least four withheld strong WASB matches, at least as many as the selected track, and a bounce stable to 45 ms across both fits. Only add a missing bounce. Crop pixels never count as validation targets. The saved proposals can still depend on surrounding frames, including withheld ones.

The numerical settings are experimental. A held-out match can still come from a background ball. The detector uses overlapping windows, and hit times and baseline selections come from the full sequence. These checks measure consistency within the same recording. They cannot establish independent accuracy. Resolved originals can still contain clutter. This version has no explicit car, racket or rolling-ball classifier.

## Development replay with player and crop evidence

This comparison starts from the previous selector on 98 automatic windows from March 4, March 9 and the October 2 pilot. All rows share the original motion decoder and its local pose costs. Matches are one-to-one within 100 ms against the same assisted review. Deep downtime means at least 500 ms from both ends of a marked interval. Counts of fits refer to windows starting in that interval.

| Selection | Hits kept | Hits matched / 63 | Hits in downtime | Fits deep in downtime | Bounces matched / 62 | Unmatched bounces |
|---|---:|---:|---:|---:|---:|---:|
| Previous selector | 98 | 44 | 20 | 9 | 36 | 3 |
| Add court and flight checks | 98 | 44 | 20 | 4 | 36 | 3 |
| Also use both players | 82 | 44 | 9 | 1 | 36 | 3 |
| Also allow archived crop paths | 83 | 44 | 9 | 1 | 38 | 3 |

The extra retained hit in the last row had a plausible crop alternative that blocked rejection but lacked a confirmed bounce. The two newly matched bounces were March 9 at 14.748 s and October 2 at 32.566 s. The previous 36 matches survived. Of 53 first bounces in reviewed shot intervals, automatic predictions matched 34 before and 36 after. Using reviewed hit boundaries instead gave 38 and 41. These diagnostics use different windows and cannot be combined.

The final selector returned 66 fits, down from 77. All 41 fits near matched pilot hits survived. A March 4 call at 33.23 s still passed with 15 withheld matches during downtime. On the separate E2 demo all 35 hits survived, but fits fell from 29 to 28. At 22.71 s the estimated arc traveled less than a metre along court X. E2 used sparse player observations for the post-fit checks only and had no crop input or aligned bounce review.

Changing the two-sided inactivity threshold from 0.9 to 0.75, 1.05 or 1.2 body heights per second gave the same 15 removals. These clips informed the rules and thresholds. The review contains repeat bounces, and a timing match does not validate a speed, location or player identity. No new hit times were proposed. Keep this offline until tested on untouched recordings.

## Previous selector replay before rejection and crop recovery

The same guarded fitter and adaptive bounce option reproduced all 71 demo controls exactly. Candidate replays used strong blobs plus weak peaks for E2 and strong blobs plus player observations for the pilot windows. Each row below counts 3D fits returned, including single arcs. Bounce timing is a separate one-to-one comparison within 100 ms of the assisted review.

| Recording | Windows | Resolved before → after | Matched bounces before → after | Unmatched predictions before → after |
|---|---:|---:|---:|---:|
| March 9 | 36 | 30 → 34 | 12 → 15 | 0 → 1 |
| October 2 demo (E2) | 35 | 27 → 29 | No aligned bounce labels | — |
| March 4 | 28 | 13 → 13 | 6 → 6 | 1 → 1 |
| October 2 pilot, separate time range | 34 | 30 → 30 | 15 → 15 | 1 → 1 |

No previously resolved window or previously matched bounce was lost. The launch checks were refined after inspecting these recordings, including a distracting track during reviewed downtime. These results are development evidence. Evaluate on untouched recordings before enabling by default.

On March 9 shots 32–35, the selected paths agreed with 154 of 161 manually retained points and none of the 55 provisionally rejected points at the same frame within 8 pixels. They introduced 34 additional locations that have no point labels. Shots 32 and 33 matched the reviewed bounces within 5 and 7 ms. Shot 34 has a new unmarked bounce and a late first observation, so its launch timing and speed need review. Shot 35 has a single arc.

## Flight continuation

Add `--continuations` to the [contact replay](contact-windows.md#replay) with `--contacts` and `--players`. Include the same `--crops` proposals for both passes when available. This optional check runs after the existing retiming, trajectory selection and any native swing retry. It considers disjoint pairs of adjacent calls once. Rejected hits and native recoveries are protected.

The second call needs a resolved fit, observed arm speed below 0.9 body heights/s and same-side swing agreement below 0.30 within 150 ms. A change of hitter also requires an incompatible fitted launch. This only permits testing a join.

1. Rebase the second window onto the first clock and rerun the existing trajectory selector on up to 3.5 seconds. Within half a second of the boundary, both original tracks must agree with the joint path on at least three measurements and 60% of their points.
2. The path decoded without validation frames must cross the boundary with a gap of at most 200 ms and predict at least four held-out WASB observations nearby, with support on both sides. Crop proposals cannot vote.
3. Refit the joint window with the same guarded fitter. Require agreement with both tracks, a compatible launch, at least four held-out matches and at least as many as either individual fit. Preserve an existing first landing within 45 ms. When both windows have landings, keep the later one only if it has at least four supporting votes and a location. Otherwise leave the pair alone.

Inspect `continuations/` for the refit inputs and results. The retained decision names the absorbed ID in `continuation` and records support in `bridge`. The absorbed row has `hit_rejection=flight_continuation`, `continued_from` and empty measurements and metrics. A second landing in `physics.jsonl` appears in `additional_bounces` on the retained shot clock. The scorer and replay map use it. It supplies no second launch, spin or continuous 3D reconstruction beyond the fit.

### Development results

Against d04449b on three assisted pilot reviews, the check joined March 9 calls at 5.239 and 20.746 s and October 2 calls at 6.573 and 26.916 s. March 4 stayed unchanged. These cases informed the check. First-pass and retry results were reused after matching all generated variant inputs. Joined fits were run afresh.

| Output | Calls | Hits within 100 ms | Consecutive intervals | Bounces within 100 ms |
|---|---:|---:|---:|---:|
| Selector before | 88 | 57/63 | 41/53 | 39/62 |
| Selector with joins | 84 | 57/63 | 44/53 | 40/62 |
| Replay before | 80 | 57/63 | 43/53 | 37/62 |
| Replay with joins | 78 | 57/63 | 45/53 | 40/62 |

The 45 hit matches within 50 ms survived. The new March 9 bounce matches the 5.022 s mark. The October 2 replay regains the 7.057 and 27.511 s marks previously hidden with the extra calls. No adjacent pair in the separate saved E2 control qualified for refitting.

## Shot classification

The selector adds `classification` to each retained, directional hit in `physics.jsonl`. The rally overlay reads it and falls back to the original `stroke` for older files. Classification leaves the original fitter fields, event times and selection decisions intact.

Replay a saved single-clip run with its matching player cache into a new directory using

```sh
python -m benchmarks.recovery.classify_shots outputs/selected players.json outputs/classified
```

Both commands default to `--near-hand auto --far-hand auto`. Handedness is resolved in contact order for each court half and tracker ID. One clear swing or two agreeing votes lock the hand for the rest of the rally. A clear swing needs wrist travel of at least 0.28 body heights and supporting evidence from ball proximity, relative wrist travel or a lateral sweep. Paired grips, missing poses and calls flagged for review cannot set a lock. Later swings never revise earlier labels.

A confirmed serve, new rally ID, preceding net stop or gap over 3.5 seconds starts a new rally. A previous lock can supply a fallback for a continuous track until fresh evidence arrives. Full-frame player streams establish continuity before contact windows are cut. A doubles slot can return while the partner stays visible. Losing both for more than 0.75 seconds, or a singles player for more than 3.5 seconds, starts a new identity interval on that half. The tracker can still swap slots during ambiguous crossings.

The pose field `hand_source` distinguishes a local vote (`contact`), a rally lock (`track`), a previous rally fallback (`prior`), an explicit setting (`override`) and insufficient evidence (`unknown`). The field `hand_lock_id` identifies the contact that established the hand. Unknown hands leave the wing blank.

Use `left` or `right` to override a whole tracker half (near at X=0, far at X=23.77), which can be reversed on screen. For mixed doubles, Python callers can pass `hands={('near', 'near-1'): 'left', ('near', 'near-2'): 'right'}` to `annotate`. Track overrides take precedence. If players change ends or a tracker ID is reassigned, process stable segments separately. For old events without a video digest, check the recording identity before replay.

| Field | Interpretation |
| --- | --- |
| `wing` | Forehand or backhand. The racket wrist is measured relative to the torso from 210 ms before to 160 ms after contact. A large cross-body sweep can override a late contact estimate. Calibrated views intersect wrist, torso and ball rays with the vertical plane at the player’s court X. The net defines forward. Nearly parallel rays and ball offsets that change sign over plausible contact depths abstain. |
| `pose` | Selected track, hand, hand source, paired-wrist evidence, court X in metres, overhead cue and available lateral offsets in player heights and metres (`lateral_m` for calibrated views). Positive offsets face the racket side. With multiple tracks, the early ball must identify a clear candidate. |
| `incoming` | The preceding opponent window must reach this hit. A refined bounce supports `bounced`. A continuous elevated crossing reaching the receiver supports `airborne`. Gaps and uncertain bounces yield `unknown`. |
| `family` | Groundstroke, volley, serve, overhead or null. Groundstroke can fall back to the fitter's groundstroke, lob or short label. Volley requires airborne evidence. Serve requires baseline position and evidence from arm elevation, early flight height or the fitter, with a service-box check for unusual opening poses. |
| `style` | Groundstrokes use the guarded class or signed top RPM (flat within ±300). Serves use the guarded top RPM and the neural vertical-axis component. Low combined spin suggests flat, dominant positive top suggests kick, and dominant side suggests slice. Mixed or insufficient evidence yields null. |

From 100 ms before to 80 ms after contact, measure the image distance between wrists relative to shoulder-to-hip height. The hands can be closer to the camera than the torso, so this check avoids projecting them onto the torso plane. A moving grip with median separation at most 0.25 torso heights and sustained proximity through contact supports a two-handed stroke. With unknown handedness, a paired groundstroke reaching at least half a torso height to one side suggests a backhand. A two-handed forehand can fool this heuristic. This cue never assigns a dominant hand.

The groundstroke `style_source` is `flight`, `pose` or null. Reported spin takes priority. For a pose estimate, median wrist height relative to the torso must rise or fall by at least 0.08 torso heights per phase and 0.55 overall. Slice also requires a low finish. Flat requires a height spread of at most 0.16 torso heights and a lateral sweep of at least 0.25 player heights. The overlay marks these estimates with `(est.)`. Pose never supplies RPM.

The serve thresholds are provisional. The fitter reports uncertainty for the top component only. Its negative value alone cannot identify a slice serve. The overlay shows the top component separately from the serve label.

### Development replay

On the three saved swing-recovery runs at base commit `5ee3a45`, the classifier assigned wings to 32/35 October 2 calls, 6/19 March 4 calls and 13/33 March 9 calls. It assigned groundstroke spin to 32/87 total calls. These are coverage counts across retained detector outputs, including possible false hits. The reference marks identify hit times only.

October 2 at 18.89 s and 59.76 s exercises the ambiguous-wrist fallback on one-handed backhands. At 37.27 s the preceding flight supports a forehand volley. These clips informed rule development. None of the three runs produced a serve call. Evaluate serve recall, serve type and one-handed backhand errors on separately labeled recordings before treating these rules as calibrated.

### Replay filtering

A `classification.review_only` reason keeps an event out of the rally overlay, its history and bounce count. Raw events and fit outputs remain available for hit-detector evaluation. Replay counts from the classification command include review-only events. Reclassify older outputs to apply this filter.

- A fragment traveling toward the supposed hitter or continuing on the opposite half after a same-side bounce can be a continuation of the previous shot.
- A nearly stationary racket wrist only counts against a hit when the launch is incompatible with player position or an unresolved fit has additional contrary evidence. Missing pose alone cannot establish inactivity. Airborne returns, serves and overheads are protected.
- Near the net, a ball above the player's head within 50 ms of contact can corroborate a shoulder-height wrist. This preserves the backhand label on a high overhead even when the incoming track is incomplete.

On the October 2 development replay from `d0b7c2b`, 8 of 35 events were marked for review. The remaining 27 matched all 27 marked hits within 100 ms. The rules were developed on this recording. Neither March replay changed. These checks evaluate event timing only. Of the 27 displayed shots, 25 have speed, 13 have RPM, 2 have only a spin class and 12 lack reliable spin. The overlay indicates unavailable measurements without substituting unguarded predictions.

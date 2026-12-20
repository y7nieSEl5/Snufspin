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
- Use `events.jsonl` for the filtered calls. Join `shots.jsonl` and `physics.jsonl` by ID. Both retain all original IDs for comparison. The overlay needs the recording ID and hit directions in the source events. Removing a hit does not extend either neighboring window.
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

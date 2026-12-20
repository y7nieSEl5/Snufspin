# Competing trajectories after hit detection

This opt-in experiment accepts fixed shot windows from the tagger. It chooses a set of measured pixels for each hit and a matching 3D reconstruction. It leaves the upstream hit list, the default WASB track and the fitter unchanged.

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
- Read the selected `shots.jsonl` and `physics.jsonl` together for the overlay. An abstention has an empty detection list, an unresolved result and a null choice in `decisions.jsonl`. Exclude those rows if running the fitter again. The full comparison is in `variants.jsonl` and `fits.jsonl`.

## How a switch earns support

1. Merge repeated detections from overlapping windows within 8 pixels at width 1920. Keep up to six distinct candidates per frame, preferring official blobs to weak peaks. Never interpolate a measurement.
2. Dynamic programming compares starts, stops and skips using the previous two observations and an optional bounce. Large time gaps cost more. Curvature tolerance grows with speed and time. Local clutter, proximity to hands or feet when pose data exists, and camera rays inconsistent with the court reduce support. Keep up to three distinct paths. Each needs at least four strong observations, 90 ms of span and 20 pixels of extent at the reference width.
3. Remove every fifth frame before a second decoding pass. Associate each full path to a validation path by overlap on the remaining frames. Independently run the existing fitter on the original and alternative tracks, both full and reduced. A withheld frame counts once when the reduced fit projects within 12 pixels of a strong candidate at width 1920. Avoid extrapolation and interpolation through gaps over 150 ms.
4. Compare paths scoring at least 80% of the leading motion score. Require two more withheld matches than a competing path or a resolved original. A replacement must have an incoming flight consistent with the hitter's half and direction. Reject fragments with more missing time before the first fitted sample than observed incoming span. Charge additional evidence for extrapolated starts beyond the baseline runoff. Preserve a resolved bounce over a replacement without a bounce. On insufficient evidence retain a resolved original or abstain.

The numerical settings are experimental. A held-out match can still come from a background ball. The detector uses overlapping windows, and hit times and baseline selections come from the full sequence. These checks measure consistency within the same recording. They cannot establish independent accuracy. Resolved originals can still contain clutter. This version has no explicit car, racket or rolling-ball classifier.

## Development replay

The same guarded fitter and adaptive bounce option reproduced all 71 demo controls exactly. Candidate replays used strong blobs plus weak peaks for E2 and strong blobs plus player observations for the pilot windows. Each row below counts 3D fits returned, including single arcs. Bounce timing is a separate one-to-one comparison within 100 ms of the assisted review.

| Recording | Windows | Resolved before → after | Matched bounces before → after | Unmatched predictions before → after |
|---|---:|---:|---:|---:|
| March 9 | 36 | 30 → 34 | 12 → 15 | 0 → 1 |
| October 2 demo (E2) | 35 | 27 → 29 | No aligned bounce labels | — |
| March 4 | 28 | 13 → 13 | 6 → 6 | 1 → 1 |
| October 2 pilot, separate time range | 34 | 30 → 30 | 15 → 15 | 1 → 1 |

No previously resolved window or previously matched bounce was lost. The launch checks were refined after inspecting these recordings, including a distracting track during reviewed downtime. These results are development evidence. Evaluate on untouched recordings before enabling by default.

On March 9 shots 32–35, the selected paths agreed with 154 of 161 manually retained points and none of the 55 provisionally rejected points at the same frame within 8 pixels. They introduced 34 additional locations that have no point labels. Shots 32 and 33 matched the reviewed bounces within 5 and 7 ms. Shot 34 has a new unmarked bounce and a late first observation, so its launch timing and speed need review. Shot 35 has a single arc.

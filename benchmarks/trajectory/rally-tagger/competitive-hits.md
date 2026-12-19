# Choosing contact times across competing WASB flights

Use [competitive_hits.py](competitive_hits.py) for the next assisted review. It reproduced all 24 [control](reacquire.md) call lists before applying any edits. Across the 18 recent recordings it recovered 14 missed hits and kept every previous match. Four former extra calls disappeared or moved onto a mark, and one new call was unmatched. Keep this detector opt-in pending a new recording-level review.

## Paired development replay

Score each hit at most once within 100 ms. The [per-clip CSV](competitive.csv) records cumulative changes, including tighter matches at 50 ms. Adjacent pairs count consecutive reviewed hits 0.45–2.5 seconds apart with both ends matched and no intervening call. Exclude pairs spanning an uncertain mark or unknown interval. Cuts may connect unrelated points. This diagnostic measures timing and separation only. The review supplies no rally boundaries or 3D truth.

| Cumulative pass | Matches / 154 | Extra calls | Within 50 ms | Adjacent pairs / 105 |
| --- | ---: | ---: | ---: | ---: |
| WASB control | 133 | 9 | 128 | 80 |
| Resolve competing calls | 133 | 7 | 128 | 81 |
| Fit toss and departure | 141 | 6 | 135 | 87 |
| Fit returns | 146 | 6 | 139 | 93 |
| Corroborate near swings | 147 | 6 | 140 | 94 |

| Footage | Marks | Control matches / extras | Final matches / extras |
| --- | ---: | ---: | ---: |
| U | 33 | 30 / 2 | 30 / 2 |
| B | 57 | 56 / 1 | 57 / 1 |
| C1 | 30 | 26 / 2 | 29 / 1 |
| C2 | 16 | 11 / 0 | 16 / 0 |
| C3 | 9 | 6 / 1 | 7 / 1 |
| C4 | 9 | 4 / 3 | 8 / 1 |
| Earlier P2, P3, T1–T3 and V5 | 452 | 421 / 20 | 421 / 20 |

Precision rose from 93.7% to 96.1%, recall from 86.4% to 95.5% and F1 from 89.9% to 95.8% on U/B/C. The earlier six recordings trained upstream heads and serve only as regression checks. Their timestamps remained unchanged. We inspected the U/B/C errors and chose thresholds and timing rules using these clips. Thirteen of the fourteen gains came from C. Reviews were prefilled, favoring existing timestamps. Keep the [independent C result](independent-c.md) separate. B7 and V4 remain excluded. The two uncertain C3 marks are masked and the repeated C4 swing is counted once.

## What changed

- **One swing, competing calls.** Compare the primary contact phase in either time order for calls closer than 450 ms. Drop a weak competitor only with a strong winner. Preserve pairs with opposing swing support. The weak call came first at C1 12.898 s and second at C4 30.904 s.
- **Toss and departure.** The [flight fitter](contact_flights.py) searches full-frame and zoom components simultaneously. A candidate contact and an earlier anchor define a toss velocity after approximate gravity correction. Score support across the rise and fall, extend through gaps up to 133 ms, and fit a departing path with a shared impact position. Count residual support once per time bin and select the best fit before testing for an impulse. A densely measured toss can displace a previous timestamp. C4 moved from 49.439 to 49.606 s. A prior call across a cut no longer blocks a new toss. No cut detector is required. A fitted toss is a proposal source, not a verified serve label.
- **Returns.** Around a bidirectional event peak, fit both sides of each candidate turn. Discount support also explained by one continuous flight. Use signed lateral reversal with neural rescan support, or a steep rising departure following a nearby hit. Reject a slowing vertical rebound with unchanged horizontal direction on the latter path. This recovered B8 at 7.824 s and C4 at 32.771 s. Image velocities scaled at the far baseline cannot establish physical speed or distinguish every bounce from a strike.
- **Near swings.** Strong optional near-side motion, preceding play and an independent ball event and phase response recovered C3 at 56.440 s. Existing calls already used motion. This last row measures the extra rule alone.

Seven misses remain. On C1 at 53.797 s the toss is fragmented. C3 misses 34.001 and 57.791 s, C4 misses the near return at 24.403 s, U6 misses 26.076 s and U7 misses 0 and 7.241 s. The new C1 call at 10.170 s coincides with an apparent far serve on video. It stays an extra under the original labels. The other five extras were already present. No shot-direction breakdown is available.

## Run on one clip

Start from the [refined selection](contact-recovery-b.md) and the [rescan tracks and frame signals](reacquire.md#replay-one-clip). Run this command in place of the final rescan selection command. Use one JSON record per input, a shared source hash and the original exposure clock.

~~~sh
python competitive_hits.py contact.jsonl frames.jsonl selected.json \
  ball.jsonl ball-out/frames.jsonl candidates.json hits.json \
  --zoom zoom.json --players pose-30.jsonl \
  --motion motion.jsonl motion-out/frames.jsonl
~~~

For a ball-only rescan omit both player options. Zoom is optional. For a distorted lens use the same `--lens calibration.json` as the rescan. Read `hits_s` as the complete output. `control_s` is the original merged rescan and `changes` records removals, additions and replacements. New times snap to actual exposures. The supplied track remains unchanged for reconstruction. No additional weights or audio are used.

## Verification

From the [staged joint replay](joint-trials.md#reproduction) run the following. Use fresh output paths. The replay recomputes both original rescans, checks every control time and all three control counts per clip, then evaluates each cumulative pass. The JSON with detailed timestamps stays local.

~~~sh
python "$TAGGER/competitive_replay.py" scored.json --csv competitive.csv
python "$TAGGER/flight_stress.py"
~~~

The [synthetic check](flight_stress.py) generates 100 paired strikes and unhit tosses per frame rate with localization noise, missing samples, a contact outage and a second moving ball. The local service fit matched 84/100 at 30 Hz with two unmatched calls and 89/100 at 60 Hz with one. It made no calls on 200 unhit tosses. These trials share the fitter's gravity model. They test the local mechanism independently of the event network and cannot predict accuracy on new cameras.

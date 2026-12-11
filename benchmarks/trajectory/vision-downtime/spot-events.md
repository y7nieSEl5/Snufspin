# E2E-Spot 008 event spotting and v3 filtering

This follow-up reuses the frozen RGB checkpoint predictions, v3 calls and full CalTennis review of Mar 4, Oct 2 and Mar 9. No models were run again or tuned. The review contains 63 racket contacts and 62 marked bounces. Matching uses the original tagger's one-to-one scorer over each full clip, on source presentation timestamps, with every relevant mark in the recall denominator.

## Native events

We scored the checkpoint's native [non-background argmax export](https://github.com/jhong93/spot/blob/edec4201471beed631bed374bd0b95fcdc8a2f4f/util/eval.py#L57-L105). One-frame non-maximum suppression leaves the six calls unchanged. Near and far labels are pooled within event type because the reference does not assign a court side.

| Native calls | Calls | Within ±50 ms | Within ±100 ms | Precision at 100 ms | Recall at 100 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Swings and serves vs. hit marks | 3 | 3/63 | 3/63 | 100% (3/3) | 4.8% |
| Bounces vs. bounce marks | 3 | 2/62 | 2/62 | 66.7% (2/3) | 3.2% |

All three hit matches were swings. Oct 2 matched 2/27 at 24.458 and 33.300 s, Mar 9 matched 1/26 at 21.221 s, and Mar 4 matched 0/10. v3 matched those same three hits. Native bounce matches were 1/10 on Mar 4, 1/28 on Oct 2 and 0/24 on Mar 9. The remaining bounce call was at 34.540 s in Mar 4's long pause. No predicted bounce fell within 100 ms of a hit mark.

There were **zero native serve calls**. The review records generic hits, so it cannot supply serve-specific recall or a timestamp for the unmarked off-camera Mar 4 serve. As an opening-contact proxy, we used the first marked hit in each annotated live span, including the first span of each clip. E2E-Spot matched **0/10** of these (0/8 when restricted to spans following annotated downtime). Frozen v3 matched 6/10, unchanged with filtering. The review spans delineate activity, so an opening mark can be a return or the continuation of play.

## v3 with the existing activity mask

We kept a frozen v3 call only when its timestamp fell inside a half-open interval from [spot-008-recall-1.5s](intervals.json). The mask retains ±1.5 s around sampled frames with any foreground class probability at least 0.01. It was reused unchanged from the downtime benchmark. No labels are used to form the intervals. v3's inputs, event times and decoder are unchanged.

| Clip | Hit matches / references at ±100 ms | v3 calls before → after | Precision before → after | Downtime false positives before → after |
| --- | ---: | ---: | ---: | ---: |
| Mar 4 | 7/10 | 28 → 15 | 25.0% → 46.7% | 13 → 3 |
| Oct 2 | 22/27 | 34 → 33 | 64.7% → 66.7% | 0 → 0 |
| Mar 9 | 15/26 | 36 → 32 | 41.7% → 46.9% | 7 → 3 |
| Pooled | **44/63** | **98 → 80** | **44.9% → 55.0%** | **20 → 6** |

At ±100 ms, the mask removed 18 false positives, 14 during marked downtime and four during play. Recall stayed at 69.8%, and F1 rose from 54.7% to 61.5%. At ±50 ms, recall stayed at 57.1% (36/63), and precision rose from 36.7% to 45.0%. Both long pauses still had some false calls. Mar 4's 9.08–38.56 s pause went from 12 to two, and Mar 9's 23.62–34.33 s pause went from seven to three. The frozen mask keeps all three Oct 2 pauses, which contained no v3 false calls to begin with.

The mask excluded two labeled hit times, including Mar 9's opening hit at 45.179 s. v3 already missed both. The zero loss of matched calls applies to this snapshot. These results support evaluating E2E-Spot as a v3 filter on more clips. Its native event export recovered few hits on these views.

## Reproduction

[Detailed results](spot-events.json) include input hashes, native labels and timing, all opening marks and the removed v3 calls. Use the frozen full-review inputs from the rally tagger at `e4d1c13` and the RGB outputs described in the [downtime benchmark](README.md). The scorer reuses the original matcher, checks footage hashes, reads the source clock via FFprobe and maps each E2E-Spot frame index to twice that source frame index.

~~~sh
python "$TOOLS/score_spot_events.py" "$PILOT" "$TAGGER/reviewed.json" \
    "$RUNS/spot/008.json" "$TOOLS/intervals.json" "$V3/events.jsonl" \
    "$TAGGER/score.py" > spot-events.json
~~~

The 11 benchmark tests passed on sc4. The original tagger scorer independently reproduced the v3 counts before and after filtering at both tolerances. The saved native call list agreed with argmax of the saved scores.

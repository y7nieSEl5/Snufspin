# Batch E ordinary-court review

This review asks how the [local flight selector](flight-bank.md) performs on ordinary play seen from low behind the baseline. Freeze the selector at `0d90157`. Apply it after competitive selection and near-serve recovery, with the full-frame, zoom, weak and motion caches. Keep all three outputs for a paired comparison. Prefill only the final flight selection. The reviewer can retain, move, remove or add calls.

## Selection before inference

Look for a clear court, good illumination, a single game in view and a camera up to about 3 m high. Screen the footage for simultaneous play, including the neighboring courts. Sparse visual sampling cannot certify every ball in every frame. Preserve every selected window regardless of prediction count. There is no cut keyed to the presence or timing of a hit.

| Clip | Source and nominal window | Behind baseline | Lateral offset from center | Height |
| --- | --- | ---: | ---: | ---: |
| E1 | [CalTennis](https://huggingface.co/datasets/demalenk/caltennis/tree/f87fd59e6eef5ee1d0201c54ebd8f3707da9a476/10_02_2025_08_00_court5), court 5 N1, first 50 s | 6.36 m | 1.61 m | 2.19 m |
| E2 | Same session, court 5 N2, first 100 s | 6.36 m | 1.27 m | 2.21 m |
| E3 | [tennis-video-26](https://huggingface.co/datasets/yonggest/tennis-video-26/tree/aeb8575206245762765933deb5487679c7d63c08/games), 20260113 HL M03 S01 G01, first 50 s | 7.25 m | 0.44 m | 2.32 m |

The two singles views use published intrinsics. E2 uses the published camera pose. On E1 the released pose projected the court too low after the camera settled. Before event inference, refit its rotation and position to the visible lines and net posts in the frame at 19.5 s. Recompute the tracks, player measurements and far crop for that pose. Preserve the original window and full-frame detector measurements. There is some tree shade. The opening camera adjustment settles after roughly 4.5 s in E1 and 7 s in E2. Keep this lead-in. E3 is doubles under floodlights and uses the court fit for the same fixed camera as D1. This tests contact selection with supplied geometry.

These are fresh windows from two familiar sessions. E2 ends at 100.07 s. The old October pilot from the same file starts at 135.00 s. E3 begins about 54 minutes after D1 and 37 minutes before U1 according to the burned-in clocks. A hash and 1 Hz image check against 34 previous clips found no duplicate window. Report each recording separately as well as pooled results. Avoid treating this as three independent camera installations.

## Review and score

The private directory is `outputs/rally-independent-04` in the main checkout. The locked inputs include the source revisions, file identities, camera parameters and detector code checksums. There are 1,502, 5,996 and 3,000 exposures respectively. The silent and audio-enabled review copies of each clip have identical video packets. The only longer frame interval on each clip occurs at the trailing packet beyond the nominal cut. Use the saved timestamps. Audio starts at zero and ends within 103 ms of the video. No media or label files belong in Git.

Run the commands below with `b` pointing to this tagger directory and `run` pointing to the private directory.

~~~sh
python3 "$b/unseen_review.py" "$run" --port 8798 --open
python3 "$b/unseen_review.py" "$run" --score
~~~

Check all in-play racket contacts on the target court, including first and second serves. Ignore tosses, bounces, ball collection and practice swings. Mark uncertain timings as approximate. After all clips are finished, score one-to-one at 100 ms and separately at 50 ms. Apply the same 100 ms exclusion region around approximate marks to all variants. Compare misses, extras and retained prefill frames. Assisted review may favor the displayed detector and its timing.

## Frozen predictions

The SHA-256 digest of the private `frozen.json` is `9ddd886b966181e7c632a1b7f41c5fd5d6fb335b41e6b5c637835d4ae7a0c21d`. The tagger used the same weights as D. Replaying the last two passes reproduced their timestamps and selected flight evidence. The reviewer starts with the flights column. Counts below are predictions pending correction.

| Clip | Competitive | Near serves included | Flights |
| --- | ---: | ---: | ---: |
| E1 | 13 | 13 | 13 |
| E2 | 35 | 35 | 35 |
| E3 | 10 | 11 | 12 |

## Diagnostic replay at review revision 18

E1 and E2 were complete. E3 was still open. The following is a comparison against a saved snapshot, with no change to the assisted session or predictions. Use the normal scorer for the final review. All matches here are retained prefill frames, so tightening 100 ms to 50 ms gives identical counts. This does not independently verify timing.

| Clip | Marks | Matched | Missed | Extra |
| --- | ---: | ---: | ---: | ---: |
| E1 | 21 | 13 | 8 | 0 |
| E2 | 36 | 34 | 2 | 1 |
| E3 draft | 10 | 9 | 1 | 3 |

### Camera history

First reproduce the original primary paths exactly from cached full-frame candidates, weak peaks, native motion and the two rankers. Restart ranking and association at frame 135 of E1 (4.502 s) and 420 of E2 (7.007 s). Only five and three primary observations changed respectively, all within 334 ms of the cut. Rebuild the seven tracks, rerun the same event weights and replay through flight selection. Hold the calibration, frame-level visual measurements and pose estimates fixed. This tests persistence in tracking and selection. It cannot recover measurements lost during the pan.

* Keeping the original clock with empty opening observations preserved all 13 E1 calls exactly. E2 lost the 7.758 s call within a second of the cut. All 32 later calls were identical.
* Rebasing the cut to zero preserved all 13 E1 calls within one frame. E2 also lost 67.501 s and shifted 55.839 to 56.023 s. These later differences disappear with the original clock. They show sensitivity to clip boundaries or time alignment.

E1 missed 1.10 and 2.70 s during camera movement. E2 missed 3.82 s with no usable far torso in the surrounding 400 ms. The E2 call at 55.839 s precedes the revised 56.039 s mark by 200 ms. Inspect 65.082 and 65.282 s together before treating them as two hits. The video appears to show one continuous near forehand. Both marks remain in this comparison.

### E1 after the pan

Five of the six remaining misses were far-player contacts by visual inspection. The final eight marks from 33.51 through 45.42 s all matched. No sustained dead-time switch accounts for the earlier misses. Each of the five far contacts had a usable far torso and at least one wrist on all 11 pose frames within 200 ms, yet the primary swing score peaked at or below 0.10 within 150 ms. The primary track had 0, 0, 0, 1 and 0 samples respectively within 200 ms. The detected far shot at 37.91 s had eight. The review has no stroke-type labels, so a backhand-specific effect remains unmeasured.

| Mark in seconds | What the other tracks showed |
| ---: | --- |
| 6.235 | The bidirectional rescan decoded alone calls 6.369, four frames late. |
| 9.436 | The far view alone calls 9.470. Only two samples lie within 100 ms of its peak. The court recovery pass requires four. |
| 16.272 | There were no full-frame, zoom or weak WASB candidates within 1.1 player heights of the torso within 200 ms. Pixel motion near the wrist gives a restart call at 16.305 when decoded independently. |
| 22.541 | The far view has a 0.73 hit peak at 22.608 but only one nearby sample. Its context score is 0.41, below 0.50. |
| 25.775 | The restart view alone calls 25.809. The far view has only two samples around its event peak. |
| 27.543 | The near player has strong swing evidence (0.94), but the combined primary score peaks at 0.62 versus 0.65 required. The restart score peaks at 0.70 versus 0.75 required. |

The phase decoder uses restart evidence to upgrade joint swing and ball scores. It does not simply import independently accepted restart calls. The court pass screens for four samples before testing a return. The later rescan also checks departure geometry. This combination can miss short, one-sided flights even when a separate view recovers a contact.

### E3 draft

* At 17.351 s the initial call is a toss. At 17.801 s the primary track jumps from x = 1417 to x = 1 on the 1920-wide image. Removing the left-edge segment from 17.80 to 18.15 s, or continuing the toss with 21 nearby raw detections, lets the existing toss check remove 17.351 and keep 18.485. This test held event scores fixed.
* At 22.940 s the selected point switches from (1656, 692) to (824, 580) in one frame. Both paths were visible in the candidate pool. The far player appears to be sending a ball back outside the rally. A far-only replay still calls 22.806. Resolving the track switch alone would leave an activity-classification problem.
* At the added 39.556 s return the primary track follows the left edge while the far view has a call at 39.623. Its event score of 0.568 falls below the return cutoff of 0.65. The swing route needs 0.45 arm evidence and has 0.33.
* At 49.650 s the near player is collecting balls. The primary track is at the left fence immediately before the call. The arm-motion boost can come from any player and increases the context score from 0.30 to 0.55, above the 0.50 cutoff. The outward-flight check lacks a prompt post-contact track.

### Cost of importing alternate calls

Decode restart, multi, far, both and motion independently through sequence and toss correction. In descending score order, accept a new time only if at least 450 ms from all retained times. Relative to the frozen flights this adds three matches and two unmatched calls on E1, zero and eight on E2, one and one on draft E3. This is a post-review diagnostic. Prioritize continuity of the selected ball through the stroke, attribution of motion to the player near that ball, and short one-sided departures with independent support. Test changes on fresh recordings.

The private review-18 directory holds the snapshot, clock controls, stage traces, alternate replays and annotated crops. All replays use the existing weights. No labels or media are stored here.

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

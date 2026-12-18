# Independent hit review B1–B8

This batch tests transfer of the [far-court recovery experiment](court-recovery.md). Freeze all inference at 98b0522 before collecting labels. The only code change for this round is support for showing the combined predictions in the reviewer and scoring the other frozen variants against the same corrections. No thresholds or model weights changed.

## Selection

Use the opening 32 seconds of each fixed end-view recording, or the full recording when shorter. Source packet boundaries may add a few frames. Choose distinct court views before detector scoring. Avoid alternate camera views of the same point and other matches from the six dates used for U1–U6. Retain short clips, poor visibility, unusual perspectives and segments without calls.

| Clips | Public dataset | Recording |
|---|---|---|
| B1–B5 | [Tennis_Data](https://huggingface.co/datasets/BrianGuo/Tennis_Data/tree/85cab057a56de0e45282c6ce875fbbeda194edca) | 001, 002, 010, 013 and 015. SwingVision graphics and possible cuts are present. |
| B6–B7 | [tennis-barokah](https://huggingface.co/datasets/icanhcorpse/tennis-barokah/tree/508533231e54e258b3fcdd7c2ec9872f55d7a40e) | 20251025_trt/IENUGR001_10251120_C001 and 20260414_pointcourt/GH010334. B7 has noticeable wide-angle distortion. |
| B8 | [tennis-video-26](https://huggingface.co/datasets/yonggest/tennis-video-26/tree/aeb8575206245762765933deb5487679c7d63c08/trials) | 20260411_SW_ZY_R01. A new date and venue from a previously used collection. |

The batch is independent by recording from the development clips. Some sources may share players or equipment. Player level is unverified. A visual overlap check samples at 1 Hz and compares downscaled RGB frames with the previous P, V, T and U clips. It cannot rule out every possible shared frame. Camera initialization uses manually estimated court intersections and the existing paint refinement. Test the contact selector separately from fully automatic calibration.

## Protocol

The private run directory is outputs/rally-independent-01 in the main checkout. The source manifest in plan.json records full source object identifiers and byte sizes. Most videos were read by byte ranges. The local source checksums cover extracted windows. The detector encode and review copy must preserve the frame clock, and the audio remux must preserve every video packet. The local overlap.json and preflight.json capture checks. No video or user labels are committed.

Use the original V5b checkpoint and the same pose and motion models as the U batch. Freeze eight variants before review. Only combined predictions are displayed. Check all racket contacts in play on the main court, including both first and second serves. Exclude tosses, bounces, ball collection, practice swings and neighboring courts. Mark uncertain timing as approximate. The review is assisted and can favor the prefilled model, especially at fine time tolerances.

After all clips are finished, compare combined against sequence, toss and multi. Report one-to-one matches within 100 ms, extra calls, missed hits, 50 ms matches and retained prefilled frames. Exclude approximate marks and mask predictions within 100 ms of them identically for all variants. Report each recording, pooled counts, and B1–B5 separately from B6–B8. No downtime or rally separation labels are requested. Archive the frozen scores before inspecting misses or changing any decision rules.

~~~bash
python3 "$b/unseen_review.py" "$run" --port 8795 --open
python3 "$b/unseen_review.py" "$run" --score
~~~

## Frozen batch

The eight clips span 13,956 frames and about 240 seconds. All eight have synchronized review audio. There were no source hash matches or obvious visual duplicates among the eight clips or against the 18 prior P, V, T and U recordings. Only B1 and B7 accepted the extra paint refinement. The other six used their initial camera estimates.

The frozen prediction SHA-256 is `7720e3a108842b06c98f93ee06c586bd9794f79716f3e1c8feea38396e44f354`. The V5b weights SHA-256 is `d430212919260503c26d7ac6580d8e7ae34d71eca8cd83b2523bd8ad5c7494d5`. The local archive.sha256 covers the inference inputs, outputs and comparison scripts.

| Variant | B1 | B2 | B3 | B4 | B5 | B6 | B7 | B8 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Sequence and toss | 3 | 6 | 14 | 7 | 16 | 2 | 0 | 3 | 51 |
| Multi and combined | 4 | 7 | 14 | 7 | 16 | 2 | 0 | 3 | 53 |

These are predictions pending review. Both recovery variants chose identical timestamps. The zoom pass changed the supporting view on B2. Retain B7 in the score even though all variants returned an empty set. The original motion-first track there had just 39 samples across 1,600 frames.

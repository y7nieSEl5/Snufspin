# Batch C hit review

## Protocol

Run the [refined selector](contact-recovery-b.md) from `d94c255` on four new recordings. Fix the windows, calibration inputs and prediction code before scoring. Use the opening 60 seconds of each recording, allowing packet rounding. Select for end view and visibility without using event predictions. Skip two other files whose scoreboards showed the same matchups as B2 and B4. Do not replace a selected clip based on detection quality, number of hits or disagreement between selectors.

| Clip | Public source | View |
| --- | --- | --- |
| C1 | [Tennis_Data, 009](https://huggingface.co/datasets/BrianGuo/Tennis_Data/tree/85cab057a56de0e45282c6ce875fbbeda194edca) | Daylight singles. SwingVision graphics and cuts. |
| C2 | [tennis-barokah, 20260404_Epic/GH010279](https://huggingface.co/datasets/icanhcorpse/tennis-barokah/tree/508533231e54e258b3fcdd7c2ec9872f55d7a40e/20260404_Epic) | Indoor doubles with a wide view. |
| C3 | [tennis-barokah, 20260406_trt/GH010325](https://huggingface.co/datasets/icanhcorpse/tennis-barokah/tree/508533231e54e258b3fcdd7c2ec9872f55d7a40e/20260406_trt) | Indoor play with nearby courts and a wide lens. |
| C4 | [Tennis, 20260801_222604](https://huggingface.co/datasets/Adriannugroho/Tennis/tree/ff5bd67605f15a917403ef692bccbb402699d9a3) | Outdoor under floodlights, 30 fps. |

The private directory is `outputs/rally-independent-02/review` in the main checkout. The manifest records the dataset revisions, source file identifiers and extraction windows. Retrieval used byte ranges. Local source checksums cover the extracted clips. Court initialization uses estimated paint intersections and the existing refinement, so this evaluates contact selection with supplied calibration. The footage tests new recordings. Some players, venues or devices may recur across sources.

Freeze the same eight variants as [batch B](independent-review.md) plus the new refined output. Show only the refined output for correction. The primary comparison is paired against combined. No new detector weights, thresholds or selection rules are fitted on these videos.

Review the main court for racket contacts during play, including serves, returns and volleys. Ignore tosses, ball collection and neighboring courts. Mark estimated timing as approximate. Score one-to-one at 100 ms and 50 ms. Exclude approximate hits and apply the same 100 ms mask around them to every variant. Keep clips with sparse or zero calls. Record any whole-clip timing reliability concern before scoring. Report hits, misses, extras, retained prefilled frames and the effect of individual changes. Assisted review can favor the displayed times. No rally boundaries, shot type or player labels are requested.

~~~bash
python3 "$b/unseen_review.py" "$run" --port 8796 --open
python3 "$b/unseen_review.py" "$run" --score
~~~

## Input checks

The four clips contain 12,544 video frames. The 1 Hz screen compared 32 × 18 RGB frames against each other and the 26 earlier P, T, U, V and B clips. No matching source hashes or obvious duplicate views were found. This coarse screen cannot exclude every shared frame.

Each review copy has audio. The C1 source had nonmonotonic audio timestamps, so its audio was resampled against the source clock. C4 has reordered HEVC packets at the cut. Its first 60 seconds retain every original frame time. After 60 seconds the last two decoded frames are 267 ms apart. The original audio extends through that final frame. Detector and review encodes preserve the source frame clock within 0.1 ms. The audio remux preserves every review video packet.

The paint refinement was accepted on C1 and C4. C2 and C3 kept the initial calibration. Repeated primary detections matched across the full-frame passes. The source checks for ball paths, near and far pose inputs, and frame clocks passed on all four clips.

## Frozen predictions

The frozen file SHA-256 is `52c70e772055b68e99bcc35b55117128cae912e55db8f43288dfe776420c47ed`. The detector, tagger and selector inputs are listed in the private run's checksum manifests. The local reviewer was checked against the exact prefilled frames and both ends of each audio-enabled video.

| Clip | Sequence calls | Combined calls | Refined calls |
| --- | ---: | ---: | ---: |
| C1 | 26 | 28 | 28 |
| C2 | 6 | 7 | 7 |
| C3 | 2 | 6 | 6 |
| C4 | 6 | 6 | 6 |
| Total | 40 | 47 | 47 |

The new pass ran on every clip and made zero edits. A separate replay reproduced every call and score. This batch measures absolute performance, the seven additional calls over sequence and any remaining errors. It cannot establish the precision of the new edits. Preserve this result regardless of review outcome.

## Completed review, revision 86

The archived predictions and all four completed drafts passed verification. The private snapshot in `review-86` preserves the original session and separate score files. The saved review contains 67 marks and no approximate checkboxes. A note on C3 explicitly flags frames 2112 and 2126 as uncertain. Applying the approximate-time mask to both removes two marks and no calls. C4 frames 1532 and 1533 are 33 ms apart during a single visible swing. For the adjusted analysis retain the manually added frame 1533 and drop the prefilled frame 1532 from the reference only. Neither adjustment changes the number of matches or extra calls.

| Reference | Matched within 100 ms | Recall | Extras | Within 50 ms |
| --- | ---: | ---: | ---: | ---: |
| Saved marks | 41/67 | 61.2% | 6 | 39 |
| Exclude two uncertain times | 41/65 | 63.1% | 6 | 39 |
| Also count the C4 swing once | 41/64 | 64.1% | 6 | 39 |

### Adjusted comparison

The refined selector made 47 calls. Precision was 87.2% and F1 was 73.9%. Of the 41 matches, 38 retained the prefilled frame. This limits claims about absolute timing accuracy. The two matches outside 50 ms were both about 67 ms early on C4. Widening the tolerance to 200 or 300 ms recovers only one additional match, a C4 call about 167 ms early.

| Clip | Hits | Matched | Missed | Extra | Recall | Misses with no primary track sample within 100 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 30 | 26 | 4 | 2 | 86.7% | 1 |
| C2 | 16 | 7 | 9 | 0 | 43.8% | 5 |
| C3 | 9 | 5 | 4 | 1 | 55.6% | 3 |
| C4 | 9 | 3 | 6 | 3 | 33.3% | 5 |
| Total | 64 | 41 | 23 | 6 | 64.1% | 14 |

The sequence selector matched 34 with six extras. The full-frame return on C1 and all six additional far-view calls classified by the selector as serves matched reviewed contacts. The reviewer only labeled hits. Both combined and refined matched 41 with six extras. There were no new refinement edits to evaluate.

### Original miss analysis

C2–C4 contributed 19 of 23 misses. Within 100 ms of contact, the primary track had no sample for 14/23 misses and 8/41 matches. Among those 14 misses, 12 had ordinary WASB candidates and 12 had samples in an alternate multi-ball or far path. Presence alone cannot tell whether these points belong to the active ball. Across all 23 misses, 11 never reached a hit score of 0.55 in that window on any of the five input paths. This count overlaps the missing-track cases.

**After review.** Preserve the 41/64 result above as the independent comparison. The [WASB rescan](reacquire.md) reached 47/64 with the same six extras after reviewing C. The [detector comparison](detector-replay.md) is closed. The [updated analysis](contact-prior-work.md#what-the-wasb-rescan-kept) covers the remaining 17 misses, including the uncertainty about ball identity. These are development results.

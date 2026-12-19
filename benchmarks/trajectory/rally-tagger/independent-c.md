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

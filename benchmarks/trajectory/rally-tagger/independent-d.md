# Batch D hit review

## Recording selection

Use the first 50 seconds of each recording, allowing for frame rounding. Select low cameras behind the near baseline, including offset views. Lock the windows and calibration before running the tagger. Retain every selected window regardless of the number of hits or the agreement between detectors.

| Clip | Source at pinned revision | Behind baseline (m) | Lateral offset (m) | Height (m) |
| --- | --- | ---: | ---: | ---: |
| D1 | [games/20260113_HL_M02_S01_G01.mp4](https://huggingface.co/datasets/yonggest/tennis-video-26/tree/aeb8575206245762765933deb5487679c7d63c08/games) | 7.25 | +0.44 | 2.32 |
| D2 | [20260409_PointCourt/GH010330.MP4](https://huggingface.co/datasets/icanhcorpse/tennis-barokah/tree/508533231e54e258b3fcdd7c2ec9872f55d7a40e/20260409_PointCourt) | 4.55 | +1.83 | 2.49 |
| D3 | [20260420_pointcourt/GH010349.MP4](https://huggingface.co/datasets/icanhcorpse/tennis-barokah/tree/508533231e54e258b3fcdd7c2ec9872f55d7a40e/20260420_pointcourt) | 4.45 | +4.02 | 2.18 |
| D4 | [20260427_pointcourt/GH010374.MP4](https://huggingface.co/datasets/icanhcorpse/tennis-barokah/tree/508533231e54e258b3fcdd7c2ec9872f55d7a40e/20260427_pointcourt) | 4.57 | −4.08 | 1.97 |

Camera positions are estimates from court lines. Offset uses court y minus 5.485 m. The automatic paint check kept the supplied calibration for all four clips. D1 uses a pinhole model and D2–D4 use wide-angle calibration. This evaluates detection with supplied calibration.

Compared source and proxy hashes and 1 Hz thumbnails against 30 previous clips and within D. The closest pair was D1 and U1. They share an outdoor camera and recording session, with different matches and on-screen clocks about 91 minutes apart. D2–D4 are indoor recordings at the same venue on three dates. The screen found no repeated play, though it cannot rule out every shared frame. This batch tests new footage and allows venues to recur.

The four audio-enabled review copies preserve all 10,500 detector frame times. The audio starts at zero and ends within 63 ms of the video duration. Repeated full-frame tracking agreed on all clips. Pose timestamps and track identities passed the input checks.

## Assisted comparison

Run the [competitive detector](competitive-hits.md) at `8b0e5c1` unchanged. Freeze the nine [batch C](independent-c.md) variants, the WASB rescan control and the competitive detector. Show only competitive calls for correction. The primary comparison pairs competitive with rescan. Prefilling can favor retained calls and timing.

Review the whole main court for racket contacts in play, including serves. Ignore tosses, ball collection and other courts. Mark uncertain times as approximate. After completion, match each call and mark at most once within 100 ms and separately within 50 ms. Mask the 100 ms neighborhood of approximate marks for every variant. Record any whole-clip reliability issues before scoring.

The private run directory is `outputs/rally-independent-03` in the main checkout. Set `run` to this directory and `b` to the rally-tagger directory with its Python dependencies available.

~~~bash
python3 "$b/unseen_review.py" "$run" --port 8797 --open
python3 "$b/unseen_review.py" "$run" --score
~~~

## Frozen predictions

SHA-256 of `frozen.json` is `58d8e5a5780c9d3a21fc31abde1323e2efefc593486b7cf4ec555757fff43a2a`. Replaying the final detector from the saved tracks, frame scores and refined calls reproduced both sets of times and the complete edit records. The initial session matched every competitive frame. The local server returned the correct video bytes at both ends of all four files.

| Clip | Refined | Rescan | Competitive |
| --- | ---: | ---: | ---: |
| D1 | 7 | 8 | 8 |
| D2 | 5 | 5 | 5 |
| D3 | 0 | 0 | 0 |
| D4 | 2 | 2 | 3 |
| Total | 14 | 15 | 16 |

The only change relative to rescan is a toss-based addition at 16.78 s in D4. This limits what the comparison can tell us about the new rules. Retain D3 in the review even with an empty draft. Accuracy awaits human correction.

## Reviewed results, revision 33

The four completed drafts contain 34 hits. The reviewer flagged D3 timing as inferred under fisheye distortion, poor light and a small ball. Preserve all seven marks, apply the hash-bound D3 exclusion to **every** variant for the primary analysis, and also report the full set. This decision followed review and preceded scoring. All four frozen call lists remain unchanged. The local snapshot is in `review-33`.

| Frozen competitive predictions | Matched within 100 ms | Misses | Extras |
| --- | ---: | ---: | ---: |
| D1 | 7/9 | 2 | 1 |
| D2 | 3/9 | 6 | 2 |
| D3, exploratory | 0/7 | 7 | 0 |
| D4 | 1/9 | 8 | 2 |
| Primary | 11/27 | 16 | 5 |
| All | 11/34 | 23 | 5 |

Primary precision was 68.8% and recall was 40.7% (32.4% including D3). The rescan control matched 10/27, with five extras. Every matched competitive call retained the prefilled frame. This makes the 50 ms score identical and limits what we can infer about timing. The only new call relative to rescan matched the far serve.

### Tracing the failures

- D2 at 14.72 s. The primary track begins immediately after the call and follows the right-hand arc by the divider. Its first 21 samples move from approximately (1205, 365) to (1245, 308) in native pixels. Adjacent play is a plausible source. The 17.62 s false serve came through the far-view recovery pass. Its selected samples around the call cluster around the far players at x = 836–878 rather than the other court. The neighboring ball alone cannot explain both errors. At 36.58 s the ball-only rescan has contact phase 0.87 nearby but fails the outgoing path check at the mark.
- D3. The full-frame WASB pass supplied components in 871/2500 frames and the crop supplied components in 870/2500. Within ±10 frames of each of the seven marks, either pass had components in 109/147 frames, but the primary contact track contained only three samples, all near 13.30 s. The bidirectional rescan retained 141/147 samples, including weak peaks, and still yielded zero accepted hits. At 42.36 s a visible arc approaches the near player while the rescan selects points nearer the center of the image. Candidate coverage includes clutter, other balls and duplicates across views. It does not measure correct tracking.
- D4 at 16.78 s. Replaying the far toss fitter with only zoom components retains the turn at 16.787 s, with 12 occupied bins before and eight after. The full-frame pass alone gives no turn. The fitter can bridge the contact outage. At 38.74 s the near player's toss reaches roughly 15 far-baseline scale units above the baseline and exceeds the five-unit cutoff. Strong full-frame departure measurements start at 38.78 s. The primary contact track has no sample within ±200 ms. The near swing fallback requires an earlier call within 0.5–2.5 s and a swing score of 0.9. Neither condition holds. The rescan passes its departure check at the mark but its phase score stays below 0.01 within ±150 ms.

### Post-review near-serve experiment

[near_serve.py](near_serve.py) uses weak and strong measurements in a vertical plane through the near baseline. Fit a gravity-corrected rising and falling toss, then search exposure times for a shared outgoing trajectory. The projected displacement over time u is approximately proportional to u / (1 + rate × u) as the ball recedes. Check for a raised wrist near the fitted contact and a pause in play. The projected coordinates depend on the supplied calibration and assume a server near the baseline. This pass cannot recover all shots, including serves with no usable pose or too little lateral motion.

Run after competitive detection, passing a separate output path. The saved pose must use the same virtual camera as the track.

~~~bash
python3 "$b/near_serve.py" raw/d4/contact.jsonl replay/d4-competitive.json \
  raw/d4/candidates.json raw/d4/peaks.json raw/d4/d4-30.jsonl output.json \
  --zoom raw/d4/zoom.json --lens raw/d4/cal.json
~~~

Ball-only trials generated false additions across prior recordings. The guarded pass added only 38.70 and 45.78 s in D4, within 40 and 20 ms of the two reviewed contacts. It preserved every earlier call across all four D clips and the 24 [development and regression recordings](competitive-hits.md). D4 rises to 3/9 with two extras. Primary matches rise to 13/27 with five extras. Treat this as a development replay because D4 and prior errors informed the design. Keep the pass optional until evaluated on new recordings.

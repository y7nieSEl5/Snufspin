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

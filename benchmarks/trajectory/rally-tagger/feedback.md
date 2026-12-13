# Does reconstruction feedback improve hit detection?

Prefer B for further experiments. On these five reused behind-baseline clips, feedback gained no hits at 100 ms and displaced two matches per tagger at 50 ms. No automatic cuts were made. Downtime calls measure false events during marked breaks. They cannot establish live footage retention.

## Controls

A uses original CUDA tracks and B the previously computed second-order WASB paths. All arms use identical cameras, including automatic March 22 corrections before tagging and existing historical cameras. This changes the March 22 control relative to earlier tagger runs. All use the same frozen models and 400 ms global physics option. No manual bounce locks. C refits disputed observations with the candidate withheld, applies edits simultaneously to B, then reruns tagging and physics. D repeats that step once on C. No labels are passed to inference.

Protect 100 ms around hits from every preceding arm. Require bracketing detections within 150 ms and a robust local interpolation using at least two measurements per side within 100 ms. Require strong or weak candidates to agree with projected 3D within 8 px and local interpolation within 12 px. Existing pixels require 10 px improvement. Allow weak peaks only for omitted or low-confidence measurements. Only drop an observation if a two-arc fit and interpolation agree within 6 px, both miss the observation by over 35 px and its confidence is below .2. No such drops occurred. A failed reconstruction preserves the observation.

## Aggregate results

127 hits, 113 eligible intervals and 99 single-bounce intervals. Separation requires consecutive matched hits at 100 ms and an exported window. Timed fits also require a two-arc reconstruction and bounce within 100 ms. See [per-clip metrics](feedback-results.json) for precision, recall, matched reference changes and edit counts.

| Model | Arm | Calls | Matches 50 / 100 ms | Separated | Downtime calls | Timed fits |
|---|---|---:|---:|---:|---:|---:|
| v3 | A |169|88 / 100|72|26|34|
| v3 | B |157|90 / 101|75|22|37|
| v3 | C |156|88 / 101|75|21|37|
| v3 | D |156|88 / 101|75|21|37|
| v5b-real | A |134|81 / 95|63|8|24|
| v5b-real | B |119|84 / 95|65|2|30|
| v5b-real | C |118|82 / 95|65|2|29|
| v5b-real | D |118|82 / 95|65|2|29|

The B improvement concentrates in historical footage. March 22 v3 downtime calls rose from 4 to 6. C added 170 and 149 points respectively and swapped 3 and 1. The second round added 12 and 10 points and swapped one each. Both passes preserved all previous contact neighborhoods. Protecting existing contacts limits potential gains near them, and shot-local queries cannot rescue missing windows.

[Opposite baseline check](feedback-stereo.json) uses the prior March 22 paint-calibrated view 58 with a −321 ms offset, after 45 s and interpolation gaps at most 52 ms. Compare distances to the corresponding epipolar line on identical added frames. Median errors for straight interpolation versus C were 3.09 vs 5.69 px (54/99 frames) and 3.09 vs 5.40 px (52/89). This only checks one dimension and depends on the auxiliary tracker. It provides no true ball coordinates. Test contact proposals near missed shot boundaries separately before relying on physics for detection.

## Replay

Use the sc4 checkout and artifacts of weak-paths.md, auto-paint.md and paint-check.md. Choose a new run directory and an available GPU. Only aggregate files belong in Git.

~~~bash
b=benchmarks/trajectory/rally-tagger
run=../feedback-repeat
"$py" "$b/feedback.py" "$run"
for m in ball v5b-real; do
    "$py" "$b/feedback.py" "$run" "$m" 1
    "$py" "$b/feedback_loop.py" "$run" "$m" 1
done
"$py" "$b/feedback_score.py" "$run"
"$py" "$b/feedback_stereo.py" "$run"
~~~

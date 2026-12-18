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

These counts were frozen before review. Both recovery variants chose identical timestamps. The zoom pass changed the supporting view on B2. The original plan retained B7 even with no predictions. The reviewer later reported clip-wide timing uncertainty, as documented below. The original motion-first track there had just 39 samples across 1,600 frames.

## Completed review, revision 28

**The primary set covers B1–B6 and B8.** After review, the reviewer reported that poor visibility on B7 made the seven marked contact times largely estimates from the flow of play. The per-hit flags did not capture that uncertainty. Exclude the entire clip from every primary comparison and from timing supervision. Preserve the raw marks and retain B7 for low-light diagnostics. This is a post-review change to the original plan. The frozen tagger returned no calls on B7 and its original track contained only 39 samples. That remains a coverage failure. If all seven estimates were counted as hits, the original eight-clip pool would give 49/64 (76.6%) recall with the same four extras. This sensitivity calculation does not require assuming any of those seven timestamps is exact.

The [scoring policy](independent-exclusions.json) is saved as `review-exclusions.json` beside `frozen.json` in the local run and its `review-28` snapshot. The scorer checks the prediction hash and clip keys, then skips excluded clips before matching. Keep the policy with any copy of the run. The session and predictions are unchanged. The original eight-clip scores are archived locally in `review-28/as-planned.json`.

### Frozen results

The [paired report](independent-results.json) uses ±100 ms one-to-one matching. All 49 combined matches were left on the exact prefilled frames, so the ±50 ms count is also 49. Assisted review cannot establish independent frame-level timing accuracy. All rates below describe only the seven primary clips.

| Variant | Matched / 57 | Missed | Extra | Precision | Recall | Matched at 50 ms | Same frame as review |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ball context | 39 | 18 | 3 | 92.9% | 68.4% | 39 | 39 |
| Phase | 47 | 10 | 4 | 92.2% | 82.5% | 47 | 44 |
| Full, timing, sequence or toss | 47 | 10 | 4 | 92.2% | 82.5% | 47 | 47 |
| Multi or combined | 49 | 8 | 4 | 92.5% | 86.0% | 49 | 49 |

| Clip | Reviewed | Combined matches | Misses | Extras |
|---|---:|---:|---:|---:|
| B1 | 4 | 3 | 1 | 1 |
| B2 | 8 | 7 | 1 | 0 |
| B3 | 14 | 14 | 0 | 0 |
| B4 | 8 | 6 | 2 | 1 |
| B5 | 17 | 15 | 2 | 1 |
| B6 | 2 | 1 | 1 | 1 |
| B8 | 4 | 3 | 1 | 0 |

B1–B5 with SwingVision graphics yielded 45/51 matches and three extras. B6 and B8 yielded 4/6 and one extra. The latter sample is too small to infer an effect from the graphics. The multi-ball and serve model added the B1 opening serve and a B2 return over sequence. No existing matches were lost. Adding the zoomed view produced identical timestamps on these clips. Keep both variants available pending more independent data.

### Failure analysis

The following action and side assignments are visual interpretations from the footage. The reviewer only marked hits. The local `review-28` directory includes frame strips, event scores and the alternate-view proposal trace.

- Five of eight misses appear to be far-side serves. The original track has 7–11 samples within ±100 ms of each, but the original event head peaks at only 0.08–0.21 in those windows. Neither alternate view produced a qualifying peak in time for the first serves in B2 and B4. The second missed B4 serve had a qualifying peak, but an existing call during the toss 1.2 seconds earlier made the selector treat it as a return. B6 had a candidate at the reviewed time with weak serve evidence.
- On the B1 serve and B5 far return, accepted calls came 272 ms and 153 ms early. The 450 ms exclusion window then blocked alternate peaks within 17 ms and 52 ms of the respective marks. Each counts as one miss and one extra. Test replacing an existing call when a better-supported alternative arrives within the same window. Preserve one call per contact.
- The late B5 near-side miss had a displaced original track. Both alternatives had strong event scores, but their image positions fell outside the far-side search region. B8's missing far return had only three original samples within ±100 ms and weak corroboration at the alternate peak.
- The other two extra calls coincide with the B4 toss and a B6 high-five between points. Motion from a high-five can resemble a swing. Keep player pose auxiliary.

Prioritize a far-serve proposal that can run without a strong generic hit peak. Test it alongside local timing replacement on development footage. Preserve these frozen results before any tuning.

# Frozen contact transfer check, December 18, 2026

Use the [sequence selector](contact-refinement.md) at `dcc6d31` with no threshold or weight changes. Two separate experiments address different questions. Neither uses V4 for evaluation. Raw video, model inputs and assisted labels stay outside Git.

## Independent labels with third-party tracks

All four amateur clips from D. Soeiro-Vuong’s [RallyArb release](https://github.com/David-dsv/tennis-bounce-hit-benchmark/tree/ee2ee008cdda0e65fd3ce3dd4c511538d8dc45ce) were scored together (two dev and two test clips, CC BY 4.0 data). This is a project-specific hit-only transfer test. The [source descriptions](https://github.com/David-dsv/tennis-bounce-hit-benchmark/blob/ee2ee008cdda0e65fd3ce3dd4c511538d8dc45ce/SOURCES.md) give limited provenance. These fixture files were new to this experiment. Cross-dataset identity of every source player and recording is unverified.

Use only in-frame ball measurements marked real, with the supplied body keypoints sampled on the 10 and 30 Hz clocks. Infer the side of lone detections by comparing box bottom with the midpoint of median near and far box bottoms from paired frames. The fixture digest occupies the input video identity field. These measurements use another detector and tracker. Original videos and calibrated cameras are unavailable. Use the same nominal end camera for all four, including the grazing view. The pixel searches and our WASB/pose stack cannot run on this release.

Freeze predictions for all focal lengths before reading labels. Match one-to-one at ±100 ms with a secondary ±50 ms check. Include serves, exclude tosses, and ignore matched calls at the 12 grass events explicitly tagged far because that half was unreadable. Retain other far-side contacts. Counting all 12 as targets yields 37/90 instead. These results use different rules from the official joint bounce and hit benchmark.

| Nominal 1500 px | Matches / marks | Extra calls | Matched at ±50 ms |
|---|---:|---:|---:|
| Ball context only | 32 / 78 | 21 | 26 |
| Phase with player motion | 37 / 78 | 27 | 29 |
| Timing refinement | 37 / 78 | 27 | 29 |
| Sequence refinement | 37 / 78 | 27 | 29 |

| Sequence by recording | Matches / marks | Extra calls | Near | Far |
|---|---:|---:|---:|---:|
| Felix, phone | 10 / 22 | 4 | 5 / 12 | 5 / 10 |
| Indoor clay | 10 / 18 | 9 | 7 / 10 | 3 / 8 |
| Outdoor clay | 10 / 26 | 5 | 10 / 13 | 0 / 13 |
| Grass | 7 / 12 | 9 | 7 / 12 | Excluded |

Sequence matched 36 with 24 extra calls at 1100 px and 37 with 22 extra calls at 1900 px. No focal length was selected using these results. Of 41 misses at 1500 px, 16 had fewer than two measured points within ±100 ms. The remaining 25 passed that count, which cannot establish that the points track the correct ball. Only one miss had a call within ±200 ms. Nine of 27 extra calls were within 100 ms of a labeled ordinary bounce. Avoid attributing all misses to the tagger or treating this as the system's raw-video accuracy.

To reproduce, set `b` to the absolute rally-tagger directory in this checkout. In a fresh working directory place the pinned release under `rallyarb/` and the frozen September context model in `context-model.json`. Use its SHA-256 `5c4ac98b7a065f90b3e35ba2d87ccbd4cfdcd75e0f11e39ef9bd3c261cf36cec`. Set `bin` and `v5b` as in [September](september.md#reproduce-on-sc4). The v5b-real weights have SHA-256 `d430212919260503c26d7ac6580d8e7ae34d71eca8cd83b2523bd8ad5c7494d5`.

~~~bash
python3 "$b/amateur_transfer.py" prepare
for f in 1500 1100 1900; do
  "$bin" --gpu 0 infer-rallies "$v5b" "arb/input-$f.jsonl" "v$f" --thresholds 0.55,0.55,0.4
  cp "v$f/frames.jsonl" "arb/frames-$f.jsonl"
done
python3 "$b/amateur_transfer.py" predict
python3 "$b/amateur_transfer.py" score
~~~

## New raw footage

Take the first M01 rally per recording date in [tennis-video-26](https://huggingface.co/datasets/yonggest/tennis-video-26/tree/aeb8575206245762765933deb5487679c7d63c08/rallies) in date order. All six show doubles. Also use cam2 from the [Meiji Tennis-Lab sample](https://huggingface.co/datasets/Motoki098/tennis-lab-multiview-sample/tree/35fb8b5a8819f405ce722d73d9448f4c34327986), the end view of a single exchange. Do not count synchronized views as independent recordings. Skill levels are unverified. The sample contains selected rallies, so it cannot validate match-length downtime removal.

| Key | Source | Frames | Ball calls | Sequence calls |
|---|---|---:|---:|---:|
| U1 | 20260113 HL | 1922 | 6 | 6 |
| U2 | 20260303 HL | 1758 | 2 | 2 |
| U3 | 20260310 HL | 724 | 2 | 2 |
| U4 | 20260314 XX | 903 | 3 | 4 |
| U5 | 20260317 HL | 1001 | 4 | 5 |
| U6 | 20260328 CB | 1819 | 3 | 3 |
| U7 | Meiji cam2 | 1010 | 5 | 6 |

Verified the source checksums and frame clocks through the 1920×1088 detector encode and 1280×726 review proxy. Camera initialization used manually estimated court intersections with a pinhole model. Automatic paint refinement accepted U4–U6. The other four retained the initial geometry. Camera estimation here is assisted. All seven weak-peak passes reproduced the ordinary WASB candidates. Use the September motion-first path, sparse and dense zoomed poses, original and two visual search views, v5b-real and the frozen sequence selector. Preserve original samples for flight windows. The 28 sequence calls coincide with the unrefined phase calls on these clips. Only three calls differ from ball context alone.

The local run directory `outputs/rally-unseen-dec18` holds the source manifests, preparation scripts, clocks, model inputs, predictions, and reviewer. The frozen comparison has SHA-256 `382bc92984da5cbb14bd75c08c873fdf06f96daa1d4efba71b12e8c4e206a9f2`. The optional audio proxies for U1–U6 preserve all video packets and timestamps. Check all in-play racket contacts on the main court, including serves. Skip practice swings, tosses and bounces. Approximate marks and their ±100 ms neighborhoods are masked in every arm. No play-state labels are requested. The resulting review is model-assisted and can favor the prefilled selector.

~~~bash
python3 "$b/unseen_review.py" "$run" --open
# After all seven clips have been marked finished
python3 "$b/unseen_review.py" "$run" --score
~~~

## Completed review and failure analysis

All seven clips were finished in revision 29 with 33 hits and no approximate flags. The [paired results](serve-results.json) include the session and frozen prediction hashes. The original model and thresholds were fixed before review. All 20 matches were retained on the exact prefilled frames. The ±50 ms and ±100 ms counts agree, but the assisted protocol cannot establish fine timing accuracy. No live spans were labeled, so there is no rally separation or downtime score.

| Method | Matched / calls | Extra | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Frozen ball context | 18 / 25 | 7 | 72.0% | 54.5% | 62.1% |
| Frozen phase, full, timing or sequence | 20 / 28 | 8 | 71.4% | 60.6% | 65.6% |
| Post-review sequence plus toss correction | 22 / 24 | 2 | 91.7% | 66.7% | 77.2% |

Player motion added accepted hits at U5 12.446 s and U7 13.146 s and an extra call at U4 12.529 s. The visual searches and later refinements made no further changes. Six doubles clips yielded 15/24 matches with seven extras. U7 singles yielded 5/9 with one extra. The differences from September cannot be attributed solely to player skill. Camera geometry, multi-ball clutter, serve frequency, lighting and play type all vary.

| Clip | Reviewed | Frozen matches | Extras | Observation from video and tracks |
|---|---:|---:|---:|---|
| U1 | 6 | 4 | 2 | Two tosses counted 0.87 and 0.92 s before the marked strikes. Both strikes had 11 tracked points within ±100 ms and a rejected peak within 34 ms. |
| U2 | 4 | 2 | 0 | Both far serves missed. The first has a local track but a displaced score peak. At the second, the selected positions jump away from the server. |
| U3 | 2 | 1 | 1 | Serve and toss both called. Far return missed while the track followed the near player. |
| U4 | 3 | 2 | 2 | Serve and toss both called. A high far volley had a local track but a weak hit score. Later extra near the net. |
| U5 | 6 | 5 | 0 | At the far serve the selected track switches toward the adjacent court. |
| U6 | 3 | 1 | 2 | Two abandoned tosses precede a correctly detected serve. The far return had a rejected candidate. The following quick volley had a displaced peak. |
| U7 | 9 | 5 | 1 | The first marked hit is frame zero. Three far hits including that one have no selected samples within ±250 ms. The fourth far miss and one extra coincide with tracking activity off the main rally. |

The provisional visual breakdown gives 13/16 near hits and 7/17 far hits. Serve contacts account for five of the 13 misses (3/8 detected). Side and action assignments are diagnostic interpretations from the footage. The user supplied hit times only. Use local track position as well as sample counts. Six of the eleven misses remaining after the toss correction had a missing or visibly diverted track around the hitter on U2, U3, U5 and U7, plus the U7 frame-zero case. The four others on U2, U4 and U6 have some local evidence and deserve closer study of event scoring and selection. No verified ball-center labels are available to separate detector, association and timing errors definitively.

## Exploratory serve correction

Six of eight extra calls coincide with tosses. The optional `--serve-toss` flag on `phase_contacts.py` processes the original track after selection. For isolated starts with little incoming evidence, fit a short rising arc in normalized image coordinates. Look for an event peak during descent and a subsequent departure from the toss path. Move the call to the peak or keep an already selected strike there. For large tosses, suppress the release if the ball returns to the launch region without departing laterally. No new ball points are generated.

This pass recovered both U1 serves, kept the existing strikes on U3 and U4 and suppressed the two abandoned tosses on U6. No earlier matches were lost. Replaying P2, P3, V4, V5, T1–T3 and the four amateur fixtures at each of the three focal lengths changed no calls. Those are regression checks. The thresholds and trajectory checks were developed after looking at U1–U7. Treat the gain as exploratory and keep the flag off by default. High lobs after track gaps, camera tilt and down-the-line serves can resemble tosses. Test on fresh service games, including failed tosses and lobs, before promotion. Future training should distinguish release, serve contact and aborted toss, and test alternative associations when simultaneous balls are visible.

For the original score, use `--score` with the saved `$run/review-29` snapshot. To repeat the paired experiment, set `september` to the September review root and `cache` to the [frozen phase replay](phase-contact.md#replay) directory. The U run uses `replay/uN.jsonl` and `replay/uN-frame.jsonl` for the original input and event scores. Replays never overwrite labels or the five original prediction arms.

~~~bash
python3 "$b/serve_replay.py" "$run" "$run/review-29" "$september" "$cache"
~~~

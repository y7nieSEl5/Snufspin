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

## New raw footage awaiting corrections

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

Verified the source checksums and frame clocks through the 1920×1088 detector encode and 1280×726 review proxy. Camera initialization used manually estimated court intersections with a pinhole model. Automatic paint refinement accepted U4–U6. The other four retained the initial geometry. Camera estimation here is assisted. All seven weak-peak passes reproduced the ordinary WASB candidates. Use the September motion-first path, sparse and dense zoomed poses, original and two visual search views, v5b-real and the frozen sequence selector. Preserve original samples for flight windows. The 28 sequence calls coincide with the unrefined phase calls on these clips. Only three calls differ from ball context alone. No completed raw-video scores yet.

The local run directory `outputs/rally-unseen-dec18` holds the source manifests, preparation scripts, clocks, model inputs, predictions, and reviewer. The frozen comparison has SHA-256 `382bc92984da5cbb14bd75c08c873fdf06f96daa1d4efba71b12e8c4e206a9f2`. The optional audio proxies for U1–U6 preserve all video packets and timestamps. Check all in-play racket contacts on the main court, including serves. Skip practice swings, tosses and bounces. Approximate marks and their ±100 ms neighborhoods are masked in every arm. No play-state labels are requested. The resulting review is model-assisted and can favor the prefilled selector.

~~~bash
python3 "$b/unseen_review.py" "$run" --open
# After all seven clips have been marked finished
python3 "$b/unseen_review.py" "$run" --score
~~~

# Following the ball through a missed contact

On the three reviewed pilots, requiring a continued crop track and checking
it against WASB preserved all 59 matched replay hits and removed one late
call. Both March 4 contacts are still missing. This experiment stays outside
the default pipeline.

## Paired results

These are development clips, including the two misses that motivated the
experiment. Each replay used the same v3 model, candidate and crop files,
camera, pose and contact signals, selector options and guarded physics fit.
Only v3's input ball samples changed. The first column scores v3 before the
selector. The other columns score the displayed replay after filtering.
Hits are paired one to one within 100 ms except in the 50 ms column.
There are 63 hit marks and 62 bounce marks. Unmatched calls are predictions
with no paired mark.

| Input | Raw hits | Replay hits | Unmatched calls | Hits at 50 ms | Bounces |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original track | 44 | 59 | 12 | 47 | 42 |
| Saved crops in eligible gaps | 44 | 53 | 18 | 43 | 38 |
| Crops with extended search | 43 | 50 | 19 | 43 | 39 |
| Agreement between WASB spacings | 43 | 53 | 16 | 45 | 41 |
| Per-frame crop and WASB agreement | 42 | 52 | 16 | 45 | 39 |
| Extended crops plus WASB consensus | 44 | 51 | 16 | 43 | 41 |
| Supported runs, including conflicting frames | 45 | 59 | 11 | 47 | 43 |
| Supported runs, gap frames only | 44 | 59 | 11 | 47 | 43 |

The paired GPU control displayed 71 calls. The earlier local run displayed
69, with the same 59 hits. Use within-run differences. Regenerating crops
on two machines also changed a few individual positions. The two supported
variants reproduced the same input samples on both. Repeating the control
through v3 and the fitter reproduced the GPU totals.

A fresh run checking only step 2 on extended crop runs produced exactly
the same 197 gap positions as the three-spacing policy. It requested 424
frame and spacing pairs across the three clips. The broad policy requests
12,873 pairs over 4,524 eligible frames before sharing overlapping windows.
These counts measure requested outputs. Actual runtime depends on batching and decoding. The saved sweep also
computed the wider spacing for controls and ablations.

The conservative variant added 56, 33 and 108 samples on March 4, March 9
and October 2. All 49 additions in labeled downtime were within 500 ms of a
downtime boundary. This check cannot establish ball identity. Extending crops
everywhere added 298 samples more than 500 ms inside downtime. Agreement
across WASB spacings alone added 73 there. Each variant left original samples
untouched except the deliberate conflict replacement experiment.

## What happened at contact

- **March 4, 7.325 s.** The original crop already found (658, 469) near
  the strings and net. Its exact error is unknown. The full-frame track
  resumed at x=1661. Later crops and WASB agreed on that unrelated path.
  Continuing the earlier crop independently followed the outgoing ball for
  13 consecutive frames within 2 pixels of the measured centers, including
  six frames with a conflicting original measurement. The gap-only variant
  used six of those 13 positions. Both variants removed the 7.616 s call.
  The decoder placed the contact point in the shot from 6.391 to 8.276 s.
- **March 4, 54.230 s.** The saved crops covered 17 of the 32 missing
  frames. The extended search added ten consecutive observations, each
  within 9 pixels. At the mark it found (1027, 570), about 7.5 pixels from
  the measured center. Of spacings 2, 4 and 7, only 7 detected the ball on
  that frame. It used 14 frames of future context. The decoder kept all 27
  observations in the shot from 52.871 to 54.347 s.

For the two contacts the outgoing centers are image measurements from the
original video. They were used only for scoring. The next question is how
to recognize a new shot inside such a track without splitting normal
rebounds. These replays establish that the decoder retained the positions.
They do not establish the cause of WASB's original weak response.

## Procedure

The benchmark uses 1920-wide footage near 60 fps. Eligible frames are in
interior gaps of at least two frames, less than 700 ms from the left anchor.
The broad comparison retries the original WASB model with triplets spaced
2 and 4 frames apart, adding step 7 where those two lack unique agreement.
Each spacing contributes at most one vote. No heatmap threshold changes.

The crop continuation reuses the swing detector's native color and motion
peaks. A five-point linear fit predicts a search center. The fit must have
at most 6 pixels of residual and speed of at least 60 pixels/s. A measured
peak must be within 15 pixels of the prediction. The search allows one
skipped frame and up to 300 ms beyond the seed. Predictions never fill holes.
A separate continuation can follow the earlier track across a switch of
more than 100 pixels. A qualifying run needs at least five consecutive
seed frames, three consecutive new points and WASB support within 12 pixels
on at least two distinct eligible frames, which may be in the seed.

Run from the repository root with the existing saved crop proposals and a
JSONL containing the original v3 samples and camera. Choose an unused output
directory. The video hash, frame clock and original samples must agree.

```sh
python -m benchmarks.recovery.spacing \
  --video "$clip/clean.mp4" --track "$clip/track.json" --crops "$crops" \
  --rallies "$rallies" --id "$clip_id" --output "$out" \
  --upstream data/wasb/WASB-SBDT --weights data/wasb/wasb_tennis_best.pth.tar \
  --device cuda --runs-only
```

The short experiment checks step 2 only on continued runs. It emits the
original and gap-only v3 rows in `tracks.jsonl`. Drop `--runs-only` to run
the broader comparison. `proposals.json` records the frame positions and
conflicts. Reuse `--cache "$out/candidates.json"` in place of the detector
arguments to replay the same candidates. The short cache supports only
the short experiment. Use each row independently for `infer-rallies`, restore
the original clip ID and corresponding shot IDs before using the frozen
selector inputs, then run `benchmarks/recovery/score_selector.py --replay`.

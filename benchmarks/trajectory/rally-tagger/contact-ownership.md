# Which ball and which player support a hit?

[Contact ownership](contact_ownership.py) is an optional last pass after [local flight selection](flight-bank.md). It uses the same frozen event weights. Only the hit list changes. No data point is inserted into a trajectory for reconstruction. For the next fresh assisted review, freeze both the flight calls and this pass before opening the reviewer.

## What changed

1. **Continuity** retests toss geometry on the far court track using the original event scores. Remove the earlier call only if a later strike is already called and the primary track jumps during the rise. For an isolated call at a track switch, require simultaneous measurements of two separated paths before the switch and agreement afterwards. The incoming and outgoing segments must each be smooth. The alternate must already be travelling through the switch. Preserve active exchanges and cases where the old ball simply reaches the image edge.
2. **Compact returns** independently scores the far and wrist-restart tracks. For a short rising departure, require at least five measurements over 120 ms, a small line fit residual and a reachable extrapolated contact near the same moving wrist. This route handles a missing approach without a previous accepted hit. Longer observed approaches still need the original turn tests. A separate route handles a primary track travelling outward well beyond the far sideline. It requires a strong central far departure between two existing calls. It can work with incomplete doubles pose tracks.
3. **Player attribution** rechecks marginal primary peaks when six or more measurements are well outside the projected court. It estimates the available arm boost from dense poses sampled about 100 ms apart. It vetoes a call only when motion could promote that peak and none of the observed players is within reach. A nearby independent far call protects it. This check uses the final calls and dense poses. The original boost uses separate sparse poses. It cannot prove ball ownership from a single camera.

All variants read the same starting calls. Previously recovered local flights and near serves are protected. Removals never open a slot for a nearby replacement in the same pass. The output records reasons in `ownership_removed` and `ownership_added`. Frame coordinates are in the virtual camera. Player IDs refer to court slots. On an end camera beyond x = 23.77 m, the court slot named near is the far player in the image.

## Paired development replay

These clips informed the design. No new independent accuracy claim follows. E uses revision 18 of the [assisted review](independent-e.md). E3 is unfinished. D3 retains the earlier visibility exclusion. Counts are one-to-one matches within 100 ms, followed by extras. Approximate and unknown intervals use the same exclusions for every arm.

| Recording group | Frozen flights | Continuity alone | Compact alone | Attribution alone | Combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| E1 | 13/21 +0 | 13/21 +0 | 16/21 +0 | 13/21 +0 | 16/21 +0 |
| E2 | 34/36 +1 | 34/36 +1 | 34/36 +1 | 34/36 +1 | 34/36 +1 |
| E3 draft | 9/10 +3 | 9/10 +1 | 10/10 +3 | 9/10 +2 | 10/10 +0 |
| D1, D2, D4 | 18/27 +3 | 18/27 +3 | 18/27 +3 | 18/27 +3 | 18/27 +3 |
| D3 exploratory | 4/7 +0 | 4/7 +0 | 4/7 +0 | 4/7 +0 | 4/7 +0 |
| Earlier U/B/C | 147/154 +4 | 147/154 +4 | 147/154 +4 | 147/154 +3 | 147/154 +3 |
| Earlier six training controls | 421/452 +20 | 421/452 +20 | 421/452 +20 | 421/452 +20 | 421/452 +20 |

No previously matched mark was lost by any pass. On E1 and E2, adjacent short pairs recovered without another call in between increased from 29/40 to 32/40. All three E1 additions matched within 50 ms. The draft E3 addition matched within 100 ms only. The six earlier controls trained upstream models. Retained prefilled frames are weak evidence for timing accuracy.

- E1 gained 9.470 s from the far view and 16.305 and 25.809 s from the restart view. It still misses 1.100, 2.701, 6.235, 22.541 and 27.543 s. The near swing at 27.543 and the sparse far approach at 22.541 remain interesting failure cases.
- E2 retains the missed 3.821 s contact and the 55.839 s call for a mark at 56.039 s. The possible double label at 65.082 and 65.282 s remains in the reference.
- E3 lost the split toss at 17.351, the isolated switch at 22.940 and the unreachable call at 49.650 s. The far view added 39.623 s. The switch rule does not classify all returns of a dead ball.
- B6 lost the extra at 9.833 s. The near players were high-fiving while the detector followed a ball to the right. An initial trial had lost U2 and T2 marks and added a B3 extra. The frame-edge safeguard, independent far support and missing-approach requirement address those errors.

## Reproduce

For one clip run from the frozen private batch directory with `b` set to this tagger directory. Use new output paths. The CLI reads the existing named base, far and restart tracks and corresponding frame predictions.

~~~sh
python3 "$b/contact_ownership.py" replay/batche.jsonl replay/batche-frames.jsonl \
  raw/e1/e1-30.jsonl replay/e1-flights.json context-model.json e1-ownership.json
python3 "$b/ownership_review.py" . batche comparison-new
python3 "$b/unseen_review.py" comparison-new --port 8799 --open
~~~

The separate review links to the same media, creates its own labels and retains all earlier columns. Existing frozen reviews keep their original prefill. For a fresh set prepare the comparison before labeling. Do not count a second review of E as independent.

Run the comparison on the staged private inputs under `outputs/rally-independent-04/continuity` in the main checkout.

~~~sh
python3 "$b/contact_ownership_replay.py" continuity/data context-model.json scores-new.json
~~~

Each clip has a JSON bundle containing `views` (base, far and restart pairs of track and frame report), `pose` (dense player tracks), and `previous` (the flight result). A separate .ref file holds truth, approximate times and excluded intervals. The selector receives no labels. The original D and E caches supply their named views. For the other 24 recordings the private prepare.py rebuilds the two alternate tracks from the staged joint replay and pixel caches. Run the same v5b event model on those tracks before stage.py bundles the results with the archived primary frame reports and flight calls. The complete per-clip replay and diagnostics remain private.

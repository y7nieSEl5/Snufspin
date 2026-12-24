# What the fragment branch sees before blending

**Fragments matched ten D2/D4 contacts that the blend missed.** The blend matched one different contact on D2. A simple union would also inherit false positives. Fragments alone made 11 extra calls across these two clips.

The cells show matches / extra calls. Each branch uses its own development threshold. BC used UD for calibration (anchor 0.78, fragments 0.91, blend 0.74). UD used E (0.76, 0.78, 0.63). The last column applies the blend cutoff directly to fragments.

| Clip | Hits | Anchor | Fragments | Blend | Fragments at blend cutoff |
|---|---:|---:|---:|---:|---:|
| D2 | 9 | 1 / 1 | 6 / 5 | 1 / 2 | 6 / 7 |
| D4 | 9 | 0 / 3 | 4 / 6 | 0 / 2 | 4 / 9 |
| C1 | 30 | 24 / 5 | 16 / 3 | 21 / 6 | 18 / 12 |
| C2 | 16 | 5 / 0 | 3 / 2 | 4 / 1 | 6 / 10 |
| C3 | 9 | 1 / 2 | 1 / 2 | 1 / 0 | 3 / 10 |
| B8 | 4 | 3 / 0 | 1 / 0 | 1 / 1 | 2 / 0 |

## D2 and D4

All ten fragment matches survive the common 0.63 cutoff. The highest blended score within 100 ms of any of them was 0.495. Even a cutoff of 0.55 loses all ten. Seven had zero nonempty anchor ticks within 100 ms. The other three had some anchor input, so falling back only when the anchor is empty would miss them.

At D4 16.780 s the fragment peak scored 0.974, the anchor 0.004 and the blend 0.047. The model gave fragments about 27% of the logit weight. At D2 35.020 s the corresponding scores were 0.979, 0.088 and 0.315. Each seed interpolates logits before applying sigmoid. All reported scores and weights are averages across seeds.

Some misses occur before blending. D2 29.160 s and D4 18.740 s had strong fragment calls 157 and 160 ms late. D2 31.640 s had a 0.941 call 107 ms early that suppressed a 0.934 peak 73 ms early. The blend recovered that hit.

The [four hand-reviewed windows](fragment_support.csv) show mixed evidence. Counts use visible clicks within 12 native pixels of any clean detection and the actual greedy linker.

* D2 29.160 s had detections on 2/8 visible frames. At 38.400 s it had 12/12 across three tracks and fragments matched the hit. Both windows have visible clicks only after contact.
* D4 18.740 s had 10/19 across seven tracks, with at most two clicked frames on any one track. D4 41.760 s had 9/10 before and 0/10 after. Its fragment peak scored 0.603.

These examples show fragmented and missing observations. They cannot isolate the effect of training on 768 hybrid timelines.

## Five BC losses

The first three score columns refer to the selected peak tick. The last column describes the blend after peak suppression. Matching allows 100 ms either side.

| Reference (s) | Anchor | Fragments | Blend | Outcome |
|---|---:|---:|---:|---|
| C1 45.865 | 0.781 | 0.364 | 0.709 | 0.709 at −15 ms, below 0.74 |
| C1 53.797 | 0.798 | 0.023 | 0.535 | 0.558 at −63 ms, below 0.74 |
| C1 59.085 | 0.816 | 0.346 | 0.713 | 0.744 at −118 ms suppressed the −85 ms peak |
| B8 7.808 | 0.803 | 0.533 | 0.738 | 0.741 at −108 ms, no in-window local maximum |
| B8 14.882 | 0.832 | 0.104 | 0.614 | 0.657 at −98 ms, below 0.74 |

The two early calls count as extras. Lowering the cutoff to 0.55 recovers the three low scores and leaves both timing misses. C2 also lost a hit at 58.358 s when the blend peaked 142 ms late.

## Reproduction

Run [holdouts.sh](holdouts.sh) through scoring for BC and UD, then run `python fragment_audit.py` and `python fragment_support.py` in the same scratch environment. Seeds 801 and 802 were retrained. The replay matched the published [clip counts and paired changes](holdout_clips.csv) for both thresholds on all 21 BC and UD recordings. The diagnostic checks frame probabilities within 0.00005 and exact matched reference indices and call counts against that replay.

[Clip counts](fragment_clips.csv) include the shared 0.55 cutoff. [Calls](fragment_calls.csv) list every calibrated prediction, leaving unmatched references blank. [Events](fragment_events.csv) cover all 77 references. Peak columns use the strongest eligible peak after suppression within 100 ms, raw maxima include every tick in that window, and match columns use the official one-to-one assignment.

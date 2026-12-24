# Hit-window trimming baseline

Use **0.40 for edit decisions** and leave the contact list at 0.86. Keep 2 s before
and 2.2 s after each qualifying peak. Retain gaps of at most 2.5 s, including at
the recording edges. This joins hits up to 6.7 s apart. If no peaks qualify,
keep the entire recording and flag it. No bounce, net or player rules.

Run `python3 trim_hits.py hits/g1.json 75.008266` with the actual source duration
in seconds. The output is a JSON edit list in source seconds. New hand_toss
exports include hit_peaks alongside hits_s. For older files use
`--cutoff 0.86` or regenerate scores. No source video is modified.

## Development replay

The full grid covers 640 combinations of cutoff, lead, tail and merge gap.
These rows vary only the cutoff with the padding above. One-second context
requires continuous coverage on both sides of each reference hit, clipped
at the source edges. Saved time includes all removed footage, even mistakes.

| Cutoff | Hits kept / 690 | With 1 s context | Saved / 2003.2 s | Live kept / 787.8 s | Downtime removed / 293.9 s |
|---|---:|---:|---:|---:|---:|
| .09 | 690 | 690 | 205.9 | 782.7 | 118.2 |
| .20 | 689 | 687 | 285.0 | 777.6 | 153.6 |
| .40 | 689 | 685 | 361.8 | 777.6 | 172.3 |
| .50 | 687 | 682 | 407.6 | 777.6 | 177.2 |
| .60 | 686 | 679 | 462.9 | 775.8 | 188.3 |
| .86 | 654 | 638 | 675.0 | 769.0 | 204.4 |
| Reference hits only | 690 | 690 | 583.7 | 778.0 | 218.5 |

All 29 out-of-fold recordings contribute to hit coverage and saved time.
Only P2/P3, T1–3 and V5 have live intervals. Treat their complement outside
unknown regions as downtime. These are approximate boundaries. The archived
calibration file filters peaks around unknown and approximate labels before
replay and predates the clip-edge timing guard. V5 is particularly sensitive
to that filtering. This sweep selects settings on the same development data.

At .40 the output has 34 internal joins. All 29 recordings have qualifying
peaks. Of 67 live spans, 59 survive in full. Of 61 with marked contacts,
60 retain the uninterrupted interval from first through last mark.
The sole lost hit is V5 at 137.383 s, a single mark in a 0.616 s labeled
island surrounded by unknown time. Some spans touch and six have no hits,
so these counts cannot establish point recall.

| Clip | Live seconds lost | Downtime seconds removed / available |
|---|---:|---:|
| P2 | 0 | 41.87 / 63.37 |
| P3 | 5.38 | 36.02 / 49.43 |
| T1 | 0 | 6.08 / 34.30 |
| T2 | 0 | 11.25 / 28.43 |
| T3 | 0.25 | 19.97 / 53.74 |
| V5 | 4.58 | 57.15 / 64.60 |

The reference-hit control still leaves 75.4 s of downtime and loses 9.8 s
of labeled play. Better contact selection alone has limited scope with this
padding. Next assess short resets and isolated contacts on new full matches.

The original G1/G2 archive contains calls only at .86. That replay saves 70.0 of 150.0 s
and retains 38/40 hits. It cuts G1 at 0 and G2 at 42.943 s, keeps the G1
throw at 22.267 s and extends the preceding rally through the 46.3 s
redirect. These results do not evaluate .40.

## Reproduce

Stage trim_hits.py, trim_benchmark.py and test_trim.py with the following
files by basename from outputs. The input root argument contains the motion
audit's meta.json and live.jsonl.

- hand-toss-net-01/frozen-model/oof-peaks.json and hand-toss-net-01/predictions.json
- blind-head-to-head-01/annotations/reviewed.json and blind-head-to-head-01/review/g{1,2}.json

```sh
python3 -m unittest test_trim
root=$HOME/Projects/snufspin-motioneval.vHNMPD
python3 trim_benchmark.py "$root" > grid.csv
python3 trim_benchmark.py "$root" --detail .4 2 2.2 2.5
python3 trim_benchmark.py "$root" --detail .86 2 2.2 2.5
python3 trim_benchmark.py "$root" --oracle
```

## Two thresholds for isolated windows

Pass `--singleton .86` to trim_hits.py or append it to the .40 detail
replay above. A peak at .40 or above survives if another qualifying peak
is within 6.7 s (the same padded merge rule) or its own score reaches .86.
The whole-recording fallback still applies if no peaks survive.

On 29 recordings this reduced internal joins from 34 to 29 and saved an
additional 17.55 s. Hit coverage fell from 689 to 687 of 690. No affected
recording has live intervals, so measured downtime removal is unchanged.
Keep this option off by default.

| Removed window (s) | Peak score | Mark inside (s) |
|---|---:|---:|
| B2 0–2.20 | .4374 | .813 |
| C2 0–2.75 | .6134 | — |
| C3 15.38–19.58 | .7004 | 15.482 |
| D1 28.98–33.18 | .5500 | — |
| U6 14.65–18.85 | .5157 | — |

The lost marks were covered incidentally by nearby peaks. Keeping edge
windows and filtering only interior singletons below .60 would remove D1
and U6 (8.4 s) without losing marks in this sample. This is a post hoc
observation on two windows without downtime labels.

G2's documented 6.600 s toss and 8.200 s serve share a window under both
rules. G1's .975 throw and .887 redirect exceed the high threshold.
The full replay below confirms both observations.

## Watch a v1 edit

Run after `infer_hits.sh` using the same encoded source that was scored.
The renderer checks its hash. Use FFmpeg with libass, x264 and AAC.

```sh
python3 "$hybrid/render_trim.py" raw/g1/clip.mp4 hits/g1.json g1.mp4 > g1-edit.json
```

The renderer uses the flat .40 rule above. No singleton suppression.
The strip above the picture shows source time, the retained interval
number and the skipped duration immediately preceding it. Green HIT
marks a detector call at .86 or above. Amber TRIM PEAK marks weaker
evidence used only to retain footage. The number is the model score.
Cuts snap to the nearest 30 fps frame for review. Audio uses the same
grid of 1,600 samples at 48 kHz. The JSON contains the unrounded source
intervals and expected output frame count.

Fresh full-peak replay on the original G1/G2 windows used the guarded
timing policy. Both input hashes match the reviewed clocks. G1 kept 27/27
marked times in 56.0 s and G2 kept 13/13 in 62.6 s. At source time 0
on G1, a .743 peak protected the first mark. On G2, a .671 peak at
42.917 s protected the 42.943 s mark. G1 still retains the partner throw.
Each recording produced four kept intervals. These are development checks.

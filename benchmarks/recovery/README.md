# Does a second look at weak WASB peaks help?

Keep recovery off by default. Across 25 clips, no shared peak threshold added
a correct position while preserving the original false-positive counts.
The three amateur excerpts showed a gain when tuned separately. Those frames
were selected for review and do not measure full-match performance.

## Results

Each cell shows correct visible positions / wrong visible positions / calls on
absent frames. Counts use the same labels in each column. The threshold applies
only to recovery. [Scoring protocol](protocol.md) · [Threshold sweep](results.csv)

| Sample | Visible / absent | WASB | Floor 0.10 | Floor 0.35 | Floor 0.45 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 TrackNet broadcast clips | 2,357 / 44 | 2352 / 4 / 0 | 2352 / 4 / 2 | 2352 / 4 / 2 | 2352 / 4 / 0 |
| 3 reviewed amateur excerpts | 52 / 5 | 34 / 5 / 4 | 43 / 6 / 4 | 38 / 5 / 4 | 34 / 5 / 4 |
| 10 additional CalTennis recordings | 138 / 26 | 5 / 20 / 5 | 44 / 31 / 14 | 21 / 26 / 9 | 8 / 20 / 8 |

On the amateur reviews, 0.35 raised recall from 65.4% to 73.1% with the same
five wrong locations and four false alarms. On broadcasts, only one visible
frame lacked a prediction. Recovery preserves existing detections, so it
cannot correct any of the four misplaced predictions. The floor of 0.45
matched both error counts on these two development samples, with no gain.

The additional sample consists of previously selected gaps on recordings from
other cameras. Reviewers saw suggestions. It deliberately overrepresents
misses. The frozen 0.45 setting gained three correct locations but increased
false alarms from 5/26 to 8/26. The label counts are small and adjacent
frames are correlated. None of these rates estimates performance across a match.

As a retrospective check, we evaluated all 553 distinct candidate strengths
in reviewed gaps plus both endpoints. At each gap we recomputed the whole
path, including unreviewed frames. The best gain at equal false alarms and
wrong locations was zero across all cohorts together, including when matching
only absent-frame false alarms. At 0.10 the total changes were +48 correct,
+12 wrong and +11 absent-frame calls. These are frame detections, not shot
or bounce measurements.

## Usage

Run with the pinned WASB checkout and Tennis weights from the project README.

```sh
python -m snufspin track clip.mp4 --device cuda --recover-weak 0.35 > track.json
```

The example uses the exploratory amateur setting. Omit the flag for standard
WASB. The offline pass collects subthreshold local maxima from overlapping
windows. For gaps bracketed within 400 ms it scores peaks near linear, curved
and piecewise trajectories, with a penalty for sudden changes in offset.
It can skip frames. It never inserts a fitted coordinate. The track records
recovered frame IDs in `source.recovery.frames` and raw peak strengths in
`confidence`. These strengths are uncalibrated.

## Reproduction

Use the repository root. Capture each cohort into a separate empty cache with
unique clip stems. For the development clips, compare the full cached tracks
against JSON from the unmodified `track` command on main at `bef83d9`. All 15
matched exactly on CUDA. Omit the baseline argument for the additional cohort,
where both arms share one inference run.

```sh
python -m benchmarks.recovery.capture data/wasb/WASB-SBDT data/wasb/wasb_tennis_best.pth.tar outputs/cache clips/*.mkv
python -m benchmarks.recovery.score outputs/cache labels --baseline outputs/original
python -m benchmarks.recovery.frontier labels outputs/cache outputs/additional
```

Use the TrackNet broadcast clips 1 and 2 from games 1–4, clips 5 and 8 from
game 5, and clips 6 and 8 from game 7. Name them `game1-clip1.mkv` etc. Pair
each with a zero-based, contiguous `<stem>.labels.csv`. For `amateur-clay`,
`amateur-grass` and `amateur-hardcourt`, the scorer combines the repository
review and control files. Additional recordings require local
`<stem>.json` reviews in the same frame-indexed format. The videos and private
review exports are excluded. Only the aggregate counts are committed.

[Temporal spacing and crop continuation](spacing.md) evaluates additional measurements before hit decoding on the three reviewed pilots.

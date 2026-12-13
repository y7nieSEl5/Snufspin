# Frozen WASB candidate experiment

Run `bash benchmarks/trajectory/rally-tagger/replay_candidates.sh ../fresh-cache 1` from the sc4 experimental checkout alongside the prepared December run. The runner expects the existing WASB environment, Stage2 binary, checkpoints and labeled data. [Aggregate results](reprojection-results.json) contain no tracks.

## Controls

The official 0.5 heatmap threshold and 300 px gate were unchanged. Capture candidates upstream of the gate, before selection. The new test clip and three training clips with review notes reproduced their CUDA tracks exactly. The empty test clip had no shot windows. Frame times and hashes matched on all three historical clips, but switching from the saved MPS tracks to CUDA changed detection presence on 56 Mar 4 frames, 23 Mar 9 frames and 16 Oct 2 frames. Rebuild both historical baselines from the replay rather than attributing backend differences to candidate selection.

Freeze the v3 and v5b-real shot windows separately. All variants use the original Stage2 weights. Collapse blobs within 8 px in descending order of summed heatmap mass. R2 uses the median of pairwise interpolations from observations on either side within 100 ms. R3 removes each disputed measurement in turn, asks Stage2 for the 3D position at that time and projects it into the image. R4 also considers frames missing from the shot with at least one blob. Require at least six remaining observations, 40 ms margin from shot edges and a bracketing gap at most 150 ms. Favor high blob mass with a penalty of two pixels times the log mass ratio to the strongest candidate. Accept candidates within 8 px of the prediction and require a 10 px improvement for replacement. Abstain when unsupported. Apply decisions simultaneously and reconstruct again once.

## Results

| Windows | Observations | Distinct alternative | R2 swaps | R3 swaps | R4 extra points | R0 → R4 bounce matches / calls at 100 ms | Two arcs on matched hits R0 → R4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| March 22 v3 | 4079 | 74 | 1 | 0 | 6 | 5/18 → 5/19 | 2 → 2 |
| March 22 v5b-real | 3984 | 68 | 1 | 1 | 2 | 4/18 → 4/18 | 2 → 2 |
| Historical v3 | 3892 | 517 | 8 | 3 | 28 | 33/40 → 33/41 | 19 → 19 |
| Historical v5b-real | 3348 | 440 | 5 | 5 | 24 | 22/31 → 22/31 | 10 → 10 |

Bounce calls here come exclusively from Stage2, including its fallback detected bounce. The direct frame head is excluded. Neither R2 nor R3 changed bounce counts or matches. All nine R3 swaps selected weaker blobs. Counts across taggers share footage. R4 recovered mostly points previously omitted from the shot by the tagger. For v5b-real that accounts for both March 22 additions and 20 of 24 historical additions.

With edits held fixed, withhold the nearest unchanged neighbor on each side within 100 ms and refit both variants. For v5b-real R4 reduced median pixel residual from 6.51 to 3.90 on six comparable March 22 probes, and 3.16 to 2.32 on 35 historical probes. March 22 v3 worsened from 6.36 to 7.99 on three probes. Selection already saw these neighbors and some fits lacked support. This is a local consistency diagnostic only. No independent ball coordinates or 3D ground truth were used.

At flagged frames train1/4169, train2/2560, train2/4782 and train4/582 the distinct candidate counts were 1, 1, 0 and 2. The last clip had multiple candidates on 18 of 31 frames centered on the note. A multi-frame track comparison before shot filtering is worth testing for that failure. Single-frame reranking cannot recover an absent blob or independently identify a second plausible ball. Keep the existing production path.

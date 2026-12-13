# What limits two-arc fits?

The strongest effect on March 22 came from allowing a longer period without detections around the bounce. The historical clips benefited more from accurate shot boundaries. [Aggregate diagnostics](oracle-results.json) include both sets, raw failure counts, gap sweeps, calibration sensitivity and predicted-only replays.

## Oracle experiment

Reuse the [multi-frame tracking experiment](weak-paths.md). Every denominator includes all eligible reference intervals containing exactly one bounce. A successful interval requires consecutive hits within 100 ms and a two-arc ODE fit with a refined bounce within 100 ms. Unseparated intervals count as failures. These marks establish timing, not 3D accuracy.

| Input to frozen Stage2 | March 22 / 58 | Historical / 41 |
|---|---:|---:|
| Predicted v5b-real hits, filtered observations and weak recovery | 3 | 8 |
| Same with annotated bounce proposal | 3 | 6 |
| Predicted v5b-real hits, full multi-frame track | 2 | 9 |
| Same with annotated bounce proposal | 2 | 7 |
| Predicted v3 hits, full multi-frame track | 2 | 13 |
| Same with annotated bounce proposal | 2 | 11 |
| Annotated hits, full multi-frame track | 2 | 24 |
| Annotated hits and bounce proposal, full multi-frame track | 2 | 21 |
| Annotated hits and fixed bounce time, full multi-frame track | 2 | 22 |

The full-track rows isolate hit timing and separation from point filtering. Predicted windows use the interval from the predicted contact up to the next predicted contact, excluding its frame. Oracle windows use the analogous reviewed interval. The marked proposal splits detections at the reviewed time and still permits refinement within the bracketing observations. Locking time removes that freedom, so timing in the locked arm is supplied. A mark can fall on the other side of a measured point from the true contact or outside the exported support. These are diagnostic interventions, not guaranteed upper bounds.

On March 22, all 58 annotated windows had six or more incoming observations. Twenty-two had fewer than four post-bounce detections, including 12 with none. Of the remaining 36, 29 failed the raw gap test, one lacked trusted observations, four lacked continuous rebound support and two succeeded. The typical gap limit was 70 ms, derived from cadence. Among intervals with any observations on both sides, the median bracketing gap was 183 ms versus 17 ms historically. Consequently 51 of 58 failed on the available points even before neural confidence or physical residuals could decide the result.

With annotated hits and automatic bounce detection, 40 March 22 fits had no bounce candidate, 15 failed the reprojection criterion and one had no finite fit. All 15 residual failures missed the incoming threshold, five also missed the outgoing threshold. These are different failures from the marked arm. Wider gaps can change which bounce the algorithm chooses, not just whether an existing candidate survives.

## Predicted events only

These runs supplied no marks to inference. They reused the combined multi-frame and weak-point inputs, fixed predicted shot boundaries and unchanged weights. The diagnostic executable raised the minimum allowed gap in candidate detection, arc support and ODE observation selection together. The default executable and source were untouched. The 150, 250 and 400 ms columns are sensitivity experiments on reused recordings.

| Correctly timed intervals | Default | 150 ms | 250 ms | 400 ms |
|---|---:|---:|---:|---:|
| March 22 v3 | 4 | 10 | 19 | 27 |
| March 22 v5b-real | 3 | 10 | 19 | 25 |
| Historical v3 | 12 | 13 | 14 | 14 |
| Historical v5b-real | 8 | 9 | 9 | 9 |

No previously successful interval was lost at 400 ms. Counting all two-arc bounce calls regardless of shot separation, v3 matched 28/28 on March 22 and 27/28 historically within 100 ms. V5b-real matched 27/28 and 21/21. At 50 ms the corresponding matches were 26, 27, 26 and 21. Fallback bounce calls can still be wrong. Including them at 400 ms, March 22 v3 matched 33/35 and v5b-real 28/30. The historical totals were 36/45 and 27/33.

## Camera and implementation checks

A small camera rotation and focal-length adjustment estimated from sidelines and baselines reduced the median distance to selected service-line paint samples from 7.49 to 5.38 px on March 22. At default gap with annotated hits it yielded three timed automatic fits and one mistimed fit versus two timed fits originally. Both cameras yielded 19 timed automatic fits at 250 ms. This is a limited test using automatically selected paint samples. Camera translation and distortion were not estimated. Calibration effects on reconstructed depth and speed remain unmeasured.

Run `bash benchmarks/trajectory/rally-tagger/oracle.sh` on sc4 in the prepared checkout with a fresh sibling oracle directory. The script uses the previous weak-path outputs and a private copy of the Rust source and build cache for diagnostics. The default-gap diagnostic must reproduce the successful interval identities of the frozen predicted runs. Stage2 weight SHA-256 remained `7e2acf4855bf1664d81b809c53c389fb341515126e35d600fbb1f5696e8c0405`.

The next validation should compare a bounce-specific gap allowance against the global relaxation on unseen recordings. Long gaps can connect unrelated tracks. Check trajectory geometry and uncertainty before trusting derived speed or spin.

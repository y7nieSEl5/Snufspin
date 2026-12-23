# Where live-play missed contacts

**Test 3D motion while comparing short candidate tracks and proposing contacts.** A separate timing comparison is worth testing around existing calls. For all 23 missed marks, none of the saved live-play call lists contained a hit within 100 ms. Neither the flight bank nor the ownership pass removed an on-time accepted call there. The flight bank generated zero eligible reversal, departure or toss proposals in those windows before final spacing tests. Changing only its final acceptance rule would leave all 23 unresolved.

The audited version is live-play `5c79b50` including ownership. On 238 assisted marks in 23 U/B/C/D/E recordings it matched 215 with seven extras, versus 212 with eight before ownership. The earlier six training clips, D3 and E3 are excluded. Every row below uses the frozen labels, masks and one-to-one ±100 ms scoring. These recordings informed earlier rules and some labels retained prefilled times. There are no independent ball identity labels.

## Seven matches unique to the archived selector

Every one came directly from the v3 decoder at the same timestamp as the archived selector. To separate the effect of tracking from event decoding, I ran the same v3 and v5b weights on four sets of samples with the same camera and exposure times. V3 reproduced every archived raw timestamp and direction on the evaluation recordings. V5b frame maxima on the three live paths were checked against cached predictions to 0.002 around all 30 cases.

Times in the four right columns are v3 offsets in milliseconds, rounded after scoring. A dash means no call within 250 ms. The far and restart paths come from the same camera as the primary.

| Mark (s) | Archived path | Primary | Far | Restart |
|---|---:|---:|---:|---:|
| C3 34.001 | +25 | — | +28 | — |
| D1 2.970 | −4 | +100.1 | +9 | +21 |
| D2 29.160 | −26 | — | −80 | — |
| D2 35.020 | +17 | — | −119 | — |
| D2 38.400 | −55 | — | −145 | −228 |
| D4 18.740 | +75 | — | +49 | — |
| E2 56.039 | −24 | −185 | −27 | −188 |

* **C3 34.001**. Primary and restart retained eight approach samples each from 20–160 ms before the mark and zero in the symmetric departure window. The archive tracks a departure to x≈742–766. The far hit maximum reached 0.55 but its context score was 0.05. Of 22 local line intersections, 17 failed the per-side sample requirement (seven, including four strong), four failed player reach and one failed horizontal reversal. Compare separate incoming and outgoing tracks here.
* **D1 2.970**. All four paths contain 23 samples within 200 ms and closely follow the same smooth movement. V5b context was only 0.10 on primary and 0.13 on far. No outgoing leg endpoint within 260 ms survived local fitting. V3 on primary just missed by 0.1 ms beyond tolerance. Check for subtle contact evidence and verify which object the track follows before assuming a discontinuity.
* **D2 29.160**. Primary and restart were empty for ±200 ms. The archive had seven samples and far had 16. Far v3 succeeded, but the nearby far context peaks lay 160 ms early and 180 ms late. No fitted turn intersected within tolerance. This is a candidate for alternate-track proposal generation.
* **D2 35.020**. Primary was empty and restart ended before contact. Even though far had measurements on both sides, all six local intersections failed the horizontal sign or velocity-change test. V5b on the archived track reached 0.54 but lacked a surviving peak within 100 ms. Test a 3D turn that need not reverse horizontal image velocity.
* **D2 38.400**. The clearest input sensitivity. V5b with the archived samples produced a context score of 0.671 at 38.420, above the 0.50 ball-only cutoff. Primary was empty for ±200 ms. Far and restart scored 0.27 and 0.36. All three geometric intersections failed player reach. Verify proposed paths against player location before promoting them.
* **D4 18.740**. Primary and restart were empty. The near player lunges at the extreme right edge, but archived x jumps from 1083 to 824 in 20 ms and later back to 1073 on a 1920-wide image. The far track also jumps. Treat this as a possible accidental timing match. A physically consistent trajectory at the racket remains unverified.
* **E2 56.039**. Primary selected 55.839 at context 0.74. Far scored 0.682 at 56.039 and had a 13-point departure with 1.10 px RMS. The 450 ms exclusion around the existing call blocks compact recovery. Even without that veto the far path has four approach points, enough to disqualify the missing-approach branch. Compare competing timings for the same contact. The early call also accounts for one extra.

## Remaining 16 misses

The counts below refer to paths in the audited run. Prior visual and branch-specific observations come from live-play's `competitive-hits.md`, `detector-replay.md`, `court-recovery.md` and `independent-e.md` at the pinned revision. A measured sample can belong to another object.

| Mark (s) | Earliest useful evidence and observed limit |
|---|---|
| C1 53.797 | Fragmented far toss. All four line intersections failed reach. The earlier multi-track serve score was zero. |
| C3 57.791 | No primary, far or restart samples on either side at 20–160 ms. Four incoming leg endpoints and zero outgoing within 260 ms. |
| C4 24.403 | No primary or far support. Restart had four samples each side but context 0.11. No eligible legs. Earlier review showed racket overlap and blur. |
| D4 21.240 | V3 matched on all three live paths. Far v5b reached 0.53 with context 0.29. One intersection failed reach. |
| D4 39.580 | Far at 39.660 passed 0.50 with 0.642 and 12 departure points over 220 ms at 0.95 px RMS. Six preceding samples disqualify the compact branch, despite jumps from x≈1295 to 1050. The displaced-return branch requires 0.70. Check continuity before counting approach support. |
| D4 41.760 | Far had seven approach points then none. The primary was empty, no on-time intersections and no v3 path matched. |
| D4 47.680 | Far had seven each side but hit maximum 0.17 below the 0.20 peak floor. No outgoing leg endpoint. |
| E1 1.100 | Opening camera movement. Far empty, primary peak context 0.01. No outgoing leg endpoint. |
| E1 2.701 | Far context 0.62 only at +200 ms. Far had no measurements on either side in the support windows. |
| E1 6.235 | Far v3 +58 ms. Far v5b context peak +133 ms at 0.32. Three approach points and no departure. |
| E1 22.541 | Far v3 +39 ms. Far hit 0.73 at +67 ms reduced to 0.41 in context. Sparse support around the peak. |
| E1 27.543 | Primary and restart each had four points per side. Earlier swing check found 0.62 vs required 0.65 on primary and 0.70 vs 0.75 on restart. |
| E2 3.820 | Primary and restart both start after contact. Their context peaks at −133 ms scored 0.10. No local turn. |
| U6 26.076 | Quick volley. Among 17 intersections, ten failed horizontal reversal, six reach and one support. Primary context peaked +133 ms at 0.02. |
| U7 0.000 | First exposure. Far v3 hit the boundary, far v5b context was 0.38. An incoming track is unavailable by construction. |
| U7 7.241 | No samples in any of the three support windows on either side, no fitted legs. Even archived v3 was 267 ms late. |

## Seven unmatched calls

| Time (s) | Where it appears and what to check |
|---|---|
| C1 10.170 | Competitive toss recovery added it. Prior visual review notes an apparent serve. Review the label before treating it as a negative. |
| C3 27.794 | Absent from ball-only, present with player support and in sequence. Primary x jumps from roughly 1126 to 1498 around the call. Check ownership across the switch. |
| D2 17.620 | First present in combined far recovery. No primary samples within 200 ms. Far context 0.02. A far-player cluster alone does not prove a serve. |
| D4 26.660 | Player-supported call at 0.592 from primary context 0.44. Only departure support. Inspect attribution to the right-hand trajectory. |
| D4 27.780 | Same route at 0.513 from 0.39, again departure only. All 66 local turn intersections failed reach. These tests add calls and cannot veto an existing one. |
| E2 55.839 | Paired timing error with the 56.039 mark. Compare the two times jointly. |
| U4 12.529 | Player-supported call, primary context 0.27. Track switches between x≈1118 and 768, then ends. Three intersections failed horizontal reversal. |

## What the cross-check rules out

Across all four paths raw v3 had an on-time call for 12 of the 23 misses. As a diagnostic, retain all 222 live calls and append every raw v3 call at least 450 ms from every existing live call, without suppressing additions against each other. Using the far path alone yields 224 matches and 286 extras, a gain of nine matches for 279 additional extras. Using the archived path yields 221 and 212. This is a candidate-volume check. There is no justification here for enabling this fallback globally.

The highest-value experiment is comparing local path pairs **before** enforcing single-path sample counts or horizontal reversal. Use C3 34.001 and D2 35.020/38.400 to test support and impulse, D4 39.580 for a corrupted approach, and D4 18.740 plus C3 27.794 as checks against wrong-ball matches. Preserve competing times for E2. Keep missing-evidence and clip-boundary cases separate. Evaluate on fresh recordings before promoting any rule. No classifier, thresholds, labels or production weights changed.

## Reproduction

The private sc4 run is in `~/Projects/snufspin-contacttrace.XME139`. Keep the original outputs there. In a fresh directory stage the live-play tagger files from commit `5c79b50` under `benchmarks/trajectory/rally-tagger`, this directory under `benchmarks/trajectory/physlift`, and the private output folders below at the run root.

* `motion-audit-8546458/meta.json` supplies the frozen reference and call lists. The scripts verify reference equality and replay the last two passes on the 11 recordings containing residuals.
* Use `rally-independent-04/continuity/data` bundles and `rally-independent-04/context-model.json`. Stage `frozen.json` for `rally-unseen-dec18`, `rally-independent-02/review`, `rally-independent-03` and `rally-independent-04`. For D and E include their competitive JSONs, raw calibrations, candidate, zoom, weak peak and pixel caches.
* U and C also use `physics-hit-replay/pairs/data` for the candidate caches and prior, `physics-hit-replay/rv/clips` for the pixel caches and `rally-independent-03/shot-trial/current.json` for competitive results.
* The earlier columns are saved variants, some parallel. The replay does not log every rejected internal hypothesis of every upstream detector. Counts of local turns mean intersecting line pairs before the reversal checks. One physical flight can generate many such pairs. Only the first failed condition is counted per pair.
* For visual review use the original `roots.json` mapping U/C/D/E to video directories. The private HTML embeds all 30 frame strips with track samples, scores, relative offsets and flight tests. The archive column in the page counts rounded millisecond offsets. The three live support counts use the original clock.

```bash
set -e
p=benchmarks/trajectory/physlift
export PYTHONPATH="$PWD/benchmarks/trajectory/rally-tagger:$PWD:$HOME/Projects/snufspin-tracker-benchmark/deps"
export OPENBLAS_NUM_THREADS=1
py=$HOME/Projects/snufspin-players.DrYe14/.venv/bin/python
a=$HOME/Projects/snufspin-attribution.EJmbtr/overnight
f=$HOME/Projects/snufspin-frame-tagger.CFaAGH
bin=$f/activity-v6/target/release/snufspin-shot
"$py" "$p/contact_trace.py" "$a" trace.json
"$py" "$p/contact_cross.py" "$a" --prepare "$HOME/Projects/snufspin-motioneval.vHNMPD/live.jsonl"
"$bin" --gpu 2 infer-rallies "$HOME/Projects/snufspin-rally.TWYmSZ/v3/model" cross.jsonl v3
"$bin" --gpu 2 infer-rallies "$f/abcd/v5b-real" cross.jsonl v5 --thresholds 0.55,0.55,0.4
"$py" "$p/contact_cross.py" "$a" --analyze trace.json
"$py" "$p/contact_frames.py" trace.json roots.json frames
"$py" "$p/contact_review.py"
```

# Ball detection and segment retention on review 517

This experiment uses all 12 confirmed live-play misses with completed identity annotations, across seven videos. It evaluates ball proposals at known contact windows. It neither predicts event times nor changes live-play. The 178 visible points among 208 exposures include ten visible contacts. Human clicks are only used for scoring. The reviewed times determine the before/after splits, and detector rescans are restricted to these windows. The cases informed development. 155 of the 178 clicks were made with overlays enabled.

## Coverage and ranking

A point counts once per visible frame within 12 px on the native 1920 × 1088 grid. A retained segment needs at least three distinct clicked frames within 12 px **on that segment**, covering at least half its observations. Unmarked observations count in the denominator. K applies independently on each side, globally across players and sources. The contact frame is excluded from both sides. A two-sided success requires at least one qualifying segment in each list. The two segments need not form a valid physical joint.

| Evidence | Visible /178 | Contact /10 | Points/frame | Two sides available /12 | K=1 | K=4 | K=8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cached WASB full, zoom, weak | 55 | 0 | 3.5 | 1 | 0 | 0 | 0 |
| Cached motion q ≥ 15 | 104 | 3 | 25.0 | 5 | 0 | 1 | 1 |
| Cached motion after mask | 102 | 3 | 20.0 | 5 | 0 | 1 | 1 |
| Cached WASB and motion pooled unmasked | 109 | 3 | 28.5 | 5 | 0 | 1 | 1 |
| Cached WASB and masked motion, separate lists | 107 | 3 | 23.5 | 5 | 0 | 3 | 3 |
| New tiled WASB alone | 109 | 3 | 18.7 | 4 | 1 | 3 | 4 |
| New native transients alone | 133 | 6 | 30.0 | 6 | 0 | 2 | 2 |
| Four sources, cap 32 points before fitting | 140 | 7 | 29.8 | 6 | 0 | 1 | 3 |
| Four separate sources, round robin | 145 | 7 | 66.8 | 6 | 1 | 2 | 4 |
| Four separate sources, cadence slack and agreement | 145 | 7 | 66.8 | 6 | 1 | 3 | 5 |

Availability requires three nearby measurements on each side before fitting. The last two rows also differ in the native fit, so the difference cannot be attributed to ranking alone. Under the same 32-point ceiling, cached WASB plus masked motion reached 107/178, 3/10 and one two-sided window at K=8, averaging 18.6 points. The new sources use more of that ceiling. More proposals can also raise false positives. No event precision claim follows.

The agreement arm retained 8, 11 and 13 of 24 sides at K=1, 4 and 8. At K=8, the first qualifying ranks before and after were C1 53.797 (1,3), C3 57.791 (4,1), D4 18.740 (1,1), D4 41.760 (1,5) and U7 7.241 (8,3). U7 improved from zero nearby points to 15/23. E1 27.543 lost its departure relative to the separate cached arm. C4 24.403 and E1 1.100 still have only one nearby point each. D2 29.160 improved from **three** nearby frames to seven of eight. Its contact is hidden. D2 38.400 has an unclear contact. Neither counts toward the ten visible contacts.

At 8 px instead of 12 the agreement arm retained four two-sided windows. At 12 px and 75% purity it retained three, tying the separate cached arm. Shifting all clicks 80 px left or right gave zero qualifying sides in both arms. These are sensitivity checks on correlated frames from a small, difficult sample.

## Implementation

* The existing detections stay intact. Motion masks remove points inside confident torso polygons and narrow limb regions, except near wrists. No pose means no masking. Lens distortion is reapplied to virtual motion and pose coordinates.
* The independent native detector compares a bright or yellow-green response against both temporal neighbors four exposures away and a spatial background. It returns at most 32 peaks. The tiled pass uses frozen Tennis WASB on overlapping 2×2 and 3×3 grids, centered triplets at spacing one and two, a 0.05 heatmap floor and spatial duplicate suppression. This costs 26 triplets per queried exposure. A full-rally runtime and a label-free rescan trigger remain untested.
* Every eligible endpoint pair can seed a trajectory. Nearby measurements can support multiple hypotheses. Fits use actual timestamps, then suppress redundant segments. The cadence variant allows up to 14 px of extra residual for fast motion between repeated images. It recovered the D4 pair of windows on native peaks but lost other cases. Agreement ranks a source's top eight by shared locations with other sources minus its zero-based rank. All four sources observe the same footage.
* No classifier was trained. Keep live-play frozen until testing automatic windows and off-contact clutter on separate recordings.

## Reproduce on sc4

Use a fresh directory with the six Python files here plus copies of `data/`, `roots.json` and `distances.csv` from `~/Projects/snufspin-ballpool.F2lBZ9`. The inputs are the seven frozen measurement bundles, paths to original videos and the unchanged review-517 CSV. The CSV SHA-256 is `f822078b22dfdefb9911bc7d7011ab1103b7488d8ce1d736ece4a8e30d3039d8`. The scripts verify clocks and source hashes. The lens module comes from live-play at 5c79b50.

```bash
set -e
p=$HOME/Projects
py=$p/snufspin-players.DrYe14/.venv/bin/python
export PYTHONPATH=$p/snufspin-contacttrace.XME139/benchmarks/trajectory/rally-tagger:$p/snufspin-tracker-benchmark/deps
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$py" test_pool.py -v
"$py" audit.py > baseline.log
cp audit.json baseline.json
CUDA_VISIBLE_DEVICES=1 "$py" tiles.py "$p/snufspin-tracker-benchmark/upstream"
"$py" tiles.py
"$py" audit.py > results.log
"$py" sensitivity.py > sensitivity.log
```

The full report and per-frame segment coordinates are in `audit.json`. In `retention.csv`, zero rank means no qualifying segment. The archived run used the original frozen model with SHA-256 `9d391239ab10c733f8e5bfadf16ab72838e7a8ebc88e8ae2038501c03d42b4bb`. Seven tests passed and replaying the cached proposals with independent copies of the inputs reproduced the complete audit byte for byte.

See the [tile ablations and frozen replays](tile_trial.md) for cost, off-contact clutter and hit recall on D and E1.

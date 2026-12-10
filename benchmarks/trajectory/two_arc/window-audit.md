# Rebound direction and window validation pilot

The earlier weak heading prior (20° scale, weight 0.001) allowed substantial monocular depth ambiguity. A stronger prior (8°, weight 1) substantially improved outgoing velocity recovery on a deterministic AD validation subset. Production inference now uses that prior and attempts a 300 ms numerical fit when continuous observations are supplied, retaining the 150 ms and incoming-only fallbacks. The pretrained encoder's 150 ms window is unchanged. These are synthetic validation results, not measured accuracy on amateur footage.

## Matched comparison

The pilot uses the first 96 eligible physical validation-shot IDs ordered by SHA-256, retaining all 283 eligible camera views. It uses the frozen `c-physical` incoming predictions, clean rebound observations and jittered bounce marks. All arms receive the same views and use the same reprojection gate and two-seed ambiguity check. Scorer-only impact velocities and contact positions never enter fitting. AD, not ACE or CalTennis, supplies the selection evidence. Results are per view, not independent per-shot replicates; no significance claim is made from this pilot.

Each error comparison below uses the intersection of that arm's accepted views with the weak-prior 150 ms baseline. Errors are norms of **velocity-vector differences**, converted to km/h; they are not differences of scalar speeds.

| Prior and window | Accepted / 283 | Matched views | Baseline vector error median (km/h) | Candidate median (km/h) |
| --- | ---: | ---: | ---: | ---: |
| Weak, 150 ms | 255 | 255 | 25.03 | 25.03 |
| 8°, 150 ms | 277 | 252 | 25.39 | 3.63 |
| 8°, 300 ms | 279 | 254 | 25.18 | 2.98 |
| 8°, 450 ms | 279 | 254 | 25.18 | 2.98 |
| 8°, 600 ms | 278 | 253 | 25.33 | 3.21 |
| 8° plus speed bounds, 300 ms | 280 | 255 | 25.03 | 2.98 |

The median landing error with fallback was 0.421 m for the weak 150 ms baseline and 0.416 m for the selected 8°/300 ms arm. Longer is not uniformly better: the 8°/600 ms arm had 0.474 m median landing error with fallback. With the weak prior alone, extending 150 to 600 ms reduced matched vector error from 25.86 to 5.06 km/h, so the improvement is not solely imposed by the stronger prior.

Isolating window length with the 8° prior held fixed, all 277 accepted 150 ms views also fit at 300 ms. Their median outgoing vector error fell from 3.62 to 2.92 km/h.

The proposed bounds were implemented as an experimental parameterization tied to the **current fitted** incoming impact velocity: forward ratio 0.25–1.05, lateral speed at most `0.35*vh + 1.5`, vertical ratio 0.40–0.95. Of 280 accepted bounded 300 ms fits, 52 were within 0.005 of a normalized velocity bound. They added little median accuracy over the heading prior alone, so these ratios were not promoted to production hard limits.

Of 96 physical shots, 95 had both reference impact velocities. All 95 satisfied the proposed speed bounds. Their absolute heading-change percentiles at p50/p90/p95/p99/max were 2.25°/6.25°/8.11°/13.47°/21.31°. This supports a small-turn prior on this AD sample, but not a universal 15° cap. Strong priors can bias otherwise clean short arcs when sideways motion lies largely along camera depth; improved population medians do not eliminate that limitation.

## Physics and longer-window limits

The expression `R*omega` has velocity units, not impulse units. In an ideal rigid point-contact model, tangential slip is `u_t = (v + omega cross (-R*z_hat))_t`. A sticking impulse gives `Delta v_t = -kappa/(1+kappa) * u_t`, with `I = kappa*m*R^2`, subject to the friction impulse limit. The factor 2/5 arises for an ideal thin shell (`kappa=2/3`); it is not by itself a universal lateral impulse bound for a deforming tennis ball. A vertical-axis sidespin component does not directly move the bottom contact point; the relevant horizontal-axis component must be considered. [Cross's measured spin and bounce discussion](https://www.physics.usyd.edu.au/~cross/SPIN%20GENERATION/Spin%20Generation.htm), [Cross's grip/slip discussion](https://www.physics.usyd.edu.au/~cross/BOUNCE.htm).

The rebound model remains gravity plus drag. A scorer-only diagnostic launched it with reference outgoing velocity and compared its path with AD: median path RMSE was 0.073/0.063/0.064/0.073 m over the 150/300/450/600 ms windows, excluding the first 40 ms. The available reference duration varies by shot, so these medians are not a matched Magnus ablation. They do not prove outgoing Magnus is negligible on real footage. No outgoing spin label or fitted Magnus term was added.

AD exports already terminate at the next recorded bounce or track end. Real-video exporters require a reviewed exclusive next-hit/bounce/track-end frame for windows above 150 ms; local continuity checks stop extension across a track break. These checks are not a new general-purpose next-hit detector. The original automatic-bounce export remains at 150 ms unless a reviewed bounded segment is supplied.

## Verification and reproduction

- 18 Python tests and 7 Rust refiner tests cover ratio Jacobians, fixed/free timing, reversed rebounds, direction priors, longer selection, gaps and exclusive event boundaries.
- Python/Rust parity on 12 short/long AD fixtures: both accepted 10; maximum contact difference 0.54 mm and outgoing velocity difference 0.00264 m/s.
- Three paired 150/300 ms encoder runs had identical spin, stroke and incoming detection estimates. Two extended their accepted rebound span from 117 to 267 ms; one remained incoming-only.
- `mar9-04`'s existing short input now yields incoming velocity `[11.54, 4.04, -5.76]` and outgoing `[7.79, 2.74, 4.64]` m/s with 3.13 px outgoing RMS. The independent outgoing-speed gate still rejects speed publication. Its predicted topspin remains 289.294 rad/s. This is a runtime smoke check, not real-world kinematic validation.

```sh
.venv/bin/python -m benchmarks.trajectory.two_arc.window_audit \
  EXAMPLES OUTPUT --max-shots 96 --workers 4 --clock jitter
```

`EXAMPLES` requires the frozen `validation-observations.jsonl` and separate `shot-reference.jsonl` files. The runner emits per-view `rows.jsonl`, policies, matched acceptance/error summaries, reference-bound violations and force-model diagnostics. Local run artifacts are in `outputs/rebound-window-audit/jitter/`.

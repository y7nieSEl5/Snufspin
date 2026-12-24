# Shared racket contact pilot

This is a two-shot experiment. It leaves the production decoder and inference binary unchanged.
The implementation uses the private residual and parameterization from the physics branch.
Install it in a disposable archive, since the installer edits that copy of the crate.

## Reproduction

From the experiment checkout on the Mac, set `run` to a fresh absolute directory on sc4.

```sh
run=$(ssh sc4 'mktemp -d "$HOME/Projects/snufspin-physlift.XXXXXX"')
git archive 8d179bd6db9cce7e2bd9b5019d9630cf27396184 rust/shot-model benchmarks/trajectory/two_arc/ode_benchmark.py benchmarks/trajectory/ad-phone-inputs.json benchmarks/trajectory/ad-camera-stress-inputs.json |
  ssh sc4 "cd $run && tar xf -"
git archive HEAD benchmarks/trajectory/physlift | ssh sc4 "cd $run && tar xf -"
```

On sc4 in that directory, use the cached Rust dependencies and Python environment.

```sh
source ~/.cargo/env
export OPENBLAS_NUM_THREADS=1
py=$HOME/Projects/snufspin-players.DrYe14/.venv/bin/python
stereo=/mnt/zhitai/lyf/caltennis-stereo.wBkJjY
space=$HOME/Projects/snufspin-attribution.EJmbtr/overnight/spacing
$py benchmarks/trajectory/physlift/install.py rust/shot-model
(cd rust/shot-model && cargo build --offline --locked --release -j 6 && cargo test --offline --locked --release -j 6)
$py -m unittest -v benchmarks.trajectory.physlift.test_pair
$py -m benchmarks.trajectory.physlift.benchmark "$stereo/stereo-final" \
  --anchors "$stereo/gap-replay.gheEUi/guarded-results" >summary.log
$py -m benchmarks.trajectory.physlift.challenge "$space" \
  "$space/outputs/caltennis-review-ca6ff52-e4d1c13/data" >challenge.log
```

Per-example outputs are synthetic.json, stereo.json, anchored.json and challenge.json.
The saved replay and Stage 2 predictions are frozen inputs. This experiment trains no model.

## Pair objective

The experimental `snufspin-shot rally` command reads one JSON object per line.
Pass two single-view ODE cases in `shots`, on one clock with identical calibration,
the nominal `hit_s`, a nonnegative `radius_s`, a boolean `rescue` and two arrays
of evaluation times in `times`. See benchmark.py for examples. Evaluation times
only sample the returned curves. The output always includes independent results
and a separate joint candidate or rejection reason. Retain independent results
on rejection. No joint covariance or public spin confidence is estimated.

The optimizer starts from the guarded independent solutions. It keeps both
11-parameter bounce models, including the robust image loss, range anchor,
spin and rebound priors. It integrates with the same fixed aerodynamics in
both directions. A three-coordinate difference at the shared time has a
6 cm scale. No racket velocity or spin is tied. Positive timing radii add
a Gaussian penalty with standard deviation half the radius and box bounds
intersected with the observation gap. A dense solve suffices for two shots.

Both shots must retain 60% support within 8 px on each arc. Both extrapolated
contact heights must lie between one ball radius and 4 m, with separation
at most 24 cm. The rescue flag allows only a left support failure to retry
with two rebound samples. The original gap and span limits still apply.
No shot with zero rebound observations is recovered here.

## Evaluation design

* A freezes the contact. B also removes observations within 75 ms of the
  left bounce. B2 retains just two of the remaining rebound observations.
  Its additional sparse independent control uses the same seed and relaxed
  support with no continuity term.
* C perturbs the given time by 40 ms in alternating directions and allows
  80 ms movement. T starts at the original time and allows 160 ms movement.
  B2T combines sparse support with that wider timing interval.
* Synthetic pairs use seed 731, 60 Hz, 2 px independent Gaussian noise,
  alternating court direction and an exact shared endpoint. Simulation
  uses the fitter's ODE. The same dynamics and known arc memberships make
  this an optimistic test. Seeds come from monocular pixels.
* CalTennis uses adjacent crops in the same window within 2.7 s with
  opposing longitudinal velocities differing by at least 10 m/s. Their
  fitted horizontal stereo lines must intersect within the missing interval.
  That intersection supplies a **proxy time**. It can be wrong, and adjacent
  crops need not represent a real shared hit. Stereo supplies arc membership
  and evaluation positions. Each solve sees one camera. Two views of 14 pairs
  give 28 evaluations, 26 validation and only two test. Some pairs share a shot.
  The optional anchored trial uses the frozen Stage 2 pipeline's fitted range
  at the incoming midpoint, only for unmasked arms to avoid leaking hidden pixels.
* Medians compare accepted pairs on identical timelines. RMSE is Euclidean
  position error over both arcs. Depth measures mean absolute error along
  the reference ray, speed uses incoming path length over time with quadratic
  smoothing of stereo truth, and landing uses horizontal distance. Spin is
  incoming topspin component error on simulation only. Rejections count
  against coverage. The recorded 10 cm regressions are per-shot RMSE increases.

## Results

Median 3D RMSE in centimetres, independent → linked on common accepted
examples. B2 and B2T use the two-sample independent control for the left
column. The standard independent fit rejects all two-sample left shots.
The last column counts right neighbors whose RMSE rose by more than 10 cm.

| Data | Arm | Accepted | Left | Right | Right regressions |
|---|---|---:|---:|---:|---:|
| Synthetic | A | 100/100 | 16.5 → 15.0 | 15.4 → 10.7 | 1 |
| Synthetic | B | 100/100 | 21.5 → 18.9 | 15.4 → 11.1 | 2 |
| Synthetic | B2 | 100/100 | 31.4 → 22.1 | 15.4 → 11.4 | 3 |
| Synthetic | C | 100/100 | 16.5 → 15.0 | 15.4 → 11.5 | 2 |
| Stereo | A | 24/28 | 26.1 → 38.7 | 24.8 → 46.0 | 14 |
| Stereo | B | 14/28 | 35.0 → 54.2 | 24.1 → 36.7 | 5 |
| Stereo | B2 | 14/28 | 33.8 → 84.6 | 23.6 → 46.2 | 5 |
| Stereo | B2T | 16/28 | 33.8 → 33.6 | 24.1 → 22.9 | 1 |
| Stereo | T | 28/28 | 22.4 → 22.7 | 24.8 → 20.8 | 1 |
| Stereo with frozen range | T | 25/28 | 21.4 → 22.6 | 19.8 → 17.4 | 0 |

Synthetic C reduced median absolute contact error from 40 to 0.62 ms.
Synthetic B2 left landing error fell from 16.2 to 13.3 cm, along-ray
error from 27.3 to 19.3 cm, speed error from 1.62 to 1.52 km/h and
spin error from 124 to 122 rpm. Spin improvements were inconsistent.

Stereo T moved the proxy by a median 98 ms. There is no independent label
to score that change. Four left shots regressed by over 10 cm. B2T recovered
the same 16 left shots as the sparse independent control. Landing improved
from 22.3 to 18.1 cm, depth from 28.9 to 28.0 cm and speed from 2.81 to
2.78 km/h. Eight other attempts lacked span and four lacked support.
The results favor testing flexible time with reviewed contact labels before
using continuity in production. Fixed proxies are harmful even with frozen
range anchors.

## D. Challenging segmentation

The detector experiment takes the supported-run conflict-replacement tracks
and final-branch replay. It scans measurement times with at least five
observations on each side within 135 ms. Each local model uses perspective
projection and gravity with robust depth-weighted least squares. This short
window approximation omits drag and spin. Flight has one velocity, a bounce
uses ground height and fixed restitution, and a hit has a shared position
near a tracked player and two velocities. Clutter has a constant rejection
cost. Every third observation is withheld globally. Split scores include
a three-parameter complexity penalty. Neighboring candidates must agree.
These validation points select the event and are not a separate test set.
A merge requires repeated strong flight support around an existing call.
The output is a list of proposed edits, without replay rendering or refitting
all subsequent shots.

Across three reviewed development clips with 63 marks, the saved replay
matched 59 of 70 calls at 100 ms and 47 at 50 ms. The final split-only
policy matched 60 of 71 and 48 at 50 ms, keeping 11 unmatched calls.
It proposed 54.197 s for the March 4 tap at 54.230 s. At 7.325 s the
held-out flight cost was 13.1 versus 21.0 for a hit including the penalty.
No existing call was removed, so rejection of false hits remains unproven.

The initial unrestricted scan added 34 unmatched calls. After tightening
the player prior, sharing that depth option with flight, limiting the
outlier penalty and requiring nearby support, the unrestricted scan added
one match and two unmatched calls. Both extras fell outside decoded shots.
Restricting splits to displayed shot intervals removed them. These choices
were made after inspecting the clips. The final counts are development
results and need replication on untouched recordings.

## E. Full ODE segmentation comparison

[segmentation.py](segmentation.py) runs a separate offline decoder. It consumes
the same recorded tracks, player tracks and displayed windows as D. The D
ballistic score is no longer required to propose a split. After rebuilding
the archive above with the current rally.rs, run on sc4 with the same variables.

```sh
$py -m unittest -v benchmarks.trajectory.physlift.test_pair benchmarks.trajectory.physlift.test_segmentation
$py -u -m benchmarks.trajectory.physlift.segmentation "$space" \
  "$space/outputs/caltennis-review-ca6ff52-e4d1c13/data" --output combined.json
```

Use `--fold 0` through `--fold 3` for a single partition without consensus
or a final refit. For an unlabeled clip, replace both directory arguments
with `--input clip.json`. Supply a JSON object with these fields.

* `track` contains the fixed Rust-format camera and sorted measured
  `samples` with `time_s` and `pixel` as in the spacing replay.
* `pose` is the corresponding players.json with frame timestamps and
  near/far player boxes and court positions.
* `windows` is an array of [hit time, window end] pairs on the same clock.

The output contains the revised event times, edit lists, per-fold comparisons
and final split parameters. The benchmark wraps this output by clip ID.
No production shot files, classification or rendered replays are rewritten.

### Decision procedure

1. Hold out every fourth measured pixel before filtering and generating
   candidates. Rotate the offset across four passes. The upstream track,
   player tracks and initial replay windows stay frozen across passes.
2. Within each continuous track, find neighboring downward-to-upward image
   turns. Search the cuts between them near a player. Include up to 450 ms
   before the first turn and 270 ms after the second. Evidence can extend
   beyond a displayed window. A new event must fall inside one.
3. Fit the one-shot model with a bounce at either turn or on a 100 ms
   candidate grid. Fit the two-shot model with a bounce at each turn, a
   6 cm continuity scale and a 1.2 m horizontal player prior. Reject contacts
   beyond 2.5 m of the player. Refine hit time within each training sample
   bracket and at most 120 ms from its midpoint. Both alternatives fit all
   training observations in the comparison window, including late rebound
   points. Both use the same relaxed minimum of two outgoing measurements.
4. Choose each model's lowest training cost fit before revealing the held-out
   pixels. On those pixels sum squared errors in 3 px units capped at 25
   per point. Subtract the split cost and a heuristic 12 log(N) complexity
   charge from the single cost, where N counts training points. Require at
   least six evaluation points and at least two on either side. A split
   needs gain above 6 and 70% within 8 px. Merges require gain below −6,
   a supported single fit, 80% within 8 px and no higher raw held-out loss.
   Failed physical fits alone cannot justify edits.
5. Group split votes spanning at most 160 ms. Require two distinct folds
   and refit on the full filtered track within 80 ms of the median vote.
   Merge votes must target the same isolated existing hit in two folds.
   This is a heuristic consensus over overlapping fits. The votes are
   correlated and do not represent independent replications.

### Reviewed development results

| Policy | Calls | Matches within 100 ms | Matches within 50 ms | Unmatched at 100 ms |
|---|---:|---:|---:|---:|
| Frozen replay | 70 | 59/63 | 47/63 | 11 |
| Local ballistic split (D) | 71 | 60/63 | 48/63 | 11 |
| ODE comparison (E) | 72 | 61/63 | 48/63 | 11 |

Both additions were on March 4. No events were removed. The first miss
at 7.325213 s had votes at 7.325213 and 7.425330 s. The other two folds
lacked a supported turn pair. The refit returned 7.375271 s, 50.058 ms
late, with 4.94 cm endpoint separation. The first shot's topspin and
second shot's sidespin reached bounds. Treat this timing as tentative
and avoid interpreting fitted spin as measured spin. The second miss at
54.229935 s received four votes from 54.213249 to 54.246621 s and refit
at 54.246621 s, 16.686 ms late, with 2.52 cm endpoint separation.

Of 97 candidate windows across folds, 25 favored a split, one was
ambiguous and 71 lacked a valid split. Existing calls and window guards
prevented most split decisions from adding events. Coverage depends on
two visible turns and tracked players. The experiment gives no evidence
of useful false-hit removal yet. The four-fold policy was developed after
inspecting March 4 support failures. These clips cannot establish how well
the policy generalizes to new recordings.

## F. Archived motion heads and depth priors

[Continuous 3D and event selection](motion.md) reports the subsequent A–D
diagnostics, including the exported auxiliary heads, reranking with explicit
velocity changes, Stage 2 depth weighting and observation interventions.

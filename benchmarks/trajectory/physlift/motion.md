# Does continuous 3D help Snufspin?

**Use the motion predictions as additional evidence when comparing hit candidates. Keep the current depth prior and the original replay as the default.** The stronger archived head recovered 12 hits and displaced five at the same call count. Both heads improved the selector replay, but the smaller gain is compatible with chance. These are development comparisons. No production decoder or neural checkpoint changed.

## A. What the old auxiliary heads know

The training-only heads from `6b42bb3` now export six states per frame in metres and m/s. Each head runs with its own matching epoch-five encoder. The real-data pass receives frame times, calibration and ball observations on 90-second tracks. No shot boundaries or labels are supplied. Overlapping contexts emit their scored interiors once. The Stage 2 reconstructor is a separate per-shot network.

The 56 single-camera timelines with scored stereo crops cover 144 physical shots from four sessions. Reference positions come from the same camera pair, so views and neighboring frames are correlated. Measurements supported by both views are easier than an arbitrary frame. Errors below are absolute means over 13,014 view-times. For velocity, use the reference longitudinal slope over ±100 ms on one side of a bounce, requiring four points spanning 60 ms and at least 3 m/s in magnitude. This leaves 12,764 view-times.

| Auxiliary weight | Longitudinal error | Along-ray error | Height error | Longitudinal velocity error | Correct direction |
|---|---:|---:|---:|---:|---:|
| 0.03 | 2.36 m | 2.26 m | 0.40 m | 4.08 m/s | 98.96% |
| 0.10 | 2.09 m | 2.07 m | 0.30 m | 3.95 m/s | 99.01% |

The 0.10 head predicted negative heights on 2.35% of these samples. At the stereo reference instants there were no missing measurements or disagreements over 35 px with projected reference positions. That selection prevents estimating natural gap accuracy or ball identity errors from this cohort.

### Perturbing real tracks

At the middle incoming sample of each of the 288 views, remove measurements within ±100 ms or displace them horizontally by 200 pixels, keeping all other measurements fixed. Run the 0.10 network again. This simulates a gap and a spatial tracking error. A displaced path still has much of the correct motion and is easier than switching to a different moving ball.

| Input | Longitudinal error | Height error | Direction correct | Hit score ≥0.55 within the window |
|---|---:|---:|---:|---:|
| Original | 2.01 m | 0.36 m | 288/288 | 0/288 |
| Gap | 3.62 m | 0.43 m | 288/288 | 14/288 |
| Displaced | 2.45 m | 0.30 m | 288/288 | 0/288 |

The gap increased depth-related error and sometimes created a hit-like signal mid-flight. This check measures scores before peak selection. It does not measure contact recall during occlusion.

## B. Feeding motion into hit selection

Train regularized logistic classifiers on P2, P3, T1, T2, T3 and V5 (452 marks). Score 23 different U/B/C/D/E recordings with 238 marks. Exclude D3 and E3, mask approximate and unknown intervals, and match calls one-to-one within 100 ms. This is a recording split for the classifiers. The footage has informed prior development. The two checkpoints share training data and seed.

The event features are the three frozen frame probabilities. The 3D features include vector and scalar velocity changes, signed reversal, turn angle, vertical change, height and position change on opposite sides of a candidate at 80 and 160 ms scales. The 2D control fits angular velocity on both sides over 120 and 240 ms. All variants rank the same candidates within an arm, keeping each recording's original call count. This tests ranking only. It cannot add calls on a recording with no initial calls.

### Starting from the archived selector replay

This is the most relevant comparison for editing existing event lists. The original replay uses v3, contact refinement and the guarded selector with sparse poses. It omits the later crop recovery, continuation joins and native swing search. It reproduced the [archived control](../../recovery/contact-windows.md) on all 29 recordings (477/690 with 284 extras). The table excludes the six classifier training recordings.

Include existing calls and additional head peaks at least 180 ms from existing calls. Give the classifier an indicator for an existing call. All rows have 290 calls. Each cell shows matched hits within 100 ms followed by matches within 50 ms.

| Ranking | Weight 0.03 | Weight 0.10 |
|---|---:|---:|
| Original replay | 139 / 108 | 139 / 108 |
| Event probabilities | 139 / 108 | 139 / 108 |
| Events and 2D motion | 140 / 109 | 140 / 109 |
| Events and 3D motion | **142 / 109** | **146 / 113** |
| Events and both motion sources | 144 / 111 | 144 / 111 |

At 0.10, event probabilities plus 3D changed 151 unmatched calls to 144. Against the original replay it improved eight recordings, hurt two and tied 13. At 0.03 the change was +10/−7 hits. Resampling 23 recordings with replacement 5,000 times gave a central 95% range for net hits of +1 to +13 at 0.10 and −5 to +10 at 0.03. These descriptive intervals do not account for model selection, shared sessions or training variation.

### Starting from frame peaks alone

Use local hit maxima ≥0.03 with 180 ms suppression and keep the same per-clip count as at 0.55. No selector decisions enter this comparison. At most 189/238 marks have a matching candidate in each arm. The first number is matched hits, the second is the number of calls.

| Ranking | Weight 0.03 | Weight 0.10 |
|---|---:|---:|
| Frozen hit score | 111 / 208 | 112 / 205 |
| Event probabilities | 111 / 208 | 115 / 205 |
| Events and 3D motion | 117 / 208 | 118 / 205 |
| Events and 2D motion | 112 / 208 | 110 / 205 |
| Events and both | 120 / 208 | 119 / 205 |

On the three pilot clips at annotated times, predicted height separated hits from bounces better than vector change magnitude (0.878 versus 0.683 ROC AUC for the 0.10 head). Median predicted height was 1.24 m at hits and 0.15 m at bounces. The median 80 ms velocity change was 14.25 m/s at hits, 8.38 at bounces, 3.38 at unmarked active times, 2.27 in downtime and 3.81 at unmatched low-threshold hit peaks. These unmarked times are proxies. Only 44% of hits reversed estimated longitudinal direction on that short scale. A mandatory reversal check would discard many hits.

## C. How much depth evidence to keep

Instrument the targeted Stage 2 epoch-48 model on the raw monocular crops. Map estimates by timestamp, keeping positive depths above the 0.45 cleanliness cutoff. The single-shot and shared-contact fits use stereo-defined arc membership, single-view pixels and the same initialization in every arm. The joint comparison uses the [flexible proxy time protocol](README.md), with 26 validation and two test views. This isolates the final depth residual from proposal quality. It does not evaluate automatic segmentation.

The midpoint control uses one 4 m standard deviation anchor. The next three variants distribute the same total inverse variance over up to six temporally spaced estimates. The strong arm gives each estimate its own 4 m scale. The off arm effectively removes the final depth residual but keeps the same initialization. All arms accepted 106 validation views, 62 regression test views and 28 paired views. Values are median 3D RMSE in cm on matching timelines.

| Anchor choice | Validation | Regression test | Pair left | Pair right |
|---|---:|---:|---:|---:|
| Midpoint | 21.51 | 41.06 | 22.60 | 18.88 |
| Uniform | 21.42 | 40.71 | 22.17 | 18.80 |
| Cleanliness weighted | 21.43 | 40.71 | 22.19 | 18.81 |
| Predicted error weighted | 21.46 | 40.86 | 22.25 | 18.83 |
| Strong | 23.69 | 41.37 | 23.08 | 16.88 |
| Off | 22.56 | 42.36 | 22.27 | 19.68 |

The strong arm increased RMSE by more than 10 cm on 12 validation and five test views. Matched median changes at equal total weight were under 1 mm. Differences of medians in the table can be larger than medians of paired differences.

A separate ridge regressor learned log(0.1 + absolute range error) on 61,400 reliable points from 1,024 synthetic validation flights. Features include depth, phase, gaps, motion, image height and focal length. Its output estimates relative error, not a calibrated standard deviation. Test-view mean absolute range errors by predicted quartile were 0.63, 0.95, 1.48 and 2.06 m. Spearman correlation with error was 0.443 versus 0.069 for one minus cleanliness on the same 7,061 points. This supports distinguishing track reliability from depth error. The better ranking did not translate into a material ODE accuracy gain.

## D. How much does fixing observations help?

Freeze each frame detector and its 0.55 hit/bounce thresholds. Evaluate paired alternatives on identical frame clocks and camera calibrations. The three pilots use the previous supported crop run with conflicts replaced. The four primary recordings use archived weak-peak extension and stereo-projected corrections. These four also informed the original frame models' fine-tuning. Stereo corrections only apply where a proxy was available. No full manual trajectory labels exist for these contacts.

Each cell is matched hits / unmatched calls at 100 ms. The control is the weight-zero frame model. The selector and later ODE edits are excluded here.

| Track | Changed samples | Control | 0.03 | 0.10 |
|---|---:|---:|---:|---:|
| Pilots original, 63 hits | 0 | 38 / 30 | 37 / 28 | 37 / 28 |
| Pilots crop recovery | 212 | 39 / 28 | 37 / 26 | 37 / 25 |
| Primaries original, 60 hits | 0 | 43 / 10 | 44 / 9 | 43 / 9 |
| Weak-peak extension | 1,830 | 44 / 9 | 43 / 9 | 43 / 9 |
| Stereo-supported correction | 362 | 43 / 9 | 44 / 8 | 43 / 8 |
| External-camera-only support | 37 | 43 / 10 | 44 / 9 | 43 / 9 |

The control gained three hits and lost two under weak-peak extension. Its bounce matches rose from 39/49 to 42/49. At weight 0.10, extension gained four hits and lost four. The absence of a net stereo hit gain cannot isolate the source of failure. The earlier stereo audit found insufficient two-sided stereo support around 15 of 17 misses.

On the separate 23-recording selector suite, 46/99 missed hits had at least three samples spanning 60 ms on each side between 20 and 160 ms from contact. Of the rest, 26 had this support on one side and 27 on neither. Even two-sided measurements can follow the wrong ball. Combining the selector and 0.10 frame candidates covered at most 195 of 238 marks before ranking. Improving that candidate pool and testing explicit motion on fresh recordings are higher priorities than increasing depth weights.

## Reproduction and outputs

These experiments use existing private inputs on sc4. From the experiment checkout, make an isolated source tree. Keep the two crate revisions separate.

```sh
run=$(ssh sc4 'mktemp -d "$HOME/Projects/snufspin-motion.XXXXXX"')
fixtures="rust/shot-model benchmarks/trajectory/ad-phone-inputs.json benchmarks/trajectory/ad-camera-stress-inputs.json"
git archive 8d179bd6db9cce7e2bd9b5019d9630cf27396184 $fixtures benchmarks/trajectory/two_arc/ode_benchmark.py | ssh sc4 "cd $run && tar xf -"
git archive 6b42bb38abffa03609f756d63d12b87323f38ed3 $fixtures benchmarks/trajectory/rally-tagger/gridtracknet-noise.json | ssh sc4 "cd $run && mkdir motion && cd motion && tar xf -"
git archive HEAD benchmarks/trajectory/physlift | ssh sc4 "cd $run && tar xf -"
ssh sc4 "cd $run && bash benchmarks/trajectory/physlift/motion_trial.sh 1"
```

Run these commands in Bash for word splitting of the fixture list. The script condenses the commands used for the individual runs. The recorded run used GPU 1 for neural inference and GPU 3 for the parallel perturbation check.

* `motion-{aux,light}/frames.jsonl` holds the per-frame position and velocity predictions. The control emits null states. `*-motion.json` contains aggregate errors. `*-stereo-frames.json` and `stress-results.json` retain paired samples.
* `*-events.json` holds intervention metrics, distributions, classifiers and clip calls. `*-candidates.jsonl` contains per-peak evidence. `*-replay.json` records selector comparisons, learned weights and hit support. For compatible recordings, pass the saved model, exported frame row, original track and displayed times to `motion_replay.rerank`. It returns proposed times only.
* `depth-trial.json` holds all single and pair scores. `range-model.json` contains the fitted synthetic regressor. `motion-weights.sha256` identifies all frozen neural weights.

The two Rust archives passed 56 and 70 tests. The Python suite passed 14 tests. The reproduction script was syntax checked separately.

See the [contact error audit](contact_trace.md) for the stronger live-play ownership baseline, frozen detector comparisons and all 30 residuals.

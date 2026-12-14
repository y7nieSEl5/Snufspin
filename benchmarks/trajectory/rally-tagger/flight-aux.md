# Whole-rally 3D supervision experiment

Base commit `2efcac8` contains the Combined contact detector and the masked validation scorer. The later WASB spacing, clutter removal and tracklet experiments are excluded. The purpose is to isolate whether training with 3D targets improves the existing hit detector.

## Design

The generator records position and velocity in court coordinates before occlusion, tracking noise and missing runs. It integrates forward from the last physical sample to the frame query on a nominal 30 or 60 Hz grid. Each segment ends before the next impulse. At a contact coinciding with a frame the outgoing segment owns that frame. Both crop offsets and inter-rally pauses are applied before sampling. A missed observation can therefore have a known target. Dead phases, tosses, padding, context outside the scored interior and real footage have no 3D loss.

A zero-initialized linear head reads the same 96 features as the event classifier. Targets are XYZ centered at (11.885, 5.485, 1) m with scales (12, 5, 2) m and court-axis velocities scaled by (25, 6, 6) m/s. A masked average Huber loss across the six coordinates adds to the original objective at weight 0, 0.03 or 0.10. These are fixed ablations. Context still spans up to 12 seconds, with each six-second interior scored once. The model sees multiple strokes and downtime without receiving a shot segmentation. Long rallies still use overlapping contexts.

The head is saved separately for continuation and simulator diagnostics. The original schema-4 inference executable loads just the tagger. No additional inference inputs, trajectory fitting, physics feedback or score threshold changes are introduced. Stage2 uses the original binary and frozen checkpoint with adaptive bounce gaps after contact selection.

## Controls

- Generated 8,000 train, 480 validation and 640 test timelines with seeds 931, 932 and 933. The camera, rate, event list and observations exactly matched the archived rows after excluding unused player channels. There were 2,900,179 training flight frames, including 505,179 without a sample rounded to that frame. Diagnostic gap counts use the tagger availability feature with a 0.49-frame tolerance.
- Each arm started at the same v4 pose checkpoint with player inputs masked. Seed 831, ten epochs at batch 24. Selection used the original validation loss without the auxiliary term. The following five fixed epochs each used 16 updates of 16 windows, half synthetic and half drawn from the same four previously reviewed real clips with 60 hits. The 3D arms retained their respective weight during synthetic replay.
- The original and retrained control yielded byte-identical frame predictions, Combined calls and shot window exports across the two real suites. The original validation cut proposals also reproduced exactly.
- Use validation revision 443 with V1 and V2 scored as downtime, V3 excluded from scored events and durations, and both V5 outages masked. The 106 labeled hits come from one elevated camera on one date. Five older historical clips provide a separate regression check. The three reserved test clips were never run. There was one training seed and no new human labeling.
- One-to-one hit matching maximizes matches and minimizes total absolute timing error. Shot separation requires adjacent labeled contacts to match consecutive predictions within 100 ms and an exported first shot, excluding unreviewed gaps, downtime and net interruptions. Stage2 success counts matched contacts with either a one-arc or a two-arc result. This measures coverage only. Live retention uses the original conservative reference before any explicit frame-stall veto.

## Results

The main comparison uses unchanged Combined selection with v3 and one frame model. Both auxiliary heads found exactly the same 33 validation hits as Combined at ±100 ms. The larger weight also dropped a correct Mar 4 hit on the old suite. **Keep Combined as the reference.** The small precision changes need replication, and neither weight improved real shot separation.

| Suite and model | Calls | Matches ±50 ms | Matches ±100 ms | Precision / recall ±100 ms | Separated intervals | Stage2 resolved among matches |
|---|---:|---:|---:|---:|---:|---:|
| Validation, current or control | 67 | 26 | 33 | 49.3% / 31.1% | 11/88 | 32/33 |
| Validation, 0.03 | 65 | 27 | 33 | 50.8% / 31.1% | 11/88 | 32/33 |
| Validation, 0.10 | 62 | 26 | 33 | 53.2% / 31.1% | 11/88 | 32/33 |
| Historical, current or control | 132 | 90 | 104 | 78.8% / 81.9% | 78/113 | 103/104 |
| Historical, 0.03 | 131 | 90 | 104 | 79.4% / 81.9% | 78/113 | 103/104 |
| Historical, 0.10 | 130 | 90 | 103 | 79.2% / 81.1% | 77/113 | 102/103 |

### What changed

- The 0.10 model made five fewer false calls on validation, two fewer on V4 and three fewer on V5. One of those five was in downtime. Both auxiliary models kept the same 30 matched hits with an absent contact-frame observation. All models still missed 12 opening, 11 closing and 50 interior hits. The pre-veto trim policy retained 99.18% of marked live time and split one rally for all three models.
- At the existing 0.10 proposal floor, unshifted neural peaks could match 74, 75 and 74 of the 106 annotated hits for the current, light and stronger models. This tests available candidates before v3 timing adjustment and selection. The missed Mar 4 hit had the same candidate timing in all arms, 20.42 ms early. Its score fell from 0.485 to 0.456 and 0.430, crossing the fixed 0.45 paired threshold in the last case. No threshold was changed.
- The standalone frame tagger matched 26 validation hits on 47, 45 and 43 calls respectively. Bounce matches at ±100 ms were 23/97, 24/97 and 24/97 on 59, 57 and 60 calls. V3 fusion alone does not explain the unchanged hit recall.
- On 640 held-out synthetic timelines the standalone frame model matched 3,370, 3,377 and 3,363 of 3,779 hits at ±100 ms. Correctly separated intervals numbered 2,525, 2,539 and 2,516 of 3,177. Any benefit was small on this distribution too.

### Did the model learn 3D motion?

The training-only probe was evaluated after real fine-tuning on 244,705 held-out synthetic flight frames. At weight 0.10 it estimated longitudinal velocity sign correctly on 94.93% overall and 83.59% of the 48,113 frames without a detection. Mean absolute height error was 0.33 m overall and 0.37 m in gaps. Longitudinal position error remained 2.15 m overall and 2.60 m in gaps. These are simulator results. The real reviews supply no airborne 3D targets.

A useful next experiment would test whether the predicted **change** in longitudinal direction across a candidate helps distinguish real hits from false positives. The present experiment only used state supervision during training. It did not feed predictions into the decoder or into WASB.

## Reproduction

Run `bash benchmarks/trajectory/rally-tagger/flight_trial.sh ../new-aux-run 1` from the sc4 experiment checkout with its archived sibling directories and a fresh run path. The script runs arms sequentially. The reported experiment ran them concurrently on separate GPUs. The sc4 run artifacts are in `../auxrun`. [Aggregate results and asset hashes](flight-aux-results.json) include the independent control, per-clip counts in reference / calls / matched order, and masked shot and event metrics. The original inference binary and Stage2 weights were checked against the pre-review hashes. Verification passed 70 Rust tests and 56 rally Python tests.

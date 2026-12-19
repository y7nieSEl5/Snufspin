# Prior work on recovering missed tennis contacts

This note covers the [WASB rescan](reacquire.md) and the [closed detector comparison](detector-replay.md). We searched published papers, preprints, code repositories and public model listings. This is an engineering comparison. The search did not establish priority for the combination.

## Which parts have precedents?

| Question | Closest evidence | Implication for this project |
| --- | --- | --- |
| Can the outgoing track locate a hit hidden in a detection gap? | [TennisSense, §4.2–4.4](https://doras.dcu.ie/2981/1/dsp_2009_tennis_system.pdf) starts tracks from unassigned detections, then estimates return timing by intersecting the end of the incoming track with the start of the outgoing track. It uses an overhead view. | This principle dates to 2009. The overhead camera's horizontal court direction becomes mostly depth in our end view. Our two independent time directions and outgoing line check serve a related purpose with different geometry. |
| Can the ball, court and pose jointly locate tennis contacts? | [SynthNet, §3.2](https://stellagrasshof.com/assets/pdf/2024_ertner_mmisport.pdf) uses HBNet with 21-frame input and a nine-frame decision window before reconstructing 3D shots. [MonoTrack, §4.4](https://openaccess.thecvf.com/content/CVPR2022W/CVSports/papers/Liu_MonoTrack_Shuttle_Trajectory_Reconstruction_From_Monocular_Badminton_Video_CVPRW_2022_paper.pdf) uses related inputs and a constrained near/far decoder in badminton singles. | The learned fusion idea is established. A window classification score cannot be read as one-to-one hit recall. Hard alternation constraints require care around volleys, failed serves, gaps and doubles. |
| Can wrist and flight evidence separate hits and bounces? | [RallyArb, §§5–6](https://arxiv.org/pdf/2610.38042) combines measured trajectory changes, wrist speed and normalized wrist proximity, then decodes sequences. The [public release](https://github.com/David-dsv/tennis-bounce-hit-benchmark) contains replay fixtures. | Its main evaluation uses about 150 ms and excludes serve, toss, far-tagged, dead, offscreen and replay events. Our [earlier transfer check](unseen-validation.md) used different labels and a 100 ms window. The fixtures omit raw imagery needed for the detector replay. |
| Can the model ignore unreliable body information? | [RacketVision, Table 6](https://ojs.aaai.org/index.php/AAAI/article/download/37362/41324) compares ball-only forecasting against concatenating racket keypoints and using cross-attention. [Multi-entity graph distillation](https://arxiv.org/pdf/2511.14186) links wrists to the ball and transfers features to an RGB student. | For short tennis forecasts with an LSTM, mean displacement error was 23.8 pixels for ball only, 29.3 with concatenation and 22.8 with cross-attention. This motivates selective use of racket evidence. It does not establish a hit detection improvement. |
| Can sound resolve ambiguous motion? | [Huang et al., Table 4](https://www.isca-archive.org/avsp_2011/huang11_avsp.pdf) combine visual trajectory events with sound and inter-hit timing. [Automatic annotation of tennis games](https://doi.org/10.1016/j.imavis.2014.08.004) uses simulated sequences for event classification and includes a null label. | Sound improved F1 on four clips, with mixed recall effects. Use it as an optional source of candidate times, evaluate adjacent-court sound and compensate for propagation and recording offset. |

## Check before changing the flight rule

With the V5b scores, two trained ensembles, pose inputs and previous calls frozen, we reproduced the saved additions for all 18 clips. We removed only the absolute horizontal slope minimum of 2 in [departure](reacquire_select.py) in memory. Both the motion and ball passes kept their fit, extent, timing and duplicate checks. We merged them in the original order and used the same 100 ms matcher and exclusions.

| Set | Original matches / extras | Without lateral minimum |
| --- | ---: | ---: |
| C, 64 marks | 47 / 6 | 47 / 7 |
| U and B, 90 marks | 86 / 3 | 86 / 7 |
| Total, 154 marks | 133 / 9 | 133 / 14 |

Additional unmatched calls occurred on C1 at 5.932 s, B4 at 27.767 s, B8 at 2.336 s, U4 at 8.308 s and U5 at 3.470 s. This isolates the incremental effect of that condition on these recordings. Shot direction is unlabelled, so the experiment cannot estimate recall on straight shots.

Separately, among the 17 missed C marks, only C4 at 6.301 s had a peak within 100 ms from either new neural rescan after thresholding at 0.65, local maximum suppression and rejection within 450 ms of frozen calls. This diagnostic runs each learned proposal generator directly against the frozen calls before adding any fixed proposals. It does not cover all proposal sources or establish why a peak was absent.

## Detector comparison closed

[RacketVision, Table 3](https://arxiv.org/pdf/2511.17045) motivated the trial. Its broadcast detection metrics did not predict transfer to our recreational hit task. The [paired replay](detector-replay.md) ruled out replacing WASB or pooling detections. A separate pass only helped C2. We dropped all three options and retained the archived results. The forecasting study above concerns a separate task.

## What the WASB rescan kept

We rechecked all 64 adjusted C marks using only WASB inputs from the [18-clip replay](detector-replay.md). At ±100 ms, use the final WASB calls to split the marks into matches and misses. A path brackets a mark when it has at least one sample strictly before and one strictly after it within that window. A sample exactly on the mark cannot stand in for either side.

| Adjusted C marks | Count | Any primary sample | Primary brackets | Ball rescan brackets | One short track covers all rescan samples | Multiple tracks needed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched | 47 | 36 | 15 | 46 | 12 | 34 |
| Missed | 17 | 6 | 4 | 16 | 4 | 12 |

The last two columns partition the bracketed rescan windows. To reproduce them, use the saved `wasb-base` and `wasb-ball` rows from [the replay](detector_replay.py). Combine full-frame blobs, weak peaks and crop blobs in that order. Rebuild both directions with [reacquire.paths](reacquire.py). For each selected sample, collect all (direction, path index) pairs containing the exact frame and pixel. Intersect those sets across every selected sample in the window. A nonempty intersection means one generated path could explain all selections. The regenerated ball-only view matched every cached sample on C1–C4.

Multiple tracks were needed in 34/46 bracketed matches and 12/16 bracketed misses. A real racket strike can break a constant-velocity track. A switch to a loose ball can do the same. Rejecting every split would discard evidence around many successful hits. Nor can these counts tell us which ball was selected. Eleven of the 17 misses lacked a primary sample. Only C4 at 24.403 s lacked a sample on the independent ball path. The visible reversal in the [video check](detector-replay.md#what-the-tracks-show) was recovered by the discarded detector.

## Studies relevant to the remaining errors

| Evidence | What it suggests here |
| --- | --- |
| [Yan, Christmas and Kittler, 2008](https://doi.org/10.1109/TPAMI.2007.70834) connect short tennis tracks in a directed graph using compatibility costs and shortest paths. | [Our linker](court_paths.py) already generates short tracks. [Our rescan](reacquire.py) chooses a winner separately per frame. Retain alternatives until the two sides of a possible contact can be evaluated together. |
| [Almajai et al., §2.1](https://homes.esat.kuleuven.be/~konijn/DIRAC/CVSSP_DIRAC-ECML-PKKD-final.pdf) classify changes in tennis ball motion using local velocity and acceleration, include a null event and search long gaps again. | Give an apparent reversal an explicit no-contact alternative. Test interrupted tosses, bounces and switches between balls. A long pause can also be downtime. |
| [Automated Event Detection Based on Ball Trajectory Analysis for Tennis Match, 2024](https://doi.org/10.1109/ISCTech63666.2024.10845251) uses displacement, flight direction and trajectory context. The abstract reports 91.65% macro F1 on GridTrackNet-A, including amateur footage. | Our [phase model](phase_model.py) already uses speed and absolute horizontal velocity. Test whether retaining the relative direction of the two flights helps. The paper's macro F1 cannot be compared directly with our one-to-one hit recall. |
| [Maksai, Wang and Fua, CVPR 2016](https://arxiv.org/pdf/1511.06181) jointly model ball states, motion and player interactions in soccer, volleyball and basketball. | Allow different motion constraints at contact and in flight. Player proximity can support a transition when pose is reliable. Their multi-camera results do not validate monocular tennis. |
| [BlurBall, Gossard et al.](https://arxiv.org/pdf/2509.18387) adapt WASB to estimate the center, orientation and length of a table-tennis ball streak. | For missing observations like C4, first check whether raw frames contain a consistent streak. An axis alone cannot determine travel direction. Their model needs blur supervision and has no demonstrated gain here. |
| [Detection of Tennis Events from Acoustic Data, §§3 and 6](https://shiqiang.wang/papers/AB_MMSports2019.pdf) classifies one-second sounds and uses neighboring outputs for point boundaries. | Audio might corroborate a visual proposal. A sound-classification score does not measure ±100 ms localization. Check camera offset, propagation delay and other courts first. [C1 audio needed resampling](independent-c.md#input-checks). |

## Experiment design and follow-up

The [three WASB trials](joint-trials.md) tested short-track association, learned changes of direction and an interaction model with optional wrists on the existing reviews. The control remains unchanged. The synthetic candidate-identity audit and independent transfer test below remain open.

1. **Measure what is recoverable.** Freeze full-frame WASB, weak peaks, the existing far crop and frame clocks. On synthetic rallies with known ball identity, count windows with a usable incoming and outgoing pair among all candidates, then among retained tracks and finally among selected tracks. Use [CalTennis stereo](stereo-audit.md) as an additional check where it has support. Leave gaps without reliable stereo evidence unclassified. Follow one-sided serves separately.
2. **Isolate the effect of association.** Compare the current per-frame choice with scoring pairs of short tracks across a candidate time. Keep the same contact proposal times and selector first. Then separately test new proposals from changes in flight direction with hit, bounce and no-contact alternatives. The [earlier dynamic program](weak-paths.md) selected one path before tagging and [V5e](frame-v5.md) decoded activity from existing event scores. Neither comparison measures the effect of choosing a path pair jointly with the event.
3. **Protect precision.** Compare ball-only with optional player motion, including missing pose. Keep the original calls and reconstruction track intact. Report gained and lost matches, extras and 50 ms timing by recording against the 133/154, nine-extra control. Hold out recordings by source. Use the reviewed clips for development and prefill any new review with the strongest frozen selector. A gain confined to one recording is insufficient for adoption.

# Prior work on recovering missed tennis contacts

Scope is the [offline rescan](reacquire.md) at `ea2d90a`. We searched published papers, preprints, code repositories and public model listings. This is an engineering comparison. The search did not establish priority for the combination.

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

## Next comparison

First compare available detections. [RacketVision, Table 3](https://arxiv.org/pdf/2511.17045) reports tennis ball precision / recall of 0.945 / 0.880 for four-frame multi-sport TrackNetV3 with a median background and 0.937 / 0.803 for its WASB baseline. These are professional broadcast clips with sparse labels, different input settings and no head-to-head measurement against our WASB configuration. The authors supply [inference code](https://github.com/OrcustD/RacketVision), a [four-frame configuration](https://github.com/OrcustD/RacketVision/blob/main/source/BallTrack/configs/tracknetv3_base.py) and a [listed checkpoint](https://huggingface.co/linfeng302/RacketVision-Models/tree/main/checkpoints). We have not verified its numerical equivalence to the table. [TrackNetV4](https://tracknetv4.github.io/) also describes night games and multiple courts, with a request form and research-only terms.

Freeze the labels, frame clocks and hit selector. Compare WASB, the new detector alone, and a second candidate stream from the new detector. Keep the original reconstruction track. Count new and lost hits, extras, timing within 50 ms and correctly separated consecutive shots where live spans exist. Audit candidate identity near missed contacts before attributing a change to association. Report C4 and the other clips separately. All four C review copies have audio for an optional follow-up. A genuinely new test still requires unseen recordings.

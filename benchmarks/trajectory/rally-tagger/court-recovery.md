# Recovering far contacts with multiple candidate paths

This is an opt-in, offline replay for calibrated end views. Keep the [original results](unseen-validation.md#completed-review-and-failure-analysis) as the transfer test. We diagnosed and tuned this experiment after review, including the thresholds for adding a contact. The U batch is now development footage. Its 33 hit times came from assisted review, without rally boundaries or ball-center labels. Center accuracy, service type and side have no independent annotation here.

## Paired results

The [per-clip report](court-results.json) uses one-to-one matching within 100 ms. Cells show **matched / extra**. Earlier controls pool the 452 marks on P2, P3, V5 and T1–T3. V4 is an elevated mini-tennis stress check only. The new serve weights use synthetic inputs only. Some earlier models used control recordings in development.

| Selection | U1–U7, 33 marks | Earlier controls, 452 marks |
| --- | ---: | ---: |
| Frozen sequence | 20 / 8 | 414 / 21 |
| Existing geometric toss correction | 22 / 2 | 414 / 21 |
| Add full-frame multi-ball recovery, no new serves | 25 / 2 | 415 / 21 |
| Also permit new serves by geometry alone | 28 / 2 | 415 / 25 |
| Require the learned serve phase as well | 28 / 2 | 415 / 21 |
| Add zoom with the return filter and no player weighting | 29 / 2 | 415 / 21 |
| Add player-weighted zoom without the return filter | 30 / 2 | 415 / 24 |
| Add player-weighted zoom with the return filter | 30 / 2 | 415 / 21 |

The original full-frame hypothesis stays available when adding a zoomed view. Process it first. After seeing three extra calls on V5, T1 and T3 from the crop, we required at least 0.30 far-arm support for the secondary view's event-plus-phase return route. Full-frame calls still work without pose. This change was selected on the controls. The final extra count therefore needs independent verification. Keep the experiment off by default. The multi-ball and learned serve combination gives most of the gain without another WASB pass.

The three additional serve matches are U2 at 15.432 and 21.755 s and U5 at 5.105 s. Geometry alone also finds them. The learned gate's observed benefit is rejecting four unsupported additions on earlier footage. For the original six toss errors, peak contact scores exceeded 0.91 on all four completed serves. Peak abort scores were 0.997 and 0.894 on the two abandoned tosses.

The other additions are U3's far return, the U4 high volley, U6's return and two U7 far hits. Near U4 11.545 s, the event peak was 133 ms late. Fitting the turn on the player-weighted path located it 17 ms late. On U7 at 3.687 s, the WASB path disappeared at contact and a wrist restart supplied the departing path. The far crop recovered the U7 return at 15.065 s. The provisional side split goes from 7/17 to 15/17 on the far side and from 13/16 to 15/16 on the near side.

Three misses remain. U6 at 26.076 s is a quick near volley after a recovered return. U7 starts with an annotated strike on frame zero and has another far hit at 7.241 s with very sparse evidence. Retain all three in the denominator. The two extra calls remain at U4 12.529 s and U7 13.931 s. At 50 ms, 29/33 match, including 20 times retained from prefill. The recovered U6 return is 67 ms early.

On the earlier controls the only added call is T3 at 2.920 s. The number of consecutive reviewed contacts correctly separated in live intervals rises from 330 to 332 of 392. Matches at 50 ms stay at 361. V4 stays at 20/63 with four extras. The seven new recordings have no live spans to evaluate separation.

## Method

1. Start from the sequence selector with the existing geometric toss check. Keep these calls. Never feed a replacement path to 3D fitting or rewrite the detector cache.
2. [Link concurrent balls](court_paths.py) from standard WASB detections and weak peaks at or above 0.10. Deduplicate nearby proposals and associate each point at most once by predicted position and recent velocity, allowing gaps up to 115 ms. Use sustained movement, detection strength and horizontal distance from the projected far baseline center to rank the candidates per frame. This can still switch paths. Treat it as an independent hypothesis.
3. [Rerun WASB](far_wasb.py) on the projected distant court, extending the crop upward for tosses. Map detections back to native pixels before lens correction. The crop alone is the zoom control. In the player-conditioned variant, proximity to a visible far torso in player-height units increases a path's score. Missing pose contributes zero. The crop tool temporarily substitutes the cropped frame decoder in one process and should run separately from other WASB jobs.
4. Score each alternate path with the same V5b event network and frozen phase and motion models. [Add a contact](court_contacts.py) only with supporting evidence. After a recent hit, check agreement between event and phase, a swing, or an outgoing wrist restart near the end of the incoming track. For a fast wrist close to a bending path, fit two velocities with a shared change point after subtracting approximate gravity in the far baseline plane. This local fit is only for timing. The scale is approximate and camera dependent. Suppress candidates within 450 ms of an accepted call, including stronger additions from another view. Added calls never initiate another recovery in this pass.
5. In isolation, require a narrow descending arc and a later departure from the toss column. The [serve network](service_phase.py) scores 11 possible release times before the event peak. Require simultaneous evidence of a toss and contact within 95 ms of the proposed strike. Candidate scores are uncalibrated. The detector can miss a down-the-line launch and the model can confuse a lob with a toss.

## Phase training

The six temporal convolution blocks use relative ball position, velocity and a visibility mask at 30 Hz. The output classes are other, preparation, toss, contact and aborted. Preparation here is the synthetic pre-release interval. There is no player-action supervision for that class. The generator draws 134,400 windows with different apparent sizes, toss heights, strikes in both depth directions, missing spans, detector switches and clutter. The negatives include lobs, bounces and nearly stationary objects. The first generator ended an abandoned toss near release height. The revised version also lets the ball fall and bounce.

The serve head only gates new isolated contacts. The earlier geometric pass still suppresses toss calls and handles the two abandoned tosses. The results include model scores on the six original interventions for diagnosis. These cases helped shape the simulator. They cannot establish accuracy on independent service games.

## Replay

Use the run, September review, and v2 cache directories from [the previous replay](unseen-validation.md#exploratory-serve-correction). The parent of the cache contains the original lens.json. Place the earlier raw candidates.json and peaks.json under work/raw/ID. Each zoom file needs the actual video and a pose report with distant_crop and video_sha256. The GPU command reads the existing WASB checkout and weights from the upstream directory. Create a fresh work directory with a zoom subdirectory.

~~~bash
# Once per video
python3 "$b/far_wasb.py" "$video" "$dense" "$upstream" "$work/zoom/$id.json"

# Optional retraining. Inference uses the bundled service-phase.npz.
python3 "$b/service_phase.py" "$work/service-phase.npz"

for mode in multi zoom far
do
  python3 "$b/court_replay.py" "$run" "$september" "$cache" "$work" "$mode"
  "$bin" --gpu 0 infer-rallies "$v5b" "$work/$mode.jsonl" "$work/$mode" --thresholds 0.55,0.55,0.4
  cp "$work/$mode/frames.jsonl" "$work/$mode-frames.jsonl"
done
python3 "$b/court_replay.py" "$run" "$september" "$cache" "$work" score
~~~

For an individual clip, start with the [phase selector](phase-contact.md#replay) and the optional --serve-toss correction. Supply --lens with the original distortion profile to both path commands when native detections need rectification. The demonstrated ranking thresholds use 1920-pixel-wide video. Keep the original id for both alternatives.

~~~bash
python3 "$b/court_paths.py" "$track" "$ordinary" "$weak" multi.jsonl
python3 "$b/court_paths.py" "$track" "$ordinary" "$weak" far.jsonl --zoom "$zoom" --players "$dense"
for mode in multi far
do
  "$bin" --gpu 0 infer-rallies "$v5b" "$mode.jsonl" "$mode" --thresholds 0.55,0.55,0.4
done
python3 "$b/court_contacts.py" "$track" "$selected" trial.json --players "$dense" \
  --view multi.jsonl multi/frames.jsonl --view far.jsonl far/frames.jsonl \
  --restart "$restart" "$restart_events"
~~~

Both --restart and --players are optional. A ball-only run can omit the far view. All combined results used the existing motion and restart evidence for selection. The zoom comparison isolates player weighting during path ranking only.

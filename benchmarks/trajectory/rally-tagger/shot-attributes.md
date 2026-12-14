# Optional pose and shot attributes

This offline experiment attaches three independent attributes to each supplied contact. For example, a backhand volley can have outgoing backspin. Missing attributes are null. The classifier preserves the input hit times and order. It does not change production inference or the downtime policy.

For the later [learned stroke and playing-hand model](learned-strokes.md), use the optional `--stroke-model` argument. The following sections document the earlier rule-based comparisons.

## What worked on September T1–T3

The [assisted review](september.md) contains 304 hit marks and **no stroke, handedness, bounce or spin labels**. These are exploratory results after review. The replay uses the existing 10 Hz arm boost for hit selection and 30 Hz pose with a distant crop for classification. [Aggregate counts and stability checks](stroke-results.json) show coverage. A correct hit timestamp does not verify any attribute.

| Calls | Forehand | Backhand | Unclassified |
|---|---:|---:|---:|
| Matched within 100 ms | 138 | 54 | 45 |
| Unmatched | 10 | 0 | 19 |
| All 266 | 148 | 54 | 64 |

We inferred right-handed play for all six clip-local player slots. These may include the same person across clips. Of the 266 calls, 226 had a proposed hitter. The dense run returned 202 stroke labels compared with 120 using the original 10 Hz tracks. The same player and stroke appeared in all 114 cases where both gave a label. The two runs also differ in detector resolution. Shifting all queries 50 ms earlier or later and re-estimating the playing hands produced 168 and 183 labels respectively. All 159 and 169 overlapping decisions agreed. This checks stability only. Systematic errors such as a wrong playing hand can persist across every run.

On the 266 outgoing windows, 49 fits supported a spin class. They produced 29 topspin, 16 flat and four backspin estimates. Incoming intervals produced 116 after-bounce calls, no confirmed volleys and 150 unknowns. Misplaced or missing contact boundaries can invalidate either adjacent interval.

## Hit selection

[Motion comparison](motion-results.json) uses the existing three development suites. Fit the context classifier on the other two suites for each development run, then on all nine development clips for September. Five historical clips lack pose and retain ball-only results. Peaks and one-to-one matching at 100 ms are unchanged. The adjacent count requires both successive marks in one merged live interval to match consecutive predictions. The marks include five close pairs and many unchanged prefilled frames. Interpret the zero median timing error accordingly.

| Support | Development F1 | September matched / calls | September F1 | Adjacent / 274 |
|---|---:|---:|---:|---:|
| Ball only | 79.61% | 229 / 250 | 82.67% | 156 |
| 10 Hz arm motion | 79.80% | 237 / 266 | 83.16% | 166 |
| 30 Hz wrist and ball | 80.26% | 235 / 267 | 82.31% | 161 |
| Require both boosts for additions | 79.80% | 231 / 256 | 82.50% | 159 |

Dense support adds at most 0.25 to existing peak scores. It increased overlaps with labeled development bounces from four to five. Keep it experimental. The simpler arm boost retained more consecutive September contacts. No method shown here moves a hit to a new frame.

## How the attributes work

* **Stroke** uses the ball and visible wrists relative to torso position and body height. For each player, align ball observations within 120 ms to pose within 75 ms of each observation. Compare candidates using proximity and wrist speed. Reject weak or competing player assignments. Convert image offsets to the player's court side using camera position and the end they occupy. Require the observed wrist and ball to agree about lateral contact and abstain near center or high overhead. A two-handed contact can still be classified.
* **Racket hand** is inferred per tracked slot across the clip. Only clearly separated wrists with repeated proximity and motion evidence vote. Require at least four votes for the winner and 80% agreement. A known playing hand can override this estimate using a JSON map such as `{"near-1":"left"}`. Track IDs refer to court slots. The near camera player can occupy the far court slot. The method assumes an upright end-court view, players facing roughly toward the net and stable slot identity. Side changes, crossed arms, unusual grips and switches of identity can invalidate these assumptions.
* **Spin** comes from the outgoing Stage 2 two-arc ODE fit with at least six samples, reprojection RMS at most eight pixels and a supported spin class. The existing slice class denotes backspin here. It provides a slice candidate without establishing the racket technique. See [stereo sensitivity](stereo-check.md) for calibration limitations.
* **Reception** uses the preceding flight. The [synthetic logistic model](volley-model.json) scores event probabilities, angular motion and elapsed time between contacts. Intervals with large observation gaps abstain from that score. An accepted fitted bounce or low volley score supports an after-bounce return unless evidence conflicts. A volley requires a score of at least 0.8 and an airborne one-arc fit crossing the net plane with heights above 20 cm, observation gaps at most 130 ms, and both ends supported within 150 ms. Opposing players alone allowed a visible bounce at about 222.98 s to be called a volley at 223.27 s in T3. The stricter rule abstains. Same-side returns, pauses over 2.5 s and intervals under 280 ms are excluded. A short pause between points can still be mistaken for a return.

## Simulated volley audit

Train on 12,203 eligible intervals from 1,800 activity sessions. The separate 180-session check uses **known consecutive contact times within a point**. Of 2,049 intervals, 284 have no intervening bounce. Only 1,070 intervals, including 176 volleys, have enough observations for the score. Of 149 candidates above threshold, 148 are true volleys. Requiring the fitted airborne crossing leaves 32 true and zero false calls, only 11.3% recall across all 284. This conservative rule misses many real opportunities even under simulation. A poor fit or incomplete crossing can eliminate a good candidate. The real clip results cannot determine volley accuracy. Evaluate any relaxation on independently verified airborne returns.

## Reproduction

Run from the repository root with the [September inputs](september.md) and existing Stage 2 checkpoint. Use new output paths. The dense pose extraction uses the original calibrated clip directory on the GPU host. Set `source`, `pose_weights`, `physics`, `review` and `out` to the corresponding input directories, weights and new output directory. The per-clip classifier also works without pose or physics. The frames and volley weights must be supplied together.

~~~bash
b=benchmarks/trajectory/rally-tagger
export PYTHONPATH="$PWD"
mkdir -p "$out"
for k in t1 t2 t3; do
  t="$review/tracks/$k"
  python3 "$b/activity_pose.py" "$source" "$pose_weights" "$out/$k-pose.jsonl" \
    --keys "$k" --include-players --zoom --hz 30 --image-size 1536
  python3 "$b/contact_sequence.py" "$t/contact-input.jsonl" "$t/pred/frames.jsonl" \
    "$review/context/context-model.json" "$out/$k-hits.jsonl" --players "$review/tracks/$k-players.jsonl"
  python3 "$b/shot_flights.py" "$t/gap-only.jsonl" "$out/$k-hits.jsonl" "$out/$k-windows.jsonl"
  target/release/snufspin-shot --gpu 1 infer-real-physics "$physics" \
    "$out/$k-windows.jsonl" "$out/$k-fits.jsonl" --adaptive-bounce-gaps
  python3 "$b/shot_attributes.py" "$t/gap-only.jsonl" "$out/$k-hits.jsonl" "$out/$k.jsonl" \
    --players "$out/$k-pose.jsonl" --frames "$t/pred/frames.jsonl" \
    --volley "$b/volley-model.json" --fits "$out/$k-fits.jsonl"
done
python3 "$b/shot_replay.py" "$review" "$out"
~~~

The replay uses local MP4s in `$review/test`. It reads assisted marks only to show hit matches. The pose comparison uses a directory containing the three dense reports and dense development reports for P2, P3, V4 and V5, one row per clip. To compare hit support directly use `--racket-players` in place of the 10 Hz `--players` option on the contact command. Regenerate all physics windows after changing hits.

~~~bash
python3 "$b/motion_eval.py" "$review" "$review/attributes/dense"
python3 "$b/stroke_check.py" "$review" "$out"
python3 "$b/volley.py" "$activity" "$out/new-volley.json"
python3 "$b/volley_check.py" "$activity" "$out/new-volley.json" --prepare "$out/sim.jsonl"
target/release/snufspin-shot --gpu 1 infer-real-physics "$physics" \
  "$out/sim.jsonl" "$out/sim-fits.jsonl" --adaptive-bounce-gaps
python3 "$b/volley_check.py" "$activity" "$out/new-volley.json" --fits "$out/sim-fits.jsonl"
~~~

Use the [activity simulation](activity.md) train, dev and check splits with their corresponding ball inputs and event score files. The pose, video and per-contact outputs stay private.

## Follow-up after replay feedback

The first version sometimes followed the free hand, or attributed the ball to a stationary player hiding the other hitter. Timestamp stability alone missed these failures. This follow-up used the same footage to develop the rules and inspect their effects. It cannot establish generalization. The user reports that the clips contain no meaningful volley examples. Exclude them from volley recall evaluation.

At T2 134.735 s the near player's playing wrist sweeps across her body on a forehand. The first version selected backhand using the opposite wrist near the projected ball. At T2 61.645 and 220.971 s the near player is waiting while the far player swings. The new pass withholds the ambiguous attribution in both cases. It does not automatically transfer the label to the other player.

* With `--swing-path`, compare median torso-relative playing wrist positions from 190–40 ms before the prediction to 120–310 ms after it. Mirror both camera side and playing hand. A clear starting side and lateral swing can fill in missing strokes. Overriding the old call requires a sweep over 24% and a rise over 14% of body height. Little movement at contact or a high preparation that is still descending can cause abstention. This can also suppress short strokes and slices. The hand profile and hit calls remain fixed during revision.
* Retry Stage 2 after splitting the ball observations at jumps or gaps and reconnecting fragments with compatible endpoint velocities. The retry uses a subset of the original detections. It may select a distractor, particularly when the main ball disappears. Require a supported two-arc result with RMS at most four pixels for a new estimate. Low reprojection error alone cannot verify spin.
* Store tentative topspin separately in `spin_hint` when there is no supported fitted class, the playing wrist rises at least 16% of body height and the original trajectory network's transverse spin exceeds 300 rpm. If a paired backhand hides the playing wrist at the finish, the supporting wrist can supply the rise. Require at least ten detections spanning 350 ms with the first within 200 ms of contact. Keep the fitted class null on conflicting fits or a backspin estimate contradicted by both rising motion and positive network evidence. A rising wrist alone cannot measure spin. The network and fit share input evidence.

[Revised counts](swing-results.json) cover the same 266 calls with unchanged hit times. Of 237 matched hits, the first version assigned 192 strokes and the revision assigned 202. It filled 13, withheld three and switched one backhand to forehand. Another seven labels were attached to unmatched calls. Of the decisions made both before and after a 50 ms shift in either direction, 162/162 earlier and 192/192 later retained the same stroke and player. We checked these shifts during development.

Of 217 previously unknown spins, 186 lacked a two-arc solution, nine had an abstaining two-arc model and 22 failed the additional reprojection check despite a class. Of 198 attempted retries, 29 supplied new estimates. Two prior backspin calls were withheld. The final 76 fitted classes comprise 44 topspin, 30 flat and two backspin. There were another 44 tentative topspin calls and 146 without either. For just the 237 matched hits the corresponding counts were 71 fitted, 43 tentative and 123 unresolved. These are coverage counts. No independent spin or stroke labels were available.

To reproduce, use the original windows and fit outputs above. Use a fresh destination. For each clip run the following before exporting the updated replay. The two physics files may also each contain a batch of clips with distinct window IDs.

~~~bash
python3 "$b/flight_retry.py" "$out/$k-windows.jsonl" "$v2/$k-retry.jsonl"
target/release/snufspin-shot --gpu 1 infer-real-physics "$physics" \
  "$v2/$k-retry.jsonl" "$v2/$k-retry-fits.jsonl" --adaptive-bounce-gaps
python3 "$b/shot_attributes.py" "$t/gap-only.jsonl" "$out/$k-hits.jsonl" "$v2/$k.jsonl" \
  --players "$out/$k-pose.jsonl" --frames "$t/pred/frames.jsonl" --swing-path \
  --volley "$b/volley-model.json" --fits "$out/$k-fits.jsonl" --retry-fits "$v2/$k-retry-fits.jsonl"
~~~

Run `shot_replay.py` and `stroke_check.py` with the new destination. The stroke-change filter compares the two pose methods. The video opens on the first switched stroke. Neither hit marks nor source video are modified.

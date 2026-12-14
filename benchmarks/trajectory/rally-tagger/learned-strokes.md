# Learning stroke side and playing hand

The optional temporal model reads tracked people and observed ball positions around each existing contact. It leaves every hit time intact. It can infer the racket hand without a player profile. A clip-local track slot must stay attached to one person. It cannot identify a returning player after a slot swap or determine everyday hand preference.

## Supervision

I made [provisional labels](swing-review.json) by inspecting four-frame sequences around contact in seven clips, then checking selected ambiguous examples more closely. Each entry gives time in seconds, the tracked player's court slot and f or b for forehand or backhand. In the four earlier clips I used wrist movement to prioritize which person to inspect. In September I used the original player assignment to choose crops. These choices favor visible and relatively clear strokes. The labels come from my reading of the video. The user's assisted review supplies hit marks only. The old rules supply no stroke or handedness targets.

I grouped clips by recording date. Each of the three evaluation models was trained on the other two dates. The September replay model trained on 136 examples from P2, P3, V4 and V5. No September labels, poses or negative examples entered that fit. A separate checkpoint uses all 344 examples for experimenting with new footage. All data are reused for development and model selection, including reviewing failure cases. We cannot verify that different dates have different athletes.

[Additional difficult examples](stroke-challenge.json) are 31 disjoint September calls I could interpret after looking at both players. They were chosen after examining model outputs. They enter no model fit, including the all-dates fit. Neither set is a blind accuracy benchmark.

## Model

* A 12,051-parameter temporal convolutional network sees 21 positions at 30 Hz centered on a contact. For each tracked person the inputs are shoulders, elbows, wrists, hips and ball with presence masks. Coordinates are relative to the torso and scaled by player height. Camera end determines the player's lateral axis. No anatomical joint is borrowed from another player.
* The network scores the hitter, racket hand and forehand versus backhand. It processes the observed and mirrored sequences together. Reflection exchanges the anatomical sides and reverses the lateral coordinate. It preserves the hitter score, negates the hand logit and exchanges the two hand-conditioned stroke predictions.
* A separate ridge logistic model uses 60 differences between arms, including elbow and wrist displacement statistics, velocity magnitudes, visibility and distances to the ball. Train on both signs of these features with opposite hand targets. The hand score averages this model's output with the temporal hand score after dividing the network logit by four. Average the resulting scores across the player's selected swings. Require at least three and a mean at least 0.055 away from 0.5. Scores are uncalibrated. An explicit hand override remains possible.
* Compete between players and a no-hitter outcome. Repeat with the ball masked to check whether player motion alone supports the attribution. Require a score of 0.65 in both passes. The forehand or backhand score must reach 0.70 using the predicted playing hand. Uncertain calls remain empty. No rule-based stroke fallback is applied. The prior wrist-lift measurement is still used separately for tentative spin hints.
* Training uses the other players as negatives and additional windows offset by 450 ms away from known hits. Perturb timing by up to two sampled frames, add coordinate noise, drop individual observations and sometimes hide the entire ball track. Use CPU PyTorch, seed 731, 32 epochs, AdamW and batch size 64.

## Results

[Date-held-out predictions](stroke-folds.json) count agreement only when both player and stroke match. Hand pooling here uses the selected contact windows on each clip.

| Recording group | Examples | Previous rules agreed | Model agreed | Model disagreed | Model abstained |
|---|---:|---:|---:|---:|---:|
| P2 and P3 | 52 | 35 | 45 | 1 | 6 |
| V4 and V5 | 84 | 43 | 57 | 0 | 27 |
| T1 through T3 | 208 | 205 | 202 | 0 | 6 |
| Total | 344 | 283 | 304 | 1 | 39 |

The rules abstained on the other 61 examples. The model agreed on 87 of 97 backhands and 217 of 247 forehands. The rules agreed on 74 and 209 respectively. The disagreement at P3 65.485 s is a possible model or visual label error. V4 still has significant abstentions. Most of the improvement comes from assigning labels to more shots.

All real playing hands in this provisional set appear right-handed. Across the 15 clip-specific slots the model inferred 14 right hands and abstained once. These slots include repeat appearances. An always-right predictor would also do well here. Mirroring every normalized September sequence reversed all six hand estimates and preserved every hitter and stroke decision across all 266 calls. This is a symmetry test only. The hand estimator still needs real left-handed footage, especially one-handed backhands and players who switch hands.

The [full September replay](stroke-replay-results.json) pools hand information across all predictions. On 31 additional difficult examples, the network agreed on 27 including several previously unclassified backhands, disagreed at T1 14.181 s and abstained on three. The rules agreed on four and abstained on the other 27. At T2 61.645 and 220.971 s the waiting near player obscures the far hitter. Both now remain unassigned. On the 237 predictions matching a reviewed hit, the model labeled 224 compared with 202 for the rules. On the 29 unmatched predictions it also labeled 11 compared with seven. A stroke label does not validate a hit. This model remains experimental.

## Reproduce

Install the existing player dependencies. Use the [shot replay inputs](shot-attributes.md) with the 30 Hz pose files for all seven clips in the private review directory under `attributes/dense`. The original hit files and physics fits are reusable. From the repository root, set `review`, `run`, `prior`, `out` and `calls` to the review folder, a new training directory, the previous swing-path replay, a new replay directory and the existing contact directory respectively.

~~~bash
b=benchmarks/trajectory/rally-tagger
export PYTHONPATH="$PWD"
python3 "$b/train_strokes.py" "$review" "$b/swing-review.json" "$run"
mkdir "$out"
for k in t1 t2 t3; do
  t="$review/tracks/$k"
  python3 "$b/shot_attributes.py" "$t/gap-only.jsonl" "$calls/$k-pose.jsonl" "$out/$k.jsonl" \
    --players "$review/attributes/dense/$k-pose.jsonl" --stroke-model "$b/stroke-september.npz" \
    --frames "$t/pred/frames.jsonl" --volley "$b/volley-model.json" \
    --fits "$review/attributes/pose-fits.jsonl" --retry-fits "$review/attributes/smooth-fits.jsonl"
done
python3 "$b/shot_replay.py" "$review" "$out" --baseline "$prior"
python3 "$b/stroke_replay_check.py" "$review" "$prior" "$out"
~~~

The replay uses the bundled September-excluded weights. The corresponding training output is `september.npz`. For a new clip use `--stroke-model "$b/stroke-all.npz"` and the matching pose report. The latter checkpoint has no independent score. Omit the frame, volley and fit arguments for stroke-only classification. The classifier never needs the review labels at inference. Use one camera behind either baseline.

## Blinded human audit of September

A reviewer labeled a uniform sample of 40 of the original 304 assisted hit marks with predictions hidden until completion. The September-excluded model, the rules and all hit times were fixed in advance. These three recordings have been used during development. Keep these answers for evaluation only. One T3 mark at 224.708 s was labeled no hit. The 39 other answers comprised 33 forehands and six backhands. Near and far describe the player's distance from the camera.

| Method | Correct player and stroke | Wrong player | Wrong stroke | No label on matched hit | Unmatched mark |
|---|---:|---:|---:|---:|---:|
| Temporal | 31 | 0 | 1 | 2 | 5 |
| Previous rules | 32 | 0 | 0 | 2 | 5 |

On the 31 shots both labeled, both were correct. At T1 14.181 s the model called a far backhand a forehand and the rules abstained. At T3 43.410 s the rules correctly called a far forehand and the model abstained. Both abstained at T2 221.205 s. The model was correct on 14 of 17 near shots and 17 of 22 far shots including misses. The two confirmed playing hands were both right-handed and correctly inferred in T1. The other four slots were marked unsure. All 34 matched valid shots also agreed with the provisional visual labels, including three from the challenge set. This sample cannot establish an advantage over the previous rules, performance on lefties or accuracy on unseen players.

The 100 ms one-to-one matching used the full clip before sampling. At T1 100 s the nearest call was 100.098 ms early. At T2 209.359 s a call already matched another mark 33 ms earlier. Both remain misses under the frozen protocol. At T2 29.563, 153.770 and 185.202 s the strongest candidates within tolerance scored 0.477, 0.330 and 0.380 after optional arm support, below the 0.5 selection threshold.

Across all three clips the selection replay reproduced all 266 calls. With the original 237 matches fixed, 34 of the 67 unmatched marks could pair with a rejected candidate. There were 455 rejected candidates overall. This measures potential coverage and does not establish that accepting those candidates would improve precision. The sample was drawn from hit marks and cannot estimate false positives across a video.

Run the scorer with the original September context model, tracks, 10 Hz player reports, two replay folders and private review export. It reconstructs the sample and checks every prediction against the frozen audit ID before counting answers.

~~~bash
python3 "$b/stroke_audit.py" "$review" "$prior" "$out" "$review/stroke-audit-40.json"
~~~

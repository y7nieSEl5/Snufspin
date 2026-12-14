# September test and assisted review

The detector and cut policies were fixed at `6c7f9eac2f1e198ed23b8a2d69474739221b3390` before opening T1–T3. These clips come from one date. The original split contains video proxies and clocks. We found no completed human reviews for them. The [development results](impact.md) use earlier clips only.

The frozen export for 37,224 frames has SHA-256 `03e702aec8e4102dc53dc4e34ad0c6508a5d8d4a6d8ea841823fd66cf446af2a`. All local proxy timestamps matched the input clocks exactly. The weak-peak pass reproduced all original WASB candidates. The draft includes 254 hit suggestions and 80 state marks. These counts describe review workload only. The results below use the completed review.

The [stroke and trajectory experiment](shot-attributes.md) uses these same contact marks to measure coverage and compare optional pose inputs.

## Frozen scores

All three clips were marked finished at revision 176. The immutable local snapshot used here has SHA-256 `76b824e982a30bb6bdef1c6ce65c8aa687bc486c36f0ee22d060bf625f91ddd1`. There were 304 hit marks with no uncertain or excluded intervals. [Aggregate scores](september-results.json) retain the review as submitted.

| Frozen method | Matched / calls | Precision | Recall | F1 at 100 ms | Downtime removed |
|---|---:|---:|---:|---:|---:|
| Original | 143 / 180 | 79.44% | 47.04% | 59.09% | 22.02 s (18.90%) |
| Motion first | 223 / 254 | 87.80% | 73.36% | 79.93% | 24.62 s (21.14%) |

Both policies preserved 504.55 seconds of reviewed play and 55 endpoint hits. There were 116.47 seconds of marked downtime. The proposed additional 2.60 s of cuts all came from T3. Neither policy removed anything on T1.

At 50 ms there were 118 and 222 matches. **222 of the 223 matches in the second row are unchanged prefilled frames.** This is a measure of agreement with an assisted review. It cannot establish frame-level timing accuracy. Five pairs of marks are within 100 ms of each other on T1 and T2. No marks were merged. Uncorrected duplicates would favor the prefilled model. Only hits and play boundaries were requested.

### Follow-up after scoring

[Contact context experiment](context-results.json) uses a regularized logistic regression on hit peaks down to 0.20. It reads hit, bounce and net evidence locally, neighboring event scores 0.20–0.65 and 0.75–2.15 seconds away, and calibrated angular velocity and observation support on both sides. Timing still comes from v5b. No new cut policies were tested. Each training peak receives a binary label for any eligible hit within 100 ms. Evaluation remains one-to-one.

For each of the three earlier suites, fit on the other two, including all standardization. On those nine clips the frozen system scored 77.17% pooled F1. The context model scored 79.61% and optional arm motion scored 79.80%. The pose run uses the ball-only fallback on historical clips. Only the new classifier was held out by suite. Earlier model selection, upstream training and parameter exploration reuse footage. In particular, the number of calls within 100 ms of annotated bounces on the four modern development clips rose from three to four. The new rule has not solved bounce confusion.

For the exploratory September replay, train on all nine earlier clips. No September examples enter the fit. The experiment was motivated by the September review, so these are post-review results. Threshold and suppression variants were compared. Keep the original 180 ms peak suppression for the experimental CLI. Additional 550 ms suppression alone dropped September F1 to 78.74% and risks suppressing close volleys.

| Method | T1 F1 | T2 F1 | T3 F1 | Matched / calls | Pooled F1 |
|---|---:|---:|---:|---:|---:|
| Frozen motion first | 79.07% | 79.51% | 80.70% | 223 / 254 | 79.93% |
| Ball context | 76.92% | 82.54% | 85.31% | 229 / 250 | 82.67% |
| Context with arm motion | 77.42% | 84.05% | 84.55% | 237 / 266 | 83.16% |

The ball-only variant gained 27 matches, lost 21 and reduced unmatched calls from 31 to 21. On T3 it reduced unmatched calls from 25 to 10 while losing two net matches. Optional 10 Hz pose can only add support for an existing peak. The fastest visible wrist or elbow relative to torso translation within 180 ms adds up to 0.25 to the selection score between 1.25 and 2.5 body heights per second. Eight additional matches cost eight additional false calls. The scores are selection heuristics. Keep the new models opt-in.

The later [optional timing pass](contact-timing.md) tests recovery of rejected peaks with a learned player motion model.

### Failure cases

Four missed T3 contacts each had two unmatched calls within one second. Both calls preceded the mark in each case. Ball context removed six of those eight calls. Neither experiment recovered any of the four at 100 ms. For example, at 106.590 s the far player is preparing during the bounce and at 107.207 s the ball is still rising or near its apex. The stroke occurs around 107.574 s. The first two peaks scored 0.62 and 0.61 for hit. The much better timed 107.591 s peak scored only 0.35. Deleting one peak cannot fix this example. A short-window timing model should explicitly compare the bounce, the intervening flight and the later swing. Use independent timing labels before claiming millisecond accuracy.

No hit has a human side label. The diagnostic assigns a tentative camera side only with at least two motion readings per player within 220 ms, a peak of at least 1.25 body heights per second and 1.5 times the other side's peak. Player slots follow the court axis, reversed for these cameras. On T3 the frozen variant matched 24/25 likely near and 19/21 likely far contacts, with 65 unassigned. T1 and T2 together yielded 25/47 likely near and 67/81 likely far contacts with 65 unassigned. Motion visibility is selective. These counts cannot establish per-side recall rates for the complete clips.

## What is scored

* Use one-to-one matching within 100 ms, with 50 ms as a secondary check. Compare archived WASB association and motion-first rev50 with the same v5b-real head, 0.55 cutoff and 180 ms suppression. Exclude times marked unsure and the 100 ms neighborhoods of approximate hits for both methods.
* Compare original joint guarded and padded proposals on the same review. Report removed live seconds, retained endpoints and the share of downtime removed in clips containing play. Keep the original Combined anchors inside the cut policies. Score the separate v5b calls for timing. No source video is edited.
* Draft the review from rev50 hits plus the 10 Hz activity ensemble on the original path. Average live probability over up to five neighbors on each side, threshold at 0.5 and include eight bins on each side of each hit. These are editable suggestions. The reviewer does not see the cut proposals. The human review is **model-assisted** and may favor rev50. Do not present it as a prediction-blind estimate. Bounces and net contacts are outside this review.

## Local correction

Use the launcher in the local `outputs/rally-september` directory or run the following from the experiment checkout with the private folder as the argument.

~~~bash
b=benchmarks/trajectory/rally-tagger
d="$HOME/Projects/snufspin/outputs/rally-september"
python3 "$b/annotate.py" --september "$d" --port 8786 --open
~~~

Watch each full clip to catch misses. Keep the start of the service motion or feed and the visible end of play. Include intentional returns after a second bounce. Retrieval, waiting and loose balls count as downtime. Press L for live, D for downtime or U for unsure until the next transition. Use H to add a hit. Filter to hits or states and use [ and ] to jump. Delete removes a selected mark. Step with the arrows and press Enter to move it. Use Approximate frame when the contact time is unclear. Choose **Finish clip** for each clip. Correct marks require no individual confirmation.

Edits autosave under `assisted/session.json`. Reopening preserves edits. The server binds to localhost. The session and exports record the prediction file digest and the review scope. An assisted session cannot be loaded as a blind draft. After confirmation of all three clips, this command exports the saved review and scores both frozen arms.

~~~bash
python3 "$b/september.py" score "$d"
~~~

## Reproduce on sc4

Start in the [activity environment](activity.md#reproduction-on-sc4). The following serial equivalent uses the previously prepared September videos and proxies. The actual run split tracking across three GPUs. Both passes must use the same video, camera and timestamps. All footage, tracks, weights and review drafts remain outside Git.

~~~bash
set -eu
d=$(mktemp -d september.XXXXXX)
mkdir "$d/test"
v3=$HOME/Projects/snufspin-pose-tagger.ygGsi3/models/ball
for k in t1 t2 t3; do
    x=$d/$k
    mkdir "$x"
    ln -s "$(realpath ../validation/$k/clip.mp4)" "$x/clip.mp4"
    ln -s "$(realpath ../validation/test/$k.mp4)" "$d/test/$k.mp4"
    "$py" "$b/fresh_batch.py" track "$d" "$k"
    cmp "../validation/test/$k.json" "$d/test/$k.json"
    "$py" "$b/stereo_peaks.py" single --input "$x/clip.mp4" "$x/input.jsonl" "$x/candidates.json" "$x/peaks.json"
    cal=$("$py" -c "from fresh_batch import ROOT,SOURCES,PLAN; print(ROOT/SOURCES[PLAN['$k'][0]]['calibration'])")
    "$py" "$b/impact_apply.py" track "$x/clip.mp4" "$x/input.jsonl" "$x/candidates.json" "$x/peaks.json" \
        "$cal" impact/rank impact/native "$x/motion.npz" "$x/contact-input.jsonl" \
        --ranked "$x/ranked.jsonl" --trajectory "$x/gap-only.jsonl"
    "$bin" --gpu 0 infer-rallies ../abcd/v5b-real "$x/contact-input.jsonl" "$x/pred" --thresholds 0.55,0.55,0.4
    "$py" "$b/impact_apply.py" hits "$x/contact-input.jsonl" "$x/pred/frames.jsonl" "$x/hits.jsonl"
done
"$py" "$b/offline_reference.py" "$d" test "$d/reference" --gpu 0 --binary "$bin" --v3 "$v3" --v5 ../abcd/v5b-real
mkdir "$d/1-link"
"$py" "$b/tracklet_trial.py" "$d" 1 link "$d/1-link/tracks.jsonl"
"$py" "$b/detect_contacts.py" "$d/1-link/tracks.jsonl" "$d/1-link/combined" --gpu 0 --binary "$bin" --v3 "$v3" --v5 ../abcd/v5b-real
"$py" "$b/video_integrity.py" "$d" "$d/reference/tracks.jsonl" "$d/reference/proposed.jsonl" "$d/guarded.jsonl"
"$py" "$b/september.py" freeze "$d"
sha256sum "$d/frozen.json"
~~~

Only `frozen.json` and the three matching proxy and metadata pairs under `test/` are needed locally. The frozen file is created exclusively. Later review runs do not regenerate it.

## Replay the contact experiment

On sc4 run `"$py" "$b/sequence_eval.py" impact --export` once from the activity environment to prepare the development archive from the existing fusion results. Use the September root for `activity_pose.py` with the original YOLO11m pose weights, one output per key, `--keys "$k" --include-players --zoom`.

The private local scoring folder contains the unchanged frozen file, test proxy folder, assisted snapshot and exported marks, plus `dev-rev50-176.json.gz`. Its `tracks/` subfolder contains the September per-clip input and prediction folders, the three `tN-players.jsonl` files and the existing tripod and elevated zoom reports from wasb-adapt. The replay creates a new directory with the aggregate report and fitted weights. Only the aggregate report is checked in.

~~~bash
b=benchmarks/trajectory/rally-tagger
d="$HOME/Projects/snufspin/outputs/rally-september/review-176"
out="$d/context-replay"
python3 "$b/sequence_eval.py" "$d" --output "$out"
k=t3
python3 "$b/contact_sequence.py" "$d/tracks/$k/contact-input.jsonl" "$d/tracks/$k/pred/frames.jsonl" \
    "$out/context-model.json" "$out/contacts.jsonl"
~~~

The last command works without pose and without review data at inference. Add `--players "$d/tracks/$k-players.jsonl"` for the optional branch and choose a fresh output file.

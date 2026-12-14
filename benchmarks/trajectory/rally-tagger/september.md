# September test and assisted review

The detector and cut policies were fixed at `6c7f9eac2f1e198ed23b8a2d69474739221b3390` before opening T1–T3. These clips come from one date. The original split contains video proxies and clocks. We found no completed human reviews for them. The [development results](impact.md) use earlier clips only.

The frozen export for 37,224 frames has SHA-256 `03e702aec8e4102dc53dc4e34ad0c6508a5d8d4a6d8ea841823fd66cf446af2a`. All local proxy timestamps matched the input clocks exactly. The weak-peak pass reproduced all original WASB candidates. The draft includes 254 hit suggestions and 80 state marks. These counts describe review workload only. Human review is pending.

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

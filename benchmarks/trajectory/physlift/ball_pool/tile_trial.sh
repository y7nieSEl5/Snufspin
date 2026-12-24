#!/usr/bin/env bash
# Use a fresh run directory on sc4 containing the staged ball_pool scripts.
set -euo pipefail
p=$HOME/Projects
b=$p/snufspin-ballpool.F2lBZ9
c=$p/snufspin-contacttrace.XME139
py=$p/snufspin-players.DrYe14/.venv/bin/python
f=$p/snufspin-frame-tagger.CFaAGH
export PYTHONPATH="$c/benchmarks/trajectory/rally-tagger:$c:$p/snufspin-tracker-benchmark/deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cp "$b"/{distances.csv,roots.json} "$p/snufspin-motioneval.vHNMPD/meta.json" .
ln -s "$b/data" .
mkdir field
ln -s ../roots.json ../meta.json field/
replay_clip() {
    local k=$1 gpu=$2 prefix=$3
    shift 3
    "$py" "$prefix/frozen_tiles.py" prepare "$k" "$@"
    "$f/activity-v6/target/release/snufspin-shot" --gpu "$gpu" infer-rallies \
        "$f/abcd/v5b-real" "$k.runs.jsonl" "$k.frames" --thresholds 0.55,0.55,0.4
    "$py" "$prefix/frozen_tiles.py" score "$k" "$@"
}
trial_clip() {
    local gpu=$1 k=$2
    shift 2
    if (( $# )); then CUDA_VISIBLE_DEVICES=$gpu "$py" rescan.py --windows "$@"; fi
    for mode in --field --fast; do
        CUDA_VISIBLE_DEVICES=$gpu "$py" rescan.py "$mode" "$k"
    done
    CUDA_VISIBLE_DEVICES=$gpu "$py" rescan.py "$k"
    replay_clip "$k" "$gpu" .
    (cd field && ln -s "../$k.field.json" "../$k.fast.json" . && replay_clip "$k" "$gpu" .. grids)
}
trial_clip 0 d2 d2 & a=$!
trial_clip 1 d4 d4 & bpid=$!
trial_clip 2 e1 e1 c4 u7 & cpid=$!
trial_clip 3 d1 c1 c3 & d=$!
for job in "$a" "$bpid" "$cpid" "$d"; do wait "$job"; done
mkdir clutter
ln -s ../{roots,meta,e1}.json clutter/
(cd clutter && replay_clip e1 2 .. clutter)
"$py" -m unittest -v test_pool test_tiles test_mass
"$py" mass_report.py
"$py" tile_score.py
"$py" tile_events.py
CUDA_VISIBLE_DEVICES=2 "$py" tile_cost.py > speed.log

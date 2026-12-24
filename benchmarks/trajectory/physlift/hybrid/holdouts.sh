#!/usr/bin/env bash
# Run in a fresh scratch directory containing hybrid/ scripts and pool/ helpers.
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
base=$HOME/Projects/snufspin-frame-tagger.CFaAGH/activity-v6
export PYTHONPATH="$PWD/pool:$HOME/Projects/snufspin-tracker-benchmark/deps:$base/benchmarks/trajectory/rally-tagger:$base"
py=$HOME/Projects/snufspin-players.DrYe14/.venv/bin/python
jobs=()
wait_all() {
    local pid failed=0
    for pid in "${jobs[@]}"; do wait "$pid" || failed=1; done
    jobs=()
    return "$failed"
}
"$py" -m unittest test_parity test_hybrid test_holdouts test_activity
for gpu in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="$gpu" "$py" dense.py "$gpu" >"dense$gpu.log" 2>&1 & jobs+=("$!")
    (
        export CUDA_VISIBLE_DEVICES="$gpu"
        "$py" zoom.py "$gpu"
        bash capture.sh "train$((gpu+1))"
        "$py" auxiliary_pose.py "train$((gpu+1))"
    ) >"zoom$gpu.log" 2>&1 & jobs+=("$!")
done
"$py" prepare_gate.py
"$py" holdouts.py setup
for gpu in 0 1;do
    CUDA_VISIBLE_DEVICES="$gpu" "$py" holdouts.py selected "$((801+gpu))" >"selected$gpu.log" 2>&1 & jobs+=("$!")
done
wait_all
"$py" tracks.py stereo
"$py" tracks.py 3072
"$py" tracks.py real
"$py" holdouts.py stage
"$py" activity_context.py
for gpu in 0 1 2 3;do
    (
        export CUDA_VISIBLE_DEVICES="$gpu"
        seed=$((801+gpu%2))
        if (( gpu >= 2 ));then folds="p v ud";else folds="t bc e";fi
        for fold in $folds; do
            "$py" holdouts.py adapt "$fold" "$seed" >"$fold/adapt-$seed.log" 2>&1
        done
    ) & jobs+=("$!")
done
wait_all
for fold in p t v bc ud e; do "$py" holdout_score.py "$fold"; done
"$py" holdout_score.py summary
"$py" activity_audit.py
for i in 1 2; do
    (
        export CUDA_VISIBLE_DEVICES=$i
        "$py" auxiliary_pose.py "test$i"
        bash capture.sh "test$i"
    ) & jobs+=("$!")
done
wait_all
"$py" activity_reserved.py

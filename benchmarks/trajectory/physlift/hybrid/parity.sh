#!/usr/bin/env bash
# In a fresh scratch directory with ball_pool/*.py in pool/.
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
base=$HOME/Projects/snufspin-frame-tagger.CFaAGH/activity-v6
export PYTHONPATH="$PWD/pool:$HOME/Projects/snufspin-tracker-benchmark/deps:$base/benchmarks/trajectory/rally-tagger:$base"
py=$HOME/Projects/snufspin-players.DrYe14/.venv/bin/python
run_pair() {
    CUDA_VISIBLE_DEVICES=0 "$py" "$1" 801 >"$1-801.log" 2>&1 & local first=$!
    CUDA_VISIBLE_DEVICES=1 "$py" "$1" 802 >"$1-802.log" 2>&1 & local second=$!
    wait "$first"
    wait "$second"
}
"$py" -m unittest -v test_parity test_hybrid
"$py" prepare_gate.py
run_pair fit_gate.py
# A failed gate exits nonzero before any multi-path training.
"$py" gate.py
"$py" oracle.py
jobs=()
for gpu in 0 1 2 3; do
    (
        export CUDA_VISIBLE_DEVICES="$gpu"
        "$py" dense.py "$gpu"
        "$py" zoom.py "$gpu"
        "$py" auxiliary_pose.py "train$((gpu+1))"
    ) >"extensions-$gpu.log" 2>&1 & jobs+=("$!")
    CUDA_VISIBLE_DEVICES="$gpu" bash capture.sh "train$((gpu+1))" & jobs+=("$!")
done
for pid in "${jobs[@]}"; do wait "$pid"; done
"$py" tracks.py stereo
"$py" tracks.py 3072
"$py" tracks.py real
"$py" activity_context.py
run_pair compete.py
"$py" compete.py score

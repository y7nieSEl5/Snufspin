#!/usr/bin/env bash
# Start in the prepared holdouts.sh scratch directory, immediately after activity_context.py.
set -euo pipefail
out=$1
base=$HOME/Projects/snufspin-frame-tagger.CFaAGH/activity-v6
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/pool:$HOME/Projects/snufspin-tracker-benchmark/deps:$base/benchmarks/trajectory/rally-tagger:$base"
py=$HOME/Projects/snufspin-players.DrYe14/.venv/bin/python
jobs=()
for gpu in 0 1 2 3; do
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        seed=$((801 + gpu % 2))
        if ((gpu < 2)); then folds="t bc e"; else folds="p v ud"; fi
        for fold in $folds; do "$py" holdouts.py adapt "$fold" "$seed" 12 >"$fold/adapt-$seed.log" 2>&1; done
    ) & jobs+=("$!")
done
for pid in "${jobs[@]}"; do wait "$pid"; done
"$py" freeze_blind.py calibrate "$out"
"$py" freeze_blind.py all-inputs "$out"
jobs=()
for gpu in 0 1; do
    CUDA_VISIBLE_DEVICES=$gpu "$py" freeze_blind.py all-train "$out" --seed "$((801+gpu))" >"all-$gpu.log" 2>&1 & jobs+=("$!")
done
for pid in "${jobs[@]}"; do wait "$pid"; done
(cd "$out" && sha256sum policy.json oof-peaks.json multi-801.pt multi-802.pt > model.sha256)

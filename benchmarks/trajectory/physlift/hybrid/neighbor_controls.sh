#!/usr/bin/env bash
# Run from the holdouts.sh scratch directory after its six folds have been scored.
set -euo pipefail
root=$PWD
base=$HOME/Projects/snufspin-frame-tagger.CFaAGH/activity-v6
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/pool:$HOME/Projects/snufspin-tracker-benchmark/deps:$base/benchmarks/trajectory/rally-tagger:$base"
py=$HOME/Projects/snufspin-players.DrYe14/.venv/bin/python
mkdir -p plain
(
    cd plain
    ln -sf "$root"/train?.json .
    ln -sfn "$root/context" .
    "$py" "$root/tracks.py" 3072 --no-neighbors
)
for arm in plain-12 plain-4 neighbor-12; do
    (
        mkdir -p "$arm"
        cd "$arm"
        syn=$root
        if [[ $arm == plain-* ]]; then syn=$root/plain; fi
        ln -sf "$root"/availability_fp_review.csv "$root"/??.npy "$root"/paths-??.npz .
        for fold in p t v bc ud e; do
            mkdir -p "$fold"
            ln -sf "$root"/paths-??.npz "$root"/pair-*.npz "$syn"/hy-*.npz "$root/$fold"/gate-*.pt "$fold/"
        done
        jobs=()
        for gpu in 0 1 2 3; do
            (
                export CUDA_VISIBLE_DEVICES=$gpu
                seed=$((801 + gpu % 2))
                if ((gpu < 2)); then folds="t bc e"; else folds="p v ud"; fi
                for fold in $folds; do
                    "$py" "$root/holdouts.py" adapt "$fold" "$seed" "${arm##*-}" >"$fold/adapt-$seed.log" 2>&1
                done
            ) & jobs+=("$!")
        done
        failed=0
        for pid in "${jobs[@]}"; do wait "$pid" || failed=1; done
        if ((failed)); then exit 1; fi
        for fold in p t v bc ud e; do "$py" "$root/holdout_score.py" "$fold"; done
        "$py" "$root/holdout_score.py" summary
        "$py" "$root/activity_audit.py"
    )
done
"$py" neighbor_compare.py

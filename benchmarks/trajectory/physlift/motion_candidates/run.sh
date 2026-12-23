#!/usr/bin/env bash
# Run from a new experiment directory with data/ and optional review annotations.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
py=${PYTHON:-python3}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run_model() {
    local entry=$1 seed pid
    local -a jobs=()
    for seed in 17 41 73; do
        "$py" "$src/$entry" "${@:2}" "$seed" >"fit-$seed.log" 2>&1 &
        jobs+=("$!")
    done
    for pid in "${jobs[@]}"; do wait "$pid"; done
    "$py" "$src/evaluate.py" score 17 41 73
    if [[ -f distances.csv && -f derived-truth.json ]]; then
        "$py" "$src/diagnostics.py" >audit.log
    fi
}
link_data() {
    ln -s ../data .
    for f in distances.csv derived-truth.json; do
        if [[ -f ../$f ]]; then ln -s "../$f" .; fi
    done
}
mkdir temporal stride
"$py" "$src/propose.py" 14 > build.log
(cd stride && link_data && "$py" "$src/propose.py" 12 --alternate > build.log && run_model evaluate.py fit) >stride/log &
stride_job=$!
(cd temporal && link_data && ln -s ../features . && run_model context.py) >temporal/log &
temporal_job=$!
run_model evaluate.py fit
wait "$stride_job"
wait "$temporal_job"
cat stride/log temporal/log

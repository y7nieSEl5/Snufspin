#!/usr/bin/env bash
# Run from the scratch folder after preparing data. Four visible GPUs.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
py=$HOME/Projects/snufspin-players.DrYe14/.venv/bin/python
seed=${1:-731}
run_arm() {
    CUDA_VISIBLE_DEVICES="$1" "$py" train.py "$2" --seed "$seed" > "$2.log" 2>&1
}
run_arm 0 A & a=$!
run_arm 1 B & b=$!
run_arm 2 C & c=$!
wait "$a"
wait "$b"
wait "$c"
run_arm 0 D & d=$!
run_arm 1 E & e=$!
run_arm 2 F & f=$!
run_arm 3 G & g=$!
wait "$d"
wait "$e"
wait "$f"
wait "$g"
CUDA_VISIBLE_DEVICES=2 "$py" inactive.py >off.log
"$py" score.py >results.json

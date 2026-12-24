#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root="$(cd ../.. && pwd)"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$root:$HOME/Projects/snufspin-bench"
py="$HOME/Projects/snufspin-bench/.venv/bin/python"
for split in validation test; do
    BOUNCE_DUMP="$PWD/$split.jsonl" ./export-curves evaluate "$root/runs/c-physical" \
        "$root/data/shots.jsonl" "$split-evaluation.json" --split "$split" --oblique \
        --corruption clean --batch-size 256 > "$split-evaluation.log" 2>&1
done
"$py" contact_reference.py
OPENBLAS_NUM_THREADS=1 "$py" score.py
./infer-real.sh
"$py" score_real.py

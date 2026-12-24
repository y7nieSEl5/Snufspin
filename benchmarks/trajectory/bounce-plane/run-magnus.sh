#!/usr/bin/env bash
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$src/../../.." && pwd)"
root="${1:?Supply the physical checkpoint experiment directory}"
root="$(cd "$root" && pwd)"
work="$root/runs/magnus"
mkdir -p "$work/rust/shot-model"
cp -r "$repo/rust/shot-model/src" "$repo/rust/shot-model/Cargo.toml" "$repo/rust/shot-model/Cargo.lock" "$work/rust/shot-model/"
cp "$src"/{build.sh,score.py,refinement.py,magnus.py,magnus_weight.py,magnus_shuffle.py} "$work/"
cd "$work"
test -e benchmarks || ln -s ../../benchmarks benchmarks
test -s ../bounce-plane/contacts.json
test -s ../bounce-plane/results.json
./build.sh
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export OPENBLAS_NUM_THREADS=1
for split in validation test; do
    BOUNCE_DUMP="$PWD/$split.jsonl" ./export-curves evaluate ../c-physical ../../data/shots.jsonl \
        "$split-evaluation.json" --split "$split" --oblique --corruption clean --batch-size 256
done
py="$HOME/Projects/snufspin-bench/.venv/bin/python"
"$py" magnus.py
"$py" magnus_weight.py
"$py" magnus_shuffle.py

#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    printf 'Usage: bash %s SHOTS_JSONL NEW_OUTPUT_DIRECTORY\n' "$0" >&2
    exit 2
fi

dataset=$1
output=$2
epochs=${SNUFSPIN_EPOCHS:-16}
binary="$(cd "$(dirname "$0")" && pwd)/target/release/snufspin-shot"
mkdir -p "$(dirname "$output")"
mkdir "$output"

run() {
    local gpu=$1 flight=$2 mode=$3 checkpoint
    checkpoint="$output/$flight-$mode"
    export CUDA_VISIBLE_DEVICES="$gpu"
    "$binary" train "$dataset" "$checkpoint" --flight "$flight" --mode "$mode" \
        --epochs "$epochs" --batch-size 128 --learning-rate 0.0003 --seed 731
    "$binary" infer "$checkpoint" "$checkpoint/verification-input.json" "$checkpoint/after-load.json"
    cmp "$checkpoint/before-save.json" "$checkpoint/after-load.json"
    for corruption in clean gaps gaps-wrong; do
        "$binary" evaluate "$checkpoint" "$dataset" "$checkpoint/test-$corruption.json" --corruption "$corruption"
    done
}

pids=()
run 0 drag flight-only >"$output/drag-flight-only.log" 2>&1 & pids+=("$!")
run 1 drag joint >"$output/drag-joint.log" 2>&1 & pids+=("$!")
run 2 spline flight-only >"$output/spline-flight-only.log" 2>&1 & pids+=("$!")
run 3 spline joint >"$output/spline-joint.log" 2>&1 & pids+=("$!")

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if [[ $failed -ne 0 ]]; then
    printf 'At least one pilot failed. See %s/*.log\n' "$output" >&2
    exit 1
fi
printf 'Four matched pilots completed in %s\n' "$output"

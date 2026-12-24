#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
for shot in mar9-02 mar9-03 mar9-04; do
  ../../snufspin-shot infer ../c-physical "$HOME/Projects/snufspin-burn/data/$shot-input.json" "real/$shot.json"
done

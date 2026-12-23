#!/usr/bin/env bash
set -euo pipefail
work=$PWD
k=$1
base=$HOME/Projects/snufspin-frame-tagger.CFaAGH/activity-v6
prev=$HOME/Projects/snufspin-batch-e.C9D1DZ
py=$HOME/Projects/snufspin-players.DrYe14/.venv/bin/python
export PYTHONPATH="$work/compat:$base:$base/benchmarks/trajectory/rally-tagger:$HOME/Projects/snufspin-tracker-benchmark/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
cd "$base"
"$py" "$prev/raw_gpu.py" "$work/raw" "$k"
dir="$work/raw/$k"
if [[ ! -f "$dir/zoom.json" ]]; then
    "$py" "$prev/far_wasb.py" "$dir/clip.mp4" "$dir/$k-30.jsonl" "$HOME/Projects/snufspin-tracker-benchmark/upstream" "$dir/zoom.json"
fi
cd "$work"
export PYTHONPATH="$PWD/benchmarks/trajectory/rally-tagger:$PYTHONPATH"
if [[ ! -f "$dir/$k-pixels.npz" ]]; then
    "$py" -c 'from pathlib import Path; import sys,json; from phase_pixels import capture; k=sys.argv[1]; d=Path("raw")/k; capture((Path("preview"),d,k,json.loads((d/"cal.json").read_text())))' "$k"
fi

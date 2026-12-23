#!/usr/bin/env bash
set -euo pipefail
work=$PWD
base=$HOME/Projects/snufspin-frame-tagger.CFaAGH/activity-v6
tagger=$work/benchmarks/trajectory/rally-tagger
py=$HOME/Projects/snufspin-players.DrYe14/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export PYTHONPATH="$work/compat:$tagger:$base:$base/benchmarks/trajectory/rally-tagger:$HOME/Projects/snufspin-tracker-benchmark/deps"
(cd ../frozen-model && sha256sum -c model.sha256)
sha256sum -c baseline.sha256
while [[ ! -f raw/f3/ready ]]; do sleep 10; done
"$py" freeze.py prepare blind f2 f3
"$base/target/release/snufspin-shot" --gpu 0 infer-rallies "$base/../abcd/v5b-real" replay/blind.jsonl engine --thresholds 0.55,0.55,0.4
cp engine/frames.jsonl replay/blind-frames.jsonl
"$py" freeze.py freeze blind
mkdir -p sealed
for k in f2 f3; do
    "$py" "$tagger/contact_ownership.py" replay/blind.jsonl replay/blind-frames.jsonl "raw/$k/$k-30.jsonl" "replay/$k-flights.json" context-model.json "replay/$k-live.json"
done
cd ..
export PYTHONPATH="$PWD:$PWD/pool:$PYTHONPATH"
"$py" blind/hybrid_infer.py

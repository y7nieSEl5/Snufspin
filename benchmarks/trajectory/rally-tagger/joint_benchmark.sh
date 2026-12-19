#!/usr/bin/env bash
# Run from a fresh workspace containing data/ and keys. See joint-trials.md.
set -euo pipefail
: "${V5B:?Set V5B to the frozen V5b checkpoint directory}"
py=${PYTHON:-python3}
bin=${SHOT:-snufspin-shot}
b=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$b:$b/../../..${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
jobs=${JOBS:-4}
mkdir tracks features results weights verify
tr ' ' '\n' < keys | xargs -P "$jobs" -I{} "$py" "$b/joint_paths.py" data/{} tracks/{}.jsonl
cat tracks/*.jsonl > paths.jsonl
"$bin" --gpu "${GPU:-0}" infer-rallies "$V5B" paths.jsonl tagged --thresholds 0.55,0.55,0.4
"$py" - <<'PY'
import json
from pathlib import Path
from joint_direction import MODES
from score import index, read_rows

frames = index(read_rows(Path("tagged/frames.jsonl")))
for key in Path("keys").read_text().split():
    with Path("tracks", key + ".frames").open("w") as stream:
        for name in MODES:
            print(json.dumps(frames.pop(name + "-" + key)), file=stream)
if frames:
    raise ValueError("Extra frame scores")
PY
xargs -P "$jobs" -n1 "$py" "$b/joint_direction.py" extract < keys
echo both motion graph physics player | xargs -P "$jobs" -n1 "$py" "$b/joint_direction.py" train
xargs -P "$jobs" -n1 "$py" "$b/joint_replay.py" < keys
"$py" "$b/joint_replay.py"
for group in p t v; do
    for name in graph physics player; do
        echo "$name" --skip "$group"
    done
done | xargs -P "$jobs" -n3 "$py" "$b/joint_direction.py" train
xargs -P "$jobs" -n1 "$py" "$b/joint_verify.py" < keys
"$py" "$b/joint_verify.py"
"$py" "$b/joint_gates.py"
"$py" "$b/joint_direction.py" train player --repeat
"$py" "$b/joint_repeat.py"

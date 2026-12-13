#!/usr/bin/env bash
# From the experimental checkout on sc4, with the prepared abcd and inputs directories.
set -eu
b=benchmarks/trajectory/rally-tagger
export PYTHONPATH="$PWD:$b:$HOME/Projects/snufspin-tracker-benchmark/deps"
py=$HOME/Projects/snufspin-players.DrYe14/.venv/bin/python
cache=${1:-../candidates}
gpu=${2:-1}
bin=../abcd/target/release/snufspin-shot
stage=$HOME/Projects/snufspin-real-physics.5AU8Lg/stage2-fresh-160x4-731-spin-calibrated
mkdir "$cache"
CUDA_VISIBLE_DEVICES=$gpu "$py" "$b/capture_candidates.py" "$cache" test1 mar4 mar9 oct2 train1 train2 train4
"$py" - "$cache" <<'PY'
import sys
from reproject import Path, json, read_rows, write
cache = Path(sys.argv[1])
for split, src in [('test', '../abcd/labeled/test.jsonl'), ('historical', '../inputs/frozen.jsonl')]:
    rows = list(read_rows(Path(src)))
    for row in rows:
        if row['id'] == 'test2':
            continue  # no shot windows, verified by the existing baseline
        clip = json.loads((cache/(row['id']+'.json')).read_text())
        assert clip['video_sha256'] == row['video_sha256']
        samples = [dict(time_s=row['frame_times_s'][int(frame)], pixel=xy)
                   for frame, xy in clip['selected'].items()]
        if split == 'test':
            assert samples == row['samples']
        row['samples'] = samples
    if split == 'historical':
        write(cache/'historical.jsonl', rows)
PY
for m in ball v5b-real; do
    model=$HOME/Projects/snufspin-pose-tagger.ygGsi3/models/ball
    flags=()
    if [[ $m == v5b-real ]]; then
        model=../abcd/v5b-real
        flags+=(--thresholds 0.55,0.55,0.4)
    fi
    for split in historical test; do
        if [[ $split == historical ]]; then
            ref=$cache/historical.jsonl
            base=$cache/base-$m-historical
            "$bin" --gpu "$gpu" infer-rallies "$model" "$ref" "$base" "${flags[@]}"
            "$bin" --gpu "$gpu" infer-real-physics "$stage" "$base/shots.jsonl" "$base/physics.jsonl"
        else
            ref=../abcd/labeled/test.jsonl
            base=../abcd/dec-$m-test
        fi
        out=$cache/eval-$m-$split
        "$py" "$b/reproject.py" "$bin" "$stage" "$ref" "$base" "$cache" "$out" --gpu "$gpu"
        "$py" "$b/check_reprojection.py" "$bin" "$stage" "$ref" "$base" "$out" --gpu "$gpu"
    done
done

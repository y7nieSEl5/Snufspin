#!/usr/bin/env bash
# Run from sc4 checkout with sibling abcd, candidates (previous CUDA control), and weak.
set -eu
b=benchmarks/trajectory/rally-tagger
bin=../abcd/target/release/snufspin-shot
stage=$HOME/Projects/snufspin-real-physics.5AU8Lg/stage2-fresh-160x4-731-spin-calibrated
cache=../weak
split=$1
gpu=$2
case "$split" in
  historical) ref=../candidates/historical.jsonl ;;
  test) ref=../abcd/labeled/test.jsonl ;;
  *) exit 2 ;;
esac
python3 "$b/track_paths.py" "$ref" "$cache" "$cache/$split.jsonl"
for m in v5b-real ball; do
    model=$HOME/Projects/snufspin-pose-tagger.ygGsi3/models/ball
    flags=()
    if [[ $m == v5b-real ]]; then
        model=../abcd/v5b-real
        flags+=(--thresholds 0.55,0.55,0.4)
    fi
    base=../abcd/dec-$m-test
    if [[ $split == historical ]]; then base=../candidates/base-$m-historical; fi
    dest=$cache/path-$m-$split
    "$bin" --gpu "$gpu" infer-rallies "$model" "$cache/$split.jsonl" "$dest" "${flags[@]}"
    "$bin" --gpu "$gpu" infer-real-physics "$stage" "$dest/shots.jsonl" "$dest/physics.jsonl"
    for mode in original path; do
        source=$base
        if [[ $mode == path ]]; then source=$dest; fi
        python3 "$b/weak_recovery.py" "$bin" "$stage" "$ref" "$source" "$cache" \
          "$cache/eval-$mode-$m-$split" --gpu "$gpu"
    done
done

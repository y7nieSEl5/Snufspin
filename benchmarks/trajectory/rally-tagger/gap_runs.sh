#!/usr/bin/env bash
# From the sc4 checkout after the oracle replay.
set -eu

run=../adaptive

stage=$HOME/Projects/snufspin-real-physics.5AU8Lg/stage2-fresh-160x4-731-spin-calibrated
gpu=$2
group=$1
if [[ $group == fresh ]]; then for i in 10 11 12 13 65 66; do test -s "$run/view$i/input.jsonl"; done; fi
mkdir "$run/$group"
cd "$run/$group"
bin=../target/release/snufspin-shot
global=../../oracle/target/release/snufspin-shot
case "$group" in
  test|historical)
    for m in ball v5b-real; do
        mkdir "$m"
        cp "../../oracle/$group/predicted/$m-combined/"{shots,events}.jsonl "$m/"
    done ;;
  fresh)
    cat ../view{10,11,12,13,65,66}/input.jsonl > ref.jsonl ;;
  review)
    cat ../../abcd/labeled/{train,validation}.jsonl > ref.jsonl ;;
  broadcast)
    cat ../../inputs/{dev,mining}-real.jsonl > ref.jsonl ;;
esac
if [[ -e ref.jsonl ]]; then
    "$bin" --gpu "$gpu" infer-rallies "$HOME/Projects/snufspin-pose-tagger.ygGsi3/models/ball" ref.jsonl ball
    "$bin" --gpu "$gpu" infer-rallies ../../abcd/v5b-real ref.jsonl v5b-real --thresholds 0.55,0.55,0.4
fi
for m in ball v5b-real; do
    "$bin" --gpu "$gpu" infer-real-physics "$stage" "$m/shots.jsonl" "$m/strict.jsonl"
    "$bin" --gpu "$gpu" infer-real-physics "$stage" "$m/shots.jsonl" "$m/adaptive.jsonl" --adaptive-bounce-gaps
    ORACLE_GAP=0.40 "$global" --gpu "$gpu" infer-real-physics "$stage" "$m/shots.jsonl" "$m/global.jsonl" 2>"$m/global.log"
done

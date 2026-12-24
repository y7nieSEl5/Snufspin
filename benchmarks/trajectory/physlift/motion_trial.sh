#!/usr/bin/env bash
# Run inside a fresh archive prepared as described in motion.md.
set -euo pipefail
source "$HOME/.cargo/env"
export OPENBLAS_NUM_THREADS=1
py=$HOME/Projects/snufspin-players.DrYe14/.venv/bin/python
space=$HOME/Projects/snufspin-attribution.EJmbtr/overnight/spacing
aux=$HOME/Projects/snufspin-frame-tagger.CFaAGH/auxrun
stereo=/mnt/zhitai/lyf/caltennis-stereo.wBkJjY/stereo-final
ck=/mnt/zhitai/lyf/stage2-target.06IRI1/targeted-calibrated
gpu=${1:-1}
dir=benchmarks/trajectory/physlift
mod=benchmarks.trajectory.physlift
"$py" "$dir/install.py" rust/shot-model
"$py" "$dir/export_heads.py" motion/rust/shot-model rust/shot-model
cargo build --manifest-path rust/shot-model/Cargo.toml --locked --offline --release -j 4
export CARGO_TARGET_DIR="$PWD/motion-target"
cargo build --manifest-path motion/rust/shot-model/Cargo.toml --locked --offline --release -j 6
CUDA_VISIBLE_DEVICES="$gpu" cargo test --manifest-path motion/rust/shot-model/Cargo.toml \
  --locked --offline --release -j 4 -- --test-threads=1 >aux-tests.log
unset CARGO_TARGET_DIR
cargo test --manifest-path rust/shot-model/Cargo.toml --locked --offline --release -j 4 >motion-tests.log
"$py" -m unittest -v "$mod.test_pair" "$mod.test_segmentation" "$mod.test_motion" >motion-unit.log 2>&1
bin=rust/shot-model/target/release/snufspin-shot
m=motion-target/release/snufspin-shot
sha256sum "$ck/weights.bpk" "$aux"/{control,light,aux}/*bpk >motion-weights.sha256
"$py" -m "$mod.motion_inputs" "$space" "$stereo" "$aux" motion.jsonl
for split in validation test; do
  "$bin" --gpu "$gpu" infer-real-physics "$ck" "$stereo/$split-inputs.jsonl" "$split-depth.jsonl" --batch-size 8
done
head -n 1024 "$ck/../v5/validation-observations.jsonl" >cal-input.jsonl
"$bin" --gpu "$gpu" infer-real-physics "$ck" cal-input.jsonl cal-depth.jsonl --batch-size 32
"$py" -m "$mod.depth_trial" "$stereo" "$ck/../v5/validation-reference.jsonl" >calibrated.log
for arm in aux light control; do
  "$m" --gpu "$gpu" infer-rallies "$aux/$arm" motion.jsonl "motion-$arm" --thresholds 0.55,0.55,0.4
  "$py" -m "$mod.motion_events" "$space" "$aux" "$arm"
  if [[ $arm != control ]]; then
    "$py" -m "$mod.motion_stereo" "$stereo" "$arm" >"$arm-motion.json"
    "$py" -m "$mod.motion_replay" "$space" "$arm" >"$arm-replay.log"
  fi
done
"$py" -m "$mod.motion_stress" prepare "$stereo"
"$m" --gpu "$gpu" infer-rallies "$aux/aux" stress.jsonl motion-stress --thresholds 0.55,0.55,0.4
"$py" -m "$mod.motion_stress" score "$stereo" >stress.log

#!/usr/bin/env bash
# From the sc4 branch checkout. Requires the previous weak-path run and a fresh output.
set -eu
b=benchmarks/trajectory/rally-tagger
mkdir ../oracle
bin=../abcd/target/release/snufspin-shot
stage=$HOME/Projects/snufspin-real-physics.5AU8Lg/stage2-fresh-160x4-731-spin-calibrated
for s in test historical; do
    python3 "$b/oracle.py" "$bin" "$stage" .. "../oracle/$s" "$s" --gpu "1"
done
source ~/.cargo/env
export CARGO_TARGET_DIR=$PWD/../oracle/target
cp -a --reflink=auto ../abcd/target "$CARGO_TARGET_DIR"
python3 $b/oracle_build.py ../oracle/build
cargo build --offline --locked --release --manifest-path ../oracle/build/Cargo.toml
stage=$HOME/Projects/snufspin-real-physics.5AU8Lg/stage2-fresh-160x4-731-spin-calibrated
for s in test historical; do
 d=../oracle/$s
 grep -E ':(hits-path-mark|hits-path-auto|local-0.4)"' "$d/oracle-inputs.jsonl" > "$d/subset.jsonl"
 grep -E ':(hits-path-mark|local-0.4)"' "$d/subset.jsonl" > "$d/marked.jsonl"
 for gap in 0 0.15 0.25 0.40; do
  export ORACLE_GAP="$gap"
  "$CARGO_TARGET_DIR/release/snufspin-shot" --gpu 2 infer-real-physics "$stage" "$d/subset.jsonl" "$d/g$gap.jsonl" 2>"$d/g$gap.log"
  ORACLE_LOCK=1 "$CARGO_TARGET_DIR/release/snufspin-shot" --gpu 2 infer-real-physics "$stage" "$d/marked.jsonl" "$d/lock$gap.jsonl" 2>"$d/lock$gap.log"
 done
done
PYTHONPATH=$PWD ~/Projects/snufspin-players.DrYe14/.venv/bin/python "$b/oracle_camera.py"
d=../oracle/test
for g in 0 0.25; do
    ORACLE_GAP=$g "$CARGO_TARGET_DIR/release/snufspin-shot" --gpu 1 infer-real-physics \
        "$stage" "$d/paint-inputs.jsonl" "$d/paint$g.jsonl" 2>"$d/paint$g.log"
done
for s in test historical; do
    python3 "$b/oracle_live.py" "$s" 1 2>"../oracle/live-$s.log"
done
python3 "$b/oracle_report.py" > ../oracle/aggregate.json

#!/usr/bin/env bash
# Reproduce the sc4 ablation from this checkout, beside the frozen experiment inputs.
set -euo pipefail
run=${1:?provide a fresh run directory}
gpu=${2:-1}
mkdir "$run"
run=$(realpath "$run")
source "$HOME/.cargo/env"
export CARGO_TARGET_DIR="$run/target"
tools=benchmarks/trajectory/rally-tagger
export PYTHONPATH="$PWD:$PWD/$tools:$HOME/Projects/snufspin-tracker-benchmark/deps"
export OPENBLAS_NUM_THREADS=1
py="$HOME/Projects/snufspin-players.DrYe14/.venv/bin/python"
v4="$HOME/Projects/snufspin-pose-tagger.ygGsi3"
stage="$HOME/Projects/snufspin-real-physics.5AU8Lg/stage2-fresh-160x4-731-spin-calibrated"
frozen=../adaptive/target/release/snufspin-shot
cargo build --locked --offline --release --manifest-path rust/shot-model/Cargo.toml
bin=$run/target/release/snufspin-shot
mkdir "$run/data"
for spec in 'train 8000 931' 'validation 480 932' 'test 640 933'; do
    read -r split size seed <<< "$spec"
    "$bin" generate-rallies "$run/data/$split.jsonl" --timelines --flight-targets --rallies "$size" --seed "$seed"
done
for name in current control light aux; do
    checkpoint=../abcd/v5b-real
    if [[ $name != current ]]; then
        checkpoint="$run/$name"
        flags=()
        case "$name" in
            light) flags=(--flight-weight 0.03);;
            aux) flags=(--flight-weight 0.10);;
        esac
        train=("$bin" --gpu "$gpu" train-rally-events "$run/data")
        common=(--motion-features --seed 831 "${flags[@]}")
        "${train[@]}" "$checkpoint-pre" --init "$v4/models/pose" --epochs 10 --batch-size 24 "${common[@]}"
        "${train[@]}" "$checkpoint" --init "$checkpoint-pre" --epochs 5 --batch-size 16 "${common[@]}" \
            --real-train ../abcd/labeled/train.jsonl --real-validation ../abcd/labeled/validation.jsonl \
            --fixed-epochs --steps-per-epoch 16
        if [[ $name != control ]]; then
            "$bin" --gpu "$gpu" score-flight-head "$checkpoint" "$run/data/test.jsonl" > "$run/$name-state.json"
        fi
    fi
    "$py" "$tools/flight_benchmark.py" "$run/results" "$name" --gpu "$gpu" --binary "$frozen" \
        --stage "$stage" --v3 "$v4/models/ball" --v5 "$checkpoint"
    if [[ $name != control ]]; then
        "$frozen" --gpu "$gpu" infer-rallies "$checkpoint" "$run/data/test.jsonl" "$run/syn-$name" --thresholds 0.55,0.55,0.4
        "$py" "$tools/frame_score.py" score "$run/data/test.jsonl" "$run/syn-$name" > "$run/syn-$name.json"
    fi
done
"$py" "$tools/flight_summary.py" "$run" > "$run/report.json"

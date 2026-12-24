#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source ~/.cargo/env
export CARGO_TARGET_DIR=/tmp/snufspin-bounce-plane-build-$(id -u)
cargo build --manifest-path rust/shot-model/Cargo.toml --release --locked --offline -j 12
cp "$CARGO_TARGET_DIR/release/snufspin-shot" ./export-curves

#!/bin/zsh
set -e
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD"
exec python3 benchmarks/trajectory/rally-tagger/annotate.py --player-manifest "${1:-outputs/player-review/manifest.json}" --port 0 --open

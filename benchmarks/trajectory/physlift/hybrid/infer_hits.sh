#!/usr/bin/env bash
set -euo pipefail
work=$PWD
py=${RALLY_PYTHON:-$HOME/Projects/snufspin-players.DrYe14/.venv/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
hybrid=$(cd "$(dirname "$0")" && pwd)
model=${HAND_TOSS_MODEL:-"$hybrid/../../../../outputs/hand-toss-net-01/frozen-model"}
model=$(cd "$model" && pwd)
(cd "$model" && sha256sum -c "$hybrid/hand_toss.sha256")
export PYTHONPATH="$hybrid/../../../..:$HOME/Projects/snufspin-tracker-benchmark/deps:${PYTHONPATH:-}"
upstream=$(cd "${RALLY_UPSTREAM:-$HOME/Projects/snufspin-tracker-benchmark/upstream}" && pwd)
mkdir -p "$work/hit-cache"
cd "$work/hit-cache"
exec "$py" -m snufspin.rally.hybrid_infer "$work" "$model" "$upstream" "$@"

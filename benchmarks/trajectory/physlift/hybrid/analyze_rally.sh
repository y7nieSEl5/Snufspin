#!/usr/bin/env bash
# Run one uncut 16:9 fixed-camera recording on the prepared sc4 host.
set -euo pipefail
radial=()
if [[ ${1:-} == --radial ]]; then
    radial=(--radial)
    shift
fi
if [[ $# -lt 2 ]]; then
    echo "usage: bash analyze_rally.sh [--radial] SOURCE.mp4 NEW_RUN_DIRECTORY [--pick-hands] [--near-hand left|right] [--far-hand left|right] [--player-hand ID=HAND]" >&2
    exit 2
fi
source_video=$(realpath "$1")
work=$(realpath -m "$2")
shift 2
hybrid=$(cd "$(dirname "$0")" && pwd)
cd "$hybrid/../../../.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export RALLY_PYTHON=${RALLY_PYTHON:-$HOME/Projects/snufspin-players.DrYe14/.venv/bin/python}
export HAND_TOSS_MODEL=${HAND_TOSS_MODEL:-$PWD/outputs/hand-toss-net-01/frozen-model}
py=$RALLY_PYTHON
export RALLY_UPSTREAM=${RALLY_UPSTREAM:-$HOME/Projects/snufspin-tracker-benchmark/upstream}
export RALLY_POSE=${RALLY_POSE:-$HOME/Projects/snufspin-players.DrYe14/yolo11m-pose.pt}
export RALLY_IMPACT=${RALLY_IMPACT:-$HOME/Projects/snufspin-frame-tagger.CFaAGH/activity-v6/impact}
export STAGE2_MODEL=${STAGE2_MODEL:-/mnt/zhitai/lyf/stage2-target.06IRI1/targeted-calibrated}
export PYTHONPATH="$PWD:$HOME/Projects/snufspin-tracker-benchmark/deps:${PYTHONPATH:-}"
exec "$py" -m snufspin analyze-rally "$source_video" --output "$work" "${radial[@]}" "$@"

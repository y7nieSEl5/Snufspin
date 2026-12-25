#!/usr/bin/env bash
# Run one uncut 16:9 fixed-camera recording on the prepared sc4 host.
set -euo pipefail
options=()
model=pinhole
stem=clip
camera=camera
if [[ ${1:-} == --radial ]]; then
    options=(--radial)
    model=distorted
    stem=distorted
    camera=distorted
    shift
fi
if [[ $# != 2 ]]; then
    echo "usage: bash analyze_rally.sh [--radial] SOURCE.mp4 NEW_RUN_DIRECTORY" >&2
    exit 2
fi
source_video=$(realpath "$1")
work=$(realpath -m "$2")
hybrid=$(cd "$(dirname "$0")" && pwd)
cd "$hybrid/../../../.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export RALLY_PYTHON=${RALLY_PYTHON:-$HOME/Projects/snufspin-players.DrYe14/.venv/bin/python}
export HAND_TOSS_MODEL=${HAND_TOSS_MODEL:-$PWD/outputs/hand-toss-net-01/frozen-model}
py=$RALLY_PYTHON
upstream=$HOME/Projects/snufspin-tracker-benchmark/upstream
pose=$HOME/Projects/snufspin-players.DrYe14/yolo11m-pose.pt
impact=$HOME/Projects/snufspin-frame-tagger.CFaAGH/activity-v6/impact
binary=$PWD/rust/shot-model/target/release/snufspin-shot
checkpoint=${STAGE2_MODEL:-/mnt/zhitai/lyf/stage2-target.06IRI1/targeted-calibrated}
geo=$PWD/data/calibration-models/hub/geocalib/$model.tar
for f in "$source_video" "$py" "$binary" "$pose" "$geo" "$impact"/{native,rank}/rank.pt \
         "$upstream/wasb" "$upstream/fpfilter/pretrained_weights/wasb_tennis_best.pth.tar" \
         data/tennis-court/{texflip/LETR/src,letr_best_checkpoint.pth}; do
    [[ -r "$f" ]] || { echo "Missing asset: $f" >&2; exit 1; }
done
(cd "$HAND_TOSS_MODEL" && sha256sum -c "$hybrid/hand_toss.sha256")
(cd "$checkpoint" && sha256sum -c "$hybrid/stage2.sha256")
mkdir "$work"
if [[ -z ${RALLY_HELPERS:-} ]]; then
    git archive 5c79b505eac239f787446d373a6495fcbaa914f9 benchmarks/trajectory/rally-tagger | tar -x -C "$work"
    export RALLY_HELPERS="$work/benchmarks/trajectory/rally-tagger"
fi
export PYTHONPATH="$PWD:$RALLY_HELPERS:$hybrid/blind/compat:$PWD/data/calibration-models/GeoCalib:$HOME/Projects/snufspin-tracker-benchmark/deps:${PYTHONPATH:-}"
"$py" -c 'import activity_pose, far_wasb, fresh_batch, impact_apply, geocalib, ultralytics, torch; assert torch.cuda.is_available()'
raw=$work/raw/match
mkdir -p "$raw"
"$py" -c 'import sys
from pathlib import Path
from benchmarks.trajectory.physlift.hybrid.blind.encode import convert
convert(["-xerror", "-i", sys.argv[1]], Path(sys.argv[2]), 1920, 1088, 17)' "$source_video" "$raw/$stem.mp4"
"$py" -m snufspin calibrate-court "$raw/$stem.mp4" --device cuda "${options[@]}" \
    --geocalib-weights "$geo" --review-dir "$work/review" > "$raw/$camera.json"
if [[ $model == distorted ]]; then
    "$py" -m benchmarks.trajectory.physlift.hybrid.rectify_rally "$raw"
fi
"$py" -m benchmarks.trajectory.physlift.hybrid.capture_rally "$raw" "$upstream" "$pose" "$impact"
(cd "$work" && bash "$hybrid/infer_hits.sh" match)
"$py" -m snufspin.rally_pipeline "$work" match "$work/analysis" "$binary" "$checkpoint"

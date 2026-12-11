#!/usr/bin/env bash
# Run outside the Snufspin application. The optional trace observes the same inputs.
set -euo pipefail

repo=$(realpath "$1")
pilot=$(realpath "$2")
out=$(realpath -m "$3")
here=$(cd "$(dirname "$0")" && pwd)
python=$(command -v python)
mkdir -p "$out"
cd "$repo"
(cd models/rallyclip_v0.8.0 && sha256sum -c SHA256SUMS)
export PYTHONPATH="$repo/src"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
for id in mar4 mar9 oct2; do
    command=(-c 'from cli import main; raise SystemExit(main())')
    if [[ "${TRACE:-0}" == 1 ]]; then
        command=("$here/trace_rallyclip.py" "$out/$id.npz")
    fi
    "$python" "${command[@]}" --video "$pilot/$id/clean.mp4" --output-name "$id" \
        --csv-output-dir "$out" --write-csv --no-segment-video --yolo-device cpu \
        --json > "$out/$id.json" 2> "$out/$id.log"
done

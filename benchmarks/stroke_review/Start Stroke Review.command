#!/bin/zsh
cd "${0:A:h}/../.." || exit 1
if curl -fsS http://127.0.0.1:8764/ | grep -q 'Snufspin · Stroke review'; then
    open http://127.0.0.1:8764/
else
    exec .venv/bin/python -m benchmarks.stroke_review.review --open
fi

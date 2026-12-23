#!/usr/bin/env bash
# Copy this directory to an empty scratch folder, then run there.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
py=$HOME/Projects/snufspin-players.DrYe14/.venv/bin/python
tag=$HOME/Projects/snufspin-frame-tagger.CFaAGH/activity-v6/benchmarks/trajectory/rally-tagger
"$py" -m unittest -v test_hybrid
"$py" data.py real >real.log
PYTHONPATH="$tag" "$py" data.py click >click.log
"$py" data.py stereo >st.log
"$py" -c 'from score import clicks; print(clicks())'
CUDA_VISIBLE_DEVICES=0 bash capture.sh train1 train2 & a=$!
CUDA_VISIBLE_DEVICES=1 bash capture.sh train3 train4 & b=$!
CUDA_VISIBLE_DEVICES=2 bash capture.sh test1 test2 & c=$!
wait "$a"
wait "$b"
wait "$c"
"$py" simulate.py 384 >sim.log
"$py" probe.py >probe.json
for seed in 731 732 733; do
    mkdir "$seed"
    (
        cd "$seed"
        ln -s ../*.py ../*.npz ../test?.json .
        bash ../run.sh "$seed"
        if [[ "$seed" == 731 ]]; then
            for sub in v ud pbc pbcud tvbc tpbcud tbcud; do
                CUDA_VISIBLE_DEVICES=1 "$py" train.py E --hold e --subset "$sub" >"E$sub.log"
            done
            "$py" score.py >results.json
        fi
    )
done
"$py" summarize.py

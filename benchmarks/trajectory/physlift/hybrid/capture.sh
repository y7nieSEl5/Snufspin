set -eu
base=$HOME/Projects/snufspin-frame-tagger.CFaAGH/activity-v6
export PYTHONPATH="$base:$base/benchmarks/trajectory/rally-tagger:$HOME/Projects/snufspin-tracker-benchmark/deps"
exec "$HOME/Projects/snufspin-players.DrYe14/.venv/bin/python" capture.py "$@"

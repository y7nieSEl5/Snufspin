"""Recover raw WASB components for the independently reviewed inactive intervals."""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(
    0,
    str(
        Path.home()
        / "Projects/snufspin-frame-tagger.CFaAGH/activity-v6/benchmarks/trajectory/rally-tagger"
    ),
)
from fresh_batch import candidates

torch.set_num_threads(2)
root = Path.home() / "Projects/snufspin-frame-tagger.CFaAGH/abcd"
for key in sys.argv[1:]:
    folder = root / key
    track = json.loads((folder / "track.json").read_bytes())
    candidates(
        folder / "clip.mp4",
        dict(times=track["timestamps_s"], video_sha256=track["video_sha256"]),
        Path(key + ".json"),
    )
    print(key, flush=True)

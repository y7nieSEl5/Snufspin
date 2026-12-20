"""Cache original tracks and overlapping weak peaks without consulting labels."""
import argparse
import json
from pathlib import Path

from snufspin.video import probe_video
from snufspin.wasb import run_wasb


def capture(video, upstream, weights, device):
    peaks = [[] for _ in video.timestamps_s]
    track = run_wasb(video, upstream, weights, device,
                     peak_sink=lambda i, points: peaks[i].extend(points))
    return dict(track=track, peaks=peaks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("videos", type=Path, nargs="+")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for source in args.videos:
        path = args.output / (source.stem + ".json")
        print(source.name, flush=True)
        result = capture(probe_video(source), args.upstream, args.weights, args.device)
        with path.open("x") as stream:
            json.dump(result, stream, allow_nan=False)

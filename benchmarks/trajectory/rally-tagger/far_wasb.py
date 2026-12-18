"""Cache an independent high-resolution WASB pass in the projected far court."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from snufspin import wasb
from snufspin.video import decode_bgr_frames, probe_video


def capture(source, report, upstream, output):
    video = probe_video(source)
    left, top, right, bottom = report["distant_crop"]
    width = right - left
    height = min(video.height, round(width * 9 / 16))
    # Include the area above the baseline for serve tosses.
    top = min(video.height - height, max(0, bottom - height))
    crop = replace(video, width=width, height=height)

    def frames(_):
        for pixels in decode_bgr_frames(video):
            image = np.frombuffer(pixels, np.uint8).reshape(
                video.height, video.width, 3
            )
            yield image[top : top + height, left:right].tobytes()

    blobs = []

    def collect(i, points):
        if i != len(blobs):
            raise ValueError("Out of order crop")
        blobs.append(
            [
                [float(x) + left, float(y) + top, float(p["score"])]
                for p in points
                for x, y in [p["xy"]]
            ]
        )

    with patch.object(wasb, "decode_bgr_frames", frames):
        result = wasb.run_wasb(
            crop,
            upstream / "wasb",
            upstream / "fpfilter/pretrained_weights/wasb_tennis_best.pth.tar",
            "cuda",
            candidate_sink=collect,
        )
    if result["video_sha256"] != report["video_sha256"] or len(blobs) != len(
        video.timestamps_s
    ):
        raise ValueError("Different source")
    with output.open("x") as f:
        json.dump(
            {
                "video_sha256": result["video_sha256"],
                "crop": [left, top, right, top + height],
                "blobs": blobs,
            },
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "report", "upstream", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    capture(
        args.source, json.loads(args.report.read_text()), args.upstream, args.output
    )

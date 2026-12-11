"""Offline coverage and contact proximity on the frozen three-clip review."""

import argparse
import json
from pathlib import Path
from statistics import median


def audit(review, directory, two_slots):
    clips = {}
    wrist = {"net": [], "hit": []}
    for name, labels in review.items():
        root = directory / name
        suffix = "-two-slots" if name in two_slots else ""
        players = json.loads((root / f"players{suffix}.json").read_text())
        context = json.loads((root / f"context{suffix}.json").read_text())
        frames = players["frames"]
        times = players["timestamps_s"]
        if (any(players[k] != context[k] for k in ("video_sha256", "calibration_sha256", "mode"))
                or labels["video_sha256"] != players["video_sha256"]
                or len(frames) != len(times) or labels["frames"] != [0, len(times) - 1]
                or any(s["time_s"] != times[s["frame"]] for s in context["samples"])):
            raise ValueError(f"Unaligned review or sidecar for {name}")
        summary = dict(mode=players["mode"], frames=len(frames), measured=len(context["samples"]))
        for side in ("near", "far"):
            counts = [sum(p["visible"] for p in f[side]) for f in frames]
            summary[side] = dict(
                any_visible=sum(n > 0 for n in counts), two_visible=counts.count(2),
                hits_without_unclipped_player=sum(
                    not any(p["visible"] and not p["edge_clipped"] for p in frames[i][side])
                    for i in labels["hit_frames"]
                ),
            )
        clips[name] = summary
        for event in labels["events"]:
            if event["kind"] not in wrist:
                continue
            t = times[event["frame"]]
            window = [s for s in context["samples"] if abs(s["time_s"] - t) <= .100]
            peak = max((p["wrist_proximity"] for s in window for p in s["near"] + s["far"]
                        if p["wrist_proximity"] is not None), default=None)
            wrist[event["kind"]].append((name, event["frame"], len(window), peak))

    hits = [v for _, _, _, v in wrist["hit"] if v is not None]
    nets = [v for _, _, _, v in wrist["net"] if v is not None]
    return dict(clips=clips, marked_hits=len(wrist["hit"]),
                hits_without_measurement=sum(n == 0 for _, _, n, _ in wrist["hit"]),
                hits_with_wrist=len(hits), median_hit_peak=median(hits) if hits else None,
                nets=wrist["net"], median_net_peak=median(nets) if nets else None,
                hits_at_or_below_max_net=sum(v <= max(nets) for v in hits) if nets else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="one subdirectory per reviewed clip")
    parser.add_argument("--two-slots", action="append", default=[],
                        help="read players-two-slots.json and context-two-slots.json for this clip")
    args = parser.parse_args()
    review = json.loads(Path(__file__).with_name("reviewed.json").read_text())
    print(json.dumps(audit(review, args.directory, args.two_slots), indent=2, allow_nan=False))

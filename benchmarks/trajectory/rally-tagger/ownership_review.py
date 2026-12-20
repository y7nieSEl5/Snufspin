"""Prepare a separate review from a flight batch, leaving its labels and calls intact."""

import argparse
import json
from pathlib import Path

from contact_ownership import detect, load_views
from unseen_review import modes, prepare


def freeze(root, group, output):
    def read(path):
        return json.loads(path.read_text())

    frozen = read(root / "frozen.json")
    if modes(frozen)[-1] != "flights":
        raise ValueError("Expected a frozen flight batch")
    replay = root / "replay"
    context = read(root / "context-model.json")
    changes = {}
    for key, row in frozen.items():
        if not key.isalnum() or key != row["id"]:
            raise ValueError("Invalid clip key")
        prior = read(replay / f"{key}-flights.json")
        if prior["video_sha256"] != row["video_sha256"] or prior["hits_s"] != [
            p["time_s"] for p in row["flights"]
        ]:
            raise ValueError("Changed flight predictions")
        views = load_views(
            key, replay / f"{group}.jsonl", replay / f"{group}-frames.jsonl"
        )
        pose = read(root / "raw" / key / f"{key}-30.jsonl")
        result = detect(views, pose, prior, context)
        row["ownership"] = [{"time_s": t} for t in result["hits_s"]]
        changes[key] = {k: result[k] for k in ("ownership_added", "ownership_removed")}
    output.mkdir()
    for name in ("preview", "with_audio"):
        if (root / name).is_dir():
            (output / name).symlink_to(
                (root / name).resolve(), target_is_directory=True
            )
    for name, data in (("frozen", frozen), ("changes", changes)):
        with (output / f"{name}.json").open("x") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
    prepare(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    freeze(args.root, args.group, args.output)

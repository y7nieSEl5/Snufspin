"""Check the post-review player-assisted fallback across training seeds."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from reacquire_select import departure, merge
from serve_arc import positions

from joint_direction import TRAIN, inputs, load
from joint_paths import read
from joint_replay import score
from reacquire_net import additions, predict


def fallback(track, features, checkpoint, prior, control):
    """Only add player-assisted direction peaks with supporting departure."""
    prob = predict(inputs(features, "player"), checkpoint)
    peaks = additions(np.array(track["frame_times_s"]), prior, prob)
    points = positions(track)
    return merge(control, [t for t in peaks if t not in prior and departure(points, t)])


def replicas(folder):
    with np.load("weights/player.npz") as first, np.load("weights/player-repeat.npz") as other:
        for name, sl in (
            ("731", slice(0, 3)),
            ("734", slice(3, 6)),
            ("737", slice(6, 9)),
            ("740", slice(9, 12)),
            ("all", slice(None)),
        ):
            path = folder / (name + ".npz")
            np.savez(path, **{k: np.concatenate([first[k], other[k]])[sl] for k in first})
            yield name, path


def run(stream, folder):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["first_seed", "clip", "matches", "extras", "tight", "added_s"])
    checks = list(replicas(folder))
    for k in Path("keys").read_text().split():
        tr = load(k)[0]["player"][0]
        prior = read(Path("data", k, "prior.json"))
        control = read(Path("results", k + ".json"))["control"]
        ref = read(Path("data", k, "ref.json"))
        if k in TRAIN:
            # Peaks held out from direction training. Upstream and control models
            # have seen this material, so this is only a regression check.
            pts = positions(tr)
            rows = read(Path("verify", k + ".json"))
            new = merge(
                prior + control,
                [r["t"] for r in rows if r["mode"] == "player" and departure(pts, r["t"])],
            )
            variants = [("held", [t for t in new if t not in prior])]
        else:
            with np.load("features/" + k + ".npz") as f:
                variants = [
                    (name, fallback(tr, f, path, prior, control)) for name, path in checks
                ]
        for name, extra in variants:
            stats = score(ref, prior, extra)
            added = sorted(set(extra) - set(control))
            writer.writerow(
                [
                    name,
                    k,
                    stats["matches"],
                    stats["extras"],
                    stats["tight"],
                    " ".join(map(str, added)),
                ]
            )


if __name__ == "__main__":
    with (
        TemporaryDirectory() as folder,
        Path("joint-repeats.csv").open("w", newline="") as stream,
    ):
        run(stream, Path(folder))

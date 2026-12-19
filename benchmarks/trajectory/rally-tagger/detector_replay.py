"""Paired detector substitution using the frozen contact and rescan models."""

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ("wasb", "full", "rv", "pool", "zoom", "both")


def read(path):
    return json.loads(path.read_text())


def build(key, rank_root):
    from court_paths import build_view
    from impact_apply import fused_paths
    from impact_motion import read as motion_cache
    from impact_rank import load_net
    from phase_model import with_pixels
    from phase_restart import restart
    from reacquire import views

    raw = Path("clips", key)
    track = read(raw / "contact.jsonl")
    if track["id"] != key or read(raw / "cal.json")["dist_coeffs"]:
        raise ValueError("Expected original pinhole clip")
    pose = read(raw / f"{key}-30.jsonl")
    zoom = read(raw / "zoom.json")
    wasb = read(raw / "candidates.json")
    peaks = read(raw / "peaks.json")
    rv = read(Path("cache", key + ".json"))
    crop = read(Path("zoom", key + ".json"))
    if crop["crop"] != zoom["crop"]:
        raise ValueError("Different far-court crops")
    sha = track["video_sha256"]
    if any(source["video_sha256"] != sha for source in (wasb, peaks, rv, zoom, crop)):
        raise ValueError("Source mismatch")
    if peaks["different"] or [rv["width"], rv["height"]] != track["camera"]["image_size_px"]:
        raise ValueError("Inconsistent peaks or image size")
    wasb["weak"] = peaks["weak"]
    pool = {field: [a + b for a, b in zip(wasb[field], rv[field], strict=True)]
            for field in ("blobs", "weak")}
    motion = motion_cache(track, Path("motion", key + ".npz"))
    nets = [load_net(rank_root / name) for name in ("rank", "native")]
    combined = dict(video_sha256=sha, blobs=[
        a + b for a, b in zip(zoom["blobs"], crop["blobs"], strict=True)
    ])
    variants = dict(wasb=(wasb, zoom), full=(wasb, None), rv=(rv, None),
                    pool=(pool, zoom), zoom=(rv, crop), both=(pool, combined))
    with np.load(raw / f"{key}-pixels.npz") as pixels:
        for arm in ARMS:
            cache, extra = variants[arm]
            if any(len(cache[f]) != len(track["frame_times_s"]) for f in ("blobs", "weak")):
                raise ValueError("Frame count mismatch")
            primary = fused_paths(track, cache, motion, None, *nets)[0] if arm != "full" else track
            if arm == "wasb" and primary != track:
                raise ValueError("Cannot reproduce original track")
            ordinary = dict(video_sha256=sha, blobs=cache["blobs"])
            weak = dict(video_sha256=sha, weak=cache["weak"], different=0)
            gap = with_pixels(primary, pixels)
            other = views(primary, ordinary, weak, extra, pose)
            paths = dict(base=primary, gap=gap, restart=restart(gap, pose, pixels["points"]),
                         multi=build_view(primary, ordinary, weak),
                         far=build_view(primary, ordinary, weak, pose, extra),
                         ball=other["both"], motion=other["motion"])
            for name, row in paths.items():
                yield dict(row, id=f"{arm}-{name}-{key}")


def split_signals():
    from contextlib import ExitStack

    with ExitStack() as stack:
        outputs = {}
        with Path("tagged/frames.jsonl").open() as stream:
            for line in stream:
                key = json.loads(line)["id"].split("-")[-1]
                if not key.isalnum():
                    raise ValueError("Invalid clip ID")
                if key not in outputs:
                    outputs[key] = stack.enter_context(Path("paths", key + ".frames").open("w"))
                outputs[key].write(line)


def select(key):
    import contact_refinement
    import court_contacts
    from frame_score import peaks
    from phase_contacts import infer
    from reacquire_select import merge, recover
    from score import index, read_rows
    from serve_toss import correct

    raw = Path("clips", key)
    sparse, dense = [read(raw / f"{key}-{hz}.jsonl") for hz in (10, 30)]
    ctx = read(Path("context-model.json"))
    nets = court_contacts.models()
    sources = [index(read_rows(Path("paths", key + ext))) for ext in (".jsonl", ".frames")]

    def view(arm, name):
        return tuple(dict(src[f"{arm}-{name}-{key}"], id=key) for src in sources)

    def rescan(main, alt, old):
        first = recover(*view(main, "base"), *view(alt, "motion"), old, dense)
        second = recover(*view(main, "base"), *view(alt, "ball"), old)
        return sorted(old + merge(first, second))

    results = {}
    for arm in ARMS:
        tr, fr = view(arm, "base")
        wrist = view(arm, "restart")
        aux = {n: view(arm, n) for n in ("multi", "far")}
        calls = infer(tr, fr, ctx, players=sparse, dense=dense, gap=view(arm, "gap"),
                      restart=wrist, refinement="sequence")
        base, _ = correct(tr, fr, calls)
        rows = court_contacts.recover(tr, base, aux, dense, nets, wrist)
        comb, _ = court_contacts.additions(base, rows)
        edit = contact_refinement.propose(tr, comb, aux, dense, nets)
        refined, _ = contact_refinement.apply(comb, edit)
        old = [float(t) for t, _ in refined]
        results[arm] = dict(raw=[float(t) for t, _ in peaks(fr, 0, 0.55)],
                            refined=old, final=rescan(arm, arm, old))
    frozen = results["wasb"]["final"]
    for arm in ARMS:
        results["aux_" + arm] = dict(final=rescan("wasb", arm, frozen))
    for name, players in (("ball", None), ("motion", dense)):
        extra = recover(*view("wasb", "base"), *view("rv", name), frozen, players)
        results["rv_" + name] = dict(final=sorted(frozen + extra))
    results["union"] = dict(final=merge(frozen, results["rv"]["final"]))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    first = sub.add_parser("build")
    first.add_argument("key")
    first.add_argument("rank_root", type=Path)
    sub.add_parser("split")
    sub.add_parser("select").add_argument("key")
    args = p.parse_args()
    if args.action == "build":
        lines = [json.dumps(row, allow_nan=False) for row in build(args.key, args.rank_root)]
        Path("paths", args.key + ".jsonl").write_text("\n".join(lines) + "\n")
    elif args.action == "split":
        split_signals()
    else:
        result = select(args.key)
        Path("calls", args.key + ".json").write_text(json.dumps(result, allow_nan=False))

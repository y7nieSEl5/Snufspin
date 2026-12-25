"""Apply experimental refinement to an existing hit export without overwriting it."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from contact_chain import edges, predict_chain
from contact_flight import rally_features
from contact_geometry import refine_peaks
from contact_rgb import crops, embed, encoder, locate, read
from contact_verifier import predict, visual_features


def verify(model, peaks, row, pose, video):
    times, score = np.array(peaks).T
    record = {"times": times, "score": score}
    chain = "chain" in model
    blocks = [] if chain else list(model["blocks"])
    if (chain and len(model["chain"]) > 4) or blocks:
        if row["video_sha256"] != pose["video_sha256"]:
            raise ValueError("Pose and ball track must refer to the same video")
        players = list(locate(row, pose, times))
    else:
        players = [None] * len(times)
    if chain:
        record["edges"] = edges(times, players)
        return predict_chain(model, record)
    if "flight" in blocks or "sequence" in blocks:
        record["flight"], record["sequence"] = rally_features(
            row, times, score, players
        )
    if "rgb" in blocks:
        with video.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != row["video_sha256"]:
                raise ValueError("RGB verification requires the original clip")
        images = crops(row, pose, video, times)
        record["rgb"] = visual_features(
            embed(encoder(), images), images.any(axis=(1, 2, 3, 4, 5))
        )
    return predict(model, record)


def export(source, folder, key, model_path=None, geometry=False):
    row = read(folder / "contact.jsonl")
    if row["video_sha256"] != source["video_sha256"]:
        raise ValueError("Detector and track belong to different videos")
    peaks = [(t, p) for t, p in source["hit_peaks"] if p >= 0.4]
    cutoff = source["threshold"]
    scores = [p for _, p in peaks]
    if model_path:
        with np.load(model_path) as model:
            cutoff = float(model["cutoff"])
            if peaks:
                pose = (
                    read(folder / f"{key}-30.jsonl")
                    if "chain" not in model or len(model["chain"]) > 4
                    else None
                )
                scores = verify(model, peaks, row, pose, folder / "clip.mp4")
    fits = (
        refine_peaks(row, peaks, consensus=True)
        if geometry
        else [(t, p, None) for t, p in peaks]
    )
    details = [
        {
            "peak_s": t,
            "detector_score": p,
            "time_s": u,
            "score": float(z),
            "uncertainty_s": s,
        }
        for (t, p), (u, _, s), z in zip(peaks, fits, scores, strict=True)
    ]
    # Keep unmodified proposal peaks for the existing conservative trim policy.
    return dict(
        source,
        hits_s=sorted(r["time_s"] for r in details if r["score"] >= cutoff),
        detector_threshold=source["threshold"],
        threshold=cutoff,
        verifier=model_path.stem if model_path else None,
        geometry="consensus" if geometry else None,
        contacts=details,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("key")
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--geometry", action="store_true")
    args = parser.parse_args()
    source = read(args.recording / "hits" / f"{args.key}.json")
    result = export(
        source, args.recording / "raw" / args.key, args.key, args.model, args.geometry
    )
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False)

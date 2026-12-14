"""Classify existing offline contacts. No predictions or edits feed back to detection."""

import argparse
import json
from pathlib import Path

import numpy as np

from contact_sequence import predict
from flight_retry import clean
from score import index, read_rows
from shot_flights import assess, windows
from stroke_motion import evidence, profiles, stroke
from swing_path import path as wrist_path
from swing_path import revise, spin_evidence
from volley import features


def receive(previous, current, flight, probability, span):
    """Contact type concerns the incoming interval. Null means insufficient evidence."""
    if not 0.28 <= span <= 2.5:
        return None
    if previous and current and previous["side"] == current["side"]:
        return None
    if flight.get("bounce_s") is not None:
        if probability is not None and probability >= 0.8:
            return None
        return "after_bounce"
    if probability is None:
        return None
    if probability <= 0.2:
        return "after_bounce" if not flight.get("airborne") else None
    if probability >= 0.8:
        crossed = (
            flight.get("airborne") and flight["last_s"] >= span - 0.15 and flight.get("crossed")
        )
        if crossed:
            return "volley"
    return None


def classify(
    track,
    calls,
    players=None,
    signal=None,
    model=None,
    fits=None,
    hands=None,
    *,
    swing_path=False,
    retry_fits=None,
    stroke_model=None,
):
    if retry_fits is not None and fits is None:
        raise ValueError("Retries require original physics windows")
    times = [hit["time_s"] for hit in calls["hits"]]
    shots = list(windows(track, calls))
    if (signal is None) != (model is None):
        raise ValueError("Supply both event scores and volley weights")
    if signal is not None:
        t = signal["frame_times_s"]
        if (
            signal["id"] != track["id"]
            or signal["classes"] != ["hit", "bounce", "net"]
            or len(signal["probabilities"]) != len(t)
            or len(t) != len(track["frame_times_s"])
            or not np.allclose(t, track["frame_times_s"], rtol=0, atol=1e-4)
        ):
            raise ValueError("Incompatible event scores")
    learned = stroke_model is not None
    hands = hands or {}
    if learned:
        if swing_path:
            raise ValueError("Choose either learned or rule-based strokes")
        from stroke_net import infer, sequences

        rows = sequences(track, players, times) if players else []
        records, estimates = infer(stroke_model, rows, len(times), hands)
        inferred = {p: info["hand"] for p, info in estimates.items()}
        metadata = {"stroke_model": "temporal-v1", "hand_profiles": estimates}
    else:
        records = evidence(track, players, times) if players else [None] * len(times)
        inferred, votes = profiles(records)
        if not set(hands.values()) <= {"left", "right"} or not hands.keys() <= {
            p["track_id"] for p in records if p
        }:
            raise ValueError("Expected a known track and left or right racket hand")
        metadata = {"hand_votes": dict(votes)}
    strokes = []
    incoming = {}
    for i, (t, item, shot) in enumerate(zip(times, records, shots, strict=True)):
        outgoing = {}
        if fits is not None and shot:
            if shot["id"] not in fits:
                raise ValueError("Missing fit for this contact sequence")
            outgoing = assess(shot, fits[shot["id"]])
        p = None
        kind = None
        if i:
            if model is not None:
                x = features(track, signal, times[i - 1], t)
                if x is not None:
                    p = predict([(t, x)], model)[0][1]
            kind = receive(records[i - 1], item, incoming, p, t - times[i - 1])
        player = item["track_id"] if item else None
        hand = hands.get(player, inferred.get(player))
        spin = outgoing.get("spin")
        strokes.append(
            {
                "time_s": t,
                "track_id": player,
                "camera_side": item["side"] if item else None,
                "racket_hand": hand,
                "hand_source": ("provided" if player in hands else "inferred") if hand else None,
                "stroke": (item["stroke"] if item else None) if learned else stroke(item, hand),
                "receive": kind,
                "spin": "backspin" if spin == "slice" else spin,
                "slice_candidate": spin == "slice" if spin else None,
                "evidence": {
                    "contact_side": item.get("contact_side") if item else None,
                    "volley_score": p,
                    "incoming_bounce_s": times[i - 1] + incoming["bounce_s"]
                    if incoming.get("bounce_s") is not None
                    else None,
                    "outgoing_fit": outgoing.get("method"),
                    "outgoing_rms_px": outgoing.get("rms_px"),
                },
            }
        )
        if learned or swing_path or retry_fits is not None:
            result = strokes[-1]
            if learned:
                motion = wrist_path(players, t, item, hand, lift_only=True)
                for key in ("hitter_score", "forehand_score"):
                    result["evidence"][key] = item[key] if item else None
            else:
                motion = wrist_path(players, t, item, hand) if swing_path else {}
                result["previous_stroke"] = result["stroke"]
                result["stroke"] = revise(result["stroke"], motion)
            if motion.get("unclear"):
                result.update(
                    camera_side=None,
                    track_id=None,
                    racket_hand=None,
                    hand_source=None,
                    receive=None,
                )
            retry = {}
            neural = None
            raw = {}
            if shot and fits is not None:
                raw = fits[shot["id"]]
                points = shot["input"]["detections"]
                if (
                    raw.get("neural_spin_rad_s")
                    and len(points) >= 10
                    and points[0]["time_s"] <= 0.20
                    and points[-1]["time_s"] - points[0]["time_s"] >= 0.35
                ):
                    neural = raw["neural_spin_rad_s"][0]
                if retry_fits is not None and (window := clean(shot)):
                    if window["id"] not in retry_fits:
                        raise ValueError("Missing fit for cleaned window")
                    retry = assess(window, retry_fits[window["id"]])
            fitted, hint, source = spin_evidence(outgoing, retry, neural, result["stroke"], motion)
            result.update(
                spin=fitted,
                spin_hint=hint,
                spin_source=source,
                slice_candidate=fitted == "backspin" if fitted else None,
            )
            result["evidence"].update(
                path_vote=motion.get("path_vote"),
                wrist_lift=motion.get("lift"),
                wrist_sweep=motion.get("sweep"),
                swing_unclear=motion.get("unclear"),
                retry_rms_px=retry.get("rms_px"),
                original_spin=spin,
                retry_spin=retry.get("spin"),
                fit_reason=raw.get("reason"),
            )
        incoming = outgoing
    return {
        **({"swing_path": True} if swing_path else {}),
        "id": track["id"],
        "video_sha256": track["video_sha256"],
        **metadata,
        "shots": strokes,
    }


def single(path):
    (row,) = read_rows(path)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("track", "hits", "output"):
        parser.add_argument(name, type=Path)
    for name in ("players", "frames", "volley", "fits", "hands"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument(
        "--swing-path", action="store_true", help="use the playing wrist through the finish"
    )
    parser.add_argument(
        "--retry-fits", type=Path, help="Stage 2 results for flight_retry.py windows"
    )
    parser.add_argument(
        "--stroke-model", type=Path, help="temporal model checkpoint trained by train_strokes.py"
    )
    a = parser.parse_args()
    network = None
    if a.stroke_model:
        from stroke_net import load

        network = load(a.stroke_model)
    result = classify(
        single(a.track),
        single(a.hits),
        single(a.players) if a.players else None,
        single(a.frames) if a.frames else None,
        json.loads(a.volley.read_text())["model"] if a.volley else None,
        index(read_rows(a.fits)) if a.fits else None,
        json.loads(a.hands.read_text()) if a.hands else None,
        swing_path=a.swing_path,
        stroke_model=network,
        retry_fits=index(read_rows(a.retry_fits)) if a.retry_fits else None,
    )
    with a.output.open("x") as f:
        print(json.dumps(result, allow_nan=False), file=f)

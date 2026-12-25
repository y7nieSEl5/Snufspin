"""Audit optional acoustic support against the archived hand_toss predictions."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from audio_metrics import compare, separation, summary
from contact_audio import decode, delays, features, flux, sample, support, synchronize
from contact_replay import match
from contact_rgb import locate, read, sources
from scipy.ndimage import maximum_filter1d

ROOT = Path("outputs")
DEST = ROOT / "contact-audio"
HERE = Path(__file__).resolve().parent


def extract(k, info):
    if k[0] == "g":
        video = ROOT / f"blind-head-to-head-01/review/{k}.mp4"
        with video.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == info["proxy_sha256"]
        x, clock = decode(video)
        signal = flux(x)
        return signal, dict(status="ok" if signal is not None else "unusable", **clock)
    # Source audit in audio.md. The prepared video-only proxies cannot
    # recover a missing stream or repair corrupt source AAC packets.
    skip = {"p": "unindexed", "t": "no_stream", "v": "decode_error"}
    if k[0] in skip or k == "u7":
        return None, {"status": skip.get(k[0], "no_stream")}
    base = ROOT / (
        "rally-unseen-dec18"
        if k[0] == "u"
        else f"rally-independent-0{'bcde'.index(k[0]) + 1}"
    )
    video = (base / "review" if k[0] == "c" else base) / "with_audio" / f"{k}.mp4"
    meta = read(video.with_suffix(".json"))
    assert meta["proxy_sha256"] == info["proxy_sha256"], k
    with video.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == meta["sha256"]
    x, clock = decode(video)
    signal = flux(x)
    return signal, dict(status="ok" if signal is not None else "unusable", **clock)


def anchors(row, pose, peaks):
    t = np.array(sorted(t for t, p in peaks if p >= 0.90))
    delay = delays(row["camera"], pose, t)
    for i, p in enumerate(locate(row, pose, t)):
        if p and p[3] is not None:
            delay[i, :] = delay[i, int(p[3] > 11.885)]
    return t[:, None] + delay


def save(name, rows):
    with (DEST / name).open("w") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def run():
    DEST.mkdir(exist_ok=True)
    review = list(csv.DictReader((HERE / "availability_fp_review.csv").open()))
    clips = []
    events = []
    results = []
    data = read(ROOT / "hand-toss-net-01/frozen-model/oof-peaks.json")
    for k in ("g1", "g2"):
        info = read(ROOT / f"blind-head-to-head-01/review/{k}.json")
        ref = read(ROOT / "blind-head-to-head-01/annotations/reviewed.json")[k]
        d = read(ROOT / f"trim-v1-review/data/{k}-peaks.json")
        assert info["video_sha256"] == ref["video_sha256"] == d["video_sha256"]
        data[k] = (np.array(info["times"])[ref["hit_frames"]].tolist(), d["hit_peaks"])
    for k, (truth, peaks) in data.items():
        if k.startswith("g"):
            info = read(ROOT / f"blind-head-to-head-01/review/{k}.json")
            row = read(ROOT / f"rally-ode-v2/data/{k}/events.jsonl")
            assert row["video_sha256"] == info["video_sha256"]
            row.update(frame_times_s=info["times"], samples=[])
            pose = {
                "timestamps_s": [0.0, info["times"][-1]],
                "frames": [{"near": [], "far": []}] * 2,
            }
        else:
            row, pose, _, info = sources(ROOT, k)
        signal, meta = extract(k, info)
        arrival = anchors(row, pose, peaks)
        sync = synchronize(signal, arrival)
        matched = match(truth, [t for t, p in peaks if p >= 0.86])
        print(k, meta["status"], len(arrival), sync, flush=True)
        clips.append(
            dict(
                key=k,
                anchors=len(arrival),
                refs=len(truth),
                miss=len(truth) - len(matched),
                **meta,
                **vars(sync),
            )
        )
        if signal is not None:
            np.save(DEST / f"{k}.npy", signal)
        clock = row["frame_times_s"]
        ticks = np.arange(int(np.ceil((2 * clock[-1] - clock[-2]) * 60))) / 60
        grid = features(signal, sync, ticks, delays(row["camera"], pose, ticks))
        np.savez(
            DEST / f"{k}.npz",
            audio=grid,
            audio_available=signal is not None,
            sync_valid=sync.valid,
            audio_valid=grid[:, 2].astype(bool),
            video_sha256=row["video_sha256"],
            lag_s=sync.lag,
        )
        groups = [("matched" if t in matched else "miss", t) for t in truth]
        groups.extend(
            ("T_reference", float(r["nearest_s"]))
            for r in review
            if r["key"] == k and r["bucket"] == "T"
        )
        groups.extend(
            (r["bucket"], float(r["time_s"])) for r in review if r["key"] == k
        )
        calls = sorted((t, p) for t, p in peaks if p >= 0.4)
        ct = np.array([t for t, p in calls])
        side = np.array(
            [
                int(player[3] > 11.885) if player and player[3] is not None else -1
                for player in locate(row, pose, ct)
            ],
            int,
        )
        corrections = support(signal, sync, ct, delays(row["camera"], pose, ct), side)
        for res in compare(truth, calls, corrections, row["frame_times_s"][-1]):
            results.append(dict(key=k, **res))
        proposal_scores = dict(calls)
        support_times = dict(zip(ct, corrections, strict=True))
        paired = match([t for t, p in calls if p >= 0.86], truth)
        groups.extend(
            ("tp" if t in paired else "extra", t) for t, p in calls if p >= 0.86
        )
        groups.extend(
            ("weak_hit" if min(abs(t - r) for r in truth) <= 0.1 else "weak_other", t)
            for t, p in calls
            if p < 0.86
        )
        times = np.array([t for g, t in groups])
        ds = delays(row["camera"], pose, times)
        if signal is not None:
            envelope = maximum_filter1d(signal, 41)
        for (group, t), delay in zip(groups, ds):
            record = {
                "key": k,
                "group": group,
                "t": t,
                "valid": sync.valid,
                "score": proposal_scores.get(t),
                "supported_time": support_times[t]
                if t in support_times and np.isfinite(support_times[t])
                else None,
                "delay0": delay[0],
                "delay1": delay[1],
            }
            if signal is not None:
                q = t + delay
                shifted = (t + np.arange(1, 60) * 0.371) % row["frame_times_s"][-1]
                record.update(
                    raw=float(sample(envelope, t)),
                    delay=float(sample(envelope, q).max()),
                    aligned=float(sample(envelope, q + sync.lag).max())
                    if sync.valid
                    else None,
                )
                record["fixed"] = float(sample(envelope, t + 0.05))
                record["two_fixed"] = float(
                    sample(envelope, t + np.array([0.02, 0.09])).max()
                )
                if sync.valid:
                    record["delay_subset"] = record["delay"]
                for mode, lag in [("delay", 0), ("aligned", sync.lag)]:
                    if mode == "aligned" and not sync.valid:
                        continue
                    controls = sample(envelope, shifted[:, None] + delay + lag).max(1)
                    record[mode + "_rank"] = float(
                        (
                            (record[mode] > controls) + 0.5 * (record[mode] == controls)
                        ).mean()
                    )
            events.append(record)
    development = [
        [r for r in rows if not r["key"].startswith("g")]
        for rows in (events, clips, results)
    ]
    save("contrast.csv", separation(development[0]))
    save("results.csv", results)
    (DEST / "summary.json").write_text(json.dumps(summary(*development), indent=2))
    save("clips.csv", clips)
    save("events.csv", events)


if __name__ == "__main__":
    run()

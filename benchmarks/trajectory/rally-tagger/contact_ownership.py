"""Optional post-flight selection on three synchronized views of one recording.

The primary track stays immutable. Only the returned hit list changes. A far
view uses the court crop. A restart view includes wrist-seeded pixel motion.
"""

import argparse
import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from contact_sequence import candidates, predict
from contact_timing import MIN_GAP
from court_contacts import baseline
from flight_bank import line, norm
from phase_model import observations
from score import index, read_rows
from serve_toss import correct
from stroke_motion import torso
from swing_support import speed

PASSES = ("continuity", "compact", "attribution")


def path(track):
    rows = [[s["time_s"], *s["pixel"]] for s in track["samples"]]
    return np.array(rows, dtype=float).reshape(-1, 3)


def window(points, t, start, end):
    i, j = points[:, 0].searchsorted([t + start, t + end])
    return points[i:j]


def fit(points, t):
    """Extrapolate a short measured segment to the proposed time."""
    origin, velocity, errors = line(points[:, 0], points[:, 1:])
    return (
        origin + (t - points[0, 0]) * velocity,
        velocity,
        float(np.sqrt(np.mean(errors**2))),
    )


def splice(primary, alternate, t, scale):
    """The new ball was already moving on the same line before a hard cut.

    Require two sustained paths on the same exposures before the switch
    and agreement afterwards. A single bad point cannot satisfy this.
    """
    for a, b in pairwise(window(primary, t, -0.065, 0.065)):
        if b[0] - a[0] > 0.045 or norm(b[1:] - a[1:]) < 450 * scale:
            continue
        # At the frame edge a valid ball may simply leave the image.
        if not 50 * scale < a[1] < 1870 * scale:
            continue
        cut = b[0]
        before = window(primary, cut, -0.125, 0)
        after = window(primary, cut, 0, 0.125)
        other = window(alternate, cut, -0.085, 0.125)
        if min(len(before), len(after)) < 4 or len(other) < 7:
            continue
        if other[0, 0] > cut - 0.06 or other[-1, 0] < cut + 0.08:
            continue
        _, v, err = fit(other, cut)
        if err > 5 * scale or norm(v) < 120 * scale:
            continue
        if any(fit(section, cut)[2] > 6 * scale for section in (before, after)):
            continue
        by_time = {u: xy for u, *xy in other}
        separate = [
            u
            for u, x, y in before
            if u in by_time and norm(np.array([x, y]) - by_time[u]) > 400 * scale
        ]
        joined = [
            u
            for u, x, y in after
            if u in by_time and norm(np.array([x, y]) - by_time[u]) < 15 * scale
        ]
        if len(separate) >= 3 and len(joined) >= 4:
            return {
                "cut_s": float(cut),
                "separated": len(separate),
                "joined": len(joined),
            }


def discontinuities(primary, far, signal, calls, scale):
    # Keep the original event head. Only retest the toss geometry with an
    # independent track, and only act if the later strike is already called.
    _, edits = correct(far, signal, [(t, 1.0) for t in calls])
    paired = {t for kind, t, _ in edits if kind == "paired"}
    alternate = path(far)
    for t in calls:
        if t in paired:
            rise = window(primary, t, 0, 0.55)
            if any(
                b[0] - a[0] < 0.05 and norm(b[1:] - a[1:]) > 450 * scale
                for a, b in pairwise(rise)
            ):
                yield {"time_s": t, "reason": "split toss"}
                continue
        # In an active exchange a real return can coincide with a switch.
        if any(0 < abs(t - u) < 2.5 for u in calls):
            continue
        evidence = splice(primary, alternate, t, scale)
        if evidence:
            yield dict(time_s=t, reason="overlapping flights", **evidence)


def wrist_motion(pose, clock, side, t, point):
    """Test reach and body-relative motion on the same hand of one player."""
    tracks = defaultdict(list)
    i, j = clock.searchsorted([t - 0.18, t + 0.18])
    for f in range(i, j):
        for player in pose["frames"][f][side]:
            body = torso(player)
            if body is None:
                continue
            center, h, wrists = body
            for hand, rel in wrists.items():
                tracks[player["track_id"], hand].append((clock[f], center, h, rel))
    for (player, hand), rows in tracks.items():
        for u, center, height, rel in rows:
            if abs(t - u) > 0.09:
                continue
            distance = norm((point - center) / height - rel)
            if distance > 0.5:
                continue
            excursion = max(
                (norm(r - rel) for v, _, _, r in rows if 0.06 <= abs(u - v) <= 0.25),
                default=0.0,
            )
            if excursion >= 0.12:
                return {
                    "player": player,
                    "hand": hand,
                    "reach": distance,
                    "excursion": excursion,
                }


def displaced(primary, t, center, unit):
    """Strong independent evidence the primary ball is leaving the court."""
    pts = window(primary, t, -0.14, 0.14)
    if len(pts) < 7 or np.ptp(pts[:, 0]) < 0.16:
        return False
    point, velocity, error = fit(pts, t)
    x = point[0] - center[0]
    return bool(
        abs(x) > 8 * unit
        and velocity[0] * x > 0
        and abs(velocity[0]) > 2 * unit
        and error < 0.15 * unit
    )


def recover(views, primary, calls, pose, clock, ratings, scale):
    base = views["base"][0]
    center, unit = baseline(base)
    side = "far" if base["camera"]["position_m"][0] < 0 else "near"
    for name in ("far", "restart"):
        track, _ = views[name]
        points = path(track)
        for t, score in ratings[name]:
            if score < 0.5 or any(abs(t - u) < MIN_GAP for u in calls):
                continue
            flight = window(points, t, -0.01, 0.25)
            if (
                len(flight) < 5
                or flight[0, 0] > t + 0.09
                or np.ptp(flight[:, 0]) < 0.12
            ):
                continue
            point, v, rms = fit(flight, t)
            if rms > 5 * scale or v[1] > -100 * scale or norm(v) > 800 * scale:
                continue
            x, y = (point - center) / [unit, -unit]
            if abs(x) > 7.5 or not -1 < y < 4:
                continue
            # A missing crop detection should not force us to keep a ball
            # near the fence. Require support on both sides of the exchange.
            if (
                name == "far"
                and score >= 0.7
                and abs(x) < 5
                and any(MIN_GAP <= t - u <= 2.5 for u in calls)
                and any(MIN_GAP <= u - t <= 2.5 for u in calls)
                and displaced(primary, t, center, unit)
            ):
                reason, evidence = "displaced return", {}
            elif (
                len(window(primary, t, -0.12, 0.12)) < 3
                and len(window(points, t, -0.15, -0.01)) < 4
            ):
                # Reserve this for a missing approach. A measured approach
                # needs the two-sided turn tests in flight_bank instead.
                evidence = wrist_motion(pose, clock, side, t, point)
                if evidence is None:
                    continue
                reason = "short return"
            else:
                continue
            yield dict(
                time_s=t,
                score=score,
                view=name,
                reason=reason,
                samples=len(flight),
                rms_px=rms,
                pixel=point.tolist(),
                **evidence,
            )


def unrelated(pose, clock, pts, t, rating):
    """Veto only when arm motion can lift a weak peak but no hand can reach it."""
    fast = 0.0
    observed = set()
    first, last = clock.searchsorted([t - 0.20, t + 0.14])
    for i in range(first, last):
        j = clock.searchsorted(clock[i] + 0.085)
        if j >= len(clock) or clock[j] - clock[i] > 0.15:
            continue
        for side in ("near", "far"):
            later = {p["track_id"]: p for p in pose["frames"][j][side]}
            for player in pose["frames"][i][side]:
                body = torso(player)
                if not body:
                    continue
                center, h, hands = body
                for u, x, y in pts:
                    if abs(u - clock[i]) > 0.1:
                        continue
                    q = (np.array([x, y]) - center) / h
                    if norm(q) < 1.25 or any(norm(q - w) < 0.9 for w in hands.values()):
                        return False
                other = later.get(player["track_id"])
                if other is None or not hands:
                    continue
                v = speed(player, other, clock[j] - clock[i])
                if v is not None:
                    observed.add(i)
                    fast = max(fast, v)
    return (
        len(observed) >= 3
        and rating + 0.25 * np.clip((fast - 1.25) / 1.25, 0, 1) >= 0.5
    )


def attribute(base, primary, calls, pose, clock, ratings, protected):
    center, unit = baseline(base[0])
    for t, score in ratings:
        if not 0.25 <= score < 0.5:
            continue
        hit = next((u for u in calls if abs(u - t) < 0.0001), None)
        if hit is None or any(abs(hit - u) < 0.10 for u in protected):
            continue
        pts = window(primary, hit, -0.12, 0.12)
        if len(pts) < 6 or min(abs(pts[:, 1] - center[0])) <= 8 * unit:
            continue
        if unrelated(pose, clock, pts, hit, score):
            yield {"time_s": hit, "reason": "unreachable motion", "score": score}


def detect(views, pose, previous, context, passes=PASSES):
    """Apply selected passes to the same prior, without mutating any input."""
    active = set(passes)
    if not active <= set(PASSES):
        raise ValueError("Unknown pass")
    base, signal = views["base"]
    times = np.asarray(base["frame_times_s"])
    clock = np.asarray(pose["timestamps_s"])
    calls = previous["hits_s"]
    if (
        len(times) < 2
        or not np.all(np.isfinite(times))
        or not np.all(np.isfinite(clock))
        or not np.all(np.diff(times) > 0)
        or len(clock) != len(pose["frames"])
        or not np.all(np.diff(clock) > 0)
        or any(not times[0] - 1e-4 <= t <= times[-1] + 1e-4 for t in calls)
        or any(a >= b for a, b in pairwise(calls))
    ):
        raise ValueError("Invalid clock or calls")
    ids = times.searchsorted(clock - 1e-4)
    if np.any(ids >= len(times)) or np.any(abs(times[ids] - clock) > 1e-4):
        raise ValueError("Unmatched pose times")
    for source in (pose, previous):
        if any(source[k] != base[k] for k in ("id", "video_sha256")):
            raise ValueError("Mismatched source")
    for name in ("base", "far", "restart"):
        tr, fr = views[name]
        if any(
            tr[k] != base[k] for k in ("id", "video_sha256", "frame_times_s", "camera")
        ):
            raise ValueError("Mismatched track")
        if not np.all(np.isfinite([s["pixel"] for s in tr["samples"]])):
            raise ValueError("Invalid ball position")
        observations(tr)  # verifies ordering and exposure membership
        if (
            fr["classes"] != ["hit", "bounce", "net"]
            or len(fr["probabilities"]) != len(times)
            or fr["id"] != base["id"]
            or len(fr["frame_times_s"]) != len(times)
            or not np.allclose(times, fr["frame_times_s"], rtol=0, atol=1e-4)
        ):
            raise ValueError("Mismatched event source")
    primary = path(base)
    scale = base["camera"]["image_size_px"][0] / 1920
    # In particular, an independently recovered serve or local flight can
    # coincide with a weak primary peak. Keep the independent evidence.
    trusted = set(previous.get("near_serve_s", []))
    trusted.update(r["time_s"] for r in previous.get("flight_additions", []))
    required = set()
    if "attribution" in active:
        required.update(("base", "far"))
    if "compact" in active:
        required.update(("far", "restart"))
    ratings = {name: predict(candidates(*views[name]), context) for name in required}
    removed = {}
    added = []
    if "continuity" in active:
        for r in discontinuities(primary, views["far"][0], signal, calls, scale):
            if r["time_s"] not in trusted:
                removed[r["time_s"]] = r
    if "attribution" in active:
        protected = list(trusted) + [t for t, p in ratings["far"] if p >= 0.5]
        for r in attribute(
            views["base"], primary, calls, pose, clock, ratings["base"], protected
        ):
            removed.setdefault(r["time_s"], r)
    if "compact" in active:
        options = recover(views, primary, calls, pose, clock, ratings, scale)
        for r in sorted(options, key=lambda r: -r["score"]):
            if all(abs(r["time_s"] - a["time_s"]) >= MIN_GAP for a in added):
                added.append(r)
    hits = sorted((set(calls) - removed.keys()) | {a["time_s"] for a in added})
    return dict(
        previous,
        hits_s=hits,
        ownership_removed=list(removed.values()),
        ownership_added=sorted(added, key=lambda a: a["time_s"]),
    )


def load_views(key, tracks, frames):
    """Read the same named views used by the frozen batch pipeline."""
    rows = [index(read_rows(f)) for f in (tracks, frames)]
    return {
        name: [dict(source[f"{name}-{key}"], id=key) for source in rows]
        for name in ("base", "far", "restart")
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tracks", "frames", "pose", "previous", "context", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--passes", nargs="+", choices=PASSES, default=PASSES)
    args = parser.parse_args()
    prior = json.loads(args.previous.read_text())
    result = detect(
        load_views(prior["id"], args.tracks, args.frames),
        json.loads(args.pose.read_text()),
        prior,
        json.loads(args.context.read_text()),
        args.passes,
    )
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)

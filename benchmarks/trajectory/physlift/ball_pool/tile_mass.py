"""Bridge heatmap components to the live-play zoom cache."""

from tiles import merge


def additions(
    cache, frame, mode, tiles, existing, score_only_floor=None, *, raw_scores=False
):
    if "components" not in cache or "memberships" not in cache:
        raise ValueError("Peak-only cache. Rerun rescan.py for component masses.")
    blobs = cache["components"].get(frame, {}).get(mode, {})
    if score_only_floor is None:
        # Only weighted components at the official >0.5 threshold enter zoom.
        candidates = merge([p for j in tiles for p in blobs.get(str(j), [])])
    else:
        # Diagnostic only. Keep the legacy peak locations, order, suppression
        # and subthreshold clutter fixed. Change only scores inside components.
        peaks = cache["records"].get(frame, {}).get(mode, {})
        labels = cache["memberships"].get(frame, {}).get(mode, {})
        rows = []
        for j in map(str, tiles):
            points = peaks.get(j, [])
            ids = labels.get(j, [0] * len(points))
            for (x, y, p), label in zip(points, ids, strict=True):
                if p >= score_only_floor and not (p == score_only_floor == 0.5):
                    assert bool(label) == (p > 0.5)
                    mass = blobs[j][label - 1][2] if label and not raw_scores else p
                    rows.append([x, y, p, mass])
        candidates = []
        for x, y, p, mass in sorted(rows, key=lambda row: -row[2]):
            if all((x - u) ** 2 + (y - v) ** 2 > 49 for u, v, _ in candidates):
                candidates.append([x, y, mass])
                if len(candidates) == 32:
                    break
    return [
        [x, y, mass]
        for x, y, mass in candidates
        if all((x - u) ** 2 + (y - v) ** 2 > 49 for u, v, _ in existing)
    ]

"""Add an optional motion prefill to the original correction batch without editing drafts."""

import json
import math
from collections import Counter

from adapt_score import cache_for, camera
from correction_batch import BUNDLE
from impact_apply import fused_paths
from impact_motion import read
from impact_peaks import DEST
from impact_rank import load_net
from score import read_rows
from wasb_adapt import load, video_row


def prefill(frame, point):
    if point is None:
        return frame
    replacement = {"source": "motion rankers", "xy": point}
    others = [candidate for candidate in frame["options"] if math.dist(point, candidate["xy"]) >= 6]
    return dict(frame, proposal=replacement, options=[replacement, *others[:5]])


def build():
    rows = load(BUNDLE / "review.json")
    ranker = load_net(DEST / "rank")
    native = load_net(DEST / "native")
    stats = {}
    for key in sorted({r["id"] for r in rows}):
        _, row = video_row(key)
        cache = cache_for(key)
        if cache["video_sha256"] != row["video_sha256"]:
            raise ValueError("Unmatched cached video")
        lens = camera(key, row)
        result, selected, _, _ = fused_paths(row, cache, read(row), lens, ranker, native)
        expected = next(
            r for r in read_rows(DEST / "fusion" / f"{key}.jsonl") if r["id"] == key + "-rev50"
        )
        if result != dict(expected, id=key):
            raise ValueError("Review path differs from scored path")
        counts = Counter()
        for item in rows:
            if item["id"] != key:
                continue
            if item["video_sha256"] != row["video_sha256"]:
                raise ValueError("Unmatched review")
            for j, f in enumerate(item["frames"]):
                point = selected.get(f["frame"])
                old = f["proposal"]
                updated = prefill(f, point)
                counts["frames"] += 1
                counts["new_track"] += int(point is not None)
                counts["added"] += int(point is not None and not old)
                counts["changed"] += int(
                    bool(old) and point is not None and math.dist(old["xy"], point) > 12
                )
                counts["proposed"] += int(updated["proposal"] is not None)
                counts["center"] += int(
                    f["frame"] == item["center"] and updated["proposal"] is not None
                )
                item["frames"][j] = updated
        print(key, counts, flush=True)
        stats[key] = dict(counts)
    with (BUNDLE / "motion.json").open("x") as stream:
        json.dump(rows, stream, allow_nan=False)
    (DEST / "review.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    build()

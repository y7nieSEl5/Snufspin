"""Print one split record per downloaded CalTennis camera file, including aliases."""

import argparse
import json
from datetime import datetime
from pathlib import Path


# Evaluation only. Freeze by recording date so simultaneous views and same-day sessions stay together.
# March 9 was previously inspected and is useful for validation. Test dates are
# distinct from all three historical pilot dates (Oct 2, March 4 and March 9).
VALIDATION = {"01_23_2026", "03_09_2026", "03_18_2026"}
TEST = {"02_18_2026", "03_22_2026", "09_18_2025"}


def records(root):
    snapshot = json.loads((root / ".download/manifest.json").read_text())
    paths = {entry["path"]: entry for entry in snapshot["files"]}
    calibrations = {}
    for path in root.glob("camera_calibration/*/*/calib.json"):
        key = (path.parent.parent.name, path.parent.name.strip())
        if key in calibrations:
            raise ValueError(f"Ambiguous calibration for {key}")
        calibrations[key] = path.relative_to(root).as_posix()

    def is_video(path):
        return path.suffix.lower() in {".mp4", ".mov"}

    rows = []
    for video in sorted(filter(is_video, root.glob("*/*"))):
        rel = video.relative_to(root).as_posix()
        entry = paths[rel]
        if video.stat().st_size != entry["size"]:
            raise ValueError(f"Incomplete video: {rel}")
        date = video.name[:10]
        datetime.strptime(date, "%m_%d_%Y")
        timestamps = video.with_name(video.stem + "_timestamps.npy")
        rows.append(dict(video=rel, date=date, session=video.parent.name,
                         split="validation" if date in VALIDATION else "test" if date in TEST else "reserve",
                         sha256=entry["lfs"]["oid"], revision=snapshot["revision"],
                         timestamps=timestamps.relative_to(root).as_posix() if timestamps.is_file() else None,
                         calibration=calibrations.get((video.parent.name, video.stem))))
    expected = {p for p in paths if is_video(Path(p)) and len(Path(p).parts) == 2}
    if {r["video"] for r in rows} != expected:
        raise ValueError("Snapshot and downloaded video inventories differ")
    # Prefer the copy with both sidecars when identical bytes occur twice.
    canonical = {}
    for row in sorted(rows, key=lambda r: (not bool(r["calibration"] and r["timestamps"]), r["video"])):
        primary = canonical.setdefault(row["sha256"], row)
        if primary["split"] != row["split"]:
            raise ValueError(f"Duplicate crosses split: {row['video']}")
        row["duplicate_of"] = None if primary is row else primary["video"]
    for row in rows:
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for record in records(parser.parse_args().root):
        print(json.dumps(record, separators=(",", ":")))

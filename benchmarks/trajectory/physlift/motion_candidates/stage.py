"""Stream only the 29 frozen measurement caches for remote replay."""

import json
import sys
import tarfile
from pathlib import Path


def inputs(out):
    meta = out / "motion-audit-8546458/meta.json"
    yield meta, "meta.json"
    for k in sorted(json.loads(meta.read_bytes())["refs"]):
        yield (
            out / "rally-independent-04/continuity/data" / f"{k}.json",
            f"{k}/views.json",
        )
        if k[0] in "de":
            source = "rally-independent-03" if k[0] == "d" else "rally-independent-04"
            pixel = raw = out / source / "raw" / k
        else:
            raw = out / "physics-hit-replay/pairs/data" / k
            pixel = (
                out / "rally-september/review-176/continuous-8fnAYv"
                if k[0] in "ptv"
                else out / "physics-hit-replay/rv/clips" / k
            )
        for name in ("candidates.json", "zoom.json", "peaks.json"):
            yield raw / name, f"{k}/{name}"
        if (raw / "cal.json").exists():
            yield raw / "cal.json", f"{k}/cal.json"
        yield pixel / f"{k}-pixels.npz", f"{k}/pixels.npz"


if __name__ == "__main__":
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz", dereference=True) as f:
        for path, target in inputs(Path("outputs")):
            f.add(path, "data/" + target, recursive=False)

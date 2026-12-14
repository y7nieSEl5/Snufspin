"""Compare single-pass gap filling on aligned native and WASB-backed point streams."""

from impact_peaks import DEST
from reproject import write
from score import read_rows
from stereo_audit import path_for, replace
from wasb_adapt import CHECK, REVIEW

FOLDER = DEST / "fusion"


def fill(anchor, detail):
    if any(anchor[k] != detail[k] for k in ("frame_times_s", "video_sha256", "camera")):
        raise ValueError("Different input source or projection")
    return replace(anchor, path_for(detail) | path_for(anchor))


def mix(key):
    base = {}
    for branch in ("rank", "native", "fast"):
        for r in read_rows(DEST / branch / (key + ".jsonl")):
            prefix, arm = r["id"].split("-", 1)
            if prefix != key:
                raise ValueError("Wrong video")
            base[arm] = r
    controls = {
        "union15": ("rx50", "m15"),
        "rev15": ("m15", "rx50"),
        "rev50": ("m50", "rx50"),
        "plus": ("rx15", "m15"),
        "precise": ("rx85", "m15"),
        "boost": ("rx50", "clean"),
    }
    return [
        dict(fill(base[anchor], base[detail]), id=key + "-" + name)
        for name, (anchor, detail) in controls.items()
    ]


if __name__ == "__main__":
    FOLDER.mkdir(exist_ok=True)
    for k in CHECK + REVIEW:
        write(FOLDER / (k + ".jsonl"), mix(k))

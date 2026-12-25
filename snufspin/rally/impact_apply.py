import json

from snufspin.video import probe_video

from .impact_motion import capture, read
from .impact_rank import features, load_net, rank, scores, variants
from .lens import Lens
from .motion_support import apply
from .reproject import write
from .score import read_rows
from .stereo_audit import replace


def fused_paths(row, cache, motion, lens, ranker, native):
    """Return rectified paths plus native coordinates for optional correction."""
    times = row["frame_times_s"]
    raw = rank(ranker, times, cache["blobs"], motion)
    ranked = dict(variants(row, cache, raw, (0.5,)))["rx50"]
    hidden = scores(native, *features(times, [[] for _ in times], motion, 20))
    independent = dict(variants(row, cache, hidden, (0.5,)))["rx50"]

    def mapped(path):
        return lens.path(path) if lens and lens.d.size else path

    base, detail = mapped(ranked), mapped(independent)
    selected = {i: ranked[i] for i in base} | {i: independent[i] for i in detail}
    return replace(row, base | detail), selected, replace(row, base), replace(row, detail | base)


def track(args):
    (row,) = read_rows(args.track)
    video = probe_video(args.video)
    if (
        list(video.timestamps_s) != row["frame_times_s"]
        or [video.width, video.height] != row["camera"]["image_size_px"]
    ):
        raise ValueError("Video clock or dimensions differ")
    cache = json.loads(args.candidates.read_text())
    peaks = json.loads(args.peaks.read_text())
    lens = Lens.from_calibration(
        json.loads(args.calibration.read_text()), (video.width, video.height)
    )
    # Verify the archived track can be reproduced from this detector and lens.
    apply(row, cache, peaks, lens)
    cache["weak"] = peaks["weak"]
    capture(row["id"], source=(args.video, row), device=args.device, dest=args.motion)
    result, _, ranked, _ = fused_paths(
        row, cache, read(row, args.motion), lens, load_net(args.ranker), load_net(args.native)
    )
    write(args.output, [result])
    print("rev50", len(row["samples"]), len(result["samples"]))

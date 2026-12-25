from .lens import Lens
from .reproject import write
from .track_paths import associate


def save_track(dest, key, cal, digest, times, size, frames, selected, early=False):
    lens = Lens.from_calibration(cal, size)
    camera = dict(position_m=cal["t_c2w"], world_to_camera=cal["R_w2c"], **lens.intrinsics())
    if early:
        frames, selected = lens.candidates(frames, selected)
    path = associate(times, frames, selected, size)
    if lens.d.size and not early:
        path = lens.path(path)
    row = dict(
        id=key,
        camera=camera,
        frame_times_s=times,
        video_sha256=digest,
        samples=[dict(time_s=times[j], pixel=path[j]) for j in sorted(path)],
    )
    write(dest / "input.jsonl", [row])
    print(key, "tracking complete", flush=True)

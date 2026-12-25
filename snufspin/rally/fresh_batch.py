import json

import cv2
import numpy as np

from .auto_paint import refine
from .lens import Lens
from .reproject import write
from .track_paths import associate


def save_track(dest, video, key, cal, digest, times, size, frames, selected, early=False):
    lens = Lens.from_calibration(cal, size)
    camera = dict(position_m=cal["t_c2w"], world_to_camera=cal["R_w2c"], **lens.intrinsics())
    if early:
        frames, selected = lens.candidates(frames, selected)
    path = associate(times, frames, selected, size)
    cap = cv2.VideoCapture(str(video))
    images = []
    for f in np.linspace(0, len(times) - 2, 11):
        cap.set(1, int(f))
        ok, im = cap.read()
        if ok:
            images.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    cap.release()
    image = np.median(images, axis=0).astype("uint8")
    image = lens.image(image)
    if lens.d.size and not early:
        path = lens.path(path)
    camera, metrics = refine(image, camera)
    (dest / "paint.json").write_text(json.dumps(metrics))
    row = dict(
        id=key,
        camera=camera,
        frame_times_s=times,
        video_sha256=digest,
        samples=[dict(time_s=times[j], pixel=path[j]) for j in sorted(path)],
    )
    write(dest / "input.jsonl", [row])
    print(key, "tracking complete", flush=True)

"""Build detector input for a fixed camera using a mode-specific profile and court pose."""
import argparse
import json
from pathlib import Path

import numpy as np

from fresh_batch import candidates, probe_video, save_track, sha
from lens import Lens


def run(video, profile, pose, output, cache=None, early=False):
    cal = json.loads(profile.read_text())
    camera = json.loads(pose.read_text())
    cal.update(t_c2w=camera['position_m'], R_w2c=camera['world_to_camera'])
    rotation = np.asarray(cal['R_w2c'],float)
    center = np.asarray(cal['t_c2w'],float)
    if (center.shape!=(3,) or not np.isfinite(center).all() or rotation.shape!=(3,3)
            or not np.allclose(rotation@rotation.T,np.eye(3),atol=1e-4)
            or not np.isclose(np.linalg.det(rotation),1,atol=1e-4)):
        raise ValueError('Provide the camera center and a proper world-to-camera rotation')
    source = probe_video(video)
    size = [source.width,source.height]
    if size != [cal['image_shape'][name] for name in ('width','height')]:
        raise ValueError('Use a profile from the same export mode and dimensions')
    Lens.from_calibration(cal,size)
    times = list(source.timestamps_s)
    digest = sha(video)
    output.mkdir(parents=True)
    if cache:
        data = json.loads(cache.read_text())
        frames = data['blobs']
        if data['video_sha256']!=digest or len(times)!=len(frames) or data.get('spacing',1)!=1:
            raise ValueError('Mismatched WASB candidates')
        selected = {int(k):v for k,v in data['selected'].items()}
    else:
        info = dict(times=times,video_sha256=digest)
        _,_,frames,selected = candidates(video,info,output/'candidates.json')
    save_track(output,video,video.stem,cal,digest,times,size,frames,selected,early)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('video','profile','pose','output'):
        p.add_argument(name,type=Path)
    p.add_argument('--cache',type=Path,help='Native WASB candidates for this exact video')
    p.add_argument('--early',action='store_true',help='Rectify before association')
    run(**vars(p.parse_args()))

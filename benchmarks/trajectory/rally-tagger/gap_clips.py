"""Prepare previously unused CalTennis views for label-free checks on sc4."""
import json
from pathlib import Path
import subprocess
import sys
from snufspin.video import probe_video
from snufspin.wasb import run_wasb
from track_paths import associate
from reproject import write


def prepare(i, start, seconds):
    root = Path('/mnt/zhitai/lyf/datasets/caltennis')
    sources = list(map(json.loads, Path(__file__).with_name('caltennis-split.jsonl').read_text().splitlines()))
    source = sources[i]
    assert source['split']=='test'
    cal = json.loads((root/source['calibration']).read_text())
    assert cal['camera_model']=='pinhole' and not cal['dist_coeffs']
    assert cal['annotation_file'].replace('/ ', '/')==source['video']
    dest = Path('../adaptive')/f'view{i}'
    dest.mkdir()
    video = dest/'clip.mp4'
    subprocess.run(['ffmpeg','-v','error','-xerror','-threads','4','-ss',str(start),'-i',str(root/source['video']),
                    '-t',str(seconds),'-map','0:v:0','-an','-c:v','libx264','-crf','17','-preset','veryfast',
                    '-threads','6','-bf','0','-g','15','-pix_fmt','yuv420p','-fps_mode','passthrough',
                    '-enc_time_base','-1',video],check=True)
    upstream = Path.home()/'Projects/snufspin-tracker-benchmark/upstream'
    frames=[]
    def collect(f, blobs):
        assert f==len(frames)
        frames.append([[float(x) for x in (*b['xy'], b['score'])] for b in blobs])
    track=run_wasb(probe_video(video),upstream/'wasb',upstream/'fpfilter/pretrained_weights/wasb_tennis_best.pth.tar',
                   'cuda',candidate_sink=collect)
    times=track['timestamps_s']
    size=[track['width'],track['height']]
    scale=[track[k]/cal['image_shape'][k] for k in ('width','height')]
    camera=dict(position_m=cal['t_c2w'],world_to_camera=cal['R_w2c'],image_size_px=size,
                focal_px=[cal['K'][j][j]*s for j,s in enumerate(scale)],
                principal_px=[(cal['K'][j][2]+.5)*s-.5 for j,s in enumerate(scale)])
    selected={d['frame']:[d['x_px'],d['y_px']] for d in track['ball_track'] if d['provenance']=='measured'}
    path=associate(times,frames,selected,size)
    row=dict(id=f'view{i}',camera=camera,frame_times_s=times,video_sha256=track['video_sha256'],
             samples=[dict(time_s=times[j],pixel=path[j]) for j in sorted(path)])
    write(dest/'input.jsonl',[row])
    print(i,len(times),len(path),flush=True)


if __name__=='__main__':
    for i in sys.argv[1:]:
        prepare(int(i),{10:600,11:532,12:408,13:380,65:20,66:16}[int(i)],75)

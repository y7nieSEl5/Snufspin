"""Build prediction-blind clips and frozen detector inputs on sc4."""
from pathlib import Path
from frame_data import sha256 as sha
import json
import subprocess

import cv2
import numpy as np

from auto_paint import refine
from lens import Lens
from tripod_source import WINDOWS, verified_pts
from snufspin.video import probe_video
from snufspin.wasb import run_wasb
from track_paths import associate
from reproject import write

ROOT = Path('/mnt/zhitai/lyf/datasets/caltennis')
SOURCES = list(map(json.loads,Path(__file__).with_name('caltennis-split.jsonl').read_text().splitlines()))
PLAN = dict(v1=(54,255,180),v2=(53,510,180),v3=(54,930,180),
            v4=(83,2055,180),v5=(83,8100,180),t1=(61,1,116),t2=(62,2,245),t3=(63,2,260))
PLAN.update({k:(i,start/60,n/60) for k,(i,start,n) in WINDOWS.items()})


def encode(source,target,start,duration,proxy=False):
    temp = target.with_suffix('.tmp.mp4')
    subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-y','-threads','4','-ss',str(start),
                    '-i',str(source),'-t',str(duration),'-map','0:v:0','-an',
                    '-vf',('scale=1280:-2' if proxy else 'null')+',setpts=PTS-STARTPTS',
                    '-c:v','libx264','-crf','19' if proxy else '17','-preset','veryfast',
                    '-threads','6','-bf','0','-g','15','-pix_fmt','yuv420p','-fps_mode','passthrough',
                    '-enc_time_base','-1','-movflags','+faststart',temp],check=True)
    temp.replace(target)


def pts(path):
    packets = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
            '-show_entries','packet=pts_time,flags','-of','json',path],text=True)
    # The MOV edit list may mark the final zero-duration packet for discard.
    return [float(p['pts_time']) for p in json.loads(packets)['packets'] if 'D' not in p['flags']]


def prepare(folder,key):
    i,start,duration = PLAN[key]
    src = SOURCES[i]
    cal = json.loads((ROOT/src['calibration']).read_text())
    assert cal['annotation_file'].replace('/ ','/')==src['video']
    assert cal['t_c2w'][0]<0 or cal['t_c2w'][0]>23.77
    dest = folder/key
    dest.mkdir(exist_ok=True)
    video = dest/'clip.mp4'
    directory = folder/{'v':'validation','t':'test','p':'tripod'}[key[0]]
    if key in WINDOWS:
        if not video.exists():
            raise ValueError('Run tripod_source.py first')
        _, first, n = WINDOWS[key]
        sidecar = np.load(ROOT/src['timestamps'])[first:first+n]/1000
        start = float(sidecar[0])
        duration = float(sidecar[-1]-start+1/60)
    directory.mkdir(exist_ok=True)
    proxy = directory/f'{key}.mp4'
    if not video.exists():
        encode(ROOT/src['video'],video,start,duration)
    if not proxy.exists():
        encode(video,proxy,0,duration+1,True)
    times = pts(video)
    if key in WINDOWS and (len(times)!=n or max(abs(times-(sidecar-start)))>1e-6):
        raise ValueError('Recovered frame clock mismatch')
    other = verified_pts(proxy, n) if key in WINDOWS else pts(proxy)
    assert abs(times[-1]-duration)<.15 and times[0]==0
    assert len(times)==len(other) and max(abs(a-b) for a,b in zip(times,other))<.0001
    info = dict(id=key,date=src['date'],start_s=start,source_sha256=src['sha256'],
                video_sha256=sha(video),proxy_sha256=sha(proxy),times=times)
    (directory/f'{key}.json').write_text(json.dumps(info))
    print(key,'review ready',len(times),flush=True)
    return video,cal,info


def candidates(video,info,target,spacing=1):
    upstream = Path.home()/'Projects/snufspin-tracker-benchmark/upstream'
    frames = []
    def collect(f,blobs):
        assert f==len(frames)
        frames.append([[float(x) for x in (*b['xy'],b['score'])] for b in blobs])
    track = run_wasb(probe_video(video),upstream/'wasb',upstream/'fpfilter/pretrained_weights/wasb_tennis_best.pth.tar',
                     'cuda',candidate_sink=collect,spacing=spacing)
    times = track['timestamps_s']
    assert list(times)==info['times'] and track['video_sha256']==info['video_sha256']
    size = [track['width'],track['height']]

    selected = {d['frame']:[d['x_px'],d['y_px']] for d in track['ball_track'] if d['provenance']=='measured'}
    target.write_text(json.dumps(dict(selected=selected,blobs=frames,spacing=spacing,video_sha256=info['video_sha256'])))
    return times, size, frames, selected


def track(folder,key):
    video,cal,info = prepare(folder,key)
    dest = folder/key
    if (dest/'input.jsonl').exists():
        return
    times, size, frames, selected = candidates(video,info,dest/'candidates.json')
    save_track(dest,video,key,cal,info['video_sha256'],times,size,frames,selected)


def save_track(dest,video,key,cal,digest,times,size,frames,selected,early=False):
    lens = Lens.from_calibration(cal, size)
    camera = dict(position_m=cal['t_c2w'],world_to_camera=cal['R_w2c'],**lens.intrinsics())
    if early:
        frames,selected = lens.candidates(frames,selected)
    path = associate(times,frames,selected,size)
    cap = cv2.VideoCapture(str(video))
    images = []
    for f in np.linspace(0,len(times)-2,11):
        cap.set(1,int(f))
        ok,im = cap.read()
        if ok:
            images.append(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
    cap.release()
    image = np.median(images,axis=0).astype('uint8')
    image = lens.image(image)
    if lens.d.size and not early:
        path = lens.path(path)
    camera,metrics = refine(image,camera)
    (dest/'paint.json').write_text(json.dumps(metrics))
    row = dict(id=key,camera=camera,frame_times_s=times,video_sha256=digest,
               samples=[dict(time_s=times[j],pixel=path[j]) for j in sorted(path)])
    write(dest/'input.jsonl',[row])
    print(key,'tracking complete',flush=True)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','track','spacing2'])
    parser.add_argument('folder',type=Path)
    parser.add_argument('keys',nargs='+',choices=PLAN)
    args = parser.parse_args()
    for key in args.keys:
        if args.action=='spacing2':
            if not key.startswith('v'):
                parser.error('The spacing trial only uses validation')
            folder = args.folder
            info = json.loads((folder/'validation'/f'{key}.json').read_text())
            candidates(folder/key/'clip.mp4',info,folder/key/'spacing2.json',spacing=2)
        else:
            (track if args.action=='track' else prepare)(args.folder,key)

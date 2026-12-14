"""Protect intervals with near-duplicate frames from automatic trimming."""
import subprocess
import numpy as np


def frame_changes(video):
    # Decode at the native cadence. Use a thumbnail so codec noise averages out.
    raw = subprocess.check_output(['ffmpeg','-nostdin','-loglevel','error','-threads','4',
        '-i',str(video),'-an','-vf','scale=160:90,format=gray','-fps_mode','passthrough','-enc_time_base','-1','-f','rawvideo','-'])
    frames = np.frombuffer(raw,dtype=np.uint8).reshape(-1,160*90)
    # Limit peak memory when taking differences.
    return np.concatenate([np.abs(np.diff(frames[i:i+257].astype(np.int16),axis=0)).max(axis=1)
                           for i in range(0,len(frames)-1,256)])


def stalled(times, changes):
    """Flag half-second windows dominated by near-duplicates, on the video clock."""
    t = np.asarray(times)
    if len(changes)!=len(t)-1 or len(t)<2 or np.any(np.diff(t)<=0):
        raise ValueError('Inconsistent presentation clock')
    # Integrate seconds, so a missing run of timestamps is evidence too.
    dt = np.diff(t)
    quiet = np.r_[0,np.cumsum(dt*((np.asarray(changes)<6) | (dt>.25)))]
    ends = np.searchsorted(t,t[:-1]+.5)
    bad = []
    for i,j in enumerate(ends):
        if j>=len(t):
            break
        if quiet[j]-quiet[i] >= .8*(t[j]-t[i]):
            if bad and t[i]<=bad[-1][1]:
                bad[-1][1] = float(t[j])
            else:
                bad.append([float(t[i]),float(t[j])])
    return bad


def protect(proposal, outages):
    """Cancel entire cuts touching a stall. Never extend a cut to cover a stall."""
    from retention import complement
    cuts = [[a,b] for a,b in proposal['remove_s']
            if not any(a<=y and b>=x for x,y in outages)]
    return dict(proposal,remove_s=cuts,keep_s=list(complement(cuts,proposal['duration_s'])))


def guard_video(root, tracks, proposed, output):
    from frame_data import sha256
    from reproject import index, read_rows, write
    rows = index(read_rows(tracks))
    cuts = index(read_rows(proposed))
    if cuts.keys()!=rows.keys():
        raise ValueError('Wrong proposal inventory')
    result = []
    for k,row in rows.items():
        video = root/k/'clip.mp4'
        if cuts[k]['video_sha256']!=row['video_sha256'] or sha256(video)!=row['video_sha256']:
            raise ValueError('Wrong video')
        intervals = stalled(row['frame_times_s'],frame_changes(video))
        result.append(dict(protect(cuts[k],intervals),stalled_s=intervals))
    write(output,result)


if __name__=='__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','tracks','proposed','output'):
        parser.add_argument(name,type=Path)
    guard_video(**vars(parser.parse_args()))

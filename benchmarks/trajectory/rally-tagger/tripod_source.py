"""Recover only the known March 5 prefixes. Never modify the dataset or infer a constant FPS."""
import argparse
from hashlib import sha256
from pathlib import Path
import re
import subprocess

import numpy as np



# Source index, first decoded frame, number of frames. Stay before camera movement.
WINDOWS = {'p1': (39, 15900, 7200), 'p2': (41, 0, 9000), 'p3': (41, 9600, 9000)}
STREAMS = {39: (28801, 44100), 41: (33750, 48000)}


def recover(i, dest):
    # These checksum-pinned files have mdat but no moov. The same x264 encoder
    # settings and picture dimensions occur in intact recording 33. Use its
    # SPS/PPS for decoding alone. Presentation times come from the sidecar.
    from fresh_batch import ROOT, SOURCES
    src = SOURCES[i]
    data = (ROOT/src['video']).read_bytes()
    if sha256(data).hexdigest() != src['sha256']:
        raise ValueError('Unexpected recording')
    target = dest/f'{i}.h264'
    prefix = bytes.fromhex('000000016764002aacd9407802268400000301900000bb483c60c6580000000168ebe3cb22c0')
    cursor = 745  # first encoded picture after the unindexed audio and x264 SEI
    sizes = []
    with target.open('wb') as out:
        out.write(prefix)
        for match in re.finditer(rb'\x00[\x00-\x0f]..[\x01\x41\x65][\x80-\xff]', data, re.S):
            pos = match.start()
            if pos < cursor:
                continue
            end = pos + 4 + int.from_bytes(data[pos:pos+4], 'big')
            if end-pos < 10 or end >= len(data) or (pos != cursor and data[end] not in (0,33)):
                continue
            # Only a single interleaved AAC packet may separate adjacent pictures.
            if pos != cursor and (data[cursor] != 33 or pos-cursor > 1200):
                raise ValueError('Unexpected gap in video payload')
            sizes.append(pos-cursor)
            out.write(b'\x00\x00\x00\x01' + data[pos+4:end])
            cursor = end
    count, rate = STREAMS[i]
    times = np.load(ROOT/src['timestamps'])[:count] / 1000
    audio = np.cumsum(np.array(sizes)>0) * 1024 / rate
    if len(sizes) != count or max(abs(audio-times)) > .04:
        raise ValueError('Recovered payload disagrees with acquisition clock')
    return target, times


def clock_filter(seconds):
    # The sidecar timestamps are integer ticks on a 600 Hz clock. Encode
    # departures from 60 FPS exactly, including the occasional short interval.
    ticks = (seconds-seconds[0])*600
    if not np.allclose(ticks, np.rint(ticks), rtol=0, atol=1e-6) or min(np.diff(ticks)) <= 0:
        raise ValueError('Unexpected acquisition timestamps')
    delta = np.diff(np.rint(ticks).astype(int))-10
    terms = ''.join(f'{d:+}*gte(N,{j})' for j,d in enumerate(delta,1) if d)
    return f"settb=1/600,setpts='10*N{terms}'"


def verified_pts(tmp, count):
    from fresh_batch import pts
    actual = pts(tmp)
    # Some muxers mark the final packet for discard when the inferred
    # duration rounds down. Restore that packet only after exact PTS checks.
    if len(actual) == count-1:
        repaired = tmp.with_suffix('.remux.mp4')
        subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-ignore_editlist','1','-i',tmp,
                        '-c','copy','-bsf:v','setts=duration=320','-movflags','+faststart',repaired],check=True)
        repaired.replace(tmp)
        actual = pts(tmp)
    return actual


def extract(source, times, first, count, output):
    expected = times[first:first+count]
    filters = f'trim=start_frame={first}:end_frame={first+count},' + clock_filter(expected)
    tmp = output.with_suffix('.tmp.mp4')
    subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-y','-threads','6',
                    '-f','h264','-i',source,'-an','-vf',filters,'-c:v','libx264','-crf','17',
                    '-preset','veryfast','-threads','6','-bf','0','-g','15','-pix_fmt','yuv420p',
                    '-fps_mode','passthrough','-enc_time_base','1:600','-video_track_timescale','19200','-movflags','+faststart',tmp],check=True)
    actual = verified_pts(tmp, count)
    if len(actual) != count or max(abs(actual-(expected-expected[0]))) > 1e-6:
        raise ValueError('Clip lost presentation timestamps')
    tmp.replace(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('source',type=int,choices=STREAMS)
    args = parser.parse_args()
    args.root.mkdir(parents=True,exist_ok=True)
    stream, times = recover(args.source,args.root)
    for key,(i,first,count) in WINDOWS.items():
        if args.source==i:
            folder = args.root/key
            folder.mkdir(exist_ok=True)
            extract(stream,times,first,count,folder/'clip.mp4')
            print(key,'clock verified',count,flush=True)

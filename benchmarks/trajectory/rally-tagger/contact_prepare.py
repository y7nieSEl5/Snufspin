"""Prepare multi-frame development tracks with IDs and camera only, no labels."""
import json
from pathlib import Path
import sys
from feedback import tag
from reproject import read_rows, write
from track_paths import associate


def prepare(folder):
    rows = []
    for r in read_rows(Path('../adaptive/review/ref.jsonl')):
        key = r['id']
        path = folder/f'{key}.json'
        if not path.exists():
            path = Path('../weak')/path.name
        raw = json.loads(path.read_text())
        assert raw['video_sha256']==r['video_sha256']
        times = r['frame_times_s']
        clock = json.loads(Path(f"../abcd/{key}/track.json").read_text())["timestamps_s"]
        if times != clock[:len(times)] or len(clock) != len(raw["blobs"]):
            raise ValueError(f"Clip clock mismatch for {key}")
        selected = {int(i):p for i,p in raw['selected'].items()}
        cam = json.loads(Path(f'../auto-paint/{key}.json').read_text())['camera']
        assert cam['position_m'][0]<0 or cam['position_m'][0]>23.77
        path = associate(times,raw['blobs'][:len(times)],selected,cam['image_size_px'])
        rows.append(dict(id=key,camera=cam,frame_times_s=times,
                         samples=[dict(time_s=times[i],pixel=path[i]) for i in sorted(path)]))
    write(folder/'B.jsonl',rows)


if __name__=='__main__':
    folder = Path(sys.argv[1])
    prepare(folder)
    for model in ('ball','v5b-real'):
        tag(folder,model,sys.argv[2],'B')

"""One-shot regression on the five historical clips. No video stall masks."""
from pathlib import Path
import json
import subprocess
import sys

from feedback import sources,cache
from frame_score import reference
from detect_contacts import export
from quiet_intervals import compare, load
from retention import index, read_rows, write, complement, plan, evaluate
from tracklet_trial import moving_candidates, link


def run(dest,gpu):
    base = Path('../feedback')
    tracks = index(read_rows(base/'B.jsonl'))
    original = dest/'original'
    linked = dest/'linked'
    original.mkdir(parents=True)
    linked.mkdir()
    truth = {}
    new = []
    for source in sources.values():
        for r in read_rows(source):
            k = r['id']
            t = r['frame_times_s']
            end = 2*t[-1]-t[-2]
            dead = [[a,min(b,end)] for a,b in r['downtime_s']]
            truth[k] = dict(interval_s=[0,end],live_s=list(complement(dead,end)),unknown_s=[],
                            downtime_s=dead,hits_s=reference(r,'hit'),
                            approx_s=[e['time_s'] for e in r['events']
                                      if e['kind']=='hit' and 'uncertain_s' in e],
                            video_sha256=r['video_sha256'])
            row = tracks[k]
            row['video_sha256'] = r['video_sha256']
            data = json.loads((cache/f'{k}.json').read_text())
            if data['video_sha256']!=r['video_sha256'] or t!=row['frame_times_s']:
                raise ValueError('Regression input differs')
            size = row['camera']['image_size_px']
            path = link(t,moving_candidates(t,data['blobs'],size),size)
            new.append(dict(row,samples=[dict(time_s=t[i],pixel=path[i]) for i in sorted(path)]))
    write(original/'tracks.jsonl',tracks.values())
    (original/'combined').mkdir()
    export(base,original/'combined/detected')
    write(linked/'tracks.jsonl',new)
    subprocess.run([sys.executable,Path(__file__).with_name('detect_contacts.py'),linked/'tracks.jsonl',
        linked/'combined','--gpu',gpu,'--binary','../adaptive/target/release/snufspin-shot',
        '--v3',Path.home()/'Projects/snufspin-pose-tagger.ygGsi3/models/ball','--v5','../abcd/v5b-real'],check=True)
    results = {}
    for src in [original,linked]:
        rows,events = load(src)
        results[src.name] = evaluate({k:plan(row,*events[k]) for k,row in rows.items()},truth)
    results['core'] = evaluate(compare(original,linked,{k:[] for k in tracks}),truth)
    (dest/'scores.json').write_text(json.dumps(results,indent=2))
    for k,obj in results.items():
        print(k,{f:obj['total'][f] for f in ('hits','calls','matched_50','matched_100','removed_hits','live_retained','dead_removed')},obj['active_clips']['dead_removed'])


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])

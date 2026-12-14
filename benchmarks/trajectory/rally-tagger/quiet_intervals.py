"""Conservative proposal using raw event evidence and motion on associated tracks."""
from retention import plan, complement
from score import read_rows, index
from reproject import write
from video_integrity import protect


def quiet_core(raw,linked,raw_events,link_events,outages):
    # Cleaning can hide a hit. Always protect both sets of credible contacts.
    if (not raw.get('video_sha256') or raw['video_sha256']!=linked['video_sha256']
            or raw['id']!=linked['id'] or raw['frame_times_s']!=linked['frame_times_s']):
        raise ValueError('Tracks do not share the same source and clock')
    hits,props = (a+b for a,b in zip(raw_events,link_events,strict=True))
    # With no sustained track, defer to raw observations and the outage guard.
    row = linked if len(linked['samples'])>=8 else raw
    proposal = plan(row,hits,props)
    result = protect(proposal,outages)
    if row is linked:
        # Keep a full contact margin on both sides of proposed quiet intervals.
        # Discard leftover cuts below the original minimum edit duration.
        cuts = [[a+2.5,b-2.5] for a,b in result['remove_s'] if b-a>=7.5]
        result.update(remove_s=cuts,keep_s=list(complement(cuts,result['duration_s'])))
    # Report the original hit detector unchanged. Link events only add protection.
    result['hits_s'] = [e['time_s'] for e in raw_events[0]]
    return result


def load(directory):
    tracks = index(read_rows(directory/'tracks.jsonl'))
    base = directory/'combined/detected'
    events = index(read_rows(base/'events.jsonl'))
    proposals = index(read_rows(base/'proposals.jsonl'))
    if events.keys()!=tracks.keys() or proposals.keys()!=tracks.keys():
        raise ValueError('Incomplete trial')
    return tracks,{k:(events[k]['hits'],proposals[k]['proposals']) for k in tracks}


def compare(raw,linked,stalls):
    rows,events = load(raw)
    other,more = load(linked)
    if rows.keys()!=other.keys() or stalls.keys()!=rows.keys():
        raise ValueError('Mismatched clips')
    return {k:quiet_core(rows[k],other[k],events[k],more[k],stalls[k]) for k in rows}


if __name__=='__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('raw','linked','guarded','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    guarded = index(read_rows(args.guarded))
    tracks = index(read_rows(args.raw/'tracks.jsonl'))
    if any(row['video_sha256']!=tracks[k]['video_sha256'] for k,row in guarded.items()):
        raise ValueError('Stall inventory mismatch')
    stalls = {k:row['stalled_s'] for k,row in guarded.items()}
    write(args.output,compare(args.raw,args.linked,stalls).values())

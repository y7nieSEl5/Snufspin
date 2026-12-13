"""Score surrounding rally support without forcing a fixed bounce count."""
import numpy as np


def enrich(rows):
    grouped = {}
    for r in rows:
        grouped.setdefault(r['id'],[]).append(r)
    result = []
    for seq in grouped.values():
        t = np.array([r['time_s'] for r in seq])
        v = np.array([r['features']['v3'] for r in seq])
        s = np.array([r['features']['peak'] for r in seq])
        for i,r in enumerate(seq):
            x = r['features'].copy()
            # Nearby independent evidence of play, excluding this contact.
            for sign,side in [(-1,'prev'),(1,'next')]:
                delta = (t-t[i])*sign
                window = (delta>.4)&(delta<2.8)
                x[side] = float(np.max(s[window]*(.5+.5*v[window]),initial=0.))
                x[side+'_v3'] = float(np.any(v[window]))
            x['rally'] = min(x['prev'],x['next'])
            x['flight'] = max(x['prev'],x['next'])
            x['local_v3'] = float(np.any(v[abs(t-t[i])<3]))
            result.append(dict(r,features=x))
    return result

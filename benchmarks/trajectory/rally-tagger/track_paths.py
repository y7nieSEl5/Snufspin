"""Offline second-order association before the frozen rally tagger."""
import json
import math
from pathlib import Path
import sys

from reproject import distinct, read_rows, write


def transition(a, b, c):
    """Cost in source pixels at 1920px width. Saturate at real impacts."""
    if b is None or c[0] - b[0] > .15:
        return 0.
    dt = c[0] - b[0]
    speed = math.dist(b[1:], c[1:]) / dt
    cost = min(3., max(0., speed - 3000.) / 1600.)
    if a is not None and b[0] - a[0] <= .15:
        u = (b[0] - a[0]) / (c[0] - a[0])
        estimate = [x + (y-x)*u for x, y in zip(a[1:], c[1:])]
        err = math.dist(estimate, b[1:])
        # Increase tolerance when interpolating across dropped frames.
        scale = 4 + 800 * dt * (b[0] - a[0])
        cost += min(2., .55 * math.log1p((err/scale)**2))
    return cost


def associate(times, frames, selected, size):
    # Each state holds the last two accepted points. Coalesce expired histories.
    states = {(None, None): (0., None)}
    for i, (t, raw) in enumerate(zip(times, frames, strict=True)):
        if not raw:
            continue
        blobs = distinct(raw, size)
        if not blobs:
            continue
        old = selected.get(i)
        choices = []
        for x, y, mass in blobs:
            prior = .35 if old is not None and math.dist((x, y), old) < 8 else 0.
            visual = .65 * math.log(blobs[0][2]/mass) - prior
            choices.append(((t, x, y), visual))
        new = {}
        for (a, b), (cost, trace) in states.items():
            if b is not None and t-b[0] > .15:
                a = b = None
            elif a is not None and t-a[0] > .30:
                a = None
            skip = cost + (2.3 if old is not None else .8)
            if (a, b) not in new or skip < new[a, b][0]:
                new[a, b] = skip, trace
            for c, visual in choices:
                value = cost + visual + transition(a, b, c)
                if (b, c) not in new or value < new[b, c][0]:
                    new[b, c] = value, (i, list(c[1:]), trace)
        states = new
    _, trace = min(states.values(), key=lambda item: item[0])
    result = {}
    while trace is not None:
        i, pixel, trace = trace
        result[i] = pixel
    return result


def paths(source, cache, output):
    rows, summary = [], {}
    for ref in read_rows(source):
        key = ref['id']
        clip = json.loads((cache/f'{key}.json').read_text())
        times = ref['frame_times_s']
        old = {int(i): p for i, p in clip['selected'].items()}
        expected = [dict(time_s=times[i], pixel=old[i]) for i in sorted(old)]
        if clip['video_sha256'] != ref['video_sha256'] or ref['samples'] != expected:
            raise ValueError('Baseline replay mismatch: '+key)
        new = associate(times, clip['blobs'], old, ref['camera']['image_size_px'])
        rows.append(dict(id=key, camera=ref['camera'], frame_times_s=times,
                         samples=[dict(time_s=times[i], pixel=new[i]) for i in sorted(new)]))
        summary[key] = dict(original=len(old), added=len(new.keys()-old.keys()),
                            dropped=len(old.keys()-new.keys()),
                            swaps=sum(math.dist(old[i], new[i]) >= 8 for i in old.keys() & new.keys()))
    write(output, rows)
    output.with_suffix('.json').write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == '__main__':
    paths(*map(Path, sys.argv[1:]))

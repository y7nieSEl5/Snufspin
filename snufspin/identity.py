"""Offline doubles association. Only compare appearance across overlap boundaries."""
from math import dist
import numpy as np


def overlap(a, b, distance=1.2, iou=.3):
    if dist((a['x_m'], a['y_m']), (b['x_m'], b['y_m'])) < distance:
        return True
    l, t, r, d = a['box_xyxy_px']
    x, y, u, v = b['box_xyxy_px']
    area = max(0, min(r, u)-max(l, x))*max(0, min(d, v)-max(t, y))
    return area > iou*((r-l)*(d-t)+(u-x)*(v-y)-area)


def _profile(rows):
    # Only compare regions visible on both partners on both sides of the split.
    samples = {}
    for row in rows:
        for name, color in row.get('_appearance', {}).items():
            if color is not None:
                samples.setdefault(name, []).append(color)
    return {k: np.median(v, axis=0) for k, v in samples.items()}


def _prediction(times, rows, target):
    xy = np.array([(p['x_m'], p['y_m']) for p in rows])
    dt = times[-1]-times[0]
    if dt < .05:
        return xy[-1]
    velocity = (xy[-1]-xy[0])/dt
    velocity *= min(1., 9/max(.01, np.linalg.norm(velocity)))
    return xy[-1] + velocity*min(.45, target-times[-1])


def _bridge(times, pairs, before, after):
    """Compare straight and swapped paths. Motion cannot settle an appearance tie."""
    if len(before) < 2 or len(after) < 2:
        return None
    tracks = [[pairs[i][j] for i in indices] for indices in (before, after) for j in (0, 1)]
    profiles = [_profile(rows) for rows in tracks]
    regions = set.intersection(*(set(p) for p in profiles))
    if not regions:
        return None
    weights = {'shirt': 1., 'shorts': 1., 'shoes': 1., 'grip': .35}
    prediction = [_prediction([times[i] for i in before], rows, times[after[0]]) for rows in tracks[:2]]

    def cost(i, j):
        appearance = sum(weights[k]*dist(profiles[i][k], profiles[j+2][k]) for k in regions)
        p = tracks[j+2][0]
        error = dist(prediction[i], (p['x_m'], p['y_m']))
        return appearance, min(error, 3.)

    a, b, c, d = (cost(i, j) for i, j in ((0, 0), (1, 1), (0, 1), (1, 0)))
    color, motion = (float(x+y-u-v)/2 for x, y, u, v in zip(a, b, c, d))
    # Position extrapolation loses relevance across a long occlusion.
    weight = .12*min(1., .45/(times[after[0]]-times[before[-1]]))
    combined = color + weight*motion
    if abs(color) < .12 or abs(combined) < .12 or color*combined < 0:
        return None
    return color > 0


def resolve_pairs(times, pairs):
    """Return rows in original player order, keeping unresolved identities withheld."""
    swapped = uncertain = pending = seen = False
    before = []
    for i, pair in enumerate(pairs):
        visible = all(p['visible'] for p in pair)
        if visible and overlap(*pair):
            pending = True
        elif pending and visible and not uncertain:
            # Wait for a stable split. A brief excursion across the overlap
            # threshold should not start a new tracklet or pollute templates.
            after = []
            for j in range(i, min(i+6, len(pairs))):
                if not all(p['visible'] for p in pairs[j]) or overlap(*pairs[j], 1.5, .2):
                    break
                after.append(j)
            if len(after) >= 3:
                if seen:
                    flip = _bridge(times, pairs, before, after)
                    if flip is None:
                        uncertain = True
                    else:
                        swapped ^= flip
                pending = False
                before = []
        if not pending and not uncertain:
            seen |= any(p['visible'] for p in pair)
            if visible and not overlap(*pair, 1.5, .2):
                before = [j for j in before if times[i]-times[j] <= .35][-7:] + [i]
        ids = [p['track_id'] for p in pair]
        ordered = pair[::-1] if swapped else pair
        yield [dict(p, track_id=key, identity_uncertain=uncertain or pending)
               for key, p in zip(ids, ordered)]


def identity_frames(times, frames):
    """Also flag crossings in legacy caches, which lack appearance descriptors."""
    result = list(frames)
    for side in ('near', 'far'):
        if not frames or len(frames[0].get(side, ())) != 2:
            continue
        if 'identity_uncertain' in frames[0][side][0]:
            continue
        pairs = [frame[side] for frame in frames]
        for i, pair in enumerate(resolve_pairs(times, pairs)):
            result[i] = dict(result[i], **{side: pair})
    return result
